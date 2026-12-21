#include "taef1.h"

#include <cmath>
#include <stdexcept>

#include "common.h"
#include "conv2d.h"
#include "safetensors.h"
#include "taef1_kernels.h"

namespace srup {

namespace {

constexpr int kCh = 64;      // every inner layer
constexpr int kLatent = 16;  // FLUX latent channels

// The diffusers AutoencoderTiny layer lists of TAEF1 (layers without weights: ReLU, Upsample).
constexpr int kEncBlocks[4][3] = {{1, -1, -1}, {3, 4, 5}, {7, 8, 9}, {11, 12, 13}};
constexpr int kEncDown[3] = {2, 6, 10};
constexpr int kEncOut = 14;
constexpr int kDecBlocks[4][3] = {{2, 3, 4}, {7, 8, 9}, {12, 13, 14}, {17, -1, -1}};
constexpr int kDecUp[3] = {6, 11, 16};  // each after an Upsample (layers 5, 10, 15)
constexpr int kDecOut = 18;

// Nearest BF16 value (ties to even) of a double, rounded once (as Vae's upsampling weights).
float round_double_to_bf16(double v) {
    if (v == 0.0 || !std::isfinite(v)) return static_cast<float>(v);
    int e = 0;
    const double m = std::frexp(v, &e);
    return static_cast<float>(std::ldexp(std::nearbyint(std::ldexp(m, 8)), e - 8));
}

struct Reader {
    const SafeTensors& st;
    size_t& bytes;

    std::vector<float> get(const std::string& key, std::vector<int64_t>* shape) {
        const TensorInfo* ti = st.find(key);
        if (!ti) throw std::runtime_error("TAEF1: missing tensor " + key);
        if (shape) *shape = ti->shape;
        auto v = st.read_f32(key);
        for (float& x : v) x = round_bf16(x);  // the reference loads the tiny autoencoder in the VAE's BF16
        return v;
    }
    DeviceBuffer up(const std::vector<float>& v) {
        auto h = to_bf16_host(v);
        bytes += h.size() * 2;
        return upload_vec(h);
    }
};

}  // namespace

size_t TinyVae::scratch_bytes(int H, int W) {
    // three 64-channel activations at full size (a block's input, scratch and output) and the 8-channel input /
    // output, rounded to 256 bytes each
    auto r = [](size_t b) { return (b + 255) / 256 * 256; };
    const size_t px = static_cast<size_t>(H) * W;
    return 3 * r(px * kCh * 2) + r(px * 8 * 2);
}

void TinyVae::load(const SafeTensors& st) {
    Reader rd{st, weight_bytes_};
    auto conv = [&](const std::string& prefix, bool bias, int C, int K) {
        std::vector<int64_t> sh;
        auto w = rd.get(prefix + ".weight", &sh);
        if (sh.size() != 4 || sh[0] != K || sh[1] != C || sh[2] != 3 || sh[3] != 3)
            throw std::runtime_error("TAEF1: unexpected shape of " + prefix + ".weight");
        Conv c;
        c.C = C, c.K = K, c.Cpad = (C + 7) / 8 * 8, c.Kpad = (K + 7) / 8 * 8;
        std::vector<float> wr(static_cast<size_t>(c.Kpad) * 9 * c.Cpad, 0.0f);
        for (int k = 0; k < K; ++k)
            for (int ci = 0; ci < C; ++ci)
                for (int t = 0; t < 9; ++t) wr[(static_cast<size_t>(k) * 9 + t) * c.Cpad + ci] = w[(k * C + ci) * 9 + t];
        c.w = rd.up(wr);
        std::vector<float> br(c.Kpad, 0.0f);
        if (bias) {
            auto b = rd.get(prefix + ".bias", nullptr);
            if (static_cast<int>(b.size()) != K) throw std::runtime_error("TAEF1: unexpected shape of " + prefix + ".bias");
            for (int k = 0; k < K; ++k) br[k] = b[k];
        } else if (st.has(prefix + ".bias")) {
            throw std::runtime_error("TAEF1: unexpected bias " + prefix + ".bias");
        }
        c.b = rd.up(br);  // zeros without a bias: the residual epilogue needs one
        return c;
    };
    auto upconv = [&](const std::string& prefix) {
        // conv3x3 after nearest 2x upsampling as a stride-2 transposed convolution's 4x4 kernel (Vae's upconv):
        // taps r = 0: W2, 1: W1+W2, 2: W0+W1, 3: W0, summed exactly and rounded once to BF16
        std::vector<int64_t> sh;
        auto w = rd.get(prefix + ".weight", &sh);
        if (sh.size() != 4 || sh[0] != kCh || sh[1] != kCh || sh[2] != 3 || sh[3] != 3 || st.has(prefix + ".bias"))
            throw std::runtime_error("TAEF1: unexpected upsampling convolution " + prefix);
        static const int taps[4][2] = {{2, -1}, {1, 2}, {0, 1}, {0, -1}};
        std::vector<float> w4(static_cast<size_t>(kCh) * 16 * kCh);
        for (int ci = 0; ci < kCh; ++ci)
            for (int r = 0; r < 4; ++r)
                for (int s = 0; s < 4; ++s)
                    for (int k = 0; k < kCh; ++k) {
                        double sum = 0;
                        for (int r0 : taps[r])
                            for (int s0 : taps[s])
                                if (r0 >= 0 && s0 >= 0) sum += w[((static_cast<size_t>(k) * kCh + ci) * 3 + r0) * 3 + s0];
                        w4[((static_cast<size_t>(ci) * 4 + r) * 4 + s) * kCh + k] = round_double_to_bf16(sum);
                    }
        UpConv u;
        u.C = u.K = kCh;
        u.w4 = rd.up(w4);
        u.zero_bias = rd.up(std::vector<float>(kCh, 0.0f));
        return u;
    };
    auto block = [&](const std::string& prefix) {
        if (st.has(prefix + ".skip.weight")) throw std::runtime_error("TAEF1: unexpected skip convolution " + prefix);
        Block b;
        b.c0 = conv(prefix + ".conv.0", true, kCh, kCh);
        b.c2 = conv(prefix + ".conv.2", true, kCh, kCh);
        b.c4 = conv(prefix + ".conv.4", true, kCh, kCh);
        return b;
    };
    auto stage = [&](const std::string& part, const int (&idx)[3]) {
        std::vector<Block> v;
        for (int i : idx)
            if (i >= 0) v.push_back(block(part + ".layers." + std::to_string(i)));
        return v;
    };

    enc_in_ = conv("encoder.layers.0", true, 3, kCh);
    for (int s = 0; s < 4; ++s) {
        enc_stages_.push_back(stage("encoder", kEncBlocks[s]));
        if (s < 3) enc_down_.push_back(conv("encoder.layers." + std::to_string(kEncDown[s]), false, kCh, kCh));
    }
    enc_out_ = conv("encoder.layers." + std::to_string(kEncOut), true, kCh, kLatent);
    dec_in_ = conv("decoder.layers.0", true, kLatent, kCh);
    for (int s = 0; s < 4; ++s) {
        dec_stages_.push_back(stage("decoder", kDecBlocks[s]));
        if (s < 3) dec_up_.push_back(upconv("decoder.layers." + std::to_string(kDecUp[s])));
    }
    dec_out_ = conv("decoder.layers." + std::to_string(kDecOut), true, kCh, 3);
    if (st.has("encoder.layers." + std::to_string(kEncOut + 1) + ".weight") ||
        st.has("decoder.layers." + std::to_string(kDecOut + 1) + ".weight"))
        throw std::runtime_error("TAEF1: more layers than TAEF1 has");
}

void TinyVae::conv(const Conv& c, const bf16* x, int H, int W, bf16* y, int stride, const bf16* res,
                   cudaStream_t stream) {
    Conv2dArgs a;
    a.x = x, a.H = H, a.W = W, a.C = c.Cpad;
    a.w = c.w.as<bf16>(), a.K = c.Kpad, a.R = a.S = 3;
    a.bias = c.b.as<bf16>();
    a.y = y;
    a.res = res;
    a.P = H / stride, a.Q = W / stride;
    a.pad = 1, a.stride = stride;
    conv2d_bf16(a, stream);
}

void TinyVae::block(const Block& b, const bf16* x, bf16* t, bf16* y, int H, int W, cudaStream_t stream) {
    const size_t n = static_cast<size_t>(H) * W * kCh;
    conv(b.c0, x, H, W, t, 1, nullptr, stream);
    relu_bf16(t, n, stream);
    conv(b.c2, t, H, W, y, 1, nullptr, stream);
    relu_bf16(y, n, stream);
    conv(b.c4, y, H, W, t, 1, x, stream);  // conv + x, as the reference's conv(x) + skip(x)
    relu_bf16(t, n, stream);  // the result is in t
    cancel_points_.point(stream);
}

// Buffers: three 64-channel activations A, B, C of the largest size the pass needs, and the 8-channel input or
// output D. block(x, t, y) leaves its result in t, so a stage rotates the three.

void TinyVae::encode(const float* rgb, int H, int W, bf16* mode_out, float* lq_out, float scaling,
                     cudaStream_t stream) {
    SRUP_REQUIRE(H % 8 == 0 && W % 8 == 0, "TAEF1 encode: size must be a multiple of 8");
    const size_t px = static_cast<size_t>(H) * W;
    const size_t act = (px * kCh * 2 + 255) / 256 * 256;
    ArenaLease lease(*arena_, scratch_bytes(H, W), stream);
    cancel_points_.reset();
    char* base = lease.base();
    bf16* buf[3] = {reinterpret_cast<bf16*>(base), reinterpret_cast<bf16*>(base + act),
                    reinterpret_cast<bf16*>(base + 2 * act)};
    bf16* in = reinterpret_cast<bf16*>(base + 3 * act);

    tae_encoder_input(rgb, in, H, W, stream);
    int h = H, w = W;
    int cur = 0;  // index of the buffer holding the current activation
    conv(enc_in_, in, h, w, buf[cur], 1, nullptr, stream);
    for (size_t s = 0; s < enc_stages_.size(); ++s) {
        if (s > 0) {
            const int nxt = (cur + 1) % 3;
            conv(enc_down_[s - 1], buf[cur], h, w, buf[nxt], 2, nullptr, stream);
            cur = nxt, h /= 2, w /= 2;
        }
        for (const Block& b : enc_stages_[s]) {
            const int t = (cur + 1) % 3, y = (cur + 2) % 3;
            block(b, buf[cur], buf[t], buf[y], h, w, stream);
            cur = t;
        }
    }
    // the latent (16 channels) into the input buffer, which is large enough (8 channels at full size)
    bf16* enc = in;
    conv(enc_out_, buf[cur], h, w, enc, 1, nullptr, stream);
    tae_encoder_output(enc, mode_out, lq_out, h, w, scaling, stream);
}

void TinyVae::decode(const float* z, int h, int w, float* rgb_out, bf16* bf16_out, cudaStream_t stream) {
    const int H = 8 * h, W = 8 * w;
    const size_t px = static_cast<size_t>(H) * W;
    const size_t act = (px * kCh * 2 + 255) / 256 * 256;
    ArenaLease lease(*arena_, scratch_bytes(H, W), stream);
    cancel_points_.reset();
    char* base = lease.base();
    bf16* buf[3] = {reinterpret_cast<bf16*>(base), reinterpret_cast<bf16*>(base + act),
                    reinterpret_cast<bf16*>(base + 2 * act)};
    bf16* io = reinterpret_cast<bf16*>(base + 3 * act);

    tae_decoder_input(z, io, h, w, stream);
    int cur = 0;
    conv(dec_in_, io, h, w, buf[cur], 1, nullptr, stream);
    relu_bf16(buf[cur], static_cast<size_t>(h) * w * kCh, stream);
    for (size_t s = 0; s < dec_stages_.size(); ++s) {
        for (const Block& b : dec_stages_[s]) {
            const int t = (cur + 1) % 3, y = (cur + 2) % 3;
            block(b, buf[cur], buf[t], buf[y], h, w, stream);
            cur = t;
        }
        if (s + 1 < dec_stages_.size()) {
            const UpConv& u = dec_up_[s];
            const int nxt = (cur + 1) % 3;
            UpConv2xArgs ua;
            ua.x = buf[cur], ua.H = h, ua.W = w, ua.Cin = u.C, ua.Cout = u.K;
            ua.w4 = u.w4.as<bf16>(), ua.bias = u.zero_bias.as<bf16>(), ua.y = buf[nxt];
            upconv2x_bf16(ua, stream);
            cur = nxt, h *= 2, w *= 2;
        }
    }
    SRUP_REQUIRE(h == H && w == W, "TAEF1 decode: unexpected output size");
    conv(dec_out_, buf[cur], h, w, io, 1, nullptr, stream);  // 3 channels padded to 8
    tae_decoder_output(io, dec_out_.Kpad, bf16_out, rgb_out, h, w, stream);
}

}  // namespace srup
