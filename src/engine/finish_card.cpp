#include "finish_card.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "common.h"
#include "finish_kernels.h"
#include "with_room.h"

namespace srup {

using namespace finish;

namespace {

// The numbers of ImageOps.cpp.
struct Gauss {
    int reach;
    float k[kTaps + 1];
};
Gauss gauss(double sigma) {
    Gauss g{std::max(1, static_cast<int>(std::ceil(3.0 * sigma))), {}};
    SRUP_REQUIRE(g.reach <= kTaps, "finish: a filter too wide");
    double sum = 0;
    for (int i = 0; i <= g.reach; ++i) g.k[i] = static_cast<float>(std::exp(-0.5 * i * i / (sigma * sigma))), sum += i == 0 ? g.k[i] : 2.0 * g.k[i];
    for (int i = 0; i <= g.reach; ++i) g.k[i] = static_cast<float>(g.k[i] / sum);
    return g;
}
constexpr double kUnsharp = 0.5, kHighPass = 2.0, kDeconv = 0.7, kNear = 1.5, kAlike = 0.08;
constexpr int kRounds = 3;

int reach_of(const Finish& f) {
    int m = f.wavelet ? (1 << f.wavelet) - 1 : 0;
    switch (f.sharpen) {
        case FinishSharpen::None: break;
        case FinishSharpen::Bilateral: m += finish::kReach; break;
        case FinishSharpen::Unsharp: m += gauss(kUnsharp).reach; break;
        case FinishSharpen::HighPass: m += gauss(kHighPass).reach; break;
        case FinishSharpen::Deconvolution: m += kRounds * gauss(kDeconv).reach; break;
        case FinishSharpen::Wavelet: m += 1 + 2 + 4; break;
    }
    return m;
}
int planes_of(const Finish& f) { return f.sharpen == FinishSharpen::Wavelet ? 5 : f.sharpen == FinishSharpen::Deconvolution ? 4 : 3; }

}  // namespace

FinishCard::FinishCard(int device) : device_(device) {
    int least = 0, most = 0;
    SRUP_CUDA(cudaDeviceGetStreamPriorityRange(&least, &most));  // as JoinCard: before the kernels of an upscale
    SRUP_CUDA(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, most));
    try {
        for (size_t bytes = size_t{128} << 20;; bytes /= 2) {
            try {
                with_room(device, stream_, [&] { room_.alloc(bytes); });
                break;
            } catch (const DeviceOutOfMemory&) {
                if (bytes <= size_t{32} << 20) throw;
                cudaGetLastError();
            }
        }
        std::vector<float> range(kRange);
        for (int i = 0; i < kRange; ++i) range[i] = static_cast<float>(std::exp(-0.5 * (static_cast<double>(i) / kRange) / (kAlike * kAlike)));
        static_assert(kTables == kRange);
        SRUP_CUDA(cudaMemcpyAsync(room_.as<float>(), range.data(), kRange * sizeof(float), cudaMemcpyHostToDevice, stream_));
        SRUP_CUDA(cudaStreamSynchronize(stream_));
    } catch (...) {
        cudaStreamDestroy(stream_);
        throw;
    }
    add_other_bytes(device_, static_cast<long long>(room_.bytes()));
}

FinishCard::~FinishCard() {
    cudaStreamSynchronize(stream_);
    add_other_bytes(device_, -static_cast<long long>(room_.bytes()));
    room_.free();
    cudaStreamDestroy(stream_);
}

void FinishCard::strip(const Finish& f, const float* in, const float* original, int w, int h) {
    float *const a = plane(0), *const t = plane(1), *const m = plane(2);
    const size_t bytes = static_cast<size_t>(w) * h * 3 * sizeof(float);
    const auto up = [&](float* to, const float* from) { SRUP_CUDA(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream_)); };
    const auto each = [&](const auto& step) { run(step, w, h, stream_); };
    const auto blur = [&](const float* from, float* to, const float* k, int reach, int apart) {  // through t
        Filter s{from, t, w, h, reach, apart, false, {}};
        std::copy_n(k, reach + 1, s.k);
        each(s);
        s.in = t, s.out = to, s.down = true;
        each(s);
    };
    constexpr float kHalf[2] = {0.5f, 0.25f};
    up(a, in);
    if (f.wavelet) {
        const auto low = [&](const float* from) {  // into m
            if (f.lightness) each(Grey{from, m, w}), from = m;
            for (int i = 0; i < f.wavelet; ++i) blur(i ? m : from, m, kHalf, 1, 1 << i);
        };
        low(a);
        each(Without{a, m, w});
        up(m, original);
        low(m);
        each(With{a, m, w});
    } else if (f.shifted) {
        Shift s{a, w, {}, {}};
        std::copy_n(f.scale, 3, s.scale), std::copy_n(f.shift, 3, s.shift);
        each(s);
    }
    if (f.fidelity > 0) {
        up(m, original);
        each(Mix{a, m, w, 1.0f - f.fidelity, f.fidelity});
    }
}

void FinishCard::apply(const Finish& f, float* rgb, int w, int h, size_t most_pixels) {
    const int reach = reach_of(f);
    plane_ = (room_.bytes() / sizeof(float) - kTables) / planes_of(f) / 64 * 64;
    size_t pixels = plane_ / 3;
    if (most_pixels) pixels = std::min(pixels, most_pixels);
    const long long fits = static_cast<long long>(pixels / w);
    int rows = h;
    if (fits < h) {
        if (fits <= 2 * reach) throw DeviceOutOfMemory("the final adjustments: the picture is too wide", static_cast<size_t>(w) * (2 * reach + 1) * 36, room_.bytes());
        rows = static_cast<int>(fits) - 2 * reach;
    }
    const size_t row = static_cast<size_t>(w) * 3;
    std::vector<float> kept;  // the picture as it was: several strips read it, and it comes back when one fails
    const float* in = rgb;
    if (rows < h) kept.assign(rgb, rgb + row * h), in = kept.data();
    const auto each = [&](const auto& step, int count) { run(step, w, count, stream_); };
    try {
        for (int y = 0; y < h; y += rows) {
            const int end = std::min(h, y + rows), first = std::max(0, y - reach), n = std::min(h, end + reach) - first;
            strip(f, in + first * row, f.original ? f.original + first * row : nullptr, w, n);
            float *const a = plane(0), *const t = plane(1), *const m = plane(2);
            const auto down = [&](float* to) {
                SRUP_CUDA(cudaMemcpyAsync(to + y * row, a + (y - first) * row, (end - y) * row * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            };
            if (f.before) down(f.before);
            const auto blur = [&](const float* from, float* to, const float* k, int taps, int apart) {
                Filter s{from, t, w, n, taps, apart, false, {}};
                std::copy_n(k, taps + 1, s.k);
                each(s, n);
                s.in = t, s.out = to, s.down = true;
                each(s, n);
            };
            switch (f.sharpen) {
                case FinishSharpen::None: break;
                case FinishSharpen::Unsharp:
                case FinishSharpen::HighPass: {
                    const bool broad = f.sharpen == FinishSharpen::HighPass;
                    const Gauss g = gauss(broad ? kHighPass : kUnsharp);
                    blur(a, m, g.k, g.reach, 1);
                    each(Detail{a, a, m, w, broad ? f.amount * 0.5f : f.amount}, n);
                    break;
                }
                case FinishSharpen::Deconvolution: {
                    const Gauss g = gauss(kDeconv);
                    float* const own = plane(3);
                    SRUP_CUDA(cudaMemcpyAsync(own, a, n * row * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                    for (int i = 0; i < kRounds; ++i) blur(a, m, g.k, g.reach, 1), each(Detail{a, own, m, w, f.amount * 0.5f}, n);
                    break;
                }
                case FinishSharpen::Wavelet: {
                    constexpr float kHalf[2] = {0.5f, 0.25f};
                    float *fine = plane(3), *broad = m, *const sum = plane(4);
                    blur(a, fine, kHalf, 1, 1);
                    each(Layer{sum, a, fine, w, 1.0f, true}, n);
                    for (int i = 1; i < 3; ++i) {
                        blur(fine, broad, kHalf, 1, 1 << i);
                        each(Layer{sum, fine, broad, w, i == 1 ? 0.5f : 0.25f, false}, n);
                        std::swap(fine, broad);
                    }
                    each(Lay{a, sum, w, f.amount}, n);
                    break;
                }
                case FinishSharpen::Bilateral: {
                    Bilateral b{a, m, room_.as<float>(), w, n, {}};
                    for (int dy = -finish::kReach; dy <= finish::kReach; ++dy)
                        for (int dx = -finish::kReach; dx <= finish::kReach; ++dx)
                            b.place[(dy + finish::kReach) * kSide + dx + finish::kReach] = static_cast<float>(std::exp(-0.5 * (dx * dx + dy * dy) / (kNear * kNear)));
                    each(b, n);
                    each(Detail{a, a, m, w, f.amount}, n);
                    break;
                }
            }
            SRUP_CUDA(cudaStreamSynchronize(stream_));  // what fails so far leaves the picture alone
            down(rgb);
            SRUP_CUDA(cudaStreamSynchronize(stream_));
        }
    } catch (...) {
        cudaStreamSynchronize(stream_);  // nothing may write there any more
        if (!kept.empty()) std::copy(kept.begin(), kept.end(), rgb);
        throw;
    }
}

}  // namespace srup
