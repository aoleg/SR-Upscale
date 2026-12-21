// From speedyrulz's fork (github.com/speedyrulz/SR-Upscale, v0.2.5, MIT), adapted for this engine.
#include "flash_pipeline_kernels.h"

#include "device.h"

namespace srup {

namespace {

constexpr int kThreads = 256;

unsigned grid_for(size_t n) {
    const size_t b = (n + kThreads - 1) / kThreads;
    return static_cast<unsigned>(b < 65535 * 16 ? b : 65535 * 16);
}

#define GRID_STRIDE(i, n)                                                                       \
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < (n); \
         i += static_cast<size_t>(gridDim.x) * blockDim.x)

// PyTorch's upsample_bicubic2d (aten/src/ATen/native/cuda/UpSampleBicubic2d.cu and UpSample.h), written the same way
__device__ __forceinline__ float cubic1(float x, float A) { return ((A + 2) * x - (A + 3)) * x * x + 1; }
__device__ __forceinline__ float cubic2(float x, float A) { return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A; }
__device__ __forceinline__ float cubic_interp(float x0, float x1, float x2, float x3, float t) {
    const float A = -0.75f;
    const float c0 = cubic2(t + 1.0f, A), c1 = cubic1(t, A);
    const float u = 1.0f - t;
    const float c2 = cubic1(u, A), c3 = cubic2(u + 1.0f, A);
    return x0 * c0 + x1 * c1 + x2 * c2 + x3 * c3;
}

__global__ void bicubic_pad_kernel(const float* __restrict__ src, int H, int W, int s, float* __restrict__ dst, int ph,
                                   int pw) {
    const int h = H * s, w = W * s;
    const float scale = 1.0f / static_cast<float>(s);  // the reference passes scale_factor: 1 / s, exact for 1, 2, 4
    const size_t plane = static_cast<size_t>(ph) * pw;
    GRID_STRIDE(i, plane) {
        const int oy = min(static_cast<int>(i / pw), h - 1), ox = min(static_cast<int>(i % pw), w - 1);
        if (s == 1) {
            for (int c = 0; c < 3; ++c) dst[c * plane + i] = src[(static_cast<size_t>(c) * H + oy) * W + ox];
            continue;
        }
        const float rx = scale * (static_cast<float>(ox) + 0.5f) - 0.5f;
        const float ry = scale * (static_cast<float>(oy) + 0.5f) - 0.5f;
        const int ix = static_cast<int>(floorf(rx)), iy = static_cast<int>(floorf(ry));
        const float tx = rx - ix, ty = ry - iy;
        int xs[4];
        for (int k = 0; k < 4; ++k) xs[k] = min(max(ix - 1 + k, 0), W - 1);
        for (int c = 0; c < 3; ++c) {
            const float* p = src + static_cast<size_t>(c) * H * W;
            float co[4];
            for (int k = 0; k < 4; ++k) {
                const float* row = p + static_cast<size_t>(min(max(iy - 1 + k, 0), H - 1)) * W;
                co[k] = cubic_interp(row[xs[0]], row[xs[1]], row[xs[2]], row[xs[3]], tx);
            }
            const float v = cubic_interp(co[0], co[1], co[2], co[3], ty);
            dst[c * plane + i] = fminf(fmaxf(v, 0.0f), 1.0f);
        }
    }
}

__global__ void crop_kernel(const float* __restrict__ src, int C, int H, int W, int y, int x, int th, int tw,
                            float* __restrict__ dst) {
    const size_t n = static_cast<size_t>(C) * th * tw;
    GRID_STRIDE(i, n) {
        const int j = static_cast<int>(i % tw), r = static_cast<int>((i / tw) % th), c = static_cast<int>(i / tw / th);
        dst[i] = src[(static_cast<size_t>(c) * H + y + r) * W + x + j];
    }
}

// boundary_aware_window's per-axis value: 0.5 - 0.5 * cos(float(2 pi) * i / n), each step rounded as PyTorch's
// separate operations round it
__device__ __forceinline__ float hann(int i, int n, bool first_one, bool second_one) {
    if (i < n / 2 ? first_one : second_one) return 1.0f;
    const float a = __fdiv_rn(__fmul_rn(6.28318530717958647692f, static_cast<float>(i)), static_cast<float>(n));
    return __fsub_rn(0.5f, __fmul_rn(0.5f, cosf(a)));
}

__global__ void accumulate_kernel(float* __restrict__ acc, float* __restrict__ wts, int C, int H, int W,
                                  const float* __restrict__ tile, int y, int x, int th, int tw, bool top, bool bottom,
                                  bool left, bool right) {
    const size_t n = static_cast<size_t>(th) * tw;
    GRID_STRIDE(i, n) {
        const int r = static_cast<int>(i / tw), j = static_cast<int>(i % tw);
        const float win = __fmul_rn(hann(r, th, top, bottom), hann(j, tw, left, right));
        const size_t o = static_cast<size_t>(y + r) * W + x + j;
        for (int c = 0; c < C; ++c) {
            float& a = acc[static_cast<size_t>(c) * H * W + o];
            a = __fadd_rn(a, __fmul_rn(tile[c * n + i], win));  // addcmul_: a + 1 * (b * c), no fused multiply-add
        }
        wts[o] = __fadd_rn(wts[o], win);
    }
}

__global__ void normalize_kernel(float* __restrict__ acc, const float* __restrict__ wts, int C, size_t plane) {
    GRID_STRIDE(i, plane * C) acc[i] = __fdiv_rn(acc[i], fmaxf(wts[i % plane], 1e-8f));
}

__global__ void delta_kernel(const float* __restrict__ sr, int ld_sr, size_t ps_sr, const float* __restrict__ ref,
                             int ld_ref, size_t ps_ref, int h, int w, float* __restrict__ out) {
    const size_t n = static_cast<size_t>(3) * h * w;
    GRID_STRIDE(i, n) {
        const int x = static_cast<int>(i % w), y = static_cast<int>((i / w) % h), c = static_cast<int>(i / w / h);
        out[i] = __fsub_rn(ref[c * ps_ref + static_cast<size_t>(y) * ld_ref + x], sr[c * ps_sr + static_cast<size_t>(y) * ld_sr + x]);
    }
}

// one pass of the binomial filter at dilation r, replicate edges
__global__ void binomial_kernel(const float* __restrict__ in, float* __restrict__ out, int h, int w, int r) {
    const size_t n = static_cast<size_t>(3) * h * w;
    const float k[3] = {0.25f, 0.5f, 0.25f};
    GRID_STRIDE(i, n) {
        const int x = static_cast<int>(i % w), y = static_cast<int>((i / w) % h);
        const float* p = in + (i / w / h) * static_cast<size_t>(h) * w;
        float s = 0.0f;
        for (int a = 0; a < 3; ++a) {
            const float* row = p + static_cast<size_t>(min(max(y + (a - 1) * r, 0), h - 1)) * w;
            for (int b = 0; b < 3; ++b)
                s = __fadd_rn(s, __fmul_rn(__fmul_rn(k[a], k[b]), row[min(max(x + (b - 1) * r, 0), w - 1)]));
        }
        out[i] = s;
    }
}

__global__ void wavelet_out_kernel(const float* __restrict__ sr, int ld_sr, size_t ps_sr, const float* __restrict__ d,
                                   int h, int w, float* __restrict__ out) {
    const size_t n = static_cast<size_t>(3) * h * w;
    GRID_STRIDE(i, n) {
        const int x = static_cast<int>(i % w), y = static_cast<int>((i / w) % h), c = static_cast<int>(i / w / h);
        const float v = __fadd_rn(sr[c * ps_sr + static_cast<size_t>(y) * ld_sr + x], d[i]);
        out[i] = fminf(fmaxf(v, 0.0f), 1.0f);
    }
}

__global__ void to_tile_kernel(const float* __restrict__ src, bf16* __restrict__ dst, size_t n) {
    GRID_STRIDE(i, n) dst[i] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(2.0f, src[i]), 1.0f));
}

__global__ void to_tile_f16_kernel(const float* __restrict__ src, f16* __restrict__ dst, size_t n) {
    GRID_STRIDE(i, n) dst[i] = __float2half_rn(__fsub_rn(__fmul_rn(2.0f, src[i]), 1.0f));
}

}  // namespace

void flash_to_tile(const float* src, uint16_t* dst, size_t n, bool f16, cudaStream_t stream) {
    if (f16) to_tile_f16_kernel<<<grid_for(n), kThreads, 0, stream>>>(src, reinterpret_cast<srup::f16*>(dst), n);
    else to_tile_kernel<<<grid_for(n), kThreads, 0, stream>>>(src, reinterpret_cast<bf16*>(dst), n);
    SRUP_CHECK_LAUNCH();
}

void flash_bicubic_pad(const float* src, int H, int W, int s, float* dst, int ph, int pw, cudaStream_t stream) {
    SRUP_REQUIRE(ph >= H * s && pw >= W * s, "flash_bicubic_pad: the padded size is smaller than the picture");
    bicubic_pad_kernel<<<grid_for(static_cast<size_t>(ph) * pw), kThreads, 0, stream>>>(src, H, W, s, dst, ph, pw);
    SRUP_CHECK_LAUNCH();
}

void flash_crop(const float* src, int C, int H, int W, int y, int x, int th, int tw, float* dst, cudaStream_t stream) {
    crop_kernel<<<grid_for(static_cast<size_t>(C) * th * tw), kThreads, 0, stream>>>(src, C, H, W, y, x, th, tw, dst);
    SRUP_CHECK_LAUNCH();
}

void flash_accumulate(float* acc, float* wts, int C, int H, int W, const float* tile, int y, int x, int th, int tw,
                      bool top, bool bottom, bool left, bool right, cudaStream_t stream) {
    accumulate_kernel<<<grid_for(static_cast<size_t>(th) * tw), kThreads, 0, stream>>>(acc, wts, C, H, W, tile, y, x,
                                                                                      th, tw, top, bottom, left, right);
    SRUP_CHECK_LAUNCH();
}

void flash_normalize(float* acc, const float* wts, int C, int H, int W, cudaStream_t stream) {
    const size_t plane = static_cast<size_t>(H) * W;
    normalize_kernel<<<grid_for(plane * C), kThreads, 0, stream>>>(acc, wts, C, plane);
    SRUP_CHECK_LAUNCH();
}

void flash_wavelet(const float* sr, int ld_sr, int h_sr, const float* ref, int ld_ref, int h_ref, int h, int w,
                   float* out, float* a, float* b, cudaStream_t stream) {
    const size_t n = static_cast<size_t>(3) * h * w;
    const size_t ps_sr = static_cast<size_t>(h_sr) * ld_sr, ps_ref = static_cast<size_t>(h_ref) * ld_ref;
    delta_kernel<<<grid_for(n), kThreads, 0, stream>>>(sr, ld_sr, ps_sr, ref, ld_ref, ps_ref, h, w, a);
    SRUP_CHECK_LAUNCH();
    float* in = a;
    float* o = b;
    for (int r = 1; r <= 16; r *= 2) {
        binomial_kernel<<<grid_for(n), kThreads, 0, stream>>>(in, o, h, w, r);
        SRUP_CHECK_LAUNCH();
        std::swap(in, o);
    }
    wavelet_out_kernel<<<grid_for(n), kThreads, 0, stream>>>(sr, ld_sr, ps_sr, in, h, w, out);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
