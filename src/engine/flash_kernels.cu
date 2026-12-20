#include "flash_kernels.h"

#include <cfloat>
#include <cmath>

namespace srup {

namespace {

constexpr int kThreads = 256;
constexpr int kLnMaxPer = 16;
constexpr int kMaxWindow = 31;
constexpr int kHeadDim = 128;

__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 tobf(float v) { return __float2bfloat16_rn(v); }

unsigned grid_for(size_t n) {
    const size_t b = (n + kThreads - 1) / kThreads;
    return static_cast<unsigned>(b < 65535 * 16 ? b : 65535 * 16);
}

__device__ double block_sum(double v, double* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    double s = 0;
    for (int i = 0; i < static_cast<int>(blockDim.x / 32); ++i) s += sh[i];
    return s;
}

__global__ void ln_mod_f32_kernel(const float* __restrict__ x, bf16* __restrict__ y, int D,
                                  const bf16* __restrict__ shift, const bf16* __restrict__ scale, float eps) {
    __shared__ double sh[kThreads / 32];
    const size_t row = blockIdx.x;
    const float* xr = x + row * D;
    float v[kLnMaxPer];
    double s = 0.0;
    int k = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x, ++k) {
        v[k] = xr[i];
        s += v[k];
    }
    const double mean = block_sum(s, sh) / D;
    double q = 0.0;
    k = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x, ++k) {
        const double d = v[k] - mean;
        q += d * d;
    }
    const double var = block_sum(q, sh) / D;
    const float rstd = 1.0f / sqrtf(static_cast<float>(var) + eps);
    const float mean_f = static_cast<float>(mean);
    bf16* yr = y + row * D;
    k = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x, ++k) {
        const float n = __fmul_rn(__fsub_rn(v[k], mean_f), rstd);
        const float t = __fmul_rn(n, __fadd_rn(1.0f, bf(scale[i])));
        yr[i] = tobf(__fadd_rn(t, bf(shift[i])));
    }
}

__global__ void gated_add_kernel(float* __restrict__ x, const bf16* __restrict__ y, const bf16* __restrict__ gate,
                                 const float* __restrict__ bias, size_t n, int D) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int d = static_cast<int>(i % D);
        float v = __fadd_rn(x[i], __fmul_rn(bf(y[i]), bf(gate[d])));
        if (bias) v = __fadd_rn(v, bias[d]);
        x[i] = v;
    }
}

__global__ void bridge_add_kernel(float* __restrict__ x, const bf16* __restrict__ y, const bf16* __restrict__ bias,
                                  size_t n, int D) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        x[i] = __fadd_rn(__fadd_rn(x[i], bf(y[i])), bf(bias[i % D]));
}

// One block of 128 threads per (query token, head). Each warp takes every fourth key of the neighbourhood and
// reduces its 128-term dot product (4 elements per lane); then the softmax over the window and, per thread
// one output element, the weighted sum of the values in float32.
__global__ void __launch_bounds__(kHeadDim) na2d_naive_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k,
                                                              const bf16* __restrict__ v, int64_t ld,
                                                              bf16* __restrict__ out, int64_t ld_out, int h, int w,
                                                              int win, float scale) {
    __shared__ float qs[kHeadDim];
    __shared__ float sc[kMaxWindow * kMaxWindow];
    __shared__ float red[kHeadDim / 32];
    const int tok = blockIdx.x, head = blockIdx.y, t = threadIdx.x, lane = t % 32, warp = t / 32;
    const int qi = tok / w, qj = tok % w, r = win / 2;
    const int si = min(max(qi - r, 0), h - win), sj = min(max(qj - r, 0), w - win);
    const size_t hoff = static_cast<size_t>(head) * kHeadDim;
    qs[t] = bf(q[static_cast<size_t>(tok) * ld + hoff + t]);
    __syncthreads();
    const int n = win * win;
    for (int j = warp; j < n; j += kHeadDim / 32) {
        const int kt = (si + j / win) * w + sj + j % win;
        const bf16* kr = k + static_cast<size_t>(kt) * ld + hoff + lane * 4;
        float d = 0.f;
        for (int e = 0; e < 4; ++e) d = fmaf(qs[lane * 4 + e], bf(kr[e]), d);
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (lane == 0) sc[j] = d * scale;
    }
    __syncthreads();
    float m = -FLT_MAX;
    for (int j = t; j < n; j += kHeadDim) m = fmaxf(m, sc[j]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float s = 0.f;
    for (int j = t; j < n; j += kHeadDim) {
        const float e = expf(sc[j] - m);
        sc[j] = e;
        s += e;
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    s = (red[0] + red[1]) + (red[2] + red[3]);
    float acc = 0.f;
    for (int j = 0; j < n; ++j) {
        const int kt = (si + j / win) * w + sj + j % win;
        acc = fmaf(sc[j], bf(v[static_cast<size_t>(kt) * ld + hoff + t]), acc);
    }
    out[static_cast<size_t>(tok) * ld_out + hoff + t] = tobf(acc / s);
}

}  // namespace

void flash_ln_modulate(const float* x, bf16* y, int rows, int D, const bf16* shift, const bf16* scale, float eps,
                       cudaStream_t stream) {
    SRUP_REQUIRE(D <= kThreads * kLnMaxPer, "flash_ln_modulate: row too long");
    ln_mod_f32_kernel<<<rows, kThreads, 0, stream>>>(x, y, D, shift, scale, eps);
    SRUP_CHECK_LAUNCH();
}

void flash_gated_add(float* x, const bf16* y, const bf16* gate, const float* bias, int rows, int D,
                     cudaStream_t stream) {
    const size_t n = static_cast<size_t>(rows) * D;
    gated_add_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, y, gate, bias, n, D);
    SRUP_CHECK_LAUNCH();
}

void flash_bridge_add(float* x, const bf16* y, const bf16* bias, int rows, int D, cudaStream_t stream) {
    const size_t n = static_cast<size_t>(rows) * D;
    bridge_add_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, y, bias, n, D);
    SRUP_CHECK_LAUNCH();
}

void na2d_naive_bf16(const bf16* q, const bf16* k, const bf16* v, int64_t ld, bf16* out, int64_t ld_out, int h,
                     int w, int heads, int window, float scale, cudaStream_t stream) {
    SRUP_REQUIRE(window >= 1 && window % 2 == 1 && window <= kMaxWindow && window <= h && window <= w,
                 "na2d: the window must be odd, at most 31 and at most the grid's sides");
    dim3 grid(static_cast<unsigned>(h * w), static_cast<unsigned>(heads));
    na2d_naive_kernel<<<grid, kHeadDim, 0, stream>>>(q, k, v, ld, out, ld_out, h, w, window, scale);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
