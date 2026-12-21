#include "kernels.h"

#include <algorithm>
#include <cfloat>

namespace srup {

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

__global__ void gn_coef_kernel(const double* __restrict__ mean_g, const double* __restrict__ var_g, int C, int cg,
                               float eps, const float* __restrict__ gamma, const float* __restrict__ beta,
                               float* __restrict__ a, float* __restrict__ b) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int g = c / cg;
    float mean = static_cast<float>(mean_g[g]);
    float var = static_cast<float>(var_g[g]);
    float rstd = 1.0f / sqrtf(var + eps);
    float sc = rstd * gamma[c];
    a[c] = sc;
    b[c] = fmaf(-sc, mean, beta[c]);
}

__device__ __forceinline__ void load8(const bf16* x, size_t i, float* v) {
    uint4 raw = reinterpret_cast<const uint4*>(x)[i];
    const bf16* p = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(p[k]);
}
__device__ __forceinline__ void load8(const f16* x, size_t i, float* v) {
    uint4 raw = reinterpret_cast<const uint4*>(x)[i];
    const f16* p = reinterpret_cast<const f16*>(&raw);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __half2float(p[k]);
}
template <typename O>
__device__ __forceinline__ O to16(float v);
template <>
__device__ __forceinline__ bf16 to16<bf16>(float v) { return __float2bfloat16(v); }
template <>
__device__ __forceinline__ f16 to16<f16>(float v) { return __float2half_rn(v); }
__device__ __forceinline__ float from16(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float from16(f16 v) { return __half2float(v); }
__device__ __forceinline__ void load8(const float* x, size_t i, float* v) {
    float4 a = reinterpret_cast<const float4*>(x)[2 * i], b = reinterpret_cast<const float4*>(x)[2 * i + 1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

// ---- GroupNorm statistics in one read of the input ----
// Block b owns pixels [b*chunk, (b+1)*chunk); each thread owns 8 channels of every rows-th pixel of the chunk. Per
// channel the block uses one shift K (the chunk's first value), and each thread sums d = x - K and d^2 as float-float
// pairs (error-free transformations, about 2^-46 relative), so nothing is lost to cancellation. The block adds its
// threads' sums in double, turns them into (count, mean, M2), and the blocks and channels of a group are merged in
// double (gn_merge_kernel). Every order is fixed (deterministic); the result is the double two-pass mean and
// variance to within about 1e-14 relative.
constexpr int kGnTargetBlocks = 1024;

__device__ __forceinline__ void two_sum(float a, float b, float& s, float& e) {
    s = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
}

template <typename T>
__global__ void __launch_bounds__(kThreads) gn_moments_kernel(const T* __restrict__ x, int hw, int C, int chunk,
                                                              double* __restrict__ part, double* __restrict__ part_n) {
    const int tpp = C / 8, rows = kThreads / tpp;
    const int t = threadIdx.x, c8 = t % tpp, r = t / tpp;
    const int p0 = blockIdx.x * chunk, p1 = min(hw, p0 + chunk);
    float K[8];
    load8(x, static_cast<size_t>(p0) * tpp + c8, K);
    float s1h[8], s1l[8], s2h[8], s2l[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) s1h[k] = s1l[k] = s2h[k] = s2l[k] = 0.f;
    for (int p = p0 + r; p < p1; p += rows) {
        float v[8];
        load8(x, static_cast<size_t>(p) * tpp + c8, v);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float dh, dl, s, e;
            two_sum(v[k], -K[k], dh, dl);  // dh + dl = v - K exactly
            two_sum(s1h[k], dh, s, e);
            s1h[k] = s;
            s1l[k] = __fadd_rn(s1l[k], __fadd_rn(e, dl));
            const float q = __fmul_rn(dh, dh);
            float qe = __fmaf_rn(dh, dh, -q);              // dh^2 = q + qe exactly
            qe = __fmaf_rn(__fmul_rn(2.f, dh), dl, qe);     // + 2 dh dl (dl^2 is below 2^-48 of d^2)
            two_sum(s2h[k], q, s, e);
            s2h[k] = s;
            s2l[k] = __fadd_rn(s2l[k], __fadd_rn(e, qe));
        }
    }
    extern __shared__ double sh[];  // S1[rows][C], S2[rows][C], then K[C] as float
    double* sh1 = sh;
    double* sh2 = sh + static_cast<size_t>(rows) * C;
    float* shk = reinterpret_cast<float*>(sh2 + static_cast<size_t>(rows) * C);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        sh1[r * C + c8 * 8 + k] = static_cast<double>(s1h[k]) + static_cast<double>(s1l[k]);
        sh2[r * C + c8 * 8 + k] = static_cast<double>(s2h[k]) + static_cast<double>(s2l[k]);
        if (r == 0) shk[c8 * 8 + k] = K[k];
    }
    __syncthreads();
    // one thread per channel adds the rows in a fixed order and writes the block's (mean, M2)
    const double n = static_cast<double>(p1 - p0);
    for (int c = t; c < C; c += kThreads) {
        double a = 0.0, q = 0.0;
        for (int rr = 0; rr < rows; ++rr) a += sh1[rr * C + c], q += sh2[rr * C + c];
        const double m = a / n;
        part[(static_cast<size_t>(blockIdx.x) * C + c) * 2] = static_cast<double>(shk[c]) + m;
        part[(static_cast<size_t>(blockIdx.x) * C + c) * 2 + 1] = q - a * m;
    }
    if (t == 0) part_n[blockIdx.x] = n;
}

// One block per group: the blocks' (count, mean, M2) of the group's channels, as sums shifted by the group's first
// mean (count, sum of count*(mean-K), sum of M2 + count*(mean-K)^2), added in a fixed order.
__global__ void gn_merge_kernel(const double* __restrict__ part, const double* __restrict__ part_n, int nblk, int C,
                                int cg, double* __restrict__ mean_g, double* __restrict__ var_g) {
    const int g = blockIdx.x, t = threadIdx.x;
    const double K = part[static_cast<size_t>(g) * cg * 2];
    double n = 0.0, s1 = 0.0, s2 = 0.0;
    for (int i = t; i < nblk * cg; i += kThreads) {
        const int b = i / cg, c = g * cg + i % cg;
        const size_t j = (static_cast<size_t>(b) * C + c) * 2;
        const double nb = part_n[b], d = part[j] - K;
        n += nb;
        s1 = fma(nb, d, s1);
        s2 += fma(nb * d, d, part[j + 1]);
    }
    __shared__ double sn[kThreads], s1s[kThreads], s2s[kThreads];
    sn[t] = n, s1s[t] = s1, s2s[t] = s2;
    __syncthreads();
    for (int o = kThreads / 2; o > 0; o >>= 1) {
        if (t < o) sn[t] += sn[t + o], s1s[t] += s1s[t + o], s2s[t] += s2s[t + o];
        __syncthreads();
    }
    if (t == 0) {
        const double m = s1s[0] / sn[0];
        mean_g[g] = K + m;
        var_g[g] = fmax(s2s[0] - s1s[0] * m, 0.0) / sn[0];
    }
}

template <GnAct Act, typename T, typename O = bf16>
__global__ void gn_apply_kernel(const T* __restrict__ x, O* __restrict__ y, size_t n8, int C,
                                const float* __restrict__ a, const float* __restrict__ b) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i >= n8) return;
    const int c0 = static_cast<int>((i * 8) % C);
    float v[8];
    load8(x, i, v);
    uint4 outraw;
    O* o = reinterpret_cast<O*>(&outraw);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float t = fmaf(v[k], a[c0 + k], b[c0 + k]);
        if constexpr (Act == GnAct::Silu) t = silu_f(t);
        if constexpr (Act == GnAct::SiluRounded) t = silu_f(from16(to16<O>(t)));
        o[k] = to16<O>(t);
    }
    reinterpret_cast<uint4*>(y)[i] = outraw;
}

template <typename T>
__global__ void add_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out, size_t n8) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i >= n8) return;
    uint4 ra = reinterpret_cast<const uint4*>(a)[i];
    uint4 rb = reinterpret_cast<const uint4*>(b)[i];
    const T* va = reinterpret_cast<const T*>(&ra);
    const T* vb = reinterpret_cast<const T*>(&rb);
    uint4 ro;
    T* vo = reinterpret_cast<T*>(&ro);
#pragma unroll
    for (int k = 0; k < 8; ++k) vo[k] = to16<T>(from16(va[k]) + from16(vb[k]));
    reinterpret_cast<uint4*>(out)[i] = ro;
}

// Softmax of long rows without holding them in registers: max, then exp written back with the sum, then the scaled
// values. The BF16 output overwrites the row's start, so it is written in chunks of blockDim values, each read in
// full before any of it is written (chunk c's output bytes end where chunk c + 1's input begins, or below).
// OUT: 0 float32 in place, 1 BF16 at the row's start (row stride 2L), 2 FP16 likewise, scaled by kSoftmaxScaleF16
// (the probabilities of 16384 tokens average 6.1e-5, FP16's smallest normal number: scaled, they keep FP16's full
// precision down to 3.7e-9)
template <int OUT>
__global__ void softmax_long_kernel(float* __restrict__ s, int L) {
    float* row = s + static_cast<size_t>(blockIdx.x) * L;
    __shared__ float red[32];
    float m = -FLT_MAX;
    for (int j = threadIdx.x; j < L; j += blockDim.x) m = fmaxf(m, row[j]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = -FLT_MAX;
    for (int w = 0; w < (blockDim.x >> 5); ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        const float e = expf(row[j] - m);
        row[j] = e;
        sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int w = 0; w < (blockDim.x >> 5); ++w) sum += red[w];
    const float inv = 1.0f / sum;
    for (int base = 0; base < L; base += blockDim.x) {
        const int j = base + threadIdx.x;
        const float v = j < L ? row[j] * inv : 0.0f;
        __syncthreads();
        if (j < L) {
            if constexpr (OUT == 1) reinterpret_cast<bf16*>(row)[j] = __float2bfloat16(v);
            else if constexpr (OUT == 2) reinterpret_cast<f16*>(row)[j] = __float2half_rn(v * kSoftmaxScaleF16);
            else row[j] = v;
        }
    }
}

template <int PER_THREAD, int OUT>
__global__ void softmax_inplace_kernel(float* __restrict__ s, int L) {
    float* row = s + static_cast<size_t>(blockIdx.x) * L;
    float v[PER_THREAD];
    float m = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
        int j = threadIdx.x + k * blockDim.x;
        v[k] = j < L ? row[j] : -FLT_MAX;
        m = fmaxf(m, v[k]);
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = -FLT_MAX;
    for (int w = 0; w < (blockDim.x >> 5); ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < PER_THREAD; ++k) {
        int j = threadIdx.x + k * blockDim.x;
        v[k] = j < L ? expf(v[k] - m) : 0.0f;
        sum += v[k];
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int w = 0; w < (blockDim.x >> 5); ++w) sum += red[w];
    const float inv = 1.0f / sum;
    __syncthreads();  // every thread has read its scores before the row is overwritten
    if constexpr (OUT == 1) {
        bf16* out = reinterpret_cast<bf16*>(row);
#pragma unroll
        for (int k = 0; k < PER_THREAD; ++k) {
            int j = threadIdx.x + k * blockDim.x;
            if (j < L) out[j] = __float2bfloat16(v[k] * inv);
        }
    } else if constexpr (OUT == 2) {
        f16* out = reinterpret_cast<f16*>(row);
#pragma unroll
        for (int k = 0; k < PER_THREAD; ++k) {
            int j = threadIdx.x + k * blockDim.x;
            if (j < L) out[j] = __float2half_rn(v[k] * inv * kSoftmaxScaleF16);
        }
    } else {
#pragma unroll
        for (int k = 0; k < PER_THREAD; ++k) {
            int j = threadIdx.x + k * blockDim.x;
            if (j < L) row[j] = v[k] * inv;
        }
    }
}

__global__ void pixels_to_vae_kernel(const float* __restrict__ rgb, bf16* __restrict__ out, int HW) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= HW) return;
    uint4 ro = make_uint4(0, 0, 0, 0);
    bf16* o = reinterpret_cast<bf16*>(&ro);
    for (int c = 0; c < 3; ++c) o[c] = __float2bfloat16(rgb[static_cast<size_t>(c) * HW + p] * 2.0f - 1.0f);
    reinterpret_cast<uint4*>(out)[p] = ro;
}

__global__ void pixels_to_vae_split_kernel(const float* __restrict__ rgb, bf16* __restrict__ out, int HW) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= HW) return;
    uint4 ro = make_uint4(0, 0, 0, 0);
    bf16* o = reinterpret_cast<bf16*>(&ro);
    for (int c = 0; c < 3; ++c) {
        const float v = rgb[static_cast<size_t>(c) * HW + p] * 2.0f - 1.0f;
        o[c] = __float2bfloat16(v);
        o[3 + c] = __float2bfloat16(v - __bfloat162float(o[c]));
    }
    reinterpret_cast<uint4*>(out)[p] = ro;
}

__global__ void moments_kernel(const bf16* __restrict__ m, bf16* __restrict__ mode, float* __restrict__ lq, int hw,
                               float scaling) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // over 16 * hw
    if (i >= 16 * hw) return;
    int c = i / hw, p = i % hw;
    bf16 v = m[static_cast<size_t>(p) * 32 + c];
    mode[i] = v;
    lq[i] = __bfloat162float(v) * scaling;
}

__global__ void latent_to_dec_kernel(const float* __restrict__ z, bf16* __restrict__ out, int hw, float scaling) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // over hw * 16, output order
    if (i >= 16 * hw) return;
    int p = i / 16, c = i % 16;
    out[i] = __float2bfloat16(z[static_cast<size_t>(c) * hw + p] / scaling);
}

__global__ void dec_out_kernel(const bf16* __restrict__ x, int cpad, float* __restrict__ rgb, int HW) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // over 3 * HW planar
    if (i >= 3 * HW) return;
    int c = i / HW, p = i % HW;
    float v = __bfloat162float(x[static_cast<size_t>(p) * cpad + c]);
    v = fminf(fmaxf(v, -1.0f), 1.0f);
    rgb[i] = (v + 1.0f) * 0.5f;
}

__global__ void planar_to_nhwc_kernel(const float* __restrict__ x, bf16* __restrict__ y, int C, int HW, int cpad) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i >= static_cast<size_t>(HW) * cpad) return;
    int c = static_cast<int>(i % cpad);
    size_t p = i / cpad;
    y[i] = c < C ? __float2bfloat16(x[static_cast<size_t>(c) * HW + p]) : __float2bfloat16(0.0f);
}

inline unsigned blocks_for(size_t n, int t = kThreads) { return static_cast<unsigned>((n + t - 1) / t); }

}  // namespace

namespace {
template <typename T>
void group_norm_stats_t(const T* x, int hw, int C, int groups, float eps, const float* gamma, const float* beta,
                        GroupNormScratch& s, cudaStream_t stream) {
    SRUP_REQUIRE(C % groups == 0 && C % 8 == 0 && C / 8 <= kThreads && kThreads % (C / 8) == 0,
                 "group_norm: bad channel count");
    const int cg = C / groups;
    const int rows = kThreads / (C / 8);
    // at least 8 pixels per thread, at most about kGnTargetBlocks blocks
    int chunk = std::max((hw + kGnTargetBlocks - 1) / kGnTargetBlocks, 8 * rows);
    chunk = (chunk + rows - 1) / rows * rows;
    const int nblk = (hw + chunk - 1) / chunk;
    const size_t part_doubles = static_cast<size_t>(nblk) * C * 2 + nblk + 2 * groups;
    s.partial.ensure(part_doubles * sizeof(double));
    s.coef.ensure(2 * C * sizeof(float));
    double* part = s.partial.as<double>();
    double* part_n = part + static_cast<size_t>(nblk) * C * 2;
    double* mean_g = part_n + nblk;
    double* var_g = mean_g + groups;
    const size_t shmem = static_cast<size_t>(rows) * C * 2 * sizeof(double) + C * sizeof(float);
    gn_moments_kernel<T><<<nblk, kThreads, shmem, stream>>>(x, hw, C, chunk, part, part_n);
    gn_merge_kernel<<<groups, kThreads, 0, stream>>>(part, part_n, nblk, C, cg, mean_g, var_g);
    float* a = s.coef.as<float>();
    float* b = a + C;
    gn_coef_kernel<<<blocks_for(C), kThreads, 0, stream>>>(mean_g, var_g, C, cg, eps, gamma, beta, a, b);
    SRUP_CHECK_LAUNCH();
}

template <typename T, typename O>
void group_norm_apply_t(const T* x, O* y, int hw, int C, GnAct act, GroupNormScratch& s, cudaStream_t stream) {
    const float* a = s.coef.as<float>();
    const float* b = a + C;
    const size_t n8 = static_cast<size_t>(hw) * C / 8;
    switch (act) {
        case GnAct::None: gn_apply_kernel<GnAct::None, T, O><<<blocks_for(n8), kThreads, 0, stream>>>(x, y, n8, C, a, b); break;
        case GnAct::Silu: gn_apply_kernel<GnAct::Silu, T, O><<<blocks_for(n8), kThreads, 0, stream>>>(x, y, n8, C, a, b); break;
        case GnAct::SiluRounded:
            gn_apply_kernel<GnAct::SiluRounded, T, O><<<blocks_for(n8), kThreads, 0, stream>>>(x, y, n8, C, a, b);
            break;
    }
    SRUP_CHECK_LAUNCH();
}

__global__ void add_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
                               size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[i] = __fadd_rn(a[i], b[i]);
}

template <typename B>
__global__ void bias_residual_kernel(const float* __restrict__ y, const B* __restrict__ bias,
                                     const float* __restrict__ res, float* __restrict__ out, size_t n, int C) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[i] = __fadd_rn(__fadd_rn(y[i], from16(bias[i % C])), res[i]);
}

// ---- FP16 VAE path: conversions ----
// The encoder's input, 2x - 1 rounded once from float32 to FP16 (never through BF16: the BF16 path's rounding copies
// the reference's BF16 VAE, the FP16 path keeps the picture's precision).
__global__ void pixels_to_vae_f16_kernel(const float* __restrict__ rgb, f16* __restrict__ out, int HW) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= HW) return;
    uint4 ro = make_uint4(0, 0, 0, 0);
    f16* o = reinterpret_cast<f16*>(&ro);
    for (int c = 0; c < 3; ++c) o[c] = __float2half_rn(rgb[static_cast<size_t>(c) * HW + p] * 2.0f - 1.0f);
    reinterpret_cast<uint4*>(out)[p] = ro;
}
__global__ void pixels_to_vae_split_f16_kernel(const float* __restrict__ rgb, f16* __restrict__ out, int HW) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= HW) return;
    uint4 ro = make_uint4(0, 0, 0, 0);
    f16* o = reinterpret_cast<f16*>(&ro);
    for (int c = 0; c < 3; ++c) {
        const float v = rgb[static_cast<size_t>(c) * HW + p] * 2.0f - 1.0f;
        o[c] = __float2half_rn(v);
        o[3 + c] = __float2half_rn(v - __half2float(o[c]));
    }
    reinterpret_cast<uint4*>(out)[p] = ro;
}
// The decoder's input, z / scaling rounded once from float32 to FP16.
__global__ void latent_to_dec_f16_kernel(const float* __restrict__ z, f16* __restrict__ out, int hw, float scaling) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16 * hw) return;
    int p = i / 16, c = i % 16;
    out[i] = __float2half_rn(z[static_cast<size_t>(c) * hw + p] / scaling);
}
__global__ void dec_out_f16_kernel(const f16* __restrict__ x, int cpad, float* __restrict__ rgb, int HW) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * HW) return;
    int c = i / HW, p = i % HW;
    float v = __half2float(x[static_cast<size_t>(p) * cpad + c]);
    v = fminf(fmaxf(v, -1.0f), 1.0f);
    rgb[i] = (v + 1.0f) * 0.5f;
}
__global__ void dec_out_f16_planar_kernel(const f16* __restrict__ x, int cpad, f16* __restrict__ out, int HW) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * HW) return;
    int c = i / HW, p = i % HW;
    out[i] = __float2half_rn(fminf(fmaxf(__half2float(x[static_cast<size_t>(p) * cpad + c]), -1.0f), 1.0f));
}
__global__ void f32_to_f16_kernel(const float* __restrict__ x, f16* __restrict__ y, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        y[i] = __float2half_rn(x[i]);
}
// counts values that are not finite (NaN or infinity)
__global__ void count_nonfinite_kernel(const uint16_t* __restrict__ x, size_t n, bool is_f16,
                                       unsigned long long* __restrict__ count) {
    unsigned long long c = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint16_t b = x[i];
        c += is_f16 ? ((b & 0x7c00u) == 0x7c00u) : ((b & 0x7f80u) == 0x7f80u);
    }
    if (c) atomicAdd(count, c);
}
__global__ void count_nonfinite32_kernel(const float* __restrict__ x, size_t n, unsigned long long* __restrict__ count) {
    unsigned long long c = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        c += !isfinite(x[i]);
    if (c) atomicAdd(count, c);
}

__global__ void moments_f32_kernel(const float* __restrict__ m, bf16* __restrict__ mode, float* __restrict__ lq,
                                   int hw, float scaling) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // over 16 * hw
    if (i >= 16 * hw) return;
    int c = i / hw, p = i % hw;
    float v = m[static_cast<size_t>(p) * 32 + c];
    mode[i] = __float2bfloat16(v);
    lq[i] = __fmul_rn(v, scaling);
}

unsigned grid_stride_blocks(size_t n) {
    const size_t b = (n + kThreads - 1) / kThreads;
    return static_cast<unsigned>(b < 65535u * 8 ? b : 65535u * 8);
}
}  // namespace

void group_norm(const bf16* x, bf16* y, int hw, int C, int groups, float eps, const float* gamma, const float* beta,
                GnAct act, GroupNormScratch& s, cudaStream_t stream) {
    group_norm_stats_t(x, hw, C, groups, eps, gamma, beta, s, stream);
    group_norm_apply_t(x, y, hw, C, act, s, stream);
}

void group_norm(const float* x, bf16* y, int hw, int C, int groups, float eps, const float* gamma, const float* beta,
                GnAct act, GroupNormScratch& s, cudaStream_t stream) {
    group_norm_stats_t(x, hw, C, groups, eps, gamma, beta, s, stream);
    group_norm_apply_t(x, y, hw, C, act, s, stream);
}

void group_norm_stats(const bf16* x, int hw, int C, int groups, float eps, const float* gamma, const float* beta,
                      GroupNormScratch& s, cudaStream_t stream) {
    group_norm_stats_t(x, hw, C, groups, eps, gamma, beta, s, stream);
}
void group_norm_stats(const float* x, int hw, int C, int groups, float eps, const float* gamma, const float* beta,
                      GroupNormScratch& s, cudaStream_t stream) {
    group_norm_stats_t(x, hw, C, groups, eps, gamma, beta, s, stream);
}
void group_norm_apply(const bf16* x, bf16* y, int hw, int C, GnAct act, GroupNormScratch& s, cudaStream_t stream) {
    group_norm_apply_t(x, y, hw, C, act, s, stream);
}
void group_norm_apply(const float* x, bf16* y, int hw, int C, GnAct act, GroupNormScratch& s, cudaStream_t stream) {
    group_norm_apply_t(x, y, hw, C, act, s, stream);
}
void group_norm_stats(const f16* x, int hw, int C, int groups, float eps, const float* gamma, const float* beta,
                      GroupNormScratch& s, cudaStream_t stream) {
    group_norm_stats_t(x, hw, C, groups, eps, gamma, beta, s, stream);
}
void group_norm_apply(const f16* x, f16* y, int hw, int C, GnAct act, GroupNormScratch& s, cudaStream_t stream) {
    group_norm_apply_t(x, y, hw, C, act, s, stream);
}
void group_norm_apply(const float* x, f16* y, int hw, int C, GnAct act, GroupNormScratch& s, cudaStream_t stream) {
    group_norm_apply_t(x, y, hw, C, act, s, stream);
}

void add_f16(const f16* a, const f16* b, f16* out, size_t n, cudaStream_t stream) {
    SRUP_REQUIRE(n % 8 == 0, "add_f16: size must be a multiple of 8");
    add_kernel<<<blocks_for(n / 8), kThreads, 0, stream>>>(a, b, out, n / 8);
    SRUP_CHECK_LAUNCH();
}

void bias_residual_f32(const float* y, const f16* bias, const float* res, float* out, size_t n, int C,
                       cudaStream_t stream) {
    bias_residual_kernel<<<grid_stride_blocks(n), kThreads, 0, stream>>>(y, bias, res, out, n, C);
    SRUP_CHECK_LAUNCH();
}

void pixels_to_vae_input(const float* rgb, f16* out, int H, int W, cudaStream_t stream) {
    pixels_to_vae_f16_kernel<<<blocks_for(static_cast<size_t>(H) * W), kThreads, 0, stream>>>(rgb, out, H * W);
    SRUP_CHECK_LAUNCH();
}
void pixels_to_vae_input_split(const float* rgb, f16* out, int H, int W, cudaStream_t stream) {
    pixels_to_vae_split_f16_kernel<<<blocks_for(static_cast<size_t>(H) * W), kThreads, 0, stream>>>(rgb, out, H * W);
    SRUP_CHECK_LAUNCH();
}
void latent_to_decoder_input(const float* z, f16* out, int h, int w, float scaling, cudaStream_t stream) {
    latent_to_dec_f16_kernel<<<blocks_for(static_cast<size_t>(16) * h * w), kThreads, 0, stream>>>(z, out, h * w,
                                                                                                  scaling);
    SRUP_CHECK_LAUNCH();
}
void decoder_output_to_pixels(const f16* x, int cpad, float* rgb, int H, int W, cudaStream_t stream) {
    dec_out_f16_kernel<<<blocks_for(static_cast<size_t>(3) * H * W), kThreads, 0, stream>>>(x, cpad, rgb, H * W);
    SRUP_CHECK_LAUNCH();
}
void decoder_output_to_f16_planar(const f16* x, int cpad, f16* out, int H, int W, cudaStream_t stream) {
    dec_out_f16_planar_kernel<<<blocks_for(static_cast<size_t>(3) * H * W), kThreads, 0, stream>>>(x, cpad, out,
                                                                                                  H * W);
    SRUP_CHECK_LAUNCH();
}
void f32_to_f16(const float* x, f16* y, size_t n, cudaStream_t stream) {
    f32_to_f16_kernel<<<grid_stride_blocks(n), kThreads, 0, stream>>>(x, y, n);
    SRUP_CHECK_LAUNCH();
}
void count_nonfinite32(const float* x, size_t n, unsigned long long* d_count, cudaStream_t stream) {
    count_nonfinite32_kernel<<<grid_stride_blocks(n), kThreads, 0, stream>>>(x, n, d_count);
    SRUP_CHECK_LAUNCH();
}
void count_nonfinite16(const void* x, size_t n, bool is_f16, unsigned long long* d_count, cudaStream_t stream) {
    count_nonfinite_kernel<<<grid_stride_blocks(n), kThreads, 0, stream>>>(static_cast<const uint16_t*>(x), n, is_f16,
                                                                           d_count);
    SRUP_CHECK_LAUNCH();
}

void add_f32(const float* a, const float* b, float* out, size_t n, cudaStream_t stream) {
    add_f32_kernel<<<grid_stride_blocks(n), kThreads, 0, stream>>>(a, b, out, n);
    SRUP_CHECK_LAUNCH();
}

void bias_residual_f32(const float* y, const bf16* bias, const float* res, float* out, size_t n, int C,
                       cudaStream_t stream) {
    bias_residual_kernel<<<grid_stride_blocks(n), kThreads, 0, stream>>>(y, bias, res, out, n, C);
    SRUP_CHECK_LAUNCH();
}

void moments_to_latent(const float* moments, bf16* mode_planar, float* lq_planar, int h, int w, float scaling,
                       cudaStream_t stream) {
    moments_f32_kernel<<<blocks_for(static_cast<size_t>(16) * h * w), kThreads, 0, stream>>>(moments, mode_planar,
                                                                                            lq_planar, h * w, scaling);
    SRUP_CHECK_LAUNCH();
}

void add_bf16(const bf16* a, const bf16* b, bf16* out, size_t n, cudaStream_t stream) {
    SRUP_REQUIRE(n % 8 == 0, "add_bf16: size must be a multiple of 8");
    add_kernel<<<blocks_for(n / 8), kThreads, 0, stream>>>(a, b, out, n / 8);
    SRUP_CHECK_LAUNCH();
}

template <int OUT>
void softmax_launch(float* scores, int rows, int L, cudaStream_t stream) {
    const int threads = 512;
    const int per = (L + threads - 1) / threads;
    if (per <= 8) softmax_inplace_kernel<8, OUT><<<rows, threads, 0, stream>>>(scores, L);
    else if (per <= 16) softmax_inplace_kernel<16, OUT><<<rows, threads, 0, stream>>>(scores, L);
    else if (per <= 32) softmax_inplace_kernel<32, OUT><<<rows, threads, 0, stream>>>(scores, L);
    // rows above 16384: the VAE's mid-block attention of tiles above 1024 px (1152 px: 20736), with the row kept in
    // memory (48 values on each of 512 threads need more registers than a block may have)
    else if (L <= 1024 * 64) softmax_long_kernel<OUT><<<rows, 1024, 0, stream>>>(scores, L);
    else throw std::runtime_error("softmax_rows_inplace: row too long");
    SRUP_CHECK_LAUNCH();
}

void softmax_rows_inplace(float* scores, int rows, int L, cudaStream_t stream) {
    softmax_launch<1>(scores, rows, L, stream);
}

void softmax_rows_inplace_f16(float* scores, int rows, int L, cudaStream_t stream) {
    softmax_launch<2>(scores, rows, L, stream);
}

void softmax_rows_inplace_f32(float* scores, int rows, int L, cudaStream_t stream) {
    softmax_launch<0>(scores, rows, L, stream);
}

void pixels_to_vae_input(const float* rgb, bf16* out, int H, int W, cudaStream_t stream) {
    pixels_to_vae_kernel<<<blocks_for(static_cast<size_t>(H) * W), kThreads, 0, stream>>>(rgb, out, H * W);
    SRUP_CHECK_LAUNCH();
}

void pixels_to_vae_input_split(const float* rgb, bf16* out, int H, int W, cudaStream_t stream) {
    pixels_to_vae_split_kernel<<<blocks_for(static_cast<size_t>(H) * W), kThreads, 0, stream>>>(rgb, out, H * W);
    SRUP_CHECK_LAUNCH();
}

void moments_to_latent(const bf16* moments, bf16* mode_planar, float* lq_planar, int h, int w, float scaling,
                       cudaStream_t stream) {
    moments_kernel<<<blocks_for(static_cast<size_t>(16) * h * w), kThreads, 0, stream>>>(moments, mode_planar,
                                                                                        lq_planar, h * w, scaling);
    SRUP_CHECK_LAUNCH();
}

void latent_to_decoder_input(const float* z, bf16* out, int h, int w, float scaling, cudaStream_t stream) {
    latent_to_dec_kernel<<<blocks_for(static_cast<size_t>(16) * h * w), kThreads, 0, stream>>>(z, out, h * w, scaling);
    SRUP_CHECK_LAUNCH();
}

__global__ void dec_out_bf16_kernel(const bf16* __restrict__ x, int cpad, bf16* __restrict__ out, int HW) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // over 3 * HW planar
    if (i >= 3 * HW) return;
    int c = i / HW, p = i % HW;
    float v = __bfloat162float(x[static_cast<size_t>(p) * cpad + c]);
    out[i] = __float2bfloat16(fminf(fmaxf(v, -1.0f), 1.0f));
}

void decoder_output_to_bf16_planar(const bf16* x, int cpad, bf16* out, int H, int W, cudaStream_t stream) {
    dec_out_bf16_kernel<<<blocks_for(static_cast<size_t>(3) * H * W), kThreads, 0, stream>>>(x, cpad, out, H * W);
    SRUP_CHECK_LAUNCH();
}

void decoder_output_to_pixels(const bf16* x, int cpad, float* rgb, int H, int W, cudaStream_t stream) {
    dec_out_kernel<<<blocks_for(static_cast<size_t>(3) * H * W), kThreads, 0, stream>>>(x, cpad, rgb, H * W);
    SRUP_CHECK_LAUNCH();
}

void planar_f32_to_nhwc_bf16(const float* x, bf16* y, int C, int H, int W, int cpad, cudaStream_t stream) {
    planar_to_nhwc_kernel<<<blocks_for(static_cast<size_t>(H) * W * cpad), kThreads, 0, stream>>>(x, y, C, H * W,
                                                                                                cpad);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
