#include "flash_kernels.h"

#include <cfloat>
#include <cmath>

#include "ln_rows.cuh"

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

// ln_mod_f32_kernel, and with kGated the gated_add_kernel before it, for rows of up to lnrows::kMaxD: one warp
// per row (see ln_rows.cuh), bit-identical to the two kernels run one after the other. With kGated the row is
// updated in x (x + y * gate, then + bias if given) and normalized from the registers.
template <bool kGated>
__global__ void __launch_bounds__(lnrows::kRowsPerBlock * 32, lnrows::kMinBlocks)
    ln_mod_f32_rows_kernel(float* __restrict__ x, const bf16* y, const bf16* __restrict__ gate,
                           const float* __restrict__ bias, bf16* h, int rows, int D,
                           const bf16* __restrict__ shift, const bf16* __restrict__ scale, float eps) {
    using namespace lnrows;
    const int row = blockIdx.x * kRowsPerBlock + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    float* xr = x + static_cast<size_t>(row) * D;
    const bf16* yr = kGated ? y + static_cast<size_t>(row) * D : nullptr;
    // y may be the same buffer as h: all of the row's y is read before anything is written
    float v[kVirtWarps][kPer];
    if (kGated) {
#pragma unroll
        for (int k = 0; k < kPer; ++k)
#pragma unroll
            for (int w = 0; w < kVirtWarps; ++w)
                if (elem(w, k, lane) < D) v[w][k] = bf(yr[elem(w, k, lane)]);
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
#pragma unroll
        for (int w = 0; w < kVirtWarps; ++w) {
            const int i = elem(w, k, lane);
            if (i < D) {
                float a = xr[i];
                if (kGated) {
                    a = __fadd_rn(a, __fmul_rn(v[w][k], bf(gate[i])));
                    if (bias) a = __fadd_rn(a, bias[i]);
                    xr[i] = a;
                }
                v[w][k] = a;
            }
        }
    }
    float mean_f, rstd;
    row_stats(v, D, lane, eps, mean_f, rstd);
    bf16* hr = h + static_cast<size_t>(row) * D;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
#pragma unroll
        for (int w = 0; w < kVirtWarps; ++w) {
            const int i = elem(w, k, lane);
            if (i < D) {
                const float n = __fmul_rn(__fsub_rn(v[w][k], mean_f), rstd);
                const float t = __fmul_rn(n, __fadd_rn(1.0f, bf(scale[i])));
                hr[i] = tobf(__fadd_rn(t, bf(shift[i])));
            }
        }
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

// The fast kernel, in the manner of FlashAttention-2. One block of 4 warps per (8 x 8 patch of queries, head); each
// warp owns 16 queries. The keys any query of the patch can see form a rectangle of at most (7 + window)^2 tokens
// (38 x 38), streamed through shared memory in chunks of 64 (rows of 256 bytes, 16-byte pieces swizzled against
// bank conflicts). Per chunk: S = Q K^T with mma.sync m16n8k16 (BF16 in, float32 accumulation) kept in registers,
// the window mask and the scale per element, the online softmax (running maximum and sum per row, float32), the
// probabilities rounded to BF16 straight into the A operand of O += P V. O / sum at the end, rounded to BF16. (The
// arithmetic of the reference's masked memory-efficient SDPA: float32 scores, BF16 probabilities into the second
// product, the sum of the float32 probabilities.)
namespace fna {
constexpr int kPatch = 8;            // query patch side
constexpr int kQ = kPatch * kPatch;  // 64 queries, 16 per warp
constexpr int kKeys = 64;            // keys per chunk
constexpr int kWarps = 4;
constexpr size_t kTileBytes = static_cast<size_t>(kKeys) * kHeadDim * 2;  // 16 KiB: K, V or Q
constexpr size_t kSmem = 2 * kTileBytes + 2 * kKeys * sizeof(int);
}  // namespace fna

__device__ __forceinline__ int win_start(int i, int n, int win) { return min(max(i - win / 2, 0), n - win); }

// byte offset of the 16-byte piece c (0..15) of row r in a swizzled [rows][128] BF16 tile
__device__ __forceinline__ uint32_t swz(int r, int c) { return static_cast<uint32_t>(r * 256 + ((c ^ (r & 7)) << 4)); }

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ uint4 stage_mma16(uint4 v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    return v;
#else
    auto cvt = [](uint32_t raw) -> uint32_t {
        __nv_bfloat162 b;
        *reinterpret_cast<uint32_t*>(&b) = raw;
        float2 f = __bfloat1622float2(b);
        f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
        f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
        __half2 h = __floats2half2_rn(f.x, f.y);
        return *reinterpret_cast<uint32_t*>(&h);
    };
    return make_uint4(cvt(v.x), cvt(v.y), cvt(v.z), cvt(v.w));
#endif
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}
__device__ __forceinline__ uint32_t pack_prob(float lo, float hi) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
#else
    __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
#endif
}

__global__ void __launch_bounds__(fna::kWarps * 32)
    na2d_fast_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v, int64_t ld,
                     bf16* __restrict__ out, int64_t ld_out, int h, int w, int win, float scale_log2) {
    using namespace fna;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* Ksm = smem;               // [64 keys][128], swizzled; Q's staging before the loop
    unsigned char* Vsm = smem + kTileBytes;  // [64 keys][128], swizzled
    int* key_r = reinterpret_cast<int*>(smem + 2 * kTileBytes);  // the chunk's key rows and columns
    int* key_c = key_r + kKeys;
    const uint32_t k_base = static_cast<uint32_t>(__cvta_generic_to_shared(Ksm));
    const uint32_t v_base = static_cast<uint32_t>(__cvta_generic_to_shared(Vsm));

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t4 = lane % 4;
    const int pw = (w + kPatch - 1) / kPatch;
    const int qi0 = (blockIdx.x / pw) * kPatch, qj0 = (blockIdx.x % pw) * kPatch;
    const size_t hoff = static_cast<size_t>(blockIdx.y) * kHeadDim;
    const int kr0 = win_start(qi0, h, win), kr1 = win_start(min(qi0 + kPatch - 1, h - 1), h, win) + win;
    const int kc0 = win_start(qj0, w, win), kc1 = win_start(min(qj0 + kPatch - 1, w - 1), w, win) + win;
    const int C = kc1 - kc0, nkeys = (kr1 - kr0) * C;
    const int nchunks = (nkeys + kKeys - 1) / kKeys;

    // Q staged in the K tile (zeros for queries outside the grid), then held as A fragments: 8 blocks of 16 dims
    for (int e = tid; e < kQ * 16; e += blockDim.x) {
        const int r = e / 16, c = e % 16;
        const int qi = qi0 + r / kPatch, qj = qj0 + r % kPatch;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (qi < h && qj < w)
            val = stage_mma16(*reinterpret_cast<const uint4*>(q + static_cast<size_t>(qi * w + qj) * ld + hoff + c * 8));
        *reinterpret_cast<uint4*>(Ksm + swz(r, c)) = val;
    }
    __syncthreads();
    uint32_t qa[8][4];
    {
        const int mrow = warp * 16 + (lane % 8) + ((lane / 8) & 1) * 8;
        for (int kb = 0; kb < 8; ++kb)
            ldsm_x4(k_base + swz(mrow, kb * 2 + (lane / 16)), qa[kb][0], qa[kb][1], qa[kb][2], qa[kb][3]);
    }

    // this thread's two rows (g and g + 8 of the warp's 16) and their windows
    int wi0[2], wj0[2];
    bool qvalid[2];
    for (int hr = 0; hr < 2; ++hr) {
        const int r = warp * 16 + g + hr * 8;
        const int qi = qi0 + r / kPatch, qj = qj0 + r % kPatch;
        qvalid[hr] = qi < h && qj < w;
        wi0[hr] = qvalid[hr] ? win_start(qi, h, win) : 0;
        wj0[hr] = qvalid[hr] ? win_start(qj, w, win) : 0;
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float o[16][4];
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;

    for (int ch = 0; ch < nchunks; ++ch) {
        __syncthreads();  // the previous chunk (or Q's staging) is no longer read
        for (int e = tid; e < kKeys * 16; e += blockDim.x) {
            const int r = e / 16, c = e % 16;
            const int u = ch * kKeys + r;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (u < nkeys) {
                const size_t tok = static_cast<size_t>(kr0 + u / C) * w + kc0 + u % C;
                kv = stage_mma16(*reinterpret_cast<const uint4*>(k + tok * ld + hoff + c * 8));
                vv = stage_mma16(*reinterpret_cast<const uint4*>(v + tok * ld + hoff + c * 8));
            }
            *reinterpret_cast<uint4*>(Ksm + swz(r, c)) = kv;
            *reinterpret_cast<uint4*>(Vsm + swz(r, c)) = vv;
        }
        if (tid < kKeys) {
            const int u = ch * kKeys + tid;
            key_r[tid] = u < nkeys ? kr0 + u / C : -1000000;  // a key past the end is in no window
            key_c[tid] = u < nkeys ? kc0 + u % C : -1000000;
        }
        __syncthreads();

        // S = Q K^T: 8 tiles of 8 keys
        float s[8][4];
        for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
        for (int nt = 0; nt < 8; ++nt) {
            const int krow = nt * 8 + (lane % 8);
            for (int kb2 = 0; kb2 < 4; ++kb2) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4(k_base + swz(krow, kb2 * 4 + lane / 8), b0, b1, b2, b3);
                mma16816(s[nt], qa[2 * kb2], b0, b1);
                mma16816(s[nt], qa[2 * kb2 + 1], b2, b3);
            }
        }
        // mask, scale (in log2 units) and the online softmax of rows g (hr 0: s[..][0..1]) and g + 8 (s[..][2..3])
        for (int hr = 0; hr < 2; ++hr) {
            float mx = -INFINITY;
            for (int nt = 0; nt < 8; ++nt)
                for (int e = 0; e < 2; ++e) {
                    const int key = nt * 8 + 2 * t4 + e;
                    const int ki = key_r[key], kj = key_c[key];
                    const bool ok = qvalid[hr] && ki >= wi0[hr] && ki < wi0[hr] + win && kj >= wj0[hr] &&
                                    kj < wj0[hr] + win;
                    float& x = s[nt][hr * 2 + e];
                    x = ok ? x * scale_log2 : -INFINITY;
                    mx = fmaxf(mx, x);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mnew = fmaxf(m[hr], mx);
            const float alpha = mnew == -INFINITY ? 1.f : exp2f(m[hr] - mnew);
            float rs = 0.f;
            for (int nt = 0; nt < 8; ++nt)
                for (int e = 0; e < 2; ++e) {
                    float& x = s[nt][hr * 2 + e];
                    x = mnew == -INFINITY ? 0.f : exp2f(x - mnew);
                    rs += x;
                }
            l[hr] = l[hr] * alpha + rs;
            m[hr] = mnew;
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][hr * 2] *= alpha;
                o[dt][hr * 2 + 1] *= alpha;
            }
        }
        // O += P V: P's A fragments come straight from the score registers
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t pa[4];
            pa[0] = pack_prob(s[2 * kb][0], s[2 * kb][1]);
            pa[1] = pack_prob(s[2 * kb][2], s[2 * kb][3]);
            pa[2] = pack_prob(s[2 * kb + 1][0], s[2 * kb + 1][1]);
            pa[3] = pack_prob(s[2 * kb + 1][2], s[2 * kb + 1][3]);
            const int vrow = kb * 16 + (lane % 8) + ((lane / 8) & 1) * 8;
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(v_base + swz(vrow, dp * 2 + lane / 16), b0, b1, b2, b3);
                mma16816(o[2 * dp], pa, b0, b1);
                mma16816(o[2 * dp + 1], pa, b2, b3);
            }
        }
    }
    // the sums of the row's four threads, then O / sum
    for (int hr = 0; hr < 2; ++hr) {
        l[hr] += __shfl_xor_sync(0xffffffffu, l[hr], 1);
        l[hr] += __shfl_xor_sync(0xffffffffu, l[hr], 2);
        if (!qvalid[hr]) continue;
        const int r = warp * 16 + g + hr * 8;
        const int qi = qi0 + r / kPatch, qj = qj0 + r % kPatch;
        const float inv = 1.f / l[hr];
        bf16* dst = out + static_cast<size_t>(qi * w + qj) * ld_out + hoff + 2 * t4;
        for (int dt = 0; dt < 16; ++dt)
            *reinterpret_cast<__nv_bfloat162*>(dst + dt * 8) =
                __floats2bfloat162_rn(o[dt][hr * 2] * inv, o[dt][hr * 2 + 1] * inv);
    }
}

}  // namespace

void flash_ln_modulate(const float* x, bf16* y, int rows, int D, const bf16* shift, const bf16* scale, float eps,
                       cudaStream_t stream) {
    SRUP_REQUIRE(D <= kThreads * kLnMaxPer, "flash_ln_modulate: row too long");
    if (D <= lnrows::kMaxD) {
        const unsigned blocks = static_cast<unsigned>((rows + lnrows::kRowsPerBlock - 1) / lnrows::kRowsPerBlock);
        ln_mod_f32_rows_kernel<false><<<blocks, lnrows::kRowsPerBlock * 32, 0, stream>>>(
            const_cast<float*>(x), nullptr, nullptr, nullptr, y, rows, D, shift, scale, eps);
    } else {
        ln_mod_f32_kernel<<<rows, kThreads, 0, stream>>>(x, y, D, shift, scale, eps);
    }
    SRUP_CHECK_LAUNCH();
}

void flash_gated_add(float* x, const bf16* y, const bf16* gate, const float* bias, int rows, int D,
                     cudaStream_t stream) {
    const size_t n = static_cast<size_t>(rows) * D;
    gated_add_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, y, gate, bias, n, D);
    SRUP_CHECK_LAUNCH();
}

void flash_gated_add_ln_modulate(float* x, const bf16* y, const bf16* gate, const float* bias, bf16* h, int rows,
                                 int D, const bf16* shift, const bf16* scale, float eps, cudaStream_t stream) {
    if (D > lnrows::kMaxD) {
        flash_gated_add(x, y, gate, bias, rows, D, stream);
        flash_ln_modulate(x, h, rows, D, shift, scale, eps, stream);
        return;
    }
    const unsigned blocks = static_cast<unsigned>((rows + lnrows::kRowsPerBlock - 1) / lnrows::kRowsPerBlock);
    ln_mod_f32_rows_kernel<true><<<blocks, lnrows::kRowsPerBlock * 32, 0, stream>>>(x, y, gate, bias, h, rows, D,
                                                                                    shift, scale, eps);
    SRUP_CHECK_LAUNCH();
}

void flash_bridge_add(float* x, const bf16* y, const bf16* bias, int rows, int D, cudaStream_t stream) {
    const size_t n = static_cast<size_t>(rows) * D;
    bridge_add_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, y, bias, n, D);
    SRUP_CHECK_LAUNCH();
}

void na2d_fast_bf16(const bf16* q, const bf16* k, const bf16* v, int64_t ld, bf16* out, int64_t ld_out, int h,
                    int w, int heads, int window, float scale, cudaStream_t stream) {
    SRUP_REQUIRE(window >= 1 && window % 2 == 1 && window <= kMaxWindow && window <= h && window <= w,
                 "na2d: the window must be odd, at most 31 and at most the grid's sides");
    SRUP_REQUIRE(ld % 8 == 0 && ld_out % 2 == 0, "na2d: rows must be 16-byte aligned");
    static_assert(fna::kSmem <= 48 * 1024, "within the default dynamic shared memory: no attribute to set");
    const int patches = ((h + fna::kPatch - 1) / fna::kPatch) * ((w + fna::kPatch - 1) / fna::kPatch);
    dim3 grid(static_cast<unsigned>(patches), static_cast<unsigned>(heads));
    na2d_fast_kernel<<<grid, fna::kWarps * 32, fna::kSmem, stream>>>(q, k, v, ld, out, ld_out, h, w, window,
                                                                    scale * 1.4426950408889634f);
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
