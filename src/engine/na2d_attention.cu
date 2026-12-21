#include "na2d_attention.h"

#include <algorithm>
#include <cmath>

#include <cuda_bf16.h>

namespace srup {

namespace {

constexpr int kHd = 128;        // head size
constexpr int kTileTok = 64;    // query and key tiles: 8 x 8 tokens
constexpr int kWarps = 4;       // tensor-core kernel: 16 query rows per warp
constexpr int kThreads = kWarps * 32;
constexpr int kMaxWin = 31;

__device__ __forceinline__ int win_start(int i, int r, int n, int win) { return min(max(i - r, 0), n - win); }
__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xff800000u); }  // (MSVC's INFINITY is not a constant nvcc takes)

// ---- naive (float32) -------------------------------------------------------------------------------------------

template <bool kMax>
__device__ float block_reduce(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) {
        const float u = __shfl_xor_sync(0xffffffffu, v, o);
        v = kMax ? fmaxf(v, u) : v + u;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = sh[0];
    for (int i = 1; i < static_cast<int>(blockDim.x >> 5); ++i) r = kMax ? fmaxf(r, sh[i]) : r + sh[i];
    return r;
}

// one block of 128 threads per (token, head); thread d owns dimension d of the output
__global__ void na2d_naive_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
                                  int64_t ld, bf16* __restrict__ out, int64_t ld_out, int h, int w, int win,
                                  float scale) {
    __shared__ float qs[kHd];
    __shared__ float sc[kMaxWin * kMaxWin];
    __shared__ float red[kWarps];
    const int tok = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int r = win / 2;
    const int ar = win_start(tok / w, r, h, win), ac = win_start(tok % w, r, w, win);
    qs[d] = __bfloat162float(q[tok * ld + head * kHd + d]);
    __syncthreads();
    const int n = win * win;
    for (int j = d; j < n; j += blockDim.x) {
        const int64_t kt = static_cast<int64_t>(ar + j / win) * w + ac + j % win;
        const bf16* kp = k + kt * ld + head * kHd;
        float s = 0.0f;
        for (int e = 0; e < kHd; ++e) s += qs[e] * __bfloat162float(kp[e]);
        sc[j] = s * scale;
    }
    __syncthreads();
    float m = neg_inf();
    for (int j = d; j < n; j += blockDim.x) m = fmaxf(m, sc[j]);
    m = block_reduce<true>(m, red);
    float l = 0.0f;
    for (int j = d; j < n; j += blockDim.x) {
        sc[j] = expf(sc[j] - m);
        l += sc[j];
    }
    l = block_reduce<false>(l, red);  // (its barriers also publish sc)
    float o = 0.0f;
    for (int j = 0; j < n; ++j) {
        const int64_t kt = static_cast<int64_t>(ar + j / win) * w + ac + j % win;
        o += sc[j] * __bfloat162float(v[kt * ld + head * kHd + d]);
    }
    out[tok * ld_out + head * kHd + d] = __float2bfloat16_rn(o / l);
}

// ---- tensor cores -------------------------------------------------------------------------------------------------
// One block of 4 warps per (8 x 8 query tile, head). The keys go through in 8 x 8 tiles too, only those the tile's
// windows touch (at most 5 x 5 for win 31); a per-element mask keeps each query's own window. Online softmax as in
// FlashAttention-2: mma.sync m16n8k16 (BF16 in, float32 accumulation), probabilities rounded to BF16 for P V.
// Shared memory: Q, K and V tiles of 64 tokens x 128 (16 KiB each); 16-byte chunks XOR-swizzled by row so that
// ldmatrix reads are free of bank conflicts. K of the next tile loads during P V, V during Q K^T.

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// element offset of chunk c (8 elements) of row t
__device__ __forceinline__ int swz(int t, int c) { return t * kHd + ((c ^ (t & 7)) << 3); }

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
    const int n = valid ? 16 : 0;  // 0: the 16 bytes are zero-filled, nothing is read
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// The 8 x 8 tokens of tile (tr, tc) of one head into rows 0..63 (token t at tile row t / 8, column t % 8); tokens
// outside the grid are zeros.
__device__ __forceinline__ void load_tile(bf16* sm, const bf16* base, int64_t ld, int tr, int tc, int h, int w,
                                          int tid) {
#pragma unroll
    for (int i = 0; i < kTileTok * kHd / 8 / kThreads; ++i) {
        const int q = tid + i * kThreads;
        const int t = q >> 4, c = q & 15;
        const int r = tr * 8 + (t >> 3), col = tc * 8 + (t & 7);
        const bool ok = r < h && col < w;
        const bf16* src = ok ? base + (static_cast<int64_t>(r) * w + col) * ld + c * 8 : base;
        cp_async16(smem_u32(sm + swz(t, c)), src, ok);
    }
}

__global__ void __launch_bounds__(kThreads, 2)
    na2d_tc_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v, int64_t ld,
                   bf16* __restrict__ out, int64_t ld_out, int h, int w, int win, float scale_log2) {
    __shared__ __align__(128) bf16 sQ[kTileTok * kHd];
    __shared__ __align__(128) bf16 sK[kTileTok * kHd];
    __shared__ __align__(128) bf16 sV[kTileTok * kHd];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tiles_w = (w + 7) >> 3;
    const int tr = blockIdx.x / tiles_w, tc = blockIdx.x % tiles_w, head = blockIdx.y;
    const int r = win >> 1;
    const bf16* qb = q + head * kHd;
    const bf16* kb = k + head * kHd;
    const bf16* vb = v + head * kHd;

    // the key tiles the windows of this query tile touch
    const int ar0 = win_start(tr * 8, r, h, win), ar1 = win_start(min(tr * 8 + 7, h - 1), r, h, win);
    const int ac0 = win_start(tc * 8, r, w, win), ac1 = win_start(min(tc * 8 + 7, w - 1), r, w, win);
    const int kr0 = ar0 >> 3, kc0 = ac0 >> 3;
    const int nkc = ((ac1 + win - 1) >> 3) - kc0 + 1;
    const int nblocks = (((ar1 + win - 1) >> 3) - kr0 + 1) * nkc;

    load_tile(sQ, qb, ld, tr, tc, h, w, tid);
    load_tile(sK, kb, ld, kr0, kc0, h, w, tid);
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    uint32_t qa[8][4];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
        ldsm_x4(qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3],
                smem_u32(sQ + swz(warp * 16 + (lane & 15), 2 * kk + (lane >> 4))));

    // this thread's two query rows (tile rows 2 * warp and 2 * warp + 1, column lane / 4) and their windows; rows
    // outside the grid take the edge's window (their output is not stored)
    int qar[2], qac[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int qr = tr * 8 + 2 * warp + i, qc = tc * 8 + (lane >> 2);
        qar[i] = win_start(min(qr, h - 1), r, h, win);
        qac[i] = win_start(min(qc, w - 1), r, w, win);
    }

    float o[16][4];
#pragma unroll
    for (int nd = 0; nd < 16; ++nd) o[nd][0] = o[nd][1] = o[nd][2] = o[nd][3] = 0.0f;
    float m[2] = {neg_inf(), neg_inf()}, l[2] = {0.0f, 0.0f};

    for (int b = 0; b < nblocks; ++b) {
        const int ktr = kr0 + b / nkc, ktc = kc0 + b % nkc;
        load_tile(sV, vb, ld, ktr, ktc, h, w, tid);
        cp_async_commit();

        // S = Q K^T for this warp's 16 queries and the tile's 64 keys
        float s[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk)
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, smem_u32(sK + swz(p * 16 + (lane & 7) + ((lane >> 4) << 3),
                                                          2 * kk + ((lane >> 3) & 1))));
                mma(s[2 * p], qa[kk], b0, b1);
                mma(s[2 * p + 1], qa[kk], b2, b3);
            }

        // the window mask, the scale (log2 domain) and the running maximum
        float mx[2] = {m[0], m[1]};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int kr = ktr * 8 + nt;  // key token row: n-tile nt is the tile's row nt
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int kc = ktc * 8 + (lane & 3) * 2 + e;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const bool ok = kr >= qar[i] && kr < qar[i] + win && kc >= qac[i] && kc < qac[i] + win;
                    float& x = s[nt][i * 2 + e];
                    x = ok ? x * scale_log2 : neg_inf();
                    mx[i] = fmaxf(mx[i], x);
                }
            }
        }
        float corr[2], mu[2], rs[2] = {0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            mu[i] = mx[i] == neg_inf() ? 0.0f : mx[i];  // a row with no key yet: everything stays 0
            corr[i] = exp2f(m[i] - mu[i]);
            m[i] = mx[i];
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = exp2f(s[nt][j] - mu[j >> 1]);
                s[nt][j] = p;
                rs[j >> 1] += p;
            }
#pragma unroll
        for (int i = 0; i < 2; ++i) l[i] = l[i] * corr[i] + rs[i];
#pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            o[nd][0] *= corr[0], o[nd][1] *= corr[0];
            o[nd][2] *= corr[1], o[nd][3] *= corr[1];
        }

        cp_async_wait_all();
        __syncthreads();  // V is in; every warp is done with K
        if (b + 1 < nblocks) {
            load_tile(sK, kb, ld, kr0 + (b + 1) / nkc, kc0 + (b + 1) % nkc, h, w, tid);
            cp_async_commit();
        }

        // O += P V
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t pa[4] = {pack_bf16(s[2 * kk][0], s[2 * kk][1]), pack_bf16(s[2 * kk][2], s[2 * kk][3]),
                                    pack_bf16(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                    pack_bf16(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3,
                          smem_u32(sV + swz(kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * p + (lane >> 4))));
                mma(o[2 * p], pa, b0, b1);
                mma(o[2 * p + 1], pa, b2, b3);
            }
        }
        cp_async_wait_all();
        __syncthreads();  // the next K is in; every warp is done with V
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int qr = tr * 8 + 2 * warp + i, qc = tc * 8 + (lane >> 2);
        if (qr >= h || qc >= w) continue;
        const float inv = 1.0f / l[i];
        bf16* dst = out + (static_cast<int64_t>(qr) * w + qc) * ld_out + head * kHd + (lane & 3) * 2;
#pragma unroll
        for (int nd = 0; nd < 16; ++nd)
            *reinterpret_cast<uint32_t*>(dst + nd * 8) = pack_bf16(o[nd][2 * i] * inv, o[nd][2 * i + 1] * inv);
    }
}

}  // namespace

int na2d_window(int h, int w) {
    int win = std::min({kMaxWin, h, w});
    win -= 1 - win % 2;
    return win;
}

void na2d_attention_bf16(const bf16* q, const bf16* k, const bf16* v, int64_t ld, bf16* out, int64_t ld_out, int h,
                         int w, int heads, float scale, bool naive, cudaStream_t stream) {
    SRUP_REQUIRE(h >= 1 && w >= 1 && heads >= 1, "neighbourhood attention: empty grid");
    SRUP_REQUIRE(ld % 8 == 0 && ld_out % 2 == 0, "neighbourhood attention: rows must be 16-byte aligned");
    const int win = na2d_window(h, w);
    if (naive) {
        na2d_naive_kernel<<<dim3(static_cast<unsigned>(h) * w, heads), kHd, 0, stream>>>(q, k, v, ld, out, ld_out, h, w,
                                                                                        win, scale);
    } else {
        const unsigned tiles = static_cast<unsigned>((h + 7) / 8) * ((w + 7) / 8);
        const float log2e = 1.4426950408889634f;
        na2d_tc_kernel<<<dim3(tiles, heads), kThreads, 0, stream>>>(q, k, v, ld, out, ld_out, h, w, win,
                                                                    scale * log2e);
    }
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
