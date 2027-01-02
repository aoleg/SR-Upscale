// LayerNorm statistics of one row per warp, bit-identical to the 256-thread block kernels (ln_mod_kernel,
// ln_mod_f32_kernel). Those give each of their 256 threads the elements t, t + 256, t + 512, ... of the row, sum
// them in double, reduce each warp with a butterfly of __shfl_xor_sync and add the eight warp sums in order:
// 0 + w0 + w1 + ... + w7; the same for the squared deviations. Double precision runs at 1/64 rate on GeForce
// cards, so this costs far more than the row's memory traffic. Here one warp plays all eight warps, and does
// only the double-precision work whose results can differ:
// - The plain sum. When every partial sum of the row is a multiple of the smallest element's last bit and below
//   2^53 of those units, each double addition is exact whatever the order, and the result is the exact sum: it
//   is computed in int64 fixed point. Rows that miss this test (elements of very different magnitude, infinities
//   or NaN) take the double additions in the block kernels' order.
// - The squared deviations: d = v - mean and q += d * d are rounded, so they stay in double, per element in the
//   same order. The butterflies are computed once per distinct value (in a butterfly both lanes of a pair get the
//   same sum: a + b == b + a), which takes 9 additions per lane instead of 40.
// - Float-to-double conversions (exact) by re-packing the bits on the integer units.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace srup {
namespace lnrows {

constexpr int kVirtWarps = 8;   // the block kernels' 256 threads
constexpr int kPer = 10;        // elements per thread there, for rows of up to 2560
constexpr int kMaxD = kVirtWarps * 32 * kPer;
constexpr int kRowsPerBlock = 1;  // warps (rows) per thread block
constexpr int kMinBlocks = 10;    // per SM: at most 192 registers, so memory and FP64 work of other rows overlap

__device__ __forceinline__ int elem(int w, int k, int lane) { return w * 32 + lane + 256 * k; }

// (double)f for a normal number or zero, on the integer units.
__device__ __forceinline__ double f2d_normal(float f) {
    const unsigned b = __float_as_uint(f);
    const unsigned long long sign = static_cast<unsigned long long>(b >> 31) << 63;
    const unsigned long long rep = sign | (static_cast<unsigned long long>(((b >> 23) & 0xffu) + 896u) << 52) |
                                   (static_cast<unsigned long long>(b & 0x7fffffu) << 29);
    return __longlong_as_double(static_cast<long long>((b & 0x7fffffffu) == 0u ? sign : rep));
}

// The eight butterflies of the block kernels' warps over s[w] (virtual thread w * 32 + lane), then
// 0 + w0 + ... + w7, with each distinct sum computed once. Level by level, lane L keeps the sums of the
// virtual warps it owns: four (L / 16 picks w 0-3 or 4-7), then two, then one (w = L / 4).
__device__ __forceinline__ double block_sum8(const double (&s)[kVirtWarps], int lane) {
    const unsigned full = 0xffffffffu;
    const bool hi16 = lane & 16, hi8 = lane & 8, hi4 = lane & 4;
    double a[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const double own = hi16 ? s[4 + j] : s[j];
        const double give = hi16 ? s[j] : s[4 + j];
        a[j] = own + __shfl_xor_sync(full, give, 16);
    }
    double b[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const double own = hi8 ? a[2 + j] : a[j];
        const double give = hi8 ? a[j] : a[2 + j];
        b[j] = own + __shfl_xor_sync(full, give, 8);
    }
    double c = (hi4 ? b[1] : b[0]) + __shfl_xor_sync(full, hi4 ? b[0] : b[1], 4);
    c += __shfl_xor_sync(full, c, 2);
    c += __shfl_xor_sync(full, c, 1);
    double t = 0;
#pragma unroll
    for (int w = 0; w < kVirtWarps; ++w) t += __shfl_sync(full, c, w * 4);
    return t;
}

// mean and 1/std of the row in v (v[w][k] = element elem(w, k, lane)), as the block kernels compute them.
__device__ __forceinline__ void row_stats(const float (&v)[kVirtWarps][kPer], int D, int lane, float eps,
                                          float& mean_f, float& rstd) {
    const unsigned full = 0xffffffffu;
    // exponents (subnormals count as exponent 1) of the non-zero elements; infinities, NaN and subnormals noted
    unsigned emin = 255u, emax = 0u, special = 0u, subnormal = 0u;
#pragma unroll
    for (int w = 0; w < kVirtWarps; ++w) {
#pragma unroll
        for (int k = 0; k < kPer; ++k)
            if (elem(w, k, lane) < D) {
                const unsigned b = __float_as_uint(v[w][k]), e = (b >> 23) & 0xffu;
                special |= e == 0xffu;
                subnormal |= e == 0u && (b & 0x7fffffu) != 0u;
                if ((b & 0x7fffffffu) != 0u) {
                    const unsigned E = e == 0u ? 1u : e;
                    emin = min(emin, E);
                    emax = max(emax, E);
                }
            }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    emin = __reduce_min_sync(full, emin);
    emax = __reduce_max_sync(full, emax);
    special = __reduce_or_sync(full, special);
    subnormal = __reduce_or_sync(full, subnormal);
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        emin = min(emin, __shfl_xor_sync(full, emin, o));
        emax = max(emax, __shfl_xor_sync(full, emax, o));
    }
    special = __any_sync(full, special != 0u) ? 1u : 0u;
    subnormal = __any_sync(full, subnormal != 0u) ? 1u : 0u;
#endif

    double sum = 0.0;
    bool exact = false;
    if (!special && (emax < emin || emax - emin <= 27u)) {
        // fixed point in units of 2^(emin - 150), the last bit of the smallest element: |element| < 2^51 units,
        // the sum of 2560 of them below 2^63
        long long si = 0;
        unsigned long long ai = 0;
        if (emax >= emin) {
#pragma unroll
            for (int w = 0; w < kVirtWarps; ++w) {
#pragma unroll
                for (int k = 0; k < kPer; ++k)
                    if (elem(w, k, lane) < D) {
                        const unsigned b = __float_as_uint(v[w][k]), e = (b >> 23) & 0xffu;
                        const unsigned m = (b & 0x7fffffu) | (e != 0u ? 0x800000u : 0u);
                        const unsigned E = e == 0u ? 1u : e;
                        const unsigned long long u = (b & 0x7fffffffu) == 0u
                                                         ? 0ull
                                                         : static_cast<unsigned long long>(m) << (E - emin);
                        ai += u;
                        si += (b >> 31) ? -static_cast<long long>(u) : static_cast<long long>(u);
                    }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                si += __shfl_xor_sync(full, si, o);
                ai += __shfl_xor_sync(full, ai, o);
            }
        }
        // every partial sum is a multiple of the unit and at most ai units: exact in double below 2^53 units
        if (ai < (1ull << 53)) {
            exact = true;
            sum = emax >= emin ? ldexp(static_cast<double>(si), static_cast<int>(emin) - 150) : 0.0;
        }
    }
    if (!exact) {
        double s[kVirtWarps];
#pragma unroll
        for (int w = 0; w < kVirtWarps; ++w) {
            s[w] = 0.0;
#pragma unroll
            for (int k = 0; k < kPer; ++k)
                if (elem(w, k, lane) < D) s[w] += static_cast<double>(v[w][k]);
        }
        sum = block_sum8(s, lane);
    }
    const double mean = sum / D;

    double s[kVirtWarps];
    if (!special && !subnormal) {
#pragma unroll
        for (int w = 0; w < kVirtWarps; ++w) {
            s[w] = 0.0;
#pragma unroll
            for (int k = 0; k < kPer; ++k)
                if (elem(w, k, lane) < D) {
                    const double d = f2d_normal(v[w][k]) - mean;
                    s[w] += d * d;
                }
        }
    } else {
#pragma unroll
        for (int w = 0; w < kVirtWarps; ++w) {
            s[w] = 0.0;
#pragma unroll
            for (int k = 0; k < kPer; ++k)
                if (elem(w, k, lane) < D) {
                    const double d = static_cast<double>(v[w][k]) - mean;
                    s[w] += d * d;
                }
        }
    }
    const double var = block_sum8(s, lane) / D;
    rstd = 1.0f / sqrtf(static_cast<float>(var) + eps);
    mean_f = static_cast<float>(mean);
}

}  // namespace lnrows
}  // namespace srup
