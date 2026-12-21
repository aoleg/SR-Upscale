// The transformers' feed-forward activation, GELU with the exact erf, on one BF16 value given and returned as its
// bits: bf16(x / 2 * (1 + erf(x / sqrt 2))) in float32, as torch computes it for a BF16 tensor. Shared by the GELU
// kernel (dit_kernels.cu, built without fast math) and the INT8 GEMM that applies it in its epilogue (w8a8_gelu.cu,
// built with comfy-kitchen's flags, fast math included): both give the same bits for every input. Fast math flushes
// subnormal floats to zero, which changes the result only where |x| < 2^-125 (subnormal inputs and the smallest
// normal binade, whose halves are subnormal); there the result is x / 2 rounded to nearest even (erf adds nothing),
// computed in integers. Checked on all 65536 BF16 values in both builds.
#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace srup {

__device__ __forceinline__ uint16_t gelu_exact_bits(uint16_t b) {
    if ((b & 0x7f80u) <= 0x0080u) {
        const unsigned m = b & 0x7fffu, h = m >> 1;
        return static_cast<uint16_t>((b & 0x8000u) | (h + (m & h & 1u)));  // a dropped half rounds to even
    }
    const float kAlpha = 0.70710678118654752440f;  // M_SQRT1_2
    const float v = __uint_as_float(static_cast<unsigned>(b) << 16);
    const float g = __fmul_rn(__fmul_rn(v, 0.5f), __fadd_rn(1.0f, erff(__fmul_rn(v, kAlpha))));
    return __bfloat16_as_ushort(__float2bfloat16_rn(g));
}

}  // namespace srup
