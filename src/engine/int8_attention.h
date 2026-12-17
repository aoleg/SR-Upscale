// INT8 attention (SageAttention as packaged in comfy-kitchen): Q and K quantized to INT8 per block, V to INT8
// per channel, QK^T and PV on INT8 tensor cores with float32 softmax. Approximate: not the reference's arithmetic.
#pragma once

#include <cstdint>

#include "device.h"

namespace srup {

// Whether this build contains the kernels (SRUP_INT8=ON).
bool have_int8_attention();

// Scratch bytes needed for int8_attention_bf16 (heads x L tokens, head size 128).
size_t int8_attention_scratch_bytes(int L, int heads);

// q, k, v: BF16, token-major, element (token i, head h, d) at p[i * ld + h * 128 + d]; o likewise with row stride
// ld_o. scratch: int8_attention_scratch_bytes(L, heads) bytes, 16-byte aligned.
void int8_attention_bf16(const bf16* q, const bf16* k, const bf16* v, int64_t ld, bf16* o, int64_t ld_o, int L,
                         int heads, float scale, void* scratch, cudaStream_t stream);

}  // namespace srup
