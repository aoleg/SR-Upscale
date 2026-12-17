// Memory-efficient attention: the xformers / CUTLASS fused multi-head attention forward kernel
// (CUTLASS example 41), the kernel PyTorch's scaled_dot_product_attention uses as its
// "efficient attention" backend. Compiled from the pinned CUTLASS sources.
#pragma once

#include <cuda_runtime.h>

#include "device.h"

namespace srup {

// q, k, v: BF16 [L, heads, 128] with row stride ld (elements); out: BF16 [L, heads * 128] with row stride ld_out.
void mea_attention_bf16_hdim128(const bf16* q, const bf16* k, const bf16* v, int ld, bf16* out, int ld_out, int L,
                                int heads, float scale, cudaStream_t stream);

}  // namespace srup
