// FlashAttention-2 forward (BF16, head size 128, no mask) entry point.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace srup {

enum class Flash2Variant { M128N64, M128N32 };

struct Flash2Args {
    const void* q;
    const void* k;
    const void* v;
    void* o;
    float* lse;  // batch * heads * seqlen_q floats
    int batch;
    int heads;
    int seqlen_q;
    int seqlen_k;
    // Strides in elements. Layout is [batch, seq, heads, 128]; the head stride is 128.
    int64_t q_row_stride, k_row_stride, v_row_stride, o_row_stride;
    int64_t q_batch_stride, k_batch_stride, v_batch_stride, o_batch_stride;
    int64_t head_stride = 128;
    float scale;
    Flash2Variant variant = Flash2Variant::M128N64;
};

void flash2_forward_bf16_hdim128(const Flash2Args& args, cudaStream_t stream);
Flash2Variant flash2_default_variant(int cc_major, int cc_minor);

}  // namespace srup
