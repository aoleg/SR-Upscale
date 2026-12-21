// Two-dimensional neighbourhood attention of Kandinsky ImageSR 2.0 Flash (the reference's fast.neighborhood): every
// token of an h x w grid attends to the win x win tokens around it, win = min(31, h, w) made odd. Near the grid's
// edges the window is shifted inwards, not cut: its first row is clamp(i - win / 2, 0, h - win), its first column
// likewise, so that every token has win * win keys.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "device.h"

namespace srup {

// The window edge for an h x w grid.
int na2d_window(int h, int w);

// q, k, v: BF16, token t = row * w + col at t * ld elements, head hd at hd * 128 (the fused qkv rows of a block);
// out: BF16, token t at t * ld_out, head hd at hd * 128. scale: the softmax scale (1 / sqrt(128)).
// naive: the float32 test kernel (scores, softmax and the weighted sum in float32, probabilities not rounded);
// otherwise the tensor-core kernel (scores in float32, probabilities rounded to BF16 for the weighted sum, as the
// memory-efficient and flash kernels do).
void na2d_attention_bf16(const bf16* q, const bf16* k, const bf16* v, int64_t ld, bf16* out, int64_t ld_out, int h,
                         int w, int heads, float scale, bool naive, cudaStream_t stream);

}  // namespace srup
