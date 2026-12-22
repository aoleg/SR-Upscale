// Kernels of the Flash transformer: its float32 residual stream, the bridge and two-dimensional neighbourhood
// attention. Each follows the reference's order of operations (fast.predict) and its points of BF16 rounding.
#pragma once

#include <cuda_runtime.h>

#include "device.h"

namespace srup {

// y = bf16(LayerNorm(x) * (scale + 1) + shift) per row of D, x float32, LayerNorm without weights.
void flash_ln_modulate(const float* x, bf16* y, int rows, int D, const bf16* shift, const bf16* scale, float eps,
                       cudaStream_t stream);

// x = x + float(y) * float(gate); then, if bias is given, x = x + bias. x float32 [rows, D], gate BF16 [D],
// bias float32 [D].
void flash_gated_add(float* x, const bf16* y, const bf16* gate, const float* bias, int rows, int D,
                     cudaStream_t stream);

// flash_gated_add, then flash_ln_modulate of the updated x into h, in one pass over the rows (bit-identical).
void flash_gated_add_ln_modulate(float* x, const bf16* y, const bf16* gate, const float* bias, bf16* h, int rows,
                                 int D, const bf16* shift, const bf16* scale, float eps, cudaStream_t stream);

// x = (x + float(y)) + float(bias): the bridge's update. x float32 [rows, D], y BF16 [rows, D], bias BF16 [D].
void flash_bridge_add(float* x, const bf16* y, const bf16* bias, int rows, int D, cudaStream_t stream);

// Neighbourhood attention over an h x w token grid (NATTEN's na2d, dilation 1): each query attends to the
// window x window keys of the neighbourhood centred on it, shifted inwards at the edges. q, k, v: BF16 rows of
// heads x 128 with the given row strides (token t at t * ld); out: BF16 [h * w, heads * 128] with row stride
// ld_out. Scores, softmax and the weighted sum in float32 (the masked SDPA of the reference), then BF16.
// window: odd, at most 31 and at most h and w. The naive kernel: one thread block per (query, head), the weighted
// sum in float32 (the correctness baseline).
void na2d_naive_bf16(const bf16* q, const bf16* k, const bf16* v, int64_t ld, bf16* out, int64_t ld_out, int h,
                     int w, int heads, int window, float scale, cudaStream_t stream);

// The same on tensor cores: per 8 x 8 patch of queries and head, the keys of the patch's neighbourhoods in chunks of
// 64; float32 scores and sums, BF16 probabilities into the product with V (as the reference's SDPA kernel). Rows
// 16-byte aligned (ld a multiple of 8).
void na2d_fast_bf16(const bf16* q, const bf16* k, const bf16* v, int64_t ld, bf16* out, int64_t ld_out, int h,
                    int w, int heads, int window, float scale, cudaStream_t stream);

// The window fast.neighborhood uses for an h x w grid: min(31, h, w), made odd.
inline int na2d_window(int h, int w) {
    int win = 31;
    if (h < win) win = h;
    if (w < win) win = w;
    return win - (1 - win % 2);
}

}  // namespace srup
