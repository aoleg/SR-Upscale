// GPU blending of output tiles with the reference's boundary-aware Hann window.
#pragma once

#include <cuda_runtime.h>

namespace srup {

// acc [3, outH, outW] += tile * window; wts [outH, outW] += window (all float32).
// The window is 0.5 - 0.5 cos(2 pi i / T) per axis, with the outer half set to 1 on image borders.
void blend_tile(float* acc, float* wts, int outH, int outW, const float* tile, int T, int top, int left, bool b_top,
                bool b_bottom, bool b_left, bool b_right, cudaStream_t stream);
// The window's base values hann(i) for i < T (no border halves), computed by the blend kernel's own code; the CPU
// blend's table is checked against it.
void blend_window_table(float* host_out, int T);
// out [3, H, W] = acc / max(wts, 1e-6), cropped to H x W.
void blend_finalize(const float* acc, const float* wts, int outH, int outW, float* out, int H, int W,
                    cudaStream_t stream);

}  // namespace srup
