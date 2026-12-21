// From speedyrulz's fork (github.com/speedyrulz/SR-Upscale, v0.2.5, MIT), adapted for this engine.
// GPU steps of the Flash whole-picture pipeline (the reference's fast.run_flash), float32 planar images.
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace srup {

// dst [3, ph, pw] = the bicubic upscale (PyTorch's CUDA upsample_bicubic2d, A = -0.75, align_corners = false, scale
// factor s) of src [3, H, W], clamped to [0, 1], then replicate-padded on the bottom and right from H*s x W*s to
// ph x pw. s = 1 copies (and pads).
void flash_bicubic_pad(const float* src, int H, int W, int s, float* dst, int ph, int pw, cudaStream_t stream);

// dst [C, th, tw] = src [C, H, W] cropped at (y, x).
void flash_crop(const float* src, int C, int H, int W, int y, int x, int th, int tw, float* dst, cudaStream_t stream);

// acc [C, H, W] at (y, x) += tile [C, th, tw] * window; wts [H, W] += window. The window is the reference's
// boundary_aware_window: 0.5 - 0.5 cos(2 pi i / n) per axis, set to 1 on the halves at the picture's edges.
void flash_accumulate(float* acc, float* wts, int C, int H, int W, const float* tile, int y, int x, int th, int tw,
                      bool top, bool bottom, bool left, bool right, cudaStream_t stream);

// acc [C, H, W] /= max(wts, 1e-8), in place.
void flash_normalize(float* acc, const float* wts, int C, int H, int W, cudaStream_t stream);

// The reference's wavelet colour fix: out [3, h, w] = clamp(sr + L(ref - sr), 0, 1), L = five passes of the
// [1 2 1] / 4 binomial filter (3 x 3, dilations 1, 2, 4, 8, 16, replicate edges). sr and ref are read as [3, h, w]
// views with row stride ld_sr / ld_ref and plane stride h_sr * ld_sr / h_ref * ld_ref; a and b: [3, h, w] scratch.
void flash_wavelet(const float* sr, int ld_sr, int h_sr, const float* ref, int ld_ref, int h_ref, int h, int w,
                   float* out, float* a, float* b, cudaStream_t stream);

// dst = 2 * src - 1 in BF16, or in FP16 (f16): a result in [0, 1] as the job keeps tiles (the decoder's range,
// [-1, 1], in the VAE's precision: Job::tiles_f16).
void flash_to_tile(const float* src, uint16_t* dst, size_t n, bool f16, cudaStream_t stream);

}  // namespace srup
