// Element-wise, normalization and layout kernels shared by the VAE and the pipeline.
#pragma once

#include <cuda_runtime.h>

#include "device.h"

namespace srup {

// ---- GroupNorm over NHWC (batch 1) ----
enum class GnAct {
    None,          // y = bf16(gn(x))
    Silu,          // y = bf16(silu(gn(x)))            (decoder under autocast: GN output stays float32)
    SiluRounded,   // y = bf16(silu(bf16(gn(x))))      (encoder: GN output is BF16, then SiLU in BF16)
};
struct GroupNormScratch {
    DeviceBuffer partial;  // double partial sums
    DeviceBuffer coef;     // float a[C], b[C]
};
void group_norm(const bf16* x, bf16* y, int hw, int C, int groups, float eps, const float* gamma, const float* beta,
                GnAct act, GroupNormScratch& scratch, cudaStream_t stream);
// The same on a float32 input.
void group_norm(const float* x, bf16* y, int hw, int C, int groups, float eps, const float* gamma, const float* beta,
                GnAct act, GroupNormScratch& scratch, cudaStream_t stream);
// The two halves of group_norm: statistics into scratch.coef (a[C] scale, b[C] shift), then y = act(a x + b).
void group_norm_stats(const bf16* x, int hw, int C, int groups, float eps, const float* gamma, const float* beta,
                      GroupNormScratch& scratch, cudaStream_t stream);
void group_norm_stats(const float* x, int hw, int C, int groups, float eps, const float* gamma, const float* beta,
                      GroupNormScratch& scratch, cudaStream_t stream);
void group_norm_apply(const bf16* x, bf16* y, int hw, int C, GnAct act, GroupNormScratch& scratch, cudaStream_t stream);
void group_norm_apply(const float* x, bf16* y, int hw, int C, GnAct act, GroupNormScratch& scratch, cudaStream_t stream);
// out = a + b (float32)
void add_f32(const float* a, const float* b, float* out, size_t n, cudaStream_t stream);
// out = (y + bias[i % C]) + res, float32 (a linear layer's bias and a residual connection)
void bias_residual_f32(const float* y, const bf16* bias, const float* res, float* out, size_t n, int C,
                       cudaStream_t stream);

// out = bf16(a + b)
void add_bf16(const bf16* a, const bf16* b, bf16* out, size_t n, cudaStream_t stream);

// Row softmax of float32 scores [rows, L] (row stride L); writes BF16 probabilities in place
// at the start of each row, so the BF16 row stride is 2L.
void softmax_rows_inplace(float* scores, int rows, int L, cudaStream_t stream);
// The same, probabilities kept in float32 in place.
void softmax_rows_inplace_f32(float* scores, int rows, int L, cudaStream_t stream);

// ---- VAE input / output conversions ----
// fp32 planar RGB [3, H, W] in [0,1] -> BF16 NHWC [H, W, 8] holding bf16(x*2-1), channels 3..7 zero
void pixels_to_vae_input(const float* rgb, bf16* out, int H, int W, cudaStream_t stream);
// "Exact input": v = 2 rgb - 1 split into a BF16 high part (channels 0-2) and the BF16 rounding of the remainder
// (channels 3-5), so a convolution whose weights repeat in channels 3-5 sees v to about 2^-16 relative.
void pixels_to_vae_input_split(const float* rgb, bf16* out, int H, int W, cudaStream_t stream);
// encoder moments NHWC [h, w, 32] -> mode BF16 planar [16, h, w] and lq = float(mode) * scaling (planar)
// The same from float32 moments: mode = bf16(m), lq = m * scaling (float32 mode, not rounded)
void moments_to_latent(const float* moments, bf16* mode_planar, float* lq_planar, int h, int w, float scaling,
                       cudaStream_t stream);
void moments_to_latent(const bf16* moments, bf16* mode_planar, float* lq_planar, int h, int w, float scaling,
                       cudaStream_t stream);
// float32 planar latent [16, h, w] -> BF16 NHWC [h, w, 16] holding bf16(z / scaling)
void latent_to_decoder_input(const float* z, bf16* out, int h, int w, float scaling, cudaStream_t stream);
// decoder output NHWC [H, W, Cpad] (first 3 channels) -> planar fp32 (clamp(v,-1,1)+1)*0.5
void decoder_output_to_pixels(const bf16* x, int cpad, float* rgb, int H, int W, cudaStream_t stream);
// the same output kept in BF16: planar [3, H, W] holding clamp(v, -1, 1) (exact in BF16); the pixel value is
// (v + 1) * 0.5 in float32, which reproduces decoder_output_to_pixels bit for bit
void decoder_output_to_bf16_planar(const bf16* x, int cpad, bf16* out, int H, int W, cudaStream_t stream);

// planar <-> NHWC conversions for tests
void planar_f32_to_nhwc_bf16(const float* x, bf16* y, int C, int H, int W, int cpad, cudaStream_t stream);

}  // namespace srup
