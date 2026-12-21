// Element-wise kernels of TAEF1, the tiny autoencoder for FLUX (taef1.h): the conversions at its ends, in the
// reference pipeline's order of operations and roundings, and ReLU.
#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include "device.h"

namespace srup {

// The ImageSR latent of TAEF1 is its own latent plus this offset (the reference's 0.1159 * 0.3611, as float32).
inline constexpr float kTaeLatentOffset = static_cast<float>(0.1159 * 0.3611);

// rgb: float32 planar [3, H, W] in [0, 1] -> BF16 NHWC [H, W, 8], channels 3..7 zero. The reference casts
// (2v - 1) to BF16 for the encoder, which takes (x + 1) / 2 in BF16.
void tae_encoder_input(const float* rgb, bf16* out, int H, int W, cudaStream_t stream);
// enc: BF16 NHWC [h, w, 16], the encoder's last convolution -> lq: float32 planar [16, h, w] = enc + offset (the
// latent the transformer reads); mode: BF16 planar lq / scaling (the FLUX encoder's unscaled mode, for symmetry).
void tae_encoder_output(const bf16* enc, bf16* mode, float* lq, int h, int w, float scaling, cudaStream_t stream);
// z: float32 planar [16, h, w] (ImageSR latent) -> BF16 NHWC [h, w, 16]: z - offset cast to BF16, then the
// decoder's soft clamp tanh(x / 3) * 3 in BF16.
void tae_decoder_input(const float* z, bf16* out, int h, int w, cudaStream_t stream);
// o: BF16 NHWC [H, W, cpad], the decoder's last convolution (about [0, 1]). The decoder returns v = 2o - 1 in BF16;
// the pipeline takes clamp(v, -1, 1). bf16_out: BF16 planar [3, H, W] holding that; or rgb_out: float32 planar
// (clamp(v, -1, 1) + 1) * 0.5 (the FLUX decoder's two output forms, Vae::decode).
void tae_decoder_output(const bf16* o, int cpad, bf16* bf16_out, float* rgb_out, int H, int W, cudaStream_t stream);
// x = max(x, 0) in place
void relu_bf16(bf16* x, size_t n, cudaStream_t stream);

}  // namespace srup
