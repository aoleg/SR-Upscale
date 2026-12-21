// TAEF1, the tiny autoencoder for FLUX (madebyollin/taef1, MIT): a faster, less faithful stand-in for the FLUX VAE that
// the reference pipeline offers as --taef1. 3x3 convolutions and ReLU only, 64 channels, NHWC BF16 on the CUTLASS
// convolutions the FLUX VAE uses; as the reference, it runs under BF16 autocast and maps its latent onto the FLUX
// VAE's scaled latent with a fixed offset (taef1_kernels.h). Vae forwards to it when given a TAEF1 file.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "device.h"

namespace srup {

class SafeTensors;

class TinyVae {
public:
    void load(const SafeTensors& st);  // throws with the reason when the file is not TAEF1
    // As Vae::encode / Vae::decode (rgb in [0, 1], H and W multiples of 8; latents planar float32, scaled).
    void encode(const float* rgb, int H, int W, bf16* mode_out, float* lq_out, float scaling, cudaStream_t stream);
    void decode(const float* z, int h, int w, float* rgb_out, bf16* bf16_out, cudaStream_t stream);
    size_t weight_bytes() const { return weight_bytes_; }
    void set_arena(std::shared_ptr<SharedArena> a) { arena_ = std::move(a); }
    void release_scratch() { arena_->free(); }
    // Activation memory encode / decode lease for an H x W picture (bytes).
    static size_t scratch_bytes(int H, int W);

private:
    struct Conv {               // 3x3, padding 1
        DeviceBuffer w;         // [Kpad, 3, 3, Cpad] BF16
        DeviceBuffer b;         // [Kpad] BF16, or empty: no bias
        int C = 0, Cpad = 0, K = 0, Kpad = 0;
    };
    struct UpConv {             // conv3x3(nearest_upsample_2x(x)), no bias (upconv2x_bf16)
        DeviceBuffer w4;        // [C, 4, 4, K] BF16
        DeviceBuffer zero_bias; // [K]
        int C = 0, K = 0;
    };
    struct Block {              // relu(conv4(relu(conv2(relu(conv0(x))))) + x)
        Conv c0, c2, c4;
    };
    // The layers in order, as the diffusers EncoderTiny / DecoderTiny lists: a stage of blocks, then a stride-2
    // convolution (encoder) or an upsampling convolution (decoder).
    Conv enc_in_, enc_out_, dec_in_, dec_out_;
    std::vector<std::vector<Block>> enc_stages_, dec_stages_;
    std::vector<Conv> enc_down_;
    std::vector<UpConv> dec_up_;

    void conv(const Conv& c, const bf16* x, int H, int W, bf16* y, int stride, const bf16* res, cudaStream_t stream);
    // x -> y through the block, with t as scratch; all three [H, W, 64]
    void block(const Block& b, const bf16* x, bf16* t, bf16* y, int H, int W, cudaStream_t stream);

    size_t weight_bytes_ = 0;
    std::shared_ptr<SharedArena> arena_ = std::make_shared<SharedArena>();
    CancelPoints cancel_points_{4};
};

}  // namespace srup
