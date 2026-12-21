// Identification of transformer and VAE checkpoints by tensor names and shapes.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "safetensors.h"

namespace srup {

enum class FileKind { Transformer, Vae, Unknown };
enum class Precision { BF16, Int8ConvRot };
enum class VaeLayout { BFL, Diffusers, Taef1 };  // Taef1: the tiny autoencoder (taef1.h)

// Kandinsky ImageSR 2.0 Flash (2B): 47 blocks with their own head counts and feed-forward widths, a fused qkv linear,
// a bridge linear before block 35, 31 x 31 neighbourhood attention, and one pass over the whole picture.
constexpr int kFlashBlocks = 47;
constexpr int kFlashBridgeBlock = 35;

struct TransformerInfo {
    // 'A' = art0123 repack (modulation linears), 'B' = official (modulation tables), 'F' = Flash (2B)
    char generation = '?';
    Precision precision = Precision::BF16;
    int blocks = 0;
    int model_dim = 0;
    int ff_dim = 0;  // Flash: the widest block's
    int time_dim = 0;
    int heads = 0;   // Flash: model_dim / head_dim; each block's own count is in block_heads
    std::vector<int> block_heads, block_ff;  // Flash only: per block
    int head_dim = 0;
    int in_channels = 0;  // latent channels
    int convrot_group = 0;
    std::vector<float> timesteps;
    std::string timestep_source;
    std::vector<int> scales;  // upscale factors whose nine creativity timesteps are all present
};

struct VaeInfo {
    VaeLayout layout = VaeLayout::Diffusers;
    DType dtype = DType::Unknown;
    int latent_channels = 0;
};

struct ModelInfo {
    FileKind kind = FileKind::Unknown;
    TransformerInfo transformer;
    VaeInfo vae;
    std::string reason;  // why a file was not recognised
};

// Creativity presets (0..8) per upscale factor, as in the reference pipeline.
const std::vector<float>& creativity_timesteps(int scale);

ModelInfo identify(const SafeTensors& st);
// Throws with a readable message unless the file is a usable transformer / VAE.
TransformerInfo require_transformer(const SafeTensors& st);
VaeInfo require_vae(const SafeTensors& st);

std::string describe(const ModelInfo& info);

}  // namespace srup
