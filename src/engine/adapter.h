// Adapter files: low-rank additions (LoRA) to the linear layers of the 4B transformer, with the recipe they are run
// by. An adapter runs beside the weights, never merged into them, so a pass can use it and the next one not
// (Transformer::set_adapter, Transformer::predict): y = W x + b + strength * (alpha / rank) * B (A x).
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>

#include "safetensors.h"

namespace srup {

// The recipe "colorize-two-pass" (adapter_colorize.h): a first pass over the whole picture chooses the colours, tiles at
// the full size fit them to the borders of things, and the broad colour is taken from the first pass again.
struct AdapterRecipe {
    std::string name;
    int version = 0;
    float strength = 1.0f;
    float first_t = 0.0f;       // timestep of the first pass
    int first_long_side = 0;    // pixels
    float tile_t = 0.0f;        // timestep of the tiles
    int tile_side = 0, tile_overlap = 0;
    int min_long_side = 0;      // smaller pictures are enlarged to this for the tiles
    double keep_sigma = 0.0, keep_gain = 0.0;  // what is broader than sigma (pixels) comes from the first pass
};

struct AdapterInfo {
    std::string id, name, description, base_model, license;
    std::map<std::string, double> alphas;  // layer name -> alpha
    AdapterRecipe recipe;
};

// The file is an adapter of a format, base model or recipe this version does not know (a file that is not an adapter,
// or a damaged one, gives a plain std::runtime_error).
class AdapterUnsupported : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Reads and checks the header: the kind, the format, the base model, the recipe with every number in it, and that the
// tensors are exactly the two halves of each layer in `alphas`. Shapes are checked against the transformer when the
// adapter is put beside it.
AdapterInfo read_adapter_info(const SafeTensors& st);

}  // namespace srup
