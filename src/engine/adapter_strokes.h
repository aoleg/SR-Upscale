// The steps of the model for color strokes (recipe "paint-strokes"; stroke_colors.h has what is shown and what is made of the answers).
#pragma once

#include <functional>
#include <vector>

#include "adapter.h"
#include "srup.h"

namespace srup {

class Transformer;
class Vae;

std::vector<StrokeWish> stroke_wishes(const srup_stroke_wish* wishes, int count);  // checked

// As srup_engine_color_strokes. The transformer holds the adapter; runs on the calling thread's device. stepped: after each step. Returns whether
// there was one.
bool adapter_strokes(Transformer& tr, Vae& vae, const AdapterRecipe& recipe, const float* rgb, int width, int height,
                     std::vector<StrokeWish> wishes, float* plain, int32_t* plain_known, float* layer, const std::function<void()>& stepped);

}  // namespace srup
