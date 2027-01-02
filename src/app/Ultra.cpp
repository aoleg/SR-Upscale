#include "Ultra.h"

#include <algorithm>
#include <cstdio>

namespace srup_app
{
    float UltraTimestep(TimestepsFn list)
    {
        float presets[9]{};
        int32_t count = 0;
        return list(nullptr, 4, presets, 9, &count) == SRUP_OK && count > 0 ? presets[std::min(count, 9) - 1] : 0.0f;
    }

    UpscaleOptions BeforeUltra(UpscaleOptions o)
    {
        o.scale = 4;
        o.output = {};
        return o;
    }

    UltraPlan PlanUltra(PixelSize input, int32_t scale)
    {
        uint32_t const smaller = 4 / uint32_t(std::clamp(scale, 1, 4));
        PixelSize const made = Upscaled(input, 4);
        return {{made.w / smaller, made.h / smaller}, 2 * int32_t(smaller)};
    }

    static std::string FirstPassJson(FirstPass const& first)
    {
        // The tiles as the engine's own record names them.
        char const* const tiling = first.tiling == SRUP_TILING_WHOLE ? "whole" : first.tiling == SRUP_TILING_GRID1024 ? "grid1024" : first.tiling == SRUP_TILING_FITTED ? "fitted-896-1152" : "fitted-area-2";
        char buf[64];
        if (first.timestep > 0) std::snprintf(buf, sizeof buf, ", \"t\": %.6g", first.timestep);
        else std::snprintf(buf, sizeof buf, ", \"creativity\": %d", first.creativity);
        return std::string("{\"scale\": 4") + buf + ", \"tiling\": \"" + tiling + "\"" + (first.adapter.empty() ? "" : ", \"adapter\": \"" + first.adapter + "\"") + "}";
    }

    std::string UltraJson(UltraPlan const& plan, int32_t scale, FirstPass const& first)
    {
        return "\"ultra\": {\"recipe\": " + std::to_string(kUltraRecipe) + ", \"scale\": " + std::to_string(scale) + ", \"shrink\": " + std::to_string(plan.shrink) +
               ", \"first\": " + FirstPassJson(first) + "}";
    }

    void LayGrain(FloatImage& image, std::vector<float> const& grain)
    {
        size_t const row = size_t(image.w) * 3;
        ParallelFor(image.h, [&](int32_t y0, int32_t y1) {
            for (size_t i = size_t(y0) * row; i < size_t(y1) * row; ++i) image.px[i] += grain[i];
        });
    }
}
