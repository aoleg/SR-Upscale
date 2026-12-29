// "Ultra upscale": the best picture there is at a size. The photo goes through at 4x whatever size is asked for, and the finished result is
// drawn once more, finer than it is wanted (srup_job_create_finer): at the result's size times `shrink`, and each tile reduced at once.
// Plain C++; the application and the command line share it.
#pragma once

#include "Sizes.h"
#include "TrueSize.h"

#include <string>

namespace srup_app
{
    constexpr float kUltraTimestep = 0.17f; // of the last pass, whatever Creativity says: that of 0 at 4x
    struct UltraPlan
    {
        PixelSize result;    // the size asked for
        int32_t shrink = 2;  // the last pass works at so many times that
        bool operator==(UltraPlan const&) const = default;
    };
    // photo: as it is upscaled, after Resize before. sized: what True size does; with a photo it makes smaller, the passes before are its own.
    UltraPlan PlanUltra(PixelSize photo, int32_t scale, TrueSizePlan const& sized);

    // What a result's record says of it, "ultra": {...}: the scale asked for and, without True size, the first pass. The rest of the record tells of
    // the last pass.
    std::string UltraJson(UltraPlan const& plan, int32_t scale, TrueSizePlan const& sized, TrueSizeFirst const& first);
}
