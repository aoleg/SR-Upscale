#include "Ultra.h"

namespace srup_app
{
    UltraPlan PlanUltra(PixelSize photo, int32_t scale, TrueSizePlan const& sized)
    {
        if (sized.Active()) return {sized.result, 2};
        // 1x: the 4x result as it is; else it is enlarged twice
        return {{photo.w * uint32_t(scale), photo.h * uint32_t(scale)}, scale == 4 ? 2 : 4};
    }

    std::string UltraJson(UltraPlan const& plan, int32_t scale, TrueSizePlan const& sized, TrueSizeFirst const& first)
    {
        std::string j = "\"ultra\": {\"scale\": " + std::to_string(scale) + ", \"shrink\": " + std::to_string(plan.shrink);
        if (!sized.Active()) j += ", \"first\": " + FirstPassJson(first);
        return j + "}";
    }
}
