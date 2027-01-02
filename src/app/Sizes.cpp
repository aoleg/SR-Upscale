#include "Sizes.h"

#include <algorithm>
#include <cmath>

namespace srup_app
{
    namespace
    {
        uint32_t Round(double v) { return static_cast<uint32_t>(std::max(1.0, std::floor(v + 0.5))); }
    }

    PixelSize PreResize(PixelSize s, ResizeSettings const& r)
    {
        if (s.w == 0 || s.h == 0) return s;
        double const w = s.w, h = s.h;
        double by = 1;
        switch (r.mode)
        {
        case ResizeMode::Area: by = r.area > 0 ? r.area / std::sqrt(w * h) : 1; break;
        case ResizeMode::Width: by = r.width / w; break;
        case ResizeMode::Height: by = r.height / h; break;
        case ResizeMode::LongestSide: by = r.width / std::max(w, h); break;
        case ResizeMode::ShortestSide: by = r.width / std::min(w, h); break;
        case ResizeMode::WidthAndHeight: by = std::min(r.width / w, r.height / h); break;
        default: break;
        }
        return by < 1 ? PixelSize{Round(w * by), Round(h * by)} : s;
    }
}
