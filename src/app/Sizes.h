// Image size arithmetic shared by the options pane, the viewer and the queue: Input size and the upscaled size. Plain C++, testable on its own.
#pragma once

#include <cstdint>

#include "Settings.h"

namespace srup_app
{
    struct PixelSize
    {
        uint32_t w = 0;
        uint32_t h = 0;
        bool operator==(PixelSize const&) const = default;
    };

    // What Input size leaves of a photo: it has at most this area, this side, or fits inside both sides. In its own shape, and never enlarged.
    PixelSize PreResize(PixelSize source, ResizeSettings const& r);

    // A rectangle in source pixels.
    struct SourceRect
    {
        double x = 0, y = 0, w = 0, h = 0;
    };

    inline PixelSize Upscaled(PixelSize in, int32_t scale)
    {
        return {in.w * static_cast<uint32_t>(scale), in.h * static_cast<uint32_t>(scale)};
    }
}
