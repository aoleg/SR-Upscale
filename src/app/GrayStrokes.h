// Gray strokes on a photo that is colored from black and white. The model is shown a stroke as a thin color on a gray photo, and of gray there is nothing
// to see. A signal that has learned it (TakesGray) is shown the whole photo in one tone instead, and the gray strokes as what has lost the tone: once
// without them, which is kept, and once with them. Where the two answers differ, on the thing that was painted, the second one is taken (GrayMask, in
// TouchMerge.h). The strokes in color are not in these pictures: they are asked for in their own way, and what the model gives for gray is laid over that.
// Plain C++. Memory that is not there: std::bad_alloc.
#pragma once

#include <string_view>
#include <vector>

#include "TouchUp.h"

namespace srup_app
{
    // Whether the signal with this id knows gray strokes.
    bool TakesGray(std::string_view signal);
    // Whether a stroke or a fill among them asks for no color (IsGray).
    bool HasGray(std::vector<TouchActionPtr> const& actions);

    // The strokes and fills that are seen on a photo colored from black and white (StrokesOnGrey), in two lists for PaintedColors. Each stroke still covers
    // what lies below it, whichever list tells its color.
    struct GrayApart
    {
        std::vector<TouchActionPtr> colors; // the gray ones without any color
        std::vector<TouchActionPtr> gray;   // the gray ones in kGrayMark, all others without any color
    };
    inline constexpr float kGrayMark = 100; // a*
    GrayApart ApartGray(std::vector<TouchActionPtr> const& actions, PixelSize photo, StopAsked const& stop = {});

    // What srup_engine_paint_strokes is to be given for the photo of `n` pixels in the tone. `marked`: PaintedColors of GrayApart::gray, or empty: no stroke.
    // `shown`: the share of a color that the engine lays on (srup_adapter_info::strokes_shown); the tone is there whole.
    std::vector<float> TonedForGray(std::vector<float> const& marked, size_t n, float shown);
}
