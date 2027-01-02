// "Input size": the most of a photo that goes into the model, so that a large scan does not take an hour. The result is the scale times what goes in, which is
// this or what True size finds, whichever is smaller. And the sizes that the arrows of the size boxes step through. Plain C++; the application and the
// command line share it.
#pragma once

#include "Settings.h"
#include "Sizes.h"
#include "TrueSize.h"

#include <cstdint>
#include <string>

namespace srup_app
{
    // The choices, in the order of the list.
    inline constexpr ResizeMode kInputModes[] = {ResizeMode::None, ResizeMode::Area, ResizeMode::LongestSide, ResizeMode::ShortestSide,
                                                 ResizeMode::Width, ResizeMode::Height, ResizeMode::WidthAndHeight, ResizeMode::Auto};
    // Of Area: the side of a square with as many pixels.
    inline constexpr int32_t kLeastLimit = 256, kMostLimit = 16384, kLeastAuto = 1024;

    // What Area begins with, in bytes: by the memory of the card (of the smallest in use), and a step lower with little main memory. 0: not known.
    int32_t AutoLimit(uint64_t card, uint64_t memory);
    bool InputLimited(ResizeSettings const& r); // whether there is a limit; training buckets are none
    // What the record says of it and of True size, "resize": {...}. measure: of the photo, with True size. byTrueSize: that decided what goes in.
    std::string InputSizeJson(UpscaleOptions const& o, TrueSizeMeasure const& measure, PixelSize photo, PixelSize input, bool byTrueSize);

    enum class SizeKind { Area, Long, Short }; // Long: the longest side, and the width; Short: the shortest, and the height
    SizeKind SizeKindOf(OutputMode mode);
    SizeKind SizeKindOf(ResizeMode mode); // of its one number
    // The next one in that direction; `from` itself at the end of them. print: those of 300 dpi prints too.
    int32_t NextSize(SizeKind kind, bool print, int32_t from, bool up);
    // What an arrow, the wheel or a key does to such a box: it goes up or down by this, which nobody types. 0: `now` was typed.
    inline constexpr double kSizeArrow = 0.25;
    int32_t SizeArrow(double was, double now);
}
