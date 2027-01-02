// "True size": a soft scan holds less detail than its file has pixels. The photo is measured and reduced to the size its detail needs; the upscale is of that
// (InputSize.h).
// Plain C++, no threads kept, nothing remembered: the application and the command line share it.
#pragma once

#include "Sizes.h"

#include "srup.h"

#include <cstdint>
#include <string>
#include <vector>

namespace srup_app
{
    // What may still be tuned, all in one place.
    struct TrueSizeTuning
    {
        double times = 2;            // so many times the measured share is kept: the model copes with blur, and small letters stay whole
        double limit = 0.9;          // where that much would be kept, the photo stays as it is
        int32_t tile = 224;          // the shorter side keeps this at least: one tile at 4x
        int32_t leastEdges = 60;     // with fewer edges than this nothing is known
    };

    struct TrueSizeEdge
    {
        double y = 0, x = 0;   // in pixels of the photo
        double width = 0;      // sigma of the blur that makes such an edge, the same
    };
    struct TrueSizeMeasure
    {
        int32_t edges = 0;      // clear ones that were found
        double fifth = 0;       // the width that a fifth of them stay under; 0: too few
        double area = 0;        // the same of the sharpest area of the photo, about; 0: no area has enough
        double share = 1;       // of the side length, 0..1, that holds the detail
        double byFifth = 1, byArea = 1; // what each of the two says
    };
    // Interleaved 8-bit RGB, `stride` in bytes. All of the photo is looked at, on several threads.
    TrueSizeMeasure MeasureTrueSize(uint8_t const* rgb, int32_t width, int32_t height, size_t stride);
    // The second half of it, for tests: what the edges found in a photo of this size say.
    TrueSizeMeasure JudgeEdges(std::vector<TrueSizeEdge> const& edges, int32_t width, int32_t height);

    enum class TrueSizeWhy
    {
        Active,
        Sharp,       // the photo holds what it shows
        Small,       // less would be left than a tile
        Unknown,     // too few edges to say
    };
    struct TrueSizePlan
    {
        TrueSizeWhy why = TrueSizeWhy::Unknown;
        double share = 1;        // of the side length, that is kept
        PixelSize input;         // the photo reduced
        bool Active() const { return why == TrueSizeWhy::Active; }
    };
    // `share`: set by hand, else 0 for the measured one.
    TrueSizePlan PlanTrueSize(PixelSize photo, TrueSizeMeasure const& measure, double share = 0, TrueSizeTuning const& tuning = {});
}
