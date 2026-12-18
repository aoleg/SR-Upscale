// Greyscale sources and greyscale results (Settings > Output, "Save grey pictures as greyscale"). Plain C++ with no
// WinRT dependency, so it can be tested on its own.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace srup_app
{
    // A source is grey when, with d = max(|R - G|, |G - B|) per pixel, the mean of d is at most kGreyMeanMax and the
    // 99.9th percentile of d at most kGreyPercentileMax. Exactly grey files have d = 0 everywhere; a grey JPEG saved
    // in colour has a level or two of chroma noise; a toned print (sepia, cyanotype) has a mean of several levels and
    // stays colour. The owner's measurement on the dataset: no colour photograph came near (smallest mean about 11).
    inline constexpr double kGreyMeanMax = 1.0;
    inline constexpr int kGreyPercentileMax = 8;
    inline constexpr double kGreyPercentile = 0.999;

    struct GreyMeasure
    {
        double meanD = 0.0;  // mean of d over the pixels
        int percentileD = 0; // 99.9th percentile of d (from a 256-bin histogram, exact)
        bool grey = false;   // both within their limits
    };

    // Every pixel of interleaved 8-bit RGB (stride in bytes). A 4-megapixel image takes a few milliseconds, so no
    // subsampling is done. An empty image is not grey.
    GreyMeasure MeasureGrey(uint8_t const* rgb, int32_t width, int32_t height, size_t stride);

    // One channel from interleaved RGB with the Rec. 601 luma weights: Y = (299 R + 587 G + 114 B + 500) / 1000,
    // rounded to nearest. `out` gets width * height bytes, rows packed.
    void LumaFromRgb(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, std::vector<uint8_t>& out);
}
