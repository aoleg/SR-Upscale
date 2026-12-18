// Auto (training buckets), task 5: the three numbers that choose a picture's recipe (the design session's
// auto-buckets-spec.md, section 5): the print-screen score of the whole source, and the detail in the top octave
// ("top") and the grain of its crop reduced to the bucket. Plain C++ with no WinRT dependency, so a later
// command-line folder mode can use the same code; every constant is here.
//
// The reference values were made with Pillow on 8-bit pictures, so these follow its 8-bit conventions where it
// matters: luma as Pillow's "L", 2 x 2 means rounded, BICUBIC (a = -0.5) with an 8-bit pass per direction, and
// GaussianBlur as Pillow approximates it (three box blurs, each rounded to 8 bits).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace srup_app
{
    struct CropBox;
    struct PictureMeasures;
    struct PixelSize;

    namespace measure
    {
        // ---- the print-screen score (5.1) ----
        inline constexpr int32_t kScreenPatch = 256;      // N: patch side, a power of two
        inline constexpr int32_t kScreenMaxPatches = 6;   // per axis
        inline constexpr double kScreenDarkest = 30;      // a patch with a mean luma below this is left out
        inline constexpr double kScreenBrightest = 225;   // ... or above this
        inline constexpr int32_t kScreenMinPatches = 3;   // fewer left: score 0
        inline constexpr int32_t kScreenRingLow = 42;     // rings normalised and searched: 42 <= radius < 127
        inline constexpr int32_t kScreenRingHigh = 127;
        inline constexpr int32_t kScreenMinAxis = 2;      // bins with |fx| or |fy| up to this are not searched
        inline constexpr double kScreenMedianEps = 1e-6;  // added to each ring's median
        inline constexpr double kScreenFloor = 0.25;      // each normalised value at least this before the geometric mean
        inline constexpr double kScreenCut = 10.0;        // screened at this score or more

        // ---- detail and grain (5.2) ----
        inline constexpr float kGrainBlurRadius = 1.0f;   // Pillow GaussianBlur(radius), its sigma
        inline constexpr int32_t kGrainBlurPasses = 3;    // Pillow's box passes
        inline constexpr int32_t kGrainBlock = 16;        // block side for the noise statistics
        inline constexpr double kGrainPercentile = 20;    // the flattest fifth

        // ---- the choice (5.3): faithful when top or grain is above the slider's value ----
        struct DetailCut
        {
            double top, grain;
        };
        inline constexpr DetailCut kDetailCuts[3] = {{9.0, 4.0}, {7.0, 3.0}, {6.0, 2.5}};
        inline constexpr int32_t kSliderCount = 3;
    }

    // Pillow's "L" of 8-bit RGB (Rec. 601, rounded): (19595 R + 38470 G + 7471 B + 32768) >> 16.
    void PillowLuma(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, int32_t channels, std::vector<uint8_t>& out);

    struct ScreenResult
    {
        double score = 0;  // 0 when the source is too small or has too few usable patches
        double period = 0; // in source pixels, of the strongest bin
        int32_t patches = 0;
    };
    // 5.1 on a luma plane (width x height, packed).
    ScreenResult MeasureScreen(uint8_t const* luma, int32_t width, int32_t height);

    struct DetailResult
    {
        double top = 0, grain = 0;
    };
    // 5.2 on R, the crop reduced to the bucket, and H, the crop reduced to half the bucket (width / 2 x height / 2),
    // both 8-bit luma, packed. As the reference measured them (and the cuts were set on): both reductions straight from
    // the source with Pillow's BOX filter, not H as 2 x 2 means of R.
    DetailResult MeasureDetail(uint8_t const* r, uint8_t const* half, int32_t width, int32_t height);

    // The pieces of 5.2, for the tests. Pillow's resize (Resample.c): two passes, horizontal first, 8-bit between
    // them, 22-bit fixed-point weights; the box is in source pixels (left, top, right, bottom). Its BOX filter gives
    // equal weight to each pixel whose centre falls in the output pixel's window: not an area average.
    enum class PillowFilter { Box, Bicubic };
    struct SourceBox
    {
        double left, top, right, bottom;
    };
    std::vector<uint8_t> PillowResize(uint8_t const* src, int32_t width, int32_t height, size_t stride, int32_t channels, SourceBox box,
                                      int32_t outWidth, int32_t outHeight, PillowFilter filter);
    std::vector<uint8_t> PillowGaussianBlur(uint8_t const* luma, int32_t width, int32_t height, float radius, int32_t passes);
    // numpy's percentile with linear interpolation (the values are sorted in place).
    double PercentileLinear(std::vector<double>& values, double percent);

    // All three for a decoded source (RGB, 3 channels) and its placement: the screen score on the whole source;
    // top and grain when the crop is at least as large as the bucket, on the crop reduced to the bucket and to half
    // of it (Pillow's BOX in 8-bit RGB, then luma).
    PictureMeasures MeasurePicture(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, CropBox const& crop, PixelSize bucket);
}
