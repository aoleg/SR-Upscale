// Black-and-white sources and greyscale results (Settings > Output, "Save black-and-white sources as greyscale").
// Plain C++ with no WinRT dependency, so it can be tested on its own.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace srup_app
{
    // A source is black-and-white when the colour left after taking out its tint is small. The picture is reduced by
    // whole-number box averaging (k = max(1, floor(min(W, H) / kBwReduceTo)), partial blocks at the right and bottom
    // edges left out); per pixel Y = 0.299 R + 0.587 G + 0.114 B, Cb = 0.564 (B - Y), Cr = 0.713 (R - Y); the pixels
    // are put in 32 brightness bands (band = min(31, floor(Y / 8))) and each band's mean Cb and Cr is its tint; the
    // measure is the mean, over the pixels, of the length of (Cb, Cr) minus its band's tint. A neutral grey picture
    // and a toned print (sepia, cyanotype: the tint follows the brightness) measure near 0; a colour photograph has
    // colours that differ at the same brightness and measures several units. Black-and-white at or below
    // kBwResidueMax.
    inline constexpr double kBwResidueMax = 2.0;
    inline constexpr int32_t kBwReduceTo = 384;

    struct BwMeasure
    {
        double residue = 0.0;       // the measure above
        bool blackAndWhite = false; // residue <= kBwResidueMax
    };

    // Interleaved 8-bit RGB (stride in bytes). An empty image is not black-and-white.
    BwMeasure MeasureBlackAndWhite(uint8_t const* rgb, int32_t width, int32_t height, size_t stride);

    // The decision alone: decoded RGB in, yes or no out.
    inline bool IsBlackAndWhite(uint8_t const* rgb, int32_t width, int32_t height, size_t stride)
    {
        return MeasureBlackAndWhite(rgb, width, height, stride).blackAndWhite;
    }

    // One channel from interleaved RGB with the Rec. 601 luma weights: Y = (299 R + 587 G + 114 B + 500) / 1000,
    // rounded to nearest. `out` gets width * height bytes, rows packed. A toned source loses its tone on purpose.
    void LumaFromRgb(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, std::vector<uint8_t>& out);
}
