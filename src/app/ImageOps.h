// The application's own image operations (UI design 3.3 and 5.3): the pre-resize before the engine, and after the
// model Color fix, Fidelity, Restore colors and Sharpen. Plain C++, testable on its own; each call may use several threads.
//
// Order after the model: Color fix (towards the original's colours), Fidelity (mix with the original enlarged by the
// engine's per-tile bicubic), Restore colors (the colour model's transform, ColorRestore.h), Sharpen. Images are
// interleaved RGB float in [0, 1].
#pragma once

#include <srup.h>

#include <cstdint>
#include <vector>

#include "Settings.h"
#include "Sizes.h"

namespace srup_app
{
    struct FloatImage
    {
        int32_t w = 0, h = 0;
        std::vector<float> px; // w * h * 3

        float* Row(int32_t y) { return px.data() + size_t(y) * w * 3; }
        float const* Row(int32_t y) const { return px.data() + size_t(y) * w * 3; }
    };

    // AdaIN's per-channel statistics: of the original (target) and of the model's output (source).
    struct ColorStats
    {
        bool valid = false;
        double targetMean[3]{}, targetStd[3]{};
        double sourceMean[3]{}, sourceStd[3]{};
    };

    // Restore colors: the picture's colour transform, applied pixel by pixel by the engine (srup_color_apply).
    using ColorApplyFn = srup_status (*)(const srup_color_transform*, const srup_color_apply_options*, float*, size_t);
    struct ColorStep
    {
        ColorApplyFn apply = nullptr; // the engine's srup_color_apply; nullptr = off
        srup_color_transform transform{};
        double weight = 0;            // 0..1, as ColorWeight gives it for the mode
        double keepTint = 0;          // 0..1
        bool Active() const { return apply && weight > 0; }
    };

    struct PostOptions
    {
        double fidelity = 0;   // 0..1: 0 the upscaled image only, 1 the original enlarged
        double sharpen = 0;    // 0..2
        SharpenMethod sharpenMethod = SharpenMethod::Bilateral;
        ColorFix colorFix = ColorFix::None;
        ColorStats stats;      // for AdaIN
        ColorStep color;       // Restore colors; per picture, so PostOptionsFrom leaves it off

        bool IsIdentity() const { return fidelity <= 0 && sharpen <= 0 && colorFix == ColorFix::None && !color.Active(); }
        bool NeedsBicubic() const { return fidelity > 0 || colorFix == ColorFix::Wavelet; }
    };

    PostOptions PostOptionsFrom(UpscaleOptions const& o);

    // How far (in pixels) the operations reach: a change of one pixel alters the result this far around it.
    int32_t OperationsMargin(PostOptions const& post);

    // Applies the operations to `image` in place. `bicubic` is the original enlarged, same size (needed when
    // NeedsBicubic(); otherwise ignored). Pixels beyond the image edge repeat the edge. `beforeColor`, when given,
    // receives the image as it is before Restore colors and Sharpen (the viewer recolours it at once on a change).
    void ApplyOperations(PostOptions const& post, FloatImage& image, FloatImage const& bicubic, FloatImage* beforeColor = nullptr);

    // Where `covered` is 0, takes the nearest covered pixel of the row, else of the column: keeps the filters from
    // reading undefined pixels next to tiles not computed yet. All zero leaves the image as it is.
    void FillUncovered(FloatImage& image, std::vector<uint8_t> const& covered);

    // The pre-resize (UI design 3.3): `region` of the 8-bit RGB source resampled to dw x dh with a Lanczos-3 filter,
    // widened when reducing so that it averages, as image editors do. Rounds to the nearest 8-bit value.
    std::vector<uint8_t> ResizeRgb8(uint8_t const* src, int32_t sw, int32_t sh, SourceRect region, int32_t dw, int32_t dh);

    // The engine's 8-bit conversion (truncating, as the reference does): v -> uint8(min(max(v * 255, 0), 255)).
    inline uint8_t ToByte(float v)
    {
        float const s = v * 255.0f;
        return static_cast<uint8_t>(s <= 0.0f ? 0.0f : s >= 255.0f ? 255.0f : s);
    }
}
