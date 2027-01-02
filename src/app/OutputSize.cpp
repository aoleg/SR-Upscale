#include "OutputSize.h"

#include <algorithm>
#include <cmath>

namespace srup_app
{
    namespace
    {
        uint32_t Round(double v) { return static_cast<uint32_t>(std::max(1.0, std::floor(v + 0.5))); }

        PixelSize Shaped(double w, double h, OutputSettings const& out)
        {
            double const n = out.Number();
            switch (out.mode)
            {
            case OutputMode::LongestSide: return w >= h ? PixelSize{Round(n), Round(n * h / w)} : PixelSize{Round(n * w / h), Round(n)};
            case OutputMode::ShortestSide: return w <= h ? PixelSize{Round(n), Round(n * h / w)} : PixelSize{Round(n * w / h), Round(n)};
            case OutputMode::Width: return {Round(n), Round(n * h / w)};
            case OutputMode::Height: return {Round(n * w / h), Round(n)};
            case OutputMode::Area: return {Round(n * std::sqrt(w / h)), Round(n * std::sqrt(h / w))};
            default: return {};
            }
        }

        constexpr char const* kModes[] = {"upscaled", "original", "longest_side", "shortest_side", "width", "height", "area"};
    }

    PixelSize OutputTarget(PixelSize source, OutputSettings const& out)
    {
        if (out.mode == OutputMode::Original) return source;
        return source.w && source.h ? Shaped(source.w, source.h, out) : PixelSize{};
    }

    bool Reaches(PixelSize input, int32_t scale, OutputSettings const& out)
    {
        int64_t const w = int64_t(input.w) * scale, h = int64_t(input.h) * scale, n = out.Number();
        switch (out.mode)
        {
        case OutputMode::LongestSide: return std::max(w, h) >= n;
        case OutputMode::ShortestSide: return std::min(w, h) >= n;
        case OutputMode::Width: return w >= n;
        case OutputMode::Height: return h >= n;
        case OutputMode::Area:
        {
            if (double(w) * double(h) >= double(n) * double(n)) return true;
            PixelSize const to = Shaped(double(w), double(h), out); // its sides are whole pixels, and can have a little less
            return w >= to.w && h >= to.h;
        }
        default: return true;
        }
    }

    PixelSize OutputOf(PixelSize source, OutputSettings const& out, PixelSize input, int32_t scale)
    {
        PixelSize const made = Upscaled(input, scale), target = OutputTarget(source, out);
        return target.w == 0 || !Reaches(input, scale, out) ? made : Least(target, made); // (the other side can come out a pixel short: never enlarged)
    }

    int32_t PickScale(PixelSize input, OutputSettings const& out, int32_t can)
    {
        int32_t last = 4;
        for (int32_t const scale : {1, 2, 4})
        {
            if (!(can & scale)) continue;
            if (Reaches(input, scale, out)) return scale;
            last = scale;
        }
        return last;
    }

    char const* OutputModeKey(OutputMode mode) { return kModes[std::clamp(static_cast<int>(mode), 0, 6)]; }

    bool ParseOutputMode(std::string_view key, OutputMode& mode)
    {
        for (int i = 0; i < 7; ++i)
            if (key == kModes[i]) return mode = static_cast<OutputMode>(i), true;
        return false;
    }

    std::string OutputSizeJson(OutputSettings const& out, PixelSize saved)
    {
        if (!out.Numbered()) return {};
        return std::string("\"output_size\": {\"mode\": \"") + OutputModeKey(out.mode) + "\", \"pixels\": " + std::to_string(out.Number()) + ", \"width\": " + std::to_string(saved.w) +
               ", \"height\": " + std::to_string(saved.h) + "}";
    }
}
