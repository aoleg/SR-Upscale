#include "InputSize.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace srup_app
{
    int32_t AutoLimit(uint64_t card, uint64_t memory)
    {
        static constexpr int32_t kSteps[] = {1024, 1280, 1536, 2048};
        double const gib = double(card) / 1073741824.0;
        int step = gib < 10 ? 0 : gib < 14 ? 1 : gib < 18 ? 2 : 3;
        if (memory && double(memory) / 1073741824.0 < 15 && step > 0) --step; // (16 GB is a little less than that to programs)
        return kSteps[step];
    }

    bool InputLimited(ResizeSettings const& r) { return r.mode != ResizeMode::None && r.mode != ResizeMode::Auto; }

    std::string InputSizeJson(UpscaleOptions const& o, TrueSizeMeasure const& measure, PixelSize photo, PixelSize input, bool byTrueSize)
    {
        ResizeSettings const& r = o.resize;
        char const* const mode = r.mode == ResizeMode::Area            ? "area"
                                 : r.mode == ResizeMode::LongestSide    ? "longest_side"
                                 : r.mode == ResizeMode::ShortestSide   ? "shortest_side"
                                 : r.mode == ResizeMode::Width          ? "width"
                                 : r.mode == ResizeMode::Height         ? "height"
                                 : r.mode == ResizeMode::WidthAndHeight ? "width_and_height"
                                                                        : "none";
        auto const entry = [](char const* name, double v) {
            char text[64];
            std::snprintf(text, sizeof text, ", \"%s\": %.6g", name, v);
            return std::string(text);
        };
        std::string j = std::string("\"resize\": {\"mode\": \"") + mode + "\"";
        if (r.mode == ResizeMode::Area) j += entry("area", r.area);
        else if (InputLimited(r))
        {
            if (r.mode != ResizeMode::Height) j += entry("width", r.width); // (of a side, too)
            if (r.mode == ResizeMode::Height || r.mode == ResizeMode::WidthAndHeight) j += entry("height", r.height);
        }
        if (o.trueSize)
        {
            j += ", \"true_size\": true";
            if (r.keep > 0) j += entry("keep", r.keep); // set by hand
            if (measure.edges > 0) j += entry("measured", measure.share) + entry("edges", measure.edges);
        }
        if (input != photo) j += entry("result_width", input.w) + entry("result_height", input.h) + ", \"decided_by\": \"" + (byTrueSize ? "true_size" : "input_size") + "\"";
        return j + "}";
    }

    SizeKind SizeKindOf(OutputMode mode)
    {
        if (mode == OutputMode::Area) return SizeKind::Area;
        return mode == OutputMode::ShortestSide || mode == OutputMode::Height ? SizeKind::Short : SizeKind::Long;
    }

    SizeKind SizeKindOf(ResizeMode mode)
    {
        if (mode == ResizeMode::Area) return SizeKind::Area;
        return mode == ResizeMode::ShortestSide || mode == ResizeMode::Height ? SizeKind::Short : SizeKind::Long;
    }

    int32_t NextSize(SizeKind kind, bool print, int32_t from, bool up)
    {
        std::vector<int32_t> sizes;
        if (kind == SizeKind::Area) sizes = {512, 768, 1024, 1280, 1536, 2048, 3072, 4096}, print = false;
        else if (kind == SizeKind::Long) sizes = {512, 768, 1024, 1280, 1536, 1920, 2048, 2560, 3072, 3840, 4096, 6000, 7680};
        else sizes = {480, 576, 720, 768, 1024, 1080, 1440, 2160, 4320};
        if (print) // 15, 18, 25, 30 and 42 cm; 10, 13, 20, 21 and 30
        {
            static constexpr int32_t kLong[] = {1800, 2100, 3000, 3508, 4961}, kShort[] = {1200, 1500, 2400, 2480, 3508};
            sizes.insert(sizes.end(), std::begin(kind == SizeKind::Long ? kLong : kShort), std::end(kind == SizeKind::Long ? kLong : kShort));
            std::sort(sizes.begin(), sizes.end());
        }
        if (up)
        {
            auto const next = std::upper_bound(sizes.begin(), sizes.end(), from);
            return next == sizes.end() ? from : *next;
        }
        auto const at = std::lower_bound(sizes.begin(), sizes.end(), from);
        return at == sizes.begin() ? from : *std::prev(at);
    }

    int32_t SizeArrow(double was, double now)
    {
        double const by = now - was;
        return !(std::abs(std::abs(by) - kSizeArrow) < 1e-6) ? 0 : by > 0 ? 1 : -1; // (an empty box: no number)
    }
}
