#include "Modes.h"

#include <algorithm>
#include <cmath>

namespace srup_video
{
    namespace
    {
        constexpr int32_t kMinSide = 16;
        constexpr int32_t kMaxSide = 8192;
        constexpr int32_t kMax4xSource = 2048;

        int32_t EvenAtMost(double v, int32_t limit)
        {
            int32_t e = int32_t(std::llround(v / 2.0)) * 2;
            if (e > limit) e = limit - (limit & 1);
            return std::max<int32_t>(2, e);
        }

        int32_t PadTo16(int32_t v) { return (16 - v % 16) % 16; }
    }

    char const* ModeName(OutputMode m)
    {
        switch (m)
        {
        case OutputMode::Hd: return "hd";
        case OutputMode::FullHd: return "fullhd";
        case OutputMode::X2: return "2x";
        case OutputMode::X4: return "4x";
        }
        return "?";
    }

    bool ParseMode(std::string const& name, OutputMode& out)
    {
        for (OutputMode m : {OutputMode::Hd, OutputMode::FullHd, OutputMode::X2, OutputMode::X4})
            if (name == ModeName(m))
            {
                out = m;
                return true;
            }
        return false;
    }

    Status PlanOutput(SourceInfo const& source, OutputMode mode, OutputPlan& out)
    {
        out = {};
        out.mode = mode;
        int32_t const w = source.width, h = source.height;
        if (w <= 0 || h <= 0) return Status::Error(Code::InvalidArgument, "The source has no picture size.");
        Rational sar = source.sampleAspect.Valid() ? source.sampleAspect : Rational{1, 1};
        double const sarValue = sar.Value();
        double const displayW = double(w) * sarValue; // stored orientation, square pixels

        if (mode == OutputMode::X2 || mode == OutputMode::X4)
        {
            int32_t s = mode == OutputMode::X2 ? 2 : 4;
            if (mode == OutputMode::X4 && (w > kMax4xSource || h > kMax4xSource))
                return Status::Error(Code::Unsupported, "4x of a picture larger than 2048 pixels on a side is not offered; choose 2x or Full HD.");
            out.width = w * s;
            out.height = h * s;
            out.sampleAspect = sar;
            out.ratio = double(s);
            out.engineScale = s;
            out.resampleWidth = w;
            out.resampleHeight = h;
            out.resample = false;
        }
        else
        {
            // The box follows the picture's stored orientation; a portrait picture gets the turned box.
            bool portrait = double(h) > displayW;
            int32_t boxW = mode == OutputMode::Hd ? 1280 : 1920;
            int32_t boxH = mode == OutputMode::Hd ? 720 : 1080;
            if (portrait) std::swap(boxW, boxH);
            double scale = std::min(double(boxW) / displayW, double(boxH) / double(h));
            out.width = EvenAtMost(displayW * scale, boxW);
            out.height = EvenAtMost(double(h) * scale, boxH);
            out.sampleAspect = {1, 1};
            bool rotatedQuarter = source.rotation == 90 || source.rotation == 270;
            out.turned = portrait != rotatedQuarter; // portrait as shown
            out.ratio = std::sqrt((double(out.width) / displayW) * (double(out.height) / double(h)));
            bool square = sar.num == sar.den;
            if (square && out.width == 2 * w && out.height == 2 * h)
                out.engineScale = 2;
            else if (square && out.width == 4 * w && out.height == 4 * h)
                out.engineScale = 4;
            else
                out.engineScale = 1;
            out.resample = out.engineScale == 1;
            out.resampleWidth = out.engineScale == 1 ? out.width : w;
            out.resampleHeight = out.engineScale == 1 ? out.height : h;
        }
        if (out.width < kMinSide || out.height < kMinSide || out.width > kMaxSide || out.height > kMaxSide)
            return Status::Error(Code::Unsupported, "The output would be " + std::to_string(out.width) + " x " + std::to_string(out.height) +
                                                        "; sides from 16 to 8192 pixels are supported.");
        out.padRight = PadTo16(out.resampleWidth);
        out.padBottom = PadTo16(out.resampleHeight);
        return Status::Success();
    }

    float TimestepForRatio(double ratio, int32_t creativity, TimestepTable const& table)
    {
        size_t i = size_t(std::clamp(creativity, 0, 8));
        auto at = [&](std::vector<float> const& v) { return v.empty() ? 0.0f : v[std::min(i, v.size() - 1)]; };
        float const x1 = at(table.x1), x2 = at(table.x2), x4 = at(table.x4);
        if (ratio >= 4.0) return x4;
        if (ratio >= 2.0)
        {
            double f = std::log2(ratio) - 1.0; // 0 at 2x, 1 at 4x
            return float(double(x2) + (double(x4) - double(x2)) * f);
        }
        if (ratio > 1.0) return std::max(x1, float(double(x2) * std::log2(ratio)));
        return x1;
    }

    float SnapToBaked(float t, std::vector<float> const& baked)
    {
        if (baked.empty()) return t;
        float best = baked.front();
        for (float b : baked)
        {
            float d = std::fabs(b - t), bd = std::fabs(best - t);
            if (d < bd || (d == bd && b < best)) best = b;
        }
        return best;
    }
}
