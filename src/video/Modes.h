// The four output modes as arithmetic: what size a mode gives for a source, how the model is to be run to reach it,
// and which timestep the ratio calls for (VIDEO-FAST-ANALYSIS 13.2, 13.6 and the revised rule of 14.3). Pure
// functions: no FFmpeg, no engine, no GPU, so the app can show the output size before a job starts.
#pragma once

#include <vector>

#include "VideoTypes.h"

namespace srup_video
{
    enum class OutputMode
    {
        Hd,     // the largest size inside 1280 x 720 at the source's display aspect, square pixels, even sides
        FullHd, // the same inside 1920 x 1080
        X2,     // twice the source's stored size in both directions, the source's pixel shape kept
        X4,     // four times
    };

    // "hd", "fullhd", "2x", "4x" (the CLI's names) and back; false for an unknown name.
    char const* ModeName(OutputMode m);
    bool ParseMode(std::string const& name, OutputMode& out);

    struct OutputPlan
    {
        OutputMode mode = OutputMode::Hd;
        int32_t width = 0;  // of the frames written, even
        int32_t height = 0;
        Rational sampleAspect{1, 1}; // 1:1 for HD and Full HD; the source's for 2x and 4x
        bool turned = false; // HD and Full HD of a portrait source (display height above width): the box is turned,
                             // 720 x 1280 and 1080 x 1920

        // Output over source in square pixels: the geometric mean of the horizontal and vertical ratios (they differ
        // only for an anamorphic source). Above 1 is an enlargement.
        double ratio = 1.0;

        // How the frame function reaches the output with today's engine (plan F0): engineScale 2 or 4 when the
        // ratio is exactly that in both directions with square pixels in and out (always for 2x and 4x), else 1:
        // the frame is first resampled on the CPU to width x height and the model runs at scale 1 with the timestep
        // of TimestepForRatio. resampleWidth/Height is the size handed to the engine (the output size at scale 1,
        // the source size at scale 2 or 4).
        int32_t engineScale = 1;
        int32_t resampleWidth = 0;
        int32_t resampleHeight = 0;
        bool resample = false; // the CPU resample is needed (scale 1, or a source with non-square pixels)

        // For a frame path that works in 16-pixel tokens (phase 2): replicate-pad the model's input on the right and
        // bottom to these multiples, crop the same from the result. Today's engine pads by itself and ignores these.
        int32_t padRight = 0;
        int32_t padBottom = 0;
    };

    // The plan for a source (SourceInfo: width, height, sampleAspect, rotation are used). Code::Unsupported when the
    // output would be smaller than 16 or larger than 8192 pixels on a side (4x of a source above 2048 is refused, as
    // the job would take days and the encoders cannot hold it).
    Status PlanOutput(SourceInfo const& source, OutputMode mode, OutputPlan& out);

    // The model's timesteps, from the model file: the nine Creativity presets (0 to 8) at x1, x2 and x4, and every
    // value baked into the file (the engine runs only those).
    struct TimestepTable
    {
        std::vector<float> x1, x2, x4; // nine each, index = Creativity
        std::vector<float> baked;
    };

    // The timestep for a resample by `ratio` at a Creativity (0 to 8), before snapping:
    // - ratio >= 2: interpolated between the x2 and x4 presets on a log2 scale of the ratio (4 and above: the x4 one);
    // - 1 < ratio < 2: x2 preset x log2(ratio) (analysis 14.3: the x2 value is too strong below 2x), but not below
    //   the x1 preset, which is what the model was calibrated with for a picture at its own size;
    // - ratio <= 1 (a source at or above the output): the x1 preset.
    float TimestepForRatio(double ratio, int32_t creativity, TimestepTable const& table);
    // The baked value nearest to t (ties go to the smaller); t itself when `baked` is empty.
    float SnapToBaked(float t, std::vector<float> const& baked);
}
