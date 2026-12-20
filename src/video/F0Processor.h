// F0: the frame function of video mode through the engine's C API (include/srup.h), one frame at a time as one
// picture job. Exact 2x and 4x run the engine at scale 2 or 4 with a Creativity preset; every other ratio (HD, Full
// HD, a source with non-square pixels) is resampled on the CPU to the output size and run at scale 1 with the
// timestep the ratio calls for (Modes.h), snapped to the nearest value baked into the model file.
//
// Not part of the srup_video library, which does not depend on the engine: the CMake target srup_video_f0 compiles
// this file into each program that uses it, with that program's way of linking the engine (the static library or
// srupengine.dll); a project outside CMake adds F0Processor.cpp itself.
#pragma once

#include <string>

#include "srup.h"
#include "video/Job.h"
#include "video/Modes.h"

namespace srup_video
{
    struct F0Settings
    {
        int32_t creativity = 4; // 0..8
        double overlap = 0.25;
        // The Creativity presets at x1, x2 and x4 and the values baked into the transformer file (srup_get_timesteps).
        // The scale-1 route (HD, Full HD, anamorphic sources) needs them; without them only exact 2x and 4x run.
        TimestepTable timesteps;
        // What else shapes the pixels and the job's identity should name (for example "INT8 path fused").
        std::string engineNote;
    };

    // Seconds spent, summed over the frames made since Begin.
    struct F0Times
    {
        int64_t frames = 0;
        double resample = 0; // the CPU resample to the engine's input size (scale-1 route), and back if needed
        double model = 0;    // the picture job: the copy into the engine, encoder, transformer and decoder per tile
        double blend = 0;    // the tiles blended into the frame
    };

    class F0Processor final : public FrameProcessor
    {
    public:
        // The engine stays the caller's: loaded before, destroyed after; used only from the thread that runs the job.
        F0Processor(srup_engine* engine, F0Settings settings);

        Status Begin(SourceInfo const& source, OutputPlan const& plan, std::string& identity) override;
        Status Process(Frame const& in, Frame& out, std::atomic<bool> const& cancel) override;

        // The route chosen by the last Begin, in words.
        std::string Describe() const { return describe_; }
        // Seconds the last frame took (resample, job, run, blend).
        double LastFrameSeconds() const { return lastSeconds_; }
        F0Times Times() const { return times_; }

    private:
        srup_engine* engine_;
        F0Settings settings_;
        OutputPlan plan_;
        srup_job_settings js_{};
        std::string describe_;
        double lastSeconds_ = 0;
        F0Times times_;
    };
}
