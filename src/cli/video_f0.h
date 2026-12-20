// F0: the frame function of video mode through today's engine API (srup.h), one frame at a time as one picture job.
// Exact 2x and 4x run the engine at scale 2 or 4 with a Creativity preset; every other ratio (HD, Full HD, a source
// with non-square pixels) is resampled on the CPU to the output size and run at scale 1 with the timestep the ratio
// calls for (video/Modes.h), snapped to the nearest value baked into the model file.
#pragma once

#include <atomic>
#include <string>

#include "srup.h"
#include "video/Job.h"

struct F0Options {
    std::wstring transformer, vae;
    int32_t creativity = 4;          // 0..8
    int32_t device = 0;              // CUDA device index
    srup_int8_path int8 = SRUP_INT8_DEFAULT;
    double overlap = 0.25;
};

class F0Processor final : public srup_video::FrameProcessor {
public:
    ~F0Processor() override;
    // Loads the engine (synchronous; the GPU lock is the caller's business) and reads the model's timesteps.
    srup_video::Status Load(const F0Options& o, srup_cancel* cancel);
    std::string Describe() const { return describe_; }

    srup_video::Status Begin(const srup_video::SourceInfo& source, const srup_video::OutputPlan& plan,
                             std::string& identity) override;
    srup_video::Status Process(const srup_video::Frame& in, srup_video::Frame& out,
                               const std::atomic<bool>& cancel) override;

    // Seconds spent in the engine for the last frame (resample, job, run, blend).
    double LastFrameSeconds() const { return last_seconds_; }

private:
    F0Options opt_;
    srup_engine* engine_ = nullptr;
    srup_video::TimestepTable table_;
    std::string fingerprints_, describe_;
    srup_video::OutputPlan plan_;
    srup_job_settings js_{};
    double last_seconds_ = 0;
};
