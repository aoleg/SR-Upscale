// The models for video mode in the CLI: loads the engine and reads the model's timesteps for F0
// (video/F0Processor.h).
#pragma once

#include <string>

#include "srup.h"
#include "video/Modes.h"

struct VideoModelOptions {
    std::wstring transformer, vae;
    int32_t device = 0;  // CUDA device index
    srup_int8_path int8 = SRUP_INT8_DEFAULT;
};

// Loads the engine (synchronous; the GPU lock is the caller's business). `table` receives the Creativity presets and
// the values baked into the transformer, read from the engine's own model description (the C API has no call for
// them). `describe` names what was loaded.
srup_video::Status LoadVideoModels(const VideoModelOptions& o, srup_engine** engine, srup_video::TimestepTable& table,
                                   std::string& describe);
