// The models for video mode in the CLI: loads the engine and reads the model's timesteps for F0
// (video/F0Processor.h).
#pragma once

#include <string>
#include <vector>

#include "srup.h"
#include "video/Modes.h"

struct VideoModelOptions {
    std::wstring transformer, vae;
    int32_t device = 0;  // CUDA device index
    srup_int8_path int8 = SRUP_INT8_DEFAULT;
    srup_vae_precision vae_precision = SRUP_VAE_FP16;
};

// Loads the engine (synchronous; the GPU lock is the caller's business). `table` receives the Creativity presets and
// the values baked into the transformer (srup_get_timesteps). `describe` names what was loaded.
srup_video::Status LoadVideoModels(const VideoModelOptions& o, srup_engine** engine, srup_video::TimestepTable& table,
                                   std::string& describe);
