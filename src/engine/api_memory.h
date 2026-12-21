// Memory figures for srup_estimate_memory and srup_identify_file: computed from tensor shapes and the engine's
// fixed tile size; the constants were measured on the engine itself (see the API description).
#pragma once

#include <cstddef>
#include <cstdint>

#include "model_info.h"
#include "srup.h"
#include "tiling.h"

namespace srup {

// Device bytes of the transformer's weights and tables as the loader allocates them, with its GEMM workspace.
uint64_t transformer_device_bytes(const TransformerInfo& t, bool fused);
// Device bytes of the VAE's weights (the same for both Flux key layouts), with its GEMM workspace; tiny: TAEF1.
uint64_t vae_device_bytes(bool tiny);
// Shared arena, per-tile buffers and GroupNorm scratch; tiny: the VAE is TAEF1.
uint64_t scratch_device_bytes(bool fused, srup_attention attention, bool tiny);
// A Flash transformer's run over a whole W x H picture at the scale: the shared arena (the transformer's lease or
// the VAE's, whichever is larger), the pipeline's picture buffers and the GroupNorm scratch. w8a8: the fused INT8
// kernels are used.
uint64_t flash_scratch_device_bytes(const TransformerInfo& t, int W, int H, int scale, bool w8a8, bool tiny);
// The official Flash file's layout (widest attention 20 heads, widest feed-forward 8960), for estimates made from
// srup_file_info alone.
const TransformerInfo& flash_official_info();
// CUDA context and loaded kernels (measured); fused: the INT8 kernels are used.
uint64_t runtime_device_bytes(bool fused);
// What a load and a first run allocate outside the engine's allocator, once the context exists (measured).
uint64_t load_extra_bytes(bool fused);
uint64_t run_extra_bytes(bool fused);
// The margin srup_engine_load and srup_engine_run keep free in dedicated memory (see srup.h).
uint64_t device_margin_bytes();
// A job's input copy and its full tile cache (whole-picture jobs: the result in float32).
uint64_t job_host_bytes(const Grid& g);
// RTX 30 or newer: compute capability 8.6 or higher.
bool device_supported(int major, int minor);

}  // namespace srup
