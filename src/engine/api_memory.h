// Memory figures for srup_estimate_memory and srup_identify_file: computed from tensor shapes and the engine's
// fixed tile size; the constants were measured on the engine itself (see the API description).
#pragma once

#include <cstddef>
#include <cstdint>

#include "model_info.h"
#include "srup.h"
#include "tiling.h"

namespace srup {

// Device bytes of the transformer's weights and tables as the loader allocates them, with its GEMM workspace only
// when the stream-K test kernels are chosen (--gemm cutlass-sk): the default kernels need none.
uint64_t transformer_device_bytes(const TransformerInfo& t, bool fused);
// Device bytes of the VAE's weights (the same for both Flux key layouts), with its GEMM workspace; tiny: TAEF1.
uint64_t vae_device_bytes(bool tiny);
// Shared arena, per-tile buffers and GroupNorm scratch, for tiles of tile_w x tile_h output pixels; tiny: the VAE
// is TAEF1.
uint64_t scratch_device_bytes(bool fused, srup_attention attention, bool tiny, int tile_w = kMaxTileOut,
                              int tile_h = kMaxTileOut);
// CUDA context and loaded kernels (measured); fused: the INT8 kernels are used.
uint64_t runtime_device_bytes(bool fused);
// What a load and a first run allocate outside the engine's allocator, once the context exists (measured).
uint64_t load_extra_bytes(bool fused);
uint64_t run_extra_bytes(bool fused);
// The margin srup_engine_load and srup_engine_run keep free in dedicated memory (see srup.h).
uint64_t device_margin_bytes();
// A job's input copy and its full tile cache.
uint64_t job_host_bytes(const Grid& g);
// RTX 30 or newer: compute capability 8.6 or higher.
bool device_supported(int major, int minor);

}  // namespace srup
