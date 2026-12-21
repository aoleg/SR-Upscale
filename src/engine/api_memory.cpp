#include "api_memory.h"

#include <algorithm>

#include "flash_pipeline.h"
#include "int8_attention.h"
#include "linear_backend.h"
#include "w8a8.h"

namespace srup {

namespace {
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTokens = 4096;   // 64 x 64 patches of a 128 x 128 latent
constexpr int kPatch = 64;      // 2 x 2 x 16
constexpr int kHeadDim = 128;
// measured (engine allocations, RTX 5090, both VAE files): VAE weights with the 4x4 upsample kernels and float32
// copies, 295.9 MiB loaded minus the two GEMM workspaces
constexpr uint64_t kVaeDevice = 168 * kMiB;
// measured: the VAE's planned encode at 1024 px, the largest lease of the shared arena
constexpr uint64_t kVaeArena = 1056 * kMiB;
// TAEF1: its weights as BF16 with the 4x4 upsampling kernels (4.7 MiB), and its encode or decode at 1024 px: three
// 64-channel BF16 activations and the 8-channel input or output (TinyVae::scratch_bytes)
constexpr uint64_t kTaeDevice = 6 * kMiB;
constexpr uint64_t kTaeArena = 400 * kMiB;
// measured: GroupNorm partial sums and coefficients
constexpr uint64_t kGnScratch = 8 * kMiB;
// the stream-K kernels' workspace, allocated at load: the VAE's; the transformer's only with the stream-K test kernels
constexpr uint64_t kGemmWorkspace = 64 * kMiB;
// measured (RTX 5090, driver 621): process VRAM by DXGI minus the engine's own peak, over a load and a run: the CUDA
// context, kernel images and cuBLASLt. 585.6-589.9 MiB for BF16 weights (both INT8 paths' dequant included);
// 797.5-799.2 MiB with the fused INT8 kernels (146 MiB more at load, 62 MiB more at the first run: comfy-kitchen's
// INT8 kernel images and their local-memory reservation). About 10 MiB margin each; GPUs with fewer SMs need less.
// Measured while the GEMMs were on cuBLASLt; with CUTLASS the estimate stays 6-11 MiB above the measured peak in all
// six memcheck configurations (RTX 5090, 2026-12-17), so the constants are unchanged.
constexpr uint64_t kRuntime = 600 * kMiB;
constexpr uint64_t kRuntimeFused = 812 * kMiB;
// The parts of kRuntime that come after the CUDA context (428 MiB measured with the context alone): at the load,
// cuBLASLt and the kernel images, 157 MiB (BF16 kernels) or 303 MiB (with the fused INT8 kernels); at the first run
// beyond the engine's allocations, 4.5 or 66.5 MiB.
constexpr uint64_t kLoadExtra = 160 * kMiB, kLoadExtraFused = 306 * kMiB;
constexpr uint64_t kRunExtra = 8 * kMiB, kRunExtraFused = 70 * kMiB;
// Safety margin of the dedicated-memory checks: the free figure moves by up to about 150 MiB from one reading to
// the next under memory pressure, and the estimates are within +10 MiB.
constexpr uint64_t kDeviceMargin = 256 * kMiB;
uint64_t align256(uint64_t b) { return (b + 255) / 256 * 256; }
}  // namespace

uint64_t transformer_device_bytes(const TransformerInfo& t, bool fused) {
    const uint64_t D = t.model_dim, F = t.ff_dim, T = t.timesteps.size();
    const bool w8a8 = fused && t.precision == Precision::Int8ConvRot && have_w8a8() && t.convrot_group == 256;
    uint64_t b = D * kPatch * 2 + D * 2 + kPatch * D * 2 + kPatch * 2;  // embedding and output linears
    b += T * 2 * D * 2;                                                 // output modulation table
    if (t.generation == 'F') {  // per-block widths, a fused qkv with its bias, the bridge; no fixed RoPE table
        for (int i = 0; i < t.blocks; ++i) {
            const uint64_t I = static_cast<uint64_t>(t.block_heads[i]) * kHeadDim, Fb = t.block_ff[i];
            if (w8a8) b += (3 * I * D + 3 * I * 4) + (D * I + D * 4) + (Fb * D + Fb * 4) + (D * Fb + D * 4);
            else b += (3 * I * D + D * I + Fb * D + D * Fb) * 2;
            b += 3 * I * 2 + D * 2 + 2 * kHeadDim * 2;  // biases, query and key norms
            b += T * D * 4 + T * 6 * D * 2;             // cross-attention bias and modulation tables
        }
        b += D * D * 2 + D * 4;  // the bridge
        return b + (linear_backend() == LinearBackend::CutlassStreamK ? kGemmWorkspace : 0);
    }
    b += static_cast<uint64_t>(kTokens) * 64 * 8;                       // RoPE table (float2)
    uint64_t blk = 0;
    if (w8a8) blk += (3 * D * D + 3 * D * 4) + (D * D + D * 4) + (F * D + F * 4) + (D * F + D * 4);
    else blk += (3 * D * D + D * D + F * D + D * F) * 2;
    blk += 3 * D * 2 + D * 2 + 2 * kHeadDim * 2;  // biases, query and key norms
    blk += T * D * 4;                              // cross-attention bias table
    blk += T * 6 * D * 2;                          // modulation table
    return b + blk * t.blocks + (linear_backend() == LinearBackend::CutlassStreamK ? kGemmWorkspace : 0);
}

uint64_t vae_device_bytes(bool tiny) { return tiny ? kTaeDevice : kVaeDevice + kGemmWorkspace; }

uint64_t scratch_device_bytes(bool fused, srup_attention attention, bool tiny) {
    // the transformer's lease of the arena, laid out as in Transformer::predict
    const uint64_t L = kTokens, D = 2560, F = 10240, heads = 20;
    uint64_t tr = align256(L * kPatch * 2) * 2 + align256(L * D * 2) * 3 + align256(3 * L * D * 2) +
                  align256(L * F * 2);
    if (fused) tr += align256(L * std::max(D, F)) + align256(L * 4);
    switch (attention) {
        case SRUP_ATTENTION_INT8: tr += align256(int8_attention_scratch_bytes(static_cast<int>(L), heads)); break;
        case SRUP_ATTENTION_NAIVE: tr += align256(5 * L * L * 4) + 2 * align256(L * D * 4); break;
        case SRUP_ATTENTION_MEA: break;
        default: tr += align256(heads * L * 4); break;  // flash2: log-sum-exp
    }
    const uint64_t arena = std::max(tiny ? kTaeArena : kVaeArena, tr);
    // per tile: bicubic input (float32 RGB), mode (BF16), scaled latent, prediction, corrected latent (float32),
    // decoded tile (BF16 RGB)
    const uint64_t tile = 3ull * 1024 * 1024 * 4 + 16ull * 128 * 128 * (2 + 4 + 4 + 4) + 3ull * 1024 * 1024 * 2;
    return arena + tile + (tiny ? 0 : kGnScratch);
}

uint64_t flash_scratch_device_bytes(const TransformerInfo& t, int W, int H, int scale, bool w8a8, bool tiny) {
    return flash_arena_bytes(t, H, W, scale, w8a8, tiny ? kTaeArena : kVaeArena) + flash_buffer_bytes(H, W, scale) +
           (tiny ? 0 : kGnScratch);
}

const TransformerInfo& flash_official_info() {
    static const TransformerInfo t = [] {
        TransformerInfo i;
        i.generation = 'F';
        i.model_dim = 2560;
        i.ff_dim = 8960;
        i.heads = 20;
        i.head_dim = kHeadDim;
        i.blocks = kFlashBlocks;
        i.block_heads.assign(kFlashBlocks, 20);
        i.block_ff.assign(kFlashBlocks, 8960);
        return i;
    }();
    return t;
}

uint64_t runtime_device_bytes(bool fused) { return fused ? kRuntimeFused : kRuntime; }
uint64_t load_extra_bytes(bool fused) { return fused ? kLoadExtraFused : kLoadExtra; }
uint64_t run_extra_bytes(bool fused) { return fused ? kRunExtraFused : kRunExtra; }
uint64_t device_margin_bytes() { return kDeviceMargin; }

uint64_t job_host_bytes(const Grid& g) {
    const uint64_t input = 3ull * g.Wp * g.Hp * 4;
    if (g.whole) return input + 3ull * g.outW * g.outH * 4;
    const uint64_t tiles = static_cast<uint64_t>(g.count()) * 3 * kTileOut * kTileOut * 2;
    return input + tiles;
}

bool device_supported(int major, int minor) { return major > 8 || (major == 8 && minor >= 6); }

}  // namespace srup
