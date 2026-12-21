// The ImageSR diffusion transformer (50 blocks, width 2560) on the GPU, BF16 weights and activations.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "device.h"
#include "gemm.h"
#include "linear_backend.h"
#include "model_info.h"

namespace srup {

class SafeTensorsWriter;

// naive: everything after Q K^T in float32 (scores, softmax, P V), then BF16 (correctness baseline);
// mea: the memory-efficient kernel of PyTorch's SDPA (what the reference runs on Windows).
enum class AttentionKind { Naive, Mea, Flash2, Int8 };
// int8: SageAttention from comfy-kitchen (INT8 Q, K, V; approximate).
// "naive", "mea", "flash2" or "int8"; throws on anything else (or on a backend this build lacks).
AttentionKind parse_attention(const std::string& name);

// How INT8 ConvRot files run. fused: INT8 weights stay resident and each block linear quantizes its input
// per row and multiplies in INT8 (W8A8, the reference's route); dequant: the weights are dequantized to BF16
// at load and the BF16 path runs. BF16 files ignore it.
enum class Int8Path { Fused, Dequant };
// "fused" or "dequant"; throws on anything else (or on fused in a build without the INT8 kernels).
Int8Path parse_int8_path(const std::string& name);

class Transformer {
public:
    static constexpr int kLatent = 128;  // latent tile edge
    static constexpr int kTokens = (kLatent / 2) * (kLatent / 2);

    explicit Transformer(const std::filesystem::path& file, Int8Path int8 = Int8Path::Fused);
    // Two-phase form: open() loads into an empty transformer; if it throws, the object keeps what was loaded so far,
    // for the caller to release (the C interface releases it on another thread).
    Transformer() = default;
    void open(const std::filesystem::path& file, Int8Path int8 = Int8Path::Fused);

    const TransformerInfo& info() const { return info_; }
    size_t weight_bytes() const { return weight_bytes_; }
    bool w8a8() const { return w8a8_; }
    // Index of t in the file's baked timesteps; throws if t is not baked.
    int timestep_index(float t) const;

    // lq: device fp32 planar [16, 128, 128] (scaled latent); pred: fp32 planar [16, 128, 128]. Not for Flash.
    void predict(const float* lq, float t, float* pred, cudaStream_t stream);

    // Flash (generation 'F') only: the whole latent in one pass. lq: device fp32 planar [16, lh, lw], lh and lw even
    // and at least 2; pred: the same shape. Scratch grows with lh * lw (see flash_scratch_bytes).
    bool flash() const { return info_.generation == 'F'; }
    void predict_whole(const float* lq, int lh, int lw, float t, float* pred, cudaStream_t stream);
    // Device scratch of predict_whole for a latent of lh x lw (the arena lease; attention needs none of its own).
    static uint64_t flash_scratch_bytes(const TransformerInfo& info, int lh, int lw, bool w8a8);
    // Test switch: the float32 neighbourhood attention kernel instead of the tensor-core one.
    void set_flash_naive_attention(bool on) { flash_naive_ = on; }

    // Test aid: when set, predict() stores intermediate tensors under the reference's dump names.
    void set_debug_dump(SafeTensorsWriter* w, std::vector<int> blocks) {
        dbg_ = w;
        dbg_blocks_ = std::move(blocks);
    }
    void release_scratch();
    // The scratch memory, by default the transformer's own; the upscaler gives the VAE and the transformer the same.
    void set_arena(std::shared_ptr<SharedArena> a) { arena_ = std::move(a); }
    void set_attention(AttentionKind k) { attention_ = k; }

private:
    CancelPoints cancel_points_{2};
    struct Block {
        // Flash: each block's head count and feed-forward width (the 4B: heads_ and F_); the attention's inner width
        // I = heads * 128 (the 4B: D)
        int heads = 0, F = 0;
        DeviceBuffer qkv_w, qkv_b;  // [3I, D], [3I]
        DeviceBuffer o_w, o_b;      // [D, I], [D]
        DeviceBuffer ff_in, ff_out; // [F, D], [D, F]
        // W8A8: the same four weights in INT8 ([N, K], rotated) with one fp32 scale per output row
        DeviceBuffer qkv_q, o_q, ffi_q, ffo_q;
        DeviceBuffer qkv_s, o_s, ffi_s, ffo_s;
        DeviceBuffer q_norm, k_norm;  // [128]
        DeviceBuffer mod;    // BF16 [T, 6D]: attention shift, scale, gate; feed-forward shift, scale, gate
        DeviceBuffer xbias;  // fp32 [T, D]
    };
    void load(const SafeTensors& st, Int8Path int8);
    void linear(const bf16* X, const DeviceBuffer& w, const DeviceBuffer& wq, const DeviceBuffer& ws,
                const bf16* bias, bf16* Y, int N, int K, cudaStream_t stream, int M = kTokens);
    // A per-tile BF16 linear (kTokens rows, Flash: M) on the library linear_backend() names.
    void tile_linear(const bf16* X, const bf16* W, const bf16* bias, bf16* Y, int N, int K, cudaStream_t stream,
                     int M = kTokens);
    void attention(const bf16* qkv, bf16* out, cudaStream_t stream);
    void tap(const std::string& name, const void* p, DType dt, std::vector<int64_t> shape, size_t bytes,
             cudaStream_t stream);
    bool tap_block(int b) const;

    TransformerInfo info_;
    int D_ = 0, F_ = 0, heads_ = 0, T_ = 0;
    size_t weight_bytes_ = 0;
    bool w8a8_ = false;
    int group_ = 0;
    DeviceBuffer emb_w_, emb_b_;   // [D, 64], [D]
    DeviceBuffer out_w_, out_b_;   // [64, D], [64]
    DeviceBuffer out_mod_;         // BF16 [T, 2D]: shift, scale
    DeviceBuffer rope_;            // float2 [kTokens, 64] (not Flash: its table is per picture, in the arena)
    DeviceBuffer bridge_w_, bridge_b_;  // Flash: BF16 [D, D], fp32 [D]
    std::vector<Block> blocks_;
    bool flash_naive_ = false;

    // scratch: one lease of the arena per predict(), laid out in a fixed order
    std::shared_ptr<SharedArena> arena_ = std::make_shared<SharedArena>();
    bf16 *tok_in_ = nullptr, *x_ = nullptr, *h_ = nullptr, *qkv_ = nullptr, *att_ = nullptr, *ff_ = nullptr,
         *tok_out_ = nullptr;
    int8_t* xq_ = nullptr;
    float *xs_ = nullptr, *scores_ = nullptr, *v32_ = nullptr, *o32_ = nullptr, *lse_ = nullptr;
    void* att8_ = nullptr;
    // a workspace only for the stream-K test kernels (--gemm cutlass-sk): the default linears and the attention's
    // float32 products need none
    Gemm gemm_{linear_backend() == LinearBackend::CutlassStreamK ? Gemm::kWorkspace : 0};
    // default attention (owner's decision, 2026-12-16): FlashAttention-2 when it is built, else the reference's kernel
#ifdef SRUP_HAVE_FLASH2
    AttentionKind attention_ = AttentionKind::Flash2;
#else
    AttentionKind attention_ = AttentionKind::Mea;
#endif
    // FlashAttention-2 kernel variant for this transformer's device (Flash2Variant), chosen at its first attention;
    // per transformer, not per process: several devices of different architectures run at the same time
    int flash2_variant_ = -1;
    SafeTensorsWriter* dbg_ = nullptr;
    std::vector<int> dbg_blocks_;
};

}  // namespace srup
