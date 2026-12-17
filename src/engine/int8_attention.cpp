#include "int8_attention.h"

#include <stdexcept>

namespace srup {

namespace {
constexpr int kHead = 128;
constexpr int kBlkQ = 128;   // query block of the quantizer and the kernel
constexpr int kWarpQ = 32;   // head size 128
constexpr int kCtaK = 128;   // comfy-kitchen's choice for unmasked head size 128 and more than 1024 keys
constexpr int kDtypeBf16 = 2;

size_t round16(size_t b) { return (b + 15) / 16 * 16; }

struct Layout {
    size_t qi, ki, vi, qs, ks, vs, anchors, total;
};

Layout layout(int L, int H) {
    const size_t padded = static_cast<size_t>((L + kCtaK - 1) / kCtaK) * kCtaK;
    Layout l{};
    size_t off = 0;
    auto take = [&](size_t bytes) {
        const size_t at = off;
        off += round16(bytes);
        return at;
    };
    l.qi = take(static_cast<size_t>(H) * L * kHead);
    l.ki = take(static_cast<size_t>(H) * L * kHead);
    l.vi = take(static_cast<size_t>(H) * kHead * padded);
    l.qs = take(4 * static_cast<size_t>(H) * ((L + kBlkQ - 1) / kBlkQ) * kWarpQ);
    l.ks = take(4 * static_cast<size_t>(H) * (padded / kCtaK) * 4);
    l.vs = take(4 * static_cast<size_t>(H) * kHead);
    l.anchors = take(4 * static_cast<size_t>(H));
    l.total = off;
    return l;
}
}  // namespace

#ifdef SRUP_HAVE_INT8

// Launchers compiled from the pinned comfy-kitchen sources (backends/cuda/sage_attention/).
extern "C" void launch_quant_qk_per_thread_int8(const void* q, void* q_int8, void* q_scale, const void* k, void* k_int8,
                                                void* k_scale, int B, int H_q, int Lq, int H_kv, int Lk, int C,
                                                int BLKQ, int WARPQ, int BLKK, int WARPK, int64_t q_stride_b,
                                                int64_t q_stride_h, int64_t q_stride_n, int64_t k_stride_b,
                                                int64_t k_stride_h, int64_t k_stride_n, int input_dtype_code,
                                                void* anchor_indices, cudaStream_t stream);
extern "C" void launch_quant_v_int8_kernel(const void* v, void* out, void* scale, int B, int H, int N, int D,
                                           int padded_N, int64_t sb, int64_t sh, int64_t sn, int input_dtype_code,
                                           cudaStream_t stream);
extern "C" bool launch_sage_attn_kernel(const void* q, const void* k, const void* v, void* o, const void* q_scale,
                                        const void* k_scale, const void* v_scale, const void* mask,
                                        int64_t mask_stride_b, int64_t mask_stride_h, int64_t mask_stride_q,
                                        int64_t mask_stride_k, int mask_dtype_code, int cta_k, int B, int Lq, int Lk,
                                        int H_q, int H_kv, int D, int64_t q_st_bz, int q_st_n, int64_t q_st_h,
                                        int64_t k_st_bz, int k_st_n, int64_t k_st_h, int64_t v_st_bz, int64_t v_st_h,
                                        int v_st_d, int64_t o_st_bz, int o_st_n, int64_t o_st_h, float sm_scale,
                                        int output_dtype_code, cudaStream_t stream, const float* mask_tile_bias,
                                        float* expanded_output);

// sage_attn_launcher.cu refers to comfy-kitchen's Turing (sm_75) and A100 decode kernels, which it reaches only
// on those GPUs; both are below or outside the supported RTX 30/40/50 range, so the symbols only have to exist.
extern "C" bool launch_turing_cross_int8(int8_t*, int8_t*, int8_t*, void*, float*, float*, const float*, int, int,
                                         int, int, int, int, float, const float*, const float*, int64_t, int64_t,
                                         cudaStream_t) {
    return false;
}
extern "C" bool launch_turing_dense_int8(const int8_t*, const int8_t*, const int8_t*, void*, const float*,
                                         const float*, const float*, int, int, int, int, int, int, int, int, float,
                                         const float*, int64_t, int64_t, cudaStream_t) {
    return false;
}
extern "C" bool launch_turing_short_int8(const int8_t*, const int8_t*, const int8_t*, void*, const float*,
                                         const float*, const float*, int, int, int, int, int, int, int, int64_t,
                                         int, int64_t, int64_t, int, int64_t, int64_t, int64_t, int, int64_t, int,
                                         int64_t, float, int, cudaStream_t) {
    return false;
}

bool have_int8_attention() { return true; }

size_t int8_attention_scratch_bytes(int L, int heads) { return layout(L, heads).total; }

// The call sequence of comfy-kitchen's sage_sdpa binding (dlpack_bindings.cpp, launch_sage_sdpa) for one batch,
// no mask, BF16 in and out, with strides that read Q, K and V straight out of the fused projection.
void int8_attention_bf16(const bf16* q, const bf16* k, const bf16* v, int64_t ld, bf16* o, int64_t ld_o, int L,
                         int heads, float scale, void* scratch, cudaStream_t stream) {
    const Layout l = layout(L, heads);
    auto* base = static_cast<uint8_t*>(scratch);
    void *qi = base + l.qi, *ki = base + l.ki, *vi = base + l.vi;
    void *qs = base + l.qs, *ks = base + l.ks, *vs = base + l.vs, *anchors = base + l.anchors;
    const int padded = (L + kCtaK - 1) / kCtaK * kCtaK;
    const int64_t sb = ld * L;
    launch_quant_qk_per_thread_int8(q, qi, qs, k, ki, ks, 1, heads, L, heads, L, kHead, kBlkQ, kWarpQ, kCtaK, kCtaK,
                                    sb, kHead, ld, sb, kHead, ld, kDtypeBf16, anchors, stream);
    launch_quant_v_int8_kernel(v, vi, vs, 1, heads, L, kHead, padded, sb, kHead, ld, kDtypeBf16, stream);
    // quantized Q and K are packed per head [H, L, 128]; V is [H, 128, padded L]
    const int64_t qk_h = static_cast<int64_t>(L) * kHead;
    const int64_t v_h = static_cast<int64_t>(kHead) * padded;
    launch_sage_attn_kernel(qi, ki, vi, o, qs, ks, vs, nullptr, 0, 0, 0, 0, -1, kCtaK, 1, L, L, heads, heads, kHead,
                            heads * qk_h, kHead, qk_h, heads * qk_h, kHead, qk_h, heads * v_h, v_h, padded,
                            ld_o * L, static_cast<int>(ld_o), kHead, scale, kDtypeBf16, stream, nullptr, nullptr);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(std::string("INT8 attention: ") + cudaGetErrorString(err));
}

#else

bool have_int8_attention() { return false; }
size_t int8_attention_scratch_bytes(int L, int heads) { return layout(L, heads).total; }
void int8_attention_bf16(const bf16*, const bf16*, const bf16*, int64_t, bf16*, int64_t, int, int, float, void*,
                         cudaStream_t) {
    throw std::runtime_error("this build has no INT8 kernels (SRUP_INT8=OFF)");
}

#endif

}  // namespace srup
