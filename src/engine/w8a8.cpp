#include "w8a8.h"

#include <stdexcept>
#include <string>

namespace srup {

#ifdef SRUP_HAVE_INT8

// Launchers compiled from the pinned comfy-kitchen sources (ops/int8_linear.cu, ops/cutlass_gemm_int8.cu).
extern "C" void launch_quantize_int8_rowwise_convrot64_kernel(const void* input, void* output, void* scales,
                                                              int64_t num_rows, int64_t num_cols, int group_size,
                                                              int input_dtype_code, bool stochastic, int act_code,
                                                              uint64_t seed, const void* act_weight, float act_eps,
                                                              cudaStream_t stream);
extern "C" bool launch_cutlass_int8_dequant(const void* A, const void* B, const void* xs, const void* ws,
                                            const void* bias, void* D, int64_t M, int64_t N, int64_t K,
                                            int out_dtype_code, cudaStream_t stream);

// cutlass_gemm_int8.cu refers to comfy-kitchen's Turing (sm_75) kernel from an entry point this engine does not
// call; Turing is below the supported GPUs, so the symbol only has to exist.
extern "C" bool launch_cutlass_turing_int8_dequant_strided(const void*, const void*, const void*, const void*,
                                                           const void*, void*, int64_t, int64_t, int64_t, int64_t,
                                                           int, bool, cudaStream_t) {
    return false;
}

namespace {
constexpr int kDtypeBf16 = 2;  // comfy::DTYPE_CODE_BFLOAT16
constexpr int kActNone = 0;    // comfy::kActNone
}  // namespace

bool have_w8a8() { return true; }

void w8a8_linear(const bf16* X, const int8_t* Wq, const float* ws, const bf16* bias, bf16* Y, int8_t* xq,
                 float* xs, int M, int N, int K, int group, cudaStream_t stream) {
    // the reference's call: deterministic rounding, no fused input activation, seed 0
    launch_quantize_int8_rowwise_convrot64_kernel(X, xq, xs, M, K, group, kDtypeBf16, false, kActNone, 0, nullptr,
                                                  0.0f, stream);
    SRUP_CUDA(cudaGetLastError());
    if (!launch_cutlass_int8_dequant(xq, Wq, xs, ws, bias, Y, M, N, K, kDtypeBf16, stream))
        throw std::runtime_error("INT8 GEMM: no CUTLASS configuration accepted M=" + std::to_string(M) +
                                 " N=" + std::to_string(N) + " K=" + std::to_string(K));
}

#else

bool have_w8a8() { return false; }

void w8a8_linear(const bf16*, const int8_t*, const float*, const bf16*, bf16*, int8_t*, float*, int, int, int, int,
                 cudaStream_t) {
    throw std::runtime_error("this build has no INT8 kernels (SRUP_INT8=OFF)");
}

#endif

}  // namespace srup
