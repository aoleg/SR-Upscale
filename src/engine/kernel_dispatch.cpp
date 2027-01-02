// Runtime dispatch between the Turing (sm_75) and Ampere+ (sm_86/89/120) CUTLASS GEMM and Conv2D objects.
// Keeping the dispatch in plain C++ lets srup_gemm/srup_conv2d compile for sm_86+ only and srup_gemm_sm75/
// srup_conv2d_sm75 compile for sm_75 only.
#include "conv2d.h"
#include "device.h"
#include "gemm.h"
#include "linear_backend.h"
#include "mea_attention.h"

#include <stdexcept>

namespace srup {

#ifdef SRUP_HAVE_SM75
void gemm_run_sm75(const GemmDesc& d, void* ws, size_t wsb, cudaStream_t stream);
ConvLaunchShape conv2d_launch_shape_f16_sm75(const Conv2dArgs& a);
void conv2d_f16_sm75(const Conv2dArgs& a, cudaStream_t stream);
void upconv2x_f16_sm75(const UpConv2xArgs& a, cudaStream_t stream);
#endif

#ifdef SRUP_HAVE_SM80
void gemm_run_sm80(const GemmDesc& d, void* ws, size_t wsb, cudaStream_t stream);
bool cutlass_linear_sm80(LinearBackend b, const bf16* X, const bf16* W, const bf16* bias, bf16* Y, int M, int N, int K,
                         void* ws, size_t ws_bytes, cudaStream_t s);
ConvLaunchShape conv2d_launch_shape_sm80(const Conv2dArgs& a);
void conv2d_bf16_sm80(const Conv2dArgs& a, cudaStream_t stream);
void upconv2x_bf16_sm80(const UpConv2xArgs& a, cudaStream_t stream);
#endif

Gemm::Gemm(size_t workspace_bytes) {
    if (workspace_bytes) workspace_.alloc(workspace_bytes);
}

void Gemm::run(const GemmDesc& d, cudaStream_t stream, void* workspace, size_t workspace_bytes) {
    if (d.M == 0 || d.N == 0) return;
    SRUP_REQUIRE(d.beta == 0.0f, "gemm: beta must be 0");
    SRUP_REQUIRE(!(d.bias && d.out != OutType::BF16), "gemm: bias epilogue only with BF16 output");
    SRUP_REQUIRE(!(d.bias && d.batch > 1), "gemm: no bias in a batched GEMM");
    void* ws = workspace ? workspace : workspace_.get();
    const size_t wsb = workspace ? workspace_bytes : workspace_.bytes();
    if (current_device_is_turing()) {
#ifdef SRUP_HAVE_SM75
        gemm_run_sm75(d, ws, wsb, stream);
        return;
#else
        throw std::runtime_error("this build has no RTX 20 (sm_75) GEMM kernels");
#endif
    }
#ifdef SRUP_HAVE_SM80
    gemm_run_sm80(d, ws, wsb, stream);
#else
    throw std::runtime_error("this build has no RTX 30+ (sm_86+) GEMM kernels");
#endif
}

bool cutlass_linear(LinearBackend b, const bf16* X, const bf16* W, const bf16* bias, bf16* Y, int M, int N, int K,
                    void* ws, size_t ws_bytes, cudaStream_t s) {
    if (current_device_is_turing()) return false;
#ifdef SRUP_HAVE_SM80
    return cutlass_linear_sm80(b, X, W, bias, Y, M, N, K, ws, ws_bytes, s);
#else
    (void)b; (void)X; (void)W; (void)bias; (void)Y; (void)M; (void)N; (void)K; (void)ws; (void)ws_bytes; (void)s;
    return false;
#endif
}

ConvLaunchShape conv2d_launch_shape(const Conv2dArgs& a) {
    if (current_device_is_turing()) {
        SRUP_REQUIRE(a.f16, "conv2d: BF16 convolutions are not supported on RTX 20 GPUs");
#ifdef SRUP_HAVE_SM75
        return conv2d_launch_shape_f16_sm75(a);
#else
        throw std::runtime_error("this build has no RTX 20 (sm_75) convolution kernels");
#endif
    }
#ifdef SRUP_HAVE_SM80
    return conv2d_launch_shape_sm80(a);
#else
    throw std::runtime_error("this build has no RTX 30+ (sm_86+) convolution kernels");
#endif
}

void conv2d_bf16(const Conv2dArgs& a, cudaStream_t stream) {
    SRUP_REQUIRE(a.C % 8 == 0 && a.K % 8 == 0, "conv2d: C and K must be multiples of 8");
    if (current_device_is_turing()) {
        SRUP_REQUIRE(a.f16, "conv2d: BF16 convolutions are not supported on RTX 20 GPUs");
#ifdef SRUP_HAVE_SM75
        conv2d_f16_sm75(a, stream);
        return;
#else
        throw std::runtime_error("this build has no RTX 20 (sm_75) convolution kernels");
#endif
    }
#ifdef SRUP_HAVE_SM80
    conv2d_bf16_sm80(a, stream);
#else
    throw std::runtime_error("this build has no RTX 30+ (sm_86+) convolution kernels");
#endif
}

void upconv2x_bf16(const UpConv2xArgs& a, cudaStream_t stream) {
    SRUP_REQUIRE(a.Cin % 8 == 0 && a.Cout % 8 == 0 && a.bias,
                 "upconv2x: Cin and Cout must be multiples of 8, bias needed");
    if (current_device_is_turing()) {
        SRUP_REQUIRE(a.f16, "upconv2x: BF16 convolutions are not supported on RTX 20 GPUs");
#ifdef SRUP_HAVE_SM75
        upconv2x_f16_sm75(a, stream);
        return;
#else
        throw std::runtime_error("this build has no RTX 20 (sm_75) convolution kernels");
#endif
    }
#ifdef SRUP_HAVE_SM80
    upconv2x_bf16_sm80(a, stream);
#else
    throw std::runtime_error("this build has no RTX 30+ (sm_86+) convolution kernels");
#endif
}

#ifndef SRUP_HAVE_SM80
void mea_attention_bf16_hdim128(const bf16*, const bf16*, const bf16*, int, bf16*, int, int, int, float,
                                cudaStream_t) {
    throw std::runtime_error("MEA attention is not available in an sm_75-only build");
}
#endif

}  // namespace srup
