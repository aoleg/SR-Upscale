#include "upscale_kernels.h"

#include "common.h"

namespace srup {

namespace {

__device__ __forceinline__ float hann(int i, int T, bool first_half_one, bool second_half_one) {
    if (i < T / 2 && first_half_one) return 1.0f;
    if (i >= T / 2 && second_half_one) return 1.0f;
    // torch: 2 * math.pi * arange(T) -> float32, / T, cos, 0.5 - 0.5 * c
    const float a = __fdiv_rn(__fmul_rn(static_cast<float>(i), 6.283185307179586f), static_cast<float>(T));
    return __fsub_rn(0.5f, __fmul_rn(0.5f, cosf(a)));
}

__global__ void blend_kernel(float* __restrict__ acc, float* __restrict__ wts, int outH, int outW,
                             const float* __restrict__ tile, int T, int top, int left, bool bt, bool bb, bool bl,
                             bool br) {
    const size_t n = static_cast<size_t>(T) * T;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int y = static_cast<int>(i / T), x = static_cast<int>(i % T);
        const float w = __fmul_rn(hann(y, T, bt, bb), hann(x, T, bl, br));
        const size_t o = static_cast<size_t>(top + y) * outW + (left + x);
        const size_t plane = static_cast<size_t>(outH) * outW;
        for (int c = 0; c < 3; ++c) acc[c * plane + o] = __fadd_rn(acc[c * plane + o], __fmul_rn(tile[c * n + i], w));
        wts[o] = __fadd_rn(wts[o], w);
    }
}

__global__ void finalize_kernel(const float* __restrict__ acc, const float* __restrict__ wts, int outH, int outW,
                                float* __restrict__ out, int H, int W) {
    const size_t n = static_cast<size_t>(H) * W;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int y = static_cast<int>(i / W), x = static_cast<int>(i % W);
        const size_t o = static_cast<size_t>(y) * outW + x;
        const float w = fmaxf(wts[o], 1e-6f);
        const size_t plane = static_cast<size_t>(outH) * outW;
        for (int c = 0; c < 3; ++c) out[c * n + i] = __fdiv_rn(acc[c * plane + o], w);
    }
}

__global__ void window_kernel(float* __restrict__ out, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T) out[i] = hann(i, T, false, false);
}

unsigned grid_for(size_t n) {
    const size_t b = (n + 255) / 256;
    return static_cast<unsigned>(b < 65535u * 16 ? b : 65535u * 16);
}

}  // namespace

void blend_tile(float* acc, float* wts, int outH, int outW, const float* tile, int T, int top, int left, bool b_top,
                bool b_bottom, bool b_left, bool b_right, cudaStream_t stream) {
    blend_kernel<<<grid_for(static_cast<size_t>(T) * T), 256, 0, stream>>>(acc, wts, outH, outW, tile, T, top, left,
                                                                          b_top, b_bottom, b_left, b_right);
    SRUP_CHECK_LAUNCH();
}

void blend_window_table(float* host_out, int T) {
    float* d = nullptr;
    SRUP_CUDA(cudaMalloc(&d, static_cast<size_t>(T) * 4));
    window_kernel<<<(T + 255) / 256, 256>>>(d, T);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpy(host_out, d, static_cast<size_t>(T) * 4, cudaMemcpyDeviceToHost);
    cudaFree(d);
    SRUP_CUDA(e);
}

void blend_finalize(const float* acc, const float* wts, int outH, int outW, float* out, int H, int W,
                    cudaStream_t stream) {
    finalize_kernel<<<grid_for(static_cast<size_t>(H) * W), 256, 0, stream>>>(acc, wts, outH, outW, out, H, W);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
