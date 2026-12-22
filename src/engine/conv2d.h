// 2-D convolution, NHWC, CUTLASS implicit GEMM on tensor cores: BF16 operands with float32 accumulation, or (f16) FP16
// operands with an FP16 accumulator, the bias and residual added in float32 in the epilogue.
#pragma once

#include <cuda_runtime.h>

#include "device.h"

namespace srup {

struct Conv2dArgs {
    const bf16* x = nullptr;  // [N, H, W, C]
    int N = 1, H = 0, W = 0, C = 0;
    const bf16* w = nullptr;  // [K, R, S, C]
    int K = 0, R = 3, S = 3;
    const bf16* bias = nullptr;  // [K] or null
    bf16* y = nullptr;           // [N, P, Q, K]
    float* y32 = nullptr;        // float32 output instead of y (then bias32 replaces bias)
    const float* bias32 = nullptr;
    // optional residual added after the bias (same type and shape as the output; may be the output itself):
    // BF16 y = bf16(res + bf16(conv + bias)), float32 y32 = res32 + (conv + bias32)
    const bf16* res = nullptr;
    const float* res32 = nullptr;
    int P = 0, Q = 0;
    int pad = 1;  // top/left zero padding; bottom/right padding follows from P, Q
    int stride = 1;
    int pad_top = -1;  // top padding when it differs from pad (a band of rows), -1: pad
    // FP16: x, w, bias, y and res hold FP16 values (in the 16-bit buffers above), the products are summed in FP16
    // (twice the tensor-core rate of float32 accumulation on GeForce cards), and the epilogue adds the bias and the
    // residual in float32: y = f16(res + (acc + bias)), y32 = res32 + (acc + bias32).
    bool f16 = false;
};

// C and K must be multiples of 8.
void conv2d_bf16(const Conv2dArgs& a, cudaStream_t stream);

// The threadblock tile conv2d_bf16 uses for these arguments (output pixels x output channels) and how many such
// threadblocks the device runs at once (one wave).
struct ConvLaunchShape {
    int tile_m = 128, tile_n = 128, wave = 1;
};
ConvLaunchShape conv2d_launch_shape(const Conv2dArgs& a);

// conv3x3(pad 1)(nearest_upsample_2x(x)) without the upsampled tensor: a stride-2 transposed convolution with the
// 4x4 kernel w4 = upconv2x_weights(w). y = bf16(conv + bias), [1, 2H, 2W, Cout].
struct UpConv2xArgs {
    const bf16* x = nullptr;  // [1, H, W, Cin]
    int H = 0, W = 0, Cin = 0, Cout = 0;
    const bf16* w4 = nullptr;    // [Cin, 4, 4, Cout]
    const bf16* bias = nullptr;  // [Cout]
    bf16* y = nullptr;           // [1, 2H, 2W, Cout]
    bool f16 = false;            // FP16 operands, output and accumulator (see Conv2dArgs::f16)
};
void upconv2x_bf16(const UpConv2xArgs& a, cudaStream_t stream);

}  // namespace srup
