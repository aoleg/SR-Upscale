#include "taef1_kernels.h"

#include "common.h"

namespace srup {

namespace {

constexpr int kThreads = 256;

unsigned blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

__global__ void enc_input_kernel(const float* __restrict__ rgb, bf16* __restrict__ out, int HW) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= HW) return;
    bf16 v[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        float x = 0.0f;
        if (c < 3) {
            // pixels * 2 - 1 in float32, cast to the VAE's BF16; the encoder's x.add(1).div(2) in BF16 (the halving
            // is exact)
            const bf16 s = __float2bfloat16_rn(__fsub_rn(__fmul_rn(rgb[static_cast<size_t>(c) * HW + p], 2.0f), 1.0f));
            x = __fmul_rn(__bfloat162float(__float2bfloat16_rn(__fadd_rn(__bfloat162float(s), 1.0f))), 0.5f);
        }
        v[c] = __float2bfloat16_rn(x);
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(p) * 8) = *reinterpret_cast<const uint4*>(v);
}

__global__ void enc_output_kernel(const bf16* __restrict__ enc, bf16* __restrict__ mode, float* __restrict__ lq,
                                  int HW, float inv_scaling) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // over 16 * HW, planar
    if (i >= 16 * HW) return;
    const int c = i / HW, p = i % HW;
    const float v = __fadd_rn(__bfloat162float(enc[static_cast<size_t>(p) * 16 + c]), kTaeLatentOffset);
    lq[i] = v;
    mode[i] = __float2bfloat16_rn(__fmul_rn(v, inv_scaling));
}

__global__ void dec_input_kernel(const float* __restrict__ z, bf16* __restrict__ out, int HW) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // over HW * 16, NHWC
    if (i >= 16 * HW) return;
    const int p = i / 16, c = i % 16;
    // (latents - offset) in float32, cast to BF16; the decoder's tanh(x / 3) * 3 in BF16, each step rounded
    const float a = __bfloat162float(__float2bfloat16_rn(__fsub_rn(z[static_cast<size_t>(c) * HW + p], kTaeLatentOffset)));
    const float b = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(a, 3.0f)));
    const float t = __bfloat162float(__float2bfloat16_rn(tanhf(b)));
    out[i] = __float2bfloat16_rn(__fmul_rn(t, 3.0f));
}

__global__ void dec_output_kernel(const bf16* __restrict__ o, int cpad, bf16* __restrict__ out16,
                                  float* __restrict__ out32, int HW) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // over 3 * HW, planar
    if (i >= 3 * HW) return;
    const int c = i / HW, p = i % HW;
    // x.mul(2).sub(1) in BF16: the doubling is exact, the subtraction rounds once
    const float v2 = __fmul_rn(__bfloat162float(o[static_cast<size_t>(p) * cpad + c]), 2.0f);
    float v = __bfloat162float(__float2bfloat16_rn(__fsub_rn(v2, 1.0f)));
    v = fminf(fmaxf(v, -1.0f), 1.0f);
    if (out16) out16[i] = __float2bfloat16_rn(v);  // exact: v is a BF16 value
    else out32[i] = __fmul_rn(__fadd_rn(v, 1.0f), 0.5f);
}

__global__ void relu_kernel(uint4* __restrict__ x, size_t n8) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 u = x[i];
    bf16* v = reinterpret_cast<bf16*>(&u);
    const bf16 zero = __float2bfloat16_rn(0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __hgt(v[k], zero) ? v[k] : zero;  // a NaN becomes 0 (torch keeps it)
    x[i] = u;
}

}  // namespace

void tae_encoder_input(const float* rgb, bf16* out, int H, int W, cudaStream_t stream) {
    const int HW = H * W;
    enc_input_kernel<<<blocks(HW), kThreads, 0, stream>>>(rgb, out, HW);
    SRUP_CHECK_LAUNCH();
}

void tae_encoder_output(const bf16* enc, bf16* mode, float* lq, int h, int w, float scaling, cudaStream_t stream) {
    const int HW = h * w;
    enc_output_kernel<<<blocks(static_cast<size_t>(16) * HW), kThreads, 0, stream>>>(enc, mode, lq, HW, 1.0f / scaling);
    SRUP_CHECK_LAUNCH();
}

void tae_decoder_input(const float* z, bf16* out, int h, int w, cudaStream_t stream) {
    const int HW = h * w;
    dec_input_kernel<<<blocks(static_cast<size_t>(16) * HW), kThreads, 0, stream>>>(z, out, HW);
    SRUP_CHECK_LAUNCH();
}

void tae_decoder_output(const bf16* o, int cpad, bf16* bf16_out, float* rgb_out, int H, int W, cudaStream_t stream) {
    const int HW = H * W;
    dec_output_kernel<<<blocks(static_cast<size_t>(3) * HW), kThreads, 0, stream>>>(o, cpad, bf16_out, rgb_out, HW);
    SRUP_CHECK_LAUNCH();
}

void relu_bf16(bf16* x, size_t n, cudaStream_t stream) {
    SRUP_REQUIRE(n % 8 == 0, "relu_bf16: size must be a multiple of 8");
    relu_kernel<<<blocks(n / 8), kThreads, 0, stream>>>(reinterpret_cast<uint4*>(x), n / 8);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
