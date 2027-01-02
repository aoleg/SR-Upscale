// Turing (sm_75, RTX 20 series) matrix multiplies:
// - FP16 tensor-core CUTLASS Sm75 kernels (16x8x8, 2 stages, float32 accumulation) for the FP16 Flux VAE attention.
// - Plain float32 SIMT (Sm50) for the float32 auxiliary networks (selection, skin, sky) and naive attention PV.
// - Tiled float32-accumulating BF16 TN kernel (zero temporary allocations, CUDA Graph capture safe, zero FP16 overflow
//   risk) for the 4B INT8 transformer's small non-block layers (patch embedding, output layer, modulation, LoRA).
#include "gemm.h"

#include <stdexcept>
#include <string>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle_streamk.h"

namespace srup {

namespace {

using cutlass::layout::ColumnMajor;
using cutlass::layout::RowMajor;
using Identity = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;
using StreamK = cutlass::gemm::threadblock::ThreadblockSwizzleStreamK;
using f16_t = cutlass::half_t;

template <class Op>
bool try_launch(const typename Op::Arguments& a, void* ws, size_t ws_bytes, cudaStream_t s) {
    if (Op::can_implement(a) != cutlass::Status::kSuccess) return false;
    if (Op::get_workspace_size(a) > ws_bytes) return false;
    Op op;
    const cutlass::Status st = op(a, ws, s);
    if (st != cutlass::Status::kSuccess) {
        SRUP_CUDA(cudaStreamSynchronize(s));
        throw std::runtime_error(std::string("CUTLASS GEMM (sm_75) failed: ") + cutlassGetStatusString(st));
    }
    return true;
}

template <class Op>
void launch(const typename Op::Arguments& a, void* ws, size_t ws_bytes, cudaStream_t s, const char* what) {
    if (!try_launch<Op>(a, ws, ws_bytes, s))
        throw std::runtime_error(std::string("CUTLASS cannot run the GEMM (sm_75 ") + what + ") M=" +
                                 std::to_string(a.problem_size.m()) + " N=" + std::to_string(a.problem_size.n()) +
                                 " K=" + std::to_string(a.problem_size.k()));
}

template <class LayoutB, class ElementC, int TM, int TN, int TK, int WM, int WN, int WK, class Swizzle>
struct Tc75 {
    static constexpr int kAlignC = 128 / cutlass::sizeof_bits<ElementC>::value;
    using Epi = cutlass::epilogue::thread::LinearCombination<ElementC, kAlignC, float, float>;
    using Op = cutlass::gemm::device::GemmUniversal<f16_t, RowMajor, f16_t, LayoutB, ElementC, RowMajor, float,
                                                    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
                                                    cutlass::gemm::GemmShape<TM, TN, TK>,
                                                    cutlass::gemm::GemmShape<WM, WN, WK>,
                                                    cutlass::gemm::GemmShape<16, 8, 8>, Epi, Swizzle, 2, 8, 8>;

    static typename Op::Arguments args(const GemmDesc& d) {
        const bool batched = d.batch > 1;
        return typename Op::Arguments(
            batched ? cutlass::gemm::GemmUniversalMode::kBatched : cutlass::gemm::GemmUniversalMode::kGemm,
            cutlass::gemm::GemmCoord(d.M, d.N, d.K), batched ? d.batch : 1, {d.alpha, d.bias ? 1.0f : 0.0f},
            static_cast<const void*>(d.A), static_cast<const void*>(d.B),
            d.bias ? static_cast<const void*>(d.bias) : d.C, d.C, d.stride_a, d.stride_b,
            d.bias ? 0 : d.stride_c, d.stride_c, d.lda, d.ldb, d.bias ? 0 : d.ldc, d.ldc);
    }
    static void run(const GemmDesc& d, void* ws, size_t ws_bytes, cudaStream_t s, const char* what) {
        launch<Op>(args(d), ws, ws_bytes, s, what);
    }
};

struct SimtF32_75 {
    using Epi = cutlass::epilogue::thread::LinearCombination<float, 1, float, float>;
    using Op = cutlass::gemm::device::GemmUniversal<float, RowMajor, float, RowMajor, float, RowMajor, float,
                                                    cutlass::arch::OpClassSimt, cutlass::arch::Sm50,
                                                    cutlass::gemm::GemmShape<128, 128, 8>,
                                                    cutlass::gemm::GemmShape<32, 64, 8>,
                                                    cutlass::gemm::GemmShape<1, 1, 1>, Epi, Identity, 2, 1, 1>;

    static void run(const GemmDesc& d, void* ws, size_t ws_bytes, cudaStream_t s) {
        const bool batched = d.batch > 1;
        typename Op::Arguments a(batched ? cutlass::gemm::GemmUniversalMode::kBatched
                                         : cutlass::gemm::GemmUniversalMode::kGemm,
                                 cutlass::gemm::GemmCoord(d.M, d.N, d.K), batched ? d.batch : 1, {d.alpha, 0.0f}, d.A,
                                 d.B, d.C, d.C, d.stride_a, d.stride_b, d.stride_c, d.stride_c, d.lda, d.ldb, d.ldc,
                                 d.ldc);
        launch<Op>(a, ws, ws_bytes, s, "float32");
    }
};

using HDP128x128_75 = Tc75<ColumnMajor, f16_t, 128, 128, 32, 64, 64, 32, Identity>;
using HDP64x64_75 = Tc75<ColumnMajor, f16_t, 64, 64, 32, 32, 32, 32, Identity>;
using HLinF32_75 = Tc75<ColumnMajor, float, 128, 128, 32, 64, 64, 32, Identity>;
using HNnSmall_75 = Tc75<RowMajor, f16_t, 64, 64, 32, 32, 32, 32, StreamK>;
using HNnLarge_75 = Tc75<RowMajor, f16_t, 128, 128, 32, 64, 64, 32, StreamK>;

// Tiled BF16 TN GEMM with float32 accumulation: C[b, m, n] = alpha * sum_k A[b, m, k] * B[b, n, k] (+ bias[n]).
// Used on sm_75 for the 4B INT8 model's small non-block layers (patch embedding, output layer, modulation, LoRA)
// and naive-attention scores. Keeps exact BF16 range and float32 sums with no temporary allocations (graph-safe).
template <typename OutT>
__global__ void bf16_tn_gemm_kernel(const bf16* __restrict__ A, int64_t lda, int64_t stride_a,
                                    const bf16* __restrict__ B, int64_t ldb, int64_t stride_b,
                                    const bf16* __restrict__ bias, OutT* __restrict__ C, int64_t ldc, int64_t stride_c,
                                    int M, int N, int K, float alpha) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];

    const int tx = threadIdx.x;  // 0..15
    const int ty = threadIdx.y;  // 0..15
    const int m0 = blockIdx.y * 32;
    const int n0 = blockIdx.x * 32;
    const int b = blockIdx.z;

    const bf16* Ab = A + b * stride_a;
    const bf16* Bb = B + b * stride_b;
    OutT* Cb = C + b * stride_c;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    const int r0 = m0 + ty, r1 = r0 + 16;
    const int c0 = n0 + ty, c1 = c0 + 16;

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int ka = k0 + tx, kb = ka + 16;
        As[ty][tx] = (r0 < M && ka < K) ? __bfloat162float(Ab[r0 * lda + ka]) : 0.0f;
        As[ty][tx + 16] = (r0 < M && kb < K) ? __bfloat162float(Ab[r0 * lda + kb]) : 0.0f;
        As[ty + 16][tx] = (r1 < M && ka < K) ? __bfloat162float(Ab[r1 * lda + ka]) : 0.0f;
        As[ty + 16][tx + 16] = (r1 < M && kb < K) ? __bfloat162float(Ab[r1 * lda + kb]) : 0.0f;

        Bs[ty][tx] = (c0 < N && ka < K) ? __bfloat162float(Bb[c0 * ldb + ka]) : 0.0f;
        Bs[ty][tx + 16] = (c0 < N && kb < K) ? __bfloat162float(Bb[c0 * ldb + kb]) : 0.0f;
        Bs[ty + 16][tx] = (c1 < N && ka < K) ? __bfloat162float(Bb[c1 * ldb + ka]) : 0.0f;
        Bs[ty + 16][tx + 16] = (c1 < N && kb < K) ? __bfloat162float(Bb[c1 * ldb + kb]) : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float a0 = As[ty][k];
            const float a1 = As[ty + 16][k];
            const float b0 = Bs[tx][k];
            const float b1 = Bs[tx + 16][k];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }

    auto store = [&](int r, int c, float v) {
        if (r >= M || c >= N) return;
        float out = alpha * v;
        if (bias) out += __bfloat162float(bias[c]);
        if constexpr (std::is_same_v<OutT, float>) {
            Cb[r * ldc + c] = out;
        } else {
            Cb[r * ldc + c] = __float2bfloat16_rn(out);
        }
    };
    const int oc0 = n0 + tx, oc1 = oc0 + 16;
    store(r0, oc0, acc00);
    store(r0, oc1, acc01);
    store(r1, oc0, acc10);
    store(r1, oc1, acc11);
}

}  // namespace

void gemm_run_sm75(const GemmDesc& d, void* ws, size_t wsb, cudaStream_t stream) {
    if (d.in == InType::F32) {
        SRUP_REQUIRE(!d.trans_b && d.out == OutType::F32 && !d.bias, "gemm: float32 inputs need [K,N] B, F32 output");
        SimtF32_75::run(d, ws, wsb, stream);
        return;
    }
    if (d.in == InType::F16) {
        if (!d.trans_b) {
            SRUP_REQUIRE(d.out == OutType::BF16 && !d.bias && d.batch == 1, "gemm: [K,N] B only plain FP16 output");
            if (d.M <= 1024) HNnSmall_75::run(d, ws, wsb, stream, "NN FP16");
            else HNnLarge_75::run(d, ws, wsb, stream, "NN FP16");
        } else if (d.out == OutType::F32) {
            HLinF32_75::run(d, ws, wsb, stream, "TN FP16, float32 output");
        } else if (d.M < 128 || d.N < 128) {
            HDP64x64_75::run(d, ws, wsb, stream, "TN FP16 small");
        } else {
            HDP128x128_75::run(d, ws, wsb, stream, "TN FP16");
        }
        return;
    }
    SRUP_REQUIRE(d.trans_b, "gemm (sm_75): BF16 NN GEMM is not supported on RTX 20");
    const dim3 block(16, 16);
    const dim3 grid((d.N + 31) / 32, (d.M + 31) / 32, d.batch > 1 ? d.batch : 1);
    if (d.out == OutType::F32) {
        bf16_tn_gemm_kernel<float><<<grid, block, 0, stream>>>(
            d.A, d.lda, d.stride_a, d.B, d.ldb, d.stride_b, d.bias, static_cast<float*>(d.C), d.ldc, d.stride_c,
            d.M, d.N, d.K, d.alpha);
    } else {
        bf16_tn_gemm_kernel<bf16><<<grid, block, 0, stream>>>(
            d.A, d.lda, d.stride_a, d.B, d.ldb, d.stride_b, d.bias, static_cast<bf16*>(d.C), d.ldc, d.stride_c,
            d.M, d.N, d.K, d.alpha);
    }
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
