// The feed-forward input linear of the INT8 ConvRot transformers with its GELU in the GEMM's epilogue. The GEMM is
// comfy-kitchen's fused INT8 GEMM (ops/cutlass_gemm_int8.cu: CUTLASS 2.x with an epilogue visitor tree,
// D = bf16(acc * x_scale[m] * w_scale[n] + bias[n])) with one node added between the BF16 result and its store:
// gelu_exact_bits, the GELU kernel's own arithmetic. Built with comfy-kitchen's flags, the same tile configurations
// and the same visitor tree up to that node, so the bits are those of the GEMM followed by the GELU kernel, without
// the round trip of the L x F activations through memory.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdint>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

#include "cutlass_gemm_common.cuh"
#include "gelu_exact.cuh"

namespace srup_gelu_table {
// gelu_exact_bits of every BF16 value, filled on each device before its first use (int8_gemm_gelu_init): in the
// epilogue a table lookup costs far less than erf, and the values a layer produces fall in a few KB of it (L1).
__device__ uint16_t g_gelu_table[65536];

__global__ void fill_gelu_table_kernel() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 65536) g_gelu_table[i] = srup::gelu_exact_bits(static_cast<uint16_t>(i));
}

}  // namespace srup_gelu_table

namespace {

using namespace cute;

// The GELU node: BF16 in, BF16 out (the visitor's conversions are then the identity).
template <class T>
struct GeluExactFn;

template <int N>
struct GeluExactFn<cutlass::Array<cutlass::bfloat16_t, N>> {
    CUTLASS_DEVICE cutlass::Array<cutlass::bfloat16_t, N> operator()(
        cutlass::Array<cutlass::bfloat16_t, N> const& x) const {
        cutlass::Array<cutlass::bfloat16_t, N> y;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            const cutlass::bfloat16_t v = x[i];
            y[i] = cutlass::bfloat16_t::bitcast(__ldg(&srup_gelu_table::g_gelu_table[v.raw()]));
        }
        return y;
    }
};

// comfy-kitchen's FusedInt8Gemm for BF16 output (vector weight scales, identity swizzle), plus the GELU node.
template <int TBM, int TBN, int TBK, int WM, int WN, int WK, int NumStages>
struct Int8GemmGelu {
    using Out = cutlass::bfloat16_t;
    using ElementCompute = float;
    static constexpr int AlignAB = 16;
    static constexpr int AlignC = 128 / cutlass::sizeof_bits<Out>::value;
    using TB = cutlass::gemm::GemmShape<TBM, TBN, TBK>;
    using Warp = cutlass::gemm::GemmShape<WM, WN, WK>;
    using Inst = cutlass::gemm::GemmShape<16, 8, 32>;
    static constexpr int EVTStages = 1;

    using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<TB, Warp, Out, AlignC, EVTStages>;
    using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
    using XScale = cutlass::epilogue::threadblock::VisitorColBroadcast<ThreadMap, ElementCompute,
                                                                       cute::Stride<_1, _0, int32_t>>;
    using WScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, float, cute::Stride<_0, _1, int32_t>>;
    using Bias = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, Out, cute::Stride<_0, _1, int32_t>>;
    using Mul0 = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, ElementCompute, ElementCompute,
                                                                cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT0 = cutlass::epilogue::threadblock::Sm80EVT<Mul0, Accum, XScale>;
    using Mul1 = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, ElementCompute, ElementCompute,
                                                                cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT1 = cutlass::epilogue::threadblock::Sm80EVT<Mul1, EVT0, WScale>;
    using Add2 = cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus, Out, ElementCompute,
                                                                cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT2 = cutlass::epilogue::threadblock::Sm80EVT<Add2, EVT1, Bias>;
    using Gelu = cutlass::epilogue::threadblock::VisitorCompute<GeluExactFn, Out, Out,
                                                                cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT3 = cutlass::epilogue::threadblock::Sm80EVT<Gelu, EVT2>;
    using StoreD = cutlass::epilogue::threadblock::VisitorAuxStore<ThreadMap, Out,
                                                                   cutlass::FloatRoundStyle::round_to_nearest,
                                                                   cute::Stride<int64_t, _1, int64_t>>;
    using EVTD = cutlass::epilogue::threadblock::Sm80EVT<StoreD, EVT3>;

    using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, AlignAB,
        int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, AlignAB,
        Out, cutlass::layout::RowMajor, AlignC,
        int32_t, ElementCompute,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        TB, Warp, Inst, EVTD,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        NumStages, cutlass::arch::OpMultiplyAddSaturate, EVTStages>::GemmKernel;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    static bool run(const int8_t* A, const int8_t* B, const float* xs, const float* ws, Out* D, int M, int N, int K,
                    cudaStream_t stream) {
        typename EVTD::Arguments cb{
            {{{{{}, {const_cast<float*>(xs), 0.f, {_1{}, _0{}, M}}, {}},
               {ws, 0.f, {_0{}, _1{}, N}},
               {}},
              {nullptr, Out(0), {_0{}, _1{}, N}},
              {}},
             {}},
            {D, {int64_t(N), _1{}, int64_t(M) * N}}};
        return comfy_cutlass::launch_universal<Gemm>(A, B, cb, M, N, K, stream);
    }
};

}  // namespace

namespace srup {

cudaError_t int8_gemm_gelu_init(cudaStream_t stream) {
    srup_gelu_table::fill_gelu_table_kernel<<<256, 256, 0, stream>>>();
    return cudaGetLastError();
}

// Tile configurations 0, 1 and 2 of comfy-kitchen's table (the ones the feed-forward input shapes run on); any other
// returns false and the caller runs the GEMM and the GELU kernel.
bool int8_gemm_gelu_config(const int8_t* A, const int8_t* B, const float* xs, const float* ws, void* D, int M, int N,
                           int K, int config, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || K % 16 != 0) return false;
    auto* d = static_cast<cutlass::bfloat16_t*>(D);
    switch (config) {
        case 0: return Int8GemmGelu<128, 256, 64, 64, 64, 64, 3>::run(A, B, xs, ws, d, M, N, K, stream);
        case 1: return Int8GemmGelu<128, 128, 64, 64, 64, 64, 4>::run(A, B, xs, ws, d, M, N, K, stream);
        case 2: return Int8GemmGelu<64, 128, 64, 32, 64, 64, 4>::run(A, B, xs, ws, d, M, N, K, stream);
        default: return false;
    }
}

}  // namespace srup
