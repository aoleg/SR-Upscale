// Turing (sm_75, RTX 20 series) 2-D convolutions for the FP16 Flux VAE: CUTLASS Sm75 2-stage implicit GEMM
// (16x8x8 FP16 tensor cores, FP16 accumulator, float32 bias/residual epilogue) and strided dgrad 2x upsampling.
// BF16 convolutions (BF16 VAE / TAEF1) are out of scope on RTX 20.
#include "conv2d.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "cutlass/conv/conv2d_problem_size.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/conv/kernel/default_conv2d_fprop_with_broadcast.h"
#include "cutlass/conv/kernel/default_conv2d_dgrad.h"
#include "cutlass/conv/threadblock/threadblock_swizzle.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"

namespace srup {

namespace {

using Layout = cutlass::layout::TensorNHWC;
using EH = cutlass::half_t;
using EpiH = cutlass::epilogue::thread::LinearCombination<EH, 8, EH, float>;
using EpiH32 = cutlass::epilogue::thread::LinearCombination<float, 4, EH, float>;

// z = Out(res + (float(acc) + bias)), matching conv2d.cu's FP16 residual epilogue.
template <typename Out, int N>
struct ResidualAddOpH75 {
    static bool const kIsSingleSource = true;
    using ElementOutput = Out;
    using ElementC = Out;
    using ElementAccumulator = EH;
    using ElementCompute = float;
    using ElementVector = Out;
    static int const kElementsPerAccess = N;
    static int const kCount = N;
    using FragmentAccumulator = cutlass::Array<EH, N>;
    using FragmentCompute = cutlass::Array<float, N>;
    using FragmentC = cutlass::Array<Out, N>;
    using FragmentOutput = cutlass::Array<Out, N>;
    using ElementZ = Out;
    using ElementT = Out;
    using FragmentZ = cutlass::Array<Out, N>;
    using FragmentT = cutlass::Array<Out, N>;
    static bool const kIsHeavy = false;
    static bool const kStoreZ = true;
    static bool const kStoreT = false;
    struct Params {};

    CUTLASS_HOST_DEVICE ResidualAddOpH75(Params const&) {}
    CUTLASS_HOST_DEVICE bool is_source_needed() const { return true; }
    CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

    CUTLASS_DEVICE void operator()(FragmentZ& z, FragmentT&, FragmentAccumulator const& ab, FragmentC const& res,
                                   FragmentCompute const& bias) const {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            const float h = __fadd_rn(static_cast<float>(ab[i]), bias[i]);
            z[i] = Out(__fadd_rn(static_cast<float>(res[i]), h));
        }
    }
    CUTLASS_DEVICE void operator()(FragmentZ&, FragmentT&, FragmentAccumulator const&, FragmentCompute const&) const {}
};

template <cutlass::conv::IteratorAlgorithm Algo, typename TB, typename Warp, typename Out = EH, typename Epi = EpiH>
struct ConvKernelH75 {
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dFprop<
        EH, Layout, EH, Layout, Out, Layout, EH, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75, TB, Warp,
        cutlass::gemm::GemmShape<16, 8, 8>, Epi, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, 2,
        cutlass::arch::OpMultiplyAdd, Algo>::Kernel;
    using Op = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

template <cutlass::conv::IteratorAlgorithm Algo, typename TB, typename Warp, typename Out>
struct ConvResKernelH75 {
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dFpropWithBroadcast<
        EH, Layout, EH, Layout, Out, Layout, EH, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75, TB, Warp,
        cutlass::gemm::GemmShape<16, 8, 8>, ResidualAddOpH75<Out, 128 / cutlass::sizeof_bits<Out>::value>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, 2, cutlass::arch::OpMultiplyAdd,
        Algo>::Kernel;
    using Op = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

template <cutlass::conv::IteratorAlgorithm Algo>
struct UpKernelH75 {
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dDgrad<
        EH, Layout, EH, Layout, EH, Layout, EH, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
        cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
        cutlass::gemm::GemmShape<16, 8, 8>, EpiH, cutlass::conv::threadblock::StridedDgradIdentityThreadblockSwizzle<4>,
        2, cutlass::arch::OpMultiplyAdd, Algo, cutlass::conv::StrideSupport::kStrided>::Kernel;
    using Op = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

using TB128 = cutlass::gemm::GemmShape<128, 128, 32>;
using W64 = cutlass::gemm::GemmShape<64, 64, 32>;
constexpr auto kOpt = cutlass::conv::IteratorAlgorithm::kOptimized;
constexpr auto kAna = cutlass::conv::IteratorAlgorithm::kAnalytic;

using HBigOpt75 = ConvKernelH75<kOpt, TB128, W64>::Op;
using HBigAna75 = ConvKernelH75<kAna, TB128, W64>::Op;
using HSmallN75 = ConvKernelH75<kOpt, cutlass::gemm::GemmShape<128, 32, 32>, cutlass::gemm::GemmShape<64, 32, 32>>::Op;
using HBigOpt32_75 = ConvKernelH75<kOpt, TB128, W64, float, EpiH32>::Op;
using HBigAna32_75 = ConvKernelH75<kAna, TB128, W64, float, EpiH32>::Op;
using HSmallN32_75 = ConvKernelH75<kOpt, cutlass::gemm::GemmShape<128, 32, 32>, cutlass::gemm::GemmShape<64, 32, 32>,
                                   float, EpiH32>::Op;
using HResOpt75 = ConvResKernelH75<kOpt, TB128, W64, EH>::Op;
using HResAna75 = ConvResKernelH75<kAna, TB128, W64, EH>::Op;
using HResOpt32_75 = ConvResKernelH75<kOpt, TB128, W64, float>::Op;
using HResAna32_75 = ConvResKernelH75<kAna, TB128, W64, float>::Op;
using HUpOpt75 = UpKernelH75<kOpt>::Op;
using HUpAna75 = UpKernelH75<kAna>::Op;

void check_lost(cutlass::Status st, cudaStream_t stream) {
    if (st != cutlass::Status::kSuccess) SRUP_CUDA(cudaStreamSynchronize(stream));
}

template <typename Op>
cutlass::Status try_run_res(const Conv2dArgs& a, cudaStream_t stream) {
    cutlass::conv::Conv2dProblemSize ps(a.N, a.H, a.W, a.C, a.K, a.R, a.S, a.P, a.Q, a.pad_top < 0 ? a.pad : a.pad_top,
                                        a.pad, a.stride, a.stride, 1, 1, cutlass::conv::Mode::kCrossCorrelation, 1, 1);
    Layout lx = Layout::packed({a.N, a.H, a.W, a.C});
    Layout lw = Layout::packed({a.K, a.R, a.S, a.C});
    Layout ly = Layout::packed({a.N, a.P, a.Q, a.K});
    using Out = typename Op::ElementC;
    constexpr bool f32 = std::is_same_v<Out, float>;
    const void* bias = f32 ? static_cast<const void*>(a.bias32) : static_cast<const void*>(a.bias);
    const void* res = f32 ? static_cast<const void*>(a.res32) : static_cast<const void*>(a.res);
    void* y = f32 ? static_cast<void*>(a.y32) : static_cast<void*>(a.y);
    typename Op::Arguments args(ps, {reinterpret_cast<EH*>(const_cast<bf16*>(a.x)), lx},
                                {reinterpret_cast<EH*>(const_cast<bf16*>(a.w)), lw},
                                {static_cast<Out*>(const_cast<void*>(res)), ly}, {static_cast<Out*>(y), ly}, {},
                                cutlass::conv::SplitKMode::kSerial, const_cast<void*>(bias), nullptr, 0, 0);
    Op op;
    cutlass::Status st = op.can_implement(args);
    if (st != cutlass::Status::kSuccess) return st;
    SRUP_REQUIRE(op.get_workspace_size(args) == 0, "conv2d (sm_75): unexpected workspace requirement");
    st = op.initialize(args, nullptr, stream);
    if (st != cutlass::Status::kSuccess) return st;
    return op(stream);
}

template <typename Op>
cutlass::Status try_run(const Conv2dArgs& a, cudaStream_t stream) {
    cutlass::conv::Conv2dProblemSize ps(a.N, a.H, a.W, a.C, a.K, a.R, a.S, a.P, a.Q, a.pad_top < 0 ? a.pad : a.pad_top,
                                        a.pad, a.stride, a.stride, 1, 1, cutlass::conv::Mode::kCrossCorrelation, 1, 1);
    Layout lx = Layout::packed({a.N, a.H, a.W, a.C});
    Layout lw = Layout::packed({a.K, a.R, a.S, a.C});
    Layout ly = Layout::packed({a.N, a.P, a.Q, a.K});
    Layout lb{Layout::Stride(0)};
    using Out = typename Op::ElementC;
    constexpr bool f32 = std::is_same_v<Out, float>;
    const void* bias = f32 ? static_cast<const void*>(a.bias32) : static_cast<const void*>(a.bias);
    void* y = f32 ? static_cast<void*>(a.y32) : static_cast<void*>(a.y);
    float beta = bias ? 1.0f : 0.0f;
    typename Op::Arguments args{
        ps,
        {reinterpret_cast<EH*>(const_cast<bf16*>(a.x)), lx},
        {reinterpret_cast<EH*>(const_cast<bf16*>(a.w)), lw},
        {static_cast<Out*>(const_cast<void*>(bias ? bias : y)), bias ? lb : ly},
        {static_cast<Out*>(y), ly},
        {1.0f, beta}};
    Op op;
    cutlass::Status st = op.can_implement(args);
    if (st != cutlass::Status::kSuccess) return st;
    SRUP_REQUIRE(op.get_workspace_size(args) == 0, "conv2d (sm_75): unexpected workspace requirement");
    st = op.initialize(args, nullptr, stream);
    if (st != cutlass::Status::kSuccess) return st;
    return op(stream);
}

template <typename Op>
cutlass::Status try_run_up(const UpConv2xArgs& a, cudaStream_t stream) {
    cutlass::conv::Conv2dProblemSize ps(1, 2 * a.H, 2 * a.W, a.Cout, a.Cin, 4, 4, a.H, a.W, 1, 1, 2, 2, 1, 1,
                                        cutlass::conv::Mode::kCrossCorrelation, 1, 1);
    Layout ldy = Layout::packed({1, a.H, a.W, a.Cin});
    Layout lw = Layout::packed({a.Cin, 4, 4, a.Cout});
    Layout ldx = Layout::packed({1, 2 * a.H, 2 * a.W, a.Cout});
    Layout lb{Layout::Stride(0)};
    typename Op::Arguments args{ps,
                                {reinterpret_cast<EH*>(const_cast<bf16*>(a.x)), ldy},
                                {reinterpret_cast<EH*>(const_cast<bf16*>(a.w4)), lw},
                                {reinterpret_cast<EH*>(const_cast<bf16*>(a.bias)), lb},
                                {reinterpret_cast<EH*>(a.y), ldx},
                                {1.0f, 1.0f}};
    Op op;
    cutlass::Status st = op.can_implement(args);
    if (st != cutlass::Status::kSuccess) return st;
    SRUP_REQUIRE(op.get_workspace_size(args) == 0, "upconv2x (sm_75): unexpected workspace requirement");
    st = op.initialize(args, nullptr, stream);
    if (st != cutlass::Status::kSuccess) return st;
    return op(stream);
}

template <typename Op>
int wave_of() {
    using K = typename Op::UnderlyingKernel;
    constexpr int kDevices = 64;
    static std::atomic<int> waves[kDevices];
    int dev = 0;
    SRUP_CUDA(cudaGetDevice(&dev));
    const bool cacheable = dev >= 0 && dev < kDevices;
    if (cacheable) {
        const int w = waves[dev].load(std::memory_order_relaxed);
        if (w > 0) return w;
    }
    const int smem = int(sizeof(typename K::SharedStorage));
    if (smem >= (48 << 10))
        SRUP_CUDA(cudaFuncSetAttribute(cutlass::Kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    int per_sm = 0;
    SRUP_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, cutlass::Kernel<K>, K::kThreadCount, smem));
    int sms = 0;
    SRUP_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    const int wave = std::max(1, per_sm) * sms;
    if (cacheable) waves[dev].store(wave, std::memory_order_relaxed);
    return wave;
}

template <typename Opt, typename Ana>
cutlass::Status run_either(const Conv2dArgs& a, cudaStream_t stream) {
    cutlass::Status st = try_run<Opt>(a, stream);
    if (st != cutlass::Status::kSuccess) st = try_run<Ana>(a, stream);
    return st;
}

}  // namespace

ConvLaunchShape conv2d_launch_shape_f16_sm75(const Conv2dArgs& a) {
    ConvLaunchShape r;
    if (a.res || a.res32) {
        r.wave = a.y32 ? wave_of<HResOpt32_75>() : wave_of<HResOpt75>();
    } else if (a.K <= 32) {
        r.tile_n = 32;
        r.wave = a.y32 ? wave_of<HSmallN32_75>() : wave_of<HSmallN75>();
    } else {
        r.wave = a.y32 ? wave_of<HBigOpt32_75>() : wave_of<HBigOpt75>();
    }
    return r;
}

void conv2d_f16_sm75(const Conv2dArgs& a, cudaStream_t stream) {
    cutlass::Status st;
    const char* what = "conv2d (sm_75 FP16)";
    if (a.res || a.res32) {
        SRUP_REQUIRE(a.y32 ? (a.res32 && a.bias32) : (a.res && a.bias),
                     "conv2d: residual needs bias and output of its type");
        st = a.y32 ? try_run_res<HResOpt32_75>(a, stream) : try_run_res<HResOpt75>(a, stream);
        if (st != cutlass::Status::kSuccess)
            st = a.y32 ? try_run_res<HResAna32_75>(a, stream) : try_run_res<HResAna75>(a, stream);
        what = "conv2d with residual (sm_75 FP16)";
    } else if (a.y32) {
        st = cutlass::Status::kErrorNotSupported;
        if (a.K <= 32) st = try_run<HSmallN32_75>(a, stream);
        if (st != cutlass::Status::kSuccess) st = run_either<HBigOpt32_75, HBigAna32_75>(a, stream);
        what = "conv2d (sm_75 FP16, float32 output)";
    } else {
        st = cutlass::Status::kErrorNotSupported;
        if (a.K <= 32) st = try_run<HSmallN75>(a, stream);
        if (st != cutlass::Status::kSuccess) st = run_either<HBigOpt75, HBigAna75>(a, stream);
    }
    check_lost(st, stream);
    if (st != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("CUTLASS ") + what + " failed: " + cutlassGetStatusString(st) +
                                 " (C=" + std::to_string(a.C) + " K=" + std::to_string(a.K) + ")");
    SRUP_CHECK_LAUNCH();
}

void upconv2x_f16_sm75(const UpConv2xArgs& a, cudaStream_t stream) {
    cutlass::Status st = try_run_up<HUpOpt75>(a, stream);
    if (st != cutlass::Status::kSuccess) st = try_run_up<HUpAna75>(a, stream);
    check_lost(st, stream);
    if (st != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("CUTLASS upconv2x (sm_75) failed: ") + cutlassGetStatusString(st) +
                                 " (Cin=" + std::to_string(a.Cin) + " Cout=" + std::to_string(a.Cout) + ")");
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
