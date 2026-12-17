#include "mea_attention.h"

#include <stdexcept>

#include "kernel_forward.h"

namespace srup {

namespace {
// The instantiation PyTorch dispatches for BF16, head size 128 on sm80 and newer
// (cutlassF_bf16_aligned_64x128_rf_sm80): 64 queries x 128 keys per block, output kept in registers.
using Kernel = AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 64, 128, 128, true, true>;
}  // namespace

void mea_attention_bf16_hdim128(const bf16* q, const bf16* k, const bf16* v, int ld, bf16* out, int ld_out, int L,
                                int heads, float scale, cudaStream_t stream) {
    typename Kernel::Params p;
    p.query_ptr = reinterpret_cast<cutlass::bfloat16_t*>(const_cast<bf16*>(q));
    p.key_ptr = reinterpret_cast<cutlass::bfloat16_t*>(const_cast<bf16*>(k));
    p.value_ptr = reinterpret_cast<cutlass::bfloat16_t*>(const_cast<bf16*>(v));
    p.output_ptr = reinterpret_cast<cutlass::bfloat16_t*>(out);
    p.output_accum_ptr = nullptr;
    p.logsumexp_ptr = nullptr;
    p.scale = scale;
    p.head_dim = 128;
    p.head_dim_value = 128;
    p.num_queries = L;
    p.num_keys = L;
    p.q_strideM = p.k_strideM = p.v_strideM = ld;
    p.o_strideM = ld_out;
    p.q_strideH = p.k_strideH = p.v_strideH = 128;
    p.q_strideB = p.k_strideB = p.v_strideB = 0;
    p.num_batches = 1;
    p.num_heads = heads;
    p.custom_mask_type = Kernel::NoCustomMask;
    if (!Kernel::check_supported(p)) throw std::runtime_error("mea attention: unsupported layout");
    constexpr auto fn = attention_kernel_batched_impl<Kernel>;
    const int smem = static_cast<int>(sizeof(typename Kernel::SharedStorage));
    // per launch, not once per process: the attribute belongs to the context, which srup_device_release replaces
    if (smem > 0xc000) SRUP_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    fn<<<p.getBlocksGrid(), p.getThreadsGrid(), smem, stream>>>(p);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
