/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 ******************************************************************************/
// Adapted from flash-attention v2.7.4 csrc/flash_attn/src/flash_fwd_launch_template.h (BSD-3-Clause).
// Changed for SR Upscale: only the non-causal, no-dropout BF16 head-128 forward kernel is kept; the
// PyTorch (c10) error macros are replaced by local checks; the tile shape is chosen per compute
// capability at run time; a plain C++ entry point fills Flash_fwd_params from raw pointers.

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#ifndef M_LOG2E
#define M_LOG2E 1.4426950408889634074  // MSVC's <cmath> defines it only with _USE_MATH_DEFINES
#endif

#include "namespace_config.h"
#include "flash.h"
#include "flash_fwd_kernel.h"

#include "flash2.h"

namespace FLASH_NAMESPACE {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define SRUP_ARCH_SUPPORTS_FLASH
#define SRUP_KERNEL_PARAM_MODIFIER __grid_constant__
#else
#define SRUP_KERNEL_PARAM_MODIFIER
#endif

template <typename Kernel_traits, bool Is_even_MN>
__global__ void srup_flash_fwd_kernel(SRUP_KERNEL_PARAM_MODIFIER const Flash_fwd_params params) {
#if defined(SRUP_ARCH_SUPPORTS_FLASH)
    // Is_dropout, Is_causal, Is_local, Has_alibi, Is_even_MN, Is_even_K, Is_softcap, Return_softmax
    compute_attn<Kernel_traits, false, false, false, false, Is_even_MN, true, false, false>(params);
#endif
}

template <typename Kernel_traits>
static void run_flash_fwd(Flash_fwd_params& params, cudaStream_t stream) {
    constexpr size_t smem_size = Kernel_traits::kSmemSize;
    const int num_m_block = (params.seqlen_q + Kernel_traits::kBlockM - 1) / Kernel_traits::kBlockM;
    dim3 grid(num_m_block, params.b, params.h);
    const bool is_even_MN =
        params.seqlen_k % Kernel_traits::kBlockN == 0 && params.seqlen_q % Kernel_traits::kBlockM == 0;
    auto launch = [&](auto kernel) {
        if (smem_size >= 48 * 1024) {
            cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
            if (e != cudaSuccess) throw std::runtime_error(std::string("flash2: ") + cudaGetErrorString(e));
        }
        kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("flash2 launch: ") + cudaGetErrorString(e));
    };
    if (is_even_MN) launch(&srup_flash_fwd_kernel<Kernel_traits, true>);
    else launch(&srup_flash_fwd_kernel<Kernel_traits, false>);
}

}  // namespace FLASH_NAMESPACE

namespace srup {

void flash2_forward_bf16_hdim128(const Flash2Args& a, cudaStream_t stream) {
    using namespace FLASH_NAMESPACE;
    Flash_fwd_params p;
    std::memset(&p, 0, sizeof(p));
    p.is_bf16 = true;
    p.q_ptr = const_cast<void*>(a.q);
    p.k_ptr = const_cast<void*>(a.k);
    p.v_ptr = const_cast<void*>(a.v);
    p.o_ptr = a.o;
    p.q_row_stride = a.q_row_stride;
    p.k_row_stride = a.k_row_stride;
    p.v_row_stride = a.v_row_stride;
    p.o_row_stride = a.o_row_stride;
    p.q_head_stride = a.head_stride;
    p.k_head_stride = a.head_stride;
    p.v_head_stride = a.head_stride;
    p.o_head_stride = a.head_stride;
    p.q_batch_stride = a.q_batch_stride;
    p.k_batch_stride = a.k_batch_stride;
    p.v_batch_stride = a.v_batch_stride;
    p.o_batch_stride = a.o_batch_stride;
    p.b = a.batch;
    p.h = a.heads;
    p.h_k = a.heads;
    p.h_h_k_ratio = 1;
    p.seqlen_q = a.seqlen_q;
    p.seqlen_k = a.seqlen_k;
    p.d = 128;
    p.d_rounded = 128;
    p.seqlen_q_rounded = (a.seqlen_q + 127) / 128 * 128;
    p.seqlen_k_rounded = (a.seqlen_k + 127) / 128 * 128;
    p.total_q = a.seqlen_q * a.batch;
    p.softmax_lse_ptr = a.lse;
    p.scale_softmax = a.scale;
    p.scale_softmax_log2 = a.scale * 1.4426950408889634f;
    p.p_dropout = 1.0f;
    p.p_dropout_in_uint8_t = 255;
    p.rp_dropout = 1.0f;
    p.scale_softmax_rp_dropout = a.scale;
    p.window_size_left = -1;
    p.window_size_right = -1;
    p.softcap = 0.0f;
    p.is_causal = false;
    p.is_seqlens_k_cumulative = true;
    p.num_splits = 1;

    using T = cutlass::bfloat16_t;
    if (a.variant == Flash2Variant::M128N32) {
        run_flash_fwd<Flash_fwd_kernel_traits<128, 128, 32, 4, false, false, T>>(p, stream);
    } else {
        run_flash_fwd<Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, T>>(p, stream);
    }
}

Flash2Variant flash2_default_variant(int cc_major, int cc_minor) {
    // flash-attention's own choice: 128 x 32 tiles on sm86 / sm89 (two CTAs per SM), 128 x 64 elsewhere.
    return (cc_major == 8 && cc_minor > 0) ? Flash2Variant::M128N32 : Flash2Variant::M128N64;
}

}  // namespace srup
