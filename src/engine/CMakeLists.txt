set(SRUP_CUDA_FLAGS
    --expt-relaxed-constexpr
    --expt-extended-lambda
    -U__CUDA_NO_HALF_OPERATORS__
    -U__CUDA_NO_HALF_CONVERSIONS__
    -U__CUDA_NO_BFLOAT16_OPERATORS__
    -U__CUDA_NO_BFLOAT16_CONVERSIONS__
    -U__CUDA_NO_BFLOAT162_OPERATORS__
    -U__CUDA_NO_BFLOAT162_CONVERSIONS__
    --compress-mode=size
    -Xcompiler=/Zc:preprocessor
    -Xcompiler=/utf-8
    --diag-suppress=177,186,550
)

# Split CMAKE_CUDA_ARCHITECTURES into Turing (75*) and Ampere+ (80+) lists so that Sm80-only libraries
# (FlashAttention-2, MEA, cutlass_gemm_int8, w8a8_gelu, Sm80 gemm/conv2d) never build for sm_75 and Sm75-only
# libraries (turing_int8, gemm_sm75, conv2d_sm75) never bloat sm_86+ cubins.
set(SRUP_ARCHS_SM75 "")
set(SRUP_ARCHS_SM80 "")
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
    set(_srup_resolved_archs ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
else()
    set(_srup_resolved_archs ${CMAKE_CUDA_ARCHITECTURES})
endif()
foreach(_arch IN LISTS _srup_resolved_archs)
    if(_arch MATCHES "^75($|-)")
        list(APPEND SRUP_ARCHS_SM75 "${_arch}")
    else()
        list(APPEND SRUP_ARCHS_SM80 "${_arch}")
    endif()
endforeach()
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native" AND SRUP_ARCHS_SM80 AND NOT SRUP_ARCHS_SM75)
    set(SRUP_ARCHS_SM80 "native")
endif()

add_library(srup_engine STATIC
    common.cpp
    json.cpp
    safetensors.cpp
    model_info.cpp
    device.cpp
    kernel_dispatch.cpp
    kernels.cu
    vae.cpp
    vae_weights.cpp
    taef1.cpp
    taef1_kernels.cu
    dit.cpp
    adapter.cpp
    adapter_palette.cpp
    color_hold.cpp
    hint_hold.cpp
    adapter_pass.cpp
    adapter_fields.cpp
    film_grain.cpp
    dit_kernels.cu
    flash_kernels.cu
    flash_pipeline.cpp
    flash_pipeline_kernels.cu
    image_io.cpp
    image_write.cpp
    ai_mark.cpp
    upscaler.cpp
    upscale_kernels.cu
    w8a8.cpp
    linear_backend.cpp
    int8_attention.cpp
    hash.cpp
    tiling.cpp
    area_plan.cpp
    seam_texture.cpp
    tile_tones.cpp
    match_tile.cpp
    finer_kernels.cu
    wavelet.cpp
    api_memory.cpp
    api_query.cpp
    api_engine.cpp
    api_tile.cpp
    api_merge.cpp
    whole_parts.cpp
    area_parts.cpp
    api_finer.cpp
    finer.cpp
    merge_kernels.cu
    api_color.cpp
    api_colorize.cpp
    colorize_apply.cpp
    api_adapter.cpp
    api_draw.cpp
    api_touch.cpp
    touch.cpp
    touch_move.cpp
    touch_lanes8.cpp
    stroke_colors.cpp
    adapter_strokes.cpp
    color_restore.cpp
    color_restore_kernels.cu
    api_skin.cpp
    skin_tones.cpp
    skin_finder.cpp
    skin_finder_kernels.cu
    api_selection.cpp
    selection_net.cpp
    selection_net_kernels.cu
    api_sky.cpp
    sky_net.cpp
    sky_net_kernels.cu
    api_card.cpp
    soft_mix.cpp
    soft_kernels.cu
    color_match.cpp
    match_kernels.cu
    blend_kernels.cu
    blend_card.cpp
    job_card.cpp
    between_blur.cpp
    between_kernels.cu
    picture_resize.cpp
    picture_resize_kernels.cu
    finish_card.cpp
    finish_masks.cpp
    finish_paint.cpp
    finish_kernels.cu
    job.cpp
    metadata.cpp
    record.cpp
    record_xmp.cpp
    record_json.cpp
)

# The earlier colour methods (old_color.h). The definition is for the C++ sources only: in the CUDA files it would change
# nothing, and in the kernel libraries below the key of the kernel cache.
if(SRUP_OLD_COLOR)
    target_sources(srup_engine PRIVATE adapter_colorize.cpp api_colorize_model.cpp colorize.cpp colorize_kernels.cu)
else()
    target_sources(srup_engine PRIVATE api_old_color_off.cpp)
endif()
target_compile_definitions(srup_engine PUBLIC $<$<COMPILE_LANGUAGE:CXX>:SRUP_OLD_COLOR=$<BOOL:${SRUP_OLD_COLOR}>>)

if(SRUP_ARCHS_SM75)
    target_compile_definitions(srup_engine PRIVATE SRUP_HAVE_SM75=1)
endif()
if(SRUP_ARCHS_SM80)
    target_compile_definitions(srup_engine PRIVATE SRUP_HAVE_SM80=1)
endif()

if(SRUP_FLASH_ATTENTION AND SRUP_ARCHS_SM80)
    # FlashAttention-2 forward, built from the pinned flash-attention sources with comfy-kitchen's
    # small ATen shims (flash_compat) so that no PyTorch headers are needed. Ampere+ only (sm_86+).
    add_library(srup_flash2 OBJECT vendor/flash2_fwd_hdim128_bf16.cu)
    set_target_properties(srup_flash2 PROPERTIES CUDA_ARCHITECTURES "${SRUP_ARCHS_SM80}")
    target_include_directories(srup_flash2 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${SRUP_THIRD_PARTY}/flash-attention/csrc/flash_attn/src
        ${SRUP_THIRD_PARTY}/comfy-kitchen/comfy_kitchen/backends/cuda/flash_compat
        ${CUTLASS_DIR}/include)
    target_compile_options(srup_flash2 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SRUP_CUDA_FLAGS} --use_fast_math -O3>)
    srup_link_kernel_objects(srup_flash2 srup_engine)
    target_compile_definitions(srup_engine PUBLIC SRUP_HAVE_FLASH2=1)
endif()

if(SRUP_INT8)
    # INT8 ConvRot linears and INT8 attention: compiled unchanged from the pinned comfy-kitchen submodule with
    # comfy-kitchen's flags (fast math + --compress-mode=size). Architecture-independent files (quantizers and
    # SageAttention launcher) build for all target architectures; Sm80 GEMM (cutlass_gemm_int8.cu) builds for
    # sm_86+ only; Turing GEMM (turing_int8.cu) builds for sm_75 only.
    set(CK_CUDA ${SRUP_THIRD_PARTY}/comfy-kitchen/comfy_kitchen/backends/cuda)
    set(CK_NVCC_FLAGS
        -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__
        -U__CUDA_NO_BFLOAT16_OPERATORS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__
        -U__CUDA_NO_BFLOAT162_OPERATORS__ -U__CUDA_NO_BFLOAT162_CONVERSIONS__
        --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math --compress-mode=size
        -Xcompiler=/Zc:preprocessor --diag-suppress=177 -O3)

    add_library(srup_ck_int8 OBJECT ${CK_CUDA}/ops/int8_linear.cu
        ${CK_CUDA}/sage_attention/quant_qk_int8.cu ${CK_CUDA}/sage_attention/quant_v_int8.cu
        ${CK_CUDA}/sage_attention/sage_attn_launcher.cu)
    target_include_directories(srup_ck_int8 PRIVATE ${CK_CUDA} ${CK_CUDA}/sage_attention ${CUTLASS_DIR}/include
        ${CUTLASS_DIR}/tools/util/include)
    target_compile_definitions(srup_ck_int8 PRIVATE COMFY_HAVE_CUTLASS)
    target_compile_options(srup_ck_int8 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CK_NVCC_FLAGS}>)

    if(SRUP_ARCHS_SM80)
        add_library(srup_ck_int8_sm80 OBJECT ${CK_CUDA}/ops/cutlass_gemm_int8.cu)
        set_target_properties(srup_ck_int8_sm80 PROPERTIES CUDA_ARCHITECTURES "${SRUP_ARCHS_SM80}")
        target_include_directories(srup_ck_int8_sm80 PRIVATE ${CK_CUDA} ${CUTLASS_DIR}/include
            ${CUTLASS_DIR}/tools/util/include)
        target_compile_definitions(srup_ck_int8_sm80 PRIVATE COMFY_HAVE_CUTLASS)
        target_compile_options(srup_ck_int8_sm80 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CK_NVCC_FLAGS}>)
        srup_link_kernel_objects(srup_ck_int8_sm80 srup_engine)
    endif()

    if(SRUP_ARCHS_SM75)
        add_library(srup_ck_turing_int8 OBJECT ${CK_CUDA}/ops/turing_int8.cu)
        set_target_properties(srup_ck_turing_int8 PROPERTIES CUDA_ARCHITECTURES "${SRUP_ARCHS_SM75}")
        target_include_directories(srup_ck_turing_int8 PRIVATE ${CK_CUDA} ${CUTLASS_DIR}/include
            ${CUTLASS_DIR}/tools/util/include)
        target_compile_definitions(srup_ck_turing_int8 PRIVATE COMFY_HAVE_CUTLASS)
        target_compile_options(srup_ck_turing_int8 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CK_NVCC_FLAGS}>)
        srup_link_kernel_objects(srup_ck_turing_int8 srup_engine)
    endif()

    if(SRUP_CONVROT_FAST AND SRUP_ARCHS_SM80)
        # comfy-kitchen's fast ConvRot quantizer for rows of 3072 to 16384 columns, built as its own CMakeLists.txt
        # builds it (int8_linear.cu a second time with COMFY_BUILD_CONVROT_FAST; the standard quantizer dispatches to
        # it) but with the RTX 50 image made from the sm_89 code (cp.async loads, scalar arithmetic) instead of
        # sm_120a's: there the TMA load compiles to a driver syscall that needs 13 KB of stack per thread, and the
        # driver then reserves that for every thread the GPU holds (3.1 GiB on an RTX 5090, kept until the process
        # ends). The paths give the same bits.
        add_library(srup_ck_convrot_fast OBJECT ${CK_CUDA}/ops/int8_linear.cu)
        set_target_properties(srup_ck_convrot_fast PROPERTIES CUDA_ARCHITECTURES "86-real;89-real")
        target_compile_definitions(srup_ck_convrot_fast PRIVATE COMFY_BUILD_CONVROT_FAST
            "COMFY_CONVROT_CCS=86\\,89\\,120")
        target_include_directories(srup_ck_convrot_fast PRIVATE ${CK_CUDA})
        target_compile_options(srup_ck_convrot_fast PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CK_NVCC_FLAGS}>
            $<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_89$<COMMA>code=sm_120>)
        target_compile_definitions(srup_ck_int8 PRIVATE COMFY_HAVE_CONVROT_BF16)
        srup_link_kernel_objects(srup_ck_convrot_fast srup_engine)
    endif()
    srup_link_kernel_objects(srup_ck_int8 srup_engine)

    if(SRUP_ARCHS_SM80)
        # The feed-forward input GEMM with the exact-erf GELU in its epilogue (w8a8_gelu.cu): Ampere+ only;
        # Turing falls back to turing_int8 followed by dit_gelu.
        add_library(srup_w8a8_gelu OBJECT w8a8_gelu.cu)
        set_target_properties(srup_w8a8_gelu PROPERTIES CUDA_ARCHITECTURES "${SRUP_ARCHS_SM80}")
        target_include_directories(srup_w8a8_gelu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CK_CUDA}/ops
            ${CUTLASS_DIR}/include ${CUTLASS_DIR}/tools/util/include)
        target_compile_options(srup_w8a8_gelu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${CK_NVCC_FLAGS}>)
        srup_link_kernel_objects(srup_w8a8_gelu srup_engine)
    endif()
    target_compile_definitions(srup_engine PUBLIC SRUP_HAVE_INT8=1)
endif()

# Matrix multiplies on CUTLASS: Ampere+ (gemm.cu) and Turing (gemm_sm75.cu), each built only for its architectures.
if(SRUP_ARCHS_SM80)
    add_library(srup_gemm OBJECT gemm.cu)
    set_target_properties(srup_gemm PROPERTIES CUDA_ARCHITECTURES "${SRUP_ARCHS_SM80}")
    target_include_directories(srup_gemm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CUTLASS_DIR}/include)
    target_compile_options(srup_gemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SRUP_CUDA_FLAGS} -O3>)
    srup_link_kernel_objects(srup_gemm srup_engine)

    add_library(srup_conv2d OBJECT conv2d.cu)
    set_target_properties(srup_conv2d PROPERTIES CUDA_ARCHITECTURES "${SRUP_ARCHS_SM80}")
    target_include_directories(srup_conv2d PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CUTLASS_DIR}/include)
    target_compile_options(srup_conv2d PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SRUP_CUDA_FLAGS} -O3>)
    srup_link_kernel_objects(srup_conv2d srup_engine)

    # Memory-efficient attention (the kernel behind PyTorch's SDPA "efficient" backend), compiled from CUTLASS
    # example 41 in the pinned submodule; its own include directory keeps the example's header names apart.
    add_library(srup_mea OBJECT mea_attention.cu)
    set_target_properties(srup_mea PROPERTIES CUDA_ARCHITECTURES "${SRUP_ARCHS_SM80}")
    target_include_directories(srup_mea PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CUTLASS_DIR}/examples/41_fused_multi_head_attention
        ${CUTLASS_DIR}/include)
    target_compile_options(srup_mea PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SRUP_CUDA_FLAGS} -O3>)
    target_compile_definitions(srup_mea PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
    srup_link_kernel_objects(srup_mea srup_engine)
endif()

if(SRUP_ARCHS_SM75)
    add_library(srup_gemm_sm75 OBJECT gemm_sm75.cu)
    set_target_properties(srup_gemm_sm75 PROPERTIES CUDA_ARCHITECTURES "${SRUP_ARCHS_SM75}")
    target_include_directories(srup_gemm_sm75 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CUTLASS_DIR}/include)
    target_compile_options(srup_gemm_sm75 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SRUP_CUDA_FLAGS} -O3>)
    srup_link_kernel_objects(srup_gemm_sm75 srup_engine)

    add_library(srup_conv2d_sm75 OBJECT conv2d_sm75.cu)
    set_target_properties(srup_conv2d_sm75 PROPERTIES CUDA_ARCHITECTURES "${SRUP_ARCHS_SM75}")
    target_include_directories(srup_conv2d_sm75 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CUTLASS_DIR}/include)
    target_compile_options(srup_conv2d_sm75 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${SRUP_CUDA_FLAGS} -O3>)
    srup_link_kernel_objects(srup_conv2d_sm75 srup_engine)
endif()

target_include_directories(srup_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_include_directories(srup_engine PRIVATE ${CUTLASS_DIR}/include ${CUTLASS_DIR}/tools/util/include)
target_link_libraries(srup_engine PUBLIC CUDA::cudart_static windowscodecs ole32 mscms bcrypt)
# libwebp: its headers for image_write.cpp only (a static library passes the link on to the DLL and the CLI)
target_link_libraries(srup_engine PRIVATE webp)
target_compile_definitions(srup_engine PUBLIC UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN SRUP_STATIC)
# Test-only switches (the environment variable SRUP_TEST_NO_MEMORY_CHECK): on in the dev preset, never in a release.
option(SRUP_TEST_SWITCHES "Compile the test-only environment switches into the engine" OFF)
if(SRUP_TEST_SWITCHES)
    set_source_files_properties(device.cpp PROPERTIES COMPILE_DEFINITIONS SRUP_TEST_SWITCHES=1)
endif()
# For processors with AVX2 alone; TouchMove::eight asks for it.
set_source_files_properties(touch_lanes8.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
target_compile_definitions(srup_engine PRIVATE SRUP_VERSION_STRING="${PROJECT_VERSION}")
target_compile_options(srup_engine PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /utf-8 /permissive- /Zc:__cplusplus>
    $<$<COMPILE_LANGUAGE:CUDA>:${SRUP_CUDA_FLAGS} -O3>)
set_target_properties(srup_engine PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
