# libwebp (BSD-3-Clause, submodule third_party/libwebp at a release tag): the encoder behind lossless WebP output.
# Built with its own CMake as static libraries, linked into the engine. Its command-line tools, viewer, mux and demux
# libraries and extras are switched off, and the folder is EXCLUDE_FROM_ALL, so only what the engine links is
# compiled: libwebp (whose encoder needs the shared DSP and utility code; upstream builds encoder and decoder as this
# one library) and libsharpyuv, which libwebp depends on. The C runtime is the static one, as for the rest of the
# build (CMAKE_MSVC_RUNTIME_LIBRARY is set before this file is included).
set(SRUP_LIBWEBP_DIR ${SRUP_THIRD_PARTY}/libwebp)
if(NOT EXISTS ${SRUP_LIBWEBP_DIR}/src/webp/encode.h)
    message(FATAL_ERROR "libwebp not found. Run: git submodule update --init third_party/libwebp")
endif()

# option() takes these normal variables (policy CMP0077, set by libwebp's cmake_minimum_required)
set(BUILD_SHARED_LIBS OFF)
foreach(_opt ANIM_UTILS CWEBP DWEBP GIF2WEBP IMG2WEBP VWEBP WEBPINFO LIBWEBPMUX WEBPMUX EXTRAS WEBP_JS FUZZTEST)
    set(WEBP_BUILD_${_opt} OFF)
endforeach()
set(WEBP_UNICODE OFF)  # only for its tools

add_subdirectory(${SRUP_LIBWEBP_DIR} ${CMAKE_BINARY_DIR}/third_party/libwebp EXCLUDE_FROM_ALL SYSTEM)
