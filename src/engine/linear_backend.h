// Which CUTLASS kernels compute the transformer's per-tile BF16 linear layers (patch embedding, the four linears of
// every block, output layer). A process-wide test switch (`--gemm` of the command line), read at each predict().
#pragma once

#include <string>

#include "device.h"

namespace srup {

// cutlass (default): data-parallel kernels (on the RTX 5090 the block linears' outputs equal cuBLASLt's bit for bit);
// cutlass-sk: per layer the faster of stream-K and data-parallel (stream-K changes the summation order).
enum class LinearBackend { Cutlass, CutlassStreamK };

// "cutlass" or "cutlass-sk"; throws on anything else.
LinearBackend parse_linear_backend(const std::string& name);
void set_linear_backend(LinearBackend b);
LinearBackend linear_backend();

// Y[M,N] = X[M,K] W[N,K]^T (+ bias[N]), BF16 in and out, float32 accumulation, contiguous rows.
// Returns false if none of these kernels takes this shape (the caller then uses its Gemm); throws if a kernel fails.
// ws: device workspace for stream-K (the Gemm object's; the same stream, so never in use twice).
bool cutlass_linear(LinearBackend b, const bf16* X, const bf16* W, const bf16* bias, bf16* Y, int M, int N, int K,
                    void* ws, size_t ws_bytes, cudaStream_t stream);

}  // namespace srup
