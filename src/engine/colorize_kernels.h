// Device kernels of the colouriser (colorize.h). Activations are NHWC (rows of channels); a batch of n images is
// n such blocks one after another (n = 9 for the local pass's tiles).
#pragma once

#include <cuda_runtime.h>

#include "device.h"

namespace srup {

// Scratch of the input step, S_h * S_w floats each (q and q_sorted only for the tone matching) and the sort's
// temporary storage (cz_tone_temp_bytes).
struct CzInputScratch {
    float* L = nullptr;
    float* q = nullptr;
    float* q_sorted = nullptr;
    void* temp = nullptr;
    size_t temp_bytes = 0;
};
size_t cz_tone_temp_bytes(int n);

// The network input from an 8-bit RGB picture (device, interleaved): adaptive average pooling to S_h x S_w (PyTorch's
// windows [floor(i n / s), ceil((i + 1) n / s))), CIELAB L* of the pooled colour; with tone > 0 that L* moved by tone
// (at most 1) towards the target tone distribution (half way at 0.5: the rank of each value in the picture's own
// distribution mapped through the target's inverse CDF); then the grey RGB of that L* (a = b = 0), normalised with
// mean and std. x8: BF16 [S_h * S_w, 8] (channels 3-7 zero), the stem's input; xn: float32 [S_h * S_w, 3], the
// refinement's input. sc.L holds the (matched) L* afterwards.
void cz_prep_input(const uint8_t* rgb, int width, int height, int S_h, int S_w, const float* mean, const float* std,
                   float tone, const CzInputScratch& sc, bf16* x8, float* xn, cudaStream_t stream);

// ---- the local pass (colorize-finetune/check5.py run_methods 'local'), steps in order:
// L* of every pixel of the 8-bit picture (width x height floats).
void cz_full_lum(const uint8_t* rgb, int width, int height, float* L, cudaStream_t stream);
// Area resize (F.interpolate mode='area') of the h x w crop at (y0, x0) of a float plane (row stride ld) to S_h x S_w;
// q (or null) receives the values x 2.55 clamped to 0..255.
void cz_area_pool(const float* src, int ld, int y0, int x0, int h, int w, int S_h, int S_w, float* out, float* q,
                  cudaStream_t stream);
// check5.tone_map's mapping from the squashed picture's values q (n of them; sorted into sc.q_sorted): 1024 floats.
void cz_tone_lut(float* q, int n, float amount, const CzInputScratch& sc, float* lut, cudaStream_t stream);
// The mapping applied to L* in place (n values).
void cz_tone_apply(float* L, size_t n, const float* lut, cudaStream_t stream);
// The network input from L* (S_h x S_w) and, if hint is not null, the box (y0, x0, y1, x1 as fractions) of the planar
// a*b* hint (2 x hint_h x hint_w) resampled as train5.crop_hint; null hint: grey (a = b = 0).
void cz_prep_hinted(const float* L, int S_h, int S_w, const float* hint, int hint_w, int hint_h, const float box[4],
                    const float* mean, const float* std, bf16* x8, float* xn, cudaStream_t stream);
// A tile's a*b* (planar 2 x S_h x S_w) resized to th x tw, windowed, added at (y, x) into acc (planar 2 x height x
// width) and wsum (height x width).
void cz_local_accumulate(const float* ab, int S_h, int S_w, int y, int x, int th, int tw, int width, int height,
                         float* acc, float* wsum, cudaStream_t stream);
// ab (planar 2 x n) = acc / wsum.
void cz_local_finish(const float* acc, const float* wsum, size_t n, float* ab, cudaStream_t stream);

// Row LayerNorm (biased variance) of float32 rows [rows, C]: y = (x - mean) / sqrt(var + eps) * g + b, optionally
// ReLU, written as float32 or BF16 with row stride ldy. C a multiple of 4, at most 2048.
void cz_layernorm(const float* x, int rows, int C, const float* g, const float* b, float eps, bool relu, float* y,
                  int ldy, cudaStream_t stream);
void cz_layernorm(const float* x, int rows, int C, const float* g, const float* b, float eps, bool relu, bf16* y,
                  int ldy, cudaStream_t stream);

// ConvNeXt block start: depthwise 7 x 7 convolution (zero padding 3) of float32 x [H, W, C] with weights w [49, C]
// and bias, then LayerNorm over C (eps 1e-6) with g, b; BF16 y [H * W, C]. C a multiple of 4, at most 2048.
void cz_dwconv_ln(const float* x, int n, int H, int W, int C, const float* w, const float* bias, const float* g,
                  const float* b, bf16* y, cudaStream_t stream);

// In place on BF16 [rows, C]: x = relu(x) * s[c] + t[c] (a convolution's ReLU then its BatchNorm).
void cz_relu_affine(bf16* x, int rows, int C, const float* s, const float* t, cudaStream_t stream);

// Pixel shuffle with ReLU and blur: conv [h * w, C * r * r] (BF16) -> v = relu(conv * s + t) per input channel (s, t
// null: relu(conv)), shuffled by r (channel c * r * r + i * r + j goes to pixel (y r + i, x r + j), channel c), then
// the 2 x 2 average with the top and left edges replicated. out: BF16 [(h r) * (w r), ldo], channels 0..C-1.
void cz_shuffle_blur(const bf16* conv, int n, int h, int w, int C, int r, const float* s, const float* t, bf16* out, int ldo,
                     cudaStream_t stream);

// Y[M, N] = (X + X2)[M, K] Wt[K, N] + b[N] (+ R[M, N]) (then ReLU): float32 rows, Wt BF16 [K, N] (a linear layer's
// weight transposed). X2 and R may be null; R may be Y. For the colour decoder's 100 queries: split over K into
// cz_linear_splits(M, N, K) slices, part holds that many M x N floats. N a multiple of 64, K of 32.
int cz_linear_splits(int M, int N, int K);
// x2_rows > 0: X2 has that many rows, repeated (row m adds X2 row m % x2_rows: the queries' positions for a batch).
void cz_linear(const float* X, const float* X2, int ldx, const bf16* Wt, const float* b, const float* R, bool relu,
               float* Y, int ldy, int M, int N, int K, float* part, cudaStream_t stream, int x2_rows = 0);
// Y[M, 256] = LayerNorm(X Wt + b + R) with g, beta (biased variance), rows contiguous; R may be Y.
void cz_linear_ln(const float* X, int ldx, const bf16* Wt, const float* b, const float* R, const float* g,
                  const float* beta, float eps, float* Y, int M, int K, float* part, cudaStream_t stream);
// Y = sum over z < splits of part[z] ([M, N] contiguous) + b (+ R) (then ReLU), Y and R with row stride ldy.
void cz_linear_reduce(const float* part, int splits, int M, int N, const float* b, const float* R, bool relu, float* Y,
                      int ldy, cudaStream_t stream);

// Multi-head attention with 8 heads of 32 (model width 256): O[Lq, 256] = softmax(Q K^T / sqrt(32)) V per head.
// Q float32 (row stride ldq), K and V BF16 or float32 (row strides ldk, ldv), O float32 [Lq, 256]. The keys are cut
// into `splits` ranges whose partial results are combined at the end; part holds splits * Lq * (256 + 16) floats.
void cz_attention(const float* Q, int ldq, const bf16* K, int ldk, const bf16* V, int ldv, int n, int Lq, int Lk, float* O,
                  float* part, int splits, cudaStream_t stream);
void cz_attention(const float* Q, int ldq, const float* K, int ldk, const float* V, int ldv, int n, int Lq, int Lk, float* O,
                  float* part, int splits, cudaStream_t stream);

// The final projection folded with the colour embedding: M[k, c] = sum_q Wr[k, q] E[q, c] for k < 2, c < 256
// (Wr [2, Q + 3] float32, E [Q, 256] float32).
void cz_fold_refine(const float* Wr, const float* E, int n, int Q, float* M, cudaStream_t stream);

// The output a*b*: G[k, Y, X] = sum_c M[k, c] relu(conv[(Y/4, X/4), c * 16 + (Y%4) * 4 + X%4]) for the last pixel
// shuffle (conv BF16 [h * w, 4096], its bias already added), then ab[k] = 2 x 2 blur of G (edges replicated)
// + sum_j Wr[k, Q + j] xn[j] + br[k]. ab: float32 planar [2, 4h, 4w]. G: scratch of 2 * 16 h w floats.
void cz_output_ab(const bf16* conv, int n, int h, int w, const float* M, const float* Wr, int Q, const float* br,
                  const float* xn, float* G, float* ab, cudaStream_t stream);

// float32 -> BF16 conversion.
void cz_f32_to_bf16(const float* x, bf16* y, size_t n, cudaStream_t stream);

}  // namespace srup
