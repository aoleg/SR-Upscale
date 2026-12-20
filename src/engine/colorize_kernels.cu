// Device kernels of the colouriser (colorize_kernels.h).
#include "colorize_kernels.h"

#include <cmath>

#include <cub/device/device_radix_sort.cuh>
#include <stdexcept>
#include <string>

namespace srup {

namespace {

constexpr int kThreads = 256;

unsigned blocks_for(size_t n, int threads = kThreads) { return static_cast<unsigned>((n + threads - 1) / threads); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---- input ------------------------------------------------------------------------------------------------------

// sRGB <-> CIELAB with skimage's constants (as colorize-finetune/common.py), D65 white
struct LabConst {
    float minv[9];  // inverse of the sRGB -> XYZ matrix (computed in double on the host)
};

__device__ __forceinline__ float srgb_lin(float c) {
    return c > 0.04045f ? powf((c + 0.055f) / 1.055f, 2.4f) : c / 12.92f;
}
__device__ __forceinline__ float lin_srgb(float l) {
    return l > 0.0031308f ? 1.055f * powf(fmaxf(l, 1e-12f), 1.0f / 2.4f) - 0.055f : 12.92f * l;
}

// The input's lightness: the area average of the 8-bit picture at Sh x Sw, its CIELAB L* (0..100), and q = L* x 2.55
// clamped to 0..255 (the tone matching's value).
__global__ void prep_lum_kernel(const uint8_t* __restrict__ rgb, int W, int H, int Sh, int Sw, float* __restrict__ Lout,
                                float* __restrict__ qout) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Sh * Sw) return;
    const int i = idx / Sw, j = idx % Sw;
    const int y0 = static_cast<int>((static_cast<long long>(i) * H) / Sh);
    const int y1 = static_cast<int>((static_cast<long long>(i + 1) * H + Sh - 1) / Sh);
    const int x0 = static_cast<int>((static_cast<long long>(j) * W) / Sw);
    const int x1 = static_cast<int>((static_cast<long long>(j + 1) * W + Sw - 1) / Sw);
    float r = 0, g = 0, b = 0;
    for (int y = y0; y < y1; ++y) {
        const uint8_t* p = rgb + (static_cast<size_t>(y) * W + x0) * 3;
        float rr = 0, gg = 0, bb = 0;
        for (int x = x0; x < x1; ++x, p += 3) {
            rr += p[0];
            gg += p[1];
            bb += p[2];
        }
        r += rr;
        g += gg;
        b += bb;
    }
    const float n = static_cast<float>((y1 - y0) * (x1 - x0));
    r = fminf(fmaxf(r / 255.0f / n, 0.0f), 1.0f);
    g = fminf(fmaxf(g / 255.0f / n, 0.0f), 1.0f);
    b = fminf(fmaxf(b / 255.0f / n, 0.0f), 1.0f);
    // L of the pooled colour
    const float Y = 0.212671f * srgb_lin(r) + 0.715160f * srgb_lin(g) + 0.072169f * srgb_lin(b);
    const float fy = Y > 0.008856f ? cbrtf(fmaxf(Y, 1e-12f)) : 7.787f * Y + 16.0f / 116.0f;
    const float L = 116.0f * fy - 16.0f;
    Lout[idx] = L;
    if (qout) qout[idx] = fminf(fmaxf(L * 2.55f, 0.0f), 255.0f);
}

// Half-way tone matching of the input (C2 of the colourisation analysis; analysis/film_probe.py match()): each
// value's rank r in the picture's own distribution (the fraction of the S x S values <= q, ties included), the target
// distribution's value at r (np.interp(r, target_cdf, 0..255) / 2.55), and L moved by `amount` towards it. The target
// is the pooled L* x 2.55 distribution (256 bins) of 1210 colour test photographs greyed by the mean of channels and
// squashed to 512 (analysis/tone_target.json, target_cdf).
__constant__ float kToneCdf[256] = {
    0.002242f, 0.004368f, 0.006445f, 0.008798f, 0.011266f, 0.014071f, 0.017373f, 0.0208f,
    0.024238f, 0.027605f, 0.030925f, 0.034162f, 0.037396f, 0.040626f, 0.043836f, 0.047004f,
    0.050136f, 0.053203f, 0.056237f, 0.059179f, 0.062102f, 0.06506f, 0.068045f, 0.071087f,
    0.074202f, 0.077343f, 0.08056f, 0.083835f, 0.08713f, 0.090495f, 0.093906f, 0.097362f,
    0.100871f, 0.104433f, 0.108067f, 0.111696f, 0.115326f, 0.118975f, 0.122644f, 0.126335f,
    0.130042f, 0.133788f, 0.137527f, 0.141315f, 0.145146f, 0.149007f, 0.152914f, 0.156871f,
    0.160823f, 0.164807f, 0.168792f, 0.172804f, 0.176831f, 0.180861f, 0.184876f, 0.188896f,
    0.192918f, 0.196974f, 0.201021f, 0.205082f, 0.209158f, 0.213218f, 0.217326f, 0.22142f,
    0.225494f, 0.229559f, 0.233647f, 0.237726f, 0.241818f, 0.24592f, 0.250025f, 0.254139f,
    0.258275f, 0.262408f, 0.266553f, 0.270727f, 0.27491f, 0.279118f, 0.283326f, 0.287567f,
    0.291785f, 0.29604f, 0.300288f, 0.304543f, 0.308847f, 0.31314f, 0.31745f, 0.321778f,
    0.326096f, 0.330441f, 0.334792f, 0.339144f, 0.343498f, 0.347868f, 0.352236f, 0.356583f,
    0.360942f, 0.365298f, 0.369663f, 0.374017f, 0.378359f, 0.382711f, 0.387068f, 0.3914f,
    0.395762f, 0.400124f, 0.404491f, 0.408847f, 0.413211f, 0.417569f, 0.421925f, 0.426261f,
    0.430618f, 0.434973f, 0.439338f, 0.4437f, 0.448043f, 0.452405f, 0.456753f, 0.461109f,
    0.465456f, 0.469812f, 0.474129f, 0.47847f, 0.482786f, 0.487106f, 0.491422f, 0.495723f,
    0.500012f, 0.504302f, 0.508566f, 0.51281f, 0.517052f, 0.521283f, 0.52552f, 0.529748f,
    0.533966f, 0.538168f, 0.542368f, 0.546569f, 0.550774f, 0.554983f, 0.559204f, 0.563425f,
    0.56765f, 0.571886f, 0.576128f, 0.580374f, 0.584625f, 0.588892f, 0.593155f, 0.59744f,
    0.601717f, 0.60599f, 0.610265f, 0.614634f, 0.618926f, 0.62322f, 0.62749f, 0.631778f,
    0.636069f, 0.640373f, 0.644698f, 0.649054f, 0.653407f, 0.657793f, 0.662182f, 0.66658f,
    0.670961f, 0.675342f, 0.679721f, 0.684112f, 0.688481f, 0.692848f, 0.697233f, 0.701605f,
    0.705999f, 0.710406f, 0.714844f, 0.719253f, 0.723633f, 0.727984f, 0.732293f, 0.736596f,
    0.740831f, 0.745049f, 0.749255f, 0.753428f, 0.757583f, 0.761767f, 0.765892f, 0.770038f,
    0.774177f, 0.778365f, 0.782553f, 0.786736f, 0.790967f, 0.79521f, 0.799505f, 0.803841f,
    0.80824f, 0.812633f, 0.817081f, 0.82149f, 0.82592f, 0.830331f, 0.834758f, 0.839165f,
    0.84356f, 0.847925f, 0.852309f, 0.856577f, 0.860855f, 0.86516f, 0.86943f, 0.873681f,
    0.877868f, 0.881987f, 0.886056f, 0.89011f, 0.894108f, 0.898021f, 0.901858f, 0.90563f,
    0.909289f, 0.912907f, 0.916491f, 0.920142f, 0.923694f, 0.927196f, 0.930686f, 0.934085f,
    0.937464f, 0.940787f, 0.944086f, 0.94741f, 0.950599f, 0.953699f, 0.956729f, 0.959652f,
    0.96249f, 0.965252f, 0.967982f, 0.970642f, 0.973279f, 0.975855f, 0.978409f, 0.980899f,
    0.983356f, 0.985843f, 0.988143f, 0.990578f, 0.992649f, 0.995116f, 0.997522f, 1.0f,
};

__global__ void tone_match_kernel(float* __restrict__ L, const float* __restrict__ q, const float* __restrict__ sorted,
                                  int n, float amount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = q[idx];
    int lo = 0, hi = n;  // the number of sorted values <= v
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (sorted[mid] <= v) lo = mid + 1;
        else hi = mid;
    }
    const float r = static_cast<float>(lo) / static_cast<float>(n);
    float m;
    if (r <= kToneCdf[0]) {
        m = 0.0f;
    } else if (r >= kToneCdf[255]) {
        m = 255.0f;
    } else {
        int a = 0, b = 255;  // kToneCdf[a] <= r < kToneCdf[b]
        while (b - a > 1) {
            const int mid = (a + b) >> 1;
            if (kToneCdf[mid] <= r) a = mid;
            else b = mid;
        }
        m = static_cast<float>(a) + (r - kToneCdf[a]) / (kToneCdf[b] - kToneCdf[a]);
    }
    const float l = L[idx];
    L[idx] = l + amount * (m / 2.55f - l);
}

// ---- the local pass (colorize-finetune/check5.py run_methods 'local') ------------------------------------------

// L* of every pixel of the 8-bit picture (its own, full resolution)
__global__ void full_lum_kernel(const uint8_t* __restrict__ rgb, size_t n, float* __restrict__ L) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint8_t* p = rgb + idx * 3;
    const float r = p[0] / 255.0f, g = p[1] / 255.0f, b = p[2] / 255.0f;
    const float Y = 0.212671f * srgb_lin(r) + 0.715160f * srgb_lin(g) + 0.072169f * srgb_lin(b);
    const float fy = Y > 0.008856f ? cbrtf(fmaxf(Y, 1e-12f)) : 7.787f * Y + 16.0f / 116.0f;
    L[idx] = 116.0f * fy - 16.0f;
}

// Area resize (adaptive average pooling, as F.interpolate mode='area') of the h x w crop at (y0, x0) of a float plane
// with row stride ld, to S_h x S_w; q (optional) = the result x 2.55 clamped to 0..255.
__global__ void area_pool_kernel(const float* __restrict__ src, int ld, int y0, int x0, int h, int w, int S_h, int S_w,
                                 float* __restrict__ out, float* __restrict__ q) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S_h * S_w) return;
    const int i = idx / S_w, j = idx % S_w;
    const int ya = static_cast<int>((static_cast<long long>(i) * h) / S_h);
    const int yb = static_cast<int>((static_cast<long long>(i + 1) * h + S_h - 1) / S_h);
    const int xa = static_cast<int>((static_cast<long long>(j) * w) / S_w);
    const int xb = static_cast<int>((static_cast<long long>(j + 1) * w + S_w - 1) / S_w);
    float s = 0;
    for (int y = ya; y < yb; ++y) {
        const float* p = src + static_cast<size_t>(y0 + y) * ld + x0;
        for (int x = xa; x < xb; ++x) s += p[x];
    }
    const float v = s / static_cast<float>((yb - ya) * (xb - xa));
    out[idx] = v;
    if (q) q[idx] = fminf(fmaxf(v * 2.55f, 0.0f), 255.0f);
}

// check5.tone_map: the mapping of 1024 values v = linspace(0, 255) (x 2.55 units) taken from the squashed picture's
// sorted values: r = the fraction <= v, m = np.interp(r, target_cdf, 0..255), out = v + amount (m - v). In double,
// as numpy computes it.
constexpr int kToneLut = 1024;

__global__ void tone_lut_kernel(const float* __restrict__ sorted, int n, float amount, float* __restrict__ lut) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= kToneLut) return;
    const double v = k == kToneLut - 1 ? 255.0 : k * (255.0 / (kToneLut - 1));
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (static_cast<double>(sorted[mid]) <= v) lo = mid + 1;
        else hi = mid;
    }
    const double r = static_cast<double>(lo) / n;
    double m;
    if (r <= kToneCdf[0]) {
        m = 0.0;
    } else if (r >= kToneCdf[255]) {
        m = 255.0;
    } else {
        int a = 0, b = 255;
        while (b - a > 1) {
            const int mid = (a + b) >> 1;
            if (kToneCdf[mid] <= r) a = mid;
            else b = mid;
        }
        m = a + (r - kToneCdf[a]) / (static_cast<double>(kToneCdf[b]) - kToneCdf[a]);
    }
    lut[k] = static_cast<float>(v + amount * (m - v));
}

// L* -> np.interp(clip(L* x 2.55, 0, 255), v, lut) / 2.55, in place
__global__ void tone_apply_kernel(float* __restrict__ L, size_t n, const float* __restrict__ lut) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const double x = fminf(fmaxf(L[idx] * 2.55f, 0.0f), 255.0f);
    const double step = 255.0 / (kToneLut - 1);
    int k = static_cast<int>(x / step);
    if (k > kToneLut - 2) k = kToneLut - 2;
    if (k > 0 && x < k * step) --k;
    double y;
    if (x >= 255.0) {
        y = lut[kToneLut - 1];
    } else {
        const double vk = k * step, vk1 = k + 1 == kToneLut - 1 ? 255.0 : (k + 1) * step;
        y = lut[k] + (x - vk) * (static_cast<double>(lut[k + 1]) - lut[k]) / (vk1 - vk);
    }
    L[idx] = static_cast<float>(y / 2.55);
}

// One tile's a*b* (planar 2 x S_h x S_w) resized bilinearly (align_corners=False) to th x tw, weighted by the window
// sin(linspace(0, pi, th)) x sin(linspace(0, pi, tw)) (each at least 1e-3, torch.linspace's float values), added at
// (y, x) to acc (planar 2 x height x width) and the weights to wsum.
__device__ __forceinline__ float lin_pi(int i, int n) {
    if (n == 1) return 0.0f;
    const float step = 3.14159265358979323846f / static_cast<float>(n - 1);
    return i < n / 2 ? step * i : 3.14159265358979323846f - step * (n - 1 - i);
}

__global__ void local_accum_kernel(const float* __restrict__ ab, int S_h, int S_w, int y, int x, int th, int tw,
                                   int width, int height, float* __restrict__ acc, float* __restrict__ wsum) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= th * tw) return;
    const int i = idx / tw, j = idx % tw;
    const float sy = static_cast<float>(S_h) / th, sx = static_cast<float>(S_w) / tw;
    float fy = sy * (i + 0.5f) - 0.5f, fx = sx * (j + 0.5f) - 0.5f;
    if (fy < 0) fy = 0;
    if (fx < 0) fx = 0;
    const int y0 = static_cast<int>(fy), x0 = static_cast<int>(fx);
    const int y1 = y0 < S_h - 1 ? y0 + 1 : y0, x1 = x0 < S_w - 1 ? x0 + 1 : x0;
    const float ly = fy - y0, lx = fx - x0;
    const float w = fmaxf(sinf(lin_pi(i, th)), 1e-3f) * fmaxf(sinf(lin_pi(j, tw)), 1e-3f);
    const size_t plane = static_cast<size_t>(width) * height, o = static_cast<size_t>(y + i) * width + x + j;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const float* p = ab + static_cast<size_t>(c) * S_h * S_w;
        const float v = (1 - ly) * ((1 - lx) * p[y0 * S_w + x0] + lx * p[y0 * S_w + x1]) +
                        ly * ((1 - lx) * p[y1 * S_w + x0] + lx * p[y1 * S_w + x1]);
        acc[c * plane + o] += v * w;
    }
    wsum[o] += w;
}

__global__ void local_finish_kernel(const float* __restrict__ acc, const float* __restrict__ wsum, size_t n,
                                    float* __restrict__ ab) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float w = wsum[idx];
    ab[idx] = acc[idx] / w;
    ab[n + idx] = acc[n + idx] / w;
}

// The hint of the local pass: the box (fractions of the whole picture) of a planar 2 x hh x hw a*b* resampled to the
// input size, as train5.crop_hint does it (affine_grid + grid_sample, bilinear, border, align_corners=False).
struct HintBox {
    float sx = 0, ox = 0, sy = 0, oy = 0;  // grid = s * base + o (normalised coordinates)
    int hw = 0, hh = 0;
};

__device__ __forceinline__ float hint_sample(const float* __restrict__ plane, int hw, int hh, float ix, float iy) {
    ix = fminf(fmaxf(ix, 0.0f), static_cast<float>(hw - 1));
    iy = fminf(fmaxf(iy, 0.0f), static_cast<float>(hh - 1));
    const int x0 = static_cast<int>(floorf(ix)), y0 = static_cast<int>(floorf(iy));
    const int x1 = min(x0 + 1, hw - 1), y1 = min(y0 + 1, hh - 1);
    const float lx = ix - x0, ly = iy - y0;
    return (1 - ly) * ((1 - lx) * plane[y0 * hw + x0] + lx * plane[y0 * hw + x1]) +
           ly * ((1 - lx) * plane[y1 * hw + x0] + lx * plane[y1 * hw + x1]);
}

// The network's input from L* (and a*b*: zero, or the hint): Lab to sRGB (clamped), normalised with mean and std.
__global__ void prep_from_lum_kernel(const float* __restrict__ Lin, int Sh, int Sw, const float* __restrict__ hint,
                                     HintBox hb, LabConst lc, float m0, float m1, float m2, float s0, float s1,
                                     float s2, bf16* __restrict__ x8, float* __restrict__ xn) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Sh * Sw) return;
    const float L = Lin[idx];
    const float f = (L + 16.0f) / 116.0f;
    float fx = f, fz = f;
    if (hint) {
        const int i = idx / Sw, j = idx % Sw;
        const float bx = (2.0f * j + 1.0f) / Sw - 1.0f, by = (2.0f * i + 1.0f) / Sh - 1.0f;
        const float gx = hb.sx * bx + hb.ox, gy = hb.sy * by + hb.oy;
        const float ix = ((gx + 1.0f) * hb.hw - 1.0f) * 0.5f, iy = ((gy + 1.0f) * hb.hh - 1.0f) * 0.5f;
        const float a = hint_sample(hint, hb.hw, hb.hh, ix, iy);
        const float b = hint_sample(hint + static_cast<size_t>(hb.hw) * hb.hh, hb.hw, hb.hh, ix, iy);
        fx = f + a / 500.0f;
        fz = f - b / 200.0f;
    }
    const auto finv = [](float v) { return v > 0.206893f ? v * v * v : (v - 16.0f / 116.0f) / 7.787f; };
    const float X = finv(fx) * 0.95047f, Yv = finv(f), Z = finv(fz) * 1.08883f;
    float o[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float lin = lc.minv[3 * c] * X + lc.minv[3 * c + 1] * Yv + lc.minv[3 * c + 2] * Z;
        o[c] = fminf(fmaxf(lin_srgb(lin), 0.0f), 1.0f);
    }
    const float n0 = (o[0] - m0) / s0, n1 = (o[1] - m1) / s1, n2 = (o[2] - m2) / s2;
    xn[idx * 3 + 0] = n0;
    xn[idx * 3 + 1] = n1;
    xn[idx * 3 + 2] = n2;
    bf16* q = x8 + static_cast<size_t>(idx) * 8;
    q[0] = __float2bfloat16(n0);
    q[1] = __float2bfloat16(n1);
    q[2] = __float2bfloat16(n2);
#pragma unroll
    for (int c = 3; c < 8; ++c) q[c] = __float2bfloat16(0.0f);
}

LabConst lab_const() {
    const double a[9] = {0.412453, 0.357580, 0.180423, 0.212671, 0.715160, 0.072169, 0.019334, 0.119193, 0.950227};
    const double det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                       a[2] * (a[3] * a[7] - a[4] * a[6]);
    const double c[9] = {a[4] * a[8] - a[5] * a[7], a[2] * a[7] - a[1] * a[8], a[1] * a[5] - a[2] * a[4],
                         a[5] * a[6] - a[3] * a[8], a[0] * a[8] - a[2] * a[6], a[2] * a[3] - a[0] * a[5],
                         a[3] * a[7] - a[4] * a[6], a[1] * a[6] - a[0] * a[7], a[0] * a[4] - a[1] * a[3]};
    LabConst k{};
    for (int i = 0; i < 9; ++i) k.minv[i] = static_cast<float>(c[i] / det);
    return k;
}

// ---- normalisation ----------------------------------------------------------------------------------------------

__device__ __forceinline__ void store_out(float* p, float v) { *p = v; }
__device__ __forceinline__ void store_out(bf16* p, float v) { *p = __float2bfloat16(v); }

// one warp per row
template <typename Out>
__global__ void layernorm_kernel(const float* __restrict__ x, int rows, int C, const float* __restrict__ g,
                                 const float* __restrict__ b, float eps, bool relu, Out* __restrict__ y, int ldy) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * C);
    const int n4 = C / 4;
    float s = 0;
    for (int k = lane; k < n4; k += 32) {
        const float4 v = xr[k];
        s += (v.x + v.y) + (v.z + v.w);
    }
    const float mean = warp_sum(s) / C;
    float q = 0;
    for (int k = lane; k < n4; k += 32) {
        const float4 v = xr[k];
        const float a = v.x - mean, bb = v.y - mean, c = v.z - mean, d = v.w - mean;
        q += (a * a + bb * bb) + (c * c + d * d);
    }
    const float rstd = rsqrtf(warp_sum(q) / C + eps);
    Out* yr = y + static_cast<size_t>(row) * ldy;
    for (int k = lane; k < n4; k += 32) {
        const float4 v = xr[k];
        const float in[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c = 4 * k + e;
            float o = (in[e] - mean) * rstd * g[c] + b[c];
            if (relu) o = fmaxf(o, 0.0f);
            store_out(yr + c, o);
        }
    }
}

template <typename Out>
void layernorm_launch(const float* x, int rows, int C, const float* g, const float* b, float eps, bool relu, Out* y,
                      int ldy, cudaStream_t stream) {
    SRUP_REQUIRE(C % 4 == 0, "colorize: LayerNorm width must be a multiple of 4");
    constexpr int rows_per_block = kThreads / 32;
    layernorm_kernel<Out><<<blocks_for(rows, rows_per_block), kThreads, 0, stream>>>(x, rows, C, g, b, eps, relu, y,
                                                                                     ldy);
    SRUP_CHECK_LAUNCH();
}

// Depthwise 7 x 7 then LayerNorm: a block computes PIX pixels of one row; thread t takes channels 4t..4t+3.
constexpr int kDwPix = 8;

__global__ void dwconv_ln_kernel(const float* __restrict__ x, int H, int W, int C, const float* __restrict__ w,
                                 const float* __restrict__ bias, const float* __restrict__ g,
                                 const float* __restrict__ b, bf16* __restrict__ y) {
    __shared__ float red[kDwPix][32];
    const int t = threadIdx.x;
    const int nw = blockDim.x / 32;
    const int c4 = t * 4;
    const bool active = c4 < C;
    const int row = blockIdx.y % H, x0 = blockIdx.x * kDwPix;
    {  // the image of the batch
        const size_t img = static_cast<size_t>(blockIdx.y / H) * H * W * C;
        x += img;
        y += img;
    }
    float acc[kDwPix][4];
    float4 bv = active ? *reinterpret_cast<const float4*>(bias + c4) : make_float4(0, 0, 0, 0);
#pragma unroll
    for (int p = 0; p < kDwPix; ++p) acc[p][0] = bv.x, acc[p][1] = bv.y, acc[p][2] = bv.z, acc[p][3] = bv.w;
    if (active) {
        for (int dy = 0; dy < 7; ++dy) {
            const int yy = row + dy - 3;
            if (yy < 0 || yy >= H) continue;
            float4 wk[7];
#pragma unroll
            for (int dx = 0; dx < 7; ++dx) wk[dx] = *reinterpret_cast<const float4*>(w + (dy * 7 + dx) * C + c4);
            const float* xrow = x + static_cast<size_t>(yy) * W * C + c4;
#pragma unroll
            for (int xi = 0; xi < kDwPix + 6; ++xi) {
                const int xx = x0 + xi - 3;
                if (xx < 0 || xx >= W) continue;
                const float4 v = *reinterpret_cast<const float4*>(xrow + static_cast<size_t>(xx) * C);
#pragma unroll
                for (int p = 0; p < kDwPix; ++p) {
                    const int dx = xi - p;
                    if (dx < 0 || dx > 6) continue;
                    acc[p][0] = fmaf(wk[dx].x, v.x, acc[p][0]);
                    acc[p][1] = fmaf(wk[dx].y, v.y, acc[p][1]);
                    acc[p][2] = fmaf(wk[dx].z, v.z, acc[p][2]);
                    acc[p][3] = fmaf(wk[dx].w, v.w, acc[p][3]);
                }
            }
        }
    }
    // mean per pixel
    float mean[kDwPix], rstd[kDwPix];
#pragma unroll
    for (int p = 0; p < kDwPix; ++p) {
        float s = active ? (acc[p][0] + acc[p][1]) + (acc[p][2] + acc[p][3]) : 0.0f;
        s = warp_sum(s);
        if ((t & 31) == 0) red[p][t / 32] = s;
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < kDwPix; ++p) {
        float s = 0;
        for (int k = 0; k < nw; ++k) s += red[p][k];
        mean[p] = s / C;
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < kDwPix; ++p) {
        float q = 0;
        if (active) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float d = acc[p][e] - mean[p];
                q += d * d;
            }
        }
        q = warp_sum(q);
        if ((t & 31) == 0) red[p][t / 32] = q;
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < kDwPix; ++p) {
        float q = 0;
        for (int k = 0; k < nw; ++k) q += red[p][k];
        rstd[p] = rsqrtf(q / C + 1e-6f);
    }
    if (!active) return;
    const float4 gv = *reinterpret_cast<const float4*>(g + c4);
    const float4 bb = *reinterpret_cast<const float4*>(b + c4);
#pragma unroll
    for (int p = 0; p < kDwPix; ++p) {
        const int xx = x0 + p;
        if (xx >= W) break;
        __nv_bfloat162 lo = __floats2bfloat162_rn((acc[p][0] - mean[p]) * rstd[p] * gv.x + bb.x,
                                                  (acc[p][1] - mean[p]) * rstd[p] * gv.y + bb.y);
        __nv_bfloat162 hi = __floats2bfloat162_rn((acc[p][2] - mean[p]) * rstd[p] * gv.z + bb.z,
                                                  (acc[p][3] - mean[p]) * rstd[p] * gv.w + bb.w);
        __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(y + (static_cast<size_t>(row) * W + xx) * C + c4);
        o[0] = lo;
        o[1] = hi;
    }
}

__global__ void relu_affine_kernel(bf16* __restrict__ x, size_t n, int C, const float* __restrict__ s,
                                   const float* __restrict__ t) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = static_cast<int>(i % C);
    x[i] = __float2bfloat16(fmaxf(__bfloat162float(x[i]), 0.0f) * s[c] + t[c]);
}

// ---- pixel shuffle with blur --------------------------------------------------------------------------------------

__device__ __forceinline__ float shuf_value(const bf16* conv, int w, int C, int r, const float* s, const float* t,
                                            int Y, int X, int c) {
    const int ch = c * r * r + (Y % r) * r + (X % r);
    float v = __bfloat162float(conv[(static_cast<size_t>(Y / r) * w + X / r) * (C * r * r) + ch]);
    if (s) v = v * s[ch] + t[ch];
    return fmaxf(v, 0.0f);
}

__global__ void shuffle_blur_kernel(const bf16* __restrict__ conv, int nimg, int h, int w, int C, int r,
                                    const float* __restrict__ s, const float* __restrict__ t, bf16* __restrict__ out,
                                    int ldo) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int Wo = w * r;
    const size_t per = static_cast<size_t>(h) * r * Wo;  // output pixels per image
    if (idx >= nimg * per * C) return;
    const int c = static_cast<int>(idx % C);
    const size_t pix = idx / C;  // over the batch: the output rows are contiguous
    conv += (pix / per) * h * w * C * r * r;
    const size_t lp = pix % per;
    const int Y = static_cast<int>(lp / Wo), X = static_cast<int>(lp % Wo);
    const int Yp = Y > 0 ? Y - 1 : 0, Xp = X > 0 ? X - 1 : 0;
    const float v = (shuf_value(conv, w, C, r, s, t, Yp, Xp, c) + shuf_value(conv, w, C, r, s, t, Yp, X, c)) +
                    (shuf_value(conv, w, C, r, s, t, Y, Xp, c) + shuf_value(conv, w, C, r, s, t, Y, X, c));
    out[pix * ldo + c] = __float2bfloat16(v * 0.25f);
}

// ---- the queries' linears ---------------------------------------------------------------------------------------

// Split over K: block (x, y, z) computes the 32 x 64 output tile (y, x) over the z-th slice of K and writes it to
// part[z]; the reduction adds the slices in order (deterministic), the bias, the residual and the ReLU, or the
// LayerNorm. The queries are few (100), so the parallelism comes from N and K.
constexpr int kLinM = 32, kLinN = 64, kLinK = 32;

__global__ void __launch_bounds__(256) linear_part_kernel(const float* __restrict__ X, const float* __restrict__ X2,
                                                          int ldx, int x2_rows, const bf16* __restrict__ Wt, int M,
                                                          int N, int kc, float* __restrict__ part) {
    __shared__ float xs[kLinM][kLinK + 1];
    __shared__ __align__(16) float ws[kLinK][kLinN];
    const int t = threadIdx.x;
    const int r = (t / 16) * 2, cq = (t % 16) * 4;
    const int m0 = blockIdx.y * kLinM, n0 = blockIdx.x * kLinN, kb = blockIdx.z * kc;
    float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    for (int k0 = kb; k0 < kb + kc; k0 += kLinK) {
        for (int e = t; e < kLinM * kLinK; e += 256) {
            const int rr = e / kLinK, kk = e % kLinK;
            const int m = m0 + rr;
            float v = 0;
            if (m < M) {
                v = X[static_cast<size_t>(m) * ldx + k0 + kk];
                if (X2) v += X2[static_cast<size_t>(m % x2_rows) * ldx + k0 + kk];
            }
            xs[rr][kk] = v;
        }
        for (int e = t; e < kLinK * kLinN / 2; e += 256) {
            const int kk = e / (kLinN / 2), nn = (e % (kLinN / 2)) * 2;
            const float2 w2 =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Wt + static_cast<size_t>(k0 + kk) * N + n0 + nn));
            ws[kk][nn] = w2.x;
            ws[kk][nn + 1] = w2.y;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < kLinK; ++kk) {
            const float x0 = xs[r][kk], x1 = xs[r + 1][kk];
            const float4 w = *reinterpret_cast<const float4*>(&ws[kk][cq]);
            acc[0][0] = fmaf(x0, w.x, acc[0][0]), acc[0][1] = fmaf(x0, w.y, acc[0][1]);
            acc[0][2] = fmaf(x0, w.z, acc[0][2]), acc[0][3] = fmaf(x0, w.w, acc[0][3]);
            acc[1][0] = fmaf(x1, w.x, acc[1][0]), acc[1][1] = fmaf(x1, w.y, acc[1][1]);
            acc[1][2] = fmaf(x1, w.z, acc[1][2]), acc[1][3] = fmaf(x1, w.w, acc[1][3]);
        }
        __syncthreads();
    }
    float* P = part + static_cast<size_t>(blockIdx.z) * M * N;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int m = m0 + r + i;
        if (m < M)
            *reinterpret_cast<float4*>(P + static_cast<size_t>(m) * N + n0 + cq) =
                make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}

// Y = sum of the slices + bias (+ R) (then ReLU), float4 at a time; Y may be R.
__global__ void linear_reduce_kernel(const float* __restrict__ part, int splits, int M, int N,
                                     const float* __restrict__ bias, const float* R, bool relu, float* Y, int ldy) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int n4 = N / 4;
    if (i >= static_cast<size_t>(M) * n4) return;
    const int m = static_cast<int>(i / n4), c = static_cast<int>(i % n4) * 4;
    float4 v = *reinterpret_cast<const float4*>(bias + c);
    const size_t stride = static_cast<size_t>(M) * N;
    const float* p = part + static_cast<size_t>(m) * N + c;
    for (int z = 0; z < splits; ++z, p += stride) {
        const float4 q = *reinterpret_cast<const float4*>(p);
        v.x += q.x, v.y += q.y, v.z += q.z, v.w += q.w;
    }
    float* y = Y + static_cast<size_t>(m) * ldy + c;
    if (R) {
        const float4 q = *reinterpret_cast<const float4*>(R + static_cast<size_t>(m) * ldy + c);
        v.x += q.x, v.y += q.y, v.z += q.z, v.w += q.w;
    }
    if (relu) v.x = fmaxf(v.x, 0.0f), v.y = fmaxf(v.y, 0.0f), v.z = fmaxf(v.z, 0.0f), v.w = fmaxf(v.w, 0.0f);
    *reinterpret_cast<float4*>(y) = v;
}

// Y = LayerNorm(sum of the slices + bias + R) for rows of 256, one warp per row; Y may be R.
__global__ void linear_reduce_ln_kernel(const float* __restrict__ part, int splits, int M,
                                        const float* __restrict__ bias, const float* R, const float* __restrict__ g,
                                        const float* __restrict__ b, float eps, float* Y) {
    constexpr int N = 256;
    const int m = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (m >= M) return;
    float v[8];
    const int c0 = lane * 4, c1 = 128 + lane * 4;
    {
        const float4 b0 = *reinterpret_cast<const float4*>(bias + c0), b1 = *reinterpret_cast<const float4*>(bias + c1);
        const float4 r0 = *reinterpret_cast<const float4*>(R + static_cast<size_t>(m) * N + c0);
        const float4 r1 = *reinterpret_cast<const float4*>(R + static_cast<size_t>(m) * N + c1);
        v[0] = b0.x, v[1] = b0.y, v[2] = b0.z, v[3] = b0.w, v[4] = b1.x, v[5] = b1.y, v[6] = b1.z, v[7] = b1.w;
        const size_t stride = static_cast<size_t>(M) * N;
        const float* p = part + static_cast<size_t>(m) * N;
        for (int z = 0; z < splits; ++z, p += stride) {
            const float4 q0 = *reinterpret_cast<const float4*>(p + c0), q1 = *reinterpret_cast<const float4*>(p + c1);
            v[0] += q0.x, v[1] += q0.y, v[2] += q0.z, v[3] += q0.w, v[4] += q1.x, v[5] += q1.y, v[6] += q1.z,
                v[7] += q1.w;
        }
        v[0] += r0.x, v[1] += r0.y, v[2] += r0.z, v[3] += r0.w, v[4] += r1.x, v[5] += r1.y, v[6] += r1.z, v[7] += r1.w;
    }
    float s = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) s += v[e];
    const float mean = warp_sum(s) / N;
    float q = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) q += (v[e] - mean) * (v[e] - mean);
    const float rstd = rsqrtf(warp_sum(q) / N + eps);
    float* y = Y + static_cast<size_t>(m) * N;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int c = e < 4 ? c0 + e : c1 + e - 4;
        y[c] = (v[e] - mean) * rstd * g[c] + b[c];
    }
}

// ---- attention (8 heads of 32) -----------------------------------------------------------------------------------

constexpr int kHeads = 8, kHd = 32, kD = 256;
constexpr int kAttQ = 16, kAttK = 64;

__device__ __forceinline__ float ldf(const float* p) { return *p; }
__device__ __forceinline__ float ldf(const bf16* p) { return __bfloat162float(*p); }

// grid (heads, ceil(Lq / 16), splits), 256 threads: thread (r = t / 16, c = t % 16) owns query row r, scores of
// keys c + 16 j, and outputs 2c, 2c + 1 of the head.
template <typename KV>
__global__ void attention_kernel(const float* __restrict__ Q, int ldq, const KV* __restrict__ K, int ldk,
                                 const KV* __restrict__ V, int ldv, int Lq, int Lk, int splits, int chunks_per_split,
                                 float* __restrict__ Opart, float* __restrict__ Mpart, float* __restrict__ Lpart) {
    __shared__ float qs[kAttQ][kHd + 1];
    __shared__ float ks[kAttK][kHd + 1];
    __shared__ float vs[kAttK][kHd];
    __shared__ float ps[kAttQ][kAttK + 1];
    const int h = blockIdx.x, q0 = blockIdx.y * kAttQ, split = blockIdx.z % splits, img = blockIdx.z / splits;
    const int t = threadIdx.x, r = t / 16, c = t % 16;
    Q += static_cast<size_t>(img) * Lq * ldq;  // the batch's images: Lq query rows and Lk key rows each
    K += static_cast<size_t>(img) * Lk * ldk;
    V += static_cast<size_t>(img) * Lk * ldv;
    const float scale = 0.17677669529663687f;  // 1 / sqrt(32)
    for (int e = t; e < kAttQ * kHd; e += blockDim.x) {
        const int rr = e / kHd, d = e % kHd;
        qs[rr][d] = q0 + rr < Lq ? Q[static_cast<size_t>(q0 + rr) * ldq + h * kHd + d] * scale : 0.0f;
    }
    float m = -INFINITY, l = 0.0f, o0 = 0.0f, o1 = 0.0f;
    const int ch_begin = split * chunks_per_split;
    const int n_chunks = (Lk + kAttK - 1) / kAttK;
    const int ch_end = min(n_chunks, ch_begin + chunks_per_split);
    for (int ch = ch_begin; ch < ch_end; ++ch) {
        const int kb = ch * kAttK;
        __syncthreads();
        for (int e = t; e < kAttK * kHd; e += blockDim.x) {
            const int kk = e / kHd, d = e % kHd;
            const bool in = kb + kk < Lk;
            ks[kk][d] = in ? ldf(K + static_cast<size_t>(kb + kk) * ldk + h * kHd + d) : 0.0f;
            vs[kk][d] = in ? ldf(V + static_cast<size_t>(kb + kk) * ldv + h * kHd + d) : 0.0f;
        }
        __syncthreads();
        float s[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kk = c + 16 * j;
            float a = 0;
#pragma unroll
            for (int d = 0; d < kHd; ++d) a = fmaf(qs[r][d], ks[kk][d], a);
            s[j] = kb + kk < Lk ? a : -INFINITY;
        }
        float mx = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float mn = fmaxf(m, mx);  // finite: every chunk has at least one key
        const float corr = __expf(m - mn);
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = __expf(s[j] - mn);
            ps[r][c + 16 * j] = p;
            sum += p;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        l = l * corr + sum;
        o0 *= corr;
        o1 *= corr;
        m = mn;
        __syncwarp();
#pragma unroll 8
        for (int kk = 0; kk < kAttK; ++kk) {
            const float p = ps[r][kk];
            o0 = fmaf(p, vs[kk][2 * c], o0);
            o1 = fmaf(p, vs[kk][2 * c + 1], o1);
        }
    }
    const int q = q0 + r;
    if (q >= Lq) return;
    const size_t base = (static_cast<size_t>(img) * splits + split) * Lq + q;
    Opart[base * kD + h * kHd + 2 * c] = o0;
    Opart[base * kD + h * kHd + 2 * c + 1] = o1;
    if (c == 0) {
        Mpart[base * kHeads + h] = m;
        Lpart[base * kHeads + h] = l;
    }
}

__global__ void attention_combine_kernel(const float* __restrict__ Opart, const float* __restrict__ Mpart,
                                         const float* __restrict__ Lpart, int nimg, int Lq, int splits,
                                         float* __restrict__ O) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nimg * Lq * kD) return;
    const int qg = idx / kD, d = idx % kD, h = d / kHd;
    const int img = qg / Lq, q = qg % Lq;
    float M = -INFINITY;
    for (int s = 0; s < splits; ++s)
        M = fmaxf(M, Mpart[((static_cast<size_t>(img) * splits + s) * Lq + q) * kHeads + h]);
    float num = 0, den = 0;
    for (int s = 0; s < splits; ++s) {
        const size_t base = (static_cast<size_t>(img) * splits + s) * Lq + q;
        const float m = Mpart[base * kHeads + h];
        if (m == -INFINITY) continue;
        const float f = __expf(m - M);
        num += f * Opart[base * kD + d];
        den += f * Lpart[base * kHeads + h];
    }
    O[idx] = num / den;
}

template <typename KV>
void attention_launch(const float* Q, int ldq, const KV* K, int ldk, const KV* V, int ldv, int nimg, int Lq, int Lk,
                      float* O, float* part, int splits, cudaStream_t stream) {
    const int n_chunks = (Lk + kAttK - 1) / kAttK;
    splits = std::max(1, std::min(splits, n_chunks));
    const int per = (n_chunks + splits - 1) / splits;
    splits = (n_chunks + per - 1) / per;  // no empty split
    float* Op = part;
    const size_t rows = static_cast<size_t>(nimg) * splits * Lq;
    float* Mp = Op + rows * kD;
    float* Lp = Mp + rows * kHeads;
    dim3 grid(kHeads, (Lq + kAttQ - 1) / kAttQ, nimg * splits);
    attention_kernel<KV><<<grid, 256, 0, stream>>>(Q, ldq, K, ldk, V, ldv, Lq, Lk, splits, per, Op, Mp, Lp);
    SRUP_CHECK_LAUNCH();
    attention_combine_kernel<<<blocks_for(static_cast<size_t>(nimg) * Lq * kD), kThreads, 0, stream>>>(
        Op, Mp, Lp, nimg, Lq, splits, O);
    SRUP_CHECK_LAUNCH();
}

// ---- output ------------------------------------------------------------------------------------------------------

__global__ void fold_refine_kernel(const float* __restrict__ Wr, const float* __restrict__ E, int nimg, int Q,
                                   float* __restrict__ M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nimg * 2 * kD) return;
    const int k = (idx / kD) % 2, c = idx % kD;
    E += static_cast<size_t>(idx / (2 * kD)) * Q * kD;
    float s = 0;
    for (int q = 0; q < Q; ++q) s = fmaf(Wr[k * (Q + 3) + q], E[q * kD + c], s);
    M[idx] = s;
}

// a block per low-resolution pixel, thread c reads the 16 sub-pixel values of channel c
__global__ void output_g_kernel(const bf16* __restrict__ conv, int h, int w, const float* __restrict__ Mw,
                                float* __restrict__ G) {
    __shared__ float red[8][32];
    const int pix = blockIdx.x, c = threadIdx.x;  // pix over the batch
    const int img = pix / (h * w), lp = pix % (h * w);
    const int y = lp / w, x = lp % w;
    Mw += static_cast<size_t>(img) * 2 * kD;
    G += static_cast<size_t>(img) * 32 * h * w;
    const uint4* src = reinterpret_cast<const uint4*>(conv + static_cast<size_t>(pix) * 4096 + c * 16);
    const uint4 u0 = src[0], u1 = src[1];
    const bf16* v0 = reinterpret_cast<const bf16*>(&u0);
    const bf16* v1 = reinterpret_cast<const bf16*>(&u1);
    const float ma = Mw[c], mb = Mw[kD + c];
    float part[32];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = fmaxf(__bfloat162float(i < 8 ? v0[i] : v1[i - 8]), 0.0f);
        part[i] = ma * v;
        part[16 + i] = mb * v;
    }
    const int lane = c & 31, wid = c / 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float s = warp_sum(part[i]);
        if (lane == i) red[wid][i] = s;
    }
    __syncthreads();
    if (c < 32) {
        float s = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += red[k][c];
        const int k = c / 16, sub = c % 16, i = sub / 4, j = sub % 4;
        const int Wo = 4 * w;
        G[(static_cast<size_t>(k) * 4 * h + 4 * y + i) * Wo + 4 * x + j] = s;
    }
}

__global__ void output_ab_kernel(const float* __restrict__ G, int nimg, int Ho, int Wo, const float* __restrict__ Wr, int Q,
                                 const float* __restrict__ br, const float* __restrict__ xn, float* __restrict__ ab) {
    const int gidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gidx >= nimg * Ho * Wo) return;
    const int img = gidx / (Ho * Wo), idx = gidx % (Ho * Wo);
    G += static_cast<size_t>(img) * 2 * Ho * Wo;
    ab += static_cast<size_t>(img) * 2 * Ho * Wo;
    const int Y = idx / Wo, X = idx % Wo;
    const int Yp = Y > 0 ? Y - 1 : 0, Xp = X > 0 ? X - 1 : 0;
    const float x0 = xn[static_cast<size_t>(gidx) * 3], x1 = xn[static_cast<size_t>(gidx) * 3 + 1],
                x2 = xn[static_cast<size_t>(gidx) * 3 + 2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float* g = G + static_cast<size_t>(k) * Ho * Wo;
        const float blur = 0.25f * ((g[Yp * Wo + Xp] + g[Yp * Wo + X]) + (g[Y * Wo + Xp] + g[Y * Wo + X]));
        const float* wr = Wr + k * (Q + 3) + Q;
        ab[static_cast<size_t>(k) * Ho * Wo + idx] = blur + (wr[0] * x0 + wr[1] * x1 + wr[2] * x2) + br[k];
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ x, bf16* __restrict__ y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}

}  // namespace

size_t cz_tone_temp_bytes(int n) {
    size_t bytes = 0;
    SRUP_CUDA(cub::DeviceRadixSort::SortKeys(nullptr, bytes, static_cast<const float*>(nullptr),
                                             static_cast<float*>(nullptr), n));
    return bytes;
}

void cz_prep_input(const uint8_t* rgb, int width, int height, int S_h, int S_w, const float* mean, const float* std,
                   float tone, const CzInputScratch& sc, bf16* x8, float* xn, cudaStream_t stream) {
    static const LabConst lc = lab_const();
    const int n = S_h * S_w;
    const bool match = tone > 0.0f;
    prep_lum_kernel<<<blocks_for(n), kThreads, 0, stream>>>(rgb, width, height, S_h, S_w, sc.L, match ? sc.q : nullptr);
    SRUP_CHECK_LAUNCH();
    if (match) {
        size_t bytes = sc.temp_bytes;
        SRUP_CUDA(cub::DeviceRadixSort::SortKeys(sc.temp, bytes, static_cast<const float*>(sc.q), sc.q_sorted, n, 0,
                                                 static_cast<int>(sizeof(float) * 8), stream));
        tone_match_kernel<<<blocks_for(n), kThreads, 0, stream>>>(sc.L, sc.q, sc.q_sorted, n, fminf(tone, 1.0f));
        SRUP_CHECK_LAUNCH();
    }
    prep_from_lum_kernel<<<blocks_for(n), kThreads, 0, stream>>>(sc.L, S_h, S_w, nullptr, HintBox{}, lc, mean[0],
                                                                 mean[1], mean[2], std[0], std[1], std[2], x8, xn);
    SRUP_CHECK_LAUNCH();
}

// ---- the local pass ---------------------------------------------------------------------------------------------

void cz_full_lum(const uint8_t* rgb, int width, int height, float* L, cudaStream_t stream) {
    full_lum_kernel<<<blocks_for(static_cast<size_t>(width) * height), kThreads, 0, stream>>>(
        rgb, static_cast<size_t>(width) * height, L);
    SRUP_CHECK_LAUNCH();
}

void cz_area_pool(const float* src, int ld, int y0, int x0, int h, int w, int S_h, int S_w, float* out, float* q,
                  cudaStream_t stream) {
    area_pool_kernel<<<blocks_for(static_cast<size_t>(S_h) * S_w), kThreads, 0, stream>>>(src, ld, y0, x0, h, w, S_h,
                                                                                          S_w, out, q);
    SRUP_CHECK_LAUNCH();
}

void cz_tone_lut(float* q, int n, float amount, const CzInputScratch& sc, float* lut, cudaStream_t stream) {
    size_t bytes = sc.temp_bytes;
    SRUP_CUDA(cub::DeviceRadixSort::SortKeys(sc.temp, bytes, static_cast<const float*>(q), sc.q_sorted, n, 0,
                                             static_cast<int>(sizeof(float) * 8), stream));
    tone_lut_kernel<<<blocks_for(kToneLut), kThreads, 0, stream>>>(sc.q_sorted, n, fminf(amount, 1.0f), lut);
    SRUP_CHECK_LAUNCH();
}

void cz_tone_apply(float* L, size_t n, const float* lut, cudaStream_t stream) {
    tone_apply_kernel<<<blocks_for(n), kThreads, 0, stream>>>(L, n, lut);
    SRUP_CHECK_LAUNCH();
}

void cz_prep_hinted(const float* L, int S_h, int S_w, const float* hint, int hint_w, int hint_h, const float box[4],
                    const float* mean, const float* std, bf16* x8, float* xn, cudaStream_t stream) {
    static const LabConst lc = lab_const();
    HintBox hb;
    if (hint) {  // train5.crop_hint's theta: box = y0 x0 y1 x1 as fractions of the picture
        hb.sx = box[3] - box[1], hb.ox = box[1] + box[3] - 1.0f;
        hb.sy = box[2] - box[0], hb.oy = box[0] + box[2] - 1.0f;
        hb.hw = hint_w, hb.hh = hint_h;
    }
    prep_from_lum_kernel<<<blocks_for(static_cast<size_t>(S_h) * S_w), kThreads, 0, stream>>>(
        L, S_h, S_w, hint, hb, lc, mean[0], mean[1], mean[2], std[0], std[1], std[2], x8, xn);
    SRUP_CHECK_LAUNCH();
}

void cz_local_accumulate(const float* ab, int S_h, int S_w, int y, int x, int th, int tw, int width, int height,
                         float* acc, float* wsum, cudaStream_t stream) {
    local_accum_kernel<<<blocks_for(static_cast<size_t>(th) * tw), kThreads, 0, stream>>>(ab, S_h, S_w, y, x, th, tw,
                                                                                        width, height, acc, wsum);
    SRUP_CHECK_LAUNCH();
}

void cz_local_finish(const float* acc, const float* wsum, size_t n, float* ab, cudaStream_t stream) {
    local_finish_kernel<<<blocks_for(n), kThreads, 0, stream>>>(acc, wsum, n, ab);
    SRUP_CHECK_LAUNCH();
}

void cz_layernorm(const float* x, int rows, int C, const float* g, const float* b, float eps, bool relu, float* y,
                  int ldy, cudaStream_t stream) {
    layernorm_launch(x, rows, C, g, b, eps, relu, y, ldy, stream);
}
void cz_layernorm(const float* x, int rows, int C, const float* g, const float* b, float eps, bool relu, bf16* y,
                  int ldy, cudaStream_t stream) {
    layernorm_launch(x, rows, C, g, b, eps, relu, y, ldy, stream);
}

void cz_dwconv_ln(const float* x, int n, int H, int W, int C, const float* w, const float* bias, const float* g,
                  const float* b, bf16* y, cudaStream_t stream) {
    SRUP_REQUIRE(C % 4 == 0 && C <= 4096, "colorize: depthwise width");
    const int threads = ((C / 4 + 31) / 32) * 32;
    dim3 grid((W + kDwPix - 1) / kDwPix, n * H);
    dwconv_ln_kernel<<<grid, threads, 0, stream>>>(x, H, W, C, w, bias, g, b, y);
    SRUP_CHECK_LAUNCH();
}

void cz_relu_affine(bf16* x, int rows, int C, const float* s, const float* t, cudaStream_t stream) {
    const size_t n = static_cast<size_t>(rows) * C;
    relu_affine_kernel<<<blocks_for(n), kThreads, 0, stream>>>(x, n, C, s, t);
    SRUP_CHECK_LAUNCH();
}

void cz_shuffle_blur(const bf16* conv, int nimg, int h, int w, int C, int r, const float* s, const float* t,
                     bf16* out, int ldo, cudaStream_t stream) {
    const size_t n = static_cast<size_t>(nimg) * h * r * w * r * C;
    shuffle_blur_kernel<<<blocks_for(n), kThreads, 0, stream>>>(conv, nimg, h, w, C, r, s, t, out, ldo);
    SRUP_CHECK_LAUNCH();
}

int cz_linear_splits(int M, int N, int K) {
    const int base = (N / kLinN) * ((M + kLinM - 1) / kLinM);
    const int steps = K / kLinK;
    int splits = 1;
    while (base * splits < 384 && steps % (splits * 2) == 0) splits *= 2;
    return splits;
}

namespace {
int linear_part(const float* X, const float* X2, int ldx, int x2_rows, const bf16* Wt, int M, int N, int K,
                float* part, cudaStream_t stream) {
    SRUP_REQUIRE(N % kLinN == 0 && K % kLinK == 0, "colorize: linear shape");
    const int splits = cz_linear_splits(M, N, K);
    dim3 grid(N / kLinN, (M + kLinM - 1) / kLinM, splits);
    linear_part_kernel<<<grid, 256, 0, stream>>>(X, X2, ldx, x2_rows > 0 ? x2_rows : M, Wt, M, N, K / splits, part);
    SRUP_CHECK_LAUNCH();
    return splits;
}
}  // namespace

void cz_linear(const float* X, const float* X2, int ldx, const bf16* Wt, const float* b, const float* R, bool relu,
               float* Y, int ldy, int M, int N, int K, float* part, cudaStream_t stream, int x2_rows) {
    const int splits = linear_part(X, X2, ldx, x2_rows, Wt, M, N, K, part, stream);
    cz_linear_reduce(part, splits, M, N, b, R, relu, Y, ldy, stream);
}

void cz_linear_ln(const float* X, int ldx, const bf16* Wt, const float* b, const float* R, const float* g,
                  const float* beta, float eps, float* Y, int M, int K, float* part, cudaStream_t stream) {
    const int splits = linear_part(X, nullptr, ldx, 0, Wt, M, 256, K, part, stream);
    linear_reduce_ln_kernel<<<blocks_for(M, kThreads / 32), kThreads, 0, stream>>>(part, splits, M, b, R, g, beta, eps,
                                                                                   Y);
    SRUP_CHECK_LAUNCH();
}

void cz_linear_reduce(const float* part, int splits, int M, int N, const float* b, const float* R, bool relu, float* Y,
                      int ldy, cudaStream_t stream) {
    SRUP_REQUIRE(N % 4 == 0 && ldy % 4 == 0, "colorize: reduce shape");
    linear_reduce_kernel<<<blocks_for(static_cast<size_t>(M) * (N / 4)), kThreads, 0, stream>>>(part, splits, M, N, b,
                                                                                                 R, relu, Y, ldy);
    SRUP_CHECK_LAUNCH();
}

void cz_attention(const float* Q, int ldq, const bf16* K, int ldk, const bf16* V, int ldv, int n, int Lq, int Lk,
                  float* O, float* part, int splits, cudaStream_t stream) {
    attention_launch(Q, ldq, K, ldk, V, ldv, n, Lq, Lk, O, part, splits, stream);
}
void cz_attention(const float* Q, int ldq, const float* K, int ldk, const float* V, int ldv, int n, int Lq, int Lk,
                  float* O, float* part, int splits, cudaStream_t stream) {
    attention_launch(Q, ldq, K, ldk, V, ldv, n, Lq, Lk, O, part, splits, stream);
}

void cz_fold_refine(const float* Wr, const float* E, int n, int Q, float* M, cudaStream_t stream) {
    fold_refine_kernel<<<blocks_for(static_cast<size_t>(n) * 2 * kD), kThreads, 0, stream>>>(Wr, E, n, Q, M);
    SRUP_CHECK_LAUNCH();
}

void cz_output_ab(const bf16* conv, int n, int h, int w, const float* M, const float* Wr, int Q, const float* br,
                  const float* xn, float* G, float* ab, cudaStream_t stream) {
    output_g_kernel<<<n * h * w, kD, 0, stream>>>(conv, h, w, M, G);
    SRUP_CHECK_LAUNCH();
    const int Ho = 4 * h, Wo = 4 * w;
    output_ab_kernel<<<blocks_for(static_cast<size_t>(n) * Ho * Wo), kThreads, 0, stream>>>(G, n, Ho, Wo, Wr, Q, br, xn,
                                                                                           ab);
    SRUP_CHECK_LAUNCH();
}

void cz_f32_to_bf16(const float* x, bf16* y, size_t n, cudaStream_t stream) {
    f32_to_bf16_kernel<<<blocks_for(n), kThreads, 0, stream>>>(x, y, n);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
