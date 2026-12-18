// Device part of the colour-restoration model (color_restore.h): five 3 x 3 stride-2 convolutions with LeakyReLU on
// the 256 x 256 copy, then the mean and maximum of each channel of the last layer. Float32 throughout, one thread per
// output value: the model is small (about 75 million multiply-adds per picture), so plain kernels suffice.
#include "color_restore.h"
#include "common.h"

#include <cuda_runtime.h>

namespace srup {
namespace {

// in: cin x h x w (planar), out: cout x (h / 2) x (w / 2); weights OIHW; padding 1.
__global__ void conv3x3_s2_leaky(const float* __restrict__ in, const float* __restrict__ w, const float* __restrict__ b,
                                 float* __restrict__ out, int cin, int cout, int h, int wd, float slope) {
    const int oh = h / 2, ow = wd / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cout * oh * ow) return;
    const int co = idx / (oh * ow), r = idx % (oh * ow), oy = r / ow, ox = r % ow;
    float acc = b[co];
    const float* wc = w + static_cast<size_t>(co) * cin * 9;
    for (int ci = 0; ci < cin; ++ci) {
        const float* ip = in + static_cast<size_t>(ci) * h * wd;
        const float* wk = wc + ci * 9;
        for (int ky = 0; ky < 3; ++ky) {
            const int iy = oy * 2 - 1 + ky;
            if (iy < 0 || iy >= h) continue;
            for (int kx = 0; kx < 3; ++kx) {
                const int ix = ox * 2 - 1 + kx;
                if (ix < 0 || ix >= wd) continue;
                acc += wk[ky * 3 + kx] * ip[iy * wd + ix];
            }
        }
    }
    out[idx] = acc >= 0.0f ? acc : acc * slope;
}

// One thread per channel: mean and maximum over n positions.
__global__ void channel_mean_max(const float* __restrict__ in, int channels, int n, float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* p = in + static_cast<size_t>(c) * n;
    float s = 0.0f, m = p[0];
    for (int i = 0; i < n; ++i) {
        s += p[i];
        m = fmaxf(m, p[i]);
    }
    out[c] = s / static_cast<float>(n);
    out[channels + c] = m;
}

}  // namespace

void color_conv_features_gpu(const ColorGpuLayer* layers, const float* input_device, float* scratch_a, float* scratch_b,
                             float slope, float* avg_max_device, void* stream_) {
    cudaStream_t stream = static_cast<cudaStream_t>(stream_);
    const float* in = input_device;
    float* bufs[2] = {scratch_a, scratch_b};
    int size = kColorInput;
    for (int i = 0; i < 5; ++i) {
        const ColorGpuLayer& L = layers[i];
        float* out = bufs[i % 2];
        const int n = L.cout * (size / 2) * (size / 2);
        conv3x3_s2_leaky<<<(n + 255) / 256, 256, 0, stream>>>(in, L.w, L.b, out, L.cin, L.cout, size, size, slope);
        SRUP_CHECK_LAUNCH();
        in = out;
        size /= 2;
    }
    const int ch = layers[4].cout;
    channel_mean_max<<<(ch + 127) / 128, 128, 0, stream>>>(in, ch, size * size, avg_max_device);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
