#include "wavelet.h"

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

#include "parallel.h"

namespace srup {

namespace {

int threads_for(int n) {
    return std::max(1, std::min<int>({static_cast<int>(std::thread::hardware_concurrency()), 16, n}));
}

}  // namespace

void wavelet_correct(float* sr, const float* ref, int w, int h) {
    if (w <= 0 || h <= 0) return;
    const size_t plane = static_cast<size_t>(w) * h;
    std::vector<float> d(3 * plane), t(3 * plane);
    const int rows = 3 * h;  // (channel, row) pairs
    const int nt = threads_for(rows);
    parallel_strided(rows, nt, [&](int k) {
        const size_t o = static_cast<size_t>(k) * w;
        for (int x = 0; x < w; ++x) d[o + x] = ref[o + x] - sr[o + x];
    });
    for (int r : {1, 2, 4, 8, 16}) {
        // horizontal: t = (d[x - r] + 2 d[x] + d[x + r]) / 4, indices clamped to the rectangle
        parallel_strided(rows, nt, [&](int k) {
            const float* s = d.data() + static_cast<size_t>(k) * w;
            float* o = t.data() + static_cast<size_t>(k) * w;
            for (int x = 0; x < w; ++x) {
                const float a = s[std::max(x - r, 0)], b = s[x], c = s[std::min(x + r, w - 1)];
                o[x] = 0.25f * a + 0.5f * b + 0.25f * c;
            }
        });
        // vertical, back into d
        parallel_strided(rows, nt, [&](int k) {
            const int c = k / h, y = k % h;
            const float* base = t.data() + static_cast<size_t>(c) * plane;
            const float* a = base + static_cast<size_t>(std::max(y - r, 0)) * w;
            const float* b = base + static_cast<size_t>(y) * w;
            const float* e = base + static_cast<size_t>(std::min(y + r, h - 1)) * w;
            float* o = d.data() + static_cast<size_t>(k) * w;
            for (int x = 0; x < w; ++x) o[x] = 0.25f * a[x] + 0.5f * b[x] + 0.25f * e[x];
        });
    }
    parallel_strided(rows, nt, [&](int k) {
        const size_t o = static_cast<size_t>(k) * w;
        for (int x = 0; x < w; ++x) sr[o + x] = std::min(std::max(sr[o + x] + d[o + x], 0.0f), 1.0f);
    });
}

}  // namespace srup
