#include "wavelet.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include "parallel.h"

namespace srup {

namespace {

int threads_for(int n) {
    return std::max(1, std::min<int>({static_cast<int>(std::thread::hardware_concurrency()), 16, n}));
}

// One 3-tap pass along a row: o[x] = (s[x - r] + 2 s[x] + s[x + r]) / 4 with the indices clamped to [0, w), as
// 0.25 a + 0.5 b + 0.25 c in float32; the columns away from the edges in a loop of their own, which vectorizes.
void row_pass(const float* __restrict s, float* __restrict o, int w, int r) {
    const int lo = std::min(r, w), hi = std::max(lo, w - r);
    for (int x = 0; x < lo; ++x)
        o[x] = 0.25f * s[0] + 0.5f * s[x] + 0.25f * s[std::min(x + r, w - 1)];
    for (int x = lo; x < hi; ++x) o[x] = 0.25f * s[x - r] + 0.5f * s[x] + 0.25f * s[x + r];
    for (int x = hi; x < w; ++x)
        o[x] = 0.25f * s[std::max(x - r, 0)] + 0.5f * s[x] + 0.25f * s[w - 1];
}

// o = ref - sr along a row
void diff_row(const float* __restrict ref, const float* __restrict sr, float* __restrict o, int w) {
    for (int x = 0; x < w; ++x) o[x] = ref[x] - sr[x];
}

// One 3-tap pass down the columns: o[x] = 0.25 a[x] + 0.5 b[x] + 0.25 e[x] (a and e the rows r above and below, clamped)
void col_pass(const float* __restrict a, const float* __restrict b, const float* __restrict e, float* __restrict o,
              int w) {
    for (int x = 0; x < w; ++x) o[x] = 0.25f * a[x] + 0.5f * b[x] + 0.25f * e[x];
}

// The last pass down the columns, added to the result and clamped to [0, 1]
void col_pass_add(const float* __restrict a, const float* __restrict b, const float* __restrict e,
                  float* __restrict sr, int w) {
    for (int x = 0; x < w; ++x) {
        const float v = sr[x] + (0.25f * a[x] + 0.5f * b[x] + 0.25f * e[x]);
        const float lo = v < 0.0f ? 0.0f : v;  // std::min(std::max(v, 0.0f), 1.0f), written out so that it vectorizes
        sr[x] = 1.0f < lo ? 1.0f : lo;
    }
}

}  // namespace

void wavelet_correct(float* sr, const float* ref, int w, int h) {
    if (w <= 0 || h <= 0) return;
    const size_t plane = static_cast<size_t>(w) * h;
    std::vector<float> d(3 * plane), t(3 * plane);
    const int rows = 3 * h;  // (channel, row) pairs
    const int nt = threads_for(rows);
    constexpr int kDilations[] = {1, 2, 4, 8, 16};
    // one team for all passes, each thread on its own block of rows (the rows its vertical passes read are mostly
    // the ones its horizontal passes wrote); a pass starts when the one before has ended
    parallel_team(nt, [&](int tid, auto&& sync) {
        const int k0 = static_cast<int>(static_cast<int64_t>(rows) * tid / nt);
        const int k1 = static_cast<int>(static_cast<int64_t>(rows) * (tid + 1) / nt);
        std::vector<float> diff(static_cast<size_t>(w));
        for (int r : kDilations) {
            // horizontal into t; the first pass reads ref - sr directly
            for (int k = k0; k < k1; ++k) {
                const size_t o = static_cast<size_t>(k) * w;
                const float* s = d.data() + o;
                if (r == 1) {
                    diff_row(ref + o, sr + o, diff.data(), w);
                    s = diff.data();
                }
                row_pass(s, t.data() + o, w, r);
            }
            if (!sync()) return;
            // vertical back into d; the last pass adds the result to sr and clamps it to [0, 1]
            for (int k = k0; k < k1; ++k) {
                const int c = k / h, y = k % h;
                const float* base = t.data() + static_cast<size_t>(c) * plane;
                const float* a = base + static_cast<size_t>(std::max(y - r, 0)) * w;
                const float* b = base + static_cast<size_t>(y) * w;
                const float* e = base + static_cast<size_t>(std::min(y + r, h - 1)) * w;
                const size_t o = static_cast<size_t>(k) * w;
                if (r == 16) col_pass_add(a, b, e, sr + o, w);
                else col_pass(a, b, e, d.data() + o, w);
            }
            if (r != 16 && !sync()) return;
        }
    });
}

}  // namespace srup
