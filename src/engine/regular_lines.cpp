#include "regular_lines.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <thread>

#include "parallel.h"
#include "waves.h"

#pragma fp_contract(off)

namespace srup {

namespace {

constexpr int kSide = 128, kStep = kSide / 2, kHalf = kSide / 2 + 1, kRings = 10;
constexpr double kFrom = 0.09, kTo = 0.48, kWide = 0.039, kStrong = 0.8;
constexpr float kOver = 2.2f, kNear = 1.3f, kLeast = 0.7f, kNothing = 1e-9f;

int mirrored(int i, int n) {
    while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i;
    return i;
}

struct Plan {
    Waves waves{kSide};
    std::array<float, kSide> window{};
    std::array<std::vector<int>, kRings> ring;  // the places of its frequencies in the half of them, kSide rows of kHalf
    Plan() {
        for (int i = 0; i < kSide; ++i) window[i] = static_cast<float>(std::sqrt(0.5 - 0.5 * std::cos(2 * 3.14159265358979323846 * (i + 0.5) / kSide)));
        for (int y = 0; y < kSide; ++y)
            for (int x = 0; x < kHalf; ++x) {
                const double fy = (y < kSide / 2 ? y : y - kSide) / static_cast<double>(kSide), fx = x / static_cast<double>(kSide), f = std::sqrt(fx * fx + fy * fy);
                if (f >= kFrom && f < kTo) ring[std::min(static_cast<int>((f - kFrom) / kWide), kRings - 1)].push_back(y * kHalf + x);
            }
    }
};

float quantile(std::vector<float>& v) {
    const double at = kStrong * static_cast<double>(v.size() - 1);
    const auto k = static_cast<ptrdiff_t>(at);
    std::nth_element(v.begin(), v.begin() + k, v.end());
    const float low = v[k], high = k + 1 < static_cast<ptrdiff_t>(v.size()) ? *std::min_element(v.begin() + k + 1, v.end()) : low;
    return low + (high - low) * static_cast<float>(at - static_cast<double>(k));
}

// What the square from (left, top) gives, times the window; false: nothing.
bool square(const Plan& plan, const std::vector<float>& P, const std::vector<float>& V, int w, int h, int left, int top, float* out) {
    std::vector<Wave> z(static_cast<size_t>(kSide) * kSide);  // the two at once, as the real and the imaginary part
    std::array<int, kSide> across;
    for (int x = 0; x < kSide; ++x) across[x] = mirrored(left + x, w);
    for (int y = 0; y < kSide; ++y) {
        const size_t row = static_cast<size_t>(mirrored(top + y, h)) * w;
        for (int x = 0; x < kSide; ++x) {
            const float k = plan.window[y] * plan.window[x];
            z[static_cast<size_t>(y) * kSide + x] = {P[row + across[x]] * k, V[row + across[x]] * k};
        }
    }
    plan.waves.turn(z, false);
    std::vector<Wave> v(static_cast<size_t>(kSide) * kHalf);
    std::vector<float> a(v.size()), b(v.size()), some;
    for (int y = 0; y < kSide; ++y)
        for (int x = 0; x < kHalf; ++x) {
            const Wave p = z[static_cast<size_t>(y) * kSide + x], q = z[static_cast<size_t>((kSide - y) % kSide) * kSide + (kSide - x) % kSide];
            const size_t i = static_cast<size_t>(y) * kHalf + x;
            const Wave u{0.5f * (p.re + q.re), 0.5f * (p.im - q.im)};
            v[i] = {0.5f * (p.im + q.im), 0.5f * (q.re - p.re)};
            a[i] = std::sqrt(u.re * u.re + u.im * u.im), b[i] = std::sqrt(v[i].re * v[i].re + v[i].im * v[i].im);
        }
    std::fill(z.begin(), z.end(), Wave{0, 0});
    bool any = false;
    for (const std::vector<int>& ring : plan.ring) {
        some.clear();
        for (const int i : ring) some.push_back(a[i]);
        const float qa = quantile(some);
        some.clear();
        for (const int i : ring) some.push_back(b[i]);
        const float qb = quantile(some), wide = kNear * std::max(qb / std::max(qa, kNothing), kLeast);
        for (const int i : ring) {
            if (b[i] <= kOver * qb) continue;
            const int y = i / kHalf, x = i % kHalf;
            float s = 0;
            for (int j = -1; j <= 1; ++j)
                for (int k = -1; k <= 1; ++k) {
                    const int n = x + k, m = y + j;  // (beyond the half, the same amplitude lies opposite)
                    const bool there = n >= 0 && n < kHalf;
                    s = std::max(s, a[static_cast<size_t>(((there ? m : -m) + 2 * kSide) % kSide) * kHalf + (there ? n : n < 0 ? -n : kSide - n)]);
                }
            const float limit = std::max(kOver * qb, wide * s);
            if (b[i] <= limit) continue;
            const float g = limit / b[i] - 1.0f;
            const Wave d{v[i].re * g, v[i].im * g};
            z[static_cast<size_t>(y) * kSide + x] = d;
            if (x > 0 && x < kHalf - 1) z[static_cast<size_t>((kSide - y) % kSide) * kSide + (kSide - x)] = {d.re, -d.im};
            any = true;
        }
    }
    if (!any) return false;
    plan.waves.turn(z, true);
    for (int y = 0; y < kSide; ++y)
        for (int x = 0; x < kSide; ++x) out[static_cast<size_t>(y) * kSide + x] = z[static_cast<size_t>(y) * kSide + x].re * (plan.window[y] * plan.window[x] / (kSide * kSide));
    return true;
}

}  // namespace

std::vector<float> without_lines(const std::vector<float>& P, const std::vector<float>& V, int w, int h) {
    static const Plan plan;
    const int nt = static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
    const int nx = (w - 1) / kStep + 2, ny = (h - 1) / kStep + 2;  // the first ones begin kStep before the picture
    constexpr size_t kSize = static_cast<size_t>(kSide) * kSide;
    std::vector<float> squares(kSize * nx * ny);
    std::vector<char> any(static_cast<size_t>(nx) * ny);
    parallel_strided(nx * ny, nt, [&](int i) { any[i] = square(plan, P, V, w, h, (i % nx - 1) * kStep, (i / nx - 1) * kStep, squares.data() + kSize * i); });
    std::vector<float> out(static_cast<size_t>(w) * h);
    parallel_strided(h, nt, [&](int y) {
        float* d = out.data() + static_cast<size_t>(y) * w;
        for (int j = y / kStep; j <= y / kStep + 1; ++j)
            for (int k = 0; k < nx; ++k) {
                const size_t i = static_cast<size_t>(j) * nx + k;
                if (!any[i]) continue;
                const int left = (k - 1) * kStep;
                const float* s = squares.data() + kSize * i + static_cast<size_t>(y - (j - 1) * kStep) * kSide;
                for (int x = std::max(0, left); x < std::min(w, left + kSide); ++x) d[x] += s[x - left];
            }
    });
    return out;
}

}  // namespace srup
