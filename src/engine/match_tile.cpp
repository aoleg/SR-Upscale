#include "match_tile.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <thread>

#include "grain_noise.h"
#include "parallel.h"
#include "regular_lines.h"

#pragma fp_contract(off)

namespace srup {

namespace {

constexpr double kTones = 10, kDetailKept = 0.92, kBlurStep = 0.2, kSoftSmooth = 2, kGrainSmooth = 1, kGrainQuantile = 0.2;
constexpr int kBlurs = 9;  // 0 to 1.6
constexpr int kDetailSide = 81, kPlace = 8, kBandSide = 7, kCalmPlaces = 13;  // (99 pixels)
constexpr float kFade = 30.0f / 255.0f;

using Plane = std::vector<float>;

template <typename F>
void each(int n, F&& fn) {
    parallel_strided(n, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), fn);
}

int mirrored(int i, int n) {
    while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i;
    return i;
}

// One value for each kPlace pixels each way, from the first pixel on.
struct Places {
    int w = 0, h = 0;
    Plane v;
    Places(int tile_w, int tile_h) : w((tile_w + kPlace - 1) / kPlace), h((tile_h + kPlace - 1) / kPlace), v(static_cast<size_t>(w) * h) {}
};

// The mean of of(value) in the square of `side` around each place.
template <typename Of>
std::vector<double> means(const Plane& from, int w, int h, int side, const Places& at, Of&& of) {
    const int r = side / 2;
    std::vector<double> rows(static_cast<size_t>(h) * at.w), sums(static_cast<size_t>(w) + 2 * r + 1), out(at.v.size());
    for (int y = 0; y < h; ++y) {
        const float* s = from.data() + static_cast<size_t>(y) * w;
        for (int x = 0; x < w + 2 * r; ++x) sums[x + 1] = sums[x] + of(static_cast<double>(s[mirrored(x - r, w)]));
        for (int x = 0; x < at.w; ++x) rows[static_cast<size_t>(y) * at.w + x] = sums[x * kPlace + side] - sums[x * kPlace];
    }
    std::vector<double> down(static_cast<size_t>(h) + 2 * r + 1);
    for (int x = 0; x < at.w; ++x) {
        for (int y = 0; y < h + 2 * r; ++y) down[y + 1] = down[y] + rows[static_cast<size_t>(mirrored(y - r, h)) * at.w + x];
        for (int y = 0; y < at.h; ++y) out[static_cast<size_t>(y) * at.w + x] = (down[y * kPlace + side] - down[y * kPlace]) / (static_cast<double>(side) * side);
    }
    return out;
}

Plane lightness(const Plane& rgb, size_t n) {
    Plane l(n);
    const float *r = rgb.data(), *g = r + n, *b = g + n;
    for (size_t i = 0; i < n; ++i) l[i] = 0.299f * r[i] + 0.587f * g[i] + 0.114f * b[i];
    return l;
}

// Of a picture blurred by `blur`.
Places detail(const Plane& light, int w, int h, double blur) {
    const double sigma = std::sqrt(1 + blur * blur);
    Plane log = gauss_filtered(light, w, h, sigma, 1, 2, 0);
    const Plane down = gauss_filtered(light, w, h, sigma, 1, 0, 2);
    for (size_t i = 0; i < log.size(); ++i) log[i] += down[i];
    Places d(w, h);
    const std::vector<double> mean = means(log, w, h, kDetailSide, d, [](double v) { return v; }), square = means(log, w, h, kDetailSide, d, [](double v) { return v * v; });
    for (size_t i = 0; i < d.v.size(); ++i) d.v[i] = static_cast<float>(std::sqrt(std::max(0.0, square[i] - mean[i] * mean[i])));
    return d;
}

// How strong a band is where it is calm.
Places calm(const Plane& band, int w, int h) {
    Places out(w, h);
    std::vector<double> square = means(band, w, h, kBandSide, out, [](double v) { return v * v; });
    std::vector<double> around(kCalmPlaces * kCalmPlaces);
    for (int y = 0; y < out.h; ++y)
        for (int x = 0; x < out.w; ++x) {
            size_t n = 0;
            for (int j = -kCalmPlaces / 2; j <= kCalmPlaces / 2; ++j)
                for (int i = -kCalmPlaces / 2; i <= kCalmPlaces / 2; ++i) around[n++] = square[static_cast<size_t>(mirrored(y + j, out.h)) * out.w + mirrored(x + i, out.w)];
            const auto nth = around.begin() + static_cast<ptrdiff_t>(kGrainQuantile * static_cast<double>(n));
            std::nth_element(around.begin(), nth, around.end());
            out.v[static_cast<size_t>(y) * out.w + x] = static_cast<float>(std::sqrt(std::max(0.0, *nth)));
        }
    return out;
}

// That of plain noise.
const std::array<float, kGrainBands>& noise_strength() {
    static const std::array<float, kGrainBands> strength = [] {
        std::array<float, kGrainBands> s{};
        for (size_t b = 0; b < kGrainBands; ++b) {
            std::vector<double> root;
            for (int y = 0; y < kNoiseSide; y += 2)
                for (int x = 0; x < kNoiseSide; x += 2) {
                    double sum = 0;
                    for (int j = 0; j < kBandSide; ++j)
                        for (int i = 0; i < kBandSide; ++i) sum += static_cast<double>(grain_noise(b, x + i, y + j)) * grain_noise(b, x + i, y + j);
                    root.push_back(std::sqrt(sum / (kBandSide * kBandSide)));
                }
            const auto nth = root.begin() + static_cast<ptrdiff_t>(kGrainQuantile * static_cast<double>(root.size()));
            std::nth_element(root.begin(), nth, root.end());
            s[b] = static_cast<float>(*nth);
        }
        return s;
    }();
    return strength;
}

// Row y of the pixels, evenly between the places.
void row_of(const Places& p, int y, int w, float* out) {
    const int y0 = y / kPlace, y1 = std::min(y0 + 1, p.h - 1);
    const float fy = static_cast<float>(y % kPlace) / kPlace;
    const float *a = p.v.data() + static_cast<size_t>(y0) * p.w, *b = p.v.data() + static_cast<size_t>(y1) * p.w;
    for (int x = 0; x < w; ++x) {
        const int x0 = x / kPlace, x1 = std::min(x0 + 1, p.w - 1);
        const float fx = static_cast<float>(x % kPlace) / kPlace;
        const float top = a[x0] + (a[x1] - a[x0]) * fx, bottom = b[x0] + (b[x1] - b[x0]) * fx;
        out[x] = top + (bottom - top) * fy;
    }
}

}  // namespace

void match_tile(const std::vector<float>& picture, std::vector<float>& made, int w, int h, int left, int top, std::vector<float>& grain) {
    const size_t n = static_cast<size_t>(w) * h;
    each(3, [&](int c) {
        float* u = made.data() + c * n;
        const float* p = picture.data() + c * n;
        Plane d(n);
        for (size_t i = 0; i < n; ++i) d[i] = p[i] - u[i];
        d = gauss_filtered(d, w, h, kTones, 1, 0, 0);
        for (size_t i = 0; i < n; ++i) u[i] += d[i];
    });

    // What P has, and U at each blur.
    const Plane was = lightness(picture, n), now = lightness(made, n);
    std::vector<Places> had(kBlurs + 1, Places(w, h));
    std::array<Plane, kGrainBands> broad;
    each(kBlurs + 1 + static_cast<int>(kGrainBands), [&](int k) {
        if (k == 0) had[0] = detail(was, w, h, 0);
        else if (k <= kBlurs) had[k] = detail(now, w, h, (k - 1) * kBlurStep);
        else broad[k - kBlurs - 1] = gauss_filtered(was, w, h, kGrainBlurs[k - kBlurs - 1], 1, 0, 0);
    });
    Places blur(w, h);
    for (size_t i = 0; i < blur.v.size(); ++i) {
        const double want = kDetailKept * had[0].v[i];
        double before = had[1].v[i];
        if (before <= want) continue;
        blur.v[i] = kBlurs - 1;  // in steps
        for (int k = 1; k < kBlurs; ++k) {
            const double here = std::min<double>(before, had[k + 1].v[i]);
            if (here <= want) {
                blur.v[i] = static_cast<float>(k - 1 + std::clamp((before - want) / std::max(before - here, 1e-9), 0.0, 1.0));
                break;
            }
            before = here;
        }
    }
    blur.v = gauss_filtered(blur.v, blur.w, blur.h, kSoftSmooth, 1, 0, 0);
    if (const float most = *std::max_element(blur.v.begin(), blur.v.end()); most > 0) {
        const int steps = std::min(kBlurs - 1, static_cast<int>(std::ceil(most)));
        std::vector<Plane> blurred(static_cast<size_t>(3) * steps);
        each(3 * steps, [&](int k) {
            const size_t c = static_cast<size_t>(k) % 3 * n;
            blurred[k] = gauss_filtered(Plane(made.begin() + c, made.begin() + c + n), w, h, (k / 3 + 1) * kBlurStep, 1, 0, 0);
        });
        each(h, [&](int y) {
            Plane at(w);
            row_of(blur, y, w, at.data());
            for (int x = 0; x < w; ++x) {
                const int k = std::min(static_cast<int>(at[x]), steps - 1);
                const float f = std::min(at[x] - static_cast<float>(k), 1.0f);
                const size_t i = static_cast<size_t>(y) * w + x;
                for (int c = 0; c < 3; ++c) {
                    float& u = made[c * n + i];
                    const float a = k ? blurred[3 * (k - 1) + c][i] : u, b = blurred[3 * k + c][i];
                    u = a + (b - a) * f;
                }
            }
        });
    }

    const Plane light = lightness(made, n);
    std::array<Plane, kGrainBands> mine;
    each(static_cast<int>(kGrainBands), [&](int b) { mine[b] = gauss_filtered(light, w, h, kGrainBlurs[b], 1, 0, 0); });
    std::vector<Places> strength(kGrainBands, Places(w, h)), theirs(kGrainBands, Places(w, h));
    each(2 * static_cast<int>(kGrainBands), [&](int k) {
        const int b = k / 2;
        const Plane &from = k % 2 ? light : was, &to = k % 2 ? mine[b] : broad[b], &finer = b == 0 ? from : k % 2 ? mine[b - 1] : broad[b - 1];
        Plane band(n);
        for (size_t i = 0; i < n; ++i) band[i] = finer[i] - to[i];
        (k % 2 ? strength : theirs)[b] = calm(band, w, h);
    });
    for (size_t b = 0; b < kGrainBands; ++b) {
        for (size_t i = 0; i < strength[b].v.size(); ++i) {
            const float p = theirs[b].v[i], m = strength[b].v[i];
            strength[b].v[i] = std::sqrt(std::max(0.0f, p * p - m * m)) / noise_strength()[b];
        }
        strength[b].v = gauss_filtered(strength[b].v, strength[b].w, strength[b].h, kGrainSmooth, 1, 0, 0);
    }
    grain.assign(n, 0.0f);
    each(h, [&](int y) {
        Plane s(w);
        float* d = grain.data() + static_cast<size_t>(y) * w;
        for (size_t b = 0; b < kGrainBands; ++b) {
            row_of(strength[b], y, w, s.data());
            for (int x = 0; x < w; ++x) d[x] += s[x] * grain_noise(b, left + x, top + y);
        }
        const float* l = light.data() + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) d[x] *= std::clamp(std::min(l[x], 1.0f - l[x]) / kFade, 0.0f, 1.0f);
    });

    Plane shown(n);  // with its grain
    for (size_t i = 0; i < n; ++i) shown[i] = light[i] + grain[i];
    const Plane lines = without_lines(was, shown, w, h);
    each(3, [&](int c) {
        float* u = made.data() + c * n;
        for (size_t i = 0; i < n; ++i) u[i] += lines[i];
    });
}

}  // namespace srup
