#include "tiling.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "upscaler.h"

namespace srup {

namespace {
constexpr int64_t kMaxTiles = 1000000;  // far more than any image needs (20000 x 20000 pixels at x4 and overlap 0.25 is about 11000)
}

const char* tiling_name(const Grid& g) {
    return g.tiling == Tiling::Fitted ? "fitted-896-1152" : g.tiling == Tiling::Whole ? "whole" : "grid1024";
}

int fitted_min_overlap(double overlap) { return std::max(1, static_cast<int>(overlap * 1024.0 + 0.5)); }

AxisPlan fit_axis(int L, int scale, int min_overlap, int floor, int ceiling) {
    AxisPlan a;
    const int64_t Lo = static_cast<int64_t>(L) * scale;
    if (Lo <= ceiling) {
        const int64_t side = std::max<int64_t>(floor, (Lo + kFitStep - 1) / kFitStep * kFitStep);
        a.tile = static_cast<int>(side / scale);
        a.pos = {0};
        a.padded = std::max(L, a.tile);
        return a;
    }
    const int ov_in = (min_overlap + scale - 1) / scale;
    for (int64_t n = 2;; ++n) {
        for (int side = floor; side <= ceiling; side += kFitStep) {
            const int t = side / scale;
            if (t >= L) break;
            const int64_t step = (L - t + n - 2) / (n - 1);
            if (step <= t - ov_in) {
                a.tile = t;
                a.padded = L;
                a.pos.resize(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i)
                    a.pos[static_cast<size_t>(i)] =
                        static_cast<int>((2 * i * (L - t) + (n - 1)) / (2 * (n - 1)));  // rounded half up
                return a;
            }
        }
        // the ceiling's tile less the overlap is at least 32 input pixels (min_overlap <= 1024), so some n fits
        if (n > L) throw std::invalid_argument("overlap too large for fitted tiles");
    }
}

Grid make_grid(int W, int H, int scale, double overlap, Tiling tiling) {
    if (scale != 1 && scale != 2 && scale != 4) throw std::invalid_argument("scale must be 1, 2 or 4");
    // Not 0: tiles that only touch leave a seam, because the blend weight of a tile's first row and column is 0.
    if (!(overlap > 0.0 && overlap < 1.0)) throw std::invalid_argument("overlap must lie in (0, 1)");
    if (W < 1 || H < 1) throw std::invalid_argument("image size must be at least 1 x 1");
    // pixel coordinates are 32-bit
    if (static_cast<int64_t>(std::max(W, kTileOut)) * scale > (int64_t(1) << 30) ||
        static_cast<int64_t>(std::max(H, kTileOut)) * scale > (int64_t(1) << 30))
        throw std::invalid_argument("image too large (" + std::to_string(W) + " x " + std::to_string(H) + ")");
    Grid g;
    g.W = W, g.H = H, g.scale = scale, g.overlap = overlap;
    g.tiling = tiling;
    g.outW = W * scale, g.outH = H * scale;
    if (tiling == Tiling::Whole) {
        // one tile: the picture is its input and the result its output (no padding here: the Flash pipeline pads
        // its own copy); a flat window on all four sides
        g.lq_w = W, g.lq_h = H;
        g.tile_w = g.outW, g.tile_h = g.outH;
        g.Wp = W, g.Hp = H;
        g.padW = g.outW, g.padH = g.outH;
        g.tops = {0}, g.lefts = {0};
        g.stride = 0;
        return g;
    }
    if (tiling == Tiling::Fitted) {
        const int ov = fitted_min_overlap(overlap);
        // tile count first, from the ceiling: as for the grid, an overlap near 1 would mean billions of tiles
        auto count = [&](int L) -> int64_t {
            const int64_t Lo = static_cast<int64_t>(L) * scale;
            if (Lo <= kFitCeiling) return 1;
            const int64_t step = kFitCeiling / scale - (ov + scale - 1) / scale;  // >= 32 (ov <= 1024)
            return 1 + (L - kFitCeiling / scale + step - 1) / step;               // a lower bound
        };
        if (count(W) * count(H) > kMaxTiles) throw std::invalid_argument("too many tiles; lower the overlap");
        AxisPlan ax = fit_axis(W, scale, ov), ay = fit_axis(H, scale, ov);
        g.lq_w = ax.tile, g.lq_h = ay.tile;
        g.tile_w = ax.tile * scale, g.tile_h = ay.tile * scale;
        g.Wp = ax.padded, g.Hp = ay.padded;
        g.padW = g.Wp * scale, g.padH = g.Hp * scale;
        g.lefts = std::move(ax.pos), g.tops = std::move(ay.pos);
        g.stride = 1;
        for (const auto* p : {&g.lefts, &g.tops})
            for (size_t i = 1; i < p->size(); ++i) g.stride = std::max(g.stride, (*p)[i] - (*p)[i - 1]);
        return g;
    }
    const int lq = kTileOut / scale;
    g.lq_w = g.lq_h = lq;
    // as Upscaler::run: int(lq * (1 - overlap)), at least 1
    g.stride = std::max(1, static_cast<int>(lq * (1.0 - overlap)));
    // A tiny overlap can round 1 - overlap to 1: the tiles would only touch, which leaves a seam.
    if (g.stride >= lq)
        throw std::invalid_argument("overlap too small: neighbouring tiles must share at least one pixel");
    g.Wp = std::max(W, lq);
    g.Hp = std::max(H, lq);
    g.padW = g.Wp * scale, g.padH = g.Hp * scale;
    // Count the tiles (as tile_positions does) before building the positions: an overlap near 1 gives a stride of
    // 1 input pixel, which on a large image is billions of tiles.
    auto per_side = [&](int length) -> int64_t {
        if (length <= lq) return 1;
        const int64_t span = length - lq;
        const int64_t n = (span + g.stride - 1) / g.stride;  // origins 0, stride, ... below span
        return n + ((n - 1) * g.stride + lq < length ? 1 : 0);
    };
    if (per_side(g.Hp) * per_side(g.Wp) > kMaxTiles) throw std::invalid_argument("too many tiles; lower the overlap");
    g.tops = tile_positions(g.Hp, lq, g.stride);
    g.lefts = tile_positions(g.Wp, lq, g.stride);
    return g;
}

Rect Grid::input_rect(int index) const {
    const int r = index / cols(), c = index % cols();
    return Rect{lefts[c], tops[r], lq_w, lq_h};
}

Rect Grid::output_rect(int index) const {
    const int r = index / cols(), c = index % cols();
    return Rect{lefts[c] * scale, tops[r] * scale, tile_w, tile_h};
}

Rect Grid::visible_rect(int index) const {
    Rect o = output_rect(index);
    const int x1 = std::min(o.x + o.w, outW), y1 = std::min(o.y + o.h, outH);
    return Rect{o.x, o.y, std::max(0, x1 - o.x), std::max(0, y1 - o.y)};
}

unsigned Grid::border(int index) const {
    const int r = index / cols(), c = index % cols();
    unsigned b = 0;
    if (r == 0) b |= 1u;
    if (r + 1 == rows()) b |= 2u;
    if (c == 0) b |= 4u;
    if (c + 1 == cols()) b |= 8u;
    return b;
}

namespace {
uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
}  // namespace

uint64_t tile_seed(int64_t job_seed, int row, int col) {
    const uint64_t pos = (static_cast<uint64_t>(static_cast<uint32_t>(row)) << 32) | static_cast<uint32_t>(col);
    return splitmix64(splitmix64(static_cast<uint64_t>(job_seed)) ^ pos);
}

}  // namespace srup
