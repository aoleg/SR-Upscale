#include "tiling.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "upscaler.h"

namespace srup {

namespace {
constexpr int64_t kMaxTiles = 1000000;  // far more than any image needs (20000 x 20000 pixels at x4 and overlap 0.25 is about 11000)
}

Grid make_grid(int W, int H, int scale, double overlap) {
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
    g.lq = kTileOut / scale;
    // as Upscaler::run: int(lq * (1 - overlap)), at least 1
    g.stride = std::max(1, static_cast<int>(g.lq * (1.0 - overlap)));
    // A tiny overlap can round 1 - overlap to 1: the tiles would only touch, which leaves a seam.
    if (g.stride >= g.lq)
        throw std::invalid_argument("overlap too small: neighbouring tiles must share at least one pixel");
    g.Wp = std::max(W, g.lq);
    g.Hp = std::max(H, g.lq);
    g.outW = W * scale, g.outH = H * scale;
    g.padW = g.Wp * scale, g.padH = g.Hp * scale;
    // Count the tiles (as tile_positions does) before building the positions: an overlap near 1 gives a stride of
    // 1 input pixel, which on a large image is billions of tiles.
    auto per_side = [&](int length) -> int64_t {
        if (length <= g.lq) return 1;
        const int64_t span = length - g.lq;
        const int64_t n = (span + g.stride - 1) / g.stride;  // origins 0, stride, ... below span
        return n + ((n - 1) * g.stride + g.lq < length ? 1 : 0);
    };
    if (per_side(g.Hp) * per_side(g.Wp) > kMaxTiles) throw std::invalid_argument("too many tiles; lower the overlap");
    g.tops = tile_positions(g.Hp, g.lq, g.stride);
    g.lefts = tile_positions(g.Wp, g.lq, g.stride);
    return g;
}

Grid make_grid_whole(int W, int H, int scale) {
    if (scale != 1 && scale != 2 && scale != 4) throw std::invalid_argument("scale must be 1, 2 or 4");
    if (W < 1 || H < 1) throw std::invalid_argument("image size must be at least 1 x 1");
    if (static_cast<int64_t>(W) * scale > kWholeMaxSide || static_cast<int64_t>(H) * scale > kWholeMaxSide)
        throw std::invalid_argument("image too large for one pass (" + std::to_string(W) + " x " + std::to_string(H) +
                                    " at x" + std::to_string(scale) + "; at most " + std::to_string(kWholeMaxSide) +
                                    " output pixels per side)");
    Grid g;
    g.whole = true;
    g.W = W, g.H = H, g.scale = scale;
    g.Wp = W, g.Hp = H;
    g.outW = W * scale, g.outH = H * scale;
    g.padW = g.outW, g.padH = g.outH;
    g.tops = {0};
    g.lefts = {0};
    return g;
}

Rect Grid::input_rect(int index) const {
    if (whole) return Rect{0, 0, W, H};
    const int r = index / cols(), c = index % cols();
    return Rect{lefts[c], tops[r], lq, lq};
}

Rect Grid::output_rect(int index) const {
    if (whole) return Rect{0, 0, outW, outH};
    const int r = index / cols(), c = index % cols();
    return Rect{lefts[c] * scale, tops[r] * scale, kTileOut, kTileOut};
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
