#include "tiling.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "upscaler.h"

namespace srup {

Grid make_grid(int W, int H, int scale, double overlap) {
    if (scale != 1 && scale != 2 && scale != 4) throw std::invalid_argument("scale must be 1, 2 or 4");
    if (!(overlap >= 0.0 && overlap < 1.0)) throw std::invalid_argument("overlap must lie in [0, 1)");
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
    g.Wp = std::max(W, g.lq);
    g.Hp = std::max(H, g.lq);
    g.outW = W * scale, g.outH = H * scale;
    g.padW = g.Wp * scale, g.padH = g.Hp * scale;
    g.tops = tile_positions(g.Hp, g.lq, g.stride);
    g.lefts = tile_positions(g.Wp, g.lq, g.stride);
    return g;
}

Rect Grid::input_rect(int index) const {
    const int r = index / cols(), c = index % cols();
    return Rect{lefts[c], tops[r], lq, lq};
}

Rect Grid::output_rect(int index) const {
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
