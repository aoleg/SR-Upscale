// The tile grid of an upscale (CPU only): the same tiling as the reference pipeline.
#pragma once

#include <cstdint>
#include <vector>

namespace srup {

constexpr int kTileOut = 1024;  // output tile edge (128 x 128 latent)

struct Rect {
    int x = 0, y = 0, w = 0, h = 0;
};

struct Grid {
    int W = 0, H = 0;  // input size
    int scale = 0;
    double overlap = 0;
    int lq = 0;      // input tile edge, kTileOut / scale
    int stride = 0;  // input pixels between tile origins
    int Wp = 0, Hp = 0;          // input padded (replicate) to at least one tile
    int outW = 0, outH = 0;      // W * scale, H * scale (the result)
    int padW = 0, padH = 0;      // Wp * scale, Hp * scale
    std::vector<int> tops, lefts;  // tile origins in the padded input
    int rows() const { return static_cast<int>(tops.size()); }
    int cols() const { return static_cast<int>(lefts.size()); }
    int count() const { return rows() * cols(); }

    // tile index = row * cols + col
    Rect input_rect(int index) const;
    Rect output_rect(int index) const;   // kTileOut square in output pixels (may reach into the padding)
    Rect visible_rect(int index) const;  // output_rect clipped to the result
    // border sides of a tile: bit 0 top, 1 bottom, 2 left, 3 right (the window is flat on those halves)
    unsigned border(int index) const;
};

// Throws std::invalid_argument on a bad size, scale or overlap.
Grid make_grid(int W, int H, int scale, double overlap);

// Per-tile seed from a job seed and the tile's grid position (splitmix64); reserved for per-tile noise.
uint64_t tile_seed(int64_t job_seed, int row, int col);

}  // namespace srup
