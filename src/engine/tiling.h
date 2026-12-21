// The tile grid of an upscale (CPU only): the reference pipeline's 1024 grid, or tiles fitted to the picture.
#pragma once

#include <cstdint>
#include <vector>

namespace srup {

constexpr int kTileOut = 1024;  // output tile edge of the 1024 grid (128 x 128 latent)
// Fitted tiles: sides from kFitFloor to kFitCeiling output pixels in steps of kFitStep. The floor is where the 4B
// model's overall tone stays within one level of its 1024 tile (assessment MT1b); 1152 is the measured ceiling.
constexpr int kFitFloor = 896;
constexpr int kFitCeiling = 1152;
constexpr int kFitStep = 32;  // even latent token sides, the VAE's rule
constexpr int kMaxTileOut = kFitCeiling;  // the largest tile side of any plan (buffers are sized for it)

struct Rect {
    int x = 0, y = 0, w = 0, h = 0;
};

// Whole: one tile, the whole picture (Flash only, flash_pipeline.h): the engine takes it for a fitted job when the
// picture fits the card (api_memory.h), or when it is asked for.
enum class Tiling { Fitted = 0, Grid1024 = 1, Whole = 2 };  // srup_tiling

struct Grid {
    Tiling tiling = Tiling::Grid1024;  // the plan this grid was made with
    int tile_w = kTileOut, tile_h = kTileOut;  // output tile size
    int lq_w = 0, lq_h = 0;  // input tile size, tile_w / scale x tile_h / scale
    int W = 0, H = 0;  // input size
    int scale = 0;
    double overlap = 0;
    int stride = 0;  // input pixels between tile origins (fitted: the largest step of either axis)
    int Wp = 0, Hp = 0;          // input padded (replicate) to at least one tile
    int outW = 0, outH = 0;      // W * scale, H * scale (the result)
    int padW = 0, padH = 0;      // Wp * scale, Hp * scale
    std::vector<int> tops, lefts;  // tile origins in the padded input
    int rows() const { return static_cast<int>(tops.size()); }
    int cols() const { return static_cast<int>(lefts.size()); }
    int count() const { return rows() * cols(); }
    size_t tile_pixels() const { return static_cast<size_t>(tile_w) * tile_h; }

    // tile index = row * cols + col
    Rect input_rect(int index) const;
    Rect output_rect(int index) const;   // tile_w x tile_h in output pixels (may reach into the padding)
    Rect visible_rect(int index) const;  // output_rect clipped to the result
    // border sides of a tile: bit 0 top, 1 bottom, 2 left, 3 right (the window is flat on those halves)
    unsigned border(int index) const;
};

// One axis of a fitted plan: tile origins in input pixels, the tile length in input pixels and the padded input
// length. L: input length; min_overlap: output pixels. The fewest tiles of a side from floor to ceiling (multiples of
// kFitStep) whose neighbours overlap by at least min_overlap, the smallest such side, origins spread evenly (rounded
// half up) with the last tile flush with the end; a length that fits one tile is padded up to max(floor, the length
// rounded up to kFitStep).
struct AxisPlan {
    std::vector<int> pos;
    int tile = 0;    // input pixels
    int padded = 0;  // input pixels
};
AxisPlan fit_axis(int L, int scale, int min_overlap, int floor = kFitFloor, int ceiling = kFitCeiling);
// The minimum overlap of fitted tiles in output pixels for an overlap setting: overlap * 1024, rounded.
int fitted_min_overlap(double overlap);

// Throws std::invalid_argument on a bad size, scale or overlap.
Grid make_grid(int W, int H, int scale, double overlap, Tiling tiling = Tiling::Grid1024);
// The plan's name in the record: "fitted-896-1152", "grid1024" or "whole".
const char* tiling_name(const Grid& g);

// Per-tile seed from a job seed and the tile's grid position (splitmix64); reserved for per-tile noise.
uint64_t tile_seed(int64_t job_seed, int row, int col);

}  // namespace srup
