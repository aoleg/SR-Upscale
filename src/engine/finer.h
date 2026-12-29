// A picture worked on finer than it is wanted (srup_job_create_finer): the model gets it enlarged `shrink` times beyond the result's size, and
// what it makes of a tile is reduced to that size at once. Neither the enlarged picture nor its tiles are ever whole in memory.
//
// The enlargement is bicubic (a = -0.5) and in 8 bits, as Pillow does it, and a tile's part is the same as that of the whole. The reduction
// is Lanczos over 3 of the result's pixels to each side, of the tile alone; what that lacks at a tile's edge lies outside the blend's band.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "image_io.h"
#include "resize8.h"
#include "tile_tones.h"
#include "tiling.h"

namespace srup {

class FinerPicture {
public:
    // The result is width x height; shrink: 2 or 4.
    FinerPicture(std::shared_ptr<const RgbImage> from, int width, int height, int shrink, double overlap);

    const Grid& work() const { return work_; }  // the tiles as the model has them
    int shrink() const { return shrink_; }
    const RgbImage& from() const { return *from_; }

    // The model's input for a tile: planar [3, h, w] of work()'s, 0..1.
    void tile(int i, float* out) const;
    // The rectangle of from() that this depends on.
    Rect reads(int i) const;
    // What the model made of it (planar, -1..1, FP16 or BF16), at the result's size and in the same form. even: it gets the broad brightness
    // of its input first (tile_tones.h).
    std::unique_ptr<uint16_t[]> reduced(int i, const uint16_t* made, bool f16, bool even) const;

private:
    struct Axis {
        std::vector<resize8::Window> windows;  // empty: the same size
        int size = 0;                          // of the enlarged picture
        int at(int i) const;                   // its pixel that lies at i, which may be outside: mirrored, as far as tiles reach
    };
    void span(const Axis& a, int from, int n, int& first, int& last) const;

    std::shared_ptr<const RgbImage> from_;
    int shrink_;
    Grid work_;
    Axis x_, y_;
};

}  // namespace srup
