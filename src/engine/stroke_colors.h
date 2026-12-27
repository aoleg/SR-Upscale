// Colors that a user asks for by strokes and filled areas, given by the model (recipe "paint-strokes", adapter.h; srup_engine_color_strokes).
// The model sees the grey photo with the strokes on it and colors all of it, each thing in the color of the stroke on it. It gets the
// hue right but not quite the color, and says nothing about what belongs to a stroke; so it is asked without the strokes too:
//   - what went the way of a stroke, from the one answer to the other, is its thing, as far as the borders of the lightness;
//   - what is missing there to the color asked for is made a smooth field and added, so folds, shine and texture stay the model's.
// A filled area is known: it needs no search. All of it is at the size of the pass and runs on the CPU; no CUDA headers.
#pragma once

#include <functional>
#include <vector>

namespace srup {

// How a wanted color is shown: this share of it. Grey, and what is nearly grey, is what a photo without a stroke looks like, so it gets a
// mark, a pattern of squares of the color `mark` and its opposite; below `mark_below` whole, from `mark_none` on none.
struct StrokeRule {
    double shown = 0.5;
    double mark_a = 14.0, mark_b = -10.0;
    int cell = 8;  // pixels of the pass
    double mark_below = 6.0, mark_none = 10.0;
};

struct StrokeWish {
    float a = 0, b = 0;            // CIELAB
    float strength = 1;            // of the result: 1 all of it
    bool filled = false;           // `shape` is all of the thing
    const float* shape = nullptr;  // w x h, 0..1: what the model is shown
    const float* kept = nullptr;   // w x h, 0..1: how much of the result stays at each place; nullptr: all
    // w x h, 0..1: all that was painted, when a thinner line is shown for it: this covers earlier strokes, and is colored where the model does not
    // follow. nullptr: the shape
    const float* painted = nullptr;
};

class StrokeColors {
public:
    // light: L* of the grey photo, w x h. A later wish lies over an earlier one, as thick as its strength; the model is shown one color at each
    // place: of an area that is not of full strength that of the earlier ones below it. All pointers stay the caller's and must
    // live as long. check: called on the calling thread now and then, here and in the functions; it may throw to end them.
    StrokeColors(const StrokeRule& rule, const float* light, int w, int h, std::vector<StrokeWish> wishes, std::function<void()> check = {});

    bool any() const { return !shown_.empty(); }  // false: nothing is left of any of them, and the layer is empty
    bool needs_plain() const;                     // whether apply() needs the answer without strokes: not for filled areas

    // The picture to show, interleaved RGB 0..1. opposite: those of unanswered() in the opposite color.
    void show(float* rgb, const std::vector<bool>* opposite = nullptr) const;

    // A stroke that asks for about what the model gives anyway changes nothing, and nothing tells its thing: it is to be asked for once more
    // in the opposite color. Empty: none is such. plain, made: a* and b* of the answers, planes of w x h.
    std::vector<bool> unanswered(const float* plain, const float* made) const;

    // layer: a* times weight, b* times weight and the weight 0..1, planes of w x h. other: the answer to show(.., opposite).
    void apply(const float* plain, const float* made, const float* other, const std::vector<bool>* opposite, float* layer) const;

private:
    struct Shown {
        int wish = 0;
        std::vector<float> shape;    // what later ones leave of it; of an area what is shown, a little inside
        std::vector<float> area;     // filled: all that later ones leave of it
        std::vector<float> painted;  // what later ones leave of StrokeWish::painted; empty: the shape
    };
    void check() const {
        if (check_) check_();
    }
    StrokeRule rule_;
    const float* light_;
    int w_, h_;
    std::vector<StrokeWish> wishes_;
    std::vector<Shown> shown_;
    std::function<void()> check_;
};

// The strongest color of this hue, up to (a, b), that sRGB can show at the lightness L*.
void possible_color(float light, float a, float b, float& pa, float& pb);

// CIELAB of whole pictures, on all processors. rgb: interleaved, 0..1. planes: red, green and blue one after the other, held to 0..1; ab: a*, b*.
void lightness_of(const float* rgb, int w, int h, float* light);
void colors_of(const float* planes, int w, int h, float* ab);

}  // namespace srup
