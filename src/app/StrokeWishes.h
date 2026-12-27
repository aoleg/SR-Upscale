// Brush, Fill and Eraser as questions to the model (srup_engine_color_strokes): "this thing in this color". And its answer as the layer that is
// shown and upscaled instead of the strokes themselves. Which signal, and when it runs: MainWindow.TouchUp.cpp (StrokePass). Plain C++. Memory
// that is not there: std::bad_alloc.
#pragma once

#include <memory>
#include <vector>

#include "ImageOps.h" // AdapterFields
#include "TouchUp.h"

namespace srup_app
{
    // What is asked for, the oldest first, in the pixels of the pass.
    struct StrokeWishes
    {
        struct One
        {
            float a = 0, b = 0;       // CIELAB
            float strength = 1;       // of the result, 0..1
            bool filled = false;      // `shape` is all of the thing: a Fill's
            std::vector<float> shape; // w x h, 0..1: what the model is shown; of a stroke a line that is as wide as those it knows
            std::vector<float> painted; // all that was painted, where that is not `shape`; empty: it is
            std::vector<float> kept;  // how much of the result the Eraser has left at each place; empty: all
        };
        int32_t w = 0, h = 0;
        std::vector<One> wishes;
    };
    // `place`: how the picture of the pass lies on the photo; its `input` is that picture's size. Strokes of one color that touch each other are one
    // wish. A stroke that the Eraser has taken away all but whole is none. Never more than 32: then the most similar ones become one.
    StrokeWishes WishesOf(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop = {});

    // The fingerprint of what is asked for: 0 when no color is. Dodge and Burn have no part in it.
    uint64_t WishKey(std::vector<TouchActionPtr> const& actions);

    // Whether an answer is for the part of the photo that `place` shows.
    bool ShowsPlace(AdapterFields const& answer, TouchPlace const& place);

    // The strokes of a photo as the viewer and its job have them, while the user goes on drawing. Of one thread.
    class StrokeLayers
    {
    public:
        struct Drawn
        {
            TouchDrawn strokes; // as they were drawn: colors laid on flat
            TouchDrawn result;  // what is seen of them: with the model's colors
        };
        // `answer`: what the model gave for these very actions (its planes are a* and b*, each times the weight, and the weight), or nullptr while it is still
        // to come: then the answer to the most of these actions that is known, with those after them laid on flat. One for another part of the photo
        // counts as none. `asked`: false when no model is asked at all; then both are the strokes.
        Drawn Set(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, bool asked, std::shared_ptr<AdapterFields const> const& answer,
                  StopAsked const& stop = {});
        void Clear() { *this = StrokeLayers(); }

    private:
        struct Known // an answer, and what it was for
        {
            std::vector<TouchActionPtr> actions;
            TouchDrawn strokes; // for their Dodge and Burn
            std::shared_ptr<AdapterFields const> answer;
        };
        TouchDrawn const& Colored(Known const& of);
        TouchLayers m_strokes, m_since;
        std::vector<Known> m_known; // the newest last
        Known m_of;                 // the one that m_colored is made of
        TouchDrawn m_colored;       // that answer in the job's pixels
    };
}
