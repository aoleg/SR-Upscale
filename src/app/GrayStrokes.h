// The strokes and fills of a photo that is colored from black and white, on the photo in a tone. The model is shown a stroke as a thin color, and of gray on
// a gray photo there is nothing to see. So the whole photo gets one tone, a violet, and a stroke takes the tone away and puts its own color there: gray is
// a place without any. The model colors it twice, without strokes, which is kept, and with all of them. Where the two answers differ, on the thing that a
// stroke is on, is what the stroke is for (LayInOrder in TouchMerge.h).
//   For a trial, with every look alike. Plain C++. Memory that is not there: std::bad_alloc.
#pragma once

#include <vector>

#include "TouchUp.h"

namespace srup_app
{
    // The strokes that are seen on such a photo (StrokesOnGrey), as they lie on it. Planes of place.input: a*, then b*, times how far each pixel is covered.
    struct TonedStrokes
    {
        std::vector<float> covered; // 0..1; empty: nothing can be seen of them, and the rest is empty too
        std::vector<float> colors;  // of gray strokes 0
        // The same, but only of those that were painted one after another and are all gray or all not, the first ones first: a later one counts more
        // (LayInOrder), and two of one color may have another one between them. One that was painted once more, over more than half of it, is of the turn of
        // that one: what is seen of it is its edge. Gray ones have kGrayMark in a*.
        struct Turn
        {
            bool gray = false;
            std::vector<float> planes;
        };
        std::vector<Turn> turns;
        std::vector<TouchActionPtr> list; // the strokes themselves
    };
    inline constexpr float kGrayMark = 100;
    inline constexpr size_t kMostTurns = 32; // of more the earliest are taken together, gray over colors
    TonedStrokes TonedStrokesOf(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop = {});

    // What srup_engine_paint_strokes is to be given for the photo of `n` pixels in the tone, with these on it. `shown`: the share of a color that the engine
    // lays on (srup_adapter_info::strokes_shown); the tone is there whole, and of a color of a stroke 30 %.
    std::vector<float> TonedPlanes(TonedStrokes const& strokes, size_t n, float shown);
}
