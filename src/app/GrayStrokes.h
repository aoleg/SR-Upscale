// Gray strokes and fills on a photo that is colored from black and white. The model is shown a stroke as a thin color, and of gray on a gray photo there is
// nothing to see. So for them the whole photo gets one tone, a violet, and a stroke takes the tone away. A signal, for all looks the same one
// (Adapters::GrayHelper), colors it twice, without strokes, which is kept, and with all gray ones. Where the two answers differ, on the thing that a stroke
// is on, is what the stroke is for: that loses its color (LayInOrder in TouchMerge.h). Those of a color lie on the photo as it is, as ever.
//   For a trial. Plain C++. Memory that is not there: std::bad_alloc.
#pragma once

#include <vector>

#include "TouchUp.h"

namespace srup_app
{
    // The strokes that are seen on such a photo (StrokesOnGrey), as they lie on it. Planes of place.input: a*, then b*, times how far each pixel is covered.
    struct SeenStrokes
    {
        std::vector<float> colors; // as PaintedColors gives them: under gray ones 0. Empty: no color can be seen
        std::vector<float> gray;   // how far gray ones cover each pixel, 0..1. Empty: none can be seen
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
        bool Any() const { return !colors.empty() || !gray.empty(); }
    };
    inline constexpr float kGrayMark = 100;
    inline constexpr size_t kMostTurns = 32; // of more the earliest are taken together, gray over colors
    SeenStrokes SeenStrokesOf(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop = {});

    // What srup_engine_paint_strokes is to be given for the photo of `n` pixels in the tone, without it where gray strokes cover it (SeenStrokes::gray, or
    // none). `shown`: the share of a color that the engine lays on (srup_adapter_info::strokes_shown); the tone is there whole.
    std::vector<float> TonedPlanes(std::vector<float> const& gray, size_t n, float shown);
}
