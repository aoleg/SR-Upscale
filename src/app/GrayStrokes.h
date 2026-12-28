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
    // The strokes that are seen on such a photo (StrokesOnGrey), as they lie on it. Planes of place.input.
    struct TonedStrokes
    {
        std::vector<float> covered; // how far each pixel is covered, 0..1; empty: nothing can be seen of them, and the rest is empty too
        std::vector<float> colors;  // a*, then b*: the color there times how far it covers; of gray strokes 0
        std::vector<float> gray;    // the same, with kGrayMark in a* where a gray stroke is, and nothing of the others; empty: there is none
        std::vector<float> turn;    // which stroke is seen, times how far it covers: a later one has a higher number. Strokes one after another count as one
                                    // as long as all are gray or none is. Empty unless there are both
        std::vector<TouchActionPtr> list; // the strokes themselves
    };
    inline constexpr float kGrayMark = 100;
    TonedStrokes TonedStrokesOf(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop = {});

    // What srup_engine_paint_strokes is to be given for the photo of `n` pixels in the tone, with these on it. `shown`: the share of a color that the engine
    // lays on (srup_adapter_info::strokes_shown); the tone is there whole, and of a color of a stroke 30 %.
    std::vector<float> TonedPlanes(TonedStrokes const& strokes, size_t n, float shown);
    // The turn of each piece (TonedStrokes::turn): of the strokes in it the last one of which a tenth of it is seen. `grays`: whether it is a gray one.
    std::vector<int32_t> TurnsOf(TonedStrokes const& strokes, std::vector<std::vector<uint8_t>> const& pieces, std::vector<bool> const& grays);
}
