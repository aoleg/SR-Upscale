// Which strokes each picture in the viewer has in its pixels, and which it is to show. Plain C++; the calls that change it, and Paint while none
// of these runs, on any threads.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "TouchLive.h"

namespace srup_app
{
    // The pictures in the viewer, the lowest first (ViewRenderer): the photo, what the "after" side shows where no tile is there, and the tiles.
    enum class ViewLayer : uint8_t
    {
        Before,
        StandIn,
        After,
    };

    class TouchShow
    {
    public:
        // What changes on screen, on the photo; w = 0: nothing. Of each picture the pixels that touch it (PixelsAt) are to be painted anew, no others.
        // Not for the pixels that the caller itself brings (AfterIs, AfterGot, StandInIs).
        using Changed = SourceRect;

        // Another photo, or none: nothing is drawn on it, no picture has anything.
        void Clear();
        // The part of the photo in the viewer. What was drawn at another place stays right: everything here is kept on the photo.
        Changed Place(SourceRect const& shown, PixelSize photo);
        // Show hints: whether the "before" side has all the strokes, or only those on top: the one under way, and a finished one until Now has it.
        Changed Hints(bool onBefore);
        bool HintsOnBefore() const { return m_onBefore; }

        // The touch-up as it is now, drawn exactly. It has the finished strokes up to the number `strokes` (StrokeEnds); later ones stay on top.
        // `hints`: what the "before" side shows of it, when that is something else: the strokes themselves, not what the model has made of them.
        Changed Now(TouchDrawn drawn, uint64_t strokes) { return Now(drawn, drawn, strokes); }
        Changed Now(TouchDrawn drawn, TouchDrawn hints, uint64_t strokes);
        // The stroke under way: all of it as it is now, at a place of its own; `changed` in pixels of that place, w = 0: all of it. (Not what
        // Extend gives for a point that it leaves out: nothing has changed then, and there is nothing to call.)
        Changed Stroke(TouchDrawn drawn, TouchTool tool, PixelRect const& changed);
        uint64_t StrokeEnds();   // it stays on top until Now has it: its number, one more for each. Without a stroke: the last number
        Changed StrokeDropped();
        uint64_t LastStroke() const { return m_strokes; }

        // What the pixels of "after" were made with. All of them:
        void AfterIs(TouchDrawn drawn, PixelSize level0);
        // These parts of level 0, whatever they had before; after AfterIs, which gives its size:
        void AfterGot(std::vector<PixelRect> const& parts, TouchDrawn const& drawn);
        void StandInIs(TouchDrawn drawn); // empty, but for the result of a first pass
        // Whether some part of "after" has not what is to be shown: false once all tiles that a stroke changes are there. True while anything is on
        // top of the exact layers, and for less than a byte would show; else false in any case after AfterIs with the state of Now.
        bool AfterDiffers() const;

        // `r` of a level that lies as `at` says, from its own pixels there, `from`, into `to`: both begin with the first pixel of `r`. false: its own
        // pixels are right as they are, or there is no memory; `to` is of no use then. `under`: gives the photo without strokes at pixels of `at`,
        // for places where a hint is taken away, asked for some rows at a time; may be empty.
        using UnderAt = std::function<bool(TouchPlace const& at, PixelRect const& r, std::vector<uint8_t>& bgra)>;
        bool Paint(ViewLayer layer, TouchPlace const& at, PixelRect const& r, Pixels from, uint8_t* to, size_t stride, UnderAt const& under) const;

    private:
        struct Finished
        {
            TouchDrawn drawn;
            TouchTool tool;
            uint64_t number;
        };
        struct Part
        {
            PixelRect at; // of level 0 of "after"
            TouchDrawn drawn;
        };
        struct Cell;
        struct Here;
        std::vector<Cell> Cells(TouchPlace const& at, PixelRect const& r) const;
        static void SampleCells(std::vector<Cell> const& cells, TouchPlace const& at, PixelRect const& r, TouchSample& out);
        Here At(ViewLayer layer, TouchPlace const& at, PixelRect const& r) const;
        SourceRect m_shown;
        PixelSize m_photo;
        TouchDrawn m_now, m_hints, m_standIn, m_after;
        std::vector<Finished> m_finished; // not in m_now yet
        std::vector<Part> m_parts;        // later ones count before earlier ones, all of them before m_after
        PixelSize m_afterSize;
        TouchDrawn m_stroke;
        TouchTool m_tool = TouchTool::Brush;
        bool m_drawing = false, m_onBefore = true;
        uint64_t m_strokes = 0;
    };
}
