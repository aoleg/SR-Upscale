// The soft parts of one 4x result, ready to be laid on (SoftParts.h): the finished 2x tiles as a job, and the map of where they go, with their grain and
// tones. It never changes, any thread may use it, and any part of the picture gives the pixels of the whole. The preview, the file, the clipboard, the first
// pass of 16x and the command line all go through it. No WinRT, and the engine by its plain names (SoftSteps.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "SoftCard.h"
#include "SoftParts.h"
#include "SoftSteps.h"

namespace srup_app
{
    class SoftLayer
    {
    public:
        struct Of
        {
            uint64_t job = 0; // the number of the 4x result, ...
            PixelSize input;  // ... and the photo's size
            SoftJob laid;     // the 2x job that has the laid tiles and no others
            std::vector<int32_t> tiles;     // which these are, ...
            std::vector<PixelRect> tilesAt; // ... and where, in pixels of the photo
            SoftMap map;                    // not empty
            std::vector<SoftHead> flagged;  // for the record
            std::vector<uint64_t> strokes;  // the hashes of those that are in it
        };
        explicit SoftLayer(Of of);

        uint64_t JobId() const { return m_of.job; }
        PixelSize Size() const { return {m_of.input.w * 4, m_of.input.h * 4}; } // of the 4x result
        SoftMap const& Map() const { return m_of.map; }                         // for LeaveCovered (SmallFaces.h)
        std::vector<SoftHead> const& Flagged() const { return m_of.flagged; }
        std::vector<uint64_t> const& Strokes() const { return m_of.strokes; }
        std::vector<int32_t> const& Tiles() const { return m_of.tiles; }
        SoftJob const& Laid() const { return m_of.laid; }
        uint64_t MapBytes() const; // without the job

        // The pixels of the 4x result that it changes, in rectangles of at most 512 a side.
        std::vector<srup_rect> Changes(srup_rect const& region) const;
        // Where a picture with `before` has to be composed again to be as with `now`; nullptr: none. With layers of two jobs that is all of both.
        static std::vector<srup_rect> Differ(SoftLayer const* before, SoftLayer const* now);
        // Lays it onto `rgb`, that part of the 4x result, 0..1, whose rows are `stride` floats apart. Of another job (the second pass of 16x): nothing. After an error
        // some of it may be there, and the pixels are of no use.
        EngineError Apply(SoftCard& card, uint64_t job, srup_rect const& region, float* rgb, size_t stride, srup_cancel* cancel = nullptr) const;

    private:
        struct Part
        {
            int64_t place = 0; // in the grid of all of them, row by row
            srup_rect at{};
            uint64_t hash = 0; // of all that its pixels are made of but the 4x result
        };
        Of m_of;
        std::vector<Part> m_parts; // by their place
    };

    // The last step, once NextSoftTurn has nothing more to run: nullptr when nothing is soft. `before`: an earlier layer of the same 4x result, whose job is used again
    // when the same tiles are laid.
    EngineError MakeSoftLayer(SoftOf const& of, SoftTurn const& turn, SoftTiles const& tiles, SoftLayer const* before, srup_cancel* cancel,
                              std::shared_ptr<SoftLayer const>& out);
}
