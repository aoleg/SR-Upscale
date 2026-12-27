// What has been redrawn of one job's result (Redraw.h), as those see it that read its pixels through Compose.h: the viewer, the file, the clipboard,
// the second pass of 16x. They get it with the operations (PostOptions::redrawn), so that all of a picture has the same. It never changes: another
// stroke or one more drawing makes another one. Any thread.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "Engine.h"
#include "LayBack.h"
#include "Redraw.h"

namespace srup_app
{
    class RedrawLayer
    {
    public:
        struct Piece
        {
            RedrawPlace place;
            RedrawnCutPtr drawn; // nullptr: not there yet
        };
        // Of this job and no other: broad tones are taken from its tiles.
        RedrawLayer(EngineJob const& job, std::vector<Piece> pieces);
        // The same with one more drawing.
        RedrawLayer(RedrawLayer const& before, size_t piece, RedrawnCutPtr drawn);

        std::vector<Piece> const& Pieces() const { return m_pieces; }
        bool Whole() const; // every drawing is there
        // Whether it can be seen: its drawing is there, and each tile that the upscale under its whole window depends on. Before that the upscale is shown.
        bool Ready(EngineJob const& job, size_t piece) const;
        // The pixels of the result that a piece may change; and those of the pieces that this tile, now that it is there, was the last one for.
        srup_rect Reach(size_t piece) const;
        std::vector<srup_rect> ReadyWith(EngineJob const& job, int32_t tile) const;
        // Where it changes anything in a part of the result now, a rectangle for each piece.
        std::vector<srup_rect> In(EngineJob const& job, srup_rect const& region) const;
        // Lays what is ready onto `rgb`, that part of the upscale, whose rows are `stride` floats apart. Any part gives the pixels of the whole.
        EngineError LayOnto(EngineJob const& job, srup_rect const& region, float* rgb, size_t stride, srup_cancel* cancel = nullptr) const;

    private:
        struct Slot // what is worked out of a piece, by the first who needs it
        {
            std::vector<int32_t> tiles; // those it waits for
            std::atomic<bool> there{false};
            std::mutex lock;
            bool made = false;
            std::vector<LayFit> fit; // none: a drawing that is not used
        };
        EngineError Fit(EngineJob const& job, size_t piece, srup_cancel* cancel) const;
        uint64_t m_job = 0;
        int32_t m_scale = 1;
        PixelSize m_size; // of the result
        std::vector<Piece> m_pieces;
        std::vector<std::shared_ptr<Slot>> m_slots; // one for each; with one more drawing the others keep theirs
    };
}
