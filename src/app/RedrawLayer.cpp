#include "RedrawLayer.h"

#include <algorithm>
#include <utility>

namespace srup_app
{
    namespace
    {
        srup_rect Both(srup_rect const& a, srup_rect const& b)
        {
            int32_t const x0 = std::max(a.x, b.x), y0 = std::max(a.y, b.y), x1 = std::min(a.x + a.width, b.x + b.width), y1 = std::min(a.y + a.height, b.y + b.height);
            return x0 < x1 && y0 < y1 ? srup_rect{x0, y0, x1 - x0, y1 - y0} : srup_rect{};
        }
        srup_rect RectOf(PixelRect const& r) { return {r.x, r.y, r.w, r.h}; }

        // So far around a pixel lie tiles that it depends on (srup.h: srup_job_blend, srup_job_hold_colors, srup_job_hold_hints). More than it needs in
        // some jobs: a drawing is seen a little later then.
        int32_t ReachOf(EngineJob const& job)
        {
            constexpr int32_t kSeams = 4 + 20, kFlash = 31, kHints = 84;
            return kSeams + kFlash + (job.Hints() ? kHints : 0) + job.HoldReach();
        }
    }

    RedrawLayer::RedrawLayer(EngineJob const& job, std::vector<Piece> pieces)
        : m_job(job.Id()), m_scale(job.Grid().scale), m_size{uint32_t(job.Grid().output_width), uint32_t(job.Grid().output_height)}, m_pieces(std::move(pieces))
    {
        srup_grid const& g = job.Grid();
        std::vector<srup_rect> tiles;
        for (int32_t i = 0; i < g.tile_count; ++i)
        {
            srup_tile_info info{};
            info.size = sizeof(info);
            tiles.push_back(job.Api().srup_grid_tile(&g, i, 0, &info) == SRUP_OK ? info.visible : srup_rect{});
        }
        int32_t const reach = ReachOf(job);
        for (Piece const& p : m_pieces)
        {
            auto slot = std::make_shared<Slot>();
            PixelRect const at = WindowAt(p.place, m_scale);
            srup_rect const seen{at.x - reach, at.y - reach, at.w + 2 * reach, at.h + 2 * reach};
            for (size_t i = 0; i < tiles.size(); ++i)
                if (Both(tiles[i], seen).width > 0) slot->tiles.push_back(int32_t(i));
            m_slots.push_back(std::move(slot));
        }
    }

    RedrawLayer::RedrawLayer(RedrawLayer const& before, size_t piece, RedrawnCutPtr drawn)
        : m_job(before.m_job), m_scale(before.m_scale), m_size(before.m_size), m_pieces(before.m_pieces), m_slots(before.m_slots)
    {
        if (piece >= m_pieces.size()) return;
        m_pieces[piece].drawn = std::move(drawn);
        auto slot = std::make_shared<Slot>(); // the fit was of the other drawing
        slot->tiles = m_slots[piece]->tiles;
        m_slots[piece] = std::move(slot);
    }

    bool RedrawLayer::Whole() const
    {
        return std::all_of(m_pieces.begin(), m_pieces.end(), [](Piece const& p) { return p.drawn != nullptr; });
    }

    bool RedrawLayer::Ready(EngineJob const& job, size_t i) const
    {
        if (job.Id() != m_job || i >= m_pieces.size() || !m_pieces[i].drawn) return false;
        Slot& s = *m_slots[i];
        if (s.there) return true;
        if (!std::all_of(s.tiles.begin(), s.tiles.end(), [&](int32_t t) { return job.TileDone(t); })) return false;
        s.there = true; // a job never loses a tile
        return true;
    }

    srup_rect RedrawLayer::Reach(size_t i) const
    {
        PixelRect const& m = m_pieces[i].place.mask.at;
        return Both({m.x * m_scale, m.y * m_scale, m.w * m_scale, m.h * m_scale}, {0, 0, int32_t(m_size.w), int32_t(m_size.h)});
    }

    std::vector<srup_rect> RedrawLayer::ReadyWith(EngineJob const& job, int32_t tile) const
    {
        std::vector<srup_rect> out;
        for (size_t i = 0; i < m_pieces.size(); ++i)
            if (auto const& t = m_slots[i]->tiles; std::find(t.begin(), t.end(), tile) != t.end() && Ready(job, i)) out.push_back(Reach(i));
        return out;
    }

    std::vector<srup_rect> RedrawLayer::In(EngineJob const& job, srup_rect const& region) const
    {
        std::vector<srup_rect> out;
        for (size_t i = 0; i < m_pieces.size(); ++i)
            if (srup_rect const r = Both(Reach(i), region); r.width > 0 && Ready(job, i)) out.push_back(r);
        return out;
    }

    EngineError RedrawLayer::Fit(EngineJob const& job, size_t i, srup_cancel* cancel) const
    {
        Slot& s = *m_slots[i];
        std::lock_guard<std::mutex> guard(s.lock);
        if (s.made) return {};
        Piece const& p = m_pieces[i];
        PixelRect const at = WindowAt(p.place, m_scale);
        std::vector<float> normal(size_t(at.w) * at.h * 3);
        srup_blend_options o{};
        job.Api().srup_blend_options_init(&o);
        o.region = RectOf(at);
        o.mode = SRUP_BLEND_PARTIAL; // other tiles may be missing; these pixels are the final ones all the same
        o.layer = SRUP_LAYER_MODEL;
        o.format = SRUP_FORMAT_RGB_F32;
        o.pixels = normal.data();
        o.stride = size_t(at.w) * 12;
        if (EngineError const e = job.Blend(o, cancel); !e.Ok()) return e;
        if (auto const window = WindowOf(p.place, p.drawn, m_scale, normal.data(), size_t(at.w) * 3)) s.fit.push_back(FitWindow(*window, normal.data(), size_t(at.w) * 3));
        s.made = true;
        return {};
    }

    EngineError RedrawLayer::LayOnto(EngineJob const& job, srup_rect const& region, float* rgb, size_t stride, srup_cancel* cancel) const
    {
        std::vector<LayFit> fits; // (they share their pixels)
        for (size_t i = 0; i < m_pieces.size(); ++i)
        {
            if (Both(Reach(i), region).width == 0 || !Ready(job, i)) continue;
            if (EngineError const e = Fit(job, i, cancel); !e.Ok()) return e;
            fits.insert(fits.end(), m_slots[i]->fit.begin(), m_slots[i]->fit.end());
        }
        if (!fits.empty()) LayOn(rgb, stride, {region.x, region.y, region.width, region.height}, m_size, fits);
        return {};
    }
}
