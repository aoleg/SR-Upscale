#include "TouchShow.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace srup_app
{
    // A piece of a picture that was made with one state of the layers, in pixels of the level that is drawn: x0 <= x < x1, y0 <= y < y1.
    struct TouchShow::Cell
    {
        TouchDrawn const* made = nullptr;
        double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        bool Empty() const { return !(x0 < x1) || !(y0 < y1); }
        PixelRect Pixels() const // that it touches
        {
            int32_t const x = static_cast<int32_t>(std::floor(x0)), y = static_cast<int32_t>(std::floor(y0));
            return {x, y, static_cast<int32_t>(std::ceil(x1)) - x, static_cast<int32_t>(std::ceil(y1)) - y};
        }
    };

    namespace
    {
        using Block = TouchDrawn::Block;

        void Join(SourceRect& all, SourceRect const& r)
        {
            if (r.w <= 0 || r.h <= 0) return;
            if (all.w <= 0 || all.h <= 0)
            {
                all = r;
                return;
            }
            double const x = std::min(all.x, r.x), y = std::min(all.y, r.y);
            all = {x, y, std::max(all.x + all.w, r.x + r.w) - x, std::max(all.y + all.h, r.y + r.h) - y};
        }

        // Where a picture changes when these pixels of the layers do: one farther, because a finer one goes over smoothly from pixel to pixel.
        SourceRect Reach(TouchPlace const& at, PixelRect const& r)
        {
            if (r.w <= 0 || r.h <= 0) return {};
            int32_t const x0 = std::max(r.x - 1, 0), x1 = std::min(r.x + r.w + 1, static_cast<int32_t>(at.input.w));
            int32_t const y0 = std::max(r.y - 1, 0), y1 = std::min(r.y + r.h + 1, static_cast<int32_t>(at.input.h));
            return PhotoRect(at, {x0, y0, x1 - x0, y1 - y0});
        }
        SourceRect AreaOf(TouchDrawn const& d)
        {
            SourceRect all;
            for (Block const& b : d.Blocks()) Join(all, Reach(d.Place(), b.at));
            return all;
        }

        // The blocks of two states at the same place that are not the same ones: fn(block of a, block of b), nullptr for one that is not there.
        // The states of one TouchLayers share what has not changed from one to the next; in the others the values may still be equal. fn gives
        // false to stop.
        template <typename F>
        void Apart(TouchDrawn const& a, TouchDrawn const& b, PixelRect const& in, F const& fn)
        {
            std::vector<Block> const x = a.Blocks(in), y = b.Blocks(in); // both from the top down, and from left to right
            auto const before = [](Block const& p, Block const& q) { return p.at.y != q.at.y ? p.at.y < q.at.y : p.at.x < q.at.x; };
            for (size_t i = 0, j = 0; i < x.size() || j < y.size();)
            {
                Block const* p = i < x.size() ? &x[i] : nullptr;
                Block const* q = j < y.size() ? &y[j] : nullptr;
                if (p && q && before(*p, *q)) q = nullptr;
                if (p && q && before(*q, *p)) p = nullptr;
                i += p != nullptr, j += q != nullptr;
                if (p && q && p->color == q->color && p->light == q->light) continue;
                if (!fn(p, q)) return;
            }
        }
        PixelRect All(TouchPlace const& at) { return {0, 0, static_cast<int32_t>(at.input.w), static_cast<int32_t>(at.input.h)}; }

        SourceRect AreaBetween(TouchDrawn const& a, TouchDrawn const& b)
        {
            SourceRect all;
            if (a.Place() == b.Place())
            {
                Apart(a, b, All(a.Place()), [&](Block const* p, Block const* q) {
                    Join(all, Reach(a.Place(), (p ? p : q)->at));
                    return true;
                });
                return all;
            }
            all = AreaOf(a);
            Join(all, AreaOf(b));
            return all;
        }

        // Whether anything may be there at these pixels of a picture.
        bool Touches(TouchDrawn const& d, TouchPlace const& at, PixelRect const& r) { return !d.Blocks(PixelsOf(at, r, d.Place())).empty(); }

        // Whether both have the same blocks at these pixels of a picture. false does not say that anything differs.
        bool SameBlocks(TouchDrawn const& a, TouchDrawn const& b, TouchPlace const& at, PixelRect const& r)
        {
            if (!(a.Place() == b.Place())) return !Touches(a, at, r) && !Touches(b, at, r);
            bool same = true;
            Apart(a, b, PixelsOf(at, r, a.Place()), [&](Block const*, Block const*) { return same = false; });
            return same;
        }

        // Whether a layer (`each` values for a pixel, nullptr: all 0) is another one in `r`, both in pixels of the layers.
        bool Differs(float const* a, float const* b, int32_t each, PixelRect const& block, PixelRect const& r)
        {
            if (a == b) return false;
            int32_t const x0 = std::max(block.x, r.x), x1 = std::min(block.x + block.w, r.x + r.w);
            int32_t const y0 = std::max(block.y, r.y), y1 = std::min(block.y + block.h, r.y + r.h);
            if (x0 >= x1) return false;
            size_t const n = static_cast<size_t>(x1 - x0) * each;
            for (int32_t y = y0; y < y1; ++y)
            {
                size_t const first = (static_cast<size_t>(y - block.y) * block.w + (x0 - block.x)) * each;
                if (a && b && std::memcmp(a + first, b + first, n * sizeof(float)) == 0) continue; // (much faster, and it is nearly always so)
                for (size_t i = first; i < first + n; ++i)
                    if ((a ? a[i] : 0) != (b ? b[i] : 0)) return true;
            }
            return false;
        }
        // The same of all there is at these pixels of a picture. States at two places are taken to differ where one has anything.
        bool Differs(TouchDrawn const& a, TouchDrawn const& b, TouchPlace const& at, PixelRect const& r)
        {
            if (!(a.Place() == b.Place())) return !SameBlocks(a, b, at, r);
            PixelRect const in = PixelsOf(at, r, a.Place());
            bool differs = false;
            Apart(a, b, in, [&](Block const* p, Block const* q) {
                differs = Differs(p ? p->color : nullptr, q ? q->color : nullptr, 3, (p ? p : q)->at, in) ||
                          Differs(p ? p->light : nullptr, q ? q->light : nullptr, 1, (p ? p : q)->at, in);
                return !differs;
            });
            return differs;
        }

        // Of two samples of the same pixels. A layer that is not there is 0 everywhere.
        bool Same(std::vector<float> const& a, std::vector<float> const& b)
        {
            auto const none = [](std::vector<float> const& v) { return std::all_of(v.begin(), v.end(), [](float x) { return x == 0; }); };
            return a.empty() ? none(b) : b.empty() ? none(a) : a == b;
        }

        // Pixels of a level for one of level 0. Each level halves the one before and rounds up (BuildPyramid): the last pixel may have less in it.
        double Halved(uint32_t level0, uint32_t level)
        {
            for (uint64_t by = 1; by < 2 * uint64_t{level0}; by *= 2)
                if ((level0 + by - 1) / by == level) return 1.0 / by;
            return static_cast<double>(level) / level0;
        }
    }

    // `at`: level 0 or a smaller one of "after".
    std::vector<TouchShow::Cell> TouchShow::Cells(TouchPlace const& at, PixelRect const& r) const
    {
        double const x0 = r.x, y0 = r.y, x1 = x0 + r.w, y1 = y0 + r.h;
        std::vector<Cell> cells{{&m_after, x0, y0, x1, y1}};
        if (!m_afterSize.w || !m_afterSize.h) return cells;
        double const sx = Halved(m_afterSize.w, at.input.w), sy = Halved(m_afterSize.h, at.input.h);
        int32_t const w = static_cast<int32_t>(m_afterSize.w), h = static_cast<int32_t>(m_afterSize.h);
        std::vector<Cell> left;
        for (Part const& p : m_parts)
        {
            Cell c{&p.drawn, std::max(p.at.x * sx, x0), std::max(p.at.y * sy, y0), x1, y1};
            if (p.at.x + p.at.w < w) c.x1 = std::min((p.at.x + p.at.w) * sx, x1); // (at the end of the picture: all of the last pixel)
            if (p.at.y + p.at.h < h) c.y1 = std::min((p.at.y + p.at.h) * sy, y1);
            if (c.Empty()) continue;
            left.clear();
            for (Cell const& o : cells) // what is left of the others: above, below, and beside it
            {
                double const top = std::clamp(c.y0, o.y0, o.y1), bottom = std::clamp(c.y1, o.y0, o.y1);
                for (Cell const& piece : {Cell{o.made, o.x0, o.y0, o.x1, top}, Cell{o.made, o.x0, bottom, o.x1, o.y1},
                                          Cell{o.made, o.x0, top, std::min(c.x0, o.x1), bottom}, Cell{o.made, std::max(c.x1, o.x0), top, o.x1, bottom}})
                    if (!piece.Empty()) left.push_back(piece);
            }
            left.push_back(c);
            cells.swap(left);
        }
        return cells;
    }

    // The layers in `r` of a picture made of such pieces. A pixel with a line between two in it has the mean by area: so it came to be, too, as a
    // pixel of a smaller level.
    void TouchShow::SampleCells(std::vector<Cell> const& cells, TouchPlace const& at, PixelRect const& r, TouchSample& out)
    {
        if (cells.size() == 1)
        {
            SampleTouch(*cells[0].made, at, r, out);
            return;
        }
        size_t const n = static_cast<size_t>(r.w) * r.h;
        out = {r.w, r.h, {}, {}};
        std::vector<float> covered(n); // the share of each pixel that has been counted
        TouchSample s;
        for (Cell const& c : cells)
        {
            PixelRect const q = c.Pixels();
            SampleTouch(*c.made, at, q, s);
            if (!s.color.empty()) out.color.resize(n * 3);
            if (!s.light.empty()) out.light.resize(n);
            for (int32_t y = 0; y < q.h; ++y)
            {
                double const down = std::min(c.y1, q.y + y + 1.0) - std::max(c.y0, static_cast<double>(q.y) + y);
                for (int32_t x = 0; x < q.w; ++x)
                {
                    double const across = std::min(c.x1, q.x + x + 1.0) - std::max(c.x0, static_cast<double>(q.x) + x);
                    size_t const i = static_cast<size_t>(q.y + y - r.y) * r.w + (q.x + x - r.x), j = static_cast<size_t>(y) * q.w + x;
                    float const share = static_cast<float>(across * down), f = share / (covered[i] += share);
                    // (so that equal ones stay as they are, to the last bit)
                    auto const mix = [f](float& to, float v) { to += f * (v - to); };
                    if (!out.color.empty())
                        for (int k = 0; k < 3; ++k) mix(out.color[3 * i + k], s.color.empty() ? 0 : s.color[3 * j + k]);
                    if (!out.light.empty()) mix(out.light[i], s.light.empty() ? 0 : s.light[j]);
                }
            }
        }
    }

    void TouchShow::Clear()
    {
        TouchShow next;
        next.m_onBefore = m_onBefore;
        next.m_strokes = m_strokes; // (an answer about the photo before must not take a stroke of this one for its own)
        *this = std::move(next);
    }

    TouchShow::Changed TouchShow::Place(SourceRect const& shown, PixelSize photo)
    {
        if (shown.x == m_shown.x && shown.y == m_shown.y && shown.w == m_shown.w && shown.h == m_shown.h && photo == m_photo) return {};
        m_shown = shown, m_photo = photo;
        auto const none = [](auto const& of) { return std::all_of(of.begin(), of.end(), [](auto const& one) { return one.drawn.Blocks().empty(); }); };
        for (TouchDrawn const* d : {&m_now, &m_hints, &m_stroke, &m_standIn, &m_after})
            if (!d->Blocks().empty()) return shown;
        return none(m_finished) && none(m_parts) ? Changed{} : shown;
    }

    TouchShow::Changed TouchShow::Hints(bool onBefore)
    {
        if (std::exchange(m_onBefore, onBefore) == onBefore) return {};
        return AreaOf(m_hints);
    }

    TouchShow::Changed TouchShow::Now(TouchDrawn drawn, TouchDrawn hints, uint64_t strokes)
    {
        Changed changed = AreaBetween(m_now, drawn);
        if (m_onBefore) Join(changed, AreaBetween(m_hints, hints));
        auto const has = [&](Finished const& f) { return f.number <= strokes; };
        for (Finished const& f : m_finished)
            if (has(f)) Join(changed, AreaOf(f.drawn));
        std::erase_if(m_finished, has);
        m_now = std::move(drawn), m_hints = std::move(hints);
        return changed;
    }

    TouchShow::Changed TouchShow::Stroke(TouchDrawn drawn, TouchTool tool, PixelRect const& changed)
    {
        // At another place (the view has moved) all of it is another, and what was drawn at the old one goes.
        bool const part = changed.w > 0 && changed.h > 0 && (m_stroke.Place() == drawn.Place() || m_stroke.Blocks().empty());
        Changed all = part ? Reach(drawn.Place(), changed) : AreaOf(m_stroke);
        if (!part) Join(all, AreaOf(drawn));
        m_stroke = std::move(drawn);
        m_tool = tool;
        m_drawing = true;
        return all;
    }

    uint64_t TouchShow::StrokeEnds()
    {
        if (!m_drawing) return m_strokes;
        TouchDrawn none;
        m_finished.push_back({m_stroke, m_tool, m_strokes + 1}); // (nothing below fails)
        m_stroke = std::move(none);
        m_drawing = false;
        return ++m_strokes;
    }

    TouchShow::Changed TouchShow::StrokeDropped()
    {
        Changed const changed = AreaOf(m_stroke);
        m_stroke = TouchDrawn();
        m_drawing = false;
        return changed;
    }

    void TouchShow::AfterIs(TouchDrawn drawn, PixelSize level0)
    {
        m_after = std::move(drawn);
        m_afterSize = level0;
        m_parts.clear();
    }

    void TouchShow::AfterGot(std::vector<PixelRect> const& parts, TouchDrawn const& drawn)
    {
        m_parts.reserve(m_parts.size() + parts.size()); // (nothing below fails)
        for (PixelRect const& p : parts)
        {
            if (p.w <= 0 || p.h <= 0) continue;
            std::erase_if(m_parts, [&](Part const& o) { // those that lie in it
                return o.at.x >= p.x && o.at.y >= p.y && o.at.x + o.at.w <= p.x + p.w && o.at.y + o.at.h <= p.y + p.h;
            });
            m_parts.push_back({p, drawn});
        }
    }

    void TouchShow::StandInIs(TouchDrawn drawn) { m_standIn = std::move(drawn); }

    bool TouchShow::AfterDiffers() const
    {
        if (!m_afterSize.w || !m_afterSize.h) return false;
        if (!m_stroke.Blocks().empty()) return true;
        if (std::any_of(m_finished.begin(), m_finished.end(), [](Finished const& f) { return !f.drawn.Blocks().empty(); })) return true;
        TouchPlace const at{m_shown, m_photo, m_afterSize};
        std::vector<Cell> const cells = Cells(at, All(at));
        return std::any_of(cells.begin(), cells.end(), [&](Cell const& c) { return Differs(*c.made, m_now, at, c.Pixels()); });
    }

    // What there is at some pixels of a picture.
    struct TouchShow::Here
    {
        TouchDrawn const* below = nullptr; // the exact layers that it is to show
        std::vector<Cell> cells;           // and those that it was made with
        bool same = false;                 // below and in the cells
        std::vector<std::pair<TouchDrawn const*, TouchTool>> strokes; // on top, the oldest first

        bool Nothing() const { return same && strokes.empty(); }
    };

    TouchShow::Here TouchShow::At(ViewLayer layer, TouchPlace const& at, PixelRect const& r) const
    {
        static TouchDrawn const none;
        Here h;
        h.below = layer != ViewLayer::Before ? &m_now : m_onBefore ? &m_hints : &none;
        if (layer == ViewLayer::After) h.cells = Cells(at, r);
        else h.cells.resize(1), h.cells[0].made = layer == ViewLayer::StandIn ? &m_standIn : &none;
        h.same = std::all_of(h.cells.begin(), h.cells.end(), [&](Cell const& c) {
            return SameBlocks(*c.made, *h.below, at, h.cells.size() == 1 ? r : c.Pixels());
        });
        for (Finished const& f : m_finished)
            if (Touches(f.drawn, at, r)) h.strokes.emplace_back(&f.drawn, f.tool);
        if (Touches(m_stroke, at, r)) h.strokes.emplace_back(&m_stroke, m_tool);
        return h;
    }

    bool TouchShow::Paint(ViewLayer layer, TouchPlace const& at, PixelRect const& r, Pixels from, uint8_t* to, size_t stride, UnderAt const& under) const
    {
        if (r.w <= 0 || r.h <= 0 || !from.px || !to) return false;
        try
        {
            if (At(layer, at, r).Nothing()) return false; // (as nearly always, and at once)

            // Some rows at a time, or the memory for the samples of a tile would take longer than the arithmetic.
            constexpr int32_t kBand = 32;
            size_t const row = static_cast<size_t>(r.w) * 4;
            TouchSample was, now, stroke;
            std::vector<uint8_t> photo;
            int32_t done = 0; // rows; none before the first one with something to do
            auto const leave = [&](int32_t end) { // as they are
                for (; done < end; ++done) std::memcpy(to + static_cast<size_t>(done) * stride, from.px + static_cast<size_t>(done) * from.stride, row);
            };
            for (int32_t y = 0; y < r.h; y += kBand)
            {
                PixelRect const band{r.x, r.y + y, r.w, std::min(kBand, r.h - y)};
                Here const here = At(layer, at, band);
                if (here.Nothing()) continue;
                SampleTouch(*here.below, at, band, now);
                if (here.same) was = now;
                else SampleCells(here.cells, at, band, was);
                for (auto const& [drawn, tool] : here.strokes)
                    if (SampleTouch(*drawn, at, band, stroke)) LayStroke(now, stroke, tool);
                if (Same(was.color, now.color) && Same(was.light, now.light)) continue;

                bool const has = under && NeedsUnder(was, now) && under(at, band, photo) && photo.size() >= row * band.h;
                leave(y);
                MixTouch({from.px + static_cast<size_t>(y) * from.stride, from.stride}, to + static_cast<size_t>(y) * stride, stride, band.w, band.h,
                         was, now, has ? Pixels{photo.data(), row} : Pixels{});
                done = y + band.h;
            }
            if (!done) return false;
            leave(r.h);
            return true;
        }
        catch (...) // no memory: the picture is without the strokes then
        {
            return false;
        }
    }
}
