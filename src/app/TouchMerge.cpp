#include "TouchMerge.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "TouchUp.h" // kFillSide

namespace srup_app
{
    namespace
    {
        using Mask = std::vector<uint8_t>;

        struct None
        {
        };

        struct Size
        {
            int32_t w = 0, h = 0;
            size_t N() const { return size_t(w) * h; }
        };

        // One pixel more to each of the four sides, `by` times; of what is outside the picture nothing is known: it neither adds nor takes away.
        template <class Pick> void Step(Mask& m, Size s, int32_t by, Pick pick)
        {
            Mask from(m.size());
            for (int32_t i = 0; i < by; ++i)
            {
                from.swap(m);
                for (int32_t y = 0; y < s.h; ++y)
                {
                    uint8_t const* const row = from.data() + size_t(y) * s.w;
                    uint8_t const* const up = y > 0 ? row - s.w : row;
                    uint8_t const* const down = y + 1 < s.h ? row + s.w : row;
                    uint8_t* const to = m.data() + size_t(y) * s.w;
                    for (int32_t x = 0; x < s.w; ++x) to[x] = pick(row[x], pick(up[x], down[x]));
                    for (int32_t x = 1; x < s.w; ++x) to[x] = pick(to[x], row[x - 1]);
                    for (int32_t x = 0; x + 1 < s.w; ++x) to[x] = pick(to[x], row[x + 1]);
                }
            }
        }
        void Grow(Mask& m, Size s, int32_t by) { Step(m, s, by, [](uint8_t p, uint8_t q) { return uint8_t(p | q); }); }
        void Shrink(Mask& m, Size s, int32_t by) { Step(m, s, by, [](uint8_t p, uint8_t q) { return uint8_t(p & q); }); }

        // The squared distance of each pixel to the nearest one that is 1; without any: infinity.
        std::vector<float> Distance2(Mask const& m, Size s)
        {
            constexpr float kFar = 1e12f;
            std::vector<float> d(s.N());
            for (size_t i = 0; i < d.size(); ++i) d[i] = m[i] ? 0.0f : kFar;
            // Down the columns: distances along them.
            for (int32_t x = 0; x < s.w; ++x)
            {
                float run = 1e6f;
                for (int32_t y = 0; y < s.h; ++y) run = m[size_t(y) * s.w + x] ? 0 : run + 1, d[size_t(y) * s.w + x] = run;
                run = 1e6f;
                for (int32_t y = s.h; y-- > 0;) run = m[size_t(y) * s.w + x] ? 0 : run + 1, d[size_t(y) * s.w + x] = std::min(d[size_t(y) * s.w + x], run);
            }
            // Along the rows: the lower envelope of the parabolas over them.
            std::vector<int32_t> at(s.w);
            std::vector<double> from(size_t(s.w) + 1), f(s.w);
            for (int32_t y = 0; y < s.h; ++y)
            {
                float* const row = d.data() + size_t(y) * s.w;
                for (int32_t x = 0; x < s.w; ++x) f[x] = double(row[x]) * row[x];
                int32_t k = 0;
                at[0] = 0, from[0] = -std::numeric_limits<double>::infinity(), from[1] = -from[0];
                for (int32_t x = 1; x < s.w; ++x)
                {
                    double cut = 0;
                    while (cut = ((f[x] + double(x) * x) - (f[at[k]] + double(at[k]) * at[k])) / (2.0 * (x - at[k])), cut <= from[k]) --k;
                    at[++k] = x, from[k] = cut, from[size_t(k) + 1] = std::numeric_limits<double>::infinity();
                }
                k = 0;
                for (int32_t x = 0; x < s.w; ++x)
                {
                    while (from[size_t(k) + 1] < x) ++k;
                    row[x] = float(double(x - at[k]) * (x - at[k]) + f[at[k]]);
                }
            }
            return d;
        }

        // Grown by a circle of `r` and shrunk again: narrow gaps are closed.
        Mask Closed(Mask const& m, Size s, double r)
        {
            float const r2 = float(r * r);
            // (The picture goes on beyond its edges with nothing known there: shrinking does not start from them.)
            std::vector<float> const to = Distance2(m, s);
            Mask out(s.N());
            for (size_t i = 0; i < out.size(); ++i) out[i] = to[i] > r2;
            std::vector<float> const back = Distance2(out, s);
            for (size_t i = 0; i < out.size(); ++i) out[i] = back[i] > r2;
            return out;
        }

        // Numbers the pieces that hang together by their sides, from 1 on; 0 is outside. Returns how many numbers there are, with 0.
        int32_t Label(Mask const& m, Size s, std::vector<int32_t>& label)
        {
            label.assign(s.N(), 0);
            std::vector<int32_t> todo;
            int32_t count = 1;
            for (size_t i = 0; i < m.size(); ++i)
            {
                if (!m[i] || label[i]) continue;
                label[i] = count;
                todo.push_back(int32_t(i));
                while (!todo.empty())
                {
                    int32_t const p = todo.back(), x = p % s.w, y = p / s.w;
                    todo.pop_back();
                    auto const go = [&](int32_t q) {
                        if (m[q] && !label[q]) label[q] = count, todo.push_back(q);
                    };
                    if (x > 0) go(p - 1);
                    if (x + 1 < s.w) go(p + 1);
                    if (y > 0) go(p - s.w);
                    if (y + 1 < s.h) go(p + s.w);
                }
                ++count;
            }
            return count;
        }

        void Smooth(float* plane, Size s, double sigma)
        {
            int32_t const r = std::max(1, int32_t(std::lround(4 * sigma)));
            std::vector<float> k(size_t(r) + 1);
            double sum = 0;
            for (int32_t i = 0; i <= r; ++i) sum += (i ? 2 : 1) * (k[i] = float(std::exp(-0.5 * i * i / (sigma * sigma))));
            for (float& v : k) v = float(v / sum);
            auto const mirror = [](int32_t i, int32_t n) { // d c b a | a b c d | d c b a
                int32_t const m = ((i % (2 * n)) + 2 * n) % (2 * n);
                return m < n ? m : 2 * n - 1 - m;
            };
            std::vector<float> mid(s.N());
            for (int32_t y = 0; y < s.h; ++y)
            {
                float* const to = mid.data() + size_t(y) * s.w;
                float const* const own = plane + size_t(y) * s.w;
                for (int32_t x = 0; x < s.w; ++x) to[x] = own[x] * k[0];
                for (int32_t i = 1; i <= r; ++i)
                {
                    float const *const up = plane + size_t(mirror(y - i, s.h)) * s.w, *const down = plane + size_t(mirror(y + i, s.h)) * s.w;
                    for (int32_t x = 0; x < s.w; ++x) to[x] += k[i] * (up[x] + down[x]);
                }
            }
            std::vector<float> row(size_t(s.w) + 2 * size_t(r));
            for (int32_t y = 0; y < s.h; ++y)
            {
                float const* const from = mid.data() + size_t(y) * s.w;
                for (int32_t x = -r; x < s.w + r; ++x) row[size_t(x + r)] = from[mirror(x, s.w)];
                float* const to = plane + size_t(y) * s.w;
                for (int32_t x = 0; x < s.w; ++x)
                {
                    float const* const c = row.data() + x + r;
                    float v = c[0] * k[0];
                    for (int32_t i = 1; i <= r; ++i) v += k[i] * (c[-i] + c[i]);
                    to[x] = v;
                }
            }
        }

        float Median(std::vector<float>& v)
        {
            if (v.empty()) return 0;
            auto const mid = v.begin() + v.size() / 2;
            std::nth_element(v.begin(), mid, v.end());
            return *mid;
        }

        float At(float const* m, int32_t mw, int32_t mh, double x, double y)
        {
            x = std::clamp(x, 0.0, mw - 1.0), y = std::clamp(y, 0.0, mh - 1.0);
            int32_t const x0 = std::min(int32_t(x), std::max(mw - 2, 0)), y0 = std::min(int32_t(y), std::max(mh - 2, 0));
            int32_t const x1 = std::min(x0 + 1, mw - 1), y1 = std::min(y0 + 1, mh - 1);
            float const fx = float(x - x0), fy = float(y - y0);
            float const *const p = m + size_t(y0) * mw, *const q = m + size_t(y1) * mw;
            return (p[x0] * (1 - fx) + p[x1] * fx) * (1 - fy) + (q[x0] * (1 - fx) + q[x1] * fx) * fy;
        }

        // 1 in it, and fading outward only.
        std::vector<float> Faded(Mask const& m, Size s)
        {
            std::vector<float> out = Distance2(m, s);
            float const feather = float(5 * std::max(s.w, s.h) / 1024.0);
            for (float& v : out)
            {
                float const x = std::clamp(1 - std::sqrt(v) / feather, 0.0f, 1.0f);
                v = x * x * (3 - 2 * x);
            }
            return out;
        }

        // What all pieces share.
        struct Change
        {
            Size s;
            double k = 1;              // of the sizes below, which are for a long side of 1024
            std::vector<float> da, db; // how a* and b* changed, smoothed, without what changed over all
            std::vector<float> oa, ob; // how they were, smoothed
            std::vector<float> d;      // the length of da, db
            int32_t Px(double at1024) const { return std::max(1, int32_t(std::lround(at1024 * k))); }
        };

        // The part of the picture that is taken for one piece.
        Mask TakenFor(Change const& c, PaintedPiece const& piece, PieceArea const& area, StopAsked const& stop)
        {
            Size const s = c.s;
            size_t const n = s.N();
            Mask const own(piece.begin(), piece.end());
            std::vector<float> under;
            for (size_t i = 0; i < n; ++i)
                if (own[i]) under.push_back(c.d[i]);
            if (under.empty()) return Mask(n);
            float const least = 0.5f * Median(under);
            double ma = 0, mb = 0;
            std::vector<float> a, b;
            for (size_t i = 0; i < n; ++i)
                if (own[i] && c.d[i] >= least) ma += c.da[i], mb += c.db[i], a.push_back(c.oa[i]), b.push_back(c.ob[i]);
            ma /= a.size(), mb /= a.size();
            float const M = float(std::hypot(ma, mb)), a0 = Median(a), b0 = Median(b);
            if (M < 1) return own; // the thing had that color

            // The thing, as far as it is known.
            Mask thing(n), reach(n, 1);
            bool known = false;
            if (area.size() == size_t(kFillSide) * kFillSide)
            {
                for (int32_t y = 0; y < s.h; ++y)
                    for (int32_t x = 0; x < s.w; ++x)
                        thing[size_t(y) * s.w + x] = At(area.data(), kFillSide, kFillSide, (x + 0.5) * kFillSide / s.w - 0.5, (y + 0.5) * kFillSide / s.h - 0.5) > 0.34f;
                Grow(thing, s, c.Px(4)), Shrink(thing, s, c.Px(4));
                Shrink(thing, s, c.Px(2)), Grow(thing, s, c.Px(2));
                size_t on = 0;
                for (size_t i = 0; i < n; ++i) on += own[i] & thing[i];
                known = on > 0.3 * under.size(); // else it is about something else
            }
            if (known)
            {
                reach = thing;
                Grow(reach, s, c.Px(10));
                for (size_t i = 0; i < n; ++i) reach[i] |= own[i];
            }
            if (Stopped(stop)) return {};

            // What went the same way there, and had no other color before.
            float const way = known ? 0.7f : 0.85f, far = known ? std::max(1.0f, 0.1f * M) : std::max(1.0f, 0.35f * M), other = known ? 6 + 0.7f * M : 4 + 0.6f * M;
            Mask same(n), counts(n);
            for (size_t i = 0; i < n; ++i)
            {
                same[i] = c.da[i] * ma + c.db[i] * mb > way * c.d[i] * M;
                counts[i] = reach[i] && same[i] && c.d[i] > far && std::hypot(c.oa[i] - a0, c.ob[i] - b0) < other;
            }
            Mask joined = counts;
            Grow(joined, s, 1), Shrink(joined, s, 1);
            for (size_t i = 0; i < n; ++i) joined[i] |= counts[i];
            std::vector<int32_t> label;
            struct Part
            {
                size_t size = 0, in = 0;
                double change = 0;
                bool touched = false;
            };
            std::vector<Part> parts(size_t(Label(joined, s, label)));
            for (size_t i = 0; i < n; ++i)
                if (Part& p = parts[label[i]]; label[i]) ++p.size, p.in += thing[i], p.change += c.d[i], p.touched |= own[i] != 0;
            Mask taken(n);
            for (size_t i = 0; i < n; ++i)
            {
                Part const& p = parts[label[i]];
                taken[i] = label[i] && (p.touched || (known && p.size >= 40 * c.k * c.k && p.change > 0.15 * M * p.size && 2 * p.in > p.size));
            }
            if (Stopped(stop)) return {};

            // Without gaps: frames and panes between what was taken, but nothing that went another way.
            Mask whole = taken;
            Grow(whole, s, c.Px(2)), Shrink(whole, s, c.Px(2));
            for (size_t i = 0; i < n; ++i) whole[i] |= taken[i];
            if (known)
            {
                Mask const wide = Closed(taken, s, 12 * c.k);
                Mask against(n);
                for (size_t i = 0; i < n; ++i) against[i] = c.d[i] > 1.5f && !counts[i];
                Shrink(against, s, 1), Grow(against, s, 1);
                for (size_t i = 0; i < n; ++i) whole[i] |= wide[i] && thing[i] && !against[i];
            }
            Mask rest(n);
            for (size_t i = 0; i < n; ++i) rest[i] = !whole[i];
            struct Hole
            {
                size_t size = 0, otherWay = 0;
                bool open = false; // to the edge of the picture
            };
            std::vector<Hole> holes(size_t(Label(rest, s, label)));
            for (int32_t y = 0; y < s.h; ++y)
                for (int32_t x = 0; x < s.w; ++x)
                    if (size_t const i = size_t(y) * s.w + x; label[i])
                    {
                        Hole& hole = holes[label[i]];
                        ++hole.size, hole.otherWay += c.d[i] > 2 && !same[i];
                        hole.open |= x == 0 || y == 0 || x + 1 == s.w || y + 1 == s.h;
                    }
            for (size_t i = 0; i < n; ++i)
                if (Hole const& hole = holes[label[i]]; label[i] && !hole.open && hole.otherWay < 0.4 * hole.size) whole[i] = 1;
            return whole;
        }
    }

    std::vector<PaintedPiece> PiecesOf(std::vector<float> const& painted, int32_t w, int32_t h, std::vector<PlaneColor> const& colors)
    {
        constexpr size_t kMost = 32, kLeast = 4; // pieces; pixels of one
        Size const s{w, h};
        size_t const n = s.N();
        std::vector<PaintedPiece> pieces;
        if (!n || painted.size() != 2 * n) return pieces;
        // Whose each pixel is: the color that it is nearest to, where that covers half of it or more.
        std::vector<int32_t> of(n, -1);
        for (size_t i = 0; i < n; ++i)
        {
            float const a = painted[i], b = painted[n + i];
            if (a == 0 && b == 0) continue;
            float best = std::numeric_limits<float>::max();
            for (size_t c = 0; c < colors.size(); ++c)
            {
                float const off = std::hypot(a - colors[c].a, b - colors[c].b);
                if (off < best && off <= 0.5f * std::hypot(colors[c].a, colors[c].b)) best = off, of[i] = int32_t(c);
            }
        }
        std::vector<Mask> all(colors.size());
        std::vector<int32_t> label;
        for (size_t c = 0; c < colors.size(); ++c)
        {
            Mask m(n);
            for (size_t i = 0; i < n; ++i) m[i] = of[i] == int32_t(c);
            std::vector<size_t> sizes(size_t(Label(m, s, label)));
            for (int32_t const l : label) ++sizes[l];
            for (size_t l = 1; l < sizes.size() && pieces.size() <= kMost; ++l)
            {
                if (sizes[l] < kLeast) continue;
                PaintedPiece piece(n);
                for (size_t i = 0; i < n; ++i) piece[i] = label[i] == int32_t(l);
                pieces.push_back(std::move(piece));
            }
            all[c] = std::move(m);
        }
        if (pieces.size() <= kMost) return pieces;
        pieces.clear();
        for (size_t c = 0; c < all.size(); ++c) // of more colors than that, too, the last ones are one
            if (c < kMost) pieces.push_back(std::move(all[c]));
            else
                for (size_t i = 0; i < n; ++i) pieces.back()[i] |= all[c][i];
        std::erase_if(pieces, [](PaintedPiece const& p) { return std::find(p.begin(), p.end(), uint8_t(1)) == p.end(); });
        return pieces;
    }

    PiecePoints PointsOn(PaintedPiece const& piece, int32_t w, int32_t h)
    {
        PiecePoints out{};
        size_t const n = size_t(w) * h, count = size_t(std::count(piece.begin(), piece.end(), uint8_t(1)));
        if (!count) return out;
        // Evenly by the number of its pixels, down it or across it, whichever is longer; and in the middle of it there.
        int32_t x0 = w, x1 = 0, y0 = h, y1 = 0;
        for (size_t i = 0; i < n; ++i)
            if (piece[i]) x0 = std::min(x0, int32_t(i % w)), x1 = std::max(x1, int32_t(i % w)), y0 = std::min(y0, int32_t(i / w)), y1 = std::max(y1, int32_t(i / w));
        bool const down = y1 - y0 >= x1 - x0;
        int32_t const lines = down ? h : w, along = down ? w : h;
        auto const at = [&](int32_t line, int32_t i) { return piece[down ? size_t(line) * w + i : size_t(i) * w + line] != 0; };
        size_t seen = 0, next = 0;
        for (int32_t line = 0; line < lines && next < out.size(); ++line)
        {
            std::vector<int32_t> on;
            for (int32_t i = 0; i < along; ++i)
                if (at(line, i)) on.push_back(i);
            seen += on.size();
            for (; !on.empty() && next < out.size() && double(seen) >= (next + 0.5) * count / out.size(); ++next)
            {
                int32_t const i = on[on.size() / 2];
                out[next] = {float((down ? i : line) + 0.5f) / w, float((down ? line : i) + 0.5f) / h};
            }
        }
        return out;
    }

    std::vector<float> MergeMask(float const* before, float const* after, int32_t w, int32_t h, std::vector<PaintedPiece> const& pieces, std::vector<PieceArea> const& areas,
                                 StopAsked const& stop)
    {
        Change c;
        c.s = {w, h};
        c.k = std::max(w, h) / 1024.0;
        size_t const n = c.s.N();
        if (pieces.empty()) return std::vector<float>(n);
        c.da.resize(n), c.db.resize(n), c.d.resize(n);
        c.oa.assign(before, before + n), c.ob.assign(before + n, before + 2 * n);
        for (size_t i = 0; i < n; ++i) c.da[i] = after[i] - before[i], c.db[i] = after[n + i] - before[n + i];
        // The model shifts the colors of the whole picture a little, too: that is no change of a thing.
        Mask strokes(n);
        for (PaintedPiece const& p : pieces)
            for (size_t i = 0; i < n; ++i) strokes[i] |= p[i];
        {
            std::vector<float> const away = Distance2(strokes, c.s);
            float const from = float(100 * c.k * 100 * c.k);
            for (std::vector<float>* const plane : {&c.da, &c.db})
            {
                std::vector<float> rest;
                for (size_t i = 0; i < n; ++i)
                    if (away[i] > from) rest.push_back((*plane)[i]);
                float const shift = Median(rest);
                for (float& v : *plane) v -= shift;
            }
        }
        std::array<std::vector<float>*, 4> const planes{&c.da, &c.db, &c.oa, &c.ob};
        ForEach<None>(planes.size(), [&](size_t i, None&) { Smooth(planes[i]->data(), c.s, 2 * c.k); }, stop);
        for (size_t i = 0; i < n; ++i) c.d[i] = std::hypot(c.da[i], c.db[i]);
        if (Stopped(stop)) return {};

        std::vector<Mask> taken(pieces.size());
        ForEach<None>(pieces.size(), [&](size_t i, None&) { taken[i] = TakenFor(c, pieces[i], i < areas.size() ? areas[i] : PieceArea(), stop); }, stop);
        if (Stopped(stop)) return {};
        Mask all(n);
        for (Mask const& m : taken)
            for (size_t i = 0; i < m.size(); ++i) all[i] |= m[i];
        return Faded(all, c.s);
    }

    std::vector<float> AroundMask(std::vector<float> const& mask, int32_t w, int32_t h)
    {
        Mask any(mask.size());
        for (size_t i = 0; i < any.size(); ++i) any[i] = mask[i] > 0;
        return Faded(any, {w, h});
    }

    void MergePlanes(float const* before, float* after, std::vector<float> const& mask)
    {
        size_t const n = mask.size();
        for (size_t plane = 0; plane < 2; ++plane)
            for (size_t i = 0; i < n; ++i)
            {
                float const m = mask[i], was = before[plane * n + i];
                float& v = after[plane * n + i];
                v = m <= 0 ? was : m >= 1 ? v : was + (v - was) * m;
            }
    }

    void MergePictures(uint8_t const* before, uint8_t* after, int32_t w, int32_t h, std::vector<float> const& mask, int32_t mw, int32_t mh)
    {
        ForEach<None>(size_t(h), [&](size_t y, None&) {
            size_t const row = y * w * 3;
            for (int32_t x = 0; x < w; ++x)
            {
                float const m = At(mask.data(), mw, mh, (x + 0.5) * mw / w - 0.5, (double(y) + 0.5) * mh / h - 0.5);
                if (m >= 1) continue;
                for (size_t i = row + size_t(x) * 3, end = i + 3; i < end; ++i)
                    after[i] = m <= 0 ? before[i] : uint8_t(std::clamp(before[i] + (float(after[i]) - before[i]) * m + 0.5f, 0.0f, 255.0f));
            }
        });
    }
}
