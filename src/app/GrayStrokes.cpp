#include "GrayStrokes.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "StrokesOnGrey.h"
#include "TouchPanel.h" // IsGray

namespace srup_app
{
    namespace
    {
        constexpr float kToneA = 14, kToneB = -16; // CIELAB, a violet: few things have it
        constexpr float kShown = 0.3f;             // of the color of a stroke
        constexpr int32_t kTurns = 128;            // as many as a color can tell; earlier ones have the number of the first

        bool Gray(TouchAction const& a) { return IsGray({a.a, a.b}); }

        TouchDrawn Drawn(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop)
        {
            TouchLayers layers;
            layers.Set(actions, place, stop);
            return layers.Now();
        }
        // fn(pixel, a* and b* times the weight, and the weight)
        template <typename F> void Each(TouchDrawn const& drawn, F const& fn)
        {
            size_t const w = drawn.Place().input.w;
            for (TouchDrawn::Block const& b : drawn.Blocks())
            {
                if (!b.color) continue;
                for (int32_t y = 0; y < b.at.h; ++y)
                    for (int32_t x = 0; x < b.at.w; ++x) fn((size_t(b.at.y) + y) * w + size_t(b.at.x) + x, b.color + (size_t(y) * b.at.w + x) * 3);
            }
        }
        // The same strokes, each with a* and b* (hundredths) as color(stroke, its index) says.
        template <typename F> std::vector<TouchActionPtr> Recolored(std::vector<TouchActionPtr> list, F const& color)
        {
            for (size_t i = 0; i < list.size(); ++i)
            {
                if (!HasColor(list[i]->tool)) continue;
                std::array<int16_t, 2> const to = color(*list[i], i);
                if (list[i]->a == to[0] && list[i]->b == to[1]) continue;
                TouchAction a = *list[i];
                a.a = to[0], a.b = to[1];
                list[i] = MakeAction(std::move(a));
            }
            return list;
        }
    }

    TonedStrokes TonedStrokesOf(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop)
    {
        constexpr float kSeen = 0.01f;
        using Ab = std::array<int16_t, 2>;
        TonedStrokes out;
        size_t const n = size_t(place.input.w) * place.input.h;
        // (By the colors they have: two grays of the user's own are two colors there.)
        std::vector<TouchActionPtr> list = StrokesOnGrey(actions, place.photo, stop);
        std::erase_if(list, [](TouchActionPtr const& a) { return !(HasColor(a->tool) && a->strength > 0) && a->tool != TouchTool::Eraser; });
        bool gray = false, color = false;
        std::vector<int32_t> turn(list.size());
        int32_t turns = 0;
        for (size_t i = 0, last = list.size(); i < list.size(); ++i)
        {
            if (!HasColor(list[i]->tool)) continue;
            bool const is = Gray(*list[i]);
            (is ? gray : color) = true;
            if (last == list.size() || Gray(*list[last]) != is) ++turns;
            turn[i] = turns, last = i;
        }

        out.covered.assign(n, 0.0f), out.colors.assign(2 * n, 0.0f);
        bool seen = false;
        Each(Drawn(Recolored(list, [](TouchAction const& a, size_t) { return Gray(a) ? Ab{} : Ab{a.a, a.b}; }), place, stop), [&](size_t i, float const* c) {
            out.covered[i] = std::clamp(c[2], 0.0f, 1.0f), out.colors[i] = c[0], out.colors[n + i] = c[1];
            seen = seen || c[2] >= kSeen;
        });
        if (!seen || Stopped(stop)) return {};
        if (gray)
        {
            out.gray.assign(2 * n, 0.0f);
            Each(Drawn(Recolored(list, [](TouchAction const& a, size_t) { return Gray(a) ? Ab{int16_t(kGrayMark * 100), 0} : Ab{}; }), place, stop),
                 [&](size_t i, float const* c) { out.gray[i] = c[0]; });
        }
        if (gray && color)
        {
            out.turn.assign(n, 0.0f);
            auto const number = [&](TouchAction const&, size_t i) { return Ab{int16_t(100 * std::max(1, kTurns - turns + turn[i])), 0}; };
            Each(Drawn(Recolored(list, number), place, stop), [&](size_t i, float const* c) { out.turn[i] = c[0]; });
        }
        out.list = std::move(list);
        if (Stopped(stop)) return {};
        return out;
    }

    std::vector<float> TonedPlanes(TonedStrokes const& strokes, size_t n, float shown)
    {
        float const share = shown > 0 ? shown : 1; // as the engine has it
        std::vector<float> planes(2 * n);
        for (size_t i = 0; i < n; ++i)
        {
            bool const any = !strokes.covered.empty();
            float const left = any ? 1 - strokes.covered[i] : 1.0f;
            planes[i] = (kToneA * left + (any ? kShown * strokes.colors[i] : 0)) / share;
            planes[n + i] = (kToneB * left + (any ? kShown * strokes.colors[n + i] : 0)) / share;
        }
        return planes;
    }

    std::vector<int32_t> TurnsOf(TonedStrokes const& strokes, std::vector<std::vector<uint8_t>> const& pieces, std::vector<bool> const& grays)
    {
        std::vector<int32_t> turns(pieces.size());
        if (strokes.turn.empty()) return turns;
        // Gray strokes and others take turns, so an even number is always the one or the other: which, the pieces tell together. Where two strokes go over
        // into each other, the number is one between theirs, and belongs to none.
        std::vector<std::vector<size_t>> counts(pieces.size(), std::vector<size_t>(size_t(kTurns) + 1));
        std::array<size_t, 2> even{}, all{};
        for (size_t p = 0; p < pieces.size(); ++p)
            for (size_t i = 0; i < pieces[p].size(); ++i)
            {
                if (!pieces[p][i] || strokes.covered[i] < 0.05f) continue;
                float const number = strokes.turn[i] / strokes.covered[i];
                int32_t const whole = std::clamp(int32_t(std::lround(number)), 1, kTurns);
                if (std::fabs(number - whole) > 0.05f) continue;
                ++counts[p][size_t(whole)], ++all[grays[p]];
                if (whole % 2 == 0) ++even[grays[p]];
            }
        bool const grayIsEven = even[1] * std::max<size_t>(all[0], 1) >= even[0] * std::max<size_t>(all[1], 1);
        for (size_t p = 0; p < pieces.size(); ++p)
        {
            size_t const size = size_t(std::count(pieces[p].begin(), pieces[p].end(), uint8_t(1)));
            size_t most = 0;
            int32_t last = 0;
            for (int32_t t = 1; t <= kTurns; ++t)
            {
                size_t const seen = (t % 2 == 0) == (grays[p] == grayIsEven) ? counts[p][size_t(t)] : 0;
                if (seen * 10 >= size && seen) last = t; // the last one of which there is enough
                if (seen > most) most = seen, turns[p] = t;
            }
            if (last) turns[p] = last;
        }
        return turns;
    }
}
