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
        std::vector<size_t> turn(list.size()); // of each stroke
        std::vector<bool> grays;               // of each turn
        for (size_t i = 0; i < list.size(); ++i)
        {
            if (!HasColor(list[i]->tool)) continue;
            if (bool const is = Gray(*list[i]); grays.empty() || grays.back() != is) grays.push_back(is);
            turn[i] = grays.size() - 1;
        }

        out.covered.assign(n, 0.0f), out.colors.assign(2 * n, 0.0f);
        bool seen = false;
        Each(Drawn(Recolored(list, [](TouchAction const& a, size_t) { return Gray(a) ? Ab{} : Ab{a.a, a.b}; }), place, stop), [&](size_t i, float const* c) {
            out.covered[i] = std::clamp(c[2], 0.0f, 1.0f), out.colors[i] = c[0], out.colors[n + i] = c[1];
            seen = seen || c[2] >= kSeen;
        });
        if (!seen || Stopped(stop)) return {};
        if (grays.size() == 1 && !grays[0])
            out.turns.push_back({false, out.colors});
        else
        {
            // What is seen of those of turns [from, to): all the others cover them as they do, and are nothing by themselves.
            auto const add = [&](size_t from, size_t to, bool gray) {
                TonedStrokes::Turn t{gray, std::vector<float>(2 * n)};
                auto const color = [&](TouchAction const& a, size_t i) {
                    if (turn[i] < from || turn[i] >= to || Gray(a) != gray) return Ab{};
                    return gray ? Ab{int16_t(kGrayMark * 100), 0} : Ab{a.a, a.b};
                };
                Each(Drawn(Recolored(list, color), place, stop), [&](size_t i, float const* c) { t.planes[i] = c[0], t.planes[n + i] = c[1]; });
                out.turns.push_back(std::move(t));
            };
            size_t const first = grays.size() > kMostTurns ? grays.size() - (kMostTurns - 2) : 0;
            if (first) add(0, first, false), add(0, first, true);
            for (size_t t = first; t < grays.size() && !Stopped(stop); ++t) add(t, t + 1, grays[t]);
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
}
