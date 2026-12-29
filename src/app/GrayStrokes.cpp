#include "GrayStrokes.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "StrokeWishes.h"
#include "StrokesOnGrey.h"
#include "TouchPanel.h" // IsGray

namespace srup_app
{
    namespace
    {
        constexpr float kToneA = 14, kToneB = -16; // CIELAB, a violet: few things have it

        using Ab = std::array<int16_t, 2>;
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
                Ab const to = color(*list[i], i);
                if (list[i]->a == to[0] && list[i]->b == to[1]) continue;
                TouchAction a = *list[i];
                a.a = to[0], a.b = to[1];
                list[i] = MakeAction(std::move(a));
            }
            return list;
        }

        // Whether those after list[i] that have its color and that among(their index) picks cover more than half of what the Eraser has left of it.
        template <typename F> bool Repeated(std::vector<TouchActionPtr> const& list, size_t i, F const& among, PixelSize photo, StopAsked const& stop)
        {
            TouchAction const& mine = *list[i];
            std::vector<TouchActionPtr> few{list[i]};
            bool any = false;
            for (size_t k = i + 1; k < list.size(); ++k)
            {
                TouchAction const& a = *list[k];
                bool const same = HasColor(a.tool) && among(k) && (Gray(mine) ? Gray(a) : a.a == mine.a && a.b == mine.b);
                if (same || a.tool == TouchTool::Eraser) few.push_back(list[k]);
                any = any || same;
            }
            if (!any) return false;
            // That is the rule for later ones of other colors, so they get one.
            few = Recolored(std::move(few), [](TouchAction const&, size_t k) { return Ab{int16_t(k ? 2 : 1), 0}; });
            TouchActionPtr const first = few[0];
            std::vector<TouchActionPtr> const left = StrokesOnGrey(few, photo, stop);
            return std::find(left.begin(), left.end(), first) == left.end();
        }
    }

    SeenStrokes SeenStrokesOf(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop)
    {
        constexpr float kSeen = 0.01f, kSeenColor = 0.5f; // CIELAB, as in PaintedColors
        SeenStrokes out;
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
        std::vector<size_t> const painted = turn;
        for (size_t i = 0; i < list.size() && !Stopped(stop); ++i)
            for (size_t to = grays.size(); HasColor(list[i]->tool) && to-- > painted[i] + 1;)
                if (Repeated(list, i, [&](size_t k) { return painted[k] == to; }, place.photo, stop))
                {
                    turn[i] = to;
                    break;
                }

        if (std::none_of(grays.begin(), grays.end(), [](bool g) { return g; })) // the way there always was
        {
            out.colors = PaintedColors(actions, place, stop);
            out.turns.push_back({false, out.colors});
        }
        else
        {
            // Together on the photo as it is: gray ones cover the others and are no color there.
            out.colors.assign(2 * n, 0.0f);
            bool seen = false;
            Each(Drawn(Recolored(list, [](TouchAction const& a, size_t) { return Gray(a) ? Ab{} : Ab{a.a, a.b}; }), place, stop), [&](size_t i, float const* c) {
                out.colors[i] = c[0], out.colors[n + i] = c[1];
                seen = seen || std::hypot(c[0], c[1]) >= kSeenColor;
            });
            if (!seen) out.colors.clear();
            // What is seen of those of turns [from, to): all the others cover them as they do, and are nothing by themselves.
            auto const add = [&](size_t from, size_t to, bool gray) {
                SeenStrokes::Turn t{gray, std::vector<float>(2 * n)};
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
        for (SeenStrokes::Turn const& t : out.turns)
        {
            if (!t.gray) continue;
            if (out.gray.empty()) out.gray.assign(n, 0.0f);
            for (size_t i = 0; i < n; ++i) out.gray[i] += t.planes[i] / kGrayMark;
        }
        for (float& v : out.gray) v = std::clamp(v, 0.0f, 1.0f);
        if (std::none_of(out.gray.begin(), out.gray.end(), [](float v) { return v >= kSeen; })) out.gray.clear();
        if (Stopped(stop) || !out.Any()) return {};
        std::erase_if(out.turns, [&](SeenStrokes::Turn const& t) { return (t.gray ? out.gray : out.colors).empty(); }); // the model is not asked about those
        out.list = std::move(list);
        return out;
    }

    std::vector<float> TonedPlanes(std::vector<float> const& gray, size_t n, float shown)
    {
        float const share = shown > 0 ? shown : 1; // as the engine has it
        std::vector<float> planes(2 * n);
        for (size_t i = 0; i < n; ++i)
        {
            float const left = gray.empty() ? 1.0f : 1 - gray[i];
            planes[i] = kToneA * left / share;
            planes[n + i] = kToneB * left / share;
        }
        return planes;
    }
}
