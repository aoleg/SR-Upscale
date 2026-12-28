#include "GrayStrokes.h"

#include <algorithm>

#include "StrokesOnGrey.h"
#include "TouchPanel.h" // IsGray

namespace srup_app
{
    namespace
    {
        constexpr float kToneA = 14, kToneB = -16; // CIELAB, a violet: few things have it

        bool Gray(TouchAction const& a) { return HasColor(a.tool) && a.strength > 0 && IsGray({a.a, a.b}); }
        TouchActionPtr In(TouchActionPtr const& from, int16_t a, int16_t b)
        {
            if (from->a == a && from->b == b) return from;
            TouchAction to = *from;
            to.a = a, to.b = b;
            return MakeAction(std::move(to));
        }
    }

    bool TakesGray(std::string_view signal) { return signal == "signal-modern-2-exp"; }

    bool HasGray(std::vector<TouchActionPtr> const& actions)
    {
        return std::any_of(actions.begin(), actions.end(), [](TouchActionPtr const& a) { return Gray(*a); });
    }

    GrayApart ApartGray(std::vector<TouchActionPtr> const& actions, PixelSize photo, StopAsked const& stop)
    {
        GrayApart apart;
        for (TouchActionPtr const& a : StrokesOnGrey(actions, photo, stop)) // by the colors they have: two grays of the user's own are two colors
        {
            bool const gray = Gray(*a), color = HasColor(a->tool);
            apart.colors.push_back(gray ? In(a, 0, 0) : a);
            apart.gray.push_back(gray ? In(a, int16_t(kGrayMark * 100), 0) : color ? In(a, 0, 0) : a);
        }
        return apart;
    }

    std::vector<float> TonedForGray(std::vector<float> const& marked, size_t n, float shown)
    {
        float const share = shown > 0 ? shown : 1; // as the engine has it
        std::vector<float> tone(2 * n);
        for (size_t i = 0; i < n; ++i)
        {
            float const left = marked.empty() ? 1.0f : 1 - std::clamp(marked[i] / kGrayMark, 0.0f, 1.0f);
            tone[i] = kToneA / share * left, tone[n + i] = kToneB / share * left;
        }
        return tone;
    }
}
