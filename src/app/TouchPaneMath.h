// What the Touch-up panel calculates for its controls. Plain C++.
#pragma once

#include "TouchPanel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>

namespace srup_app
{
    // The filled part of a slider that is filled from 0 and not from its left end. `slider`: its whole width, whose ends the middle of the thumb never
    // reaches.
    struct SliderFill
    {
        double left = 0, width = 0;
    };
    inline SliderFill MiddleFill(double value, double least, double most, double slider, double thumb = 18)
    {
        double const track = std::max(0.0, slider - thumb);
        auto const at = [&](double v) { return thumb / 2 + track * (v - least) / (most - least); };
        return {std::min(at(0), at(value)), std::fabs(at(value) - at(0))};
    }

    // A whole number as the boxes of these sliders show it: "+16", "0", "-16".
    inline std::wstring SignedText(double value)
    {
        long const n = std::lround(value);
        return (n > 0 ? L"+" : L"") + std::to_wstring(n);
    }

    // The same typed by hand: with or without the plus, with a hyphen or a real minus sign, blanks around it, digits after a point or a comma.
    // nullopt: no number.
    inline std::optional<double> ReadSigned(std::wstring_view text)
    {
        auto const trim = [&] {
            auto const blank = [](wchar_t c) { return c == L' ' || c == L'\t' || c == L'\u00A0'; };
            while (!text.empty() && blank(text.front())) text.remove_prefix(1);
            while (!text.empty() && blank(text.back())) text.remove_suffix(1);
        };
        trim();
        bool const minus = text.starts_with(L'-') || text.starts_with(L'\u2212');
        if (minus || text.starts_with(L'+')) text.remove_prefix(1);
        trim();
        double value = 0, place = 0; // place: of the next digit behind the point
        bool digits = false;
        for (wchar_t const c : text)
        {
            if ((c == L'.' || c == L',') && place == 0) place = 0.1;
            else if (c < L'0' || c > L'9') return {};
            else
            {
                digits = true;
                value = place == 0 ? 10 * value + (c - L'0') : value + place * (c - L'0');
                place /= 10;
            }
        }
        if (!digits) return {};
        return minus ? -value : value;
    }

    // The lightest color a screen can show with this a* and b*: where the field of the picker starts. The field keeps the brightness of the color it is
    // given (the V of HSV), and in a darker one the strong colors could not be reached any more.
    inline Rgb8 BrightestOf(HintColor color)
    {
        auto const light = [&](double l) -> std::array<double, 3> { // linear sRGB from CIELAB, D65, as in TouchPanel.cpp
            auto const back = [](double f) { return f > 6.0 / 29 ? f * f * f : (f - 16.0 / 116) * 3 * (6.0 / 29) * (6.0 / 29); };
            double const y = (l + 16) / 116;
            double const X = back(y + color.a / 50000.0) * 0.95047, Y = back(y), Z = back(y - color.b / 20000.0) * 1.08883;
            return {3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z, -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z,
                    0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z};
        };
        double low = 0, high = 100;
        for (int i = 0; i < 40; ++i)
        {
            double const l = (low + high) / 2;
            auto const c = light(l);
            (*std::max_element(c.begin(), c.end()) <= 1 ? low : high) = l;
        }
        auto const c = light(low);
        auto const byte = [](double v) {
            v = std::clamp(v, 0.0, 1.0);
            return uint8_t(std::lround(255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - 0.055)));
        };
        return {byte(c[0]), byte(c[1]), byte(c[2])};
    }
}
