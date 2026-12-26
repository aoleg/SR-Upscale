#include "TouchPanel.h"

#include <algorithm>
#include <charconv>
#include <cmath>

namespace srup_app
{
    namespace
    {
        // sRGB and CIELAB, D65, as the engine has them.
        constexpr double kWhite[3] = {0.95047, 1.0, 1.08883};

        double ToLinear(double v) { return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); }
        double ToSrgb(double v) { return v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - 0.055; }

        Rgb8 FromLab(double l, double a, double b)
        {
            auto const back = [](double f) { return f > 6.0 / 29 ? f * f * f : (f - 16.0 / 116) * 3 * (6.0 / 29) * (6.0 / 29); };
            double const y = (l + 16) / 116;
            double const X = back(y + a / 500) * kWhite[0], Y = back(y), Z = back(y - b / 200) * kWhite[2];
            auto const byte = [](double v) { return uint8_t(std::floor(255 * ToSrgb(std::clamp(v, 0.0, 1.0)) + 0.5)); };
            return {byte(3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z), byte(-0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z),
                    byte(0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z)};
        }

        std::string ColorText(HintColor c) { return std::to_string(c.a) + "," + std::to_string(c.b); }

        bool WholeNumber(std::string_view v, int64_t& out)
        {
            auto const r = std::from_chars(v.data(), v.data() + v.size(), out);
            return r.ec == std::errc() && r.ptr == v.data() + v.size();
        }

        std::optional<HintColor> ReadColor(std::string_view v)
        {
            size_t const comma = v.find(',');
            int64_t a = 0, b = 0;
            if (comma == std::string_view::npos || !WholeNumber(v.substr(0, comma), a) || !WholeNumber(v.substr(comma + 1), b)) return {};
            if (a < -12800 || a > 12800 || b < -12800 || b > 12800) return {};
            return HintColor{int16_t(a), int16_t(b)};
        }
    }

    std::array<HintPreset, 12> const& HintPresets()
    {
        static std::array<HintPreset, 12> const all = {{{L"HintGray", {0, 0}},
                                                        {L"HintSkin", {1900, 1500}},
                                                        {L"HintBrown", {1500, 3000}},
                                                        {L"HintOlive", {-500, 2600}},
                                                        {L"HintGreen", {-2800, 2200}},
                                                        {L"HintNavy", {300, -1800}},
                                                        {L"HintRed", {5000, 3000}},
                                                        {L"HintPink", {3000, 400}},
                                                        {L"HintOrange", {3200, 5000}},
                                                        {L"HintYellow", {400, 5600}},
                                                        {L"HintBlue", {-300, -3600}},
                                                        {L"HintPurple", {2600, -2600}}}};
        return all;
    }

    std::array<Rgb8, 3> SwatchOf(HintColor c)
    {
        double const a = c.a / 100.0, b = c.b / 100.0;
        return {FromLab(28, 0.85 * a, 0.85 * b), FromLab(55, a, b), FromLab(82, 0.75 * a, 0.75 * b)};
    }

    std::wstring HexOf(HintColor c)
    {
        Rgb8 const m = SwatchOf(c)[1];
        std::wstring s = L"#";
        for (uint8_t const v : {m.r, m.g, m.b})
            for (int const digit : {v >> 4, v & 15}) s += L"0123456789ABCDEF"[digit];
        return s;
    }

    HintColor HintOf(Rgb8 c)
    {
        double const r = ToLinear(c.r / 255.0), g = ToLinear(c.g / 255.0), b = ToLinear(c.b / 255.0);
        auto const f = [](double t) { return t > 216.0 / 24389 ? std::cbrt(t) : (24389.0 / 27 * t + 16) / 116; };
        double const x = f((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / kWhite[0]);
        double const y = f(0.2126729 * r + 0.7151522 * g + 0.0721750 * b);
        double const z = f((0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / kWhite[2]);
        if (c.r == c.g && c.g == c.b) return {}; // to the last digit: the matrix leaves a trace of color in gray
        auto const hundredths = [](double v) { return int16_t(std::clamp(std::lround(100 * v), -12800L, 12800L)); };
        return {hundredths(500 * (x - y)), hundredths(200 * (y - z))};
    }

    std::optional<Rgb8> ParseHex(std::wstring_view text)
    {
        auto const blank = [](wchar_t c) { return c == L' ' || c == L'\t' || c == L'\r' || c == L'\n' || c == L'\u00A0'; }; // also as it is copied from a page
        while (!text.empty() && blank(text.front())) text.remove_prefix(1);
        while (!text.empty() && blank(text.back())) text.remove_suffix(1);
        if (!text.empty() && text.front() == L'#') text.remove_prefix(1);
        if (text.size() != 6 && text.size() != 3) return {};
        int d[6];
        for (size_t i = 0; i < 6; ++i)
        {
            wchar_t const c = text[text.size() == 6 ? i : i / 2];
            if (c >= L'0' && c <= L'9') d[i] = c - L'0';
            else if (c >= L'a' && c <= L'f') d[i] = c - L'a' + 10;
            else if (c >= L'A' && c <= L'F') d[i] = c - L'A' + 10;
            else return {};
        }
        return Rgb8{uint8_t(16 * d[0] + d[1]), uint8_t(16 * d[2] + d[3]), uint8_t(16 * d[4] + d[5])};
    }

    void TouchPanel::Normalize()
    {
        if (!std::isfinite(paneWidth) || paneWidth < 0) paneWidth = 0;
        paneWidth = std::min(paneWidth, 4000.0);
        size = std::clamp(size, 2, 400);
        for (int32_t* v : {&feather, &strength, &toneFeather, &toneStrength}) *v = std::clamp(*v, 0, 100);
        area = std::clamp(area, 0, 2);
        if (own.size() > kOwnColors) own.resize(kOwnColors);
    }

    void TouchPanel::AddOwn(HintColor c)
    {
        std::erase(own, c);
        own.insert(own.begin(), c);
        if (own.size() > kOwnColors) own.resize(kOwnColors);
    }

    void TouchPanel::RemoveOwn(size_t index)
    {
        if (index < own.size()) own.erase(own.begin() + std::ptrdiff_t(index));
    }

    std::string WriteTouchPanel(TouchPanel const& p)
    {
        std::string o;
        auto const line = [&](char const* key, std::string const& value) { o += std::string("touch_up_") + key + " = " + value + "\n"; };
        auto const yes = [](bool v) { return std::string(v ? "true" : "false"); };
        char width[64];
        auto const end = std::to_chars(width, width + sizeof width, p.paneWidth);
        std::string colors;
        for (HintColor const c : p.own) colors += (colors.empty() ? "" : ";") + ColorText(c);
        line("open", yes(p.open));
        line("pane_width", std::string(width, end.ptr));
        line("color", ColorText(p.color));
        line("colors", colors);
        line("size", std::to_string(p.size));
        line("feather", std::to_string(p.feather));
        line("strength", std::to_string(p.strength));
        line("tone_feather", std::to_string(p.toneFeather));
        line("tone_strength", std::to_string(p.toneStrength));
        line("area", std::to_string(p.area));
        line("show_hints", yes(p.showHints));
        line("colors_open", yes(p.colorsOpen));
        line("whole_open", yes(p.wholeOpen));
        return o;
    }

    bool ReadTouchPanel(TouchPanel& p, std::string_view key, std::string_view v)
    {
        constexpr std::string_view kPrefix = "touch_up_";
        if (key.substr(0, kPrefix.size()) != kPrefix) return false;
        key.remove_prefix(kPrefix.size());
        auto const yes = [&](bool& out) {
            if (v == "true") out = true;
            else if (v == "false") out = false;
        };
        auto const number = [&](int32_t& out, int64_t low, int64_t high) {
            if (int64_t i = 0; WholeNumber(v, i)) out = int32_t(std::clamp(i, low, high));
        };
        if (key == "open") yes(p.open);
        else if (key == "pane_width")
        {
            double d = 0;
            auto const r = std::from_chars(v.data(), v.data() + v.size(), d);
            if (r.ec == std::errc() && r.ptr == v.data() + v.size()) p.paneWidth = d;
        }
        else if (key == "color")
        {
            if (auto const c = ReadColor(v)) p.color = *c;
        }
        else if (key == "colors")
        {
            p.own.clear();
            while (!v.empty())
            {
                size_t const end = v.find(';');
                if (auto const c = ReadColor(v.substr(0, end)); c && p.own.size() < kOwnColors && std::find(p.own.begin(), p.own.end(), *c) == p.own.end())
                    p.own.push_back(*c);
                v = end == std::string_view::npos ? std::string_view{} : v.substr(end + 1);
            }
        }
        else if (key == "size") number(p.size, 2, 400);
        else if (key == "feather") number(p.feather, 0, 100);
        else if (key == "strength") number(p.strength, 0, 100);
        else if (key == "tone_feather") number(p.toneFeather, 0, 100);
        else if (key == "tone_strength") number(p.toneStrength, 0, 100);
        else if (key == "area") number(p.area, 0, 2);
        else if (key == "show_hints") yes(p.showHints);
        else if (key == "colors_open") yes(p.colorsOpen);
        else if (key == "whole_open") yes(p.wholeOpen);
        else return false;
        return true;
    }
}
