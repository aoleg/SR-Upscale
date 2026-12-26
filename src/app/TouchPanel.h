// What the Touch-up panel remembers from start to start, and its colors: a hint is an a* and a b*, never a lightness. Plain C++.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace srup_app
{
    struct HintColor // in hundredths, -12800..12800, as TouchAction has them
    {
        int16_t a = 0, b = 0;
        bool operator==(HintColor const&) const = default;
    };
    struct Rgb8
    {
        uint8_t r = 0, g = 0, b = 0;
        bool operator==(Rgb8 const&) const = default;
    };

    struct HintPreset
    {
        wchar_t const* key; // of its name in the text resources
        HintColor color;
    };
    std::array<HintPreset, 12> const& HintPresets();

    // The color on a dark, a middle and a light part of a photo: the stops of a swatch.
    std::array<Rgb8, 3> SwatchOf(HintColor color);
    // The middle one, as the color is written: "#8B8556".
    std::wstring HexOf(HintColor color);
    HintColor HintOf(Rgb8 color); // what is left of a color without its lightness
    // "#8B8556", "8b8556" and "#fa0", with blanks around it. nullopt: no color.
    std::optional<Rgb8> ParseHex(std::wstring_view text);

    inline constexpr size_t kOwnColors = 5;

    struct TouchPanel
    {
        bool open = false;
        double paneWidth = 0; // in effective pixels; 0: the default
        HintColor color{-500, 2600}; // Olive
        std::vector<HintColor> own;  // "Your colors", the newest first
        int32_t size = 60;           // on the screen, of all tools
        int32_t feather = 50, strength = 100;        // Brush; the Eraser has its feather
        int32_t toneFeather = 70, toneStrength = 30; // Dodge, Burn
        int32_t area = 1;                            // Fill: 0 small, 1 medium, 2 large
        bool showHints = true;
        bool colorsOpen = true, wholeOpen = true; // the two groups
        bool operator==(TouchPanel const&) const = default;

        void Normalize();
        void AddOwn(HintColor c);    // first; the same one is not there twice, and the sixth goes
        void RemoveOwn(size_t index);
    };
    // Lines of the settings file, "touch_up_...". Read: false when the key is not one of these; a value that is none changes nothing.
    std::string WriteTouchPanel(TouchPanel const& p);
    bool ReadTouchPanel(TouchPanel& p, std::string_view key, std::string_view value);
}
