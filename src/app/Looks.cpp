#include "pch.h"
#include "Looks.h"

#include <winrt/Windows.UI.ViewManagement.h>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using Windows::UI::Color;

namespace srup_app
{
    namespace
    {
        // The seven shades that Windows makes of an accent color, and WinUI takes: in the dark theme it fills with light2 under black text and
        // writes links in light3, in the light one with dark1 under white text and dark2. `strong` is for Ink, which fills with one color under
        // white text in both themes; 0: it takes the shades too. Each text has 5:1 or more on its color.
        struct Shades
        {
            uint32_t light3, light2, light1, base, dark1, dark2, dark3, strong;
        };
        constexpr Shades kShades[] = {
            {},                                                                                     // Windows: none of ours
            {0xFFB3AE, 0xFF7A74, 0xF24A47, 0xDC1F26, 0xB5121B, 0x7F0A11, 0x450307, 0xDB0A16}, // Red
            {0x99EBFF, 0x4CC2FF, 0x0091F8, 0x0078D4, 0x0067C0, 0x003E92, 0x001A68, 0x0070C9}, // Blue: Windows' own shades
            {0x9BE8E8, 0x45CDCF, 0x12A5A9, 0x038387, 0x00696D, 0x004A4D, 0x002628, 0x007A7F}, // Teal
            {0xE0E0E0, 0xBDBDBD, 0x919191, 0x737373, 0x5C5C5C, 0x3B3B3B, 0x1C1C1C, 0},        // Gray: no color at all beside a photo
        };
        constexpr uint32_t kInkDark = 0x050505, kInkLight = 0xFFFFFF; // the window itself

        Color ColorOf(uint32_t rgb)
        {
            return {255, static_cast<uint8_t>(rgb >> 16), static_cast<uint8_t>(rgb >> 8), static_cast<uint8_t>(rgb)};
        }

        void Brushes(ResourceDictionary const& to, uint32_t rgb, std::initializer_list<wchar_t const*> keys)
        {
            for (wchar_t const* key : keys) to.Insert(box_value(key), Media::SolidColorBrush(ColorOf(rgb)));
        }

        // A text field that is off would look as if it were on: its state is lost when the theme changes twice at once.
        void DisabledAgain(DependencyObject const& in)
        {
            if (auto const box = in.try_as<Controls::TextBox>(); box && !box.IsEnabled())
            {
                VisualStateManager::GoToState(box, L"Normal", false);
                VisualStateManager::GoToState(box, L"Disabled", false);
                return;
            }
            for (int32_t i = 0, n = Media::VisualTreeHelper::GetChildrenCount(in); i < n; ++i) DisabledAgain(Media::VisualTreeHelper::GetChild(in, i));
        }

        constexpr wchar_t kMark[] = L"SrupLook"; // finds the dictionary again

        ResourceDictionary Colors(bool ink, Accent accent)
        {
            ResourceDictionary all, dark, light;
            all.Insert(box_value(kMark), box_value(true));
            if (accent != Accent::Windows)
            {
                Shades const& s = kShades[static_cast<size_t>(accent)];
                uint32_t const strong = ink ? s.strong : 0;
                auto const color = [&all](wchar_t const* key, uint32_t rgb) { all.Insert(box_value(key), box_value(ColorOf(rgb))); };
                color(L"SystemAccentColor", strong ? strong : s.base);
                color(L"SystemAccentColorLight1", strong ? strong : s.light1);
                color(L"SystemAccentColorLight2", strong ? strong : s.light2);
                color(L"SystemAccentColorLight3", strong ? s.light2 : s.light3);
                color(L"SystemAccentColorDark1", strong ? strong : s.dark1);
                color(L"SystemAccentColorDark2", strong ? s.dark1 : s.dark2);
                color(L"SystemAccentColorDark3", strong ? s.dark2 : s.dark3);
                if (strong)
                {
                    Brushes(dark, 0xFFFFFF,
                            {L"AccentButtonForeground", L"AccentButtonForegroundPointerOver", L"AccentButtonForegroundPressed", L"CheckBoxCheckGlyphForegroundChecked",
                             L"CheckBoxCheckGlyphForegroundCheckedPointerOver", L"CheckBoxCheckGlyphForegroundCheckedPressed", L"ToggleSwitchKnobFillOn",
                             L"ToggleSwitchKnobFillOnPointerOver", L"ToggleSwitchKnobFillOnPressed", L"RadioButtonCheckGlyphFill",
                             L"RadioButtonCheckGlyphFillPointerOver", L"RadioButtonCheckGlyphFillPressed"});
                    // Darker under the pointer: WinUI lets the white window through, and white text would fade.
                    Brushes(light, s.dark1, {L"AccentButtonBackgroundPointerOver"});
                    Brushes(light, s.dark2, {L"AccentButtonBackgroundPressed"});
                    Brushes(light, 0xFFFFFF, {L"AccentButtonForegroundPressed"});
                }
                if (accent == Accent::Red) // a run and a note in red would look like a failure
                {
                    Brushes(dark, 0xC8C8C8, {L"ProgressBarForeground", L"InfoBarInformationalSeverityIconBackground"});
                    Brushes(light, 0x5C5C5C, {L"ProgressBarForeground", L"InfoBarInformationalSeverityIconBackground"});
                }
            }
            if (ink)
            {
                // What is chosen is inverted, whatever the color.
                Brushes(dark, 0xF2F2F2, {L"ToggleButtonBackgroundChecked"});
                Brushes(dark, 0xD6D6D6, {L"ToggleButtonBackgroundCheckedPointerOver"});
                Brushes(dark, 0xADADAD, {L"ToggleButtonBackgroundCheckedPressed"});
                Brushes(dark, 0x050505, {L"ToggleButtonForegroundChecked", L"ToggleButtonForegroundCheckedPointerOver", L"ToggleButtonForegroundCheckedPressed"});
                Brushes(light, 0x141414, {L"ToggleButtonBackgroundChecked"});
                Brushes(light, 0x333333, {L"ToggleButtonBackgroundCheckedPointerOver"});
                Brushes(light, 0x5C5C5C, {L"ToggleButtonBackgroundCheckedPressed"});
                Brushes(light, 0xFFFFFF, {L"ToggleButtonForegroundChecked", L"ToggleButtonForegroundCheckedPointerOver", L"ToggleButtonForegroundCheckedPressed"});
                // The surfaces, in neutral grays: the window, the panes, the empty viewer, the line under it with its labels, the dialogs.
                Brushes(dark, kInkDark, {L"ApplicationPageBackgroundThemeBrush"});
                Brushes(dark, 0x141414, {L"LayerFillColorDefaultBrush", L"ContentDialogBackground"});
                Brushes(dark, 0x0C0C0C, {L"SolidBackgroundFillColorTertiaryBrush"});
                Brushes(dark, 0x1C1C1C, {L"AcrylicBackgroundFillColorDefaultBrush", L"ContentDialogTopOverlay"});
                Brushes(dark, 0x363636, {L"ContentDialogBorderBrush"});
                Brushes(light, kInkLight, {L"ApplicationPageBackgroundThemeBrush", L"ContentDialogTopOverlay"});
                Brushes(light, 0xF4F4F4, {L"LayerFillColorDefaultBrush", L"ContentDialogBackground"});
            }
            // "HighContrast" is empty but needed: without it a contrast theme would take the colors of one of the others.
            all.ThemeDictionaries().Insert(box_value(L"HighContrast"), ResourceDictionary());
            all.ThemeDictionaries().Insert(box_value(L"Dark"), dark);
            all.ThemeDictionaries().Insert(box_value(L"Light"), light);
            return all;
        }
    }

    void PutLook(Look look, Accent accent, bool live)
    {
        auto const merged = Application::Current().Resources().MergedDictionaries();
        uint32_t const before = merged.Size();
        bool const ink = look == Look::Ink, ours = ink || accent != Accent::Windows;
        bool const had = before && merged.GetAt(before - 1).HasKey(box_value(kMark));
        if (ours) merged.Append(Colors(ink, accent));
        // In this order: WinUI's new brushes find the new accent color. The dictionary from before goes last.
        for (uint32_t i = 0; live && i < before; ++i)
            if (merged.GetAt(i).try_as<Controls::XamlControlsResources>()) merged.SetAt(i, Controls::XamlControlsResources());
        if (had) merged.RemoveAt(before - 1);
    }

    void Refresh(FrameworkElement const& element)
    {
        ElementTheme const chosen = element.RequestedTheme();
        element.RequestedTheme(element.ActualTheme() == ElementTheme::Dark ? ElementTheme::Light : ElementTheme::Dark);
        element.RequestedTheme(chosen);
        // Later: until then the change is still under way in them.
        element.DispatcherQueue().TryEnqueue(Microsoft::UI::Dispatching::DispatcherQueuePriority::Low, [weak = make_weak(element)] {
            if (auto const now = weak.get()) DisabledAgain(now);
        });
    }

    Windows::Foundation::IReference<Color> TitleBarColor(Look look, bool dark)
    {
        if (look != Look::Ink || Windows::UI::ViewManagement::AccessibilitySettings().HighContrast()) return nullptr;
        return ColorOf(dark ? kInkDark : kInkLight);
    }

    Color SampleOf(Accent accent)
    {
        if (accent == Accent::Windows)
            return Windows::UI::ViewManagement::UISettings().GetColorValue(Windows::UI::ViewManagement::UIColorType::Accent);
        return ColorOf(kShades[static_cast<size_t>(accent)].base);
    }
}
