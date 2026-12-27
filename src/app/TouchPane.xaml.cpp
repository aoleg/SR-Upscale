#include "pch.h"
#include "TouchPane.xaml.h"
#if __has_include("TouchPane.g.cpp")
#include "TouchPane.g.cpp"
#endif

#include "AppContext.h"
#include "SizeSlider.h"
#include "TouchPaneMath.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;
using namespace Windows::Globalization::NumberFormatting;
using Microsoft::UI::Xaml::Automation::AutomationProperties;
using Microsoft::UI::Xaml::Controls::Primitives::ToggleButton;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        constexpr double kDimmed = 0.4; // of what does not get dim by itself

        // The number formatter of the whole-photo sliders: "+16". A box wants one object that writes and reads.
        struct SignedNumber : implements<SignedNumber, INumberFormatter2, INumberParser>
        {
            hstring FormatInt(int64_t v) const { return hstring(SignedText(double(v))); }
            hstring FormatUInt(uint64_t v) const { return hstring(SignedText(double(v))); }
            hstring FormatDouble(double v) const { return hstring(SignedText(v)); }
            Windows::Foundation::IReference<int64_t> ParseInt(hstring const& text) const
            {
                auto const v = ReadSigned(text);
                return v ? Windows::Foundation::IReference<int64_t>(std::llround(*v)) : nullptr;
            }
            Windows::Foundation::IReference<uint64_t> ParseUInt(hstring const& text) const
            {
                auto const v = ReadSigned(text);
                return v && *v >= 0 ? Windows::Foundation::IReference<uint64_t>(uint64_t(std::llround(*v))) : nullptr;
            }
            Windows::Foundation::IReference<double> ParseDouble(hstring const& text) const
            {
                auto const v = ReadSigned(text);
                return v ? Windows::Foundation::IReference<double>(*v) : nullptr;
            }
        };

        bool IsTone(ViewTool t) { return t == ViewTool::Dodge || t == ViewTool::Burn; }

        int32_t TagOf(IInspectable const& element) { return _wtoi(unbox_value<hstring>(element.as<FrameworkElement>().Tag()).c_str()); }

        void Show(UIElement const& element, bool shown) { element.Visibility(shown ? Visibility::Visible : Visibility::Collapsed); }

        void SetName(DependencyObject const& element, hstring const& name)
        {
            if (AutomationProperties::GetName(element) != name) AutomationProperties::SetName(element, name);
        }

        Windows::UI::Color ColorOf(Rgb8 c) { return {255, c.r, c.g, c.b}; }

        // A hint has no lightness, so its swatch shows it on a dark, a middle and a light part of a photo.
        Media::Brush SwatchBrush(HintColor color)
        {
            Media::LinearGradientBrush brush;
            brush.StartPoint({0, 0.5f});
            brush.EndPoint({1, 0.5f});
            double at = 0;
            for (Rgb8 const c : SwatchOf(color))
            {
                Media::GradientStop stop;
                stop.Offset(at);
                stop.Color(ColorOf(c));
                brush.GradientStops().Append(stop);
                at += 0.5;
            }
            return brush;
        }

        // A part of a control's template, by its name.
        FrameworkElement PartOf(DependencyObject const& root, std::wstring_view name)
        {
            int32_t const n = Media::VisualTreeHelper::GetChildrenCount(root);
            for (int32_t i = 0; i < n; ++i)
            {
                auto const child = Media::VisualTreeHelper::GetChild(root, i);
                if (auto const e = child.try_as<FrameworkElement>(); e && e.Name() == name) return e;
                if (auto const found = PartOf(child, name)) return found;
            }
            return nullptr;
        }

        // The text box in a number box is at least 64 wide, and shows a button of 40 to clear it: both too much for boxes of 54.
        void NarrowBox(IInspectable const& box, SizeChangedEventArgs const&)
        {
            auto const input = PartOf(box.as<DependencyObject>(), L"InputBox");
            if (!input) return;
            input.MinWidth(0);
            if (auto const clear = PartOf(input, L"DeleteButton"))
            {
                clear.MinWidth(0);
                clear.Width(0);
            }
        }
    }

    void TouchPane::InitializeComponent()
    {
        TouchPaneT::InitializeComponent();
        m_sizeSlider = MakeSizeSlider();
        AutomationProperties::SetAutomationId(m_sizeSlider, L"TouchSizeSlider");
        AutomationProperties::SetName(m_sizeSlider, Str(L"TouchSizeSliderName"));
        AutomationProperties::SetHelpText(m_sizeSlider, Str(L"TouchSizeSliderHelp"));
        m_sizeSlider.ValueChanged({this, &TouchPane::OnToolSlider});
        Grid::SetColumn(m_sizeSlider, 1);
        TouchSizeRow().Children().InsertAt(1, m_sizeSlider); // before its box, also for the Tab key
        for (NumberBox const& box : Boxes())
        {
            box.NumberFormatter(MakeValueFormatter(0));
            box.SizeChanged(NarrowBox); // its template is there by then
        }
        auto const withSign = make<SignedNumber>();
        for (ToneRow const& row : ToneRows()) row.box.NumberFormatter(withSign);
        // The picker is a window of its own: it would stay when the panel closes.
        RegisterPropertyChangedCallback(UIElement::VisibilityProperty(), [](DependencyObject const& pane, DependencyProperty const&) {
            get_self<TouchPane>(pane.as<SRUpscale::TouchPane>())->TouchPicker().Hide();
        });
        auto const presets = Presets();
        for (size_t i = 0; i < presets.size(); ++i)
        {
            HintPreset const& preset = HintPresets()[i];
            presets[i].Background(SwatchBrush(preset.color));
            ToolTipService::SetToolTip(presets[i], box_value(Str(preset.key)));
        }
    }

    std::array<TouchPane::ToneRow, 8> TouchPane::ToneRows()
    {
        using T = ToneSliders;
        using N = StepName;
        return {{{TouchBrightnessLabel(), TouchBrightnessSlider(), TouchBrightnessFill(), TouchBrightnessValueBox(), &T::brightness, N::Brightness},
                 {TouchContrastLabel(), TouchContrastSlider(), TouchContrastFill(), TouchContrastValueBox(), &T::contrast, N::Contrast},
                 {TouchHighlightsLabel(), TouchHighlightsSlider(), TouchHighlightsFill(), TouchHighlightsValueBox(), &T::highlights, N::Highlights},
                 {TouchShadowsLabel(), TouchShadowsSlider(), TouchShadowsFill(), TouchShadowsValueBox(), &T::shadows, N::Shadows},
                 {TouchSaturationLabel(), TouchSaturationSlider(), TouchSaturationFill(), TouchSaturationValueBox(), &T::saturation, N::Saturation},
                 {TouchVibranceLabel(), TouchVibranceSlider(), TouchVibranceFill(), TouchVibranceValueBox(), &T::vibrance, N::Vibrance},
                 {TouchWarmthLabel(), TouchWarmthSlider(), TouchWarmthFill(), TouchWarmthValueBox(), &T::warmth, N::Warmth},
                 {TouchTintLabel(), TouchTintSlider(), TouchTintFill(), TouchTintValueBox(), &T::tint, N::Tint}}};
    }

    std::array<ToggleButton, 6> TouchPane::Tools()
    {
        return {TouchMoveButton(), TouchFillButton(), TouchBrushButton(), TouchEraserButton(), TouchDodgeButton(), TouchBurnButton()};
    }

    // In the order of HintPresets().
    std::array<ToggleButton, 12> TouchPane::Presets()
    {
        return {TouchGraySwatch(), TouchSkinSwatch(), TouchBrownSwatch(),  TouchOliveSwatch(),  TouchGreenSwatch(), TouchNavySwatch(),
                TouchRedSwatch(),  TouchPinkSwatch(), TouchOrangeSwatch(), TouchYellowSwatch(), TouchBlueSwatch(),  TouchPurpleSwatch()};
    }

    std::array<ToggleButton, kOwnColors> TouchPane::Owns()
    {
        return {TouchOwn1Swatch(), TouchOwn2Swatch(), TouchOwn3Swatch(), TouchOwn4Swatch(), TouchOwn5Swatch()};
    }

    std::array<NumberBox, 12> TouchPane::Boxes()
    {
        return {TouchSizeValueBox(),     TouchFeatherValueBox(),    TouchToneStrengthValueBox(), TouchStrengthValueBox(), TouchBrightnessValueBox(),
                TouchContrastValueBox(), TouchHighlightsValueBox(), TouchShadowsValueBox(),      TouchSaturationValueBox(), TouchVibranceValueBox(),
                TouchWarmthValueBox(),   TouchTintValueBox()};
    }

    // ---- what the window does ----------------------------------------------------------------------------------

    void TouchPane::SetHost(TouchPaneHost* host)
    {
        m_host = host;
        // Before anything is shown: ShowGroups writes down what it finds.
        TouchPanel const& v = m_host->TouchValues();
        TouchColorGroup().IsExpanded(v.colorsOpen);
        TouchWholeGroup().IsExpanded(v.wholeOpen);
        ShowTool();
        ShowValues();
        ShowTones();
        ShowGroups();
    }

    void TouchPane::ShowValues()
    {
        if (!m_host) return;
        if (bool const hints = m_host->TouchValues().showHints; TouchHintsSwitch().IsOn() != hints) TouchHintsSwitch().IsOn(hints);
        ShowNumbers();
        ShowColors();
    }

    void TouchPane::ShowState(TouchPaneState const& state)
    {
        bool const tones = !(state.tones == m_tones);
        if (!tones && m_state && *m_state == state) return;
        if (!m_state || m_state->contents != state.contents)
        {
            IsEnabled(state.contents);
            if (!state.contents) TouchPicker().Hide(); // it would stay open over a panel that does nothing
            double const opacity = state.contents ? 1 : kDimmed;
            std::initializer_list<UIElement> const others = {TouchHintsLabel(),        TouchAreaLabel(),       TouchSizeLabel(), TouchFeatherLabel(),
                                                             TouchToneStrengthLabel(), TouchColorGroupLabel(), TouchColorFill(), TouchColorName(),
                                                             TouchOwnLabel(),          TouchStrengthLabel(),   TouchWholeGroupLabel(), TouchAreaHelp(),
                                                             TouchFillNote(),          TouchColorSummary(),    TouchWholeSummary(),     TouchFlatNote()};
            for (UIElement const& e : others) e.Opacity(opacity);
            for (ToneRow const& row : ToneRows())
            {
                row.label.Opacity(opacity);
                row.fill.Opacity(opacity);
            }
        }
        // The last step back disables its button, and the focus would go on to Redo: another press of the space bar took the step again.
        auto const enable = [&](Button const& button, bool enabled) {
            if (!enabled && button.FocusState() != FocusState::Unfocused) Tools()[size_t(Shown())].Focus(button.FocusState());
            if (button.IsEnabled() != enabled) button.IsEnabled(enabled);
        };
        enable(TouchUndoButton(), state.undo);
        enable(TouchRedoButton(), state.redo);
        enable(TouchResetButton(), state.reset);
        SetName(TouchUndoButton(), state.undoName.empty() ? Str(L"UndoPlain") : hstring(state.undoName));
        SetName(TouchRedoButton(), state.redoName.empty() ? Str(L"RedoPlain") : hstring(state.redoName));
        bool const fill = !m_state || m_state->fill != state.fill, flat = !m_state || m_state->flat != state.flat;
        m_state = state;
        if (fill)
        {
            // What disappears now (the button for the download, or the areas) must not have the focus: it would leave the panel.
            for (Control const& gone : std::initializer_list<Control>{TouchFillDownload(), TouchAreaSmallButton(), TouchAreaMediumButton(), TouchAreaLargeButton()})
                if (gone.FocusState() != FocusState::Unfocused) Tools()[size_t(Shown())].Focus(gone.FocusState());
            ShowTool();
        }
        else if (flat) ShowTool();
        if (!tones) return;
        m_tones = state.tones;
        ShowTones();
    }

    void TouchPane::PickedColor(std::optional<HintColor> color)
    {
        if (color) TakeColor(*color, true);
        else if (m_tool == ViewTool::Pick) ChooseTool(m_before, false);
    }

    void TouchPane::StepBrush(int32_t by, bool feather)
    {
        ViewTool const tool = Shown();
        if (!m_host || !Draws(tool)) return;
        TouchPanel& v = m_host->TouchValues();
        int32_t& value = !feather ? v.size : IsTone(tool) ? v.toneFeather : v.feather;
        int32_t const next = feather ? StepFeather(value, by) : StepSize(value, by);
        if (next == value) return;
        value = next;
        ShowNumbers();
        m_host->TouchBrushChanged();
        m_host->SaveTouchValues();
    }

    bool TouchPane::TakeTypedValue()
    {
        auto const root = XamlRoot();
        auto const focused = root ? Input::FocusManager::GetFocusedElement(root).try_as<TextBox>() : nullptr;
        if (!focused) return false;
        for (NumberBox const& box : Boxes())
        {
            if (PartOf(box, L"InputBox") != focused) continue;
            hstring const typed = focused.Text();
            if (typed == box.Text()) return false;
            box.Text(typed); // reads it as Enter does, and ValueChanged comes at once
            return true;
        }
        return false;
    }

    // ---- the tools and their numbers ---------------------------------------------------------------------------

    void TouchPane::ChooseTool(ViewTool tool, bool byPointer)
    {
        if (tool == ViewTool::Pick && m_tool != ViewTool::Pick) m_before = m_tool;
        bool const another = std::exchange(m_tool, tool) != tool;
        ShowTool(); // also for the same one: the click has taken the mark off its button
        if (another && m_host) m_host->TouchToolChanged(tool, byPointer);
    }

    void TouchPane::ShowTool()
    {
        ViewTool const tool = Shown();
        for (ToggleButton const& button : Tools()) button.IsChecked(TagOf(button) == int32_t(tool));
        TouchPickButton().IsChecked(m_tool == ViewTool::Pick);

        bool const tone = IsTone(tool);
        bool const canFill = !m_state || m_state->fill;
        Show(TouchFillMissing(), tool == ViewTool::Fill && !canFill);
        if (m_state && !m_state->flat.empty()) TouchFlatNote().Text(m_state->flat);
        Show(TouchFlatNote(), m_state && !m_state->flat.empty() && (tool == ViewTool::Brush || (tool == ViewTool::Fill && canFill)));
        Show(TouchAreaRow(), tool == ViewTool::Fill && canFill);
        Show(TouchAreaHelp(), tool == ViewTool::Fill && canFill);
        Show(TouchSizeRow(), Draws(tool));
        Show(TouchFeatherRow(), Draws(tool));
        Show(TouchToneStrengthRow(), tone);
        // "Strength" needs a wider column, and the three sliders stay in line.
        for (ColumnDefinition const& column : {TouchSizeLabelColumn(), TouchFeatherLabelColumn()})
            column.Width(GridLengthHelper::FromPixels(tone ? 76 : 56));

        bool const fits = tool == ViewTool::Move || TakesColor(tool);
        if (fits != m_colorFits)
        {
            m_colorFits = fits; // first: closed by the tool is not closed by the user (ShowGroups)
            TouchColorGroup().IsExpanded(fits && m_host && m_host->TouchValues().colorsOpen);
            TouchColorGroup().IsEnabled(fits);
            ShowGroups();
        }
        ShowNumbers(); // Dodge and Burn have a Feather of their own
    }

    void TouchPane::ShowNumbers()
    {
        if (!m_host) return;
        TouchPanel const& v = m_host->TouchValues();
        m_setting = true;
        // The slider of the size has steps of its own: put to the exact place of its number, an arrow key would never get it away from a small one.
        if (SliderToSize(TouchSizeSlider().Value()) != v.size) TouchSizeSlider().Value(SizeToSlider(v.size));
        TouchSizeValueBox().Value(v.size);
        int32_t const feather = IsTone(Shown()) ? v.toneFeather : v.feather;
        TouchFeatherSlider().Value(feather);
        TouchFeatherValueBox().Value(feather);
        TouchToneStrengthSlider().Value(v.toneStrength);
        TouchToneStrengthValueBox().Value(v.toneStrength);
        TouchStrengthSlider().Value(v.strength);
        TouchStrengthValueBox().Value(v.strength);
        m_setting = false;
        for (ToggleButton const& button : {TouchAreaSmallButton(), TouchAreaMediumButton(), TouchAreaLargeButton()})
            button.IsChecked(TagOf(button) == v.area);
    }

    int32_t& TouchPane::NumberOf(IInspectable const& control)
    {
        TouchPanel& v = m_host->TouchValues();
        if (control == TouchSizeSlider() || control == TouchSizeValueBox()) return v.size;
        if (control == TouchFeatherSlider() || control == TouchFeatherValueBox()) return IsTone(Shown()) ? v.toneFeather : v.feather;
        if (control == TouchStrengthSlider() || control == TouchStrengthValueBox()) return v.strength;
        return v.toneStrength;
    }

    void TouchPane::TakeNumber(IInspectable const& control, int32_t n)
    {
        TouchPanel& v = m_host->TouchValues();
        int32_t& value = NumberOf(control);
        if (value == n) return;
        value = n;
        if (&value == &v.strength) m_host->TouchStrengthChanged();
        else if (&value != &v.toneStrength) m_host->TouchBrushChanged(); // (that of Dodge and Burn is for the next stroke alone)
        m_host->SaveTouchValues();
    }

    void TouchPane::OnToolClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        auto const button = sender.as<ToggleButton>();
        auto const tool = static_cast<ViewTool>(TagOf(button));
        bool const again = tool == ViewTool::Pick && m_tool == tool; // a second click on the eyedropper leaves it
        ChooseTool(again ? m_before : tool, button.FocusState() == FocusState::Pointer);
    }

    void TouchPane::OnToolSlider(IInspectable const& sender, Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_setting || !m_host) return;
        TakeNumber(sender, sender == TouchSizeSlider() ? SliderToSize(e.NewValue()) : int32_t(std::lround(e.NewValue())));
        ShowNumbers();
    }

    void TouchPane::OnToolBox(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_setting || !m_host) return;
        // Not a number, or nothing: the one before comes back.
        if (std::isfinite(e.NewValue())) TakeNumber(box, int32_t(std::lround(std::clamp(e.NewValue(), box.Minimum(), box.Maximum()))));
        Later(&TouchPane::ShowNumbers); // the box finishes its own update first
    }

    void TouchPane::OnAreaClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        if (!m_host) return;
        int32_t& area = m_host->TouchValues().area;
        bool const another = std::exchange(area, TagOf(sender)) != TagOf(sender);
        ShowNumbers(); // also for the same one: the click has taken the mark off
        if (!another) return;
        m_host->TouchAreaChanged();
        m_host->SaveTouchValues();
    }

    void TouchPane::OnFillDownloadClick(IInspectable const&, RoutedEventArgs const&)
    {
        // The dialog gives the focus back to where it was, and this button may be gone by then.
        if (auto const how = TouchFillDownload().FocusState(); how != FocusState::Unfocused) TouchFillButton().Focus(how);
        if (m_host) m_host->TouchFillDownload();
    }

    void TouchPane::OnUndoClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->TouchUndo();
    }

    void TouchPane::OnRedoClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->TouchRedo();
    }

    void TouchPane::OnResetClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->TouchReset();
    }

    void TouchPane::OnHintsToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (!m_host) return;
        bool& shown = m_host->TouchValues().showHints;
        if (shown == TouchHintsSwitch().IsOn()) return; // set by ShowValues
        shown = !shown;
        m_host->TouchHintsShown();
        m_host->SaveTouchValues();
    }

    // ---- hint color --------------------------------------------------------------------------------------------

    void TouchPane::ShowColors()
    {
        if (!m_host) return;
        TouchPanel const& v = m_host->TouchValues();
        auto const show = [&](ToggleButton const& swatch, HintColor color, hstring const& name) {
            bool const chosen = color == v.color;
            swatch.IsChecked(chosen);
            SetName(swatch, chosen ? StrF(L"TouchChosen", {name}) : name);
        };
        hstring current(HexOf(v.color));
        auto const presets = Presets();
        for (size_t i = 0; i < presets.size(); ++i)
        {
            HintPreset const& preset = HintPresets()[i];
            hstring const name = Str(preset.key);
            show(presets[i], preset.color, name);
            if (preset.color == v.color) current = name;
        }
        auto const owns = Owns();
        for (size_t i = 0; i < owns.size(); ++i)
        {
            Show(owns[i], i < v.own.size());
            if (i >= v.own.size()) continue;
            std::wstring const hex = HexOf(v.own[i]);
            owns[i].Background(SwatchBrush(v.own[i]));
            ToolTipService::SetToolTip(owns[i], box_value(hex));
            show(owns[i], v.own[i], StrF(L"TouchOwnNamed", {std::to_wstring(i + 1), hex}));
        }
        TouchColorFill().Background(SwatchBrush(v.color));
        TouchColorName().Text(current);
        SetName(TouchColorBar(), StrF(L"TouchColorNamed", {current}));
    }

    void TouchPane::TakeColor(HintColor color, bool byPointer)
    {
        if (!m_host) return;
        bool const another = !(std::exchange(m_host->TouchValues().color, color) == color);
        ShowColors();                                                 // also for the same one: the click has taken the mark off
        if (m_tool == ViewTool::Pick) ChooseTool(m_before, byPointer); // there is a color now, wherever it came from
        m_host->TouchColorChosen();
        if (another) m_host->SaveTouchValues();
    }

    void TouchPane::OnHoldClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->TouchHoldChanged(TouchHoldButton().IsChecked().GetBoolean());
    }

    void TouchPane::OnPresetClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        TakeColor(HintPresets()[size_t(TagOf(sender))].color, sender.as<Control>().FocusState() == FocusState::Pointer);
    }

    void TouchPane::OnOwnClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        size_t const i = size_t(TagOf(sender));
        if (!m_host || i >= m_host->TouchValues().own.size()) return;
        HintColor const color = m_host->TouchValues().own[i];
        TakeColor(color, sender.as<Control>().FocusState() == FocusState::Pointer);
    }

    // A right-click, the menu key and Shift+F10, a long touch.
    void TouchPane::OnOwnContextRequested(UIElement const& sender, Input::ContextRequestedEventArgs const& e)
    {
        e.Handled(true);
        m_menuOwn = TagOf(sender);
        auto const menu = TouchOwnRow().Resources().Lookup(box_value(L"OwnColorMenu")).as<MenuFlyout>();
        Windows::Foundation::Point at{};
        if (e.TryGetPosition(sender, at)) menu.ShowAt(sender, at);
        else menu.ShowAt(sender.as<FrameworkElement>());
    }

    void TouchPane::OnRemoveOwnClick(IInspectable const&, RoutedEventArgs const&) { RemoveOwn(m_menuOwn); }

    void TouchPane::OnOwnKeyDown(IInspectable const& sender, Input::KeyRoutedEventArgs const& e)
    {
        if (e.Key() != Windows::System::VirtualKey::Delete) return;
        e.Handled(true);
        RemoveOwn(TagOf(sender));
    }

    // The color that is chosen stays, also when it was this one.
    void TouchPane::RemoveOwn(int32_t index)
    {
        if (!m_host || index < 0) return;
        TouchPanel& v = m_host->TouchValues();
        v.RemoveOwn(size_t(index));
        // The colors behind it move up. The focus goes there first: out of a button that disappears it would leave the panel.
        size_t const left = v.own.size();
        Control const next = left == 0 ? TouchAddColorButton().as<Control>() : Owns()[std::min(size_t(index), left - 1)].as<Control>();
        next.Focus(FocusState::Programmatic);
        ShowColors();
        m_host->SaveTouchValues();
    }

    // ---- the picker --------------------------------------------------------------------------------------------

    void TouchPane::OnAddColorClick(IInspectable const&, RoutedEventArgs const&) { TouchPicker().ShowAt(TouchAddColorButton()); }

    void TouchPane::OnPickerOpening(IInspectable const&, IInspectable const&)
    {
        if (m_host) m_picked = m_host->TouchValues().color;
        ShowPicked(true, true);
    }

    void TouchPane::ShowPicked(bool field, bool text)
    {
        TouchPickedFill().Background(SwatchBrush(m_picked));
        TouchPickerAddButton().IsEnabled(true);
        if (field)
        {
            m_fieldShown = ColorOf(BrightestOf(m_picked));
            TouchSpectrum().Color(*m_fieldShown);
        }
        if (text)
        {
            m_hexShown = hstring(HexOf(m_picked));
            TouchHexBox().Text(*m_hexShown);
        }
    }

    void TouchPane::OnSpectrumChanged(Primitives::ColorSpectrum const&, ColorChangedEventArgs const& e)
    {
        Windows::UI::Color const c = e.NewColor();
        if (m_fieldShown && *m_fieldShown == c) return;
        m_fieldShown.reset();
        m_picked = HintOf({c.R, c.G, c.B});
        ShowPicked(false, true);
    }

    void TouchPane::OnHexChanged(IInspectable const&, TextChangedEventArgs const&)
    {
        hstring const text = TouchHexBox().Text();
        if (m_hexShown && *m_hexShown == text) return;
        m_hexShown.reset();
        auto const color = ParseHex(text);
        TouchPickerAddButton().IsEnabled(color.has_value());
        if (!color) return;
        m_picked = HintOf(*color);
        ShowPicked(true, false);
    }

    void TouchPane::OnHexKeyDown(IInspectable const&, Input::KeyRoutedEventArgs const& e)
    {
        if (e.Key() != Windows::System::VirtualKey::Enter) return;
        e.Handled(true);
        if (TouchPickerAddButton().IsEnabled()) AddPicked();
    }

    void TouchPane::OnPickerAddClick(IInspectable const&, RoutedEventArgs const&) { AddPicked(); }

    void TouchPane::OnPickerCancelClick(IInspectable const&, RoutedEventArgs const&) { TouchPicker().Hide(); }

    void TouchPane::AddPicked()
    {
        TouchPicker().Hide();
        if (!m_host) return;
        m_host->TouchValues().AddOwn(m_picked);
        TakeColor(m_picked, false);
        m_host->SaveTouchValues();
    }

    // ---- whole photo -------------------------------------------------------------------------------------------

    void TouchPane::ShowTones()
    {
        m_setting = true;
        for (ToneRow const& row : ToneRows())
        {
            int32_t const n = m_tones.*row.value;
            row.slider.Value(n);
            row.box.Value(n);
            ShowFill(row);
        }
        m_setting = false;
        TouchAutoLevelsButton().IsChecked(m_tones.autoLevels);
        TouchWholeSummary().Text(TouchWholeGroup().IsExpanded() ? hstring() : Str(m_tones == ToneSliders{} ? L"TouchNotChanged" : L"TouchChanged"));
    }

    void TouchPane::ShowFill(ToneRow const& row)
    {
        SliderFill const f = MiddleFill(m_tones.*row.value, row.slider.Minimum(), row.slider.Maximum(), row.slider.ActualWidth());
        row.fill.Margin({f.left, 0, 0, 0});
        row.fill.Width(f.width);
    }

    // The window may refuse a change: it then says so with ShowState, and ShowTones after this puts the controls back.
    void TouchPane::TakeTone(ToneRow const& row, int32_t n, bool atOnce)
    {
        if (!m_host || m_tones.*row.value == n) return;
        m_tones.*row.value = n;
        m_host->TouchTonesChanged(m_tones, row.name, atOnce);
    }

    void TouchPane::OnToneSlider(IInspectable const& sender, Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_setting || !m_host) return;
        for (ToneRow const& row : ToneRows())
            if (row.slider == sender) TakeTone(row, int32_t(std::lround(e.NewValue())), false);
        ShowTones();
    }

    void TouchPane::OnToneSliderSized(IInspectable const& sender, SizeChangedEventArgs const&)
    {
        for (ToneRow const& row : ToneRows())
            if (row.slider == sender) ShowFill(row);
    }

    void TouchPane::OnToneBox(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_setting || !m_host) return;
        if (std::isfinite(e.NewValue()))
            for (ToneRow const& row : ToneRows())
                if (row.box == box) TakeTone(row, int32_t(std::lround(std::clamp(e.NewValue(), box.Minimum(), box.Maximum()))), false);
        Later(&TouchPane::ShowTones);
    }

    void TouchPane::OnToneLabelDoubleTapped(IInspectable const& sender, Input::DoubleTappedRoutedEventArgs const& e)
    {
        e.Handled(true);
        if (m_state && !m_state->contents) return; // a text block is never disabled itself
        for (ToneRow const& row : ToneRows())
            if (row.label == sender) TakeTone(row, 0, true);
        ShowTones();
    }

    void TouchPane::OnAutoLevelsClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (!m_host) return;
        m_tones.autoLevels = !m_tones.autoLevels;
        m_host->TouchTonesChanged(m_tones, StepName::AutoLevels, true);
        ShowTones();
    }

    // ---- the groups --------------------------------------------------------------------------------------------

    // Notes which groups are open, and gives the header of a closed one its summary.
    void TouchPane::ShowGroups()
    {
        if (!m_host) return;
        TouchPanel& v = m_host->TouchValues();
        bool const colors = m_colorFits ? TouchColorGroup().IsExpanded() : v.colorsOpen, whole = TouchWholeGroup().IsExpanded();
        TouchColorSummary().Text(m_colorFits ? hstring() : Str(L"TouchNotForTool"));
        Show(TouchAutoLevelsButton(), whole); // the summary has its place in the header of the closed group
        ShowTones();
        if (colors == v.colorsOpen && whole == v.wholeOpen) return;
        v.colorsOpen = colors;
        v.wholeOpen = whole;
        m_host->SaveTouchValues();
    }

    void TouchPane::OnGroupExpanding(Expander const&, ExpanderExpandingEventArgs const&)
    {
        if (m_host) Later(&TouchPane::ShowGroups); // Expanding comes before IsExpanded says so
    }

    void TouchPane::OnGroupCollapsed(Expander const&, ExpanderCollapsedEventArgs const&)
    {
        if (m_host) Later(&TouchPane::ShowGroups);
    }

    void TouchPane::Later(void (TouchPane::*what)())
    {
        DispatcherQueue().TryEnqueue([weak = get_weak(), what] {
            if (auto const self = weak.get()) (self.get()->*what)();
        });
    }
}
