// The sizes in the window: Input size (InputSize.h), the most that goes in; Output size (OutputSize.h), the last step of what is saved and copied; and Auto
// of Scale, which gives each photo the scale that reaches it.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "Gpus.h"
#include "ImageInfo.h"
#include "InputSize.h"
#include "OutputSize.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    // ---- in effect ---------------------------------------------------------------------------------------------

    UpscaleOptions MainWindow::Asked(bool simple) const
    {
        UpscaleOptions o = simple ? SimpleOptions(Ctx().settings.options) : Ctx().settings.options;
        o.scaleAuto = o.scaleAuto && !o.twice && o.output.Numbered() && o.resize.mode != ResizeMode::Auto; // (16x: until it is pressed again)
        return o;
    }

    UpscaleOptions MainWindow::Resolved(uint64_t id, UpscaleOptions o, bool simple) const
    {
        if (o.resize.mode == ResizeMode::Auto) o.output.mode = OutputMode::Upscaled, o.trueSize = false; // (the result is its bucket)
        o = WithTrueSize(id, std::move(o), simple);
        if (!o.scaleAuto || id == 0 || IsVideo(id)) return o;
        auto const known = m_sizeById.find(id);
        o.scale = known == m_sizeById.end() ? 0 : ScaleFor(id, known->second, o); // 0: not known yet (PrepareJob waits for it)
        return o;
    }

    // With True size this is right once the photo is measured: PrepareJob waits for that.
    int32_t MainWindow::ScaleFor(uint64_t id, PixelSize source, UpscaleOptions const& o) const
    {
        int32_t can = 0;
        ModelFile const* const model = SelectedModel();
        for (int32_t const scale : {1, 2, 4})
            if (!model || SupportsScale(model->info, scale)) can |= scale;
        return source.w == 0 ? 4 : PickScale(PlanFor(id, source, o).input, o.output, can);
    }

    void MainWindow::ReadSizeFirst(uint64_t id, std::function<void(bool)> then)
    {
        QueueItem const* const item = m_queue.Find(id);
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, std::wstring path, std::function<void(bool)> then) -> fire_and_forget {
            co_await resume_background();
            PixelSize const size = ReadImageSize(path);
            dispatcher.TryEnqueue([weak, id, size, then = std::move(then)]() mutable {
                auto const self = weak.get();
                if (!self || self->m_closing) return;
                self->m_sizeById.try_emplace(id, size);
                self->PrepareJob(id, std::move(then));
            });
        }(get_weak(), DispatcherQueue(), id, item->path, std::move(then));
    }

    // ---- the result --------------------------------------------------------------------------------------------

    PixelSize MainWindow::SavedSize(ItemWork const& w, OutputSettings const& out)
    {
        if (w.automatic || !w.job || !w.source) return {};
        srup_grid const &g = w.job->Grid(), &in = FirstJob(w)->Grid();
        EngineApi const& api = Ctx().engine;
        PixelSize const made{uint32_t(g.output_width), uint32_t(g.output_height)}, source{uint32_t(api.srup_image_width(w.source.get())), uint32_t(api.srup_image_height(w.source.get()))};
        PixelSize const to = OutputOf(source, out, {uint32_t(in.width), uint32_t(in.height)}, w.options.twice ? 16 : w.options.scale);
        return to == made ? PixelSize{} : to;
    }

    PixelSize MainWindow::SavedSize(InputPlan const& plan, PixelSize source, UpscaleOptions const& o)
    {
        if (plan.automatic || o.output.mode == OutputMode::Upscaled) return {};
        return OutputOf(source, o.output, plan.input, o.twice ? 16 : o.scale);
    }

    // ---- on screen ---------------------------------------------------------------------------------------------

    void MainWindow::UpdateInputUi()
    {
        bool const was = std::exchange(m_loading, true);
        auto const& r = Ctx().settings.options.resize;
        InputSizeCombo().SelectedIndex(static_cast<int32_t>(std::find(std::begin(kInputModes), std::end(kInputModes), r.mode) - std::begin(kInputModes)));
        bool const both = r.mode == ResizeMode::WidthAndHeight, one = InputLimited(r) && !both, area = r.mode == ResizeMode::Area;
        InputSizeBox().Visibility(one ? Visibility::Visible : Visibility::Collapsed);
        Grid::SetColumnSpan(InputSizeCombo(), one ? 1 : 2); // side by side
        InputBothRow().Visibility(both ? Visibility::Visible : Visibility::Collapsed);
        // What is being typed stays while something else brings the panel up to date.
        auto const show = [](NumberBox const& box, int32_t n) {
            if (box.Value() != n) box.Value(n);
        };
        if (one)
        {
            InputSizeBox().Minimum(area ? kLeastLimit : 16);
            InputSizeBox().Maximum(area ? kMostLimit : 65536);
            show(InputSizeBox(), area ? r.area : r.mode == ResizeMode::Height ? r.height : r.width);
            ToolTipService::SetToolTip(InputSizeBox(), area ? box_value(Str(L"OutputAreaTip")) : nullptr);
            Automation::AutomationProperties::SetHelpText(InputSizeBox(), area ? Str(L"OutputAreaTip") : hstring());
        }
        if (both) show(InputWidthBox(), r.width), show(InputHeightBox(), r.height);
        hstring const tip = Str(L"InputSizeTip");
        ToolTipService::SetToolTip(InputSizeRow(), box_value(tip));
        Automation::AutomationProperties::SetHelpText(InputSizeCombo(), tip);
        m_loading = was;
    }

    // Under the row: what goes in, where that is less than the file, whoever decided it. (Training buckets crop.)
    void MainWindow::ShowInput(QueueItem const* item, PixelSize source, InputPlan const& plan)
    {
        hstring text;
        if (item && source.w && item->kind == ItemKind::Picture && !item->viewOnly && !plan.automatic && plan.input != source)
        {
            UpscaleOptions const o = StillOptions(item->id);
            auto const dim = [](PixelSize p) { return std::to_wstring(p.w) + L" x " + std::to_wstring(p.h); };
            if (!o.trueSize || o.resize.keep > 0 || MeasureOf(item->id)) text = StrF(L"InputSizeLess", {dim(source), dim(plan.input)}); // (else not before the photo is measured)
        }
        if (InputSizeText().Text() != text) InputSizeText().Text(text);
        InputSizeText().Visibility(text.empty() ? Visibility::Collapsed : Visibility::Visible);
    }

    int32_t MainWindow::FirstArea() const
    {
        uint64_t card = 0;
        for (int32_t const index : ChosenGpus().devices)
            for (GpuInfo const& g : m_gpus)
                if (g.index == index && (card == 0 || g.totalBytes < card)) card = g.totalBytes;
        return AutoLimit(card, ReadHostMemory().total);
    }

    int32_t MainWindow::TakeSize(NumberBox const& box, NumberBoxValueChangedEventArgs const& e, int32_t was, SizeKind kind, bool print)
    {
        double const v = e.NewValue();
        int32_t const arrow = std::isfinite(v) ? SizeArrow(e.OldValue(), v) : 0;
        int32_t const n = arrow ? NextSize(kind, print, was, arrow > 0) : std::isfinite(v) ? static_cast<int32_t>(std::clamp(std::round(v), box.Minimum(), box.Maximum())) : was;
        bool const loading = std::exchange(m_loading, true);
        if (v != n) box.Value(n);
        m_loading = loading;
        return n;
    }

    void MainWindow::OnInputSizeChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        auto& r = Ctx().settings.options.resize;
        bool const second = box == InputHeightBox();
        int32_t& field = r.mode == ResizeMode::Area ? r.area : second || r.mode == ResizeMode::Height ? r.height : r.width;
        int32_t const to = TakeSize(box, e, field, r.mode != ResizeMode::WidthAndHeight ? SizeKindOf(r.mode) : second ? SizeKind::Short : SizeKind::Long, false);
        if (std::exchange(field, to) == to) return;
        UpdateResizeUi();
        UpdateSmallFacesUi();
        OnJobOptionsChanged();
    }

    void MainWindow::UpdateOutputUi()
    {
        auto const& s = Ctx().settings;
        auto const& o = s.options;
        bool const was = std::exchange(m_loading, true);
        bool const buckets = Asked(!s.advanced).resize.mode == ResizeMode::Auto, area = o.output.mode == OutputMode::Area;
        OutputModeCombo().SelectedIndex(static_cast<int32_t>(o.output.mode));
        OutputModeCombo().IsEnabled(!buckets);
        hstring const tip = buckets ? Str(L"NotWithBuckets") : Str(L"OutputSizeTip");
        ToolTipService::SetToolTip(OutputSizeRow(), box_value(tip));
        Automation::AutomationProperties::SetHelpText(OutputModeCombo(), tip);
        OutputNumberRow().Visibility(o.output.Numbered() ? Visibility::Visible : Visibility::Collapsed);
        OutputNumberBox().IsEnabled(!buckets);
        ScaleAutoButton().IsEnabled(!buckets);
        ScaleAutoButton().IsChecked(o.scaleAuto && !o.twice && o.output.Numbered() && !buckets);

        // What is being typed stays while something else brings the panel up to date.
        if (int32_t const n = o.output.Number(); OutputNumberBox().Value() != n) OutputNumberBox().Value(n);
        ToolTipService::SetToolTip(OutputNumberBox(), area ? box_value(Str(L"OutputAreaTip")) : nullptr);
        Automation::AutomationProperties::SetHelpText(OutputNumberBox(), area ? Str(L"OutputAreaTip") : hstring());
        m_loading = was;
    }

    // Under the rows only what is not as it was asked for.
    void MainWindow::ShowOutput(QueueItem const* item, PixelSize source, InputPlan const& plan)
    {
        UpscaleOptions const o = StillOptions(item ? item->id : 0);
        bool const photo = item && item->kind == ItemKind::Picture && !item->viewOnly && source.w, sized = photo && o.output.Numbered();
        if (o.scaleAuto) UpdateSmallFacesUi(); // each photo has its own scale
        hstring text, more;
        // (with True size not before the photo is measured)
        if ((sized || (photo && o.output.mode == OutputMode::Original)) && !(o.trueSize && !MeasureOf(item->id) && o.resize.keep <= 0))
        {
            PixelSize const saved = SavedSize(plan, source, o);
            if (sized ? !Reaches(plan.input, o.twice ? 16 : o.scale, o.output) : saved != source)
            {
                text = StrF(L"OutputOnly", {std::to_wstring(saved.w) + L" x " + std::to_wstring(saved.h)});
                if (sized && o.scale < 4 && !o.twice && !o.scaleAuto) more = Str(L"OutputOnlyTip");
            }
        }
        OutputText().Text(text);
        OutputText().Visibility(text.empty() ? Visibility::Collapsed : Visibility::Visible);
        ToolTipService::SetToolTip(OutputText(), more.empty() ? nullptr : box_value(more));
        hstring const tip = o.scaleAuto && sized && o.scale > 0 ? StrF(L"ScaleAutoTipHere", {std::to_wstring(o.scale)}) : Str(L"ScaleAutoTip");
        ToolTipService::SetToolTip(ScaleAutoButton(), box_value(tip));
        Automation::AutomationProperties::SetName(ScaleAutoButton(), tip);
    }

    void MainWindow::OnScaleAutoClick(IInspectable const&, RoutedEventArgs const&)
    {
        auto& o = Ctx().settings.options;
        bool const was = std::exchange(o.scaleAuto, true) && !o.twice;
        o.twice = false;
        UpdateScaleButtons(); // (a click on the one that is chosen leaves it chosen)
        UpdateResizeUi();
        if (was) return;
        m_scaleNote.clear();
        UpdateModelStatus();
        UpdateSmallFacesUi();
        OnJobOptionsChanged();
    }

    void MainWindow::OnOutputNumberChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        auto& out = Ctx().settings.options.output;
        int32_t& field = out.mode == OutputMode::Area ? out.area : out.pixels;
        int32_t const to = TakeSize(box, e, field, SizeKindOf(out.mode), true);
        if (std::exchange(field, to) == to) return;
        UpdateResizeUi();
        UpdateSmallFacesUi();
        OnJobOptionsChanged();
    }
}
