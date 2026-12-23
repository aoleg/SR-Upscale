// Colour adapters in the window (Adapters.h): which entry of the Color model list is in use, and the colour step of a
// finished upscale. The step runs on the graphics card, seconds rather than milliseconds, so nothing waits for it with
// the window blocked: in a run it is the last part of each file (OnRunDone), for the picture shown it starts by itself
// as preview tiles do (EnsureColorEstimate), and Save as and Copy wait for it with progress and Cancel (WithColors).
#include "pch.h"
#include "MainWindow.xaml.h"
#include "TextFit.h"

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        std::wstring FileNameOf(std::wstring const& path)
        {
            size_t slash = path.find_last_of(L"\\/");
            return slash == std::wstring::npos ? path : path.substr(slash + 1);
        }
    }

    // ---- the entry in use --------------------------------------------------------------------------------------

    MainWindow::ColorKind MainWindow::SelectedColorKind() const { return ColorKindOf(Ctx().settings.options.colorModel); }

    MainWindow::ColorKind MainWindow::ColorKindOf(std::string const& id) const
    {
        if (!m_colorModels) return ColorKind::None; // the engine is not there yet
        if (id.empty()) return m_colorModels->Entries().empty() ? ColorKind::None : ColorKind::Model; // the first one
        if (m_colorizers && m_colorizers->Find(id)) return ColorKind::Colorizer;
        if (Adapters::Entry const* a = m_adapters ? m_adapters->Find(id) : nullptr)
            return a->info.kind == SRUP_ADAPTER_COLORIZE  ? ColorKind::Adapter
                   : a->info.kind == SRUP_ADAPTER_RESTORE ? ColorKind::Restorer
                                                          : ColorKind::Missing; // a tone adapter is no colour model
        ColorModels::Entry const* model = m_colorModels->Find(id);
        return model && model->id == id ? ColorKind::Model : ColorKind::Missing;
    }

    // The adapter in use: selected, with the 4B model and a card to run on.
    Adapters::Entry const* MainWindow::SelectedAdapter() const
    {
        if (SelectedColorKind() != ColorKind::Adapter || !AdaptersRun()) return nullptr;
        return m_adapters->Find(Ctx().settings.options.colorModel);
    }

    Adapters::Entry const* MainWindow::SelectedRestorer() const
    {
        if (SelectedColorKind() != ColorKind::Restorer || !AdaptersRun()) return nullptr;
        return m_adapters->Find(Ctx().settings.options.colorModel);
    }

    Adapters::Entry const* MainWindow::InstalledTone() const
    {
        if (!m_adapters) return nullptr;
        std::string const& id = Ctx().settings.options.toneModel;
        for (auto const& e : m_adapters->Entries())
            if (e.info.kind == SRUP_ADAPTER_TONE && (id.empty() || id == e.info.id)) return &e;
        return nullptr; // one that is set but not here is never replaced by another
    }

    Adapters::Entry const* MainWindow::ToneAdapter() const
    {
        return Ctx().settings.options.tone && AdaptersRun() ? InstalledTone() : nullptr;
    }

    bool MainWindow::AdaptersRun() const
    {
        ModelFile const* m = SelectedModel();
        return m && m->info.variant == SRUP_VARIANT_4B && ColorizeDevice() >= 0;
    }

    // The name of a colour or tone entry that is not here: as the page has it once that has been read, else its id.
    std::wstring MainWindow::MissingColorName(std::string const& id) const
    {
        DownloadFile const* f = FindDownload(id);
        return f ? PageRowName(*f) : std::wstring(to_hstring(id));
    }

    // The black-and-white measure that Auto weighs, measured now if the picture was prepared without it.
    double MainWindow::BwResidue(ItemWork& w)
    {
        if (w.bwResidue < 0 && w.input)
        {
            EngineApi const& api = Ctx().engine;
            int32_t const iw = api.srup_image_width(w.input.get()), ih = api.srup_image_height(w.input.get());
            w.bwResidue = MeasureBlackAndWhite(api.srup_image_rgb8(w.input.get()), iw, ih, size_t(iw) * 3).residue;
        }
        return w.bwResidue;
    }

    // How much of a restoration of faded colours a picture gets, from a small model or an adapter. An adapter in Auto goes
    // by the first small model, whose rule looks at the photo and not at the model that corrects it.
    double MainWindow::RestoredWeight(UpscaleOptions const& o, ItemWork& w, bool now)
    {
        ColorKind const kind = SelectedColorKind();
        bool const adapter = kind == ColorKind::Restorer;
        if (o.colorRestore == ColorRestoreMode::Never || (kind != ColorKind::Model && !adapter)) return 0;
        if (adapter && !SelectedRestorer()) return 0;
        if (adapter && o.colorRestore == ColorRestoreMode::Always) return 1;
        ColorModels::Entry const* const model = m_colorModels->Find(adapter ? std::string() : o.colorModel);
        if (!model && !adapter) return 0;
        ColorEstimate const* estimate = model ? FindEstimate(w.colors, model->id) : nullptr;
        if (model && !estimate)
        {
            if (!now || !w.input) return -1;
            m_colorModels->PredictAll(w.input.get(), Ctx().settings.threadCount, w.colors);
            estimate = FindEstimate(w.colors, model->id);
        }
        if (estimate) return ColorWeight(o.colorRestore, *estimate);
        if (!adapter) return 0;
        double const residue = BwResidue(w);
        return residue < 0 ? -1 : residue <= kBwResidueMax ? 0 : 1;
    }

    Adapters::Entry const* MainWindow::PassFor(uint64_t id, bool now)
    {
        QueueItem const* item = m_queue.Find(id);
        auto it = m_work.find(id);
        if (!item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end()) return nullptr;
        double const restored = RestoredWeight(OptionsFor(id), it->second, now);
        return restored < 0 ? nullptr : restored > 0 ? SelectedRestorer() : ToneAdapter();
    }

    bool MainWindow::NeedsPass(uint64_t id)
    {
        Adapters::Entry const* const adapter = PassFor(id, true);
        return adapter && !m_work[id].fields.count(adapter->info.id);
    }

    // One step, or none; before the file is prepared, whether it could get one.
    int32_t MainWindow::PassSteps(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        if (!item || item->viewOnly || item->kind != ItemKind::Picture) return 0;
        bool const restorer = SelectedRestorer() && Ctx().settings.options.colorRestore != ColorRestoreMode::Never;
        if (!restorer && !ToneAdapter()) return 0;
        auto it = m_work.find(id);
        if (it == m_work.end() || !it->second.job || RestoredWeight(OptionsFor(id), it->second, false) < 0) return 1;
        return PassFor(id) ? 1 : 0;
    }

    // With Recover tones on, a colorizer is shown the photo healed: its colours are others then.
    std::string MainWindow::ColorKey(uint64_t id, std::string const& colorizer)
    {
        Adapters::Entry const* const pass = PassFor(id);
        return pass && pass->info.kind == SRUP_ADAPTER_TONE ? colorizer + "@" + pass->info.id : colorizer;
    }

    ToneStep MainWindow::ToneStepOf(UpscaleOptions const& o, Engine::Fields const& fields) const
    {
        return {Ctx().engine.srup_tone_apply, fields, o.toneHighlights, o.toneShadows};
    }

    // Whether the picture's upscale is complete and still lacks the colours the settings ask for.
    bool MainWindow::NeedsColoring(uint64_t id)
    {
        Adapters::Entry const* adapter = SelectedAdapter();
        ColorRestoreMode const mode = OptionsFor(id).colorRestore;
        QueueItem const* item = m_queue.Find(id);
        auto it = m_work.find(id);
        if (!adapter || mode == ColorRestoreMode::Never || !item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end()) return false;
        ItemWork& w = it->second;
        if (!w.job || w.job->TilesDone() != w.job->Grid().tile_count || w.chroma.count(ColorKey(id, adapter->info.id))) return false;
        return ColorizeWeight(mode, BwResidue(w)) > 0;
    }

    // The steps the adapters take for a file with the current settings (the pass of one, and the colour step's first pass
    // and every tile), 0 when the file gets none. Before a black-and-white measure is there it counts as one that does.
    int32_t MainWindow::ColorSteps(uint64_t id, srup_grid const* planned)
    {
        Adapters::Entry const* adapter = SelectedAdapter();
        ColorRestoreMode const mode = OptionsFor(id).colorRestore;
        QueueItem const* item = m_queue.Find(id);
        if (!adapter || mode == ColorRestoreMode::Never || !item || item->viewOnly || item->kind != ItemKind::Picture) return PassSteps(id);
        int32_t const pass = PassSteps(id);
        srup_grid const* grid = planned;
        if (auto it = m_work.find(id); it != m_work.end() && it->second.job)
        {
            if (it->second.bwResidue >= 0 && ColorizeWeight(mode, it->second.bwResidue) <= 0) return pass;
            grid = &it->second.job->Grid();
        }
        srup_tiling const tiling = Ctx().settings.tiling == Tiling::Grid1024 ? SRUP_TILING_GRID1024 : SRUP_TILING_FITTED;
        int32_t steps = 0;
        if (grid && Ctx().engine.srup_adapter_step_count(&adapter->info, grid->output_width, grid->output_height, tiling, &steps) == SRUP_OK) return pass + steps;
        return pass + (item->tileCount > 0 ? item->tileCount + 1 : 0); // about as many tiles as the upscale has
    }

    int32_t MainWindow::ColorStepsDone(uint64_t id, int32_t steps)
    {
        auto it = m_work.find(id);
        if (it == m_work.end()) return 0;
        Adapters::Entry const* const pass = PassFor(id);
        int32_t const passed = pass && it->second.fields.count(pass->info.id) ? 1 : 0;
        if (ColorRun const* c = ColoringOf(id)) return std::min(passed + c->done, steps);
        Adapters::Entry const* const adapter = SelectedAdapter();
        return adapter && it->second.chroma.count(ColorKey(id, adapter->info.id)) ? steps : std::min(passed, steps);
    }

    // ---- the colour step ---------------------------------------------------------------------------------------

    MainWindow::ColorRun const* MainWindow::ColoringOf(uint64_t id) const
    {
        for (auto const& c : m_colorings)
            if (c->item == id && !c->pass) return c.get();
        return nullptr;
    }

    MainWindow::ColorRun const* MainWindow::PassOf(uint64_t id) const
    {
        for (auto const& c : m_colorings)
            if (c->item == id && c->pass) return c.get();
        return nullptr;
    }

    bool MainWindow::StepWanted(ColorRun const& c)
    {
        if (c.pass)
        {
            Adapters::Entry const* const adapter = PassFor(c.item);
            return adapter && c.adapter == adapter->info.id;
        }
        auto const& o = Ctx().settings.options;
        return o.colorRestore != ColorRestoreMode::Never && c.adapter == o.colorModel && c.key == ColorKey(c.item, c.adapter);
    }

    bool MainWindow::ColoringWaited() const
    {
        return std::any_of(m_colorings.begin(), m_colorings.end(), [](auto const& c) { return !c->waiters.empty(); });
    }

    // Colours the finished upscale of `id` with the selected adapter; `then` (if set) runs on the UI thread at its end.
    // The colours go to the file's work (ItemWork::chroma). The same step asked for twice runs once.
    void MainWindow::StartColoring(uint64_t id, std::function<void(EngineError const&)> then, bool ofRun)
    {
        Adapters::Entry const* adapter = SelectedAdapter();
        auto it = m_work.find(id);
        // The colours are chosen on the picture with its tones recovered: that pass comes first.
        Adapters::Entry const* const tone = PassFor(id);
        if (!adapter || !m_engine || it == m_work.end() || !it->second.job || (tone && !it->second.fields.count(tone->info.id)))
        {
            EngineError e;
            e.status = SRUP_CANCELLED;
            if (then) then(e);
            return;
        }
        std::shared_ptr<EngineJob> const job = it->second.job;
        std::string const adapterId = adapter->info.id, key = ColorKey(id, adapterId);
        for (auto const& c : m_colorings)
            if (c->item == id && c->job == job && c->key == key && !c->pass)
            {
                if (then) c->waiters.push_back(std::move(then));
                c->ofRun = c->ofRun || ofRun;
                UpdateColoringUi();
                return;
            }
        auto run = std::make_shared<ColorRun>();
        run->item = id;
        run->adapter = adapterId;
        run->key = key;
        run->job = job;
        run->ofRun = ofRun;
        if (then) run->waiters.push_back(std::move(then));

        Engine::ColorizeRequest request;
        request.job = job;
        if (tone) request.tone = it->second.fields[tone->info.id];
        request.adapter = adapter->path;
        request.officialVae = m_catalog.vae.path; // used only when the model runs with Fast VAE
        request.tiling = Ctx().settings.tiling == Tiling::Grid1024 ? SRUP_TILING_GRID1024 : SRUP_TILING_FITTED;
        request.finish = [adapters = m_adapters, path = adapter->path, recipe = std::string(adapter->info.recipe),
                          version = adapter->info.recipe_version](ChromaPlanes& planes) {
            planes.recipe = recipe;
            planes.recipeVersion = version;
            planes.sha256 = adapters->Sha256(path);
        };
        // The picture shown takes its colours tile by tile, those in view first.
        if (id == m_current)
        {
            request.live = run->live = std::make_shared<Engine::LiveChroma>();
            if (HasImage(m_view) && m_shownReduction > 0)
            {
                srup_grid const& g = job->Grid();
                request.focusX = std::clamp(int32_t((m_view.viewW / 2 - m_view.ox) / m_view.zoom / m_shownReduction), 0, g.output_width - 1);
                request.focusY = std::clamp(int32_t((m_view.viewH / 2 - m_view.oy) / m_view.zoom / m_shownReduction), 0, g.output_height - 1);
            }
        }
        Engine::ColorizeCallbacks callbacks;
        callbacks.step = [this, weak = std::weak_ptr<ColorRun>(run)](int32_t done, int32_t total, srup_rect const& changed) {
            auto run = weak.lock();
            if (!run || m_closing || std::find(m_colorings.begin(), m_colorings.end(), run) == m_colorings.end()) return;
            run->done = done;
            run->total = total;
            if (changed.width > 0 && run->item == m_current)
            {
                if (done <= 1) SyncAfter(); // the first pass: the whole picture's
                else OnColorsChanged(changed);
            }
            UpdateColoringUi();
        };
        callbacks.done = [this, run](EngineError const& e, ChromaMap chroma) { OnColored(run, e, chroma); };
        m_colorings.push_back(run);
        run->request = m_engine->Colorize(std::move(request), std::move(callbacks));
        UpdateColoringUi();
    }

    void MainWindow::OnColored(std::shared_ptr<ColorRun> const& run, EngineError const& e, ChromaMap const& chroma)
    {
        if (m_closing) return;
        auto at = std::find(m_colorings.begin(), m_colorings.end(), run);
        if (at == m_colorings.end()) return; // stopped: whoever waited has been told
        m_colorings.erase(at);
        EngineError result = e;
        auto it = m_work.find(run->item);
        bool const kept = it != m_work.end() && it->second.job == run->job;
        if (result.Ok() && chroma && kept) it->second.chroma.insert_or_assign(run->key, chroma);
        else if (result.Ok()) result.status = SRUP_CANCELLED; // its upscale is gone
        if (!result.Ok() && kept) it->second.colorDeclined = run->key; // not again by itself
        if (result.Ok()) RefreshModelMemory();
        else if (result.status == SRUP_E_DEVICE_LOST && !run->ofRun)
        {
            m_modelState = ModelState::NotLoaded; // the engine has unloaded it (a run says so itself: OnRunDone)
            m_loadedModel.clear();
            UpdateModelUi();
        }
        if (run->item == m_current) SyncAfter();
        auto const waiters = std::move(run->waiters);
        run->waiters.clear();
        if (waiters.empty() && !result.Ok() && !result.Cancelled()) ShowMessage(ColoringErrorText(result), InfoBarSeverity::Error);
        for (auto const& fn : waiters) fn(result);
        ReleaseWork(run->item); // kept for this step only, if the window shows another file by now
        UpdateColoringUi();
    }

    // ---- the pass of a tone or restoration adapter --------------------------------------------------------------

    // Runs the pass the settings ask of `id`; `then` (if set) runs on the UI thread at its end. One step on the input,
    // about a second whatever the scale; what it gives goes to the file's work (ItemWork::fields), and from there on every
    // control works without the graphics card. The same pass asked for twice runs once.
    void MainWindow::StartPass(uint64_t id, std::function<void(EngineError const&)> then, bool ofRun)
    {
        Adapters::Entry const* adapter = PassFor(id, true);
        auto it = m_work.find(id);
        if (!adapter || !m_engine || it == m_work.end() || !it->second.input)
        {
            EngineError e;
            e.status = SRUP_CANCELLED;
            if (then) then(e);
            return;
        }
        ItemWork& w = it->second;
        std::string const adapterId = adapter->info.id;
        for (auto const& c : m_colorings)
            if (c->pass && c->item == id && c->adapter == adapterId)
            {
                if (then) c->waiters.push_back(std::move(then));
                c->ofRun = c->ofRun || ofRun;
                UpdateColoringUi();
                return;
            }
        auto run = std::make_shared<ColorRun>();
        run->pass = true;
        run->item = id;
        run->adapter = adapterId;
        run->job = w.job;
        run->ofRun = ofRun;
        run->total = 1;
        if (then) run->waiters.push_back(std::move(then));
        if (!w.overlayInput) w.overlayInput = w.input;

        Engine::FieldsRequest request;
        request.picture = w.input;
        request.adapter = adapter->path;
        request.officialVae = m_catalog.vae.path; // used only when the model runs with Fast VAE
        request.info = adapter->info;
        request.grey = adapter->info.kind == SRUP_ADAPTER_TONE && BwResidue(w) <= kBwResidueMax;
        request.sha256 = [adapters = m_adapters, path = adapter->path] { return adapters->Sha256(path); };
        m_colorings.push_back(run);
        run->request = m_engine->MakeFields(
            std::move(request), [this, run](EngineError const& e, Engine::Fields const& fields) { OnPassDone(run, e, fields); }, &run->fields);
        UpdateColoringUi();
    }

    void MainWindow::OnPassDone(std::shared_ptr<ColorRun> const& run, EngineError const& e, Engine::Fields const& fields)
    {
        if (m_closing) return;
        auto at = std::find(m_colorings.begin(), m_colorings.end(), run);
        if (at == m_colorings.end()) return; // stopped: whoever waited has been told
        m_colorings.erase(at);
        EngineError result = e;
        auto it = m_work.find(run->item);
        if (it == m_work.end() && result.Ok()) result.status = SRUP_CANCELLED;
        if (it != m_work.end())
        {
            if (result.Ok()) it->second.fields.insert_or_assign(run->adapter, fields);
            else if (!result.noModel) it->second.passDeclined = run->adapter; // not again by itself
        }
        if (result.Ok()) RefreshModelMemory();
        else if (result.status == SRUP_E_DEVICE_LOST && !run->ofRun)
        {
            m_modelState = ModelState::NotLoaded; // as in OnColored
            m_loadedModel.clear();
            UpdateModelUi();
        }
        auto const waiters = std::move(run->waiters);
        run->waiters.clear();
        if (waiters.empty() && !result.Ok() && !result.Cancelled()) ShowMessage(ColoringErrorText(result), InfoBarSeverity::Error);
        for (auto const& fn : waiters) fn(result);
        if (run->item == m_current)
        {
            SyncAfter();
            EnsureColorEstimate(m_current); // the colours chosen on what it healed
        }
        ReleaseWork(run->item); // as in OnColored
        UpdateColoringUi();
    }

    // The pass of the picture shown, by itself: with the model loaded and nothing running, before its tiles, and not again
    // after a Cancel or a failure until something is chosen anew.
    void MainWindow::EnsurePass(uint64_t id)
    {
        auto it = m_work.find(id);
        if (m_closing || m_running || m_videoRunning || m_ejected || !m_engine || m_modelState != ModelState::Loaded ||
            !SamePath(m_loadedModel, Ctx().settings.model) || id != m_current || it == m_work.end() || !it->second.job || !it->second.input ||
            it->second.key != JobKey())
            return;
        ItemWork& w = it->second;
        Adapters::Entry const* const adapter = PassFor(id);
        if (!adapter)
        {
            if (RestoredWeight(OptionsFor(id), w, false) < 0) EstimateColors(id); // then here again
            return;
        }
        ColorRun const* const under = PassOf(id);
        if (w.fields.count(adapter->info.id) || w.passDeclined == adapter->info.id || (under && under->adapter == adapter->info.id)) return;
        // Tiles under way already (it was switched on just now): they stop, and go on after it.
        bool const again = m_previewItem == id && m_previewRequest != 0;
        if (again) StopPreview();
        StartPass(id, nullptr);
        if (again) RequestPreview();
    }

    hstring MainWindow::ColoringErrorText(EngineError const& e) const
    {
        switch (e.status)
        {
        case SRUP_E_DEVICE_OUT_OF_MEMORY:
            return StrF(e.pass ? L"MsgPassNoMemory" : L"MsgColoringNoMemory", {FormatBytes(e.neededBytes), FormatBytes(e.freeBytes)});
        case SRUP_E_HOST_OUT_OF_MEMORY: return Str(L"MsgHostMemory");
        case SRUP_E_DEVICE_LOST: return Str(L"MsgDeviceLost");
        default: return StrF(e.pass ? L"MsgPassFailed" : L"MsgColoringFailed", {e.noModel ? std::wstring(Str(L"ErrorNoModel")) : std::wstring(to_hstring(e.message))});
        }
    }

    // Stops the steps `which` picks; whoever waits for one hears that it was cancelled.
    void MainWindow::StopColoring(std::function<bool(ColorRun const&)> const& which)
    {
        std::vector<std::shared_ptr<ColorRun>> stopped;
        for (auto const& c : m_colorings)
            if (which(*c)) stopped.push_back(c);
        if (stopped.empty()) return;
        std::erase_if(m_colorings, [&](auto const& c) { return std::find(stopped.begin(), stopped.end(), c) != stopped.end(); });
        EngineError cancelled;
        cancelled.status = SRUP_CANCELLED;
        for (auto const& c : stopped)
        {
            if (m_engine && c->request) m_engine->Cancel(c->request);
            auto const waiters = std::move(c->waiters);
            c->waiters.clear();
            for (auto const& fn : waiters) fn(cancelled);
        }
        UpdateColoringUi();
    }

    void MainWindow::StopColoring() { StopColoring([](ColorRun const&) { return true; }); }
    void MainWindow::StopColoringOf(uint64_t id) { StopColoring([id](ColorRun const& c) { return c.item == id; }); }

    // Cancel outside a run: the colour steps stop, and do not start again by themselves.
    void MainWindow::CancelColoring()
    {
        for (auto const& c : m_colorings)
            if (auto it = m_work.find(c->item); it != m_work.end())
                (c->pass ? it->second.passDeclined : it->second.colorDeclined) = c->pass ? c->adapter : c->key;
        StopColoring();
        SyncAfter(); // what the picture shown had of them goes
        if (!m_running && !m_videoRunning) RunStatusText().Text(Str(L"RunStatusCancelled"));
    }

    // The colour step of the picture shown, by itself: with the model loaded and nothing running, as preview tiles, and
    // not again after a Cancel or a failure until the adapter is chosen again. While tiles are missing: the overlay.
    void MainWindow::ColorShown()
    {
        if (m_closing || m_running) return;
        EnsurePass(m_current);
        if (!NeedsColoring(m_current) || NeedsPass(m_current)) return EnsureOverlay(m_current); // the pass comes back here
        if (m_videoRunning || m_ejected || !m_engine || m_modelState != ModelState::Loaded || !SamePath(m_loadedModel, Ctx().settings.model) ||
            !CanSaveCurrent())
            return;
        std::string const key = ColorKey(m_current, SelectedAdapter()->info.id);
        if (m_work[m_current].colorDeclined == key) return;
        if (ColorRun const* c = ColoringOf(m_current); c && c->key == key) return;
        EnsureOverlay(m_current); // another adapter chosen: its colours to come, before the step itself
        StartColoring(m_current, nullptr);
    }

    // ---- the colours before they are finished ------------------------------------------------------------------

    // The overlay of the picture shown, asked for before its tiles: the adapter's first pass on the input, well under a
    // second. The viewer lays it over the source and over every tile that comes in, until the colour step.
    void MainWindow::EnsureOverlay(uint64_t id)
    {
        Adapters::Entry const* adapter = SelectedAdapter();
        ColorRestoreMode const mode = OptionsFor(id).colorRestore;
        QueueItem const* item = m_queue.Find(id);
        auto it = m_work.find(id);
        if (m_closing || m_videoRunning || m_ejected || !m_engine || m_modelState != ModelState::Loaded || !SamePath(m_loadedModel, Ctx().settings.model) ||
            !adapter || mode == ColorRestoreMode::Never || id != m_current || !item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end())
            return;
        ItemWork& w = it->second;
        std::string const key = ColorKey(id, adapter->info.id);
        if (!w.job || !w.input || w.key != JobKey() || w.chroma.count(key) || w.overlay.count(key) || w.overlayAsked == key ||
            ColorizeWeight(mode, BwResidue(w)) <= 0)
            return;
        // With Recover tones on: of the picture healed, by a pass queued before this one at the latest.
        Engine::PendingFields tone;
        if (Adapters::Entry const* const pass = PassFor(id))
        {
            if (auto const f = w.fields.find(pass->info.id); f != w.fields.end())
            {
                std::promise<Engine::Fields> ready;
                ready.set_value(f->second);
                tone = ready.get_future().share();
            }
            else if (ColorRun const* const under = PassOf(id); under && under->adapter == pass->info.id) tone = under->fields;
            else return;
        }
        // Tiles under way already (the adapter was chosen just now): they stop, and go on after it.
        bool const again = m_previewItem == id && m_previewRequest != 0;
        if (again) StopPreview();
        w.overlayAsked = key;
        w.overlayPending = true;
        w.overlayInput = w.input;
        m_engine->FirstColors({w.input, adapter->path, m_catalog.vae.path, std::move(tone)}, [this, id, key, input = w.input](EngineError const& e, ChromaMap chroma) {
            auto it = m_work.find(id);
            if (m_closing || it == m_work.end() || it->second.overlayInput != input) return;
            ItemWork& w = it->second;
            if (w.overlayAsked == key)
            {
                w.overlayPending = false;
                if (e.Cancelled() || e.noModel) w.overlayAsked.clear();
            }
            // Only a preview: of a failure the colour step tells.
            if (e.Ok() && chroma) w.overlay.insert_or_assign(key, chroma);
            if (id == m_current) SyncAfter();
        });
        if (again) RequestPreview();
    }

    bool MainWindow::ColorsToCome(uint64_t id, ItemWork& w)
    {
        Adapters::Entry const* adapter = SelectedAdapter();
        ColorRestoreMode const mode = OptionsFor(id).colorRestore;
        if (!adapter || mode == ColorRestoreMode::Never) return false;
        // Not without the pass before it, when that was cancelled or failed.
        if (Adapters::Entry const* const pass = PassFor(id); pass && w.passDeclined == pass->info.id && !w.fields.count(pass->info.id) && !PassOf(id))
            return false;
        std::string const key = ColorKey(id, adapter->info.id);
        return !w.chroma.count(key) && (w.colorDeclined != key || ColoringOf(id)) && ColorizeWeight(mode, BwResidue(w)) > 0;
    }

    bool MainWindow::PreviewColors(uint64_t id, ItemWork const& w, ColorStep& color)
    {
        Adapters::Entry const* adapter = SelectedAdapter();
        if (!adapter) return false;
        std::string const key = ColorKey(id, adapter->info.id);
        if (ColorRun const* c = ColoringOf(id); c && c->live && c->done >= 1 && c->job == w.job && c->key == key && c->live->planes.width > 0)
        {
            color.chroma = ChromaMap(c->live, &c->live->planes);
            color.guard = std::shared_ptr<std::shared_mutex>(c->live, &c->live->mutex);
            return true;
        }
        auto const overlay = w.overlay.find(key);
        if (overlay == w.overlay.end()) return false;
        color.chroma = overlay->second;
        return true;
    }

    std::wstring MainWindow::ColorState(uint64_t id, ItemWork const& w)
    {
        if (ColorReady(id, w)) return L",c";
        ColorStep color;
        if (!PreviewColors(id, w, color)) return {};
        return color.guard ? L",l" + std::to_wstring(ColoringOf(id)->request) : L",o" + std::to_wstring(reinterpret_cast<uintptr_t>(color.chroma.get()));
    }

    // A tile of the shown picture's colours is there.
    void MainWindow::OnColorsChanged(srup_rect const& changed)
    {
        auto it = m_work.find(m_current);
        if (it == m_work.end() || !it->second.job) return;
        if (!m_afterPlain || m_patchesDue != 0) return ComposeAfter(m_current, changed);
        srup_grid const& g = it->second.job->Grid();
        double const fx = double(m_afterPlain->w) / g.output_width, fy = double(m_afterPlain->h) / g.output_height;
        RecolorPart(uint32_t(std::floor(changed.x * fx)), uint32_t(std::floor(changed.y * fy)),
                    std::min(m_afterPlain->w, uint32_t(std::ceil((changed.x + changed.width) * fx))),
                    std::min(m_afterPlain->h, uint32_t(std::ceil((changed.y + changed.height) * fy))));
    }

    // Where no tile is computed yet the "after" side shows the source as it will be: with its tones recovered or its faded
    // colours restored by an adapter, and in the colours to come, a colorizer's or an adapter's overlay. Made on a worker thread; the one before stays until then, unless it is another picture's.
    void MainWindow::SyncAfterSource()
    {
        std::wstring key, place;
        ColorStep color;
        SourceRect region;
        bool pending = false;
        QueueItem const* item = m_queue.Find(m_current);
        auto it = m_work.find(m_current);
        UpscaleOptions const o = OptionsFor(m_current);
        if (m_image && HasImage(m_view) && item && item->kind == ItemKind::Picture && !item->viewOnly && it != m_work.end() &&
            (o.colorRestore != ColorRestoreMode::Never || o.tone))
        {
            ItemWork& w = it->second;
            Adapters::Entry const* const pass = PassFor(m_current);
            auto const made = pass ? w.fields.find(pass->info.id) : w.fields.end();
            void const* fields = nullptr;
            if (made != w.fields.end())
            {
                fields = made->second.get();
                if (pass->info.kind == SRUP_ADAPTER_TONE) color.tone = ToneStepOf(o, made->second);
                else
                {
                    color.restore = Ctx().engine.srup_restore_apply;
                    color.restored = made->second;
                    color.weight = RestoredWeight(o, w, false);
                    color.keepTint = o.keepTint;
                }
            }
            Adapters::Entry const* adapter = o.colorRestore != ColorRestoreMode::Never ? SelectedAdapter() : nullptr;
            ChromaMaps const& maps = adapter ? w.overlay : w.chroma;
            std::string const colorizer = o.colorRestore == ColorRestoreMode::Never ? std::string() : adapter ? std::string(adapter->info.id) : SelectedColorizer();
            if (auto const chroma = colorizer.empty() ? maps.end() : maps.find(ColorKey(m_current, colorizer)); chroma != maps.end())
            {
                color.colorize = Ctx().engine.srup_colorize_apply;
                color.chroma = chroma->second;
                color.weight = ColorizeWeight(o.colorRestore, BwResidue(w));
                color.keepTint = o.keepTint;
            }
            region = PlanInput({m_image->Width(), m_image->Height()}, o).region;
            place = std::to_wstring(m_current) + L"|" + std::to_wstring(reinterpret_cast<uintptr_t>(m_image.get())) + L"|" + std::to_wstring(region.x) + L"," +
                    std::to_wstring(region.y) + L"," + std::to_wstring(region.w) + L"," + std::to_wstring(region.h);
            pending = (adapter && w.overlayPending) || (pass && PassOf(m_current));
            if (color.Active())
                key = place + L"|" + std::to_wstring(reinterpret_cast<uintptr_t>(color.chroma.get())) + L"|" + std::to_wstring(color.weight) + L"|" +
                      std::to_wstring(color.keepTint) + L"|" + std::to_wstring(reinterpret_cast<uintptr_t>(fields)) + L"|" +
                      std::to_wstring(color.tone.highlights) + L"|" + std::to_wstring(color.tone.shadows);
        }
        if (key == m_afterSourceKey || (key.empty() && pending && place == m_afterSourcePlace)) return;
        m_afterSourceKey = key;
        if (key.empty() || place != m_afterSourcePlace)
        {
            m_renderer->SetAfterSource(nullptr, {});
            RequestRender();
        }
        m_afterSourcePlace = place;
        if (key.empty()) return;
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, std::shared_ptr<ImagePyramid const> source, SourceRect region,
           ColorStep color, std::wstring key) -> fire_and_forget {
            co_await resume_background();
            SourceRect placed;
            std::shared_ptr<ImagePyramid> colored = ColorSource(*source, region, color, placed);
            dispatcher.TryEnqueue([weak, colored, placed, key] {
                auto self = weak.get();
                if (!self || self->m_closing || self->m_afterSourceKey != key || !self->m_renderer) return;
                self->m_renderer->SetAfterSource(colored, placed);
                self->RequestRender();
            });
        }(get_weak(), DispatcherQueue(), m_image, region, color, key);
    }

    // Runs `then` once the finished upscale of `id` has its tones and colours: at once when it needs none, else after the
    // adapters' steps (and the model's load, if it is not loaded). Not Ok: cancelled, or why there are none.
    void MainWindow::WithColors(uint64_t id, std::function<void(EngineError const&)> then)
    {
        if (!NeedsPass(id) && !NeedsColoring(id))
        {
            then({});
            return;
        }
        auto again = [this, id, then](EngineError const& e) {
            if (e.Ok()) WithColors(id, then); // the step after it; another adapter may have been chosen meanwhile
            else then(e);
        };
        auto step = [this, id, again] {
            if (NeedsPass(id)) StartPass(id, again);
            else StartColoring(id, again);
        };
        if (m_modelState == ModelState::Loaded && SamePath(m_loadedModel, Ctx().settings.model))
        {
            step();
            return;
        }
        if (!m_running) RunStatusText().Text(Str(L"RunStatusLoading"));
        LoadSelectedModel([this, id, then, step](bool ok) {
            if (ok && (NeedsPass(id) || NeedsColoring(id)))
            {
                step();
                return;
            }
            EngineError e;
            if (!ok)
            {
                e.status = SRUP_E_BUSY; // as the engine thread says it
                e.noModel = true;
            }
            UpdateRunEstimate();
            then(e);
        });
    }

    // The colour step where a run's progress is shown. In a run it is part of that progress.
    void MainWindow::UpdateColoringUi()
    {
        if (m_closing) return;
        UpdateUpscaleUi();
        if (m_running)
        {
            if (m_runItem) RefreshRow(m_runItem);
            UpdateRunProgress();
            return;
        }
        if (m_videoRunning) return;
        ColorRun const* c = m_colorings.empty() ? nullptr : m_colorings.front().get();
        QueueItem const* item = c ? m_queue.Find(c->item) : nullptr;
        RunProgress().IsIndeterminate(false);
        RunProgress().Value(c && c->total > 0 ? double(c->done) / c->total : 0.0);
        if (auto tb = Taskbar())
        {
            tb->SetProgressState(m_hwnd, c ? TBPF_NORMAL : TBPF_NOPROGRESS);
            if (c) tb->SetProgressValue(m_hwnd, ULONGLONG(c->done), ULONGLONG(std::max(1, c->total)));
        }
        if (item) RunStatusText().Text(ColoringText(*c, ShortenMiddle(FileNameOf(item->path), kStatusName)));
        else UpdateRunEstimate();
    }

    // "name: coloring, tile 3 of 9"; before the first tile, the pass over the whole picture. "name: recovering tones".
    hstring MainWindow::ColoringText(ColorRun const& c, std::wstring const& name, std::wstring const& left) const
    {
        if (c.pass)
        {
            Adapters::Entry const* const adapter = m_adapters->Find(c.adapter);
            return StrF(adapter && adapter->info.kind == SRUP_ADAPTER_TONE ? L"RunStatusTones" : L"RunStatusRestoring", {name});
        }
        if (c.total <= 1 || c.done < 1) return StrF(L"RunStatusColoringFirst", {name});
        std::wstring const n = std::to_wstring(c.done - 1), m = std::to_wstring(c.total - 1);
        return left.empty() ? StrF(L"RunStatusColoring", {name, n, m}) : StrF(L"RunStatusColoringLeft", {name, n, m, left});
    }
}
