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
        if (m_adapters && m_adapters->Find(id)) return ColorKind::Adapter;
        ColorModels::Entry const* model = m_colorModels->Find(id);
        return model && model->id == id ? ColorKind::Model : ColorKind::Missing;
    }

    // The adapter in use: selected, with the 4B model and a card to run on.
    Adapters::Entry const* MainWindow::SelectedAdapter() const
    {
        if (SelectedColorKind() != ColorKind::Adapter || !AdaptersRun()) return nullptr;
        return m_adapters->Find(Ctx().settings.options.colorModel);
    }

    bool MainWindow::AdaptersRun() const
    {
        ModelFile const* m = SelectedModel();
        return m && m->info.variant == SRUP_VARIANT_4B && ColorizeDevice() >= 0;
    }

    // The name of a colour entry that is not here: as the download list has it, else its id.
    std::wstring MainWindow::MissingColorName(std::string const& id) const
    {
        DownloadFile const* f = FindDownload(id);
        return f ? DownloadName(*f) : std::wstring(to_hstring(id));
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

    // Whether the picture's upscale is complete and still lacks the colours the settings ask for.
    bool MainWindow::NeedsColoring(uint64_t id)
    {
        Adapters::Entry const* adapter = SelectedAdapter();
        ColorRestoreMode const mode = OptionsFor(id).colorRestore;
        QueueItem const* item = m_queue.Find(id);
        auto it = m_work.find(id);
        if (!adapter || mode == ColorRestoreMode::Never || !item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end()) return false;
        ItemWork& w = it->second;
        if (!w.job || w.job->TilesDone() != w.job->Grid().tile_count || w.chroma.count(adapter->info.id)) return false;
        return ColorizeWeight(mode, BwResidue(w)) > 0;
    }

    // The steps the adapter takes for a file with the current settings (its first pass and every tile), 0 when the file
    // gets none. Before a black-and-white measure is there it counts as one that does.
    int32_t MainWindow::ColorSteps(uint64_t id, srup_grid const* planned)
    {
        Adapters::Entry const* adapter = SelectedAdapter();
        ColorRestoreMode const mode = OptionsFor(id).colorRestore;
        QueueItem const* item = m_queue.Find(id);
        if (!adapter || mode == ColorRestoreMode::Never || !item || item->viewOnly || item->kind != ItemKind::Picture) return 0;
        srup_grid const* grid = planned;
        if (auto it = m_work.find(id); it != m_work.end() && it->second.job)
        {
            if (it->second.bwResidue >= 0 && ColorizeWeight(mode, it->second.bwResidue) <= 0) return 0;
            grid = &it->second.job->Grid();
        }
        srup_tiling const tiling = Ctx().settings.tiling == Tiling::Grid1024 ? SRUP_TILING_GRID1024 : SRUP_TILING_FITTED;
        int32_t steps = 0;
        if (grid && Ctx().engine.srup_adapter_step_count(&adapter->info, grid->output_width, grid->output_height, tiling, &steps) == SRUP_OK) return steps;
        return item->tileCount > 0 ? item->tileCount + 1 : 0; // about as many tiles as the upscale has
    }

    int32_t MainWindow::ColorStepsDone(uint64_t id, int32_t steps) const
    {
        if (ColorRun const* c = ColoringOf(id)) return std::min(c->done, steps);
        Adapters::Entry const* adapter = SelectedAdapter();
        auto it = m_work.find(id);
        return adapter && it != m_work.end() && it->second.chroma.count(adapter->info.id) ? steps : 0;
    }

    // ---- the colour step ---------------------------------------------------------------------------------------

    MainWindow::ColorRun const* MainWindow::ColoringOf(uint64_t id) const
    {
        for (auto const& c : m_colorings)
            if (c->item == id) return c.get();
        return nullptr;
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
        if (!adapter || !m_engine || it == m_work.end() || !it->second.job)
        {
            EngineError e;
            e.status = SRUP_CANCELLED;
            if (then) then(e);
            return;
        }
        std::shared_ptr<EngineJob> const job = it->second.job;
        std::string const adapterId = adapter->info.id;
        for (auto const& c : m_colorings)
            if (c->item == id && c->job == job && c->adapter == adapterId)
            {
                if (then) c->waiters.push_back(std::move(then));
                c->ofRun = c->ofRun || ofRun;
                UpdateColoringUi();
                return;
            }
        auto run = std::make_shared<ColorRun>();
        run->item = id;
        run->adapter = adapterId;
        run->job = job;
        run->ofRun = ofRun;
        if (then) run->waiters.push_back(std::move(then));

        Engine::ColorizeRequest request;
        request.job = job;
        request.adapter = adapter->path;
        request.officialVae = m_catalog.vae.path; // used only when the model runs with Fast VAE
        request.tiling = Ctx().settings.tiling == Tiling::Grid1024 ? SRUP_TILING_GRID1024 : SRUP_TILING_FITTED;
        request.finish = [adapters = m_adapters, path = adapter->path, recipe = std::string(adapter->info.recipe),
                          version = adapter->info.recipe_version](ChromaPlanes& planes) {
            planes.recipe = recipe;
            planes.recipeVersion = version;
            planes.sha256 = adapters->Sha256(path);
        };
        Engine::ColorizeCallbacks callbacks;
        callbacks.step = [this, weak = std::weak_ptr<ColorRun>(run)](int32_t done, int32_t total) {
            auto run = weak.lock();
            if (!run || m_closing || std::find(m_colorings.begin(), m_colorings.end(), run) == m_colorings.end()) return;
            run->done = done;
            run->total = total;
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
        if (result.Ok() && chroma && kept) it->second.chroma.insert_or_assign(run->adapter, chroma);
        else if (result.Ok()) result.status = SRUP_CANCELLED; // its upscale is gone
        if (!result.Ok() && kept) it->second.colorDeclined = run->adapter; // not again by itself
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

    hstring MainWindow::ColoringErrorText(EngineError const& e) const
    {
        switch (e.status)
        {
        case SRUP_E_DEVICE_OUT_OF_MEMORY: return StrF(L"MsgColoringNoMemory", {FormatBytes(e.neededBytes), FormatBytes(e.freeBytes)});
        case SRUP_E_HOST_OUT_OF_MEMORY: return Str(L"MsgHostMemory");
        case SRUP_E_DEVICE_LOST: return Str(L"MsgDeviceLost");
        default: return StrF(L"MsgColoringFailed", {e.noModel ? std::wstring(Str(L"ErrorNoModel")) : std::wstring(to_hstring(e.message))});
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
            if (auto it = m_work.find(c->item); it != m_work.end()) it->second.colorDeclined = c->adapter;
        StopColoring();
        if (!m_running && !m_videoRunning) RunStatusText().Text(Str(L"RunStatusCancelled"));
    }

    // The colour step of the picture shown, by itself: with the model loaded and nothing running, as preview tiles, and
    // not again after a Cancel or a failure until the adapter is chosen again.
    void MainWindow::ColorShown()
    {
        if (m_closing || m_running || m_videoRunning || m_ejected || !m_engine || m_modelState != ModelState::Loaded ||
            !SamePath(m_loadedModel, Ctx().settings.model) || !CanSaveCurrent() || !NeedsColoring(m_current))
            return;
        Adapters::Entry const* adapter = SelectedAdapter();
        if (m_work[m_current].colorDeclined == adapter->info.id) return;
        if (ColorRun const* c = ColoringOf(m_current); c && c->adapter == adapter->info.id) return;
        StartColoring(m_current, nullptr);
    }

    // Runs `then` once the finished upscale of `id` has its colours: at once when it needs none, else after the colour
    // step (and the model's load, if it is not loaded). Not Ok: cancelled, or why there are none.
    void MainWindow::WithColors(uint64_t id, std::function<void(EngineError const&)> then)
    {
        if (!NeedsColoring(id))
        {
            then({});
            return;
        }
        auto again = [this, id, then](EngineError const& e) {
            if (e.Ok()) WithColors(id, then); // another adapter may have been chosen meanwhile
            else then(e);
        };
        if (m_modelState == ModelState::Loaded && SamePath(m_loadedModel, Ctx().settings.model))
        {
            StartColoring(id, again);
            return;
        }
        if (!m_running) RunStatusText().Text(Str(L"RunStatusLoading"));
        LoadSelectedModel([this, id, then, again](bool ok) {
            if (ok && NeedsColoring(id))
            {
                StartColoring(id, again);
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

    // "name: coloring, tile 3 of 9"; before the first tile, the pass over the whole picture.
    hstring MainWindow::ColoringText(ColorRun const& c, std::wstring const& name, std::wstring const& left) const
    {
        if (c.total <= 1 || c.done < 1) return StrF(L"RunStatusColoringFirst", {name});
        std::wstring const n = std::to_wstring(c.done - 1), m = std::to_wstring(c.total - 1);
        return left.empty() ? StrF(L"RunStatusColoring", {name, n, m}) : StrF(L"RunStatusColoringLeft", {name, n, m, left});
    }
}
