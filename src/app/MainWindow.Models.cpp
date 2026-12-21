// The model drop-down's commands, the first-run banner's actions, the models and VAE folders, and the downloads of
// the official files (UI design 7), plus what the Settings dialog asks of them (srup_app::ModelsHost).
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "Pickers.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace srup_app
{
    std::wstring DownloadName(OfficialId id)
    {
        switch (id)
        {
        case OfficialId::Int8: return std::wstring(Str(L"DownloadNameInt8"));
        case OfficialId::Bf16: return std::wstring(Str(L"DownloadNameBf16"));
        case OfficialId::Taef1: return std::wstring(Str(L"DownloadNameTaef1"));
        case OfficialId::FlashInt8: return std::wstring(Str(L"DownloadNameFlashInt8"));
        case OfficialId::FlashBf16: return std::wstring(Str(L"DownloadNameFlashBf16"));
        default: return std::wstring(Str(L"DownloadNameVae"));
        }
    }

    // "Download INT8 model (4.0 GB)...": the trailing dots say that something follows (UI design 7).
    std::wstring DownloadCommandText(OfficialId id)
    {
        std::wstring const size = FormatBytes(Official(id).bytes);
        switch (id)
        {
        case OfficialId::Int8: return std::wstring(StrF(L"DownloadInt8Command", {size}));
        case OfficialId::Bf16: return std::wstring(StrF(L"DownloadBf16Command", {size}));
        case OfficialId::Taef1: return std::wstring(StrF(L"DownloadTaef1Command", {size}));
        case OfficialId::FlashInt8: return std::wstring(StrF(L"DownloadFlashInt8Command", {size}));
        case OfficialId::FlashBf16: return std::wstring(StrF(L"DownloadFlashBf16Command", {size}));
        default: return std::wstring(StrF(L"DownloadVaeCommand", {size}));
        }
    }

    namespace
    {
        std::wstring Duration(double seconds)
        {
            long const s = std::max(1L, std::lround(seconds));
            if (s < 60) return std::to_wstring(s) + L" s";
            if (s < 3600) return std::to_wstring(s / 60) + L" min";
            return std::to_wstring(s / 3600) + L" h " + std::to_wstring((s % 3600) / 60) + L" min";
        }
    }

    std::wstring DownloadStatusText(Downloader::Status const& s)
    {
        std::wstring const name = DownloadName(static_cast<OfficialId>(s.key));
        std::wstring const done = FormatBytes(s.done), total = FormatBytes(s.total);
        switch (s.state)
        {
        case Downloader::State::Queued: return std::wstring(StrF(L"DownloadQueued", {name}));
        case Downloader::State::Connecting: return std::wstring(StrF(L"DownloadConnecting", {name}));
        case Downloader::State::Downloading:
            if (s.rate > 0 && s.total > s.done)
                return std::wstring(StrF(L"DownloadProgress", {name, done, total, FormatBytes(uint64_t(s.rate)), Duration(double(s.total - s.done) / s.rate)}));
            return std::wstring(StrF(L"DownloadProgressPlain", {name, done, total}));
        case Downloader::State::Verifying:
            return std::wstring(StrF(L"DownloadVerifying", {name, std::to_wstring(s.total ? s.done * 100 / s.total : 0)}));
        case Downloader::State::Paused: return std::wstring(StrF(L"DownloadPaused", {name, done, total}));
        case Downloader::State::Done: return name;
        case Downloader::State::Failed:
        default: return std::wstring(StrF(L"DownloadStopped", {name, done, total}));
        }
    }
}

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        constexpr wchar_t kCommandFolder[] = L"command:folder";
        constexpr wchar_t kCommandInt8[] = L"command:int8";
        constexpr wchar_t kCommandBf16[] = L"command:bf16";
        constexpr wchar_t kCommandFlashInt8[] = L"command:flash-int8";
        constexpr wchar_t kCommandFlashBf16[] = L"command:flash-bf16";

        wchar_t const* DownloadTag(OfficialId id)
        {
            switch (id)
            {
            case OfficialId::Bf16: return kCommandBf16;
            case OfficialId::FlashInt8: return kCommandFlashInt8;
            case OfficialId::FlashBf16: return kCommandFlashBf16;
            default: return kCommandInt8;
            }
        }

        std::wstring FileNameOf(std::wstring const& path)
        {
            size_t slash = path.find_last_of(L"\\/");
            return slash == std::wstring::npos ? path : path.substr(slash + 1);
        }

        // A command entry: an icon and italic text under the models, so the difference does not rest on italic alone.
        ComboBoxItem CommandItem(std::wstring const& textW, wchar_t const* glyph, wchar_t const* tag)
        {
            hstring const text(textW);
            StackPanel panel;
            panel.Orientation(Orientation::Horizontal);
            panel.Spacing(8);
            FontIcon icon;
            icon.Glyph(glyph);
            icon.FontSize(14);
            TextBlock label;
            label.Text(text);
            label.FontStyle(Windows::UI::Text::FontStyle::Italic);
            panel.Children().Append(icon);
            panel.Children().Append(label);
            ComboBoxItem item;
            item.Content(panel);
            item.Tag(box_value(tag));
            Automation::AutomationProperties::SetName(item, text);
            return item;
        }

        HyperlinkButton LinkButton(std::wstring const& text, std::function<void()> action)
        {
            HyperlinkButton b;
            b.Content(box_value(text));
            b.Padding(ThicknessHelper::FromLengths(0, 2, 0, 2));
            b.Click([action = std::move(action)](auto const&, auto const&) { action(); });
            return b;
        }

        // A product token has no spaces: "SR-Upscale/0.1.0". Nothing about the user or the machine.
        std::wstring UserAgent() { return L"SR-Upscale/" + FromUtf8(kAppVersion); }

        bool SameFolder(std::wstring a, std::wstring b)
        {
            while (!a.empty() && (a.back() == L'\\' || a.back() == L'/')) a.pop_back();
            while (!b.empty() && (b.back() == L'\\' || b.back() == L'/')) b.pop_back();
            return _wcsicmp(a.c_str(), b.c_str()) == 0;
        }
    }

    // ---- the drop-down -----------------------------------------------------------------------------------------

    // The checkpoints, then under a separator the commands: "Choose folder..." and a download entry per official
    // model not yet in the list. Selects the last used model, or the first one; never a command (UI design 7).
    bool MainWindow::RebuildModelCombo()
    {
        auto& s = Ctx().settings;
        std::vector<std::wstring> names;
        for (auto const& m : m_catalog.transformers) names.push_back(DescribeModel(m.info));
        // A file name is added where two files would read the same.
        for (size_t i = 0; i < names.size(); ++i)
            for (size_t j = 0; j < names.size(); ++j)
                if (i != j && names[i].rfind(DescribeModel(m_catalog.transformers[j].info), 0) == 0)
                {
                    names[i] = DescribeModel(m_catalog.transformers[i].info) + L" (" + FileNameOf(m_catalog.transformers[i].path) + L")";
                    break;
                }
        std::vector<OfficialId> downloads;
        for (OfficialId id : kOfficialModels)
            if (!Installed(id)) downloads.push_back(id);

        hstring placeholder = m_catalog.folderMissing ? StrF(m_catalog.createError.empty() ? L"ModelComboFolderMissing" : L"ModelStatusCannotCreate",
                                                             {m_catalog.modelsFolder})
                              : m_catalog.transformers.empty() ? Str(L"ModelComboEmpty")
                                                               : Str(L"ModelComboPlaceholder");
        std::vector<std::wstring> signature;
        signature.push_back(std::wstring(placeholder));
        for (size_t i = 0; i < names.size(); ++i) signature.push_back(m_catalog.transformers[i].path + L"|" + names[i]);
        for (OfficialId id : downloads) signature.push_back(L"download " + std::to_wstring(int(id)));
        if (signature == m_comboSignature) return false;
        m_comboSignature = signature;

        m_loading = true;
        ModelCombo().PlaceholderText(placeholder);
        auto items = ModelCombo().Items();
        items.Clear();
        int32_t selected = -1;
        for (size_t i = 0; i < m_catalog.transformers.size(); ++i)
        {
            auto const& m = m_catalog.transformers[i];
            ComboBoxItem item;
            item.Content(box_value(names[i]));
            item.Tag(box_value(m.path));
            ToolTipService::SetToolTip(item, box_value(m.path));
            if (selected < 0 && SamePath(m.path, s.model)) selected = static_cast<int32_t>(i);
            items.Append(item);
        }
        if (selected < 0 && !s.model.empty())
            for (size_t i = 0; i < m_catalog.transformers.size() && selected < 0; ++i)
                if (_wcsicmp(FileNameOf(m_catalog.transformers[i].path).c_str(), FileNameOf(s.model).c_str()) == 0) selected = static_cast<int32_t>(i);
        if (selected < 0 && !m_catalog.transformers.empty()) selected = 0;

        if (!m_catalog.transformers.empty())
        {
            // The separator: an entry that cannot be chosen, skipped by the arrow keys.
            Border line;
            line.Height(1);
            line.HorizontalAlignment(HorizontalAlignment::Stretch);
            line.Background(Application::Current().Resources().Lookup(box_value(L"DividerStrokeColorDefaultBrush")).as<Media::Brush>());
            ComboBoxItem separator;
            separator.Content(line);
            separator.IsEnabled(false);
            separator.HorizontalContentAlignment(HorizontalAlignment::Stretch);
            separator.MinHeight(0);
            separator.Padding(ThicknessHelper::FromLengths(8, 4, 8, 4));
            Automation::AutomationProperties::SetAccessibilityView(separator, Automation::Peers::AccessibilityView::Raw);
            items.Append(separator);
        }
        items.Append(CommandItem(std::wstring(Str(L"ChooseFolderCommand")), L"", kCommandFolder));
        for (OfficialId id : downloads)
            items.Append(CommandItem(DownloadCommandText(id), L"", DownloadTag(id)));

        ModelCombo().SelectedIndex(selected);
        m_comboIndex = selected;
        m_loading = false;
        return true;
    }

    void MainWindow::OnModelDropDownOpened(IInspectable const&, IInspectable const&)
    {
        m_comboOpen = true;
        // A file copied in while the application runs appears without a restart (UI design 7); identification is
        // cached by path, size and date, so this reads only new files.
        if (m_engine && !m_scanPending) RescanModels(false, true);
    }

    void MainWindow::OnModelDropDownClosed(IInspectable const&, IInspectable const&)
    {
        // Later, not now: the selection a click or Enter commits may arrive after the list has closed.
        DispatcherQueue().TryEnqueue(Microsoft::UI::Dispatching::DispatcherQueuePriority::Low, [weak = get_weak()] {
            if (auto self = weak.get()) self->m_comboOpen = false;
        });
    }

    void MainWindow::RunModelCommand(std::wstring const& tag)
    {
        if (tag == kCommandFolder) ChooseModelsFolder();
        else
            for (OfficialId id : kOfficialModels)
                if (tag == DownloadTag(id)) StartDownload(id);
    }

    // ---- folders -----------------------------------------------------------------------------------------------

    void MainWindow::ChooseModelsFolder()
    {
        std::wstring const folder = PickFolder(m_hwnd, std::wstring(Str(L"PickModelsFolderTitle")), Ctx().ModelsFolder());
        if (!folder.empty()) ChangeModelsFolder(folder);
    }

    void MainWindow::ChooseVaeFolder()
    {
        std::wstring const folder = PickFolder(m_hwnd, std::wstring(Str(L"PickVaeFolderTitle")), VaeTarget());
        if (!folder.empty()) ChangeVaeFolder(folder);
    }

    // The VAE is looked for again in and around a new models folder unless its folder was chosen by hand (UI design 7).
    void MainWindow::ChangeModelsFolder(std::wstring const& folder)
    {
        auto& s = Ctx().settings;
        std::wstring stored = folder.empty() || SameFolder(folder, Ctx().DefaultModelsFolder()) ? std::wstring() : Ctx().StoredPath(folder);
        if (SameFolder(stored, s.modelsFolder))
        {
            RescanModels(false, true);
            return;
        }
        s.modelsFolder = stored;
        if (!s.vaeFolderManual) s.vaeFolder.clear();
        Ctx().Save();
        RescanModels(!m_running);
    }

    void MainWindow::ChangeVaeFolder(std::wstring const& folder)
    {
        auto& s = Ctx().settings;
        if (folder.empty())
        {
            s.vaeFolder.clear();
            s.vaeFolderManual = false;
        }
        else
        {
            s.vaeFolder = Ctx().StoredPath(folder);
            s.vaeFolderManual = true; // chosen by hand: always wins, never searched
        }
        Ctx().Save();
        RescanModels(!m_running);
    }

    // Where a downloaded VAE goes: the VAE folder when one is settled or chosen, else the models folder (UI design 7).
    std::wstring MainWindow::VaeTarget() const
    {
        auto const& s = Ctx().settings;
        if (!s.vaeFolder.empty()) return Ctx().ResolvedPath(s.vaeFolder);
        if (!m_catalog.vaeFolder.empty()) return m_catalog.vaeFolder;
        return Ctx().ModelsFolder();
    }

    ModelFile const& MainWindow::ActiveVae() const
    {
        return Ctx().settings.fastVae && !m_catalog.tinyVae.path.empty() ? m_catalog.tinyVae : m_catalog.vae;
    }

    // ---- downloads ---------------------------------------------------------------------------------------------

    bool MainWindow::Installed(OfficialId id) const
    {
        if (id == OfficialId::Vae) return !m_catalog.vae.path.empty();
        if (id == OfficialId::Taef1) return !m_catalog.tinyVae.path.empty();
        bool const int8 = id == OfficialId::Int8 || id == OfficialId::FlashInt8;
        srup_precision const precision = int8 ? SRUP_PRECISION_INT8_CONVROT : SRUP_PRECISION_BF16;
        srup_generation const generation = id == OfficialId::FlashInt8 || id == OfficialId::FlashBf16 ? SRUP_GEN_FLASH : SRUP_GEN_B;
        for (auto const& m : m_catalog.transformers)
            if (m.info.generation == generation && m.info.precision == precision) return true;
        return false;
    }

    std::optional<Downloader::Status> MainWindow::DownloadState(OfficialId id) const
    {
        if (!m_downloader) return std::nullopt;
        return m_downloader->Find(static_cast<int>(id));
    }

    // A model is saved into the models folder, the VAE and TAEF1 into the VAE folder; a model also fetches the VAE when
    // none is found, first, since it is small and every model needs it (UI design 7).
    void MainWindow::StartDownload(OfficialId id)
    {
        if (!m_downloader)
        {
            auto dispatcher = DispatcherQueue();
            m_downloader = std::make_unique<Downloader>(
                UserAgent(), [dispatcher](std::function<void()> fn) { dispatcher.TryEnqueue([fn = std::move(fn)] { fn(); }); },
                [this](Downloader::Status const& s, bool removed) { OnDownloadChanged(s, removed); });
        }
        auto request = [](OfficialId f, std::wstring const& folder) {
            OfficialFile const& o = Official(f);
            Downloader::Request r;
            r.key = static_cast<int>(f);
            r.url = o.url;
            r.folder = folder;
            r.fileName = o.fileName;
            r.bytes = o.bytes;
            r.sha256 = o.sha256;
            r.createFolder = Ctx().IsDefaultModelsFolder(folder); // the same rule as the scan (RescanModels)
            return r;
        };
        bool const model = IsOfficialModel(id);
        if (model && !Installed(OfficialId::Vae))
        {
            auto vae = DownloadState(OfficialId::Vae);
            if (!vae || vae->state != Downloader::State::Done) m_downloader->Start(request(OfficialId::Vae, VaeTarget()));
        }
        m_downloader->Start(request(id, model ? Ctx().ModelsFolder() : VaeTarget()));
    }

    void MainWindow::PauseDownload(OfficialId id)
    {
        if (m_downloader) m_downloader->Pause(static_cast<int>(id));
    }

    void MainWindow::CancelDownload(OfficialId id)
    {
        if (m_downloader) m_downloader->Cancel(static_cast<int>(id));
    }

    void MainWindow::OnDownloadChanged(Downloader::Status const& s, bool removed)
    {
        if (m_closing) return;
        OfficialId const id = static_cast<OfficialId>(s.key);
        bool const progressOnly = !removed && (s.state == Downloader::State::Downloading || s.state == Downloader::State::Verifying);
        if (!removed && s.state == Downloader::State::Done)
        {
            m_downloader->Forget(s.key); // its row goes; the file is now in the list
            ShowMessage(StrF(L"MsgDownloadDone", {DownloadName(id)}), InfoBarSeverity::Success);
            RescanModels(!m_running, true); // a first model is selected and loads, as at startup
            return;
        }
        if (!removed && s.state == Downloader::State::Failed) ReportDownloadFailure(s);
        if (progressOnly) UpdateDownloadUi();
        else UpdateModelUi(); // the banner's buttons and the drop-down's entries follow the downloads
        NotifyModelsListener(false);
    }

    void MainWindow::ReportDownloadFailure(Downloader::Status const& s)
    {
        OfficialId const id = static_cast<OfficialId>(s.key);
        std::wstring const name = DownloadName(id);
        std::vector<std::pair<hstring, std::function<void()>>> actions;
        auto retry = [this, id] { StartDownload(id); };
        hstring text;
        switch (s.failure)
        {
        case Downloader::Failure::Network:
            text = StrF(L"MsgDownloadNetwork", {name, s.detail});
            actions.push_back({Str(L"DownloadResume"), retry});
            break;
        case Downloader::Failure::Http:
            text = StrF(L"MsgDownloadHttp", {name, s.httpStatus ? L"HTTP " + std::to_wstring(s.httpStatus) : s.detail});
            actions.push_back({Str(L"DownloadRetry"), retry});
            break;
        case Downloader::Failure::DiskFull:
            text = StrF(L"MsgDownloadDiskFull", {name, s.folder, FormatBytes(s.needed), FormatBytes(s.available)});
            actions.push_back({Str(L"DownloadRetry"), retry});
            break;
        case Downloader::Failure::Damaged:
            text = StrF(L"MsgDownloadDamaged", {name});
            actions.push_back({Str(L"DownloadRetry"), retry});
            break;
        case Downloader::Failure::CannotWrite:
        default:
            // The target cannot be written to: the application's own models folder instead (UI design 7).
            text = StrF(L"MsgDownloadCannotWrite", {name, s.folder, s.detail});
            if (!SameFolder(s.folder, Ctx().DefaultModelsFolder()))
                actions.push_back({Str(L"UseAppModelsFolder"), [this, id] {
                                       if (id == OfficialId::Vae || id == OfficialId::Taef1) ChangeVaeFolder(Ctx().DefaultModelsFolder());
                                       else ChangeModelsFolder(L"");
                                       if (m_downloader) m_downloader->Forget(static_cast<int>(id));
                                       StartDownload(id);
                                   }});
            else actions.push_back({Str(L"DownloadRetry"), retry});
            break;
        }
        ShowMessageActions(text, InfoBarSeverity::Error, std::move(actions));
    }

    // One line per download under the model box, with a progress bar and Pause or Resume and Cancel; and, when no
    // VAE is found and none is coming, the two ways out (UI design 7).
    void MainWindow::UpdateDownloadUi()
    {
        std::vector<Downloader::Status> all = m_downloader ? m_downloader->All() : std::vector<Downloader::Status>{};
        std::erase_if(all, [](Downloader::Status const& s) { return s.state == Downloader::State::Done; });

        for (auto it = m_downloadRows.begin(); it != m_downloadRows.end();)
        {
            bool const keep = std::any_of(all.begin(), all.end(), [&](Downloader::Status const& s) { return s.key == it->first; });
            if (keep)
            {
                ++it;
                continue;
            }
            uint32_t index = 0;
            if (DownloadPanel().Children().IndexOf(it->second.panel, index)) DownloadPanel().Children().RemoveAt(index);
            it = m_downloadRows.erase(it);
        }

        bool vaeComing = false;
        for (auto const& s : all)
        {
            OfficialId const id = static_cast<OfficialId>(s.key);
            if (id == OfficialId::Vae) vaeComing = true;
            auto found = m_downloadRows.find(s.key);
            if (found == m_downloadRows.end())
            {
                DownloadRow row;
                row.panel = StackPanel();
                row.panel.Spacing(2);
                row.text = TextBlock();
                row.text.Style(Application::Current().Resources().Lookup(box_value(L"CaptionTextBlockStyle")).as<Microsoft::UI::Xaml::Style>());
                row.text.TextWrapping(TextWrapping::Wrap);
                row.bar = ProgressBar();
                row.bar.Maximum(1);
                StackPanel links;
                links.Orientation(Orientation::Horizontal);
                links.Spacing(12);
                row.pause = LinkButton(std::wstring(Str(L"DownloadPause")), [this, id] {
                    auto st = DownloadState(id);
                    if (st && (st->state == Downloader::State::Paused || st->state == Downloader::State::Failed)) StartDownload(id);
                    else PauseDownload(id);
                });
                row.cancel = LinkButton(std::wstring(Str(L"DownloadCancel")), [this, id] { CancelDownload(id); });
                links.Children().Append(row.pause);
                links.Children().Append(row.cancel);
                row.panel.Children().Append(row.text);
                row.panel.Children().Append(row.bar);
                row.panel.Children().Append(links);
                DownloadPanel().Children().Append(row.panel);
                found = m_downloadRows.emplace(s.key, row).first;
            }
            DownloadRow& row = found->second;
            bool const active = s.state != Downloader::State::Paused && s.state != Downloader::State::Failed;
            row.text.Text(DownloadStatusText(s));
            row.bar.IsIndeterminate(s.state == Downloader::State::Queued || s.state == Downloader::State::Connecting);
            row.bar.Value(s.total ? double(s.done) / double(s.total) : 0.0);
            row.bar.ShowPaused(s.state == Downloader::State::Paused);
            row.bar.ShowError(s.state == Downloader::State::Failed);
            row.pause.Content(box_value(active ? Str(L"DownloadPause") : Str(s.state == Downloader::State::Failed ? L"DownloadRetry" : L"DownloadResume")));
        }
        DownloadPanel().Visibility(m_downloadRows.empty() ? Visibility::Collapsed : Visibility::Visible);

        // With no model at all the banner speaks instead: a model's download fetches the VAE too.
        bool const noVae = m_engine && !m_catalog.folderMissing && !m_catalog.transformers.empty() && m_catalog.vae.path.empty() &&
                           m_modelState != ModelState::Scanning && !vaeComing;
        if (noVae && VaeActions().Children().Size() == 0)
        {
            VaeActions().Children().Append(LinkButton(std::wstring(Str(L"ChooseVaeFolderCommand")), [this] { ChooseVaeFolder(); }));
            VaeActions().Children().Append(LinkButton(DownloadCommandText(OfficialId::Vae), [this] { StartDownload(OfficialId::Vae); }));
        }
        VaeActions().Visibility(noVae ? Visibility::Visible : Visibility::Collapsed);
    }

    // The banner's buttons are the drop-down's commands (UI design 7): choose the folder, download a model.
    std::vector<std::pair<hstring, std::function<void()>>> MainWindow::ModelActions(bool folder, bool downloads)
    {
        std::vector<std::pair<hstring, std::function<void()>>> actions;
        if (folder) actions.push_back({Str(L"ChooseFolderCommand"), [this] { ChooseModelsFolder(); }});
        if (downloads)
            for (OfficialId id : kOfficialModels)
                if (!Installed(id) && !DownloadState(id)) actions.push_back({hstring(DownloadCommandText(id)), [this, id] { StartDownload(id); }});
        return actions;
    }

    void MainWindow::UpdateBannerActions(bool noModel, bool folderMissing)
    {
        std::vector<std::pair<hstring, std::function<void()>>> actions;
        if (noModel || folderMissing) actions = ModelActions(true, noModel);
        // Not when it is the application's own folder that cannot be made: only another folder helps then.
        if (folderMissing && m_catalog.createError.empty())
            actions.push_back({Str(L"UseAppModelsFolder"), [this] { ChangeModelsFolder(L""); }});
        std::wstring signature;
        for (auto const& a : actions) signature += std::wstring(a.first) + L"\n";
        if (signature == m_bannerActions) return;
        m_bannerActions = signature;
        if (actions.empty())
        {
            ModelBanner().Content(nullptr);
            return;
        }
        StackPanel panel;
        panel.Orientation(Orientation::Horizontal);
        panel.Spacing(8);
        panel.Margin(ThicknessHelper::FromLengths(0, 0, 0, 8));
        for (auto& [label, action] : actions)
        {
            Button b;
            b.Content(box_value(label));
            b.Click([action = std::move(action)](auto const&, auto const&) { action(); });
            panel.Children().Append(b);
        }
        ModelBanner().Content(panel);
    }

    void MainWindow::NotifyModelsListener(bool catalogChanged)
    {
        if (auto listener = m_modelsListener) listener(catalogChanged);
    }
}
