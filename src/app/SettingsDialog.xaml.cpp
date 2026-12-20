#include "pch.h"
#include "SettingsDialog.xaml.h"
#if __has_include("SettingsDialog.g.cpp")
#include "SettingsDialog.g.cpp"
#endif

#include "AppContext.h"
#include "Buckets.h"
#include "Pickers.h"

#include <algorithm>
#include <filesystem>
#include <fstream>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;
namespace fs = std::filesystem;

namespace winrt::SRUpscale::implementation
{
    SettingsDialog::SettingsDialog()
    {
    }

    void SettingsDialog::InitializeComponent()
    {
        SettingsDialogT::InitializeComponent();
        Title(box_value(Str(L"SettingsTitle")));
        CloseButtonText(Str(L"SettingsClose"));
        LoadFromSettings();
        LoadAbout();
    }

    HWND SettingsDialog::OwnerWindow() { return Ctx().mainHwnd; }

    void SettingsDialog::OnSectionChanged(SelectorBar const& bar, SelectorBarSelectionChangedEventArgs const&)
    {
        auto item = bar.SelectedItem();
        hstring tag = item ? unbox_value<hstring>(item.Tag()) : L"models";
        ModelsPanel().Visibility(tag == L"models" ? Visibility::Visible : Visibility::Collapsed);
        OutputPanel().Visibility(tag == L"output" ? Visibility::Visible : Visibility::Collapsed);
        VideoPanel().Visibility(tag == L"video" ? Visibility::Visible : Visibility::Collapsed);
        EnginePanel().Visibility(tag == L"engine" ? Visibility::Visible : Visibility::Collapsed);
        AdvancedPanel().Visibility(tag == L"advanced" ? Visibility::Visible : Visibility::Collapsed);
        AboutPanel().Visibility(tag == L"about" ? Visibility::Visible : Visibility::Collapsed);
    }

    void SettingsDialog::LoadFromSettings()
    {
        m_loading = true;
        auto const& s = Ctx().settings;
        OutputLocationRadios().SelectedIndex(static_cast<int32_t>(s.outputLocation)); // in the order of OutputLocation
        SuffixBox().Text(s.suffix);
        OutputFolderBox().Text(s.outputFolder);
        TreeCopyFolderBox().Text(s.treeCopyFolder);
        GreySwitch().IsOn(s.saveGreyAsGreyscale);
        FormatCombo().SelectedIndex(static_cast<int32_t>(s.outputFormat));
        JpegQualityBox().NumberFormatter(MakeValueFormatter(0)); // whole numbers: a typed 92.4 shows and counts as 92
        JpegQualityBox().Value(s.jpegQuality);
        VideoFormatCombo().SelectedIndex(static_cast<int32_t>(s.video.container));
        VideoQualityCombo().SelectedIndex(static_cast<int32_t>(s.video.quality));
        AfterInterruptedRadios().SelectedIndex(static_cast<int32_t>(s.video.afterInterrupted));
        FlashAttentionSwitch().IsOn(s.flashAttention);
        Int8AttentionSwitch().IsOn(s.int8Attention);
        Int8FusedSwitch().IsOn(s.int8Fused);
        OverlapValueBox().NumberFormatter(MakeValueFormatter(2));
        OverlapSlider().Value(s.overlap);
        OverlapValueBox().Value(s.overlap);
        TileCapBox().Value(s.tileCap);
        BuildGpuList();
        auto const& b = s.options.buckets;
        TrainerCombo().SelectedIndex(static_cast<int32_t>(b.trainer));
        for (int32_t tier : kTiers) ResolutionCombo().Items().Append(box_value(StrF(L"TierItem", {std::to_wstring(tier)})));
        ResolutionCombo().SelectedIndex(int32_t(std::find(std::begin(kTiers), std::end(kTiers), b.resolution) - std::begin(kTiers)));
        TooSmallCombo().SelectedIndex(static_cast<int32_t>(b.tooSmall));
        FaithfulCombo().SelectedIndex(static_cast<int32_t>(b.faithful));
        DetailSlider().Value(b.slider);
        m_loading = false;
        UpdateOutputUi();
        UpdateVideoUi();
        UpdateMinimumTiers();
    }

    // ---- models ------------------------------------------------------------------------------------------------

    void SettingsDialog::SetHost(ModelsHost* host)
    {
        m_host = host;
        if (!m_host) return;
        m_host->SetModelsListener([weak = get_weak()](bool catalogChanged) {
            auto self = weak.get();
            if (!self) return;
            if (catalogChanged) self->RefreshModels();
            else self->UpdateDownloadRows();
        });
        Closed([weak = get_weak()](auto const&, auto const&) {
            auto self = weak.get();
            if (!self || !self->m_host) return;
            self->m_host->SetModelsListener(nullptr);
            self->m_host = nullptr;
        });
        RefreshModels();
    }

    namespace
    {
        Microsoft::UI::Xaml::Style NamedStyle(wchar_t const* name)
        {
            return Application::Current().Resources().Lookup(box_value(name)).as<Microsoft::UI::Xaml::Style>();
        }

        // A row of the list: a title and a caption on the left, `right` (a button, progress) on the right.
        Grid ListRow(std::wstring const& title, std::wstring const& caption, UIElement const& right, std::wstring const& tooltip = {})
        {
            Grid row;
            row.Padding({4, 6, 4, 6});
            row.ColumnSpacing(12);
            ColumnDefinition c0, c1;
            c0.Width(GridLengthHelper::FromValueAndType(1, GridUnitType::Star));
            c1.Width(GridLengthHelper::Auto());
            row.ColumnDefinitions().Append(c0);
            row.ColumnDefinitions().Append(c1);
            StackPanel left;
            TextBlock name;
            name.Text(title);
            name.Style(NamedStyle(L"BodyStrongTextBlockStyle"));
            left.Children().Append(name);
            if (!caption.empty())
            {
                TextBlock where;
                where.Text(caption);
                where.Style(NamedStyle(L"CaptionTextBlockStyle"));
                where.TextTrimming(TextTrimming::CharacterEllipsis);
                where.Foreground(Application::Current().Resources().Lookup(box_value(L"TextFillColorSecondaryBrush")).as<Media::Brush>());
                if (!tooltip.empty()) ToolTipService::SetToolTip(where, box_value(tooltip));
                left.Children().Append(where);
            }
            row.Children().Append(left);
            if (right)
            {
                Grid::SetColumn(right.as<FrameworkElement>(), 1);
                right.as<FrameworkElement>().VerticalAlignment(VerticalAlignment::Center);
                row.Children().Append(right);
            }
            Automation::AutomationProperties::SetName(row, hstring(title));
            return row;
        }
    }

    // The checkpoints found, the VAE, and each official file not yet there with its Download button or its progress
    // (UI design 8). The list comes from the main window's scan: what the engine identified, not file names.
    void SettingsDialog::RefreshModels()
    {
        ModelList().Items().Clear();
        m_officialRows.clear();
        auto const& s = Ctx().settings;
        ModelsFolderBox().Text(Ctx().ModelsFolder());
        ModelsFolderReset().IsEnabled(!s.modelsFolder.empty());
        if (!m_host) return;
        // The fused INT8 kernels apply to INT8 files only (UI design 8): greyed out for a BF16 model.
        ModelFile const* selected = m_host->Selected();
        Int8FusedSwitch().IsEnabled(!selected || selected->info.precision == SRUP_PRECISION_INT8_CONVROT);
        ModelCatalog const& c = m_host->Catalog();
        std::wstring const vaeFolder = !s.vaeFolder.empty() ? Ctx().ResolvedPath(s.vaeFolder) : c.vaeFolder;
        VaeFolderBox().Text(vaeFolder);
        VaeFolderAuto().IsEnabled(s.vaeFolderManual);

        if (c.folderMissing)
        {
            TextBlock t;
            t.Text(StrF(c.createError.empty() ? L"ModelComboFolderMissing" : L"ModelStatusCannotCreate", {c.modelsFolder}));
            t.Margin({12, 8, 12, 8});
            t.TextWrapping(TextWrapping::Wrap);
            ModelList().Items().Append(t);
        }
        for (auto const& m : c.transformers)
            ModelList().Items().Append(ListRow(DescribeModel(m.info), m.path, nullptr, m.path));

        auto officialRow = [this](OfficialId id, std::wstring const& title, std::wstring const& caption) {
            OfficialRow r;
            r.id = id;
            StackPanel right;
            right.Orientation(Orientation::Horizontal);
            right.Spacing(8);
            r.download = Button();
            r.download.Content(box_value(StrF(L"DownloadButton", {FormatBytes(Official(id).bytes)})));
            r.download.Click([this, id](auto const&, auto const&) {
                if (m_host) m_host->StartDownload(id);
            });
            r.progress = StackPanel();
            r.progress.Orientation(Orientation::Horizontal);
            r.progress.Spacing(8);
            r.bar = ProgressBar();
            r.bar.Width(140);
            r.bar.Maximum(1);
            r.bar.VerticalAlignment(VerticalAlignment::Center);
            r.pause = Button();
            r.pause.Click([this, id](auto const&, auto const&) {
                if (!m_host) return;
                auto st = m_host->DownloadState(id);
                if (st && (st->state == Downloader::State::Paused || st->state == Downloader::State::Failed)) m_host->StartDownload(id);
                else m_host->PauseDownload(id);
            });
            r.cancel = Button();
            r.cancel.Content(box_value(Str(L"DownloadCancel")));
            r.cancel.Click([this, id](auto const&, auto const&) {
                if (m_host) m_host->CancelDownload(id);
            });
            r.progress.Children().Append(r.bar);
            r.progress.Children().Append(r.pause);
            r.progress.Children().Append(r.cancel);
            right.Children().Append(r.download);
            right.Children().Append(r.progress);
            Grid row = ListRow(title, caption, right);
            // The caption becomes the download's state while one exists.
            r.status = row.Children().GetAt(0).as<StackPanel>().Children().Size() > 1
                           ? row.Children().GetAt(0).as<StackPanel>().Children().GetAt(1).as<TextBlock>()
                           : TextBlock();
            r.status.Tag(box_value(caption));
            ModelList().Items().Append(row);
            m_officialRows.push_back(r);
        };

        if (!c.vae.path.empty())
            ModelList().Items().Append(ListRow(StrF(L"VaeRowTitle", {FormatBytes(c.vae.info.file_bytes)}).c_str(), c.vae.path, nullptr, c.vae.path));
        else officialRow(OfficialId::Vae, std::wstring(Str(L"VaeRowMissing")), std::wstring(Str(L"VaeRowMissingCaption")));

        // Not installed: offered for download, with the graphics memory each needs (UI design 7).
        for (OfficialId id : {OfficialId::Int8, OfficialId::Bf16})
            if (!m_host->Installed(id))
                officialRow(id, std::wstring(Str(id == OfficialId::Int8 ? L"OfficialInt8Title" : L"OfficialBf16Title")),
                            std::wstring(StrF(id == OfficialId::Int8 ? L"OfficialInt8Caption" : L"OfficialBf16Caption", {FormatBytes(Official(id).deviceBytes)})));

        if (c.transformers.empty() && !c.folderMissing && m_officialRows.empty())
        {
            TextBlock t;
            t.Text(Str(L"ModelListEmpty"));
            t.Margin({12, 8, 12, 8});
            t.TextWrapping(TextWrapping::Wrap);
            ModelList().Items().Append(t);
        }
        UpdateDownloadRows();
    }

    void SettingsDialog::UpdateDownloadRows()
    {
        for (auto& r : m_officialRows)
        {
            auto st = m_host ? m_host->DownloadState(r.id) : std::nullopt;
            bool const shown = st && st->state != Downloader::State::Done;
            r.download.Visibility(shown ? Visibility::Collapsed : Visibility::Visible);
            r.progress.Visibility(shown ? Visibility::Visible : Visibility::Collapsed);
            if (r.status) r.status.Text(shown ? hstring(DownloadStatusText(*st)) : unbox_value_or<hstring>(r.status.Tag(), L""));
            if (!shown) continue;
            bool const active = st->state != Downloader::State::Paused && st->state != Downloader::State::Failed;
            r.bar.IsIndeterminate(st->state == Downloader::State::Queued || st->state == Downloader::State::Connecting);
            r.bar.Value(st->total ? double(st->done) / double(st->total) : 0.0);
            r.bar.ShowPaused(st->state == Downloader::State::Paused);
            r.bar.ShowError(st->state == Downloader::State::Failed);
            r.pause.Content(box_value(Str(active ? L"DownloadPause" : st->state == Downloader::State::Failed ? L"DownloadRetry" : L"DownloadResume")));
        }
    }

    Windows::Foundation::IAsyncAction SettingsDialog::OnBrowseModelsFolder(IInspectable const&, RoutedEventArgs const&)
    {
        auto strong = get_strong();
        std::wstring folder = PickFolder(OwnerWindow(), std::wstring(Str(L"PickModelsFolderTitle")), Ctx().ModelsFolder());
        if (!folder.empty() && m_host) m_host->ChangeModelsFolder(folder);
        co_return;
    }

    void SettingsDialog::OnResetModelsFolder(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->ChangeModelsFolder(L"");
    }

    Windows::Foundation::IAsyncAction SettingsDialog::OnBrowseVaeFolder(IInspectable const&, RoutedEventArgs const&)
    {
        auto strong = get_strong();
        std::wstring start = std::wstring(VaeFolderBox().Text());
        if (start.empty()) start = Ctx().ModelsFolder();
        std::wstring folder = PickFolder(OwnerWindow(), std::wstring(Str(L"PickVaeFolderTitle")), start);
        if (!folder.empty() && m_host) m_host->ChangeVaeFolder(folder);
        co_return;
    }

    // Back to the automatic search (UI design 7): the models folder, then a "vae" folder up to three levels above.
    void SettingsDialog::OnAutoVaeFolder(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->ChangeVaeFolder(L"");
    }

    void SettingsDialog::OnRescan(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->RescanModelsNow();
    }

    // ---- output ------------------------------------------------------------------------------------------------

    void SettingsDialog::UpdateOutputUi()
    {
        auto const& s = Ctx().settings;
        bool folder = s.outputLocation == OutputLocation::Folder;
        bool const tree = s.outputLocation == OutputLocation::TreeCopy;
        OutputFolderBox().IsEnabled(folder);
        OutputFolderBrowse().IsEnabled(folder);
        // Where the copy of a folder tree goes: only with that choice. Empty means beside the source folder.
        TreeCopyFolderGrid().Visibility(tree ? Visibility::Visible : Visibility::Collapsed);
        TreeCopyFolderBeside().IsEnabled(!s.treeCopyFolder.empty());
        if (tree)
            SuffixExample().Text(s.treeCopyFolder.empty()
                                     ? StrF(L"TreeCopyExampleBeside", {s.suffix, OutputExtension(s.outputFormat)})
                                     : StrF(L"TreeCopyExampleFolder", {s.suffix, OutputExtension(s.outputFormat), s.treeCopyFolder}));
        else SuffixExample().Text(StrF(L"SuffixExample", {s.suffix, OutputExtension(s.outputFormat)}));
        // The quality box only for JPEG; a note on what each format keeps.
        JpegQualityBox().Visibility(s.outputFormat == OutputFormat::Jpeg ? Visibility::Visible : Visibility::Collapsed);
        FormatNote().Text(Str(s.outputFormat == OutputFormat::Jpeg   ? L"FormatNoteJpeg"
                              : s.outputFormat == OutputFormat::Webp ? L"FormatNoteWebp"
                                                                     : L"FormatNotePng"));
    }

    void SettingsDialog::OnOutputLocationChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        int32_t const i = OutputLocationRadios().SelectedIndex();
        Ctx().settings.outputLocation = i == 1 ? OutputLocation::Folder : i == 2 ? OutputLocation::TreeCopy : OutputLocation::BesideImage;
        UpdateOutputUi();
    }

    void SettingsDialog::OnSuffixChanged(IInspectable const&, TextChangedEventArgs const&)
    {
        if (m_loading) return;
        Settings tmp;
        tmp.suffix = std::wstring(SuffixBox().Text());
        tmp.Normalize(); // the same cleaning as on load: no separators, no leading underscore
        Ctx().settings.suffix = tmp.suffix;
        UpdateOutputUi();
    }

    void SettingsDialog::OnFormatChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        int32_t const i = FormatCombo().SelectedIndex();
        if (i < 0 || i > 2) return;
        Ctx().settings.outputFormat = static_cast<OutputFormat>(i);
        UpdateOutputUi();
    }

    // Typed quality: clamped to 1..100 by the box; text that is not a number puts the value back.
    void SettingsDialog::OnJpegQualityChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double const v = e.NewValue();
        if (!std::isfinite(v))
        {
            box.Value(Ctx().settings.jpegQuality);
            return;
        }
        Ctx().settings.jpegQuality = std::clamp(static_cast<int32_t>(std::lround(v)), 1, 100);
    }

    Windows::Foundation::IAsyncAction SettingsDialog::OnBrowseOutputFolder(IInspectable const&, RoutedEventArgs const&)
    {
        auto strong = get_strong();
        std::wstring folder = PickFolder(OwnerWindow(), std::wstring(Str(L"PickOutputFolderTitle")), Ctx().settings.outputFolder);
        if (!folder.empty())
        {
            Ctx().settings.outputFolder = folder;
            OutputFolderBox().Text(folder);
        }
        co_return;
    }

    Windows::Foundation::IAsyncAction SettingsDialog::OnBrowseTreeCopyFolder(IInspectable const&, RoutedEventArgs const&)
    {
        auto strong = get_strong();
        std::wstring folder = PickFolder(OwnerWindow(), std::wstring(Str(L"PickTreeCopyFolderTitle")), Ctx().settings.treeCopyFolder);
        if (!folder.empty())
        {
            Ctx().settings.treeCopyFolder = folder;
            TreeCopyFolderBox().Text(folder);
            UpdateOutputUi();
        }
        co_return;
    }

    void SettingsDialog::OnTreeCopyBesideClick(IInspectable const&, RoutedEventArgs const&)
    {
        Ctx().settings.treeCopyFolder.clear();
        TreeCopyFolderBox().Text(L"");
        UpdateOutputUi();
    }

    void SettingsDialog::OnGreyToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.saveGreyAsGreyscale = GreySwitch().IsOn();
    }

    // ---- video -------------------------------------------------------------------------------------------------

    // The controls from the settings and the encoders that started: H.265 and 10-bit only where the NVIDIA encoder makes
    // them, the Windows encoder not with H.265, an encoder chosen earlier that did not start shown as Automatic (the
    // setting itself is kept, so it applies again on a computer where it starts), and a line saying what a job gets.
    void SettingsDialog::UpdateVideoUi()
    {
        bool const was = m_loading;
        m_loading = true;
        auto& v = Ctx().settings.video;
        EncoderSupport const& enc = Ctx().videoEncoders;
        bool const h265 = v.codec == VideoCodec::H265;
        VideoCodecH265Item().IsEnabled(CanOfferH265(enc));
        VideoCodecCombo().SelectedIndex(h265 ? 1 : 0);
        VideoBitDepth10Item().IsEnabled(CanOfferTenBit(enc));
        VideoBitDepthCombo().SelectedIndex(EffectiveBitDepth(v) == 10 ? 1 : 0);
        VideoBitDepthCombo().IsEnabled(h265 && CanOfferTenBit(enc));
        VideoCodecNote().Text(Str(!CanOfferH265(enc) ? L"VideoCodecNoteNoH265"
                                  : !h265        ? L"VideoCodecNoteH264"
                                  : CanOfferTenBit(enc) ? L"VideoCodecNoteH265"
                                                        : L"VideoCodecNoteNoTenBit"));
        VideoFormatNote().Text(Str(v.container == VideoContainer::Mp4   ? L"VideoFormatNoteMp4"
                                   : v.container == VideoContainer::Mkv ? L"VideoFormatNoteMkv"
                                                                        : L"VideoFormatNoteAuto"));
        VideoQualityNote().Text(Str(v.quality == VideoQuality::Small      ? L"VideoQualityNoteSmall"
                                    : v.quality == VideoQuality::Balanced ? L"VideoQualityNoteBalanced"
                                    : v.quality == VideoQuality::Highest  ? L"VideoQualityNoteHighest"
                                                                          : L"VideoQualityNoteHigh"));

        auto encoderName = [](VideoEncoder e) {
            return Str(e == VideoEncoder::Nvidia ? L"VideoEncoderNvidia" : e == VideoEncoder::Windows ? L"VideoEncoderWindows" : L"VideoEncoderAuto");
        };
        // The list is made once: the encoders are probed at start, and replacing a combo box's items inside its own
        // selection change brings WinUI down. Later updates only enable, disable and select.
        if (m_videoEncoders.empty())
        {
            m_videoEncoders = {VideoEncoder::Automatic};
            for (VideoEncoder e : ListedEncoders(enc)) m_videoEncoders.push_back(e);
            for (VideoEncoder e : m_videoEncoders)
            {
                ComboBoxItem item;
                item.Content(box_value(encoderName(e)));
                VideoEncoderCombo().Items().Append(item);
            }
        }
        int32_t selected = 0;
        for (size_t i = 0; i < m_videoEncoders.size(); ++i)
        {
            // An encoder that cannot make the codec at all (Windows with H.265) is listed but cannot be chosen.
            VideoEncoderCombo().Items().GetAt(static_cast<uint32_t>(i)).as<ComboBoxItem>().IsEnabled(
                m_videoEncoders[i] == VideoEncoder::Automatic || EncoderCan(enc, m_videoEncoders[i], v.codec, 8));
            if (m_videoEncoders[i] == v.encoder) selected = static_cast<int32_t>(i);
        }
        VideoEncoderCombo().SelectedIndex(selected);

        // What a job gets now, with a source MP4 can hold.
        ResolvedVideo const r = ResolveVideo(v, enc, {});
        std::wstring note;
        if (!r.ok) note = Str(L"VideoEncoderNoteNone");
        else
        {
            if (v.encoder != VideoEncoder::Automatic && selected == 0)
                note = std::wstring(StrF(L"VideoEncoderNoteMissing", {std::wstring(encoderName(v.encoder))})) + L" ";
            else if (v.encoder == VideoEncoder::Automatic) note = std::wstring(Str(L"VideoEncoderNoteAuto")) + L" ";
            if (h265 && enc.windowsH264) note += std::wstring(Str(L"VideoEncoderNoteWindowsH265")) + L" ";
            std::wstring const codec = r.codec == VideoCodec::H265 ? std::wstring(StrF(L"VideoCodecNameH265", {std::to_wstring(r.bitDepth)}))
                                                                   : std::wstring(Str(L"VideoCodecNameH264"));
            note += StrF(L"VideoWrittenAs", {codec, std::wstring(encoderName(r.encoder))});
        }
        VideoEncoderNote().Text(note);
        m_loading = was;
    }

    void SettingsDialog::OnVideoChanged(IInspectable const& sender, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        auto& v = Ctx().settings.video;
        auto combo = sender.as<ComboBox>();
        int32_t const i = combo.SelectedIndex();
        if (i < 0) return;
        if (combo == VideoCodecCombo())
        {
            v.codec = i == 1 ? VideoCodec::H265 : VideoCodec::H264;
            // H.265 needs the NVIDIA encoder: a chosen Windows encoder goes back to Automatic (as Settings::Normalize does).
            if (v.codec == VideoCodec::H265 && v.encoder == VideoEncoder::Windows) v.encoder = VideoEncoder::Automatic;
        }
        else if (combo == VideoBitDepthCombo())
        {
            // Only enabled with H.265, where it is the stored choice.
            if (v.codec == VideoCodec::H265) v.h265BitDepth = i == 1 ? 10 : 8;
        }
        else if (combo == VideoFormatCombo() && i <= 2) v.container = static_cast<VideoContainer>(i);
        else if (combo == VideoQualityCombo() && i <= 3) v.quality = static_cast<VideoQuality>(i);
        else if (combo == VideoEncoderCombo() && static_cast<size_t>(i) < m_videoEncoders.size()) v.encoder = m_videoEncoders[i];
        // The rebuild of the encoder list happens after this event, not inside it.
        DispatcherQueue().TryEnqueue([weak = get_weak()] {
            if (auto self = weak.get()) self->UpdateVideoUi();
        });
    }

    void SettingsDialog::OnAfterInterruptedChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.video.afterInterrupted = AfterInterruptedRadios().SelectedIndex() == 1 ? AfterInterrupted::Leave : AfterInterrupted::Ask;
    }

    // ---- advanced: training buckets ------------------------------------------------------------------------------

    // The minimum tier: the ladder from the resolution down, the stored value kept when it is on it, else the lowest.
    void SettingsDialog::UpdateMinimumTiers()
    {
        bool const was = m_loading;
        m_loading = true;
        auto& b = Ctx().settings.options.buckets;
        MinimumTierCombo().Items().Clear();
        int32_t selected = -1, count = 0;
        for (int32_t tier : kTiers)
        {
            if (tier > b.resolution) continue;
            if (tier == b.minimumTier) selected = count;
            MinimumTierCombo().Items().Append(box_value(StrF(L"TierItem", {std::to_wstring(tier)})));
            ++count;
        }
        if (selected < 0)
        {
            selected = count - 1;
            b.minimumTier = kTiers[kTierCount - 1];
        }
        MinimumTierCombo().SelectedIndex(selected);
        m_loading = was;
    }

    void SettingsDialog::OnBucketsChanged(IInspectable const& sender, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        auto& b = Ctx().settings.options.buckets;
        auto combo = sender.as<ComboBox>();
        int32_t const i = combo.SelectedIndex();
        if (i < 0) return;
        if (combo == TrainerCombo()) b.trainer = i == 1 ? Trainer::Musubi : Trainer::AiToolkit;
        else if (combo == TooSmallCombo()) b.tooSmall = i == 1 ? TooSmall::X4ThenLowerTier : TooSmall::LowerTier;
        else if (combo == FaithfulCombo()) b.faithful = i == 1 ? FaithfulSize::Full : FaithfulSize::Reduced;
        else if (combo == ResolutionCombo() && i < kTierCount)
        {
            b.resolution = kTiers[i];
            UpdateMinimumTiers();
        }
        else if (combo == MinimumTierCombo())
        {
            // The list starts at the resolution.
            int32_t n = 0;
            for (int32_t tier : kTiers)
            {
                if (tier > b.resolution) continue;
                if (n++ == i) b.minimumTier = tier;
            }
        }
    }

    // Detail and grain: 0 "Faster" (the cheap recipe more often) to 2 "More faithful".
    void SettingsDialog::OnDetailSliderChanged(IInspectable const&, Controls::Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        Ctx().settings.options.buckets.slider = std::clamp(static_cast<int32_t>(std::lround(e.NewValue())), 0, 2);
    }

    // ---- engine ------------------------------------------------------------------------------------------------

    void SettingsDialog::OnEngineChanged(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        auto& s = Ctx().settings;
        s.flashAttention = FlashAttentionSwitch().IsOn();
        s.int8Attention = Int8AttentionSwitch().IsOn();
        s.int8Fused = Int8FusedSwitch().IsOn();
    }

    void SettingsDialog::OnOverlapChanged(IInspectable const&, Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        Ctx().settings.overlap = SnapToStep(e.NewValue(), 0.05, 0.75, 0.05);
        m_loading = true;
        OverlapValueBox().Value(Ctx().settings.overlap);
        m_loading = false;
    }

    // Typed overlap: clamped by the box, snapped to the slider's step; text that is not a number puts the value back.
    void SettingsDialog::OnOverlapBoxChanged(NumberBox const&, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double const v = e.NewValue();
        if (std::isfinite(v)) Ctx().settings.overlap = SnapToStep(v, 0.05, 0.75, 0.05);
        DispatcherQueue().TryEnqueue([weak = get_weak()] {
            auto self = weak.get();
            if (!self) return;
            self->m_loading = true;
            self->OverlapSlider().Value(Ctx().settings.overlap);
            self->OverlapValueBox().Value(Ctx().settings.overlap);
            self->m_loading = false;
        });
    }

    void SettingsDialog::OnTileCapChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double v = e.NewValue();
        if (!std::isfinite(v))
        {
            box.Value(Ctx().settings.tileCap);
            return;
        }
        Ctx().settings.tileCap = std::clamp(static_cast<int32_t>(std::lround(v)), 1, 256);
    }

    // ---- graphics cards ----------------------------------------------------------------------------------------

    // One check box per CUDA device, labelled "name (memory)". The ticked ones are the saved choice as it resolves
    // against the cards present (Gpus.h); a card the engine does not support is shown disabled. With a single usable
    // card it is ticked and disabled, and at least one card always stays ticked.
    void SettingsDialog::BuildGpuList()
    {
        GpuList().Children().Clear();
        m_gpuBoxes.clear();
        m_gpus = ListGpus(Ctx().engine);
        GpuNone().Visibility(m_gpus.empty() ? Visibility::Visible : Visibility::Collapsed);
        size_t usable = 0;
        for (auto const& g : m_gpus)
            if (g.supported) ++usable;
        auto& s = Ctx().settings;
        GpuChoice choice = ResolveGpus(s.gpus, m_gpus);
        if (usable == 1)
        {
            // The only usable card is the one in use, even when card 0 (the default) is one the engine cannot use.
            for (auto const& g : m_gpus)
                if (g.supported && std::find(choice.devices.begin(), choice.devices.end(), g.index) == choice.devices.end())
                {
                    s.gpus = {g.uuid};
                    choice = ResolveGpus(s.gpus, m_gpus);
                }
        }
        for (auto const& g : m_gpus)
        {
            std::wstring const memory = StrF(L"GpuMemory", {std::to_wstring(std::lround(double(g.totalBytes) / 1073741824.0))}).c_str();
            std::wstring const name = FromUtf8(g.name);
            std::wstring const label = std::wstring(StrF(g.supported ? L"GpuCard" : L"GpuCardUnsupported", {name, memory}));
            CheckBox box;
            box.Content(box_value(label));
            Automation::AutomationProperties::SetName(box, hstring(label));
            box.Tag(box_value(g.index));
            box.IsChecked(g.supported && std::find(choice.devices.begin(), choice.devices.end(), g.index) != choice.devices.end());
            box.IsEnabled(g.supported && usable > 1);
            box.Click({get_weak(), &SettingsDialog::OnGpuClicked}); // weak: the dialog owns the box
            GpuList().Children().Append(box);
            m_gpuBoxes.push_back(box);
        }
    }

    void SettingsDialog::OnGpuClicked(IInspectable const& sender, RoutedEventArgs const&)
    {
        if (m_loading) return;
        auto const clicked = sender.as<CheckBox>();
        std::vector<int32_t> chosen;
        for (auto const& box : m_gpuBoxes)
            if (box.IsChecked().GetBoolean()) chosen.push_back(unbox_value<int32_t>(box.Tag()));
        if (chosen.empty())
        {
            // The last card cannot be unticked.
            clicked.IsChecked(true);
            chosen.push_back(unbox_value<int32_t>(clicked.Tag()));
        }
        else if (chosen.size() > kMaxGpus)
        {
            // One engine uses at most eight cards.
            clicked.IsChecked(false);
            chosen.erase(std::remove(chosen.begin(), chosen.end(), unbox_value<int32_t>(clicked.Tag())), chosen.end());
        }
        // Saved by card UUID, so the choice follows the card when the numbering changes. The main window reloads the
        // model on the new cards when this dialog closes.
        Ctx().settings.gpus = GpusToSave(m_gpus, chosen);
    }

    // ---- about -------------------------------------------------------------------------------------------------

    void SettingsDialog::LoadAbout()
    {
        AboutTitle().Text(StrF(L"AboutTitleFormat", {kAppName, FromUtf8(kAppVersion)}));
        AboutVersions().Text(Str(L"AboutText"));
        std::ifstream f(fs::path(Ctx().homeDir) / L"THIRD_PARTY_NOTICES.md", std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        NoticesText().Text(text.empty() ? Str(L"NoticesMissing") : hstring(FromUtf8(text)));
    }
}
