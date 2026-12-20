#pragma once
#include "SettingsDialog.g.h"

#include "Gpus.h"
#include "ModelsHost.h"
#include "VideoOptions.h"

namespace winrt::SRUpscale::implementation
{
    struct SettingsDialog : SettingsDialogT<SettingsDialog>
    {
        SettingsDialog();
        void InitializeComponent();
        // The main window's models and downloads; set before the dialog is shown, released when it closes.
        void SetHost(srup_app::ModelsHost* host);

        void OnSectionChanged(Microsoft::UI::Xaml::Controls::SelectorBar const&, Microsoft::UI::Xaml::Controls::SelectorBarSelectionChangedEventArgs const&);
        Windows::Foundation::IAsyncAction OnBrowseModelsFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnResetModelsFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        Windows::Foundation::IAsyncAction OnBrowseVaeFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnAutoVaeFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnRescan(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnOutputLocationChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnSuffixChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::TextChangedEventArgs const&);
        Windows::Foundation::IAsyncAction OnBrowseOutputFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnFormatChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnJpegQualityChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        Windows::Foundation::IAsyncAction OnBrowseTreeCopyFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnTreeCopyBesideClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnVideoChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnAfterInterruptedChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnGreyToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnBucketsChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnDetailSliderChanged(Windows::Foundation::IInspectable const&,
                                   Microsoft::UI::Xaml::Controls::Primitives::RangeBaseValueChangedEventArgs const&);
        void OnEngineChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnOverlapChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::Primitives::RangeBaseValueChangedEventArgs const&);
        void OnOverlapBoxChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnTileCapChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnGpuClicked(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);

    private:
        void LoadFromSettings();
        void RefreshModels();
        void UpdateDownloadRows();
        void UpdateOutputUi();
        void UpdateVideoUi();
        void BuildGpuList();
        void UpdateMinimumTiers();
        void LoadAbout();
        HWND OwnerWindow();
        srup_app::ModelsHost* m_host = nullptr;
        struct OfficialRow
        {
            srup_app::OfficialId id{};
            Microsoft::UI::Xaml::Controls::Button download{nullptr}, pause{nullptr}, cancel{nullptr};
            Microsoft::UI::Xaml::Controls::StackPanel progress{nullptr};
            Microsoft::UI::Xaml::Controls::TextBlock status{nullptr};
            Microsoft::UI::Xaml::Controls::ProgressBar bar{nullptr};
        };
        std::vector<OfficialRow> m_officialRows;
        std::vector<srup_app::VideoEncoder> m_videoEncoders;           // the encoder list's entries, Automatic first
        std::vector<srup_app::GpuInfo> m_gpus;                         // the CUDA devices, as the engine lists them
        std::vector<Microsoft::UI::Xaml::Controls::CheckBox> m_gpuBoxes; // one per entry of m_gpus
        bool m_loading = true; // true until the stored values are in the controls: XAML loading fires change events (a slider coerced to its minimum)
    };
}

namespace winrt::SRUpscale::factory_implementation
{
    struct SettingsDialog : SettingsDialogT<SettingsDialog, implementation::SettingsDialog>
    {
    };
}
