// "Rebuild small faces" in the main window: its switch.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    // Off and dimmed, with the reason, while a video is shown; the setting is kept.
    void MainWindow::UpdateSmallFacesUi()
    {
        bool const was = m_loading;
        m_loading = true;
        QueueItem const* const item = m_queue.Find(m_current);
        bool const video = item && item->kind == ItemKind::Video;
        SmallFacesSwitch().IsEnabled(!video);
        SmallFacesSwitch().IsOn(!video && Ctx().settings.options.smallFaces);
        hstring const note = video ? Str(L"SmallFacesNoteVideo") : hstring();
        if (SmallFacesNote().Text() != note) SmallFacesNote().Text(note);
        SmallFacesNote().Visibility(note.empty() ? Visibility::Collapsed : Visibility::Visible);
        m_loading = was;
    }

    void MainWindow::OnSmallFacesToggled(Windows::Foundation::IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.options.smallFaces = SmallFacesSwitch().IsOn();
        OnPostOptionsChanged();
    }
}
