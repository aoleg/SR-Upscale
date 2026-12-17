#include "pch.h"
#include "App.xaml.h"
#include "MainWindow.xaml.h"
#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;

namespace winrt::SRUpscale::implementation
{
    App::App()
    {
        srup_app::Ctx().Load();
#if defined(_DEBUG)
        UnhandledException([](IInspectable const&, UnhandledExceptionEventArgs const& e) {
            if (IsDebuggerPresent())
            {
                auto message = e.Message();
                __debugbreak();
            }
        });
#endif
    }

    void App::OnLaunched([[maybe_unused]] LaunchActivatedEventArgs const& e)
    {
        window = make<MainWindow>();
        window.Activate();
    }
}
