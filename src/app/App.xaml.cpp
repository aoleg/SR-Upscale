#include "pch.h"
#include "App.xaml.h"
#include "MainWindow.xaml.h"
#include "AppContext.h"
#include "CrashLog.h"

#include <cstdio>

using namespace winrt;
using namespace Microsoft::UI::Xaml;

namespace winrt::SRUpscale::implementation
{
    App::App()
    {
        srup_app::Ctx().Load();
        // SRUpscale.log beside the settings: what is known when the application ends unexpectedly (CrashLog.h).
        srup_app::StartCrashLog(srup_app::Ctx().homeDir, srup_app::kAppVersion);
        // An exception no handler took: noted in the log, then the application ends as before (not marked handled).
        UnhandledException([](IInspectable const&, UnhandledExceptionEventArgs const& e) {
            char code[16];
            std::snprintf(code, sizeof code, "0x%08X", static_cast<uint32_t>(e.Exception().value));
            srup_app::LogCrashNote("crash: unhandled exception in the window: " + srup_app::ToUtf8(e.Message()) + " (" + code + ")");
#if defined(_DEBUG)
            if (IsDebuggerPresent()) __debugbreak();
#endif
        });
    }

    void App::OnLaunched([[maybe_unused]] LaunchActivatedEventArgs const& e)
    {
        window = make<MainWindow>();
        window.Activate();
    }
}
