#include "pch.h"
#include "App.xaml.h"
#include "MainWindow.xaml.h"
#include "AppContext.h"
#include "SingleInstance.h"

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
        // One window per copy (SingleInstance.h); the launcher hands files over before it starts this exe, this covers a
        // direct start and two starts at the same moment. The first start holds the mutex for its lifetime (the handle is
        // never closed); a later one waits up to 5 s for the first one's window, hands it the files and ends.
        std::wstring const key = srup_single::HomeKey(srup_app::Ctx().homeDir);
        HANDLE const instance = CreateMutexW(nullptr, FALSE, srup_single::MutexName(key).c_str());
        bool const another = instance && GetLastError() == ERROR_ALREADY_EXISTS;
        if (another)
        {
            std::vector<std::wstring> const paths = srup_single::CommandLinePaths();
            for (int i = 0; i < 50; ++i)
            {
                if (srup_single::ForwardToRunning(key, paths, 5000))
                {
                    Exit();
                    return;
                }
                if (srup_single::FindForwardWindow(key)) break; // there, but not answering: this start opens its own
                Sleep(100);
            }
        }
        window = make<MainWindow>();
        window.Activate();
    }
}
