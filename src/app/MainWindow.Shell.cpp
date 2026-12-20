// The window's place in the Windows shell: its icon; its taskbar identity, so that pinning the running window pins the
// launcher at the top of the release folder and not the exe in res\ (Layout.h); and the files given on the command line
// (files dropped on the launcher or on the exe, "Open with").
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "IconIds.h"
#include "Layout.h"

#include <propkey.h>
#include <propvarutil.h>
#include <shellapi.h>
#include <shobjidl.h>

using namespace winrt;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        void SetString(IPropertyStore* store, PROPERTYKEY const& key, std::wstring const& value)
        {
            PROPVARIANT v;
            if (value.empty()) PropVariantInit(&v);
            else if (FAILED(InitPropVariantFromString(value.c_str(), &v))) return;
            store->SetValue(key, v);
            PropVariantClear(&v);
        }
    }

    // The relaunch command only counts together with an explicit AppUserModel ID on the same window; all four are set
    // together, and taken away again before the window goes (set = false).
    void MainWindow::SetTaskbarIdentity(bool set)
    {
        if (!m_hwnd) return;
        com_ptr<IPropertyStore> store;
        if (FAILED(SHGetPropertyStoreForWindow(m_hwnd, IID_PPV_ARGS(store.put())))) return;
        std::wstring const launcher = Ctx().launcherPath;
        SetString(store.get(), PKEY_AppUserModel_ID, set ? srup_layout::kAppUserModelId : L"");
        SetString(store.get(), PKEY_AppUserModel_RelaunchCommand, set ? L"\"" + launcher + L"\"" : L"");
        SetString(store.get(), PKEY_AppUserModel_RelaunchDisplayNameResource, set ? std::wstring(kAppName) : L"");
        // "<file>,-<id>" names an icon by resource ID; the launcher's icon is the one this window shows.
        std::wstring const icon = launcher + L",-" + std::to_wstring(IDI_SRUP_APP);
        SetString(store.get(), PKEY_AppUserModel_RelaunchIconResource, set ? icon : L"");
        store->Commit();
    }

    // The title bar and the taskbar show the exe's own icon (IconIds.h), loaded at the sizes for the window's DPI: the
    // .ico has a drawing for each common size, so Windows need not scale one. Called again when the DPI changes. (Not
    // LoadIconWithScaleDown: it is only in Common Controls 6, which this exe does not load.)
    void MainWindow::SetWindowIcon(UINT dpi)
    {
        if (!m_hwnd) return;
        if (dpi == 0) dpi = GetDpiForWindow(m_hwnd);
        auto load = [dpi](int metricX, int metricY) {
            return static_cast<HICON>(LoadImageW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(IDI_SRUP_APP), IMAGE_ICON,
                                                 GetSystemMetricsForDpi(metricX, dpi),
                                                 GetSystemMetricsForDpi(metricY, dpi), LR_DEFAULTCOLOR));
        };
        HICON smallIcon = load(SM_CXSMICON, SM_CYSMICON);
        HICON bigIcon = load(SM_CXICON, SM_CYICON);
        if (smallIcon) SendMessageW(m_hwnd, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(smallIcon));
        if (bigIcon) SendMessageW(m_hwnd, WM_SETICON, ICON_BIG, reinterpret_cast<LPARAM>(bigIcon));
        if (smallIcon && m_iconSmall) DestroyIcon(m_iconSmall);
        if (bigIcon && m_iconBig) DestroyIcon(m_iconBig);
        if (smallIcon) m_iconSmall = smallIcon;
        if (bigIcon) m_iconBig = bigIcon;
    }

    // Every argument after the program's name that names an existing file or folder is opened as if dropped on the
    // window; anything else is ignored.
    void MainWindow::OpenCommandLineFiles()
    {
        SetupVideo(); // the video jobs left unfinished come first, as paused items
        int count = 0;
        LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &count);
        if (!argv) return;
        std::vector<std::wstring> paths;
        for (int i = 1; i < count; ++i)
            if (GetFileAttributesW(argv[i]) != INVALID_FILE_ATTRIBUTES) paths.emplace_back(argv[i]);
        LocalFree(argv);
        if (paths.empty()) OpenPlayerTest(); // a test video for the player, when asked for (MainWindow.Player.cpp)
        else AddPaths(std::move(paths));
    }
}
