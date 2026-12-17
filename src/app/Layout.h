// The release folder's layout, shared by the application and its launcher:
//   <home>\SRUpscale.exe            the launcher, the program the user starts and pins
//   <home>\res\SRUpscale.App.exe    the application, with srupengine.dll and the Windows App SDK files beside it
// The application treats <home> as its own folder (settings, the default models folder) whether it was started
// through the launcher or directly.
#pragma once

namespace srup_layout
{
    inline constexpr wchar_t kLauncherName[] = L"SRUpscale.exe";
    inline constexpr wchar_t kAppFolder[] = L"res";
    inline constexpr wchar_t kAppExeName[] = L"SRUpscale.App.exe";
    // The taskbar identity of the main window, so that a pinned window starts the launcher.
    inline constexpr wchar_t kAppUserModelId[] = L"SRUpscale.Desktop";
}
