// The "SR Upscale" entry of Explorer's Send to menu: a shortcut in the user's SendTo folder that starts this copy of
// the program with the chosen pictures and folders (SingleInstance.h hands them to the open window). Plain Win32 and
// COM; the calling thread must have COM initialised.
#pragma once

#include <string>

namespace srup_app
{
    // ...\SendTo\SR Upscale.lnk; empty when Windows does not say where the folder is.
    std::wstring SendToShortcutPath();
    // The entry is there and starts `program` (case aside).
    bool SendToIsThis(std::wstring const& program);
    // On: the entry starts `program` (made, or replaced when it started another copy). Off: an entry that starts an SR
    // Upscale is removed; any other shortcut of that name is left alone. False with the reason when that failed.
    bool SetSendTo(bool on, std::wstring const& program, std::wstring& error);

    // ---- parts, for the tests ----
    bool WriteShortcut(std::wstring const& lnk, std::wstring const& target, std::wstring const& description, std::wstring& error);
    std::wstring ShortcutTarget(std::wstring const& lnk); // empty: no shortcut there, or not readable
}
