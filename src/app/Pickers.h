// Native file and folder dialogs (IFileOpenDialog / IFileSaveDialog). Modal to the owner window; they run their own
// message loop, as every Windows program's Open dialog does. Unicode paths throughout.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace srup_app
{
    struct FileFilter
    {
        std::wstring name;    // "Images"
        std::wstring pattern; // "*.png;*.jpg"
    };

    // Returns the chosen files (empty if cancelled). startFolder may be empty.
    std::vector<std::wstring> PickOpenFiles(HWND owner, std::wstring const& title, std::vector<FileFilter> const& filters,
                                            std::wstring const& startFolder, bool multiple);
    std::wstring PickFolder(HWND owner, std::wstring const& title, std::wstring const& startFolder);
    // filterIndex: the type shown first (1-based, 0 = the first). A name typed without an extension gets the selected
    // type's; one typed with an extension keeps it (the caller decides what to do with an extension it does not know).
    std::wstring PickSaveFile(HWND owner, std::wstring const& title, std::vector<FileFilter> const& filters,
                              std::wstring const& startFolder, std::wstring const& fileName, std::wstring const& defaultExt,
                              unsigned filterIndex = 0);
}
