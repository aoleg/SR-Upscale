#include "pch.h"
#include "Pickers.h"

#include <shobjidl_core.h>

namespace srup_app
{
    namespace
    {
        void SetStartFolder(IFileDialog* dlg, std::wstring const& folder)
        {
            if (folder.empty()) return;
            winrt::com_ptr<IShellItem> item;
            if (SUCCEEDED(SHCreateItemFromParsingName(folder.c_str(), nullptr, IID_PPV_ARGS(item.put()))))
                dlg->SetFolder(item.get());
        }

        void SetFilters(IFileDialog* dlg, std::vector<FileFilter> const& filters)
        {
            if (filters.empty()) return;
            std::vector<COMDLG_FILTERSPEC> spec;
            for (auto const& f : filters) spec.push_back({f.name.c_str(), f.pattern.c_str()});
            dlg->SetFileTypes(static_cast<UINT>(spec.size()), spec.data());
            dlg->SetFileTypeIndex(1);
        }

        std::wstring ItemPath(IShellItem* item)
        {
            PWSTR p = nullptr;
            std::wstring out;
            if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &p)) && p)
            {
                out = p;
                CoTaskMemFree(p);
            }
            return out;
        }
    }

    std::vector<std::wstring> PickOpenFiles(HWND owner, std::wstring const& title, std::vector<FileFilter> const& filters,
                                            std::wstring const& startFolder, bool multiple)
    {
        std::vector<std::wstring> out;
        auto dlg = winrt::create_instance<IFileOpenDialog>(CLSID_FileOpenDialog);
        FILEOPENDIALOGOPTIONS opts{};
        dlg->GetOptions(&opts);
        opts |= FOS_FORCEFILESYSTEM | FOS_FILEMUSTEXIST | FOS_PATHMUSTEXIST;
        if (multiple) opts |= FOS_ALLOWMULTISELECT;
        dlg->SetOptions(opts);
        dlg->SetTitle(title.c_str());
        SetFilters(dlg.get(), filters);
        SetStartFolder(dlg.get(), startFolder);
        if (dlg->Show(owner) != S_OK) return out;
        winrt::com_ptr<IShellItemArray> items;
        if (FAILED(dlg->GetResults(items.put()))) return out;
        DWORD count = 0;
        items->GetCount(&count);
        for (DWORD i = 0; i < count; ++i)
        {
            winrt::com_ptr<IShellItem> item;
            if (SUCCEEDED(items->GetItemAt(i, item.put())))
            {
                auto p = ItemPath(item.get());
                if (!p.empty()) out.push_back(p);
            }
        }
        return out;
    }

    std::wstring PickFolder(HWND owner, std::wstring const& title, std::wstring const& startFolder)
    {
        auto dlg = winrt::create_instance<IFileOpenDialog>(CLSID_FileOpenDialog);
        FILEOPENDIALOGOPTIONS opts{};
        dlg->GetOptions(&opts);
        dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
        dlg->SetTitle(title.c_str());
        SetStartFolder(dlg.get(), startFolder);
        if (dlg->Show(owner) != S_OK) return {};
        winrt::com_ptr<IShellItem> item;
        if (FAILED(dlg->GetResult(item.put()))) return {};
        return ItemPath(item.get());
    }

    std::wstring PickSaveFile(HWND owner, std::wstring const& title, std::vector<FileFilter> const& filters,
                              std::wstring const& startFolder, std::wstring const& fileName, std::wstring const& defaultExt,
                              unsigned filterIndex)
    {
        auto dlg = winrt::create_instance<IFileSaveDialog>(CLSID_FileSaveDialog);
        FILEOPENDIALOGOPTIONS opts{};
        dlg->GetOptions(&opts);
        // Not FOS_STRICTFILETYPES: a typed name whose extension names another of the types ("x.webp" while JPEG is
        // selected) keeps it, instead of getting the selected type's extension added ("x.webp.jpg"). A name typed
        // without an extension still gets the selected type's.
        dlg->SetOptions(opts | FOS_FORCEFILESYSTEM | FOS_OVERWRITEPROMPT | FOS_PATHMUSTEXIST);
        dlg->SetTitle(title.c_str());
        SetFilters(dlg.get(), filters);
        if (filterIndex > 0 && filterIndex <= filters.size()) dlg->SetFileTypeIndex(filterIndex);
        SetStartFolder(dlg.get(), startFolder);
        if (!fileName.empty()) dlg->SetFileName(fileName.c_str());
        if (!defaultExt.empty()) dlg->SetDefaultExtension(defaultExt.c_str());
        if (dlg->Show(owner) != S_OK) return {};
        winrt::com_ptr<IShellItem> item;
        if (FAILED(dlg->GetResult(item.put()))) return {};
        return ItemPath(item.get());
    }
}
