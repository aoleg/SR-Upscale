#include "SendTo.h"

#include <windows.h>
#include <knownfolders.h>
#include <objbase.h>
#include <shlobj_core.h>
#include <shobjidl_core.h>

#include <iterator>

#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "uuid.lib")

namespace srup_app
{
    namespace
    {
        std::wstring FileNameOf(std::wstring const& path)
        {
            size_t const slash = path.find_last_of(L"\\/");
            return slash == std::wstring::npos ? path : path.substr(slash + 1);
        }

        std::wstring Reason(HRESULT hr)
        {
            wchar_t* text = nullptr;
            DWORD const n = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr,
                                           DWORD(hr), 0, reinterpret_cast<wchar_t*>(&text), 0, nullptr);
            std::wstring s = n ? std::wstring(text, n) : L"error " + std::to_wstring(hr);
            if (text) LocalFree(text);
            while (!s.empty() && (s.back() == L'\n' || s.back() == L'\r' || s.back() == L' ' || s.back() == L'.')) s.pop_back();
            return s;
        }

        // The shortcut starts an SR Upscale (the launcher or the application), of any copy.
        bool StartsSrUpscale(std::wstring const& target)
        {
            std::wstring const name = FileNameOf(target);
            return _wcsicmp(name.c_str(), L"SRUpscale.exe") == 0 || _wcsicmp(name.c_str(), L"SRUpscale.App.exe") == 0;
        }
    }

    std::wstring SendToShortcutPath()
    {
        PWSTR folder = nullptr;
        std::wstring path;
        if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_SendTo, KF_FLAG_DEFAULT, nullptr, &folder)) && folder) path = std::wstring(folder) + L"\\SR Upscale.lnk";
        CoTaskMemFree(folder);
        return path;
    }

    bool WriteShortcut(std::wstring const& lnk, std::wstring const& target, std::wstring const& description, std::wstring& error)
    {
        IShellLinkW* link = nullptr;
        HRESULT hr = CoCreateInstance(CLSID_ShellLink, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&link));
        if (SUCCEEDED(hr))
        {
            size_t const slash = target.find_last_of(L"\\/");
            link->SetPath(target.c_str());
            if (slash != std::wstring::npos) link->SetWorkingDirectory(target.substr(0, slash).c_str());
            link->SetIconLocation(target.c_str(), 0);
            link->SetDescription(description.c_str());
            IPersistFile* file = nullptr;
            hr = link->QueryInterface(IID_PPV_ARGS(&file));
            if (SUCCEEDED(hr))
            {
                hr = file->Save(lnk.c_str(), TRUE);
                file->Release();
            }
            link->Release();
        }
        if (FAILED(hr)) error = Reason(hr);
        return SUCCEEDED(hr);
    }

    std::wstring ShortcutTarget(std::wstring const& lnk)
    {
        if (GetFileAttributesW(lnk.c_str()) == INVALID_FILE_ATTRIBUTES) return {};
        std::wstring target;
        IShellLinkW* link = nullptr;
        if (SUCCEEDED(CoCreateInstance(CLSID_ShellLink, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&link))))
        {
            IPersistFile* file = nullptr;
            if (SUCCEEDED(link->QueryInterface(IID_PPV_ARGS(&file))))
            {
                wchar_t path[MAX_PATH * 4] = L"";
                if (SUCCEEDED(file->Load(lnk.c_str(), STGM_READ)) && SUCCEEDED(link->GetPath(path, int(std::size(path)), nullptr, SLGP_RAWPATH)))
                    target = path;
                file->Release();
            }
            link->Release();
        }
        return target;
    }

    bool SendToIsThis(std::wstring const& program)
    {
        std::wstring const lnk = SendToShortcutPath();
        if (lnk.empty() || program.empty()) return false;
        std::wstring const target = ShortcutTarget(lnk);
        return !target.empty() && _wcsicmp(target.c_str(), program.c_str()) == 0;
    }

    bool SetSendTo(bool on, std::wstring const& program, std::wstring& error)
    {
        std::wstring const lnk = SendToShortcutPath();
        if (lnk.empty())
        {
            error = L"Windows did not say where the Send to folder is";
            return false;
        }
        if (on) return WriteShortcut(lnk, program, L"Upscale with SR Upscale", error);
        std::wstring const target = ShortcutTarget(lnk);
        if (target.empty() || !StartsSrUpscale(target)) return true; // none, or not ours to remove
        if (DeleteFileW(lnk.c_str()) || GetLastError() == ERROR_FILE_NOT_FOUND) return true;
        error = Reason(HRESULT_FROM_WIN32(GetLastError()));
        return false;
    }
}
