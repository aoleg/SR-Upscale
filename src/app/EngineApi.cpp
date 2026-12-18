#include <windows.h>

#include "EngineApi.h"

namespace srup_app
{
    ApiLoad LoadEngineApi(std::wstring const& folder, EngineApi& api, std::wstring& detail)
    {
        std::wstring const path = folder + L"srupengine.dll";
        detail.clear();
        if (GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES)
        {
            detail = path;
            return ApiLoad::Missing;
        }
        // The DLL's own folder first, then the system's; never the current directory or PATH.
        HMODULE module = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!module)
        {
            wchar_t text[512]{};
            DWORD const code = GetLastError();
            FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, text, 512, nullptr);
            detail = text;
            while (!detail.empty() && (detail.back() == L'\n' || detail.back() == L'\r' || detail.back() == L' ')) detail.pop_back();
            if (detail.empty()) detail = L"error " + std::to_wstring(code);
            return ApiLoad::Unusable;
        }
        // The version first: an older engine lacks functions this one calls, and must be refused as "another version"
        // rather than as a missing function.
        {
            auto const versionFn = reinterpret_cast<decltype(&::srup_api_version)>(reinterpret_cast<void*>(GetProcAddress(module, "srup_api_version")));
            if (!versionFn)
            {
                detail = L"srup_api_version";
                FreeLibrary(module);
                return ApiLoad::Unusable;
            }
            uint32_t const found = versionFn();
            if (found != SRUP_API_VERSION)
            {
                detail = std::to_wstring(found);
                FreeLibrary(module);
                return ApiLoad::WrongVersion;
            }
        }
        EngineApi loaded;
#define SRUP_APP_WIDE2(text) L##text
#define SRUP_APP_WIDE(text) SRUP_APP_WIDE2(text)
#define SRUP_APP_RESOLVE(name)                                                                                         \
    loaded.name = reinterpret_cast<decltype(loaded.name)>(reinterpret_cast<void*>(GetProcAddress(module, #name)));    \
    if (!loaded.name)                                                                                                  \
    {                                                                                                                  \
        detail = SRUP_APP_WIDE(#name);                                                                                 \
        FreeLibrary(module);                                                                                           \
        return ApiLoad::Unusable;                                                                                      \
    }
        SRUP_APP_FUNCTIONS(SRUP_APP_RESOLVE)
#undef SRUP_APP_RESOLVE
#undef SRUP_APP_WIDE
#undef SRUP_APP_WIDE2
        uint32_t const version = loaded.srup_api_version();
        if (version != SRUP_API_VERSION)
        {
            detail = std::to_wstring(version);
            FreeLibrary(module);
            return ApiLoad::WrongVersion;
        }
        api = loaded;
        return ApiLoad::Ok;
    }

    EngineError CaptureError(EngineApi const& api, srup_status status)
    {
        EngineError e;
        e.status = status;
        if (status == SRUP_OK) return e;
        if (char const* m = api.srup_last_error_message()) e.message = m;
        if (status == SRUP_E_DEVICE_OUT_OF_MEMORY) api.srup_last_error_memory(&e.neededBytes, &e.freeBytes);
        return e;
    }
}
