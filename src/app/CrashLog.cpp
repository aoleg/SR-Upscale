#include "CrashLog.h"

#include <windows.h>
#include <winevt.h>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <exception>
#include <vector>

#pragma comment(lib, "wevtapi.lib")

namespace srup_app
{
    namespace
    {
        constexpr wchar_t kLogName[] = L"SRUpscale.log";
        constexpr size_t kLogMax = 256 * 1024;  // past this the log is cut back to its last kLogKeep bytes
        constexpr size_t kLogKeep = 192 * 1024;

        // Fixed buffers: the crash handlers use them without allocating.
        wchar_t g_folder[1024];   // with a trailing backslash; empty: not started
        wchar_t g_logPath[1100];
        wchar_t g_markPath[1100];
        char g_about[160];        // "SR Upscale 0.2.3, Windows 10.0.26200"
        char g_engine[48];        // ", engine 0.2.3"
        HANDLE g_mark = INVALID_HANDLE_VALUE;
        LPTOP_LEVEL_EXCEPTION_FILTER g_previousFilter = nullptr;
        std::terminate_handler g_previousTerminate = nullptr;

        // One line at the end of the log, without allocating (the crash handlers use it too). Each line is one append
        // of its own, so lines from two windows or threads do not mix.
        void AppendLine(char const* text)
        {
            if (!g_logPath[0]) return;
            SYSTEMTIME t;
            GetLocalTime(&t);
            char line[2048];
            size_t const n = FormatLogLine(line, sizeof line, t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond, text);
            HANDLE h = CreateFileW(g_logPath, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) return;
            DWORD written = 0;
            WriteFile(h, line, DWORD(n), &written, nullptr);
            CloseHandle(h);
        }

        // The mark says the process crashed (read at the next start).
        void MarkCrashed()
        {
            if (g_mark == INVALID_HANDLE_VALUE) return;
            DWORD written = 0;
            WriteFile(g_mark, "crash\n", 6, &written, nullptr);
        }

        void AppendAbout(char* text, size_t cap)
        {
            strncat_s(text, cap, "; ", _TRUNCATE);
            strncat_s(text, cap, g_about, _TRUNCATE);
            strncat_s(text, cap, g_engine, _TRUNCATE);
        }

        LONG WINAPI OnUnhandledException(EXCEPTION_POINTERS* ep)
        {
            static volatile LONG entered = 0;
            if (ep && ep->ExceptionRecord && InterlockedExchange(&entered, 1) == 0)
            {
                EXCEPTION_RECORD const& r = *ep->ExceptionRecord;
                char module[MAX_PATH] = "an unknown module";
                uintptr_t offset = reinterpret_cast<uintptr_t>(r.ExceptionAddress);
                HMODULE m = nullptr;
                if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                       static_cast<LPCWSTR>(r.ExceptionAddress), &m))
                {
                    wchar_t path[MAX_PATH];
                    if (DWORD const n = GetModuleFileNameW(m, path, MAX_PATH); n > 0 && n < MAX_PATH)
                    {
                        wchar_t const* name = wcsrchr(path, L'\\'); // the file name only: the folders may name the user
                        WideCharToMultiByte(CP_UTF8, 0, name ? name + 1 : path, -1, module, int(sizeof module), nullptr, nullptr);
                        offset -= reinterpret_cast<uintptr_t>(m);
                    }
                }
                char detail[96] = "";
                if (r.ExceptionCode == 0xE06D7363) strcpy_s(detail, " (a C++ exception)"); // its message follows, from std::terminate
                else if (r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r.NumberParameters >= 2)
                    _snprintf_s(detail, sizeof detail, _TRUNCATE, " (access violation %s 0x%llX)",
                                r.ExceptionInformation[0] == 1 ? "writing" : r.ExceptionInformation[0] == 8 ? "executing" : "reading",
                                static_cast<unsigned long long>(r.ExceptionInformation[1]));
                char text[1024];
                _snprintf_s(text, sizeof text, _TRUNCATE, "crash: exception 0x%08lX%s at %s+0x%llX, thread %lu", r.ExceptionCode, detail, module,
                            static_cast<unsigned long long>(offset), GetCurrentThreadId());
                AppendAbout(text, sizeof text);
                AppendLine(text);
                MarkCrashed();
            }
            return g_previousFilter ? g_previousFilter(ep) : EXCEPTION_CONTINUE_SEARCH;
        }

        [[noreturn]] void OnTerminate()
        {
            static volatile LONG entered = 0;
            if (InterlockedExchange(&entered, 1) == 0)
            {
                char text[1024] = "crash: std::terminate without an exception";
                if (std::exception_ptr const e = std::current_exception())
                {
                    try
                    {
                        std::rethrow_exception(e);
                    }
                    catch (std::exception const& x)
                    {
                        std::string const what = RedactPaths(x.what());
                        _snprintf_s(text, sizeof text, _TRUNCATE, "crash: unhandled exception: %s", what.c_str());
                    }
                    catch (...)
                    {
                        strcpy_s(text, "crash: unhandled exception of an unknown type");
                    }
                }
                AppendAbout(text, sizeof text);
                AppendLine(text);
                MarkCrashed();
            }
            if (g_previousTerminate) g_previousTerminate();
            std::abort();
        }

        uint64_t FileTime64(FILETIME const& f) { return (uint64_t(f.dwHighDateTime) << 32) | f.dwLowDateTime; }

        std::string LocalTimeText(uint64_t fileTime)
        {
            FILETIME utc{DWORD(fileTime), DWORD(fileTime >> 32)}, local{};
            SYSTEMTIME t{};
            if (!FileTimeToLocalFileTime(&utc, &local) || !FileTimeToSystemTime(&local, &t)) return "an unknown time";
            char s[32];
            _snprintf_s(s, sizeof s, _TRUNCATE, "%04u-%02u-%02u %02u:%02u:%02u", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
            return s;
        }

        std::string Utf8(wchar_t const* w, size_t n)
        {
            if (n == 0) return {};
            int const size = WideCharToMultiByte(CP_UTF8, 0, w, int(n), nullptr, 0, nullptr, nullptr);
            std::string s(size_t(size > 0 ? size : 0), '\0');
            if (size > 0) WideCharToMultiByte(CP_UTF8, 0, w, int(n), s.data(), size, nullptr, nullptr);
            return s;
        }

        // The Application Error events (ID 1000) about the process of the mark, newest first.
        std::vector<AppErrorEvent> FindAppErrors(RunMark const& m)
        {
            std::vector<AppErrorEvent> found;
            FILETIME now{};
            GetSystemTimeAsFileTime(&now);
            uint64_t const nowTime = FileTime64(now);
            if (m.created == 0 || m.created > nowTime) return found;
            unsigned long long const ageMs = (nowTime - m.created) / 10000 + 60000;
            wchar_t query[256];
            _snwprintf_s(query, _countof(query), _TRUNCATE,
                         L"*[System[Provider[@Name='Application Error'] and (EventID=1000) and TimeCreated[timediff(@SystemTime) <= %llu]]]", ageMs);
            EVT_HANDLE q = EvtQuery(nullptr, L"Application", query, EvtQueryChannelPath | EvtQueryReverseDirection);
            if (!q) return found;
            std::vector<wchar_t> buffer(8192);
            EVT_HANDLE events[16];
            DWORD returned = 0, scanned = 0;
            while (scanned < 256 && EvtNext(q, 16, events, 2000, 0, &returned))
            {
                for (DWORD i = 0; i < returned; ++i)
                {
                    DWORD used = 0, properties = 0;
                    BOOL ok = EvtRender(nullptr, events[i], EvtRenderEventXml, DWORD(buffer.size() * sizeof(wchar_t)), buffer.data(), &used, &properties);
                    if (!ok && GetLastError() == ERROR_INSUFFICIENT_BUFFER)
                    {
                        buffer.resize(used / sizeof(wchar_t) + 1);
                        ok = EvtRender(nullptr, events[i], EvtRenderEventXml, DWORD(buffer.size() * sizeof(wchar_t)), buffer.data(), &used, &properties);
                    }
                    AppErrorEvent e;
                    if (ok && ParseAppErrorEvent(Utf8(buffer.data(), wcsnlen(buffer.data(), buffer.size())), e) && SameProcess(e, m)) found.push_back(e);
                    EvtClose(events[i]);
                }
                scanned += returned;
            }
            EvtClose(q);
            return found;
        }

        std::string XmlUnescape(std::string s)
        {
            static char const* const from[] = {"&lt;", "&gt;", "&quot;", "&apos;", "&amp;"};
            static char const to[] = {'<', '>', '"', '\'', '&'};
            for (size_t k = 0; k < 5; ++k)
                for (size_t p = 0; (p = s.find(from[k], p)) != std::string::npos; ++p) s.replace(p, strlen(from[k]), 1, to[k]);
            return s;
        }

        // <Data Name='name'>value</Data>, either quote.
        std::string DataValue(std::string const& xml, char const* name)
        {
            for (char const q : {'\'', '"'})
            {
                std::string const key = std::string("<Data Name=") + q + name + q + ">";
                size_t p = xml.find(key);
                if (p == std::string::npos) continue;
                p += key.size();
                size_t const end = xml.find("</Data>", p);
                return end == std::string::npos ? std::string() : XmlUnescape(xml.substr(p, end - p));
            }
            return {};
        }

        std::string AttributeValue(std::string const& xml, char const* element, char const* attribute)
        {
            size_t p = xml.find(std::string("<") + element);
            if (p == std::string::npos) return {};
            size_t const close = xml.find('>', p);
            p = xml.find(std::string(attribute) + "=", p);
            if (p == std::string::npos || p > close) return {};
            p += strlen(attribute) + 1;
            if (p >= xml.size()) return {};
            char const q = xml[p];
            size_t const end = xml.find(q, p + 1);
            return end == std::string::npos ? std::string() : xml.substr(p + 1, end - p - 1);
        }

        uint64_t Number(std::string const& s)
        {
            if (s.empty()) return 0;
            char* end = nullptr;
            unsigned long long const v = std::strtoull(s.c_str(), &end, 0);
            return end && *end == '\0' ? v : 0;
        }
    }

    // ---- parts ----

    std::wstring RunMarkName(RunMark const& m)
    {
        wchar_t name[96];
        _snwprintf_s(name, _countof(name), _TRUNCATE, L"SRUpscale-%lu-%llx.running", static_cast<unsigned long>(m.pid),
                     static_cast<unsigned long long>(m.created));
        return name;
    }

    bool ParseRunMarkName(std::wstring const& name, RunMark& m)
    {
        static constexpr wchar_t prefix[] = L"SRUpscale-", suffix[] = L".running";
        size_t const pl = wcslen(prefix), sl = wcslen(suffix);
        if (name.size() <= pl + sl || name.compare(0, pl, prefix) != 0 || name.compare(name.size() - sl, sl, suffix) != 0) return false;
        std::wstring const middle = name.substr(pl, name.size() - pl - sl);
        size_t const dash = middle.find(L'-');
        if (dash == std::wstring::npos || dash == 0 || dash + 1 == middle.size()) return false;
        std::wstring const pid = middle.substr(0, dash), created = middle.substr(dash + 1);
        if (pid.find_first_not_of(L"0123456789") != std::wstring::npos || created.find_first_not_of(L"0123456789abcdef") != std::wstring::npos ||
            pid.size() > 10 || created.size() > 16)
            return false;
        unsigned long long const p = wcstoull(pid.c_str(), nullptr, 10);
        if (p == 0 || p > 0xFFFFFFFFull) return false;
        m.pid = uint32_t(p);
        m.created = wcstoull(created.c_str(), nullptr, 16);
        return m.created != 0;
    }

    bool ParseAppErrorEvent(std::string const& xml, AppErrorEvent& e)
    {
        if (AttributeValue(xml, "Provider", "Name") != "Application Error") return false;
        size_t p = xml.find("<EventID");
        if (p == std::string::npos || (p = xml.find('>', p)) == std::string::npos || xml.compare(p + 1, 5, "1000<") != 0) return false;
        e = AppErrorEvent{};
        e.time = AttributeValue(xml, "TimeCreated", "SystemTime");
        e.appName = DataValue(xml, "AppName");
        e.appVersion = DataValue(xml, "AppVersion");
        e.moduleName = DataValue(xml, "ModuleName");
        e.moduleVersion = DataValue(xml, "ModuleVersion");
        e.exceptionCode = DataValue(xml, "ExceptionCode");
        e.faultingOffset = DataValue(xml, "FaultingOffset");
        e.pid = uint32_t(Number(DataValue(xml, "ProcessId")));
        e.created = Number(DataValue(xml, "ProcessCreationTime"));
        return !e.appName.empty() && e.pid != 0;
    }

    bool SameProcess(AppErrorEvent const& e, RunMark const& m)
    {
        if (e.pid != m.pid || e.created == 0) return false;
        uint64_t const d = e.created > m.created ? e.created - m.created : m.created - e.created;
        return d <= 10'000'000; // within a second (FILETIME counts 100 ns)
    }

    size_t FormatLogLine(char* out, size_t cap, uint16_t year, uint16_t month, uint16_t day, uint16_t hour, uint16_t minute, uint16_t second,
                         char const* text)
    {
        if (!out || cap < 32) return 0;
        int const head = _snprintf_s(out, cap, _TRUNCATE, "%04u-%02u-%02u %02u:%02u:%02u  ", year, month, day, hour, minute, second);
        if (head < 0) return 0;
        size_t n = size_t(head);
        for (char const* c = text ? text : ""; *c && n + 3 < cap; ++c) out[n++] = (*c == '\r' || *c == '\n') ? ' ' : *c; // one line per entry
        out[n++] = '\r';
        out[n++] = '\n';
        out[n] = '\0';
        return n;
    }

    std::string TrimLogText(std::string const& text, size_t maxBytes)
    {
        if (text.size() <= maxBytes) return text;
        size_t const start = text.size() - maxBytes;
        size_t const eol = text.find('\n', start == 0 ? 0 : start - 1);
        return eol == std::string::npos ? std::string() : text.substr(eol + 1);
    }

    std::string RedactPaths(std::string const& text)
    {
        std::string out;
        out.reserve(text.size());
        size_t i = 0;
        while (i < text.size())
        {
            bool const drive = i + 2 < text.size() && ((text[i] >= 'A' && text[i] <= 'Z') || (text[i] >= 'a' && text[i] <= 'z')) && text[i + 1] == ':' &&
                               (text[i + 2] == '\\' || text[i + 2] == '/') && (i == 0 || !isalnum(static_cast<unsigned char>(text[i - 1])));
            bool const unc = i + 2 < text.size() && text[i] == '\\' && text[i + 1] == '\\' && text[i + 2] != ' ';
            if (!drive && !unc)
            {
                out += text[i++];
                continue;
            }
            char const quote = i > 0 && (text[i - 1] == '"' || text[i - 1] == '\'') ? text[i - 1] : '\0';
            size_t end = i;
            if (quote) end = text.find(quote, i);
            else
                while (end < text.size() && text[end] != ' ' && text[end] != '\t' && text[end] != '"' && text[end] != '\'') ++end;
            if (end == std::string::npos) end = text.size();
            out += "<path>";
            i = end;
        }
        return out;
    }

    // ---- the log ----

    unsigned long StartCrashLog(std::wstring const& folder, char const* appVersion)
    {
        if (g_folder[0]) return 0;
        FILETIME created{}, ignored{};
        GetProcessTimes(GetCurrentProcess(), &created, &ignored, &ignored, &ignored);
        RunMark const self{GetCurrentProcessId(), FileTime64(created)};
        std::wstring const markName = RunMarkName(self);
        // Beside the program only: no other folder (the owner's rule; Settings > Advanced says so when it cannot write).
        if (folder.empty()) return ERROR_PATH_NOT_FOUND;
        if (folder.size() + markName.size() + 1 >= _countof(g_markPath) || folder.size() + 16 >= _countof(g_logPath)) return ERROR_FILENAME_EXCED_RANGE;
        std::wstring const mark = folder + markName, log = folder + kLogName;
        HANDLE h = CreateFileW(mark.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_NEW, FILE_ATTRIBUTE_HIDDEN, nullptr);
        if (h == INVALID_HANDLE_VALUE) return GetLastError();
        // A log that is there already must take more lines (a read-only one would not); a missing one is made at the
        // first line.
        if (HANDLE l = CreateFileW(log.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            l != INVALID_HANDLE_VALUE)
            CloseHandle(l);
        else if (DWORD const e = GetLastError(); e != ERROR_FILE_NOT_FOUND)
        {
            CloseHandle(h);
            DeleteFileW(mark.c_str());
            return e;
        }
        g_mark = h;
        wcscpy_s(g_folder, folder.c_str());
        wcscpy_s(g_markPath, mark.c_str());
        wcscpy_s(g_logPath, log.c_str());
        RTL_OSVERSIONINFOW v{};
        v.dwOSVersionInfoSize = sizeof v;
        using RtlGetVersionFn = LONG(WINAPI*)(RTL_OSVERSIONINFOW*);
        if (auto const get = reinterpret_cast<RtlGetVersionFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion"))) get(&v);
        _snprintf_s(g_about, sizeof g_about, _TRUNCATE, "SR Upscale %s, Windows %lu.%lu.%lu", appVersion ? appVersion : "?", v.dwMajorVersion,
                    v.dwMinorVersion, v.dwBuildNumber);
        // Turned on again after StopCrashLog left them in a chain: they must not become their own previous handler.
        if (LPTOP_LEVEL_EXCEPTION_FILTER const previous = SetUnhandledExceptionFilter(OnUnhandledException); previous != OnUnhandledException)
            g_previousFilter = previous;
        if (std::terminate_handler const previous = std::set_terminate(OnTerminate); previous != OnTerminate) g_previousTerminate = previous;
        return 0;
    }

    void StopCrashLog()
    {
        if (!g_folder[0]) return;
        // The handlers go back to the ones before them, unless another took their place since: then they stay in its
        // chain and, with no log, only pass the crash on.
        if (LPTOP_LEVEL_EXCEPTION_FILTER const current = SetUnhandledExceptionFilter(g_previousFilter); current != OnUnhandledException)
            SetUnhandledExceptionFilter(current);
        if (std::terminate_handler const current = std::set_terminate(g_previousTerminate); current != OnTerminate) std::set_terminate(current);
        EndCrashLog();
        g_folder[0] = L'\0';
        g_logPath[0] = L'\0';
        g_markPath[0] = L'\0';
    }

    void RemoveEarlierMarks(std::wstring const& folder)
    {
        if (folder.empty()) return;
        WIN32_FIND_DATAW fd{};
        HANDLE find = FindFirstFileW((folder + L"SRUpscale-*.running").c_str(), &fd);
        if (find == INVALID_HANDLE_VALUE) return;
        do
        {
            RunMark m;
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !ParseRunMarkName(fd.cFileName, m)) continue;
            DeleteFileW((folder + fd.cFileName).c_str()); // a running window holds its mark without sharing deletion: kept
        } while (FindNextFileW(find, &fd));
        FindClose(find);
    }

    void SetCrashLogEngine(char const* engineVersion)
    {
        if (engineVersion && *engineVersion) _snprintf_s(g_engine, sizeof g_engine, _TRUNCATE, ", engine %s", engineVersion);
    }

    void LogCrashNote(std::string const& text)
    {
        std::string line = RedactPaths(text);
        char about[256] = "";
        AppendAbout(about, sizeof about);
        AppendLine((line + about).c_str());
    }

    int ReviewEarlierEnds()
    {
        if (!g_folder[0]) return 0;
        // Cut a long log back first.
        if (HANDLE h = CreateFileW(g_logPath, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            h != INVALID_HANDLE_VALUE)
        {
            LARGE_INTEGER size{};
            if (GetFileSizeEx(h, &size) && size.QuadPart > LONGLONG(kLogMax) && size.QuadPart < (64ll << 20))
            {
                std::string text(size_t(size.QuadPart), '\0');
                DWORD got = 0;
                if (ReadFile(h, text.data(), DWORD(text.size()), &got, nullptr) && got == text.size())
                {
                    std::string const kept = TrimLogText(text, kLogKeep);
                    LARGE_INTEGER zero{};
                    DWORD written = 0;
                    if (SetFilePointerEx(h, zero, nullptr, FILE_BEGIN) && WriteFile(h, kept.data(), DWORD(kept.size()), &written, nullptr)) SetEndOfFile(h);
                }
            }
            CloseHandle(h);
        }
        int crashed = 0;
        std::wstring const folder = g_folder;
        WIN32_FIND_DATAW fd{};
        HANDLE find = FindFirstFileW((folder + L"SRUpscale-*.running").c_str(), &fd);
        if (find == INVALID_HANDLE_VALUE) return 0;
        do
        {
            RunMark m;
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !ParseRunMarkName(fd.cFileName, m)) continue;
            std::wstring const path = folder + fd.cFileName;
            if (_wcsicmp(path.c_str(), g_markPath) == 0) continue;
            // A window that runs keeps its mark open without sharing the right to delete it.
            HANDLE h = CreateFileW(path.c_str(), GENERIC_READ | DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) continue;
            char content[64] = "";
            DWORD got = 0;
            ReadFile(h, content, sizeof content - 1, &got, nullptr);
            content[got] = '\0';
            CloseHandle(h);
            bool const logged = strstr(content, "crash") != nullptr;
            std::string const start = "an earlier start (process " + std::to_string(m.pid) + ", started " + LocalTimeText(m.created) + ")";
            std::vector<AppErrorEvent> const events = FindAppErrors(m);
            for (AppErrorEvent const& e : events)
                AppendLine((start + " crashed: Windows recorded exception " + e.exceptionCode + " in " + e.moduleName + " " + e.moduleVersion +
                            " at offset 0x" + e.faultingOffset + " (" + e.appName + " " + e.appVersion + ", recorded at " + e.time + ")")
                               .c_str());
            if (events.empty())
                AppendLine((start + (logged ? " crashed (see its crash line above); Windows recorded no crash for it"
                                            : " ended without closing its window, and Windows recorded no crash for it (it may have been ended from "
                                              "Task Manager or by a shutdown)"))
                               .c_str());
            if (logged || !events.empty()) ++crashed;
            DeleteFileW(path.c_str());
        } while (FindNextFileW(find, &fd));
        FindClose(find);
        return crashed;
    }

    void EndCrashLog()
    {
        if (g_mark == INVALID_HANDLE_VALUE) return;
        CloseHandle(g_mark);
        g_mark = INVALID_HANDLE_VALUE;
        DeleteFileW(g_markPath);
    }

    std::wstring CrashLogPath() { return g_logPath; }
}
