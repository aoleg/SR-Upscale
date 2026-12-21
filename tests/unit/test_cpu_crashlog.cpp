// Tests of the crash log's parts (src/app/CrashLog.cpp): the mark names, the Windows event it reads, the lines it
// writes. The crash handlers themselves are checked by crashing a test build of the app.
#include <cstring>
#include <string>

#include "CrashLog.h"
#include "test.h"

using namespace srup_app;

namespace {

// An Application Error event as the event log renders it (fields as Windows 11 writes them; the paths are made up).
std::string EventXml(char const* pid, char const* created, char const* quote = "'")
{
    std::string const q = quote;
    return "<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System><Provider Name=" + q + "Application Error" + q +
           " Guid='{a0e9b465-b939-57d7-b27d-95d8e925ff57}'/><EventID>1000</EventID><Version>0</Version><Level>2</Level>"
           "<TimeCreated SystemTime=" + q + "2026-12-20T23:06:36.1573610Z" + q + "/><Channel>Application</Channel></System><EventData>"
           "<Data Name=" + q + "AppName" + q + ">SRUpscale.App.exe</Data><Data Name=" + q + "AppVersion" + q + ">0.2.3.0</Data>"
           "<Data Name=" + q + "ModuleName" + q + ">Microsoft.ui.xaml.dll</Data><Data Name=" + q + "ModuleVersion" + q + ">3.1.7.0</Data>"
           "<Data Name=" + q + "ExceptionCode" + q + ">c0000409</Data><Data Name=" + q + "FaultingOffset" + q + ">00000000000f1234</Data>"
           "<Data Name=" + q + "ProcessId" + q + ">" + pid + "</Data><Data Name=" + q + "ProcessCreationTime" + q + ">" + created + "</Data>"
           "<Data Name=" + q + "AppPath" + q + ">C:\\Users\\someone\\SR Upscale\\res\\SRUpscale.App.exe</Data></EventData></Event>";
}

}  // namespace

TEST(crash_log_mark_names_round_trip)
{
    RunMark const m{48164, 0x1dd90d6c002a0bfull};
    std::wstring const name = RunMarkName(m);
    CHECK(name == L"SRUpscale-48164-1dd90d6c002a0bf.running");
    RunMark back;
    CHECK(ParseRunMarkName(name, back));
    CHECK(back.pid == m.pid && back.created == m.created);
    // Other files of the folder are not marks.
    for (wchar_t const* other : {L"SRUpscale.ini", L"SRUpscale.log", L"SRUpscale--1.running", L"SRUpscale-12-.running", L"SRUpscale-0-1f.running",
                                 L"SRUpscale-12-xyz.running", L"SRUpscale-12-1f.running.txt", L"SRUpscale-99999999999-1f.running"})
        CHECK(!ParseRunMarkName(other, back));
}

TEST(crash_log_reads_the_application_error_event)
{
    for (char const* quote : {"'", "\""})
    {
        AppErrorEvent e;
        CHECK(ParseAppErrorEvent(EventXml("0xbc24", "0x1dd90d6c002a0bf", quote), e));
        CHECK(e.appName == "SRUpscale.App.exe");
        CHECK(e.appVersion == "0.2.3.0");
        CHECK(e.moduleName == "Microsoft.ui.xaml.dll");
        CHECK(e.exceptionCode == "c0000409");
        CHECK(e.faultingOffset == "00000000000f1234");
        CHECK(e.time == "2026-12-20T23:06:36.1573610Z");
        CHECK(e.pid == 0xbc24);
        CHECK(e.created == 0x1dd90d6c002a0bfull);
        CHECK(SameProcess(e, RunMark{0xbc24, 0x1dd90d6c002a0bfull}));
        CHECK(SameProcess(e, RunMark{0xbc24, 0x1dd90d6c002a0bfull + 5'000'000}));   // half a second apart
        CHECK(!SameProcess(e, RunMark{0xbc24, 0x1dd90d6c002a0bfull + 50'000'000})); // the id used again later
        CHECK(!SameProcess(e, RunMark{0xbc25, 0x1dd90d6c002a0bfull}));
    }
    // Another kind of event, or one without a process, is not taken.
    AppErrorEvent e;
    std::string other = EventXml("0xbc24", "0x1dd90d6c002a0bf");
    other.replace(other.find("<EventID>1000"), 13, "<EventID>1001");
    CHECK(!ParseAppErrorEvent(other, e));
    std::string provider = EventXml("0xbc24", "0x1dd90d6c002a0bf");
    provider.replace(provider.find("Application Error"), 17, "Windows Error Reporting");
    CHECK(!ParseAppErrorEvent(provider, e));
    CHECK(!ParseAppErrorEvent(EventXml("", "0x1"), e));
    CHECK(!ParseAppErrorEvent("", e));
}

TEST(crash_log_lines_end_with_a_line_break)
{
    char line[64];
    size_t n = FormatLogLine(line, sizeof line, 2026, 12, 20, 9, 5, 7, "crash: one\r\ntwo");
    CHECK(std::string(line, n) == "2026-12-20 09:05:07  crash: one  two\r\n");
    // A long text is cut, and the line still ends.
    std::string const long_text(500, 'x');
    n = FormatLogLine(line, sizeof line, 2026, 12, 20, 9, 5, 7, long_text.c_str());
    CHECK(n == sizeof line - 1);
    CHECK(line[n - 2] == '\r' && line[n - 1] == '\n' && line[n] == '\0');
    CHECK(FormatLogLine(line, 8, 2026, 1, 1, 0, 0, 0, "x") == 0);
}

TEST(crash_log_trims_to_whole_lines)
{
    std::string const text = "line one\r\nline two\r\nline three\r\n";
    CHECK(TrimLogText(text, 1000) == text);
    CHECK(TrimLogText(text, 14) == "line three\r\n");
    CHECK(TrimLogText(text, 12) == "line three\r\n");
    CHECK(TrimLogText(text, 11) == "");
}

TEST(crash_log_redacts_paths)
{
    CHECK(RedactPaths("create_directories: Access is denied.: \"C:\\Users\\someone\\My Pictures\\a b.png\"") ==
          "create_directories: Access is denied.: \"<path>\"");
    CHECK(RedactPaths("cannot open D:/photos/2019/x.jpg for reading") == "cannot open <path> for reading");
    CHECK(RedactPaths("share '\\\\server\\photos\\x y.png' is gone") == "share '<path>' is gone");
    CHECK(RedactPaths("ratio 16:9 and a:b stay") == "ratio 16:9 and a:b stay");
    CHECK(RedactPaths("plain text") == "plain text");
}

// Before StartCrashLog nothing is read or written.
TEST(crash_log_review_without_a_log_does_nothing)
{
    CHECK(ReviewEarlierEnds() == 0); // not started in the tests
    CHECK(CrashLogPath().empty());
}
