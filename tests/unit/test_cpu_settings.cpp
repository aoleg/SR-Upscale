// Tests of the settings file (Settings.cpp).
#include <filesystem>
#include <string>

#include <windows.h>

#include "Settings.h"
#include "test.h"

using namespace srup_app;

// A write that fails, as on a full disk, keeps the settings file there was. The failure here is a lock another handle
// holds on the temporary file: it opens, and the text cannot be written.
TEST(settings_failed_write_keeps_the_old_file)
{
    namespace fs = std::filesystem;
    fs::path const dir = fs::temp_directory_path() / (L"srup_settings_" + std::to_wstring(GetCurrentProcessId()));
    fs::create_directories(dir);
    std::wstring const path = (dir / L"SRUpscale.ini").wstring();
    Settings s;
    s.suffix = L"first";
    CHECK(SaveSettings(path, s));
    CHECK(LoadSettings(path).suffix == L"first");

    HANDLE const lock = CreateFileW((path + L".tmp").c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    CHECK(lock != INVALID_HANDLE_VALUE);
    CHECK(LockFile(lock, 0, 0, 1 << 20, 0));
    HANDLE const other = CreateFileW((path + L".tmp").c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    DWORD written = 0;
    bool const refused = other != INVALID_HANDLE_VALUE && !WriteFile(other, "x", 1, &written, nullptr);
    if (other != INVALID_HANDLE_VALUE) CloseHandle(other);
    s.suffix = L"second";
    if (refused) CHECK(!SaveSettings(path, s));
    else std::printf("  skipped: this system does not enforce file locks (Wine)\n");
    CloseHandle(lock);
    CHECK(LoadSettings(path).suffix == L"first");

    CHECK(SaveSettings(path, s));
    CHECK(LoadSettings(path).suffix == L"second");
    std::error_code ec;
    fs::remove_all(dir, ec);
}
