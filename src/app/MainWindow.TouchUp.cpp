// Touch-up: what the user does to one photo by hand (TouchUp.h) and where the window keeps it. The way from there into the picture:
//
// JobKey has its fingerprint, so another touch-up is another job, and ColorKey the part of it that a coloring pass sees. The job of a photo with one
// waits like that of a photo with Recover tones (InputWaits), also when nothing else is on: HealJob makes it of the photo as EditedInput
// (PhotoEdits.h) gives it. What the steps after the upscale have to know of the color laid on by hand comes with it (TouchedPicture).
//
// A build with the earlier color methods (OldColor.h) has none of it: they put their colors over the finished upscale.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "ImageInfo.h"
#include "TouchTest.h"

#include <fstream>
#include <iterator>

using namespace winrt;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        // SRUP_TOUCH_TEST=<file>: every photo gets the touch-up of that file (TouchTest.h), as if the user had made it. For tests of the
        // window. Not set: "".
        std::string TouchTestText()
        {
            wchar_t path[4096];
            DWORD const n = GetEnvironmentVariableW(L"SRUP_TOUCH_TEST", path, DWORD(std::size(path)));
            if (n == 0 || n >= std::size(path)) return {};
            std::ifstream file(path, std::ios::binary);
            std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            if (text.empty()) OutputDebugStringW((L"SRUpscale: SRUP_TOUCH_TEST: nothing in " + std::wstring(path) + L"\n").c_str());
            return text;
        }
    }

    // The photo's touch-up, or nullptr. Asked many times for each refresh: nothing is computed here.
    TouchStatePtr MainWindow::TouchOf(uint64_t id) const
    {
        if (auto const it = m_touchUps.find(id); it != m_touchUps.end()) return it->second;
        static std::string const test = TouchTestText();
        if (kOldColor || test.empty()) return nullptr;
        auto const& items = m_queue.Items();
        auto const item = std::find_if(items.begin(), items.end(), [&](QueueItem const& q) { return q.id == id; });
        if (item == items.end() || item->kind != ItemKind::Picture || item->viewOnly) return nullptr;
        TouchUp touch;
        std::string error;
        PixelSize const size = ReadImageSize(item->path);
        if (!size.w) error = "the photo's size is not known";
        else ReadTouchTest(test, size, touch, error);
        if (!error.empty()) OutputDebugStringA(("SRUpscale: SRUP_TOUCH_TEST: " + error + "\n").c_str());
        return m_touchUps.emplace(id, StateOf(std::move(touch))).first->second;
    }

    // Each position of a slider for the tones gives a signal or a style another photo to see, and what its pass gives (with a photo drawn anew
    // tens of megabytes) is kept. Called with a new one: the last eight stay, and those that this version of the picture or an earlier one has.
    void MainWindow::LimitPasses(ItemWork& w, Engine::Fields const& made)
    {
        if (made->info.kind != SRUP_ADAPTER_PAINT) return;
        constexpr size_t kMost = 8;
        w.lastPasses.push_back(made);
        std::erase_if(w.lastPasses, [](auto const& p) { return p.expired(); });
        if (w.lastPasses.size() > kMost) w.lastPasses.erase(w.lastPasses.begin(), w.lastPasses.end() - std::ptrdiff_t(kMost));
        auto const stays = [&](Engine::Fields const& f) {
            return f->info.kind != SRUP_ADAPTER_PAINT || f == w.painted ||
                   std::any_of(w.kept.begin(), w.kept.end(), [&](Version const& v) { return v.painted == f; }) ||
                   std::any_of(w.lastPasses.begin(), w.lastPasses.end(), [&](auto const& p) { return p.lock() == f; });
        };
        auto const limit = [&](Version& v) {
            for (auto it = v.fields.begin(); it != v.fields.end();)
            {
                if (stays(it->second))
                {
                    ++it;
                    continue;
                }
                v.overlay.erase(it->first); // its colors, for the viewer
                it = v.fields.erase(it);
            }
        };
        limit(w);
        for (Version& v : w.kept) limit(v);
    }
}
