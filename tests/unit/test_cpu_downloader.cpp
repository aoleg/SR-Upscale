// Tests of the model downloads (Downloader.cpp) that need no server.
#include <chrono>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <windows.h>

#include "Downloader.h"
#include "test.h"

using namespace srup_app;

// A folder on a share that is not there answers with an error other than "not found". The download fails with a
// message; an exception on the worker's thread would end the program.
TEST(download_into_an_unreachable_share_fails)
{
    std::mutex mutex;
    std::vector<std::function<void()>> posted;
    Downloader d(
        L"SRUpscale-test", [&](std::function<void()> fn) { std::lock_guard lock(mutex); posted.push_back(std::move(fn)); },
        [](Downloader::Status const&, bool) {});
    Downloader::Request r;
    r.key = 1;
    r.url = L"http://localhost/none";
    r.folder = L"\\\\localhost\\srup_no_such_share\\models";
    r.fileName = L"model.safetensors";
    r.bytes = 1;
    d.Start(r);
    for (int i = 0; i < 600; ++i)
    {
        std::vector<std::function<void()>> run;
        {
            std::lock_guard lock(mutex);
            run.swap(posted);
        }
        for (auto& fn : run) fn();
        if (auto s = d.Find(1); s && s->state == Downloader::State::Failed) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    auto const s = d.Find(1);
    CHECK(s && s->state == Downloader::State::Failed && s->failure == Downloader::Failure::CannotWrite);
    CHECK(s && !s->detail.empty());
}
