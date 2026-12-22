// Worker threads for the CPU loops of the blend and the bicubic. No CUDA headers: the CPU unit tests include it.
#pragma once

#include <algorithm>
#include <atomic>
#include <barrier>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace srup {

// Calls fn(i) for i in [0, n) on up to nt threads; thread k takes i = k, k + nt, k + 2 nt, ... (the same split
// whatever happens, so results do not depend on timing). One thread runs on the calling thread. An exception in any
// call (a worker that runs out of memory, say) stops further work from being handed out; every thread that was
// started is joined, then the first exception is rethrown on the calling thread. A thread that cannot be started
// counts as such a failure. Without this, an exception that leaves a worker's function calls std::terminate.
template <typename F>
void parallel_strided(int n, int nt, F&& fn) {
    if (n <= 0) return;
    nt = std::max(1, std::min(nt, n));
    if (nt == 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    std::atomic<bool> failed{false};
    std::exception_ptr first;
    std::mutex m;
    auto fail = [&](std::exception_ptr e) {
        std::lock_guard<std::mutex> lk(m);
        if (!first) first = e;
        failed.store(true);
    };
    std::vector<std::thread> th;
    try {
        th.reserve(static_cast<size_t>(nt));
        for (int k = 0; k < nt; ++k)
            th.emplace_back([&, k] {
                try {
                    for (int i = k; i < n; i += nt) {
                        if (failed.load()) return;
                        fn(i);
                    }
                } catch (...) {
                    fail(std::current_exception());
                }
            });
    } catch (...) {
        fail(std::current_exception());  // the threads started so far are joined below
    }
    for (auto& t : th) t.join();
    if (first) std::rethrow_exception(first);
}

// A team of nt threads (one of them the calling thread) running fn(k, sync) once each, k in [0, nt); sync() waits
// until every thread of the team has reached it, so passes that read each other's results run one after another
// without starting threads for each. fn must call sync() the same number of times in every thread. A thread that
// cannot be started, or an exception in fn, makes sync() return false from then on in every thread (fn should then
// return); every thread started is joined and the first exception is rethrown on the calling thread.
template <typename F>
void parallel_team(int nt, F&& fn) {
    nt = std::max(1, nt);
    std::atomic<bool> failed{false};
    std::exception_ptr first;
    std::mutex m;
    auto fail = [&](std::exception_ptr e) {
        std::lock_guard<std::mutex> lk(m);
        if (!first) first = e;
        failed.store(true);
    };
    std::barrier<> bar(nt);
    auto sync = [&] {
        bar.arrive_and_wait();
        return !failed.load();
    };
    auto run = [&](int k) {
        try {
            fn(k, sync);
        } catch (...) {
            fail(std::current_exception());
        }
        bar.arrive_and_drop();  // the rest of the team no longer waits for this thread
    };
    std::vector<std::thread> th;
    int started = 1;
    try {
        th.reserve(static_cast<size_t>(nt - 1));
        for (int k = 1; k < nt; ++k, ++started) th.emplace_back(run, k);
    } catch (...) {
        fail(std::current_exception());
        for (int k = started; k < nt; ++k) bar.arrive_and_drop();  // the threads that never started
    }
    run(0);
    for (auto& t : th) t.join();
    if (first) std::rethrow_exception(first);
}

}  // namespace srup
