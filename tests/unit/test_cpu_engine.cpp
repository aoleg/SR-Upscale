// Tests of the engine's plain C++ helpers that need no CUDA: the worker-thread helper of the blend and the bicubic.
#include <atomic>
#include <stdexcept>
#include <string>
#include <vector>

#include "parallel.h"
#include "test.h"

namespace {

// Runs fn for n items on nt threads; returns the message of the exception it rethrew, or "" when it did not throw.
template <typename F>
std::string run_and_catch(int n, int nt, F&& fn) {
    try {
        srup::parallel_strided(n, nt, fn);
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

}  // namespace

TEST(parallel_visits_every_index_once) {
    for (int nt : {1, 2, 3, 8, 16, 40}) {
        const int n = 1000;
        std::vector<std::atomic<int>> seen(n);
        for (auto& s : seen) s = 0;
        CHECK(run_and_catch(n, nt, [&](int i) { ++seen[i]; }).empty());
        int wrong = 0;
        for (auto& s : seen) wrong += s.load() != 1;
        CHECK(wrong == 0);
    }
}

TEST(parallel_empty_and_small_inputs) {
    std::atomic<int> calls{0};
    CHECK(run_and_catch(0, 4, [&](int) { ++calls; }).empty());
    CHECK(calls == 0);
    CHECK(run_and_catch(1, 16, [&](int) { ++calls; }).empty());
    CHECK(calls == 1);
}

TEST(parallel_rethrows_the_workers_exception) {
    for (int nt : {1, 4, 16}) {
        const int n = 500;
        std::atomic<int> started{0}, finished{0};
        const std::string msg = run_and_catch(n, nt, [&](int i) {
            ++started;
            if (i == 123) throw std::runtime_error("boom at 123");
            ++finished;
        });
        CHECK(msg == "boom at 123");
        // The failing call is the only one that did not finish: every other call that was handed out completed.
        CHECK(started.load() == finished.load() + 1);
    }
}

TEST(parallel_stops_handing_out_work_after_a_failure) {
    // Inline (one thread): the items below the failure ran in order, none after it.
    std::vector<int> ran;
    const std::string msg = run_and_catch(100, 1, [&](int i) {
        if (i == 5) throw std::out_of_range("five");
        ran.push_back(i);
    });
    CHECK(msg == "five");
    CHECK(ran == (std::vector<int>{0, 1, 2, 3, 4}));
    // With threads: an exception on the first item of every thread leaves most of the work undone.
    std::atomic<int> calls{0};
    const std::string m2 = run_and_catch(100000, 4, [&](int i) {
        ++calls;
        if (i < 4) throw std::runtime_error("early");
    });
    CHECK(m2 == "early");
    CHECK(calls.load() < 100000);
}
