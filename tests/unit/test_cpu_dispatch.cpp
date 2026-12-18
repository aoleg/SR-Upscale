// Tests of the multi-GPU tile dispatcher (tile_dispatch.h) with fake workers: every tile computed once, the pull
// order's corner cases, errors, cancellation, and callbacks only on the calling thread.
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "test.h"
#include "tile_dispatch.h"

namespace {

struct Cancelled {};  // stands in for the engine's Cancelled
struct DeviceError : std::runtime_error {
    int figure;
    DeviceError(const char* m, int f) : std::runtime_error(m), figure(f) {}
};

// A fake job: which tiles it holds, how often each was computed, by which worker, and on which threads the
// calling-thread hooks ran.
struct FakeJob {
    explicit FakeJob(int n) : held(n), computed(n), by(n) {
        for (int i = 0; i < n; ++i) held[i] = 0, computed[i] = 0, by[i] = -1;
    }
    std::vector<std::atomic<int>> held, computed, by;
    std::atomic<int> done{0};
    std::thread::id caller = std::this_thread::get_id();
    std::atomic<int> off_thread{0};  // calling-thread hooks seen on another thread
    std::atomic<int> concurrent{0}, max_concurrent{0};
    std::vector<int> finished_order;
    std::atomic<int> cancel{0};
    void on_caller() {
        if (std::this_thread::get_id() != caller) ++off_thread;
    }
};

struct Result {
    int index = -1, worker = -1;
};

// Hooks over a FakeJob: `next` as given; compute sleeps `ms` and stores the tile, watching the cancel and stop flags.
srup::TileDispatchHooks<Result> make_hooks(FakeJob& j, std::function<int()> next, int ms = 1,
                                           std::function<void(int, int)> before_store = nullptr) {
    srup::TileDispatchHooks<Result> h;
    h.next = [&j, next] {
        j.on_caller();
        return next();
    };
    h.has = [&j](int i) {
        j.on_caller();
        return j.held[i].load() != 0;
    };
    h.done_count = [&j] {
        j.on_caller();
        return j.done.load();
    };
    h.poll = [&j] {
        j.on_caller();
        if (j.cancel.load()) throw Cancelled{};
    };
    h.finished = [&j](int w, int i, Result& r) {
        j.on_caller();
        if (r.index != i || r.worker != w) ++j.off_thread;  // reuse the counter: a wrong result also fails the test
        j.finished_order.push_back(i);
    };
    auto stop_ptr = std::make_shared<std::vector<const std::atomic<int>*>>(64, nullptr);
    h.worker_scope = [stop_ptr](int w, const std::atomic<int>& stop, const std::function<void()>& body) {
        (*stop_ptr)[w] = &stop;
        body();
    };
    h.compute = [&j, ms, stop_ptr, before_store](int w, int i) {
        const int c = ++j.concurrent;
        int m = j.max_concurrent.load();
        while (c > m && !j.max_concurrent.compare_exchange_weak(m, c)) {
        }
        for (int k = 0; k < ms; ++k) {
            if (j.cancel.load() || (*stop_ptr)[w]->load()) {
                --j.concurrent;
                throw Cancelled{};
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (before_store) before_store(w, i);
        ++j.computed[i];
        j.by[i] = w;
        if (!j.held[i].exchange(1)) ++j.done;
        --j.concurrent;
        return Result{i, w};
    };
    return h;
}

// next() over 0..n-1 in order
std::function<int()> in_order(int n) {
    auto k = std::make_shared<int>(0);
    return [k, n] { return *k < n ? (*k)++ : -1; };
}

}  // namespace

TEST(dispatch_computes_every_tile_exactly_once) {
    for (int workers : {1, 2, 4}) {
        const int n = 37;
        FakeJob j(n);
        auto h = make_hooks(j, in_order(n), 2);
        srup::run_tile_dispatch(workers, n, h);
        for (int i = 0; i < n; ++i) CHECK(j.computed[i].load() == 1);
        CHECK(j.done.load() == n);
        CHECK(static_cast<int>(j.finished_order.size()) == n);
        CHECK(j.off_thread.load() == 0);
        CHECK(j.max_concurrent.load() <= workers);
        if (workers > 1) CHECK(j.max_concurrent.load() > 1);
    }
}

TEST(dispatch_skips_tiles_held_already) {
    const int n = 10;
    FakeJob j(n);
    for (int i : {0, 3, 9}) j.held[i] = 1, ++j.done;
    auto h = make_hooks(j, in_order(n));
    srup::run_tile_dispatch(3, n, h);
    for (int i = 0; i < n; ++i) CHECK(j.computed[i].load() == ((i == 0 || i == 3 || i == 9) ? 0 : 1));
    CHECK(j.done.load() == n);
}

TEST(dispatch_asks_again_when_next_returns_a_tile_in_progress_or_done) {
    // A pull order that repeats every index three times in a row (0,0,0,1,1,1,...): the repeats are in progress or
    // done when they come, and must be skipped, never computed twice.
    const int n = 12;
    FakeJob j(n);
    auto k = std::make_shared<int>(0);
    auto h = make_hooks(j, [k, n] { return *k < 3 * n ? (*k)++ / 3 : -1; }, 3);
    srup::run_tile_dispatch(4, n, h);
    for (int i = 0; i < n; ++i) CHECK(j.computed[i].load() == 1);
    CHECK(j.off_thread.load() == 0);
}

TEST(dispatch_waits_when_next_keeps_returning_a_tile_in_progress) {
    // A pull order that returns the tile in progress again and again until it is done: the dispatcher must not spin
    // forever; it waits for the tile, then the order moves on.
    const int n = 4;
    FakeJob j(n);
    auto h = make_hooks(j, [&j, n] {
        for (int i = 0; i < n; ++i)
            if (!j.held[i].load()) return i;  // the first tile not held, even while it is in progress
        return -1;
    }, 5);
    srup::run_tile_dispatch(2, n, h, 8);
    for (int i = 0; i < n; ++i) CHECK(j.computed[i].load() == 1);
}

TEST(dispatch_stops_when_next_returns_minus_one_mid_run) {
    const int n = 20;
    FakeJob j(n);
    auto k = std::make_shared<int>(0);
    auto h = make_hooks(j, [k] { return *k < 5 ? (*k)++ : -1; }, 3);
    srup::run_tile_dispatch(2, n, h);
    for (int i = 0; i < n; ++i) CHECK(j.computed[i].load() == (i < 5 ? 1 : 0));
    CHECK(static_cast<int>(j.finished_order.size()) == 5);
}

TEST(dispatch_rethrows_the_first_worker_error_and_stops_the_others) {
    const int n = 40;
    FakeJob j(n);
    std::atomic<int> threw{0};
    auto h = make_hooks(j, in_order(n), 5, [&](int w, int i) {
        if (i == 6) {
            ++threw;
            throw DeviceError("device 1 failed", 42 + w * 0);
        }
    });
    bool caught = false;
    try {
        srup::run_tile_dispatch(4, n, h);
    } catch (const DeviceError& e) {
        caught = std::string(e.what()) == "device 1 failed" && e.figure == 42;  // the original object
    }
    CHECK(caught);
    CHECK(threw.load() == 1);
    int computed = 0;
    for (int i = 0; i < n; ++i) {
        CHECK(j.computed[i].load() <= 1);
        computed += j.computed[i].load();
    }
    CHECK(computed < n);                 // the others stopped
    CHECK(j.done.load() == computed);    // finished tiles kept
    CHECK(j.computed[6].load() == 0);
    CHECK(j.off_thread.load() == 0);
}

TEST(dispatch_rethrows_a_worker_setup_error) {
    const int n = 8;
    FakeJob j(n);
    auto h = make_hooks(j, in_order(n), 2);
    auto inner = h.worker_scope;
    h.worker_scope = [inner](int w, const std::atomic<int>& stop, const std::function<void()>& body) {
        if (w == 1) throw DeviceError("cannot select device", 7);
        inner(w, stop, body);
    };
    bool caught = false;
    try {
        srup::run_tile_dispatch(2, n, h);
    } catch (const DeviceError& e) {
        caught = e.figure == 7;
    }
    CHECK(caught);
    for (int i = 0; i < n; ++i) CHECK(j.computed[i].load() <= 1);
    for (int i = 0; i < n; ++i) CHECK(j.by[i].load() != 1);
}

TEST(dispatch_cancel_stops_all_workers_and_keeps_finished_tiles) {
    const int n = 60;
    FakeJob j(n);
    auto h = make_hooks(j, in_order(n), 4);
    std::thread canceller([&] {
        while (j.done.load() < 6) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        j.cancel = 1;
    });
    bool cancelled = false;
    try {
        srup::run_tile_dispatch(3, n, h);
    } catch (const Cancelled&) {
        cancelled = true;
    }
    canceller.join();
    CHECK(cancelled);
    int computed = 0;
    for (int i = 0; i < n; ++i) computed += j.computed[i].load();
    CHECK(computed >= 6 && computed < n);
    CHECK(j.done.load() == computed);
    CHECK(j.concurrent.load() == 0);  // every worker returned
}

TEST(dispatch_cancel_during_the_last_tile_is_rethrown) {
    // next() runs out (-1) while tiles are still in progress, so nothing is asked of the job after the last tile; a
    // cancel that comes during that tile, after its last cancel point, must still end the run with Cancelled.
    const int n = 4;
    FakeJob j(n);
    std::atomic<int> stores{0};
    auto h = make_hooks(j, in_order(2), 2, [&](int, int) {
        if (++stores == 2) j.cancel = 1;  // the second (last) tile, past the compute's cancel checks
    });
    bool cancelled = false;
    try {
        srup::run_tile_dispatch(3, n, h);
    } catch (const Cancelled&) {
        cancelled = true;
    }
    CHECK(cancelled);
    CHECK(j.computed[0].load() == 1 && j.computed[1].load() == 1);  // both tiles kept
    CHECK(j.done.load() == 2);
}

TEST(dispatch_worker_error_stops_the_other_worker_before_its_next_tile) {
    // Worker 0 fails tile 0 while the calling thread is busy in worker 1's finished callback; when the callback
    // returns, worker 1 must not get another tile (the failing worker sets `stop` itself).
    const int n = 10;
    FakeJob j(n);
    std::atomic<int> errored{0}, late{0};
    auto h = make_hooks(j, in_order(n), 1, [&](int, int i) {
        if (i == 0) {  // after worker 1 stored tile 1, so its finished callback is what the calling thread runs
            for (int k = 0; k < 2000 && j.done.load() < 1; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            errored = 1;
            throw DeviceError("device 0 failed", 5);
        }
    });
    auto compute = h.compute;
    h.compute = [&, compute](int w, int i) {
        if (errored.load()) ++late;  // a tile handed out after the error
        return compute(w, i);
    };
    h.finished = [&](int, int i, Result&) {
        if (i != 1) return;
        for (int k = 0; k < 2000 && !errored.load(); ++k) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the error is posted (and `stop` set) by now
    };
    int figure = 0;
    try {
        srup::run_tile_dispatch(2, n, h);
    } catch (const DeviceError& e) {
        figure = e.figure;
    }
    CHECK(figure == 5);
    CHECK(errored.load() == 1);
    CHECK(late.load() == 0);
    CHECK(j.computed[1].load() == 1);
    for (int i = 2; i < n; ++i) CHECK(j.computed[i].load() == 0);
}

TEST(dispatch_worker_error_during_a_callback_wins_over_the_callback_error) {
    // Worker 0 fails tile 0 while the calling thread is held in worker 1's finished callback, which then throws: the
    // worker's error came first and is the run's error.
    const int n = 10;
    FakeJob j(n);
    std::atomic<int> errored{0};
    auto h = make_hooks(j, in_order(n), 1, [&](int, int i) {
        if (i == 0) {  // after worker 1 stored tile 1
            for (int k = 0; k < 2000 && j.done.load() < 1; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            errored = 1;
            throw DeviceError("device 0 failed", 5);
        }
    });
    h.finished = [&](int, int i, Result&) {
        if (i != 1) return;
        for (int k = 0; k < 2000 && !errored.load(); ++k) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the error is queued by now
        throw std::runtime_error("on_tile failed");
    };
    int figure = 0;
    std::string other;
    try {
        srup::run_tile_dispatch(2, n, h);
    } catch (const DeviceError& e) {
        figure = e.figure;
    } catch (const std::exception& e) {
        other = e.what();
    }
    CHECK(figure == 5);
    CHECK(other.empty());
    for (int i = 2; i < n; ++i) CHECK(j.computed[i].load() == 0);
}

TEST(dispatch_never_hands_out_a_tile_after_a_worker_error_stress) {
    // Worker 0 fails its first tile at once; every tile the calling thread asked for after `stop` was seen set must
    // never reach a worker, and the error is always worker 0's (never a Cancelled it caused). A smoke test of the
    // rule: it cannot force the narrow window between the check and the hand-out that the lock in the dispatcher
    // closes, so it may pass without hitting it.
    int bad_error = 0, late = 0;
    for (int run = 0; run < 50; ++run) {
        const int n = 40;
        FakeJob j(n);
        std::atomic<const std::atomic<int>*> stop{nullptr};
        std::vector<std::atomic<int>> asked_after_stop(n);
        for (auto& a : asked_after_stop) a = 0;
        auto order = in_order(n);
        auto h = make_hooks(j, [&] {
            const int i = order();
            const std::atomic<int>* s = stop.load();
            if (i >= 0 && s && s->load()) asked_after_stop[i] = 1;
            return i;
        }, 1, [&](int w, int) {
            if (w == 0) throw DeviceError("device 0 failed", 3);
        });
        auto inner_scope = h.worker_scope;
        h.worker_scope = [&, inner_scope](int w, const std::atomic<int>& s, const std::function<void()>& body) {
            stop.store(&s);
            inner_scope(w, s, body);
        };
        auto compute = h.compute;
        h.compute = [&, compute](int w, int i) {
            if (asked_after_stop[i].load()) ++late;
            return compute(w, i);
        };
        try {
            srup::run_tile_dispatch(2, n, h);
            ++bad_error;
        } catch (const DeviceError& e) {
            if (e.figure != 3) ++bad_error;
        } catch (...) {
            ++bad_error;
        }
    }
    CHECK(bad_error == 0);
    CHECK(late == 0);
}

TEST(dispatch_setup_error_of_an_unused_worker_is_rethrown) {
    // A one-tile job on two workers: worker 1 never gets a tile, and its set-up fails only after the tile is done
    // (the dispatcher may have left its loop by then). The error must not be lost.
    const int n = 1;
    FakeJob j(n);
    auto h = make_hooks(j, in_order(n), 2);
    auto inner = h.worker_scope;
    h.worker_scope = [inner, &j](int w, const std::atomic<int>& stop, const std::function<void()>& body) {
        if (w == 1) {
            for (int k = 0; k < 2000 && j.done.load() < 1; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            throw DeviceError("cannot select device", 9);
        }
        inner(w, stop, body);
    };
    int figure = 0;
    try {
        srup::run_tile_dispatch(2, n, h);
    } catch (const DeviceError& e) {
        figure = e.figure;
    }
    CHECK(figure == 9);
    CHECK(j.computed[0].load() == 1);
    CHECK(j.by[0].load() == 0);
}

TEST(dispatch_callback_error_is_rethrown_and_ends_the_run) {
    const int n = 30;
    FakeJob j(n);
    auto h = make_hooks(j, in_order(n), 2);
    int calls = 0;
    h.finished = [&](int, int, Result&) {
        if (++calls == 3) throw std::runtime_error("on_tile failed");
    };
    std::string what;
    try {
        srup::run_tile_dispatch(2, n, h);
    } catch (const std::runtime_error& e) {
        what = e.what();
    }
    CHECK(what == "on_tile failed");
    CHECK(calls == 3);  // no further callbacks after the one that threw
    int computed = 0;
    for (int i = 0; i < n; ++i) computed += j.computed[i].load();
    CHECK(computed < n);
}

TEST(dispatch_next_out_of_range_is_an_error) {
    FakeJob j(4);
    auto h = make_hooks(j, [] { return 9; });
    bool caught = false;
    try {
        srup::run_tile_dispatch(2, 4, h);
    } catch (const std::out_of_range&) {
        caught = true;
    }
    CHECK(caught);
}

TEST(dispatch_hands_a_worker_its_next_tile_only_after_its_finished_callback) {
    // finished(w, ...) runs before worker w is given its next tile: while the callback runs, w computes nothing.
    const int n = 16;
    FakeJob j(n);
    std::vector<std::atomic<int>> busy(4);
    for (auto& b : busy) b = 0;
    std::atomic<int> overlap{0};
    auto h = make_hooks(j, in_order(n), 1, [&](int w, int) {
        if (busy[w].load()) ++overlap;
    });
    h.finished = [&](int w, int, Result&) {
        busy[w] = 1;
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        busy[w] = 0;
    };
    srup::run_tile_dispatch(4, n, h);
    CHECK(overlap.load() == 0);
    for (int i = 0; i < n; ++i) CHECK(j.computed[i].load() == 1);
}
