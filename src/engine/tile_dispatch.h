// Sharing the tiles of one run between several workers (one per GPU): the calling thread hands out tile indices,
// each worker computes one tile at a time on a thread of its own and takes the next one when it is done; or, with
// the pipeline hook, works on two tiles at a time and asks for the next one while they are in progress.
// Plain C++ (no CUDA), so that the CPU unit tests can run it with fake workers.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace srup {

template <typename R>
struct TileDispatchHooks {
    // On the calling thread only, one call at a time:
    std::function<int()> next;        // the next tile index to compute, or -1 when there are no more
    std::function<bool(int)> has;     // the job holds tile i already
    std::function<int()> done_count;  // tiles the job holds
    std::function<void()> poll;       // throws to stop the run (cancellation); called before each request for a tile
    std::function<void(int worker, int index, R& result)> finished;  // after `worker` computed and stored a tile
    // On worker thread `worker` (one thread per worker for the whole run):
    // runs body() inside the worker's set-up (device, cancel scope that also watches `stop`, ...).
    std::function<void(int worker, const std::atomic<int>& stop, const std::function<void()>& body)> worker_scope;
    // Computes and stores tile `index`; throws on an error or a cancel (it should watch `stop` as a cancel).
    std::function<R(int worker, int index)> compute;
    // Optional, used instead of compute: a pipeline of tiles that starts with tile `first`. take() asks the calling
    // thread for the next tile and returns it, or -1 for none now (the calling thread answers at once, so the worker
    // may ask while it still holds tiles it has not reported); done(index, result) reports a tile computed and stored.
    // On return every tile it took has been reported; it throws as compute does (its unreported tiles are then lost).
    std::function<void(int worker, int first, const std::function<int()>& take,
                       const std::function<void(int index, R result)>& done)>
        pipeline;
};

// Runs a job's tiles on `workers` workers. Every index the calling thread receives from next() that the job does not
// have and that is not in progress on a worker goes to the next idle worker, or to a pipelining worker that asks for
// one (a request it cannot meet now is answered with -1); an index in progress or done is skipped
// and next() asked again (after `max_skips` skips in a row, while tiles are in progress, it waits for one of them
// first). Ends when next() returns -1 or every tile is held or in progress, once the tiles in progress are done.
// The first exception (from a worker, its set-up or a hook on the calling thread) sets `stop` for the others and no
// tile is handed out after it; all workers are joined and that exception is rethrown as the original object. A run
// with no error polls once more after the join, so a cancel during the last tile still ends it with an error.
// `finished` is called for every tile a worker computed (without the pipeline hook: before that worker gets its next
// tile), unless a hook on the calling thread threw.
template <typename R>
void run_tile_dispatch(int workers, int total, const TileDispatchHooks<R>& h, int max_skips = 0) {
    if (workers < 1) throw std::invalid_argument("tile dispatch: no workers");
    if (max_skips <= 0) max_skips = 4 * total + 16;

    constexpr int kSetupFailed = -1, kPipelineFailed = -2;
    struct Done {
        int worker = -1;
        int index = -1;  // kSetupFailed: the worker takes no more tiles; kPipelineFailed: its tiles are lost
        std::optional<R> result;
        std::exception_ptr error;
    };
    std::mutex m;
    std::condition_variable cv_work, cv_done;
    std::vector<std::deque<int>> task(static_cast<size_t>(workers));  // guarded by m: tiles handed to a worker
    // guarded by m: a pipelining worker waits in take() for a tile (want), and the answer "none now" (none)
    std::vector<char> want(static_cast<size_t>(workers), 0), none(static_cast<size_t>(workers), 0);
    bool quit = false;  // guarded by m
    std::deque<Done> completed;                               // guarded by m
    std::atomic<int> stop{0};

    auto post = [&](Done d) {
        {
            std::lock_guard lk(m);
            completed.push_back(std::move(d));
        }
        cv_done.notify_one();
    };
    // A worker's error: queued and `stop` set in one step under m. The dispatcher writes a task only under m with
    // `stop` still 0, so no tile is handed out after the error; and the error is queued before any Cancelled it causes.
    auto post_error = [&](int w, int idx, std::exception_ptr e) {
        {
            std::lock_guard lk(m);
            if (idx < 0) task[w].clear();  // tiles handed to it that it will not start
            completed.push_back(Done{w, idx, std::nullopt, std::move(e)});
            stop.store(1);
        }
        cv_done.notify_one();
    };
    auto worker_main = [&](int w) {
        // A pipelining worker's request for its next tile: wakes the dispatcher and waits for a tile or "none now".
        auto take = [&]() -> int {
            std::unique_lock lk(m);
            if (task[w].empty() && !quit) {
                want[w] = 1;
                cv_done.notify_one();
                cv_work.wait(lk, [&] { return quit || !task[w].empty() || none[w]; });
            }
            want[w] = 0, none[w] = 0;
            if (task[w].empty()) return -1;
            const int i = task[w].front();
            task[w].pop_front();
            return i;
        };
        auto done = [&](int idx, R r) { post(Done{w, idx, std::optional<R>(std::move(r)), nullptr}); };
        try {
            h.worker_scope(w, stop, [&] {
                for (;;) {
                    int idx = -1;
                    {
                        std::unique_lock lk(m);
                        cv_work.wait(lk, [&] { return quit || !task[w].empty(); });
                        if (task[w].empty()) return;  // quit
                        idx = task[w].front();
                        task[w].pop_front();
                    }
                    if (h.pipeline) {
                        try {
                            h.pipeline(w, idx, take, done);
                        } catch (...) {
                            post_error(w, kPipelineFailed, std::current_exception());
                        }
                        continue;
                    }
                    try {
                        R r = h.compute(w, idx);
                        post(Done{w, idx, std::optional<R>(std::move(r)), nullptr});
                    } catch (...) {
                        // The others stop at once, even while the dispatcher is busy in a hook.
                        post_error(w, idx, std::current_exception());
                    }
                }
            });
        } catch (...) {
            post_error(w, kSetupFailed, std::current_exception());
        }
    };
    auto stop_and_join = [&](std::vector<std::thread>& threads) {
        {
            std::lock_guard lk(m);
            quit = true;
        }
        cv_work.notify_all();
        for (auto& t : threads)
            if (t.joinable()) t.join();
    };

    // Everything the dispatcher allocates comes before the first thread starts; after that, any exception on this
    // thread sets `stop` and joins the workers before it leaves (a std::thread destroyed unjoined would terminate).
    std::vector<std::vector<int>> assigned(static_cast<size_t>(workers));  // the dispatcher's view: tiles per worker
    std::vector<char> dead(static_cast<size_t>(workers), 0);
    std::vector<char> in_flight(static_cast<size_t>(total > 0 ? total : 0), 0);
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(workers));
    int n_in_flight = 0;
    std::exception_ptr error;
    bool hook_failed = false, exhausted = false;
    auto fail = [&](std::exception_ptr e) {
        if (!error) error = e;  // recorded before `stop` is set: a cancel it causes elsewhere never comes first
        stop.store(1);
    };
    // A hook on this thread threw. The first error in time wins: a worker error already queued (it may have come
    // while the hook ran) is earlier than the hook's.
    auto fail_hook = [&](std::exception_ptr e) {
        hook_failed = true;
        if (!error) {
            std::lock_guard lk(m);
            for (const auto& d : completed)
                if (d.error) {
                    e = d.error;
                    break;
                }
        }
        fail(e);
    };
    constexpr int kExhausted = -1, kWait = -2;
    // The next index to hand out, kExhausted, or kWait (nothing new while tiles are in progress).
    auto pick = [&]() -> int {
        int skips = 0;
        for (;;) {
            h.poll();
            if (h.done_count() + n_in_flight >= total) return n_in_flight > 0 ? kWait : kExhausted;
            const int idx = h.next();
            if (idx < 0) return kExhausted;
            if (idx >= total) throw std::out_of_range("tile dispatch: tile index " + std::to_string(idx) + " out of range");
            if (!in_flight[idx] && !h.has(idx)) return idx;
            if (++skips >= max_skips && n_in_flight > 0) return kWait;
        }
    };

    try {
        for (int w = 0; w < workers; ++w) threads.emplace_back(worker_main, w);
        for (;;) {
            // No tile is handed out once `stop` is set: a worker sets it with its error, which may still be queued.
            if (!error && !exhausted && !stop.load()) {
                try {
                    for (int w = 0; w < workers && !error && !exhausted && !stop.load(); ++w) {
                        if (dead[w]) continue;
                        if (!assigned[w].empty()) {  // busy: only a pipelining worker's request gets another tile
                            std::lock_guard lk(m);
                            if (!want[w] || none[w] || !task[w].empty()) continue;
                        }
                        const int idx = pick();
                        if (idx == kExhausted) exhausted = true;
                        if (idx < 0) break;
                        bool handed = false;
                        {
                            std::lock_guard lk(m);
                            if (!stop.load()) task[w].push_back(idx), handed = true;  // a worker sets `stop` under m
                        }
                        if (!handed) break;  // nothing recorded for this tile: it was never handed out
                        assigned[w].push_back(idx);
                        in_flight[idx] = 1;
                        ++n_in_flight;
                        cv_work.notify_all();
                    }
                } catch (...) {
                    fail_hook(std::current_exception());
                }
            }
            {  // every request still open gets "none now": the worker finishes the tiles it holds and reports them
                bool answered = false;
                {
                    std::lock_guard lk(m);
                    for (int w = 0; w < workers; ++w)
                        if (want[w] && !none[w] && task[w].empty()) none[w] = 1, answered = true;
                }
                if (answered) cv_work.notify_all();
            }
            bool any_alive = false;
            for (int w = 0; w < workers; ++w) any_alive = any_alive || !dead[w];
            if (n_in_flight == 0 && (error || exhausted || !any_alive || stop.load())) break;
            if (n_in_flight == 0) continue;  // every worker idle and more to hand out: ask again
            Done d;
            {
                std::unique_lock lk(m);
                auto asking = [&] {
                    for (int w = 0; w < workers; ++w)
                        if (want[w] && !none[w] && task[w].empty()) return true;
                    return false;
                };
                cv_done.wait(lk, [&] { return !completed.empty() || asking(); });
                if (completed.empty()) continue;  // a request: answer it
                d = std::move(completed.front());
                completed.pop_front();
            }
            const int w = d.worker;
            if (d.index < 0) {  // the worker's set-up or pipeline failed: none of its tiles will be reported
                for (const int i : assigned[w]) in_flight[i] = 0;
                n_in_flight -= static_cast<int>(assigned[w].size());
                assigned[w].clear();
                if (d.index == kSetupFailed) dead[w] = 1;
                fail(d.error);
                continue;
            }
            for (size_t k = 0; k < assigned[w].size(); ++k)
                if (assigned[w][k] == d.index) {
                    in_flight[d.index] = 0;
                    --n_in_flight;
                    assigned[w].erase(assigned[w].begin() + static_cast<std::ptrdiff_t>(k));
                    break;
                }
            if (d.error) {
                fail(d.error);
                continue;
            }
            if (!hook_failed) {
                try {
                    h.finished(w, d.index, *d.result);
                } catch (...) {
                    fail_hook(std::current_exception());
                }
            }
        }
    } catch (...) {
        stop.store(1);
        stop_and_join(threads);
        throw;
    }
    stop_and_join(threads);
    // A worker that never had a tile can fail its set-up after the loop ended (or while nothing was in flight): its
    // Done is still queued. Take the first such error.
    if (!error) {
        for (auto& d : completed)
            if (d.error) {
                error = d.error;
                break;
            }
    }
    // A cancel (or Eject) that came during the last tile, after that tile's last cancel point, must still fail the
    // run: poll once more.
    if (!error) {
        try {
            h.poll();
        } catch (...) {
            error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
}

}  // namespace srup
