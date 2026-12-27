// Threads that work beside the one that calls: it never waits for them, but looks whether they are done (Team: it works along and waits). Plain C++.
#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace srup_app
{
    class Beside
    {
    public:
        explicit Beside(size_t threads, void (*begin)() = nullptr) : m_size(threads), m_begin(begin) {} // `begin`: each thread calls it first
        ~Beside()
        {
            {
                std::lock_guard lock(m_lock);
                m_ends = true;
                m_tasks.clear();
            }
            m_wake.notify_all();
            for (std::thread& t : m_threads) t.join();
        }
        Beside(Beside const&) = delete;
        Beside& operator=(Beside const&) = delete;

        // In this order. The tasks must not throw. false: there is no thread for them, and none has been taken.
        bool Add(std::vector<std::function<void()>> tasks)
        {
            Start();
            if (m_threads.empty()) return false;
            {
                std::lock_guard lock(m_lock);
                for (auto& t : tasks) m_tasks.push_back(std::move(t));
            }
            m_wake.notify_all();
            return true;
        }
        // Those that no thread has begun are forgotten. (What they hold is freed by one of the threads: that can take time.)
        void Clear()
        {
            std::lock_guard lock(m_lock);
            if (m_tasks.empty()) return;
            auto const gone = std::make_shared<std::deque<std::function<void()>>>(std::exchange(m_tasks, {}));
            m_tasks.push_back([gone] { gone->clear(); });
        }
        void Wait() // for all of them: for tests
        {
            std::unique_lock lock(m_lock);
            m_done.wait(lock, [&] { return m_tasks.empty() && m_busy == 0; });
        }

    private:
        void Start()
        {
            if (!m_threads.empty()) return; // (where none could be had it is tried again)
            size_t const cores = std::thread::hardware_concurrency(), most = cores && cores < m_size ? cores : m_size;
            try
            {
                m_threads.reserve(most);
                for (size_t k = 0; k < most; ++k) m_threads.emplace_back([this] { Work(); });
            }
            catch (...) // fewer threads do as well
            {
            }
        }
        void Work()
        {
            if (m_begin) m_begin();
            std::unique_lock lock(m_lock);
            for (;;)
            {
                m_wake.wait(lock, [&] { return m_ends || !m_tasks.empty(); });
                if (m_ends) return;
                {
                    std::function<void()> const task = std::move(m_tasks.front());
                    m_tasks.pop_front();
                    ++m_busy;
                    lock.unlock();
                    task();
                    // (what it holds is freed here, before the lock)
                }
                lock.lock();
                if (--m_busy == 0 && m_tasks.empty()) m_done.notify_all();
            }
        }

        size_t const m_size;
        void (*const m_begin)();
        bool m_ends = false;
        size_t m_busy = 0;
        std::mutex m_lock;
        std::condition_variable m_wake, m_done;
        std::deque<std::function<void()>> m_tasks;
        std::vector<std::thread> m_threads; // the last one: they use all of the above
    };
}
