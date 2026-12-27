// Threads that work beside the one that calls: it never waits for them, but looks whether they are done (Team: it works along and waits). Plain C++.
#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace srup_app
{
    class Beside
    {
    public:
        explicit Beside(size_t threads) : m_size(threads) {}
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
        // Those that no thread has begun are forgotten.
        void Clear()
        {
            std::deque<std::function<void()>> gone; // (freed without the lock)
            std::lock_guard lock(m_lock);
            gone.swap(m_tasks);
        }
        void Wait() // for all of them: for tests
        {
            std::unique_lock lock(m_lock);
            m_done.wait(lock, [&] { return m_tasks.empty() && m_busy == 0; });
        }

    private:
        void Start()
        {
            if (m_started) return;
            m_started = true;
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
        bool m_started = false, m_ends = false;
        size_t m_busy = 0;
        std::mutex m_lock;
        std::condition_variable m_wake, m_done;
        std::deque<std::function<void()>> m_tasks;
        std::vector<std::thread> m_threads; // the last one: they use all of the above
    };
}
