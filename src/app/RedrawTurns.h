// The graphics card draws one file's places at a time (RedrawRun.h), and several files can want it: the photo shown, one that a Save as or a Copy waits
// for, and the file a run is at. Who waits, who goes first, and when the second pass of 16x may be made again. Plain C++, UI thread; MainWindow.Redraw.cpp
// does what it says.
#pragma once

#include "EngineApi.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace srup_app
{
    class EngineJob;

    struct RedrawWaiter
    {
        uint64_t item = 0;
        std::shared_ptr<EngineJob> job; // the one whose places it waits for
        bool ofRun = false;             // a file of the run; else a Save as or a Copy, which goes on when the run has ended
        std::function<void(EngineError const&)> then;
    };

    // Each is told once: by whoever takes it out.
    class RedrawWaiters
    {
    public:
        void Add(RedrawWaiter waiter) { m_all.push_back(std::move(waiter)); }
        std::vector<RedrawWaiter> const& All() const { return m_all; }
        bool Waited(uint64_t item) const // 0: any
        {
            return std::any_of(m_all.begin(), m_all.end(), [&](RedrawWaiter const& w) { return !item || w.item == item; });
        }
        template <class Which>
        std::vector<RedrawWaiter> Take(Which const& which)
        {
            std::vector<RedrawWaiter> taken, left;
            for (RedrawWaiter& w : m_all) (which(std::as_const(w)) ? taken : left).push_back(std::move(w));
            m_all = std::move(left);
            return taken;
        }
        std::vector<uint64_t> Items() const // each once, whoever came first being first
        {
            std::vector<uint64_t> out;
            for (RedrawWaiter const& w : m_all)
                if (std::find(out.begin(), out.end(), w.item) == out.end()) out.push_back(w.item);
            return out;
        }
        // Whether the drawing under way, of the file `drawn` (0: none), is given up for one of the file `item`. One that somebody waits for never is: the
        // other comes after it.
        bool GivesWay(uint64_t drawn, uint64_t item) const { return !drawn || drawn == item || !Waited(drawn); }

    private:
        std::vector<RedrawWaiter> m_all;
    };

    // Whether the second pass of 16x may be planned anew now, because its photo has other detail than it was made with. `running`: there is a run; `itsFile`:
    // which is at this file; `onCard`: with tiles under way. The job under those is not taken away: the run looks again when they are there.
    inline bool MayRenewSecond(bool running, bool itsFile, bool onCard) { return !running || (itsFile && !onCard); }
}
