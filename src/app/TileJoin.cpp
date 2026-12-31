#include "TileJoin.h"

#include <mutex>
#include <utility>

#include "SoftCard.h"

namespace srup_app
{
    namespace
    {
        std::mutex g_lock;
        std::shared_ptr<SoftCard> g_card;
    }

    void JoinOn(std::shared_ptr<SoftCard> card)
    {
        std::lock_guard<std::mutex> guard(g_lock);
        std::swap(g_card, card); // (the other one goes after the lock)
    }

    srup_status JoinTiles(srup_job const* job, srup_blend_options const* options, srup_cancel* cancel) { return JoinTilesBy(srup_job_blend, job, options, cancel); }

    srup_status JoinTilesBy(BlendCall engine, srup_job const* job, srup_blend_options const* options, srup_cancel* cancel)
    {
        std::shared_ptr<SoftCard> card;
        {
            std::lock_guard<std::mutex> guard(g_lock);
            card = g_card;
        }
        return card ? card->Join(engine, job, options, cancel) : engine(job, options, cancel);
    }

    JoinHere::JoinHere(int32_t device)
    {
        auto card = std::make_shared<SoftCard>();
        (void)card->Open(device, card->Releases()); // (without room for it: the processor)
        JoinOn(std::move(card));
    }
}
