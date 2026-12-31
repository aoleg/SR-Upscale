#include "TileJoin.h"

#include <algorithm>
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

    std::vector<uint8_t> ResampleBox8Fast(uint8_t const* src, int32_t sw, int32_t sh, size_t stride, int32_t channels, CropBox box, int32_t dw, int32_t dh)
    {
        constexpr int64_t kSmall = 1 << 20; // pixels: below, the processor is done as soon
        std::shared_ptr<SoftCard> card;
        if (dw > 0 && dh > 0 && std::max(int64_t(sw) * sh, int64_t(dw) * dh) >= kSmall)
        {
            std::lock_guard<std::mutex> guard(g_lock);
            card = g_card;
        }
        if (card)
        {
            CropBox in = box;
            ClampBox(in, sw, sh);
            ResizeSide const across = BoxSide(sw, in.left, in.width, dw), down = BoxSide(sh, in.top, in.height, dh);
            auto const side = [](ResizeSide const& s) { return srup_resize_side{int32_t(s.first.size()), s.first.data(), s.taps.data(), s.weights.data()}; };
            std::vector<uint8_t> out(size_t(dw) * size_t(dh) * size_t(channels));
            if (card->Resize(src, sw, sh, int64_t(stride), channels, side(across), side(down), out.data())) return out;
        }
        return ResampleBox8(src, sw, sh, stride, channels, box, dw, dh);
    }

    JoinHere::JoinHere(int32_t device)
    {
        auto card = std::make_shared<SoftCard>();
        (void)card->Open(device, card->Releases()); // (without room for it: the processor)
        JoinOn(std::move(card));
    }
}
