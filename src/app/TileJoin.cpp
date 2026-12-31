#include "TileJoin.h"

#include <algorithm>
#include <mutex>
#include <utility>

#include "ImageOps.h"
#include "SoftCard.h"

namespace srup_app
{
    namespace
    {
        std::mutex g_lock;
        std::shared_ptr<SoftCard> g_card;
        std::shared_ptr<SoftCard> CardNow()
        {
            std::lock_guard<std::mutex> guard(g_lock);
            return g_card;
        }

        bool FinishOnCard(PostOptions const& post, int parts, FloatImage& image, FloatImage const& bicubic, FloatImage* before)
        {
            constexpr int64_t kSmall = 256 * 256;
            if (int64_t(image.w) * image.h < kSmall) return false;
            std::shared_ptr<SoftCard> const card = CardNow();
            if (!card) return false;
            srup_finish f{};
            srup_finish_init(&f);
            if (parts & kFinishBefore)
            {
                f.original = bicubic.px.data();
                if (post.colorFix == ColorFix::Wavelet) f.wavelet = post.waveletLevels, f.lightness = post.waveletLightness;
                else if (post.colorFix == ColorFix::AdaIN && post.stats.valid)
                {
                    f.shifted = 1;
                    post.stats.Shift(f.scale, f.shift);
                }
                f.fidelity = float(std::clamp(post.fidelity, 0.0, 1.0));
            }
            if (before)
            {
                before->w = image.w, before->h = image.h;
                before->px.resize(image.px.size());
                f.before = before->px.data();
            }
            if ((parts & kFinishSharpen) && post.sharpen > 0)
            {
                constexpr int32_t kinds[] = {SRUP_SHARPEN_BILATERAL, SRUP_SHARPEN_UNSHARP, SRUP_SHARPEN_DECONVOLUTION, SRUP_SHARPEN_HIGH_PASS, SRUP_SHARPEN_WAVELET}; // SharpenMethod's order
                f.sharpen = kinds[int(post.sharpenMethod)];
                f.amount = float(post.sharpen);
            }
            return card->Finish(f, image.px.data(), image.w, image.h);
        }
    }

    void JoinOn(std::shared_ptr<SoftCard> card)
    {
        std::lock_guard<std::mutex> guard(g_lock);
        std::swap(g_card, card); // (the other one goes after the lock)
        FinishWith(g_card ? FinishOnCard : nullptr);
    }

    srup_status JoinTiles(srup_job const* job, srup_blend_options const* options, srup_cancel* cancel) { return JoinTilesBy(srup_job_blend, job, options, cancel); }

    srup_status JoinTilesBy(BlendCall engine, srup_job const* job, srup_blend_options const* options, srup_cancel* cancel)
    {
        std::shared_ptr<SoftCard> const card = CardNow();
        return card ? card->Join(engine, job, options, cancel) : engine(job, options, cancel);
    }

    std::vector<uint8_t> ResampleBox8Fast(uint8_t const* src, int32_t sw, int32_t sh, size_t stride, int32_t channels, CropBox box, int32_t dw, int32_t dh)
    {
        constexpr int64_t kSmall = 1 << 20; // pixels: below, the processor is done as soon
        bool const large = dw > 0 && dh > 0 && std::max(int64_t(sw) * sh, int64_t(dw) * dh) >= kSmall;
        if (std::shared_ptr<SoftCard> const card = large ? CardNow() : nullptr)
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
