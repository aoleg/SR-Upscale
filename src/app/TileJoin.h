// Joins a job's tiles (srup_job_blend) on the graphics card that JoinOn has named, or on the processor: without one, before it is open, and when it fails.
// The pixels are the same. By the engine's plain names, as SoftCard. No WinRT. Any thread but the one that draws.
#pragma once

#include <srup.h>

#include <memory>

namespace srup_app
{
    class SoftCard;
    void JoinOn(std::shared_ptr<SoftCard> card); // nullptr: the processor from now on
    // As srup_job_blend; `options->card` is set here.
    srup_status JoinTiles(srup_job const* job, srup_blend_options const* options, srup_cancel* cancel);
    using BlendCall = srup_status (*)(srup_job const*, srup_blend_options const*, srup_cancel*);
    srup_status JoinTilesBy(BlendCall engine, srup_job const* job, srup_blend_options const* options, srup_cancel* cancel); // srup_job_blend of the engine that made the job

    // For the command line: a card on `device` for as long as this is here; it goes before the engine does.
    class JoinHere
    {
    public:
        explicit JoinHere(int32_t device);
        ~JoinHere() { JoinOn(nullptr); }
        JoinHere(JoinHere const&) = delete;
        JoinHere& operator=(JoinHere const&) = delete;
    };
}
