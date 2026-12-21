// What the Settings > Video choices (Settings.h: VideoSettings) mean for one job: the encoders that work on this machine,
// the rules between the fields, and the concrete codec, bit depth, encoder and file format a job is started with.
// Plain C++ with no WinRT dependency, so it can be tested on its own.
#pragma once

#include "Settings.h"

#include <string_view>
#include <vector>

namespace srup_app
{
    // The encoders that opened successfully at start. Until the video module can try them (it opens each encoder once
    // with a small frame), ProbeVideoEncoders is a stub.
    struct EncoderSupport
    {
        bool nvidiaH264 = false;
        bool nvidiaH265 = false;
        bool nvidiaH265TenBit = false; // 10-bit H.265 (Main10)
        bool windowsH264 = false;      // Media Foundation's H.264 encoder on the CPU
        bool operator==(EncoderSupport const&) const = default;
    };

    // Stub: every encoder works, unless the environment variable SRUP_FAKE_ENCODERS lists the ones that do, as a comma
    // separated subset of "nvidia", "nvidia_h265", "nvidia_10bit", "windows" (empty: none; "nvidia" gives H.264 only).
    // Used to check the dialog and the fallbacks on a machine that has them all.
    EncoderSupport ProbeVideoEncoders();
    EncoderSupport ParseEncoderList(std::string_view list); // the parser behind the variable, for the tests

    // The encoders the dialog lists under "Automatic": only the working ones, NVIDIA first.
    std::vector<VideoEncoder> ListedEncoders(EncoderSupport const& e);
    // Whether an encoder can make this codec (and bit depth for H.265). Automatic: whether any listed encoder can.
    bool EncoderCan(EncoderSupport const& e, VideoEncoder enc, VideoCodec codec, int32_t bitDepth);
    // H.265 can be offered: the NVIDIA encoder makes it.
    bool CanOfferH265(EncoderSupport const& e);
    bool CanOfferTenBit(EncoderSupport const& e);

    // H.264 is always 8-bit; H.265 uses the stored h265BitDepth (8 or 10).
    int32_t EffectiveBitDepth(VideoSettings const& v);

    // What the source holds that decides the automatic file format.
    struct SourceStreams
    {
        bool mp4CannotHoldAudio = false;     // an audio codec MP4 does not carry (PCM, FLAC in some players, ...)
        bool mp4CannotHoldSubtitles = false; // subtitles other than MP4's own text (ASS, PGS, DVD, ...)
    };

    // A job's encode settings, every "Automatic" decided.
    struct ResolvedVideo
    {
        bool ok = false;            // false: no working encoder at all; the job cannot start
        VideoCodec codec = VideoCodec::H264;
        int32_t bitDepth = 8;
        VideoEncoder encoder = VideoEncoder::Nvidia; // never Automatic when ok
        VideoContainer container = VideoContainer::Mp4; // never Automatic
        VideoQuality quality = VideoQuality::High;
        // What had to change against the settings, for a line in the queue item: the chosen encoder did not open, so
        // another one is used; H.265 or 10-bit is not possible here, so H.264 or 8-bit is used.
        bool encoderFellBack = false;
        bool codecFellBack = false;
        bool bitDepthFellBack = false;
    };

    // Automatic encoder: NVIDIA when it makes the codec, else Windows (H.264 only). A chosen encoder that does not
    // work falls back the same way. H.265 without the NVIDIA encoder becomes H.264; 10-bit without Main10 becomes 8-bit.
    // Automatic format: MP4, or MKV when the source has audio or subtitles MP4 cannot hold.
    ResolvedVideo ResolveVideo(VideoSettings const& v, EncoderSupport const& e, SourceStreams const& src);

    // The options a video's still is made and shown with: what its job applies to the frames and nothing else. The
    // size comes from the Videos group and the Creativity from the model's (VideoBackend::PrepareStill); none of the
    // Stills group applies: no Fidelity, Restore colors, Sharpen or Color fix, and no Resize before.
    UpscaleOptions VideoFrameOptions(UpscaleOptions o);
}
