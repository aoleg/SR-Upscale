#include "Resample.h"

#include "FFmpegRuntime.h"

extern "C"
{
#include <libswscale/swscale.h>
}

namespace srup_video
{
    Status ResampleBicubic(Frame const& in, int32_t width, int32_t height, Frame& out)
    {
        if (in.Empty() || width < 1 || height < 1) return Status::Error(Code::InvalidArgument, "Nothing to resample.");
        if (in.format != PixelFormat::Rgb24 && in.format != PixelFormat::Bgra32)
            return Status::Error(Code::InvalidArgument, "Only RGB frames are resampled.");
        Status s = LoadFFmpeg();
        if (!s) return s;
        AVPixelFormat f = in.format == PixelFormat::Rgb24 ? AV_PIX_FMT_RGB24 : AV_PIX_FMT_BGRA;
        SwsContext* c = sws_getContext(in.width, in.height, f, width, height, f, SWS_BICUBIC | SWS_ACCURATE_RND, nullptr, nullptr, nullptr);
        if (!c) return Status::Error(Code::Internal, "The resampler cannot be set up.");
        Frame r;
        r.Allocate(width, height, in.format);
        uint8_t const* src[4] = {in.data[0], nullptr, nullptr, nullptr};
        int srcStride[4] = {int(in.stride[0]), 0, 0, 0};
        uint8_t* dst[4] = {r.data[0], nullptr, nullptr, nullptr};
        int dstStride[4] = {int(r.stride[0]), 0, 0, 0};
        sws_scale(c, src, srcStride, 0, in.height, dst, dstStride);
        sws_freeContext(c);
        r.pts = in.pts;
        r.duration = in.duration;
        r.timeBase = in.timeBase;
        r.keyFrame = in.keyFrame;
        r.color = in.color;
        out = std::move(r);
        return Status::Success();
    }
}
