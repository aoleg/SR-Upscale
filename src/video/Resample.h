// Resampling of frames on the CPU (libswscale, bicubic): the CPU step of the F0 frame function for ratios other than
// 2 and 4, and the bicubic stand-in for the model in tests and the CLI's --bicubic.
#pragma once

#include "VideoTypes.h"

namespace srup_video
{
    // `in` (Rgb24 or Bgra32) to width x height in the same format; timing fields are copied. Code::InvalidArgument
    // for another format or a size below 1.
    Status ResampleBicubic(Frame const& in, int32_t width, int32_t height, Frame& out);
}
