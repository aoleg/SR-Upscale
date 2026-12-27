// The viewer's "after" side, made away from the thread that draws: that one only takes it over. Plain C++, tested without a window.
#pragma once

#include "Compose.h"
#include "ImageDecode.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace srup_app
{
    // The patch's `pixels` (its bgra or its plain) into a picture of the size shown. With `over` what is there stays where they have nothing.
    // Only its rows [y0, y1).
    void LayPatch(HostImage& image, AfterPatch const& patch, std::vector<uint8_t> const& pixels, uint32_t y0, uint32_t y1);

    // A copy with threads of the pool: only for a thread that may wait. nullptr: out of memory.
    std::shared_ptr<ImagePyramid> CopyOfPyramid(ImagePyramid const& from);

    // The picture (w x h) as it is once `patch` lies on it, with its smaller levels: from the patch alone where it has every pixel, else from `under`,
    // which nobody may change meanwhile. nullptr: from neither, or out of memory. Then the patch is laid as it is.
    std::shared_ptr<ImagePyramid> WithPatch(ImagePyramid const* under, AfterPatch const& patch, uint32_t w, uint32_t h);
}
