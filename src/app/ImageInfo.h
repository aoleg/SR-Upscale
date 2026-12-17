// What Windows can tell about image files without decoding the pixels (WIC): the file types it can decode, and an
// image's size as displayed (EXIF orientation applied). Safe to call from any thread.
#pragma once

#include <string>

#include "Queue.h"
#include "Sizes.h"

namespace srup_app
{
    // Lower-case extensions of every installed WIC decoder (".jpg", ".heic" when its codec is installed, camera raw...).
    ExtensionSet DecodableExtensions();
    // Pattern for the Open dialog: "*.jpg;*.png;...".
    std::wstring ExtensionPattern(ExtensionSet const& extensions);
    // The displayed size, or {0,0} when the file cannot be read as an image.
    PixelSize ReadImageSize(std::wstring const& path);
}
