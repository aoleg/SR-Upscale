// The app's video interfaces (FrameSource.h, VideoJob.h) over the video module (src/video): the thin adapters that join
// the player and the queue to the real reader, writer and jobs. Plain C++: no WinRT, no engine header.
//
// The module is linked statically when the build finds it (SRUP_HAVE_VIDEO_MODULE, set by SRUpscale.vcxproj when
// srup_video.lib exists); FFmpeg's DLLs are delay-loaded by it and load with the first video opened, never at start.
// Without the module the app builds as before and its video items use the fake backend (FakeVideo.h).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "FrameSource.h"
#include "VideoJob.h"

namespace srup_app
{
    // Whether this build has the video module.
    bool VideoModuleBuiltIn();

    // The backend over the module; listFolder holds the list of unfinished jobs. Null without the module.
    std::unique_ptr<VideoBackend> MakeModuleVideoBackend(std::wstring const& listFolder);

    // A frame source over the module's reader, frames as opaque BGRA.
    //  - readableLength: for a file still being written (Job::Progress().committedBytes), else null.
    //  - originMicroseconds: added to the file's timestamps, so that a job's output (whose time line starts at the
    //    source's origin, SourceInfo::startMicroseconds) is on the source's time line and pairs with it by time.
    //  - readableUntilSeconds: for a file still being written, the last readable frame's time on that line (-1: none
    //    yet), and whether it can still grow; null for a complete file.
    struct ModuleSourceOptions
    {
        std::function<uint64_t()> readableLength;
        int64_t originMicroseconds = 0;
        std::function<double(bool& growing)> readableUntilSeconds;
    };
    std::shared_ptr<FrameSource> OpenModuleSource(std::wstring const& path, ModuleSourceOptions const& options, std::string& error);
}
