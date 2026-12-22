// The app's video interfaces (FrameSource.h, VideoJob.h) over the video module (src/video): the thin adapters that join
// the player and the queue to the real reader, writer and jobs. Plain C++: no WinRT; the engine only as an opaque
// pointer handed to the module's frame function (src/video/F0Processor.h).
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

struct srup_engine; // include/srup.h

namespace srup_app
{
    // Whether this build has the video module.
    bool VideoModuleBuiltIn();

    // What a video job needs of the app's engine: a call on the engine's thread, in turn with the pictures' calls, with
    // the loaded engine (null when none), the number of its load and its transformer file (Engine::CallBlocking).
    // The function returns false when an engine call in it failed. False when there is no engine. Empty: the jobs have no
    // engine (every frame comes from the bicubic stand-in).
    using VideoEngineCall = std::function<bool(std::function<bool(srup_engine*, uint64_t load, wchar_t const* transformer)> const&)>;

    // srup_run_options.tile_pipeline for the frames of video jobs begun from now on (on by default).
    void SetVideoTilePipeline(bool on);

    // The backend over the module; listFolder holds the list of unfinished jobs. Null without the module.
    std::unique_ptr<VideoBackend> MakeModuleVideoBackend(std::wstring const& listFolder, VideoEngineCall engine);

    // A frame source over the module's reader, frames as opaque BGRA.
    //  - readableLength: for a file still being written (Job::Progress().committedBytes), else null.
    //  - originMicroseconds: added to the file's timestamps, so that a job's output (whose time line starts at the
    //    source's origin, SourceInfo::startMicroseconds) is on the source's time line and pairs with it by time.
    //  - readableUntilSeconds: for a file still being written, the last readable frame's time on that line (negative:
    //    none yet; infinite: complete), and whether it can still grow; null for a complete file.
    //  - finalPath and finished: a job's output being written under its .partial name is renamed when the job
    //    finishes; from then on the source reads the final file, going on after the last frame it handed out.
    struct ModuleSourceOptions
    {
        std::function<uint64_t()> readableLength;
        int64_t originMicroseconds = 0;
        std::function<double(bool& growing)> readableUntilSeconds;
        std::wstring finalPath;
        std::function<bool()> finished;
    };
    std::shared_ptr<FrameSource> OpenModuleSource(std::wstring const& path, ModuleSourceOptions const& options, std::string& error);
}
