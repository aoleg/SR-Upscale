// What the viewer's video player reads: a stream of frames with timestamps (video plan, work package A2). Plain C++
// with no WinRT, FFmpeg or engine header, so the player can be tested with the test sources of TestSources.h.
//
// Shaped after the video module's reader (src/video/Reader.h): frames come in presentation order with the source's
// own timestamps (variable frame rate kept), a seek gives the frame shown at a time (SeekMode::Shown), and a file that
// is still being written is read only as far as it has been committed. The adapter to the module (a later step)
// converts its Bgra32 frames into HostImage and Job::Progress into ReadableUntil.
#pragma once

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>

#include "ImageDecode.h"

namespace srup_app
{
    constexpr int64_t kNoPts = INT64_MIN;

    // Seconds per timestamp unit, as a fraction (1/25 for a 25 fps image sequence; 1/90000 for MPEG).
    struct TimeBase
    {
        int32_t num = 1;
        int32_t den = 25;

        double Seconds(int64_t pts) const { return pts == kNoPts || den == 0 ? 0.0 : double(pts) * num / den; }
        // The timestamp at `seconds`, rounded down (a frame starting exactly there counts as shown).
        int64_t FromSeconds(double seconds) const { return num == 0 ? 0 : int64_t(std::floor(seconds * den / num + 1e-9)); }
    };

    struct FrameSourceInfo
    {
        int32_t width = 0;           // stored size of the frames handed out
        int32_t height = 0;
        double displayAspect = 0.0;  // width / height on screen; 0 = width / height (square pixels)
        TimeBase timeBase;
        double frameRate = 0.0;      // average frames per second
        bool variableFrameRate = false;
        int64_t startPts = 0;        // the first frame's timestamp
        int64_t durationPts = 0;     // from the first frame's start to the last frame's end; 0 = unknown
        int64_t frameCount = 0;      // estimate

        double DisplayAspect() const { return displayAspect > 0 ? displayAspect : height > 0 ? double(width) / height : 1.0; }
        double StartSeconds() const { return timeBase.Seconds(startPts); }
        double DurationSeconds() const { return timeBase.Seconds(durationPts); }
    };

    // One decoded picture: premultiplied (opaque) BGRA, as the viewer draws it, shared and immutable.
    struct VideoFrame
    {
        int64_t pts = kNoPts;
        int64_t duration = 0; // in the source's time base; 0 = unknown
        std::shared_ptr<HostImage const> image;

        bool Empty() const { return !image; }
    };

    enum class ReadResult
    {
        Ok,
        EndOfStream, // after the last frame
        NotYet,      // a file being written has nothing more readable yet: try again later
        Error,
    };

    // One reader. Used by one thread at a time (the player's worker); ReadableUntil from any thread.
    class FrameSource
    {
    public:
        virtual ~FrameSource() = default;

        virtual FrameSourceInfo const& Info() const = 0;
        // The next frame in presentation order.
        virtual ReadResult Next(VideoFrame& out) = 0;
        // The frame on screen at `pts`: the last frame whose timestamp is at or before it (the first frame for an earlier
        // time). The following Next gives the frame after it. NotYet when that frame is not readable yet.
        virtual ReadResult Seek(int64_t pts, VideoFrame& out) = 0;
        // The last timestamp that may be read now: for a file still being written, the last frame of its committed
        // part (kNoPts: none yet); for a complete source, its last frame (or INT64_MAX when not known before the end).
        virtual int64_t ReadableUntil() const = 0;
        // Whether the readable part can still grow (an output still being written).
        virtual bool Growing() const { return false; }
    };
}
