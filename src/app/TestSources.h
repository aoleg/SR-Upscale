// Frame sources for testing the player without the video module: frames with their number drawn in, and a folder of
// numbered pictures read as a video. Either can stand for an output that is still being written: its readable part is
// set from outside (SetReadableUntil) and grows as a running job would make it grow. Plain C++ (WIC for the pictures).
#pragma once

#include <atomic>
#include <string>
#include <vector>

#include "FrameSource.h"

namespace srup_app
{
    // The readable part of a test source, settable from any thread.
    class TestSourceBase : public FrameSource
    {
    public:
        FrameSourceInfo const& Info() const override { return m_info; }
        int64_t ReadableUntil() const override { return m_readable.load(); }
        bool Growing() const override { return m_growing.load(); }
        // kNoPts: nothing readable yet. `growing`: more will come (an output being written).
        void SetReadableUntil(int64_t pts, bool growing)
        {
            m_readable.store(pts);
            m_growing.store(growing);
        }
        int64_t LastPts() const { return m_info.startPts + m_info.frameCount - 1; }

    protected:
        FrameSourceInfo m_info;
        std::atomic<int64_t> m_readable{INT64_MAX};
        std::atomic<bool> m_growing{false};
        int64_t m_next = 0; // the frame Next gives, as an index from the first
        ReadResult Readable(int64_t index) const;
    };

    // `frames` frames of width x height at `rate` (a time base of 1/rate: timestamp = frame number). Each frame shows its
    // number in large seven-segment digits; `after` draws them in another colour over a fine pattern, so the two sides
    // of the divider can be told apart at a glance and the numbers compared.
    class NumberedSource : public TestSourceBase
    {
    public:
        NumberedSource(int32_t width, int32_t height, int64_t frames, int32_t rateNum, int32_t rateDen, bool after);
        ReadResult Next(VideoFrame& out) override;
        ReadResult Seek(int64_t pts, VideoFrame& out) override;

        // The frame `index` as the source draws it.
        VideoFrame Make(int64_t index) const;

    private:
        bool m_after = false;
    };

    // The number drawn into a frame by NumberedSource, read back from its pixels; -1 when it cannot be read.
    int64_t ReadFrameNumber(HostImage const& image);

    // The pictures of a folder (PNG, JPEG, BMP, TIFF, WebP), in Explorer's order, as frames at `rate`.
    class ImageSequenceSource : public TestSourceBase
    {
    public:
        // Lists the folder and decodes the first picture for the size; false (and `error`) when there is none.
        bool Open(std::wstring const& folder, int32_t rateNum, int32_t rateDen, std::wstring& error);
        ReadResult Next(VideoFrame& out) override;
        ReadResult Seek(int64_t pts, VideoFrame& out) override;
        size_t Count() const { return m_files.size(); }

    private:
        ReadResult Load(int64_t index, VideoFrame& out);
        std::vector<std::wstring> m_files;
    };
}
