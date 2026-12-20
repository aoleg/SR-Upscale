// Types shared by the video module (reader, writer, jobs): status codes, rationals and timestamps, frames as host
// buffers, and the facts about a source. Plain C++ with no FFmpeg, WinRT or engine header, so the app, the CLI and the
// tests can include it freely. Thread safety: none of these types is synchronised; a Frame's pixels may be shared
// between threads once nobody writes them.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace srup_video
{
    // ---- status ---------------------------------------------------------------------------------------------------

    enum class Code
    {
        Ok,
        EndOfStream,    // no more frames: the whole source (or the readable part of a finished file) was read
        NotYet,         // a file that is still being written has no more readable data yet; try again later
        Paused,         // Job::Run returned because Pause was asked for; Run again continues
        Stopped,        // Job::Run returned because Stop was asked for; the job is on disk and resumable
        Cancelled,      // the frame function was cancelled
        InvalidArgument,
        NotFound,       // a file does not exist
        Unsupported,    // a source or a setting this version refuses (the message says which and why)
        FfmpegMissing,  // the FFmpeg DLLs could not be loaded (FFmpegRuntime.h)
        EncoderMissing, // the asked-for encoder cannot be opened on this machine
        FrameSizeUnsupported, // the encoder cannot take frames of the output's size (the message says its limit and the ways out)
        Io,             // a read or write failed
        DiskFull,       // a write failed for lack of space; the job keeps its last whole piece and is resumable
        Decode,
        Encode,
        Mux,
        Engine,         // the frame function failed (the model, its device, or its memory); the message says how
        SourceChanged,  // resume: the source is not the file the job was started on
        CannotResume,   // resume: the output or the job file does not allow an exact continuation
        Internal,
    };

    struct Status
    {
        Code code = Code::Ok;
        std::string message; // UTF-8, one sentence for the user or the log; empty when Ok

        bool Ok() const { return code == Code::Ok; }
        explicit operator bool() const { return Ok(); }
        static Status Success() { return {}; }
        static Status Error(Code c, std::string m) { return {c, std::move(m)}; }
    };

    // ---- time -----------------------------------------------------------------------------------------------------

    struct Rational
    {
        int32_t num = 0;
        int32_t den = 1;

        bool Valid() const { return num > 0 && den > 0; }
        double Value() const { return den ? double(num) / double(den) : 0.0; }
        bool operator==(Rational const& o) const = default;
    };

    // Timestamps are integers in a stream's own time base, never frame numbers: variable frame rate and gaps are kept
    // exactly as the source has them.
    constexpr int64_t kNoTimestamp = INT64_MIN;
    inline double ToSeconds(int64_t ts, Rational timeBase) { return ts == kNoTimestamp ? 0.0 : double(ts) * timeBase.Value(); }

    // ---- frames ---------------------------------------------------------------------------------------------------

    enum class PixelFormat
    {
        None,
        Rgb24,     // interleaved R, G, B; 8 bits each; one plane
        Bgra32,    // interleaved B, G, R, A (A = 255); one plane; what a Direct3D B8G8R8A8 texture takes
        Yuv420p,   // planar Y, U, V; 8 bits; chroma half size in both directions
        Yuv420p10, // planar Y, U, V; 10 bits in the low bits of 16-bit little-endian samples
        Nv12,      // Y plane, then interleaved U, V at half size; 8 bits
        P010,      // as NV12 with 16-bit samples, the 10 bits in the high bits
    };

    // How the pixel values are to be read: the source's tags, or the tags written into the output.
    // Values are the ISO/IEC 23091-4 (H.273) code points, as in the bit streams; 2 = unspecified.
    struct ColorInfo
    {
        int32_t primaries = 2;
        int32_t transfer = 2;
        int32_t matrix = 2;
        bool fullRange = false; // false: limited (16-235); true: full (0-255)

        bool IsHdr() const { return transfer == 16 /* PQ */ || transfer == 18 /* HLG */; }
        bool operator==(ColorInfo const& o) const = default;
    };

    // One picture in host memory with its timestamp. Copies share the pixels (the storage is reference-counted);
    // Clone() makes a deep copy. A frame handed to a callback stays valid as long as a copy of it is kept.
    struct Frame
    {
        int32_t width = 0;
        int32_t height = 0;
        PixelFormat format = PixelFormat::None;
        std::array<uint8_t*, 3> data{};    // planes; unused ones are null
        std::array<ptrdiff_t, 3> stride{}; // bytes between rows of each plane

        int64_t pts = kNoTimestamp; // presentation time in timeBase: the source's own timestamp, unchanged
        int64_t duration = 0;       // in timeBase; 0 when unknown
        Rational timeBase;
        bool keyFrame = false;      // decoded from a keyframe (reader); to be encoded as one (writer)
        Rational sampleAspect{1, 1}; // pixel shape; 1:1 is square
        ColorInfo color;

        std::shared_ptr<uint8_t> storage; // owns data[]; null for an empty frame

        bool Empty() const { return !storage; }
        double Seconds() const { return ToSeconds(pts, timeBase); }
        // Allocates zeroed planes for this size and format (rows 64-byte aligned); timing fields are left as they are.
        void Allocate(int32_t w, int32_t h, PixelFormat f);
        Frame Clone() const;
    };

    // ---- source facts ---------------------------------------------------------------------------------------------

    enum class StreamKind
    {
        Video,
        Audio,
        Subtitle,
        Data,       // timed metadata and the like; not copied
        Attachment, // fonts in MKV; copied into MKV only
    };

    struct StreamSummary
    {
        int32_t index = -1;        // the stream's index in the source file
        StreamKind kind = StreamKind::Data;
        std::string codec;         // FFmpeg's codec name ("ac3", "aac", "subrip", "hdmv_pgs_subtitle")
        std::string language;      // ISO 639-2 from the stream's tags, or ""
        std::string title;         // from the stream's tags, or ""
        bool defaultStream = false;
        bool copiesToMp4 = false;  // an MP4 can hold this stream as it is
        bool copiesToMkv = false;  // an MKV can hold this stream as it is
    };

    enum class FieldOrder
    {
        Progressive,
        TopFirst,
        BottomFirst,
        Unknown, // the container does not say; the decoder's per-frame flags decide (see ReaderOptions::deinterlace)
    };

    struct SourceInfo
    {
        std::wstring path;
        uint64_t fileSize = 0;
        std::string container;   // FFmpeg's demuxer name ("matroska,webm", "mov,mp4,m4a,3gp,3g2,mj2", "avi", ...)

        int32_t videoStream = -1; // index of the video stream that is read (the default or first one)
        std::string videoCodec;   // "h264", "hevc", "mpeg2video", ...
        int32_t width = 0;        // coded picture size of the frames the reader hands out
        int32_t height = 0;
        Rational sampleAspect{1, 1};
        Rational displayAspect;   // width * sampleAspect / height, reduced
        int32_t displayWidth = 0; // width in square pixels at this height (width * sampleAspect, rounded to even)
        int32_t rotation = 0;     // 0, 90, 180 or 270: clockwise turn the container asks for when showing the picture
        int32_t bitDepth = 8;     // bits per sample of the decoded frames
        ColorInfo color;
        FieldOrder fieldOrder = FieldOrder::Progressive;
        bool deinterlaced = false; // the reader passes every frame through bwdif (one frame out per frame in)

        Rational timeBase;        // of the video stream: every video timestamp is in this unit
        Rational frameRate;       // average frame rate (frames / duration) as the container gives it
        bool variableFrameRate = false; // frame durations differ (from the container's own rate fields; a guess until read)
        int64_t startPts = kNoTimestamp; // timestamp of the first frame, in timeBase
        int64_t durationPts = 0;  // of the video stream, in timeBase; 0 when unknown
        double durationSeconds = 0.0;
        int64_t frameCountEstimate = 0; // from the container's count or duration x rate; exact only after a full read
        // The file's start time over all its streams, in microseconds (0 when unknown): the origin of the output's
        // time line (output timestamps are the source's minus this).
        int64_t startMicroseconds = 0;

        std::vector<StreamSummary> streams; // every stream of the file, video included
        int32_t chapterCount = 0;
    };

    // A short English description of a code, for logs ("disk full").
    char const* CodeName(Code c);
}
