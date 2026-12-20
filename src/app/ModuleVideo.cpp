#include "ModuleVideo.h"

#if SRUP_HAVE_VIDEO_MODULE

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>

#include "video/FFmpegRuntime.h"
#include "video/Job.h"
#include "video/Modes.h"
#include "video/Reader.h"

namespace srup_app
{
    namespace sv = srup_video;

    namespace
    {
        ReadResult ResultOf(sv::Code c)
        {
            switch (c)
            {
            case sv::Code::Ok: return ReadResult::Ok;
            case sv::Code::EndOfStream: return ReadResult::EndOfStream;
            case sv::Code::NotYet: return ReadResult::NotYet;
            default: return ReadResult::Error;
            }
        }

        // A Bgra32 frame (A = 255) as the viewer's picture.
        std::shared_ptr<HostImage const> ImageOf(sv::Frame const& f)
        {
            if (f.Empty() || f.format != sv::PixelFormat::Bgra32 || f.width <= 0 || f.height <= 0) return nullptr;
            auto image = std::make_shared<HostImage>();
            if (!image->Allocate(uint32_t(f.width), uint32_t(f.height))) return nullptr;
            for (int32_t y = 0; y < f.height; ++y) std::memcpy(image->Row(uint32_t(y)), f.data[0] + ptrdiff_t(y) * f.stride[0], size_t(f.width) * 4);
            return image;
        }

        sv::OutputMode ModeOf(VideoMode m)
        {
            switch (m)
            {
            case VideoMode::Hd: return sv::OutputMode::Hd;
            case VideoMode::X2: return sv::OutputMode::X2;
            case VideoMode::X4: return sv::OutputMode::X4;
            default: return sv::OutputMode::FullHd;
            }
        }

        VideoMode ModeOf(sv::OutputMode m)
        {
            switch (m)
            {
            case sv::OutputMode::Hd: return VideoMode::Hd;
            case sv::OutputMode::X2: return VideoMode::X2;
            case sv::OutputMode::X4: return VideoMode::X4;
            default: return VideoMode::FullHd;
            }
        }

        VideoFacts FactsOf(sv::SourceInfo const& s)
        {
            VideoFacts f;
            f.path = s.path;
            f.width = s.width;
            f.height = s.height;
            f.displayAspect = s.displayAspect.Valid() ? s.displayAspect.Value() : 0.0;
            f.frameRate = s.frameRate.Value();
            f.variableFrameRate = s.variableFrameRate;
            f.durationSeconds = s.durationSeconds;
            f.frameCount = s.frameCountEstimate;
            f.startMicroseconds = s.startMicroseconds;
            for (sv::StreamSummary const& st : s.streams)
            {
                if (st.kind == sv::StreamKind::Audio)
                {
                    f.hasAudio = true;
                    if (!st.copiesToMp4) f.streams.mp4CannotHoldAudio = true;
                }
                if (st.kind == sv::StreamKind::Subtitle && !st.copiesToMp4) f.streams.mp4CannotHoldSubtitles = true;
            }
            return f;
        }

        // ---- the frame source ------------------------------------------------------------------------------------

        class ModuleSource : public FrameSource
        {
        public:
            ModuleSource(std::unique_ptr<sv::Reader> reader, ModuleSourceOptions options)
                : m_reader(std::move(reader)), m_options(std::move(options))
            {
                sv::SourceInfo const& s = m_reader->Info();
                m_info.width = s.width;
                m_info.height = s.height;
                m_info.displayAspect = s.displayAspect.Valid() ? s.displayAspect.Value() : 0.0;
                m_info.timeBase = {s.timeBase.num, s.timeBase.den};
                m_info.frameRate = s.frameRate.Value();
                m_info.variableFrameRate = s.variableFrameRate;
                // The origin on this file's time base: added to every timestamp handed out, taken off every seek.
                if (m_options.originMicroseconds != 0 && s.timeBase.Valid())
                    m_offset = std::llround(double(m_options.originMicroseconds) * s.timeBase.den / (1e6 * s.timeBase.num));
                m_info.startPts = (s.startPts == sv::kNoTimestamp ? 0 : s.startPts) + m_offset;
                m_info.durationPts = s.durationPts;
                m_info.frameCount = s.frameCountEstimate;
            }

            FrameSourceInfo const& Info() const override { return m_info; }

            ReadResult Next(VideoFrame& out) override
            {
                sv::Frame f;
                ReadResult const r = ResultOf(m_reader->Next(f).code);
                if (r == ReadResult::Ok) return Convert(f, out);
                return r;
            }

            ReadResult Seek(int64_t pts, VideoFrame& out) override
            {
                sv::Frame f;
                ReadResult const r = ResultOf(m_reader->Seek(pts - m_offset, sv::SeekMode::Shown, f).code);
                if (r == ReadResult::Ok) return Convert(f, out);
                return r;
            }

            int64_t ReadableUntil() const override
            {
                if (!m_options.readableUntilSeconds) return INT64_MAX;
                bool growing = false;
                double const seconds = m_options.readableUntilSeconds(growing);
                if (seconds < 0) return kNoPts;
                return m_info.timeBase.FromSeconds(seconds + 1e-6);
            }

            bool Growing() const override
            {
                if (!m_options.readableUntilSeconds) return false;
                bool growing = false;
                m_options.readableUntilSeconds(growing);
                return growing;
            }

        private:
            ReadResult Convert(sv::Frame const& f, VideoFrame& out)
            {
                out.image = ImageOf(f);
                if (!out.image) return ReadResult::Error;
                out.pts = f.pts + m_offset;
                out.duration = f.duration;
                return ReadResult::Ok;
            }

            std::unique_ptr<sv::Reader> m_reader;
            ModuleSourceOptions m_options;
            FrameSourceInfo m_info;
            int64_t m_offset = 0;
        };

        // ---- the backend ---------------------------------------------------------------------------------------------

        class ModuleBackend : public VideoBackend
        {
        public:
            explicit ModuleBackend(std::wstring listFolder) : m_listFolder(std::move(listFolder)) {}

            bool NeedsModel() const override { return false; } // the frame function is the bicubic stand-in for now

            bool Probe(std::wstring const& path, VideoFacts& out, std::string& error) override
            {
                sv::SourceInfo info;
                sv::Status const s = sv::Probe(path, info);
                if (!s)
                {
                    error = s.message;
                    return false;
                }
                {
                    std::lock_guard lock(m_mutex);
                    m_sources[path] = info;
                }
                out = FactsOf(info);
                return true;
            }

            bool PlanSize(VideoFacts const& source, VideoMode mode, int32_t& width, int32_t& height) override
            {
                sv::SourceInfo info;
                if (!SourceOf(source.path, info)) return false;
                sv::OutputPlan plan;
                if (!sv::PlanOutput(info, ModeOf(mode), plan)) return false;
                width = plan.width;
                height = plan.height;
                return true;
            }

            double EstimatedFramesPerSecond(VideoFacts const&, int32_t outWidth, int32_t outHeight) override
            {
                // Output pixels per second measured by the jobs of this session (none yet: no estimate).
                double const rate = m_pixelsPerSecond.load();
                return rate > 0 && outWidth > 0 && outHeight > 0 ? rate / (double(outWidth) * outHeight) : 0.0;
            }

            std::shared_ptr<FrameSource> OpenSource(std::wstring const& path, std::string& error) override
            {
                return OpenModuleSource(path, {}, error);
            }

            std::shared_ptr<FrameSource> OpenFinished(std::wstring const& path, int64_t originMicroseconds, std::string& error) override
            {
                ModuleSourceOptions o;
                o.originMicroseconds = originMicroseconds;
                return OpenModuleSource(path, o, error);
            }

            std::shared_ptr<FrameSource> OpenUnfinished(VideoJobInfo const& job, std::string& error) override
            {
                sv::JobDescription d;
                sv::Status const s = sv::InspectJob(job.jobFile, d);
                if (!s)
                {
                    error = s.message;
                    return nullptr;
                }
                // Read as far as the last whole piece; the job can continue, so the part made can still grow.
                double const until = d.lastPts == sv::kNoTimestamp ? -1.0 : sv::ToSeconds(d.lastPts, d.source.timeBase);
                ModuleSourceOptions o;
                o.originMicroseconds = d.source.startMicroseconds;
                o.readableUntilSeconds = [until](bool& growing) {
                    growing = true;
                    return until;
                };
                return OpenModuleSource(d.partialPath, o, error);
            }

            std::unique_ptr<VideoJob> Create(VideoJobSpec const&, std::string& error) override
            {
                error = "Video jobs are not connected to the video module yet.";
                return nullptr;
            }

            std::unique_ptr<VideoJob> Resume(std::wstring const&, std::string& error) override
            {
                error = "Video jobs are not connected to the video module yet.";
                return nullptr;
            }

            bool Inspect(std::wstring const& jobFile, VideoJobInfo& out, std::string& error) override
            {
                sv::JobDescription d;
                sv::Status const s = sv::InspectJob(jobFile, d);
                if (!s)
                {
                    error = s.message;
                    return false;
                }
                out = InfoOf(d);
                std::lock_guard lock(m_mutex);
                m_sources[d.source.path] = d.source;
                return true;
            }

            std::vector<std::wstring> ListUnfinished() override { return sv::ListUnfinishedJobs(m_listFolder); }

            bool Discard(std::wstring const& jobFile, bool deleteOutput, std::string& error) override
            {
                sv::Status const s = sv::DiscardJob(jobFile, deleteOutput, m_listFolder);
                if (!s) error = s.message;
                return bool(s);
            }

            bool RewriteAsStandardMp4(std::wstring const& path, std::function<bool(double)> const& progress, std::string& error) override
            {
                sv::Status const s = sv::RewriteAsStandardMp4(path, progress);
                if (!s) error = s.message;
                return bool(s);
            }

        private:
            bool SourceOf(std::wstring const& path, sv::SourceInfo& out)
            {
                {
                    std::lock_guard lock(m_mutex);
                    if (auto it = m_sources.find(path); it != m_sources.end())
                    {
                        out = it->second;
                        return true;
                    }
                }
                VideoFacts facts;
                std::string error;
                if (!Probe(path, facts, error)) return false;
                std::lock_guard lock(m_mutex);
                out = m_sources[path];
                return true;
            }

            static VideoJobInfo InfoOf(sv::JobDescription const& d)
            {
                VideoJobInfo info;
                info.jobFile = d.jobFile;
                info.partialPath = d.partialPath;
                info.spec.source = d.spec.source;
                info.spec.output = d.spec.output;
                info.spec.mode = ModeOf(d.spec.mode);
                info.spec.copyAudio = d.spec.copyAudio;
                info.spec.overwrite = d.spec.overwrite;
                info.spec.encode.ok = true;
                info.spec.encode.codec = d.spec.encode.codec == sv::Codec::H265 ? VideoCodec::H265 : VideoCodec::H264;
                info.spec.encode.bitDepth = d.spec.encode.bitDepth;
                info.spec.encode.encoder = d.spec.encode.encoder == sv::Encoder::Windows ? VideoEncoder::Windows : VideoEncoder::Nvidia;
                info.spec.encode.container = d.spec.encode.container == sv::Container::Mkv ? VideoContainer::Mkv : VideoContainer::Mp4;
                info.spec.encode.quality = VideoQuality(int(d.spec.encode.quality));
                info.source = FactsOf(d.source);
                info.outWidth = d.plan.width;
                info.outHeight = d.plan.height;
                info.framesDone = d.framesDone;
                info.resumedBefore = d.resumedBefore;
                return info;
            }

            std::wstring m_listFolder;
            std::mutex m_mutex;
            std::map<std::wstring, sv::SourceInfo> m_sources; // what Probe found, by path (for PlanOutput)
            std::atomic<double> m_pixelsPerSecond{0.0};
        };
    }

    bool VideoModuleBuiltIn() { return true; }

    std::unique_ptr<VideoBackend> MakeModuleVideoBackend(std::wstring const& listFolder) { return std::make_unique<ModuleBackend>(listFolder); }

    std::shared_ptr<FrameSource> OpenModuleSource(std::wstring const& path, ModuleSourceOptions const& options, std::string& error)
    {
        sv::ReaderOptions ro;
        ro.format = sv::PixelFormat::Bgra32;
        ro.readableLength = options.readableLength;
        std::unique_ptr<sv::Reader> reader;
        sv::Status const s = sv::Reader::Open(path, ro, reader);
        if (!s)
        {
            error = s.message;
            return nullptr;
        }
        return std::make_shared<ModuleSource>(std::move(reader), options);
    }
}

#else // no video module in this build

namespace srup_app
{
    bool VideoModuleBuiltIn() { return false; }
    std::unique_ptr<VideoBackend> MakeModuleVideoBackend(std::wstring const&) { return nullptr; }
    std::shared_ptr<FrameSource> OpenModuleSource(std::wstring const&, ModuleSourceOptions const&, std::string& error)
    {
        error = "This build has no video module.";
        return nullptr;
    }
}

#endif
