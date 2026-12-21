#include "FakeVideo.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

#include "TestSources.h"

namespace srup_app
{
    namespace
    {
        using Keys = std::map<std::string, std::string>;

        std::string Utf8(std::wstring const& w)
        {
            if (w.empty()) return {};
            int const n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
            std::string s(size_t(n), '\0');
            WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
            return s;
        }

        std::wstring Wide(std::string const& s)
        {
            if (s.empty()) return {};
            int const n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
            std::wstring w(size_t(n), L'\0');
            MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
            return w;
        }

        bool Exists(std::wstring const& path) { return GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES; }

        // A text file of "key=value" lines after a first line that names its kind.
        bool ReadKeys(std::wstring const& path, char const* magic, Keys& out)
        {
            std::ifstream f(path, std::ios::binary);
            if (!f) return false;
            std::string line;
            if (!std::getline(f, line)) return false;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line != magic) return false;
            while (std::getline(f, line))
            {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                size_t const eq = line.find('=');
                if (eq != std::string::npos) out[line.substr(0, eq)] = line.substr(eq + 1);
            }
            return true;
        }

        // Written whole beside the file, then moved over it: a reader sees the old file or the new one.
        bool WriteKeys(std::wstring const& path, char const* magic, Keys const& keys)
        {
            std::wstring const temp = path + L".tmp";
            {
                std::ofstream f(temp, std::ios::binary | std::ios::trunc);
                if (!f) return false;
                f << magic << "\n";
                for (auto const& [k, v] : keys) f << k << "=" << v << "\n";
                if (!f.good()) return false;
            }
            return MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
        }

        int64_t Int(Keys const& k, char const* key, int64_t fallback = 0)
        {
            auto it = k.find(key);
            if (it == k.end()) return fallback;
            try
            {
                return std::stoll(it->second);
            }
            catch (...)
            {
                return fallback;
            }
        }

        double Real(Keys const& k, char const* key, double fallback = 0)
        {
            auto it = k.find(key);
            if (it == k.end()) return fallback;
            try
            {
                return std::stod(it->second);
            }
            catch (...)
            {
                return fallback;
            }
        }

        std::string Str(Keys const& k, char const* key)
        {
            auto it = k.find(key);
            return it == k.end() ? std::string() : it->second;
        }

        constexpr char kVideoMagic[] = "srup-fake-video";
        constexpr char kJobMagic[] = "srup-fake-job";
        constexpr char kOutputMagic[] = "srup-fake-output";

        // ---- the list of unfinished jobs ----------------------------------------------------------------------

        std::mutex& ListMutex()
        {
            static std::mutex m;
            return m;
        }

        std::wstring ListPath(std::wstring const& folder)
        {
            if (folder.empty()) return {};
            std::wstring p = folder;
            if (p.back() != L'\\' && p.back() != L'/') p += L'\\';
            return p + L"unfinished-videos.txt";
        }

        std::vector<std::wstring> ReadList(std::wstring const& path)
        {
            std::vector<std::wstring> out;
            std::ifstream f(path, std::ios::binary);
            std::string line;
            while (f && std::getline(f, line))
            {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!line.empty()) out.push_back(Wide(line));
            }
            return out;
        }

        void WriteList(std::wstring const& path, std::vector<std::wstring> const& entries)
        {
            std::wstring const temp = path + L".tmp";
            {
                std::ofstream f(temp, std::ios::binary | std::ios::trunc);
                for (auto const& e : entries) f << Utf8(e) << "\n";
            }
            MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
        }

        bool SameFile(std::wstring const& a, std::wstring const& b)
        {
            return a.size() == b.size() && CompareStringOrdinal(a.c_str(), int(a.size()), b.c_str(), int(b.size()), TRUE) == CSTR_EQUAL;
        }

        void ListAdd(std::wstring const& folder, std::wstring const& jobFile)
        {
            std::wstring const path = ListPath(folder);
            if (path.empty()) return;
            std::lock_guard lock(ListMutex());
            auto entries = ReadList(path);
            if (std::none_of(entries.begin(), entries.end(), [&](std::wstring const& e) { return SameFile(e, jobFile); })) entries.push_back(jobFile);
            WriteList(path, entries);
        }

        void ListRemove(std::wstring const& folder, std::wstring const& jobFile)
        {
            std::wstring const path = ListPath(folder);
            if (path.empty()) return;
            std::lock_guard lock(ListMutex());
            auto entries = ReadList(path);
            entries.erase(std::remove_if(entries.begin(), entries.end(), [&](std::wstring const& e) { return SameFile(e, jobFile); }), entries.end());
            WriteList(path, entries);
        }

        // ---- sizes -----------------------------------------------------------------------------------------------

        int32_t Even(double v) { return std::max(2, int32_t(std::lround(v / 2)) * 2); }

        bool Plan(VideoFacts const& s, VideoMode mode, int32_t& w, int32_t& h)
        {
            if (s.width <= 0 || s.height <= 0) return false;
            if (mode == VideoMode::X2 || mode == VideoMode::X4)
            {
                int32_t const k = mode == VideoMode::X2 ? 2 : 4;
                w = s.width * k;
                h = s.height * k;
                return w <= 8192 && h <= 8192;
            }
            double const aspect = s.displayAspect > 0 ? s.displayAspect : double(s.width) / s.height;
            double boxW = mode == VideoMode::Hd ? 1280 : 1920, boxH = mode == VideoMode::Hd ? 720 : 1080;
            if (aspect < 1) std::swap(boxW, boxH); // a portrait source: the box is turned
            double const k = std::min(boxW / aspect, boxH); // the height that fits
            h = Even(k);
            w = Even(k * aspect);
            return true;
        }

        VideoFacts FactsOf(std::wstring const& path, FakeVideoSpec const& v)
        {
            VideoFacts f;
            f.path = path;
            f.width = v.width;
            f.height = v.height;
            f.frameRate = v.rate;
            f.frameCount = v.frames;
            f.durationSeconds = v.rate > 0 ? double(v.frames) / v.rate : 0;
            f.hasAudio = v.audio;
            f.streams.mp4CannotHoldAudio = v.audio && v.mp4CannotHoldAudio;
            return f;
        }

        // The output's frames: the "after" folder, or numbered frames at the output size; readable as far as written.
        std::shared_ptr<TestSourceBase> MakeOutputSource(FakeVideoSpec const& v, int32_t w, int32_t h)
        {
            if (!v.afterFolder.empty())
            {
                auto s = std::make_shared<ImageSequenceSource>();
                std::wstring error;
                if (s->Open(v.afterFolder, v.rate, 1, error)) return s;
                return nullptr;
            }
            return std::make_shared<NumberedSource>(w, h, v.frames, v.rate, 1, true);
        }

        void SetWritten(TestSourceBase& s, int64_t frames, bool growing)
        {
            if (frames <= 0) s.SetReadableUntil(kNoPts, growing);
            else s.SetReadableUntil(s.Info().startPts + std::min(frames, s.Info().frameCount) - 1, growing);
        }

        double Now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

        // ---- job files ----------------------------------------------------------------------------------------

        Keys JobKeys(VideoJobInfo const& info)
        {
            VideoJobSpec const& s = info.spec;
            return {{"source", Utf8(s.source)},
                    {"output", Utf8(s.output)},
                    {"mode", VideoModeName(s.mode)},
                    {"codec", std::to_string(int(s.encode.codec))},
                    {"bit_depth", std::to_string(s.encode.bitDepth)},
                    {"encoder", std::to_string(int(s.encode.encoder))},
                    {"container", std::to_string(int(s.encode.container))},
                    {"quality", std::to_string(int(s.encode.quality))},
                    {"copy_audio", s.copyAudio ? "1" : "0"},
                    {"overwrite", s.overwrite ? "1" : "0"},
                    {"out_width", std::to_string(info.outWidth)},
                    {"out_height", std::to_string(info.outHeight)}};
        }

        bool ReadJob(std::wstring const& jobFile, VideoJobInfo& info, FakeVideoSpec& source, std::string& error)
        {
            Keys k;
            if (!ReadKeys(jobFile, kJobMagic, k))
            {
                error = "The job file cannot be read.";
                return false;
            }
            info = {};
            info.jobFile = jobFile;
            VideoJobSpec& s = info.spec;
            s.source = Wide(Str(k, "source"));
            s.output = Wide(Str(k, "output"));
            ParseVideoMode(Str(k, "mode"), s.mode);
            s.encode.ok = true;
            s.encode.codec = VideoCodec(Int(k, "codec"));
            s.encode.bitDepth = int32_t(Int(k, "bit_depth", 8));
            s.encode.encoder = VideoEncoder(Int(k, "encoder", 1));
            s.encode.container = VideoContainer(Int(k, "container", 1));
            s.encode.quality = VideoQuality(Int(k, "quality", 2));
            s.copyAudio = Int(k, "copy_audio", 1) != 0;
            s.overwrite = Int(k, "overwrite") != 0;
            info.outWidth = int32_t(Int(k, "out_width"));
            info.outHeight = int32_t(Int(k, "out_height"));
            info.partialPath = VideoPartialPathFor(s.output);
            if (!ReadFakeVideo(s.source, source))
            {
                error = "The source of the job is no longer there or has changed.";
                return false;
            }
            info.source = FactsOf(s.source, source);
            Keys out;
            if (ReadKeys(info.partialPath, kOutputMagic, out))
            {
                info.framesDone = std::clamp<int64_t>(Int(out, "frames"), 0, source.frames);
                info.resumedBefore = Int(out, "resumed") != 0;
            }
            return true;
        }

        // ---- the job ------------------------------------------------------------------------------------------

        class FakeJob : public VideoJob
        {
        public:
            FakeJob(VideoJobInfo info, FakeVideoSpec source, std::wstring listFolder, bool resumed)
                : m_info(std::move(info)), m_source(std::move(source)), m_listFolder(std::move(listFolder)), m_resumed(resumed)
            {
                m_made = m_committed = m_info.framesDone;
            }

            // Destroyed without Stop: the thread ends where it is and nothing more is written, as when the process
            // is killed (the output keeps its last whole piece).
            ~FakeJob() override
            {
                {
                    std::lock_guard lock(m_mutex);
                    m_quit = true;
                }
                m_wake.notify_all();
                if (m_thread.joinable()) m_thread.join();
            }

            void Start() override
            {
                std::lock_guard lock(m_mutex);
                if (m_state == VideoJobState::Stopped || m_state == VideoJobState::Finished || m_state == VideoJobState::Failed) return;
                m_wantRun = true;
                if (!m_thread.joinable()) m_thread = std::thread([this] { Main(); });
                m_wake.notify_all();
            }

            void Pause() override
            {
                std::lock_guard lock(m_mutex);
                m_wantRun = false;
                m_wake.notify_all();
            }

            void Stop() override
            {
                std::lock_guard lock(m_mutex);
                if (m_state == VideoJobState::Finished || m_state == VideoJobState::Failed || m_state == VideoJobState::Stopped) return;
                if (!m_thread.joinable())
                {
                    m_state = VideoJobState::Stopped; // nothing in hand
                    m_wake.notify_all();
                    return;
                }
                m_wantStop = true;
                m_wake.notify_all();
            }

            bool Wait(double seconds) override
            {
                std::unique_lock lock(m_mutex);
                return m_wake.wait_for(lock, std::chrono::duration<double>(seconds), [this] { return Idle(); });
            }

            VideoJobState State() const override
            {
                std::lock_guard lock(m_mutex);
                return m_state;
            }

            VideoJobProgress Progress() const override
            {
                std::lock_guard lock(m_mutex);
                VideoJobProgress p;
                p.framesDone = m_made;
                p.framesTotal = m_source.frames;
                p.secondsDone = double(m_made) / m_source.rate;
                p.secondsTotal = double(m_source.frames) / m_source.rate;
                double const elapsed = Now() - m_sessionStart;
                if (m_state == VideoJobState::Running && m_made > m_sessionFrames && elapsed > 0)
                    p.framesPerSecond = double(m_made - m_sessionFrames) / elapsed;
                else p.framesPerSecond = m_lastFps;
                p.finished = m_state == VideoJobState::Finished;
                p.outputPath = p.finished ? m_info.spec.output : m_info.partialPath;
                p.interrupted = m_resumed;
                return p;
            }

            VideoJobInfo const& Info() const override { return m_info; }

            std::string Error() const override
            {
                std::lock_guard lock(m_mutex);
                return m_error;
            }
            VideoJobProblem Problem() const override { return State() == VideoJobState::Failed ? VideoJobProblem::Other : VideoJobProblem::None; }

            std::shared_ptr<FrameSource> OpenOutput() override
            {
                auto s = MakeOutputSource(m_source, m_info.outWidth, m_info.outHeight);
                if (!s) return nullptr;
                std::lock_guard lock(m_mutex);
                SetWritten(*s, m_committed, m_state != VideoJobState::Finished);
                m_outputs.push_back(s);
                return s;
            }

        private:
            bool Idle() const
            {
                // A Stop asked is settled only once what is in hand is written.
                if (m_wantStop) return m_state == VideoJobState::Stopped || m_state == VideoJobState::Finished || m_state == VideoJobState::Failed;
                return m_state == VideoJobState::Paused || m_state == VideoJobState::Stopped || m_state == VideoJobState::Finished ||
                       m_state == VideoJobState::Failed || (m_state == VideoJobState::Ready && !m_wantRun);
            }

            // With the lock held.
            bool Commit(int64_t frames)
            {
                Keys k{{"source", Utf8(m_info.spec.source)},
                       {"width", std::to_string(m_info.outWidth)},
                       {"height", std::to_string(m_info.outHeight)},
                       {"frames", std::to_string(frames)},
                       {"resumed", m_resumed ? "1" : "0"},
                       {"fragmented", m_resumed ? "1" : "0"}};
                if (!WriteKeys(m_info.partialPath, kOutputMagic, k))
                {
                    m_error = "The output could not be written.";
                    return false;
                }
                m_committed = frames;
                bool const growing = frames < m_source.frames;
                for (auto it = m_outputs.begin(); it != m_outputs.end();)
                {
                    if (auto s = it->lock())
                    {
                        SetWritten(*s, frames, growing);
                        ++it;
                    }
                    else it = m_outputs.erase(it);
                }
                return true;
            }

            // With the lock held: the output takes its final name, the job file goes.
            bool Finish()
            {
                DWORD const flags = MOVEFILE_WRITE_THROUGH | (m_info.spec.overwrite ? MOVEFILE_REPLACE_EXISTING : 0);
                if (!MoveFileExW(m_info.partialPath.c_str(), m_info.spec.output.c_str(), flags))
                {
                    m_error = "The finished output could not be given its name.";
                    return false;
                }
                DeleteFileW(m_info.jobFile.c_str());
                ListRemove(m_listFolder, m_info.jobFile);
                return true;
            }

            void Main()
            {
                std::unique_lock lock(m_mutex);
                for (;;)
                {
                    if (m_quit) return;
                    if (m_wantStop)
                    {
                        if (Commit(m_made)) m_state = VideoJobState::Stopped;
                        else m_state = VideoJobState::Failed;
                        m_lastFps = 0;
                        m_wake.notify_all();
                        return;
                    }
                    if (!m_wantRun)
                    {
                        if (m_state == VideoJobState::Running) m_state = VideoJobState::Paused;
                        m_wake.notify_all();
                        m_wake.wait(lock, [this] { return m_quit || m_wantStop || m_wantRun; });
                        continue;
                    }
                    if (m_state != VideoJobState::Running)
                    {
                        m_state = VideoJobState::Running;
                        m_sessionStart = Now();
                        m_sessionFrames = m_made;
                        m_wake.notify_all();
                    }
                    // One frame.
                    lock.unlock();
                    std::this_thread::sleep_for(std::chrono::duration<double>(1.0 / std::max(0.1, m_source.speed)));
                    lock.lock();
                    if (m_quit) return;
                    ++m_made;
                    double const elapsed = Now() - m_sessionStart;
                    if (elapsed > 0) m_lastFps = double(m_made - m_sessionFrames) / elapsed;
                    bool ok = true;
                    if (m_made % m_source.rate == 0 || m_made >= m_source.frames) ok = Commit(m_made);
                    if (ok && m_made >= m_source.frames) ok = Finish();
                    if (!ok)
                    {
                        m_state = VideoJobState::Failed;
                        m_wake.notify_all();
                        return;
                    }
                    if (m_made >= m_source.frames)
                    {
                        m_state = VideoJobState::Finished;
                        for (auto& w : m_outputs)
                            if (auto s = w.lock()) SetWritten(*s, m_made, false);
                        m_wake.notify_all();
                        return;
                    }
                }
            }

            VideoJobInfo m_info;
            FakeVideoSpec m_source;
            std::wstring m_listFolder;
            bool m_resumed = false;

            mutable std::mutex m_mutex;
            std::condition_variable m_wake;
            VideoJobState m_state = VideoJobState::Ready;
            bool m_wantRun = false, m_wantStop = false, m_quit = false;
            int64_t m_made = 0, m_committed = 0;
            double m_sessionStart = 0, m_lastFps = 0;
            int64_t m_sessionFrames = 0;
            std::string m_error;
            std::vector<std::weak_ptr<TestSourceBase>> m_outputs;
            std::thread m_thread; // last
        };

        // ---- the backend --------------------------------------------------------------------------------------

        class FakeBackend : public VideoBackend
        {
        public:
            explicit FakeBackend(std::wstring listFolder) : m_listFolder(std::move(listFolder)) {}

            bool NeedsModel() const override { return false; }
            EncoderSupport Encoders() override { return ProbeVideoEncoders(); }

            bool Probe(std::wstring const& path, VideoFacts& out, std::string& error) override
            {
                FakeVideoSpec v;
                if (!ReadFakeVideo(path, v))
                {
                    error = "Only test videos can be read in this build: the video reader is not connected yet.";
                    return false;
                }
                out = FactsOf(path, v);
                return true;
            }

            bool PlanSize(VideoFacts const& source, VideoMode mode, int32_t& width, int32_t& height, std::string* = nullptr) override
            {
                return Plan(source, mode, width, height);
            }

            // The test encoder takes any size.
            VideoSizeCheck CheckSize(VideoFacts const&, VideoMode, ResolvedVideo const& encode) override
            {
                VideoSizeCheck c;
                c.encode = encode;
                return c;
            }

            bool PrepareStill(VideoFacts const&, VideoMode, int32_t, std::wstring const&, uint8_t const*, int32_t, int32_t, size_t, VideoStillPlan&,
                              std::string&) override
            {
                return false;
            }

            double EstimatedFramesPerSecond(VideoFacts const& source, int32_t, int32_t, std::string const&) override
            {
                FakeVideoSpec v;
                return ReadFakeVideo(source.path, v) ? v.speed : 0;
            }

            std::shared_ptr<FrameSource> OpenSource(std::wstring const& path, std::string& error) override
            {
                FakeVideoSpec v;
                if (!ReadFakeVideo(path, v))
                {
                    error = "Not a test video.";
                    return nullptr;
                }
                if (!v.beforeFolder.empty())
                {
                    auto s = std::make_shared<ImageSequenceSource>();
                    std::wstring e;
                    if (!s->Open(v.beforeFolder, v.rate, 1, e))
                    {
                        error = Utf8(e);
                        return nullptr;
                    }
                    return s;
                }
                return std::make_shared<NumberedSource>(v.width, v.height, v.frames, v.rate, 1, false);
            }

            std::shared_ptr<FrameSource> OpenFinished(std::wstring const& path, int64_t, std::string& error) override
            {
                Keys k;
                FakeVideoSpec v;
                if (!ReadKeys(path, kOutputMagic, k) || !ReadFakeVideo(Wide(Str(k, "source")), v))
                {
                    error = "Not the output of a test video.";
                    return nullptr;
                }
                auto s = MakeOutputSource(v, int32_t(Int(k, "width")), int32_t(Int(k, "height")));
                if (s) SetWritten(*s, Int(k, "frames"), false);
                return s;
            }

            std::shared_ptr<FrameSource> OpenUnfinished(VideoJobInfo const& job, std::string& error) override
            {
                FakeVideoSpec v;
                if (!ReadFakeVideo(job.spec.source, v))
                {
                    error = "The source of the job is not there.";
                    return nullptr;
                }
                auto s = MakeOutputSource(v, job.outWidth, job.outHeight);
                if (s) SetWritten(*s, job.framesDone, true);
                return s;
            }

            std::unique_ptr<VideoJob> Create(VideoJobSpec const& spec, std::string& error, VideoJobProblem* = nullptr) override
            {
                FakeVideoSpec v;
                if (!ReadFakeVideo(spec.source, v))
                {
                    error = "Not a test video.";
                    return nullptr;
                }
                if (!spec.overwrite && Exists(spec.output))
                {
                    error = "The output file exists already.";
                    return nullptr;
                }
                VideoJobInfo info;
                info.jobFile = VideoJobFileFor(spec.output);
                if (Exists(info.jobFile))
                {
                    error = "An unfinished job is making this file already.";
                    return nullptr;
                }
                info.spec = spec;
                info.partialPath = VideoPartialPathFor(spec.output);
                info.source = FactsOf(spec.source, v);
                if (!Plan(info.source, spec.mode, info.outWidth, info.outHeight))
                {
                    error = "This mode cannot make the video.";
                    return nullptr;
                }
                if (!WriteKeys(info.jobFile, kJobMagic, JobKeys(info)))
                {
                    error = "The job file could not be written.";
                    return nullptr;
                }
                Keys out{{"source", Utf8(spec.source)},
                         {"width", std::to_string(info.outWidth)},
                         {"height", std::to_string(info.outHeight)},
                         {"frames", "0"},
                         {"resumed", "0"},
                         {"fragmented", "0"}};
                if (!WriteKeys(info.partialPath, kOutputMagic, out))
                {
                    DeleteFileW(info.jobFile.c_str());
                    error = "The output could not be written.";
                    return nullptr;
                }
                ListAdd(m_listFolder, info.jobFile);
                return std::make_unique<FakeJob>(std::move(info), std::move(v), m_listFolder, false);
            }

            std::unique_ptr<VideoJob> Resume(std::wstring const& jobFile, std::string& error, VideoJobProblem* = nullptr) override
            {
                VideoJobInfo info;
                FakeVideoSpec v;
                if (!ReadJob(jobFile, info, v, error)) return nullptr;
                bool const resumed = info.framesDone > 0 || info.resumedBefore;
                return std::make_unique<FakeJob>(std::move(info), std::move(v), m_listFolder, resumed);
            }

            bool Inspect(std::wstring const& jobFile, VideoJobInfo& out, std::string& error) override
            {
                FakeVideoSpec v;
                return ReadJob(jobFile, out, v, error);
            }

            std::vector<std::wstring> ListUnfinished() override
            {
                std::wstring const path = ListPath(m_listFolder);
                if (path.empty()) return {};
                std::lock_guard lock(ListMutex());
                auto entries = ReadList(path);
                auto const kept = std::remove_if(entries.begin(), entries.end(), [](std::wstring const& e) { return !Exists(e); });
                if (kept != entries.end())
                {
                    entries.erase(kept, entries.end());
                    WriteList(path, entries);
                }
                return entries;
            }

            bool Discard(std::wstring const& jobFile, bool deleteOutput, std::string& error) override
            {
                VideoJobInfo info;
                FakeVideoSpec v;
                std::string ignored;
                bool const known = ReadJob(jobFile, info, v, ignored) || !info.partialPath.empty();
                if (!DeleteFileW(jobFile.c_str()) && Exists(jobFile))
                {
                    error = "The job file could not be deleted.";
                    return false;
                }
                if (deleteOutput && known) DeleteFileW(info.partialPath.c_str());
                ListRemove(m_listFolder, jobFile);
                return true;
            }

            bool RewriteAsStandardMp4(std::wstring const& path, std::function<bool(double)> const& progress, std::string& error) override
            {
                Keys k;
                if (!ReadKeys(path, kOutputMagic, k))
                {
                    error = "Not the output of a test video.";
                    return false;
                }
                if (progress && !progress(0.0)) return false;
                k["fragmented"] = "0";
                std::wstring const copy = path + L".rewrite.mp4";
                if (!WriteKeys(copy, kOutputMagic, k))
                {
                    error = "The copy could not be written.";
                    return false;
                }
                if (progress && !progress(0.5))
                {
                    DeleteFileW(copy.c_str());
                    return false;
                }
                if (!MoveFileExW(copy.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
                {
                    DeleteFileW(copy.c_str());
                    error = "The copy could not replace the file.";
                    return false;
                }
                if (progress) progress(1.0);
                return true;
            }

        private:
            std::wstring m_listFolder;
        };
    }

    bool WriteFakeVideo(std::wstring const& path, FakeVideoSpec const& v)
    {
        Keys k{{"width", std::to_string(v.width)},
               {"height", std::to_string(v.height)},
               {"rate", std::to_string(v.rate)},
               {"frames", std::to_string(v.frames)},
               {"speed", std::to_string(v.speed)},
               {"audio", v.audio ? "1" : "0"},
               {"mp4_cannot_hold_audio", v.mp4CannotHoldAudio ? "1" : "0"}};
        if (!v.beforeFolder.empty()) k["before"] = Utf8(v.beforeFolder);
        if (!v.afterFolder.empty()) k["after"] = Utf8(v.afterFolder);
        return WriteKeys(path, kVideoMagic, k);
    }

    bool ReadFakeVideo(std::wstring const& path, FakeVideoSpec& v)
    {
        Keys k;
        if (!ReadKeys(path, kVideoMagic, k)) return false;
        v = {};
        v.width = int32_t(Int(k, "width", 640));
        v.height = int32_t(Int(k, "height", 360));
        v.rate = int32_t(std::clamp<int64_t>(Int(k, "rate", 25), 1, 240));
        v.frames = std::max<int64_t>(1, Int(k, "frames", 250));
        v.speed = std::max(0.1, Real(k, "speed", 50));
        v.audio = Int(k, "audio", 1) != 0;
        v.mp4CannotHoldAudio = Int(k, "mp4_cannot_hold_audio") != 0;
        v.beforeFolder = Wide(Str(k, "before"));
        v.afterFolder = Wide(Str(k, "after"));
        return v.width > 0 && v.height > 0;
    }

    std::unique_ptr<VideoBackend> MakeFakeVideoBackend(std::wstring const& listFolder) { return std::make_unique<FakeBackend>(listFolder); }
}
