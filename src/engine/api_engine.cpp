// C interface: images, jobs, the engine (load, run, unload) and its memory figures.
#include <windows.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <new>

#include <cuda_runtime.h>

#include "api_internal.h"
#include "api_memory.h"
#include "api_objects.h"
#include "device.h"
#include "dit.h"
#include "dit_kernels.h"
#include "hash.h"
#include "image_io.h"
#include "int8_attention.h"
#include "job.h"
#include "model_info.h"
#include "upscaler.h"
#include "vae.h"
#include "w8a8.h"


struct srup_engine {
    int device = 0;
    std::unique_ptr<srup::Upscaler> up;
    srup_file_info tinfo{}, vinfo{};
    std::string tname, vname;
    int int8 = 0;  // resolved: 0 BF16 file, 1 fused, 2 dequant
    std::atomic<bool> busy{false};
    std::atomic<unsigned long> busy_thread{0};  // the thread of the running call (for destroy from a callback)
    std::atomic<int> abort{0};                  // set by srup_engine_destroy: stops the running call (Eject)
    bool lost = false;
    bool ran = false;  // a run has computed a tile (the first run loads further kernels)
    size_t weights = 0;
    // per-tile device buffers, allocated by the first run
    srup::DeviceBuffer d_tile, d_mode, d_lq, d_pred, d_corr, d_out;
    std::vector<float> h_tile;
};

namespace srup {

namespace {

std::mutex g_engine_mutex;
srup_engine* g_engine = nullptr;  // at most one engine per process

// Releasing a partly loaded model frees hundreds of device buffers (up to about 55 ms for the INT8 transformer),
// which would hold up the return of a cancelled or failed load. It is done on a thread of its own instead; the next
// srup_engine_load and srup_device_release wait for that thread first (guarded by g_engine_mutex).
HANDLE g_release_thread = nullptr;

struct ReleaseJob {
    std::unique_ptr<Upscaler> up;
    int device;
    HMODULE module;  // keeps this module loaded while the thread runs
};

DWORD WINAPI release_thread(void* p) {
    ReleaseJob* r = static_cast<ReleaseJob*>(p);
    if (cudaSetDevice(r->device) == cudaSuccess) r->up.reset();
    else r->up.reset();
    cudaGetLastError();
    HMODULE m = r->module;
    delete r;
    if (m) FreeLibraryAndExitThread(m, 0);
    return 0;
}

// With a cancel flag the wait is in 10 ms slices and a cancel returns at once (SRUP_CANCELLED); the release thread
// keeps running and the next wait picks it up.
void wait_for_release(CancelFlag cancel = nullptr) {
    if (!g_release_thread) return;
    while (WaitForSingleObject(g_release_thread, cancel ? 10 : INFINITE) == WAIT_TIMEOUT) check_cancel(cancel);
    CloseHandle(g_release_thread);
    g_release_thread = nullptr;
}

void release_in_background(std::unique_ptr<Upscaler> up, int device) {
    if (!up) return;
    wait_for_release();
    HMODULE self = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&release_thread),
                           &self)) {
        auto* r = new ReleaseJob{std::move(up), device, self};
        g_release_thread = CreateThread(nullptr, 256 * 1024, release_thread, r, 0, nullptr);
        if (g_release_thread) return;
        up = std::move(r->up);
        delete r;
        FreeLibrary(self);
    }
    up.reset();  // no thread: release here
}

constexpr size_t kTileElems = static_cast<size_t>(3) * kTileOut * kTileOut;
constexpr size_t kLatElems = static_cast<size_t>(16) * (kTileOut / 8) * (kTileOut / 8);

// Marks an object busy for one call; SRUP_E_BUSY if it already is.
class BusyFlag {
public:
    BusyFlag(std::atomic<bool>& f, const char* what) : f_(f) {
        bool expected = false;
        if (!f.compare_exchange_strong(expected, true))
            throw ApiError(SRUP_E_BUSY, std::string(what) + " is in use by another call");
    }
    ~BusyFlag() { f_.store(false); }
    BusyFlag(const BusyFlag&) = delete;
    BusyFlag& operator=(const BusyFlag&) = delete;

private:
    std::atomic<bool>& f_;
};

class UserCount {
public:
    explicit UserCount(std::atomic<int>& n) : n_(n) { n_.fetch_add(1); }
    ~UserCount() { n_.fetch_sub(1); }
    UserCount(const UserCount&) = delete;
    UserCount& operator=(const UserCount&) = delete;

private:
    std::atomic<int>& n_;
};

std::string file_name_utf8(const wchar_t* path) {
    return utf8_from_wide(std::filesystem::path(path).filename().wstring());
}

srup_job_settings default_settings() {
    srup_job_settings s{};
    s.size = sizeof s;
    s.scale = 2;
    s.creativity = 4;
    s.timestep = 0.0f;
    s.overlap = 0.25;
    s.attention = SRUP_ATTENTION_DEFAULT;
    s.exact_input = 0;
    s.seed = 0;
    return s;
}

// With the system's commit nearly used up (memory committed but not used, by this or other programs, counts
// against it), the NVIDIA driver's CUDA library can crash instead of returning an error (seen at about 200-300 MiB
// of commit left); the engine refuses before calling CUDA.
void require_system_commit() {
    constexpr uint64_t kMinCommit = uint64_t{1} << 30;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms) && ms.ullAvailPageFile < kMinCommit)
        throw ApiError(SRUP_E_HOST_OUT_OF_MEMORY,
                       "the system's memory commit limit is nearly reached: " +
                           std::to_string(ms.ullAvailPageFile >> 20) + " MiB of commit left of " +
                           std::to_string(ms.ullTotalPageFile >> 20) + " MiB (at least 1024 MiB are needed)");
}

void select_device(int dev) {
    const cudaError_t e = cudaSetDevice(dev);
    if (e == cudaErrorMemoryAllocation) {
        // Creating the CUDA context failed for memory. With the GPU's memory free, what ran out is the system's commit
        // limit (memory committed but not used, by this or other programs, counts against it).
        cudaGetLastError();
        const uint64_t need = runtime_device_bytes(false) + device_margin_bytes();
        long long slack = 0;
        const bool known = dedicated_slack(&slack);
        if (known && slack > static_cast<long long>(need))
            throw ApiError(SRUP_E_HOST_OUT_OF_MEMORY,
                           "cannot create the CUDA context: out of memory while " + std::to_string(slack >> 20) +
                               " MiB of GPU memory are free; the system's memory commit limit is probably reached");
        const uint64_t free_b = known && slack > 0 ? static_cast<uint64_t>(slack) : 0;
        throw DeviceOutOfMemory("cannot create the CUDA context: not enough free GPU memory: needs " +
                                    std::to_string(need >> 20) + " MiB, " + std::to_string(free_b >> 20) + " MiB free",
                                need, free_b);
    }
    if (e != cudaSuccess) {
        cudaGetLastError();
        throw ApiError(SRUP_E_NO_DEVICE, std::string("cannot use CUDA device ") + std::to_string(dev) + ": " +
                                             cudaGetErrorString(e));
    }
}

AttentionKind resolve_attention(srup_attention a, std::string* name) {
    switch (a) {
        case SRUP_ATTENTION_DEFAULT:
#ifdef SRUP_HAVE_FLASH2
            *name = "flash2";
            return AttentionKind::Flash2;
#else
            *name = "mea";
            return AttentionKind::Mea;
#endif
        case SRUP_ATTENTION_FLASH2:
#ifdef SRUP_HAVE_FLASH2
            *name = "flash2";
            return AttentionKind::Flash2;
#else
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "this build has no FlashAttention-2");
#endif
        case SRUP_ATTENTION_MEA: *name = "mea"; return AttentionKind::Mea;
        case SRUP_ATTENTION_INT8:
            if (!have_int8_attention()) throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "this build has no INT8 attention");
            *name = "int8";
            return AttentionKind::Int8;
        case SRUP_ATTENTION_NAIVE: *name = "naive"; return AttentionKind::Naive;
    }
    throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown attention kernel");
}

void validate_settings(const srup_job_settings& s) {
    if (s.scale != 1 && s.scale != 2 && s.scale != 4) throw ApiError(SRUP_E_INVALID_ARGUMENT, "scale must be 1, 2 or 4");
    if (s.timestep <= 0.0f && (s.creativity < 0 || s.creativity > 8))
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "creativity must be 0..8");
    if (!(s.overlap >= 0.0 && s.overlap < 1.0)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "overlap must lie in [0, 1)");
    if (s.attention < SRUP_ATTENTION_DEFAULT || s.attention > SRUP_ATTENTION_NAIVE)
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown attention kernel");
    if (!(s.timestep >= 0.0f)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "timestep must be 0 or positive");
}

// Runs one tile through bicubic, encode, predict and decode; returns its BF16 pixels.
std::unique_ptr<uint16_t[]> compute_tile(srup_engine& e, const Job& job, int idx, float t, srup_tile_result& res,
                                         CancelFlag cancel) {
    const Grid& g = job.grid();
    const int r = idx / g.cols(), c = idx % g.cols();
    cudaStream_t s = nullptr;
    Stopwatch sw;
    bicubic_tile(job.padded().data(), g.Hp, g.Wp, g.tops[r], g.lefts[c], g.lq, kTileOut, e.h_tile.data());
    SRUP_CUDA(cudaMemcpyAsync(e.d_tile.get(), e.h_tile.data(), kTileElems * 4, cudaMemcpyHostToDevice, s));
    SRUP_CUDA(cudaStreamSynchronize(s));
    res.bicubic_ms = 1e3 * sw.seconds();
    check_cancel(cancel);
    sw.reset();
    e.up->vae()->encode(e.d_tile.as<float>(), kTileOut, kTileOut, e.d_mode.as<bf16>(), e.d_lq.as<float>(), s);
    SRUP_CUDA(cudaStreamSynchronize(s));
    res.encode_ms = 1e3 * sw.seconds();
    check_cancel(cancel);
    sw.reset();
    e.up->transformer()->predict(e.d_lq.as<float>(), t, e.d_pred.as<float>(), s);
    dit_correct(e.d_lq.as<float>(), e.d_pred.as<float>(), t, e.d_corr.as<float>(), kLatElems, s);
    SRUP_CUDA(cudaStreamSynchronize(s));
    res.predict_ms = 1e3 * sw.seconds();
    check_cancel(cancel);
    sw.reset();
    e.up->vae()->decode(e.d_corr.as<float>(), kTileOut / 8, kTileOut / 8, nullptr, s, e.d_out.as<bf16>());
    auto out = std::make_unique<uint16_t[]>(kTileElems);
    SRUP_CUDA(cudaMemcpyAsync(out.get(), e.d_out.get(), kTileElems * 2, cudaMemcpyDeviceToHost, s));
    SRUP_CUDA(cudaStreamSynchronize(s));
    res.decode_ms = 1e3 * sw.seconds();
    return out;
}

}  // namespace

}  // namespace srup

using namespace srup;

extern "C" {

/* ---- images ---- */

srup_status srup_image_load(const wchar_t* path, srup_image** out) {
    return api_guard([&] {
        if (!path || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "path or out is null");
        *out = nullptr;
        std::vector<uint8_t> bytes;
        try {
            bytes = read_file_bytes(path);
        } catch (const FileError& fe) {
            const bool nf = fe.code() == ERROR_FILE_NOT_FOUND || fe.code() == ERROR_PATH_NOT_FOUND;
            throw ApiError(nf ? SRUP_E_NOT_FOUND : SRUP_E_IO, fe.what());
        }
        auto img = std::make_unique<srup_image>();
        {
            Sha256 h;
            h.update(bytes.data(), bytes.size());
            img->sha256 = h.hex();
        }
        img->meta = extract_metadata(bytes.data(), bytes.size());
        try {
            img->img = load_image_srgb_memory(bytes.data(), bytes.size(), file_name_utf8(path));
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& ex) {
            throw ApiError(SRUP_E_IMAGE_DECODE, ex.what());
        }
        *out = img.release();
        return SRUP_OK;
    });
}

srup_status srup_image_from_pixels(int32_t width, int32_t height, srup_pixel_format format, const void* pixels,
                                   size_t stride, srup_image** out) {
    return api_guard([&] {
        if (!pixels || !out || width < 1 || height < 1) throw ApiError(SRUP_E_INVALID_ARGUMENT, "bad image arguments");
        const int bpp = format == SRUP_FORMAT_RGB8 ? 3 : format == SRUP_FORMAT_BGRA8 ? 4 : 0;
        if (!bpp) throw ApiError(SRUP_E_INVALID_ARGUMENT, "format must be RGB8 or BGRA8");
        if (stride < static_cast<size_t>(width) * bpp) throw ApiError(SRUP_E_INVALID_ARGUMENT, "stride too small");
        auto img = std::make_unique<srup_image>();
        img->img.width = width, img->img.height = height;
        img->img.rgb.resize(static_cast<size_t>(3) * width * height);
        for (int y = 0; y < height; ++y) {
            const uint8_t* src = static_cast<const uint8_t*>(pixels) + static_cast<size_t>(y) * stride;
            uint8_t* dst = img->img.rgb.data() + static_cast<size_t>(y) * width * 3;
            for (int x = 0; x < width; ++x) {
                if (bpp == 3) {
                    dst[3 * x] = src[3 * x], dst[3 * x + 1] = src[3 * x + 1], dst[3 * x + 2] = src[3 * x + 2];
                } else {
                    dst[3 * x] = src[4 * x + 2], dst[3 * x + 1] = src[4 * x + 1], dst[3 * x + 2] = src[4 * x];
                }
            }
        }
        *out = img.release();
        return SRUP_OK;
    });
}

int32_t srup_image_width(const srup_image* img) { return img ? img->img.width : 0; }
int32_t srup_image_height(const srup_image* img) { return img ? img->img.height : 0; }
const uint8_t* srup_image_rgb8(const srup_image* img) { return img ? img->img.rgb.data() : nullptr; }
const char* srup_image_sha256(const srup_image* img) { return img ? img->sha256.c_str() : ""; }
int32_t srup_image_note_count(const srup_image* img) { return img ? static_cast<int32_t>(img->img.notes.size()) : 0; }
const char* srup_image_note(const srup_image* img, int32_t i) {
    if (!img || i < 0 || i >= static_cast<int32_t>(img->img.notes.size())) return "";
    return img->img.notes[i].c_str();
}
void srup_image_destroy(srup_image* img) { delete img; }

/* ---- jobs ---- */

void srup_job_settings_init(srup_job_settings* s) {
    if (s) *s = default_settings();
}

srup_status srup_job_create(const srup_image* image, const srup_job_settings* settings, srup_job** out) {
    return api_guard([&] {
        if (!image || !size_ok(settings) || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "image, settings or out is null");
        *out = nullptr;
        const srup_job_settings s = read_struct(settings, default_settings());
        validate_settings(s);
        auto j = std::make_unique<srup_job>();
        j->job = std::make_unique<Job>(image->img.rgb.data(), image->img.width, image->img.height, s);
        *out = j.release();
        return SRUP_OK;
    });
}

srup_status srup_job_destroy(srup_job* job) {
    return api_guard([&] {
        if (!job) return SRUP_OK;
        if (job->job->running.load() || job->job->users.load() > 0)
            throw ApiError(SRUP_E_BUSY, "the job is in use by another call");
        delete job;
        return SRUP_OK;
    });
}

srup_status srup_job_get_grid(const srup_job* job, srup_grid* out) {
    return api_guard([&] {
        if (!job || !size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job or out is null");
        const Grid& g = job->job->grid();
        srup_grid r{};
        r.size = sizeof r;
        r.width = g.W, r.height = g.H, r.scale = g.scale, r.overlap = g.overlap;
        r.tile = kTileOut, r.input_tile = g.lq, r.stride = g.stride;
        r.padded_width = g.Wp, r.padded_height = g.Hp, r.output_width = g.outW, r.output_height = g.outH;
        r.rows = g.rows(), r.cols = g.cols(), r.tile_count = g.count();
        write_struct(out, r);
        return SRUP_OK;
    });
}

srup_status srup_job_get_settings(const srup_job* job, srup_job_settings* out) {
    return api_guard([&] {
        if (!job || !size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job or out is null");
        write_struct(out, job->job->settings());
        return SRUP_OK;
    });
}

int32_t srup_job_tile_done(const srup_job* job, int32_t index) { return job && job->job->has(index) ? 1 : 0; }
int32_t srup_job_tiles_done(const srup_job* job) { return job ? job->job->done() : 0; }

srup_status srup_job_tile_pixels(const srup_job* job, int32_t index, srup_pixel_format format, void* pixels,
                                 size_t stride) {
    return api_guard([&] {
        if (!job) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job is null");
        UserCount u(job->job->users);
        job->job->tile_pixels(index, format, pixels, stride);
        return SRUP_OK;
    });
}

void srup_blend_options_init(srup_blend_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
    o->mode = SRUP_BLEND_FINAL;
    o->layer = SRUP_LAYER_MODEL;
    o->format = SRUP_FORMAT_RGB8;
}

srup_status srup_job_blend(const srup_job* job, const srup_blend_options* o, srup_cancel* cancel) {
    return api_guard([&] {
        if (!job || !size_ok(o)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job or options is null");
        srup_blend_options d;
        srup_blend_options_init(&d);
        const srup_blend_options opt = read_struct(o, d);
        UserCount u(job->job->users);
        job->job->blend(opt, cancel ? &cancel->flag : nullptr);
        return SRUP_OK;
    });
}

/* ---- engine ---- */

void srup_engine_options_init(srup_engine_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
    o->int8 = SRUP_INT8_DEFAULT;
}

srup_status srup_engine_load(const srup_engine_options* opt, srup_cancel* cancel, srup_engine** out) {
    return api_guard([&] {
        if (!size_ok(opt) || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "options or out is null");
        *out = nullptr;
        srup_engine_options d;
        srup_engine_options_init(&d);
        const srup_engine_options o = read_struct(opt, d);
        if (!o.transformer_path || !o.vae_path) throw ApiError(SRUP_E_INVALID_ARGUMENT, "transformer or VAE path is null");
        std::unique_lock lk(g_engine_mutex);
        if (g_engine) throw ApiError(SRUP_E_BUSY, "an engine is already loaded in this process; destroy it first");
        CancelFlag cf = cancel ? &cancel->flag : nullptr;
        wait_for_release(cf);
        CancelScope cancel_scope(cf);
        if (o.progress) o.progress(o.progress_user, 0.0);

        auto e = std::make_unique<srup_engine>();
        e->device = o.device;
        srup_file_info_init(&e->tinfo);
        srup_file_info_init(&e->vinfo);
        for (auto [path, info, kind, what] :
             {std::tuple{o.transformer_path, &e->tinfo, SRUP_FILE_TRANSFORMER, "transformer"},
              std::tuple{o.vae_path, &e->vinfo, SRUP_FILE_VAE, "VAE"}}) {
            const srup_status st = srup_identify_file(path, info);
            if (st != SRUP_OK) throw ApiError(st, srup_last_error_message());
            if (info->kind != kind)
                throw ApiError(SRUP_E_UNSUPPORTED_FILE, file_name_utf8(path) + " is not a usable " + what +
                                                            (info->reason[0] ? std::string(": ") + info->reason : ""));
        }
        e->tname = file_name_utf8(o.transformer_path);
        e->vname = file_name_utf8(o.vae_path);
        check_cancel(cf);

        require_system_commit();
        int32_t n = 0;
        const srup_status dc = srup_device_count(&n);
        if (dc != SRUP_OK) throw ApiError(dc, srup_last_error_message());
        if (o.device < 0 || o.device >= n) throw ApiError(SRUP_E_NO_DEVICE, "no CUDA device " + std::to_string(o.device));
        srup_device_info di{};
        di.size = sizeof di;
        const srup_status ds = srup_device_get_info(o.device, &di);
        if (ds != SRUP_OK) throw ApiError(ds, srup_last_error_message());
        if (!di.supported)
            throw ApiError(SRUP_E_DEVICE_UNSUPPORTED, std::string(di.name) + " (compute capability " +
                                                          std::to_string(di.cc_major) + "." + std::to_string(di.cc_minor) +
                                                          ") is older than the minimum, 8.6 (RTX 30 series)");
        select_device(o.device);

        const bool int8_file = e->tinfo.precision == SRUP_PRECISION_INT8_CONVROT;
        Int8Path path = o.int8 == SRUP_INT8_DEQUANT ? Int8Path::Dequant : Int8Path::Fused;
        if (path == Int8Path::Fused && int8_file && !have_w8a8())
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "this build has no fused INT8 kernels; use SRUP_INT8_DEQUANT");
        // Dedicated memory first: refuse at once instead of loading weights the driver would put in system RAM.
        SRUP_CUDA(cudaFree(nullptr));  // the CUDA context, so that the free figure is the process's own
        {
            const bool fused = int8_file && path == Int8Path::Fused;
            const uint64_t weights =
                (fused || !int8_file ? e->tinfo.device_bytes : e->tinfo.device_bytes_dequant) + e->vinfo.device_bytes;
            require_dedicated(weights + load_extra_bytes(fused), device_margin_bytes());
        }
        SpillGuard spill_guard;
        const size_t before = mem_stats().current;
        LoadMonitor monitor;
        monitor.total = e->tinfo.file_bytes + e->vinfo.file_bytes;
        monitor.progress = o.progress;
        monitor.user = o.progress_user;
        struct MonitorScope {
            LoadMonitor* prev;
            explicit MonitorScope(LoadMonitor* m) : prev(current_load_monitor()) { current_load_monitor() = m; }
            ~MonitorScope() { current_load_monitor() = prev; }
        } monitor_scope(&monitor);
        try {
            e->up = std::make_unique<Upscaler>();
            try {
                e->up->open(std::filesystem::path(o.transformer_path), std::filesystem::path(o.vae_path), path);
            } catch (...) {
                release_in_background(std::move(e->up), o.device);
                throw;
            }
        } catch (const ApiError&) {
            throw;
        } catch (const Cancelled&) {
            throw;
        } catch (const DeviceOutOfMemory&) {
            throw;
        } catch (const CudaError&) {
            throw;
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& ex) {
            throw ApiError(SRUP_E_UNSUPPORTED_FILE, std::string("cannot load the model: ") + ex.what());
        }
        e->int8 = int8_file ? (e->up->transformer()->w8a8() ? 1 : 2) : 0;
        e->weights = mem_stats().current - before;
        reset_peak();
        if (o.progress) o.progress(o.progress_user, 1.0);
        g_engine = e.get();
        *out = e.release();
        return SRUP_OK;
    });
}

srup_status srup_engine_destroy(srup_engine* e) {
    return api_guard([&] {
        if (!e) return SRUP_OK;
        // Eject: a call running on the engine on another thread is cancelled first, and destroy waits until it
        // has returned (SRUP_CANCELLED to its caller, finished tiles kept in the job); then everything is freed.
        if (e->busy.load() && e->busy_thread.load() == GetCurrentThreadId())
            throw ApiError(SRUP_E_BUSY, "the engine cannot be destroyed from inside its own call (a callback)");
        e->abort.store(1);
        while (e->busy.load()) Sleep(1);
        std::unique_lock lk(g_engine_mutex);
        if (!e->lost) cudaSetDevice(e->device);
        delete e;
        cudaGetLastError();
        if (g_engine == e) g_engine = nullptr;
        return SRUP_OK;
    });
}

srup_status srup_device_release(int32_t device) {
    return api_guard([&] {
        std::unique_lock lk(g_engine_mutex);
        if (g_engine) throw ApiError(SRUP_E_BUSY, "an engine still exists; destroy it first");
        wait_for_release();
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || device < 0 || device >= n) {
            cudaGetLastError();
            throw ApiError(SRUP_E_NO_DEVICE, "no CUDA device " + std::to_string(device));
        }
        select_device(device);
        const cudaError_t r = cudaDeviceReset();
        cudaGetLastError();
        if (r != cudaSuccess) throw ApiError(SRUP_E_INTERNAL, std::string("cudaDeviceReset: ") + cudaGetErrorString(r));
        return SRUP_OK;
    });
}

srup_status srup_engine_trim(srup_engine* e) {
    return api_guard([&] {
        if (!e) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine is null");
        BusyFlag b(e->busy, "the engine");
        e->busy_thread.store(GetCurrentThreadId());
        if (e->lost) throw ApiError(SRUP_E_DEVICE_LOST, "the device was lost; destroy the engine and release the device");
        select_device(e->device);
        e->up->transformer()->release_scratch();
        e->up->vae()->release_scratch();
        e->d_tile.free(), e->d_mode.free(), e->d_lq.free(), e->d_pred.free(), e->d_corr.free(), e->d_out.free();
        return SRUP_OK;
    });
}

srup_status srup_engine_get_file_info(const srup_engine* e, srup_file_info* transformer, srup_file_info* vae) {
    return api_guard([&] {
        if (!e) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine is null");
        if (size_ok(transformer)) write_struct(transformer, e->tinfo);
        if (size_ok(vae)) write_struct(vae, e->vinfo);
        return SRUP_OK;
    });
}

srup_status srup_engine_get_memory(const srup_engine* e, srup_engine_memory* out) {
    return api_guard([&] {
        if (!e || !size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine or out is null");
        srup_engine_memory r{};
        r.size = sizeof r;
        r.held = mem_stats().current;
        r.weights = e->weights;
        r.scratch = r.held > r.weights ? r.held - r.weights : 0;
        r.peak = mem_stats().peak;
        if (!e->lost) {
            cudaSetDevice(e->device);
            size_t f = 0, t = 0;
            if (cudaMemGetInfo(&f, &t) == cudaSuccess) r.device_free = f, r.device_total = t;
            cudaGetLastError();
        }
        write_struct(out, r);
        return SRUP_OK;
    });
}

srup_status srup_engine_reset_peak(srup_engine* e) {
    return api_guard([&] {
        if (!e) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine is null");
        reset_peak();
        return SRUP_OK;
    });
}

void srup_run_options_init(srup_run_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
}

srup_status srup_engine_run(srup_engine* e, srup_job* job, const srup_run_options* opt, srup_cancel* cancel) {
    return api_guard([&] {
        if (!e || !job) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine or job is null");
        srup_run_options d;
        srup_run_options_init(&d);
        const srup_run_options o = read_struct(opt, d);
        BusyFlag eb(e->busy, "the engine");
        e->busy_thread.store(GetCurrentThreadId());
        if (e->abort.load()) throw Cancelled();  // the engine is being destroyed
        Job& J = *job->job;
        BusyFlag jb(J.running, "the job");
        if (e->lost) throw ApiError(SRUP_E_DEVICE_LOST, "the device was lost; destroy the engine and release the device");
        const CancelFlag cf(cancel ? &cancel->flag : nullptr, &e->abort);
        CancelScope cancel_scope(cf);
        const Grid& g = J.grid();
        const srup_job_settings& s = J.settings();
        if (o.tiles)
            for (int i = 0; i < o.tile_count; ++i)
                if (o.tiles[i] < 0 || o.tiles[i] >= g.count())
                    throw ApiError(SRUP_E_INVALID_ARGUMENT, "tile index " + std::to_string(o.tiles[i]) + " out of range");

        // settings against this model
        const uint32_t bit = s.scale == 1 ? SRUP_SCALE_X1 : s.scale == 2 ? SRUP_SCALE_X2 : SRUP_SCALE_X4;
        if (!(e->tinfo.scales & bit))
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "this transformer file does not support x" + std::to_string(s.scale));
        const float t = s.timestep > 0.0f ? s.timestep : creativity_timesteps(s.scale).at(s.creativity);
        try {
            e->up->transformer()->timestep_index(t);
        } catch (const std::exception& ex) {
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, ex.what());
        }
        std::string att_name;
        const AttentionKind att = resolve_attention(s.attention, &att_name);
        {
            std::lock_guard lk(J.binding_mutex);
            if (J.binding.bound && (J.binding.transformer_fp != e->tinfo.fingerprint ||
                                    J.binding.vae_fp != e->vinfo.fingerprint || J.binding.int8_path != e->int8))
                throw ApiError(SRUP_E_MISMATCH, "the job's tiles were computed with another model or INT8 path");
        }

        require_system_commit();
        select_device(e->device);
        SpillGuard spill_guard;
        {  // the scratch arena and tile buffers, unless already held: refuse at once instead of spilling
            const bool fused = e->int8 == 1;
            const uint64_t want = scratch_device_bytes(fused, s.attention) + (e->ran ? 0 : run_extra_bytes(fused));
            const uint64_t held = mem_stats().current - e->weights;
            if (want > held + 64 * (1ull << 20)) require_dedicated(want - held, device_margin_bytes());
        }
        try {
            e->up->transformer()->set_attention(att);
            e->up->vae()->set_exact_input(s.exact_input != 0);
            e->d_tile.ensure(kTileElems * 4);
            e->d_mode.ensure(kLatElems * 2);
            e->d_lq.ensure(kLatElems * 4);
            e->d_pred.ensure(kLatElems * 4);
            e->d_corr.ensure(kLatElems * 4);
            e->d_out.ensure(kTileElems * 2);
            e->h_tile.resize(kTileElems);

            size_t li = 0;
            for (;;) {
                check_cancel(cf);
                int idx;
                if (o.next_tile) {
                    if (J.done() == g.count()) break;
                    idx = o.next_tile(o.user, job);
                    if (idx < 0) break;
                    if (idx >= g.count())
                        throw ApiError(SRUP_E_INVALID_ARGUMENT, "next_tile returned " + std::to_string(idx));
                } else if (o.tiles) {
                    if (li >= static_cast<size_t>(std::max(o.tile_count, 0))) break;
                    idx = o.tiles[li++];
                } else {
                    if (li >= static_cast<size_t>(g.count())) break;
                    idx = static_cast<int>(li++);
                }
                if (J.has(idx)) continue;
                srup_tile_result res{};
                res.size = sizeof res;
                res.index = idx, res.row = idx / g.cols(), res.col = idx % g.cols();
                const Rect v = g.visible_rect(idx);
                res.visible = srup_rect{v.x, v.y, v.w, v.h};
                std::unique_ptr<uint16_t[]> px = compute_tile(*e, J, idx, t, res, cf);
                {
                    std::lock_guard lk(J.binding_mutex);
                    if (!J.binding.bound) {
                        ModelBinding& b = J.binding;
                        b.bound = true;
                        b.transformer_fp = e->tinfo.fingerprint, b.vae_fp = e->vinfo.fingerprint;
                        b.int8_path = e->int8;
                        b.transformer = e->tinfo, b.vae = e->vinfo;
                        b.transformer_name = e->tname, b.vae_name = e->vname;
                        b.timestep = t;
                        b.attention = att_name;
                    }
                }
                J.store(idx, std::move(px));
                e->ran = true;
                if (o.on_tile) o.on_tile(o.user, job, &res);
            }
        } catch (const CudaError& ce) {
            if (is_sticky_cuda_error(ce.code())) e->lost = true;
            throw;
        }
        return SRUP_OK;
    });
}

}  // extern "C"
