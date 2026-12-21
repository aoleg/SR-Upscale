// The engine functions the video module's frame function (src/video/F0Processor.cpp) calls by name, forwarded to the
// table the application filled from srupengine.dll (EngineApi.h): the application does not link the engine's import
// library. This file and F0Processor.cpp are compiled with SRUP_STATIC, so that srup.h declares plain functions.
#include "EngineBridge.h"

#include <atomic>

namespace
{
    std::atomic<srup_app::EngineApi const*> g_api{nullptr};

    srup_app::EngineApi const& Api() { return *g_api.load(); }
}

namespace srup_app
{
    void SetEngineBridge(EngineApi const& api) { g_api.store(&api); }
    bool EngineBridgeReady() { return g_api.load() != nullptr; }
}

extern "C"
{
    void srup_blend_options_init(srup_blend_options* o) { Api().srup_blend_options_init(o); }
    srup_status srup_engine_get_file_info(const srup_engine* e, srup_file_info* transformer, srup_file_info* vae)
    {
        return Api().srup_engine_get_file_info(e, transformer, vae);
    }
    srup_status srup_engine_get_vae_precision(const srup_engine* e, srup_vae_precision* out) { return Api().srup_engine_get_vae_precision(e, out); }
    const char* srup_vae_precision_name(srup_vae_precision p) { return Api().srup_vae_precision_name(p); }
    srup_status srup_engine_run(srup_engine* e, srup_job* job, const srup_run_options* o, srup_cancel* cancel)
    {
        return Api().srup_engine_run(e, job, o, cancel);
    }
    void srup_file_info_init(srup_file_info* info) { Api().srup_file_info_init(info); }
    srup_status srup_get_timesteps(const wchar_t* path, int32_t list, float* out, int32_t capacity, int32_t* count)
    {
        return Api().srup_get_timesteps(path, list, out, capacity, count);
    }
    void srup_image_destroy(srup_image* img) { Api().srup_image_destroy(img); }
    srup_status srup_image_from_pixels(int32_t width, int32_t height, srup_pixel_format format, const void* pixels, size_t stride,
                                       srup_image** out)
    {
        return Api().srup_image_from_pixels(width, height, format, pixels, stride, out);
    }
    srup_status srup_job_blend(const srup_job* job, const srup_blend_options* o, srup_cancel* cancel) { return Api().srup_job_blend(job, o, cancel); }
    srup_status srup_job_create(const srup_image* image, const srup_job_settings* settings, srup_job** out)
    {
        return Api().srup_job_create(image, settings, out);
    }
    srup_status srup_job_destroy(srup_job* job) { return Api().srup_job_destroy(job); }
    srup_status srup_job_get_grid(const srup_job* job, srup_grid* out) { return Api().srup_job_get_grid(job, out); }
    void srup_job_settings_init(srup_job_settings* s) { Api().srup_job_settings_init(s); }
    int32_t srup_job_tiles_done(const srup_job* job) { return Api().srup_job_tiles_done(job); }
    const char* srup_last_error_message(void) { return Api().srup_last_error_message(); }
    void srup_run_options_init(srup_run_options* o) { Api().srup_run_options_init(o); }
    const char* srup_status_name(srup_status s) { return Api().srup_status_name(s); }
}
