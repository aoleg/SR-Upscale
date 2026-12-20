#include "video_f0.h"

#include <chrono>
#include <cstdio>
#include <memory>

#include "model_info.h"
#include "safetensors.h"
#include "video/Modes.h"
#include "video/Resample.h"

using namespace srup_video;

namespace {

Status engine_error(srup_status s, const char* what) {
    std::string m = std::string(what) + ": " + srup_status_name(s);
    const char* detail = srup_last_error_message();
    if (detail && *detail) m += " (" + std::string(detail) + ")";
    Code c = s == SRUP_CANCELLED ? Code::Cancelled : s == SRUP_E_NOT_FOUND ? Code::NotFound : Code::Engine;
    return Status::Error(c, m);
}

struct RunPull {
    const std::atomic<bool>* cancel;
    int32_t next = 0, count = 0;
};

}  // namespace

F0Processor::~F0Processor() {
    if (engine_) srup_engine_destroy(engine_);
}

Status F0Processor::Load(const F0Options& o, srup_cancel* cancel) {
    opt_ = o;
    // The presets and the values baked into the transformer (only those run).
    table_.x1 = srup::creativity_timesteps(1);
    table_.x2 = srup::creativity_timesteps(2);
    table_.x4 = srup::creativity_timesteps(4);
    try {
        srup::SafeTensors st(o.transformer);
        table_.baked = srup::require_transformer(st).timesteps;
    } catch (const std::exception& e) {
        return Status::Error(Code::InvalidArgument, std::string("the transformer cannot be used: ") + e.what());
    }
    srup_engine_options eo;
    srup_engine_options_init(&eo);
    eo.transformer_path = o.transformer.c_str();
    eo.vae_path = o.vae.c_str();
    eo.device = o.device;
    eo.int8 = o.int8;
    srup_status s = srup_engine_load(&eo, cancel, &engine_);
    if (s != SRUP_OK) return engine_error(s, "loading the models");
    srup_file_info t, v;
    srup_file_info_init(&t);
    srup_file_info_init(&v);
    s = srup_engine_get_file_info(engine_, &t, &v);
    if (s != SRUP_OK) return engine_error(s, "file info");
    fingerprints_ = std::string("transformer ") + t.fingerprint + ", vae " + v.fingerprint;
    describe_ = std::string(t.precision == SRUP_PRECISION_BF16 ? "BF16" : "INT8 ConvRot") + " transformer, Creativity " +
                std::to_string(o.creativity) + ", GPU " + std::to_string(o.device);
    return Status::Success();
}

Status F0Processor::Begin(const SourceInfo&, const OutputPlan& plan, std::string& identity) {
    if (!engine_) return Status::Error(Code::InvalidArgument, "the models are not loaded");
    plan_ = plan;
    srup_job_settings_init(&js_);
    js_.overlap = opt_.overlap;
    js_.creativity = opt_.creativity;
    char what[160];
    if (plan.engineScale == 2 || plan.engineScale == 4) {
        js_.scale = plan.engineScale;
        std::snprintf(what, sizeof what, "scale %d, Creativity %d", js_.scale, js_.creativity);
    } else {
        js_.scale = 1;
        const float t = TimestepForRatio(plan.ratio, opt_.creativity, table_);
        js_.timestep = SnapToBaked(t, table_.baked);
        std::snprintf(what, sizeof what, "resample %dx%d, scale 1, timestep %.4f (ratio %.4f, Creativity %d, %.4f before snapping)",
                      plan.resampleWidth, plan.resampleHeight, js_.timestep, plan.ratio, js_.creativity, t);
    }
    char rest[96];
    std::snprintf(rest, sizeof rest, ", overlap %.3f, INT8 path %d, attention default", js_.overlap, int(opt_.int8));
    identity = "F0 (one picture job per frame): " + fingerprints_ + "; " + what + rest;
    describe_ += std::string("; ") + what;
    return Status::Success();
}

Status F0Processor::Process(const Frame& in, Frame& out, const std::atomic<bool>& cancel) {
    const auto t0 = std::chrono::steady_clock::now();
    const Frame* src = &in;
    Frame resampled;
    if (plan_.resample) {
        Status s = ResampleBicubic(in, plan_.resampleWidth, plan_.resampleHeight, resampled);
        if (!s) return s;
        src = &resampled;
    }
    srup_image* img = nullptr;
    srup_status s = srup_image_from_pixels(src->width, src->height, SRUP_FORMAT_RGB8, src->data[0],
                                           static_cast<size_t>(src->stride[0]), &img);
    if (s != SRUP_OK) return engine_error(s, "frame");
    srup_job* job = nullptr;
    s = srup_job_create(img, &js_, &job);
    srup_image_destroy(img);
    if (s != SRUP_OK) return engine_error(s, "job");
    std::unique_ptr<srup_job, srup_status (*)(srup_job*)> job_owner(job, srup_job_destroy);
    srup_grid g{};
    g.size = sizeof g;
    s = srup_job_get_grid(job, &g);
    if (s != SRUP_OK) return engine_error(s, "grid");

    // Tiles in grid order, pulled one at a time so that a stop ends the frame after the tile in progress.
    RunPull pull{&cancel, 0, g.tile_count};
    srup_run_options ro;
    srup_run_options_init(&ro);
    ro.user = &pull;
    ro.next_tile = [](void* user, srup_job*) -> int32_t {
        auto* p = static_cast<RunPull*>(user);
        if (p->cancel->load() || p->next >= p->count) return -1;
        return p->next++;
    };
    s = srup_engine_run(engine_, job, &ro, nullptr);
    if (s != SRUP_OK) return engine_error(s, "run");
    if (cancel.load() && srup_job_tiles_done(job) < g.tile_count) return Status::Error(Code::Cancelled, "");

    Frame made;
    made.Allocate(g.output_width, g.output_height, PixelFormat::Rgb24);
    srup_blend_options bo;
    srup_blend_options_init(&bo);
    bo.mode = SRUP_BLEND_FINAL;
    bo.layer = SRUP_LAYER_MODEL;
    bo.format = SRUP_FORMAT_RGB8;
    bo.pixels = made.data[0];
    bo.stride = static_cast<size_t>(made.stride[0]);
    s = srup_job_blend(job, &bo, nullptr);
    if (s != SRUP_OK) return engine_error(s, "blend");
    if (made.width != plan_.width || made.height != plan_.height) {  // not expected: the plan gives the engine's size
        Frame fitted;
        Status r = ResampleBicubic(made, plan_.width, plan_.height, fitted);
        if (!r) return r;
        made = std::move(fitted);
    }
    made.color = in.color;
    out = std::move(made);
    last_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return Status::Success();
}
