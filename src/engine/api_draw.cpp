// C interface: a photo drawn anew before its upscale (srup.h, srup_engine_draw_photo). A job of scale 1 of the enlarged photo,
// so its tiles, their seams, the devices and the memory are those of every upscale.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "adapter_fields.h"
#include "api_internal.h"
#include "model_info.h"
#include "parallel.h"

using namespace srup;

namespace {

void ok(srup_status s) {
    if (s != SRUP_OK) throw ApiError(s, srup_last_error_message());
}

srup_adapter_info drawing(const srup_adapter_info* info) {
    if (!size_ok(info)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "info is null");
    srup_adapter_info d;
    srup_adapter_info_init(&d);
    d.kind = -1;
    const srup_adapter_info i = read_struct(info, d);
    if (i.kind != SRUP_ADAPTER_PAINT || !(i.numbers[1] > 0))
        throw ApiError(SRUP_E_MISMATCH, "the adapter \"" + std::string(i.id) + "\" does not draw photos anew");
    const float *n = i.numbers;
    if (i.first_long_side < 16 || !(n[4] >= 2) || !(n[5] >= 1 && n[5] <= 4) || !(n[6] >= 16) || !(n[7] >= n[6] && n[7] <= 1 << 14))
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "info is not from srup_adapter_identify");
    return i;
}

// A blurred print has no detail to lose above the largest size; a photo that is made black-and-white is never reduced.
void draw_size(const srup_adapter_info& i, int width, int height, int& w, int& h) {
    const double longest = std::max(width, height);
    double side = std::clamp(longest * i.numbers[5], double(i.numbers[6]), double(i.numbers[7]));
    if (i.numbers[3] > 0) side = std::max(side, longest);
    w = std::max(16, static_cast<int>(std::lround(width * side / longest)));
    h = std::max(16, static_cast<int>(std::lround(height * side / longest)));
}

// The faint marks of a print that is much more blurred than its pixels say would be drawn as rings and drops. Ordinary photos,
// blurred ones too, keep theirs: in them such marks are detail.
void clean_blurred(float* rgb, int width, int height) {
    constexpr int kSeen = 1024;
    constexpr double kFrom = 1.6, kFull = 2.2;  // the blur (sigma at that long side) where it begins, and where it is whole
    const double blur = edge_blur(rgb, width, height, kSeen);
    if (blur > kFrom) take_faint_marks(rgb, width, height, blur * std::max(width, height) / kSeen, std::min(1.0, (blur - kFrom) / (kFull - kFrom)));
}

struct Steps {
    srup_step_fn fn;
    void* user;
    int done, total;
};
void on_tile(void* user, srup_job*, const srup_tile_result*) {
    Steps& s = *static_cast<Steps*>(user);
    ++s.done;
    if (s.fn) s.fn(s.user, s.done, s.total);
}

struct Close {
    void operator()(srup_image* i) const { srup_image_destroy(i); }
    void operator()(srup_job* j) const { srup_job_destroy(j); }
};

}  // namespace

extern "C" {

srup_status srup_draw_size(const srup_adapter_info* info, int32_t width, int32_t height, int32_t* draw_width, int32_t* draw_height) {
    return api_guard([&] {
        const srup_adapter_info i = drawing(info);
        if (width < 1 || height < 1 || !draw_width || !draw_height) throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_draw_size: bad argument");
        draw_size(i, width, height, *draw_width, *draw_height);
        return SRUP_OK;
    });
}

srup_status srup_engine_draw_photo(srup_engine* e, const srup_adapter_info* info, float* rgb, int32_t width, int32_t height,
                                   int32_t creativity, srup_step_fn on_step, void* user, srup_cancel* cancel) {
    return api_guard([&] {
        const srup_adapter_info i = drawing(info);
        if (!e || !rgb || width < 1 || height < 1 || creativity < 0 || creativity > 8)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_engine_draw_photo: bad argument");
        int w = 0, h = 0;
        draw_size(i, width, height, w, h);
        std::vector<uint8_t> px;
        {
            std::vector<float> photo(rgb, rgb + static_cast<size_t>(width) * height * 3);
            clean_blurred(photo.data(), width, height);
            resize_photo(photo.data(), width, height, w, h, px);
        }

        srup_job_settings s;
        srup_job_settings_init(&s);
        s.scale = 1;
        s.timestep = creativity_timesteps(4).at(creativity);
        std::memcpy(s.upscale_adapter, i.id, sizeof s.upscale_adapter);
        std::unique_ptr<srup_image, Close> image;
        std::unique_ptr<srup_job, Close> job;
        {
            srup_image* p = nullptr;
            ok(srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, px.data(), static_cast<size_t>(w) * 3, &p));
            image.reset(p);
            srup_job* j = nullptr;
            ok(srup_job_create(image.get(), &s, &j));
            job.reset(j);
        }
        image.reset();
        srup_grid grid{};
        grid.size = sizeof grid;
        ok(srup_job_get_grid(job.get(), &grid));

        Steps steps{on_step, user, 0, grid.tile_count};
        srup_run_options run;
        srup_run_options_init(&run);
        run.on_tile = on_tile, run.user = &steps;
        const srup_status st = srup_engine_run(e, job.get(), &run, cancel);
        if (st != SRUP_OK) return st;  // the message is the run's

        const size_t row = static_cast<size_t>(w) * 3;
        std::vector<float> drawn(row * h), before(row * h);
        srup_blend_options b;
        srup_blend_options_init(&b);
        b.format = SRUP_FORMAT_RGB_F32, b.pixels = drawn.data(), b.stride = row * sizeof(float);
        ok(srup_job_blend(job.get(), &b, cancel));
        job.reset();
        for (size_t k = 0; k < before.size(); ++k) before[k] = px[k] / 255.0f;
        hold_light(before.data(), i.numbers[4] * std::max(w, h) / i.first_long_side, drawn.data(), w, h);
        resize_photo(drawn.data(), w, h, width, height, px);
        for (size_t k = 0; k < px.size(); ++k) rgb[k] = px[k] / 255.0f;
        return SRUP_OK;
    });
}

}  // extern "C"
