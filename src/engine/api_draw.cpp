// C interface: a photo drawn anew before its upscale (srup.h, srup_engine_draw_photo). A job of scale 1 of the enlarged photo,
// so its tiles, their seams, the devices and the memory are those of every upscale.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "adapter_fields.h"
#include "area_plan.h"
#include "api_internal.h"
#include "film_grain.h"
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

// The second drawing of a blurred print: the photo's own size, within the first one's bounds, or half of the largest for one that
// is much blurred (1).
void second_size(const srup_adapter_info& i, int width, int height, double blurred, int& w, int& h) {
    const double longest = std::max(width, height), most = i.numbers[7] * (1 - 0.5 * blurred);
    const double side = std::clamp(longest, std::min(double(i.numbers[6]), most), most);
    w = std::max(16, static_cast<int>(std::lround(width * side / longest)));
    h = std::max(16, static_cast<int>(std::lround(height * side / longest)));
}

int tiles(int w, int h) {
    int n = 0;
    for (const AreaStrip& s : plan_area(w, h, kAreaMinOverlap).strips) n += s.count;
    return n;
}

// The dust of a print that is much more blurred than its pixels say would be drawn, as specks, rings and drops. Ordinary photos
// keep theirs: in them it cannot be told from detail. Returns how much of a blurred print it is, 0..1.
double clean_blurred(float* rgb, int width, int height) {
    constexpr int kSeen = 1024;
    constexpr double kFrom = 1.6, kFull = 2.2;  // the blur (sigma at that long side) where it begins, and where it is whole
    const double blur = edge_blur(rgb, width, height, kSeen), share = std::clamp((blur - kFrom) / (kFull - kFrom), 0.0, 1.0);
    if (share > 0) take_specks(rgb, width, height, blur * std::max(width, height) / kSeen, share);
    return share;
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

// Draws the picture (8 bits, w x h) anew in tiles, freely as `timestep` says; its broad light stays that of `light`.
srup_status draw_once(srup_engine* e, const srup_adapter_info& i, const std::vector<uint8_t>& px, const std::vector<uint8_t>& light, int w, int h,
                      float timestep, Steps& steps, srup_cancel* cancel, std::vector<float>& drawn) {
    srup_job_settings s;
    srup_job_settings_init(&s);
    s.scale = 1;
    s.timestep = timestep;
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
    srup_run_options run;
    srup_run_options_init(&run);
    run.on_tile = on_tile, run.user = &steps;
    const srup_status st = srup_engine_run(e, job.get(), &run, cancel);
    if (st != SRUP_OK) return st;  // the message is the run's

    const size_t row = static_cast<size_t>(w) * 3;
    drawn.resize(row * h);
    srup_blend_options b;
    srup_blend_options_init(&b);
    b.format = SRUP_FORMAT_RGB_F32, b.pixels = drawn.data(), b.stride = row * sizeof(float);
    ok(srup_job_blend(job.get(), &b, cancel));
    std::vector<float> before(row * h);
    for (size_t k = 0; k < before.size(); ++k) before[k] = light[k] / 255.0f;
    hold_light(before.data(), i.numbers[4] * std::max(w, h) / i.first_long_side, drawn.data(), w, h);
    return SRUP_OK;
}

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
        std::vector<float> photo(rgb, rgb + static_cast<size_t>(width) * height * 3), drawn;
        const double blurred = clean_blurred(photo.data(), width, height);
        std::vector<uint8_t> px, light;
        resize_photo(photo.data(), width, height, w, h, px);
        const auto times = creativity_timesteps(4);
        Steps steps{on_step, user, 0, tiles(w, h)};
        if (i.numbers[3] > 0 && blurred == 0) {  // a black-and-white photo keeps its own drawing as far as Creativity says
            const srup_status st = draw_once(e, i, px, px, w, h, times.at(creativity), steps, cancel, drawn);
            if (st != SRUP_OK) return st;
        } else {
            // A blurred print. Large and as freely as the model can, whatever Creativity is: drawn with less, the blurred shapes stay
            // and the new ones lie over them, and what is left of the dust becomes rings. Then about as large as the photo is, where
            // cloth, land and skin become one picture; what is small is sharp by then and stays. The more blurred the print, the
            // smaller.
            int w2 = 0, h2 = 0;
            second_size(i, width, height, blurred, w2, h2);
            steps.total += tiles(w2, h2);
            srup_status st = draw_once(e, i, px, px, w, h, times.at(8), steps, cancel, drawn);
            if (st != SRUP_OK) return st;
            resize_photo(drawn.data(), w, h, w2, h2, px);
            resize_photo(photo.data(), width, height, w2, h2, light);
            w = w2, h = h2;
            st = draw_once(e, i, px, light, w, h, times.at(std::min(8, creativity + 4)), steps, cancel, drawn);
            if (st != SRUP_OK) return st;
            // The model draws skin, cloth and land with more contrast than any photo has, at every Creativity.
            std::vector<float> before(light.size());
            for (size_t k = 0; k < before.size(); ++k) before[k] = light[k] / 255.0f;
            calm_detail(before.data(), 0.45 + 0.55 * creativity / 8, i.numbers[3] > 0 ? blurred : 1.0, drawn.data(), w, h);
        }
        resize_photo(drawn.data(), w, h, width, height, px);
        for (size_t k = 0; k < px.size(); ++k) rgb[k] = px[k] / 255.0f;
        return SRUP_OK;
    });
}

srup_status srup_make_grain(const float* photo, const float* drawn, int32_t width, int32_t height, int8_t* grain) {
    return api_guard([&] {
        if (!photo || !drawn || !grain || width < 1 || height < 1) throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_make_grain: bad argument");
        film_grain(photo, drawn, width, height, grain);
        return SRUP_OK;
    });
}

void srup_grain_options_init(srup_grain_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
}

srup_status srup_grain_apply(const int8_t* grain, int32_t grain_w, int32_t grain_h, const srup_grain_options* o, float* rgb, int32_t width,
                             int32_t height) {
    return api_guard([&] {
        srup_grain_options d;
        srup_grain_options_init(&d);
        if (!size_ok(o)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_grain_apply: options are null");
        const srup_grain_options g = read_struct(o, d);
        const FieldRect r{g.x, g.y, width, height, g.full_width ? g.full_width : width, g.full_height ? g.full_height : height};
        if (!grain || grain_w < 1 || grain_h < 1 || width < 0 || height < 0 || (width && height && !rgb) || !(g.amount >= 0 && g.amount <= 2) || r.x < 0 ||
            r.y < 0 || static_cast<int64_t>(r.x) + width > r.full_w || static_cast<int64_t>(r.y) + height > r.full_h)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_grain_apply: bad argument");
        lay_grain(grain, grain_w, grain_h, g.amount, rgb, r);
        return SRUP_OK;
    });
}

}  // extern "C"
