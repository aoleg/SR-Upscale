// C interface of the touch-up of a photo before its upscale (srup.h, "touch-up"; touch.h).
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

#include "api_internal.h"
#include "touch.h"

using namespace srup;

// The surroundings are made for one position of the sliders before Highlights and Shadows, and kept: a picture done in parts asks for
// the same each time, and so does moving these two.
struct srup_touch_measure {
    TouchMeasure measure;

    std::shared_ptr<const TouchSurroundings> surroundings(const TouchTones& t) const {
        std::lock_guard lk(m_);
        if (!last_ || t.auto_levels != of_.auto_levels || t.brightness != of_.brightness || t.contrast != of_.contrast) {
            last_ = std::make_shared<const TouchSurroundings>(touch_surroundings(measure, TouchCurve(measure, t)));
            of_ = t;
        }
        return last_;
    }

private:
    mutable std::mutex m_;
    mutable TouchTones of_;
    mutable std::shared_ptr<const TouchSurroundings> last_;
};

namespace {

[[noreturn]] void bad(const std::string& what) { throw ApiError(SRUP_E_INVALID_ARGUMENT, what); }
bool slider(float v) { return v >= -100.0f && v <= 100.0f; }  // (not one that is no number)

void check_picture(const float* rgb, int32_t width, int32_t height, const char* fn) {
    if (width < 0 || height < 0 || (width && height && !rgb)) bad(std::string(fn) + ": bad picture");
}

}  // namespace

extern "C" {

srup_status srup_touch_measure_create(const float* rgb, int32_t width, int32_t height, srup_touch_measure** out) {
    return api_guard([&] {
        if (out) *out = nullptr;
        if (!rgb || !out || width < 1 || height < 1) bad("srup_touch_measure_create: bad argument");
        auto m = std::make_unique<srup_touch_measure>();
        m->measure = touch_measure(rgb, width, height);
        *out = m.release();
        return SRUP_OK;
    });
}

srup_status srup_touch_measure_destroy(srup_touch_measure* m) {
    return api_guard([&] {
        delete m;
        return SRUP_OK;
    });
}

void srup_touch_tones_init(srup_touch_tones* t) {
    if (!t) return;
    std::memset(t, 0, sizeof *t);
    t->size = sizeof *t;
}

srup_status srup_touch_tones_apply(const srup_touch_measure* m, const srup_touch_tones* t, float* rgb, int32_t width, int32_t height) {
    return api_guard([&] {
        if (!m || !size_ok(t)) bad("srup_touch_tones_apply: bad argument");
        check_picture(rgb, width, height, "srup_touch_tones_apply");
        srup_touch_tones d;
        srup_touch_tones_init(&d);
        const srup_touch_tones o = read_struct(t, d);
        if (!slider(o.brightness) || !slider(o.contrast) || !slider(o.highlights) || !slider(o.shadows))
            bad("srup_touch_tones_apply: the sliders go from -100 to 100");
        const TouchRect r{o.x, o.y, width, height, o.full_width ? o.full_width : width, o.full_height ? o.full_height : height};
        if (r.x < 0 || r.y < 0 || static_cast<int64_t>(r.x) + width > r.full_w || static_cast<int64_t>(r.y) + height > r.full_h)
            bad("srup_touch_tones_apply: the rectangle is outside the picture");
        if (!width || !height) return SRUP_OK;
        const TouchTones tones{o.auto_levels != 0, o.brightness, o.contrast, o.highlights, o.shadows};
        const auto s = tones.local() ? m->surroundings(tones) : nullptr;
        touch_tones_apply(m->measure, tones, s.get(), rgb, r);
        return SRUP_OK;
    });
}

void srup_touch_colors_init(srup_touch_colors* c) {
    if (!c) return;
    std::memset(c, 0, sizeof *c);
    c->size = sizeof *c;
}

srup_status srup_touch_colors_apply(const srup_touch_colors* c, float* rgb, int32_t width, int32_t height) {
    return api_guard([&] {
        if (!size_ok(c)) bad("srup_touch_colors_apply: bad argument");
        check_picture(rgb, width, height, "srup_touch_colors_apply");
        srup_touch_colors d;
        srup_touch_colors_init(&d);
        const srup_touch_colors o = read_struct(c, d);
        if (!slider(o.warmth) || !slider(o.tint)) bad("srup_touch_colors_apply: warmth and tint go from -100 to 100");
        if (!slider(o.saturation) || !slider(o.vibrance)) bad("srup_touch_colors_apply: saturation and vibrance go from -100 to 100");
        if ((o.stride && o.stride < width) || (o.layer_stride && o.layer_stride < width))
            bad("srup_touch_colors_apply: a row is longer than the stride");
        touch_colors_apply({o.warmth, o.tint, o.color, o.light, o.stride, o.layer_stride, o.saturation, o.vibrance}, rgb, width, height);
        return SRUP_OK;
    });
}

}  // extern "C"
