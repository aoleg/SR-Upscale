#include "adapter_strokes.h"

#include <algorithm>
#include <cstring>

#include "adapter_pass.h"
#include "adapter_step.h"
#include "api_internal.h"

namespace srup {

std::vector<StrokeWish> stroke_wishes(const srup_stroke_wish* wishes, int count) {
    std::vector<StrokeWish> r;
    if (count < 1) return r;
    if (!size_ok(wishes)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_stroke_wish.size is not set");
    const auto* at = reinterpret_cast<const std::byte*>(wishes);
    for (int i = 0; i < count; ++i, at += wishes->size) {
        const auto* one = reinterpret_cast<const srup_stroke_wish*>(at);
        if (one->size != wishes->size) throw ApiError(SRUP_E_INVALID_ARGUMENT, "the wishes are not all of one size");
        srup_stroke_wish d;
        srup_stroke_wish_init(&d);
        const srup_stroke_wish w = read_struct(one, d);
        if (!w.shape) throw ApiError(SRUP_E_INVALID_ARGUMENT, "a wish has no shape");
        if (!(w.a >= -128 && w.a <= 128 && w.b >= -128 && w.b <= 128 && w.strength >= 0 && w.strength <= 1))
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "a* and b* of a wish go from -128 to 128, its strength from 0 to 1");
        r.push_back({w.a, w.b, w.strength, w.filled != 0, w.shape, w.kept, w.painted});
    }
    return r;
}

bool adapter_strokes(Transformer& tr, Vae& vae, const AdapterRecipe& r, const float* rgb, int width, int height, std::vector<StrokeWish> wishes,
                     float* plain, int32_t* plain_known, float* layer, const std::function<void()>& stepped) {
    int w = 0, h = 0;
    adapter_first_size(r, width, height, w, h);
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> seen(3 * n), light(n);
    adapter_pass_input(rgb, width, height, w, h, SeenAs::Mean, seen.data());
    lightness_of(seen.data(), w, h, light.data());
    const StrokeColors strokes(r.strokes, light.data(), w, h, std::move(wishes), [] { check_cancel(current_cancel()); });
    if (!strokes.any()) {
        std::fill_n(layer, 3 * n, 0.0f);
        return false;
    }
    AdapterStep step(tr, vae, static_cast<size_t>(adapter_padded(w)) * adapter_padded(h));
    std::vector<float> x;
    const auto answer = [&](float* ab) {  // to `seen`
        check_cancel(current_cancel());
        x.resize(3 * n);
        for (size_t i = 0; i < n; ++i)
            for (size_t c = 0; c < 3; ++c) x[c * n + i] = seen[i * 3 + c];
        step.run(x, w, h, r.first_t, nullptr);
        colors_of(x.data(), w, h, ab);
        stepped();
    };
    std::vector<float> none, made(2 * n), other;
    if (strokes.needs_plain() && !(plain_known && *plain_known)) {
        if (!plain) none.resize(2 * n), plain = none.data();
        answer(plain);
        if (plain_known) *plain_known = 1;
    }
    strokes.show(seen.data());
    answer(made.data());
    std::vector<bool> again;
    if (strokes.needs_plain()) again = strokes.unanswered(plain, made.data());
    if (!again.empty()) {
        strokes.show(seen.data(), &again);
        other.resize(2 * n);
        answer(other.data());
    }
    strokes.apply(plain, made.data(), again.empty() ? nullptr : other.data(), again.empty() ? nullptr : &again, layer);
    return true;
}

}  // namespace srup

extern "C" void srup_stroke_wish_init(srup_stroke_wish* w) {
    if (!w) return;
    std::memset(w, 0, sizeof *w);
    w->size = sizeof *w;
    w->strength = 1.0f;
}
