#include "touch_move.h"

#include <emmintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "cielab.h"

namespace srup {

namespace {

// The tables of the curve are even in the root of the light: there every curve is smooth down to black. The way back begins past white, for with
// Highlights below 0 even that has become darker.
constexpr int kSteps = 1024, kBackSteps = 1664;
constexpr int kAroundSteps = 256;  // from L* 0 to 100

constexpr float kHighlights = 1.3f, kShadows = 1.5f;             // as touch_tones_apply has them, ...
constexpr float kFloor = 0.0005f, kMost = 8.0f, kDark = 0.0044f;  // ... and how far colors follow the light

float lightness(float y) { return 116.0f * lab_f(y) - 16.0f; }
float light_of(float l) { return lab_finv((l + 16.0f) / 116.0f); }
float fade(float x, float width) {
    const float u = std::clamp(x / width, 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
}

template <typename F>
std::vector<TouchPosition::Step> table(int steps, F&& at) {  // at(i, v, w)
    std::vector<TouchPosition::Step> t(static_cast<size_t>(steps) + 1);
    for (int i = 0; i <= steps; ++i) at(i, t[i].v, t[i].w);
    for (int i = 0; i < steps; ++i) t[i].dv = t[i + 1].v - t[i].v, t[i].dw = t[i + 1].w - t[i].w;
    t[steps].dv = t[steps].dw = 0;
    return t;
}

}  // namespace

TouchPosition::TouchPosition(const TouchMeasure& m, const TouchSliders& s, std::shared_ptr<const TouchSurroundings> around)
    : tones_(s.tones), curve_(m, s.tones), around_(s.tones.local() ? std::move(around) : nullptr), w_(m.w), h_(m.h) {
    const TouchCurve& curve = curve_;
    curved_ = !curve.same();
    if (curved_ || around_) there_ = table(kSteps, [&](int i, float& light, float& l) {
        const float root = static_cast<float>(i) / kSteps;
        l = curve(lightness(root * root));
        light = curved_ ? light_of(l) : root * root;
    });
    if (curved_)  // Brightness above 0 leaves black straight up: no table follows that
        for (int i = 0; i < kSteps; ++i) {
            const float root = (i + 0.5f) / kSteps, l = curve(lightness(root * root)), between = there_[i].v + 0.5f * there_[i].dv;
            if (std::fabs(l - lightness(between)) < 0.1f && std::fabs(l - there_[i].w - 0.5f * there_[i].dw) < 0.1f) continue;
            if (steep_to_ == 0) steep_from_ = static_cast<float>(i);
            steep_to_ = static_cast<float>(i + 1);
        }
    if (curved_) {
        // Back along the curve, whatever it is: it rises. And how much farther apart two pixels are there than here.
        constexpr int kFine = 4096;
        std::vector<float> l(kFine + 1);
        for (int i = 0; i <= kFine; ++i) l[i] = curve(100.0f * i / kFine);
        int k = 0;
        std::vector<float> root(kBackSteps + 1);
        for (int i = 0; i <= kBackSteps; ++i) {
            const float r = static_cast<float>(i) / kSteps, want = lightness(r * r);
            while (k < kFine && l[k + 1] < want) ++k;
            const float share = k == kFine ? 0.0f : std::clamp((want - l[k]) / std::max(l[k + 1] - l[k], 1e-6f), 0.0f, 1.0f);
            root[i] = std::sqrt(std::max(light_of(100.0f * (k + share) / kFine), 0.0f));
        }
        back_ = table(kBackSteps, [&](int i, float& light, float& apart) {
            const int a = std::max(i - 1, 0), b = std::min(i + 1, kBackSteps);
            light = root[i] * root[i];
            apart = (root[b] - root[a]) * kSteps / static_cast<float>(b - a);
            if (i < 32 && root[0] > 0.02f) apart = 1e3f;  // all below that is black now
        });
    }
    if (around_) gain_ = table(kAroundSteps, [&](int i, float& gain, float& none) {
        const float l = 100.0f * i / kAroundSteps;
        gain = std::exp2(kHighlights * tones_.highlights / 100.0f * fade(l - 50.0f, 40.0f) + kShadows * tones_.shadows / 100.0f * fade(60.0f - l, 50.0f));
        none = 0;
    });
    to_a_ = (3.0f * s.warmth + 20.0f * s.tint) / 100.0f, to_b_ = 20.0f * s.warmth / 100.0f;
    tinted_ = s.warmth != 0.0f || s.tint != 0.0f;
    chroma_ = TouchChroma(s.saturation, s.vibrance);
    scaled_ = !chroma_.same();
    if (scaled_) TouchGamut::get();  // here, not in the middle of a picture
    across_ = static_cast<double>(m.width) / m.cell, down_ = static_cast<double>(m.height) / m.cell;
}

// ---- four pixels at a time -----------------------------------------------------------------------------------------

namespace {

struct V {
    __m128 v;
    V() = default;
    V(__m128 x) : v(x) {}
    V(float x) : v(_mm_set1_ps(x)) {}
};
inline V operator+(V a, V b) { return _mm_add_ps(a.v, b.v); }
inline V operator-(V a, V b) { return _mm_sub_ps(a.v, b.v); }
inline V operator*(V a, V b) { return _mm_mul_ps(a.v, b.v); }
inline V operator/(V a, V b) { return _mm_div_ps(a.v, b.v); }
inline V operator&(V a, V b) { return _mm_and_ps(a.v, b.v); }  // of what the comparisons give: all bits of a pixel or none
inline V operator>(V a, V b) { return _mm_cmpgt_ps(a.v, b.v); }
inline V operator<(V a, V b) { return _mm_cmplt_ps(a.v, b.v); }
inline V operator==(V a, V b) { return _mm_cmpeq_ps(a.v, b.v); }
inline V least(V a, V b) { return _mm_min_ps(a.v, b.v); }
inline V most(V a, V b) { return _mm_max_ps(a.v, b.v); }
inline V root(V a) { return _mm_sqrt_ps(a.v); }
inline V size(V a) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), a.v); }
inline V pick(V where, V a, V b) { return _mm_or_ps(_mm_and_ps(where.v, a.v), _mm_andnot_ps(where.v, b.v)); }
inline bool any(V where) { return _mm_movemask_ps(where.v) != 0; }

struct Rgb {
    V r, g, b;
    V light() const { return 0.212671f * r + 0.715160f * g + 0.072169f * b; }
    V top() const { return most(most(r, g), b); }
    V gray() const { return (r == g) & (g == b); }
};
inline V operator*(float a, V b) { return V(a) * b; }
inline Rgb mix(Rgb const& a, Rgb const& b, V share) { return {a.r + (b.r - a.r) * share, a.g + (b.g - a.g) * share, a.b + (b.b - a.b) * share}; }
// All channels as far from `to` as they were from `from`, times `by`.
inline Rgb spread(Rgb const& c, V from, V by, V to) { return {to + (c.r - from) * by, to + (c.g - from) * by, to + (c.b - from) * by}; }

inline Rgb load(const float* p) {
    const __m128 a = _mm_loadu_ps(p), b = _mm_loadu_ps(p + 4), c = _mm_loadu_ps(p + 8);  // r g b r, g b r g, b r g b
    const __m128 x = _mm_shuffle_ps(b, c, _MM_SHUFFLE(2, 1, 3, 2)), y = _mm_shuffle_ps(a, b, _MM_SHUFFLE(1, 0, 2, 1));  // r g r g, g b g b
    return {_mm_shuffle_ps(a, x, _MM_SHUFFLE(2, 0, 3, 0)), _mm_shuffle_ps(y, x, _MM_SHUFFLE(3, 1, 2, 0)), _mm_shuffle_ps(y, c, _MM_SHUFFLE(3, 0, 3, 1))};
}
inline void store(const Rgb& c, float* p) {
    const __m128 x = _mm_unpacklo_ps(c.r.v, c.g.v), y = _mm_unpackhi_ps(c.r.v, c.g.v);  // r0 g0 r1 g1, r2 g2 r3 g3
    const __m128 z = _mm_shuffle_ps(c.b.v, x, _MM_SHUFFLE(3, 2, 1, 0));                 // b0 b1 r1 g1
    _mm_storeu_ps(p, _mm_shuffle_ps(x, z, _MM_SHUFFLE(2, 0, 1, 0)));                    // r0 g0 b0 r1
    _mm_storeu_ps(p + 4, _mm_shuffle_ps(_mm_shuffle_ps(z, z, _MM_SHUFFLE(1, 1, 3, 3)), y, _MM_SHUFFLE(1, 0, 2, 0)));  // g1 b1 r2 g2
    const __m128 w = _mm_shuffle_ps(c.b.v, y, _MM_SHUFFLE(3, 2, 3, 2));                 // b2 b3 r3 g3
    _mm_storeu_ps(p + 8, _mm_shuffle_ps(w, w, _MM_SHUFFLE(1, 3, 2, 0)));                // b2 r3 g3 b3
}

// 0 up to x = 0, 1 from x = 1 on, smooth between.
inline V fade(V x) {
    const V u = least(most(x, 0.0f), 1.0f);
    return u * u * (3.0f - (u + u));
}

struct Two {
    V v, w;
};
// The two values of a table at `at` steps, not below 0; past its end the last ones.
inline Two look(const std::vector<TouchPosition::Step>& t, V at) {
    at = least(at, static_cast<float>(t.size() - 1));
    const __m128i i = _mm_cvttps_epi32(at.v);
    const V part = at - V(_mm_cvtepi32_ps(i));
    alignas(16) int32_t k[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(k), i);
    __m128 a = _mm_loadu_ps(&t[k[0]].v), b = _mm_loadu_ps(&t[k[1]].v), c = _mm_loadu_ps(&t[k[2]].v), d = _mm_loadu_ps(&t[k[3]].v);
    _MM_TRANSPOSE4_PS(a, b, c, d);
    return {V(a) + V(b) * part, V(c) + V(d) * part};
}
inline V steps_of(V light) { return root(most(light, 0.0f)) * static_cast<float>(kSteps); }

}  // namespace

// The photo's light: that after the curve, and its L*.
struct TouchMove::There {
    const TouchPosition& of;
    Two operator()(V light) const {
        const V at = steps_of(light);
        Two t = look(of.there_, at);
        const V steep = (at > of.steep_from_) & (at < of.steep_to_);
        if (any(steep)) {
            alignas(16) float in[4], v[4], w[4], which[4];
            _mm_store_ps(in, light.v), _mm_store_ps(v, t.v.v), _mm_store_ps(w, t.w.v), _mm_store_ps(which, _mm_and_ps(steep.v, _mm_set1_ps(1.0f)));
            for (int k = 0; k < 4; ++k)
                if (which[k] != 0.0f) w[k] = of.curve_(srup::lightness(in[k])), v[k] = light_of(w[k]);
            t.v = _mm_load_ps(v), t.w = _mm_load_ps(w);
        }
        return t;
    }
};

namespace {

// The cube root of a number that is not very small: its bits by three, then Halley's step: right to 1 in 10000, far less than a byte.
inline V cube_root(V x) {
    const V bits = _mm_cvtepi32_ps(_mm_castps_si128(x.v));
    const V g = _mm_castsi128_ps(_mm_add_epi32(_mm_cvttps_epi32((bits * (1.0f / 3.0f)).v), _mm_set1_epi32(709921077)));
    const V cube = g * g * g;
    return g * (cube + x + x) / (cube + cube + x);
}
// CIELAB's f (cielab.h).
inline V f_of(V v) { return pick(v > 0.008856f, cube_root(most(v, 0.008f)), 7.787f * v + 16.0f / 116.0f); }
inline V light_of_f(V f) { return pick(f > 0.206893f, f * f * f, (f - 16.0f / 116.0f) * (1.0f / 7.787f)); }
inline V lightness(V light) { return 116.0f * f_of(light) - 16.0f; }

// A pixel as CIELAB has it.
struct Lab {
    V f, a, b;  // f of its light
    Lab() = default;
    Lab(const Rgb& c, V light) : f(f_of(light)) {
        a = 500.0f * (f_of((0.412453f / 0.95047f) * c.r + (0.357580f / 0.95047f) * c.g + (0.180423f / 0.95047f) * c.b) - f);
        b = 200.0f * (f - f_of((0.019334f / 1.08883f) * c.r + (0.119193f / 1.08883f) * c.g + (0.950227f / 1.08883f) * c.b));
    }
    Rgb rgb(V light) const {
        const V x = 0.95047f * light_of_f(f + a * (1.0f / 500.0f)), z = 1.08883f * light_of_f(f - b * (1.0f / 200.0f));
        const float* m = kLab.minv;
        const V neutral = (size(a) < 0.01f) & (size(b) < 0.01f);  // as touch_colors_apply: gray to the last bit
        return {pick(neutral, light, m[0] * x + m[1] * light + m[2] * z), pick(neutral, light, m[3] * x + m[4] * light + m[5] * z),
                pick(neutral, light, m[6] * x + m[7] * light + m[8] * z)};
    }
    // How far Warmth and Tint go at this lightness.
    V share() const {
        const V l = 116.0f * f - 16.0f;
        return fade(l * (1.0f / 20.0f)) * fade((100.0f - l) * (1.0f / 20.0f));
    }
};

// Saturation and Vibrance (touch_chroma.h) on four colors.
struct Chroma {
    const TouchChroma& s;
    V l, chroma, more, dark;  // dark: the share that nearly black colors get of what makes them stronger
    V ca, cb;                 // the hue
    V gray;                   // too little of a color to have one
    Chroma(const TouchChroma& sliders, const Lab& p) : s(sliders), l(116.0f * p.f - 16.0f), chroma(root(p.a * p.a + p.b * p.b)) {
        const V one = 1.0f / most(chroma, 1e-6f);
        ca = p.a * one, cb = p.b * one, gray = chroma < 0.01f;
        constexpr float kNone = 0.70710678f;
        more = s.more > 0.0f ? s.more * (1.0f - 0.5f * fade((ca * 0.57357644f + cb * 0.81915204f - kNone) * (1.0f / (1.0f - kNone)))) : V(0.0f);
        dark = fade(l * (1.0f / 12.0f));
    }
    // How many times stronger the sliders ask a color of this chroma to be, and by how much that falls as it gets stronger, both as logarithms.
    V asked(V c, V& falls) const {
        V k = s.gain, to = c * k;
        falls = 0.0f;
        if (s.more > 0.0f) {
            const V v = to * to * (1.0f / 900.0f) + 1.0f;
            k = k * (1.0f + more / v), falls = 2.0f * (v - 1.0f) * more / (v * (v + more));
        }
        if (s.less > 0.0f) {
            const V v = to * to * (1.0f / 1600.0f), left = 1.0f + (1.0f - s.less) * v;
            k = k * left / (1.0f + v), falls = 2.0f * s.less * v / ((1.0f + v) * left);
        }
        return k;
    }
    // The strongest that sRGB shows (TouchGamut::most).
    V end() const {
        const V j = least(most(l, 0.0f), 100.0f) * ((TouchGamut::kLights - 1) / 100.0f), u = cb / most(size(ca) + size(cb), 1e-6f);
        const V turn = pick(ca < 0.0f, 2.0f - u, pick(cb < 0.0f, 4.0f + u, u)) * static_cast<float>(TouchGamut::kHues / 4);
        const __m128i j0 = _mm_cvttps_epi32(least(j, TouchGamut::kLights - 2.0f).v), i0 = _mm_cvttps_epi32(least(turn, TouchGamut::kHues - 1.0f).v);
        const V v = j - V(_mm_cvtepi32_ps(j0)), w = turn - V(_mm_cvtepi32_ps(i0));
        alignas(16) int32_t row[4], column[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(row), j0), _mm_store_si128(reinterpret_cast<__m128i*>(column), i0);
        __m128 at[4];
        for (int k = 0; k < 4; ++k) {
            const float* p = TouchGamut::get().table() + static_cast<size_t>(row[k]) * (TouchGamut::kHues + 1) + column[k];
            at[k] = _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(p)), reinterpret_cast<const __m64*>(p + TouchGamut::kHues + 1));
        }
        _MM_TRANSPOSE4_PS(at[0], at[1], at[2], at[3]);
        const V up = V(at[0]) + w * (V(at[1]) - V(at[0])), down = V(at[2]) + w * (V(at[3]) - V(at[2]));
        return pick((l > 0.0f) & (l < 100.0f), up + v * (down - up), 0.0f);
    }
    // What a* and b* are to be multiplied by.
    V lay() const {
        V falls, k = asked(chroma, falls);
        const V up = k > 1.0f;
        if (any(up)) {
            const V held = 1.0f + dark * (k - 1.0f), x = least(chroma / most(end(), 1e-3f), 1.0f), cube = x * x * x;
            k = pick(up, 1.0f / cube_root(cube + (1.0f - cube) / (held * held * held)), k);
        }
        return pick(gray, std::min(s.gain, 1.0f), k);
    }
    // The same to take them away again; `apart`: how many times farther from each other two colors are then.
    V take(V& apart) const {
        constexpr float kLeast = 0.05f;  // of what is left at less than this nothing can be told
        V c = chroma, by = 1.0f;
        V cube = 1.0f;
        if (s.gain * (1.0f + s.more) > 1.0f) {
            const V x = least(chroma / most(end(), 1e-3f), 1.0f);
            cube = x * x * x;
        }
        for (int step = 0; step < 2; ++step) {  // Newton's, on the logarithms
            V falls;
            const V k = most(asked(c, falls), kLeast), up = k > 1.0f;
            const V held = 1.0f + dark * (k - 1.0f), own = held * held * held * (1.0f - cube), all = own + cube;
            const V to = chroma * pick(up, 1.0f / cube_root(all), 1.0f / k);
            const V rest = 1.0f - falls * pick(up, own / all * dark * k / held, 1.0f);
            apart = pick(up, 1.0f + (held * held * held - 1.0f) * cube / all, 1.0f) / rest;
            c = most(c + (to - c) / rest, 0.25f * c);
        }
        by = pick(gray, 1.0f / std::clamp(s.gain, kLeast, 1.0f), c / most(chroma, 1e-6f));
        apart = apart * by;
        return by;
    }
};

}  // namespace

TouchMove::TouchMove(const TouchPosition* was, const TouchPosition* now, bool laid) : was_(was), now_(now), laid_(laid) {
    const auto tones = [](const TouchPosition* p) { return p ? p->tones_ : TouchTones(); };
    const TouchTones a = tones(was), b = tones(now);
    tones_ = a.auto_levels != b.auto_levels || a.brightness != b.brightness || a.contrast != b.contrast || a.highlights != b.highlights || a.shadows != b.shadows;
    // Warmth and Tint come after Saturation and Vibrance, and these after the tones: what stays before all that is another need not be touched.
    pale_ = was && was->scaled_, strong_ = now && now->scaled_;
    if (!tones_ && pale_ && strong_ && was->chroma_.gain == now->chroma_.gain && was->chroma_.more == now->chroma_.more && was->chroma_.less == now->chroma_.less)
        pale_ = strong_ = false;
    scales_ = pale_ || strong_;
    undo_ = was && was->tinted_, lay_ = now && now->tinted_;
    if (!tones_ && !scales_ && undo_ && lay_ && was->to_a_ == now->to_a_ && was->to_b_ == now->to_b_) undo_ = lay_ = false;
}

// `around`: at these pixels, for the position before and for the one now, the two numbers that make a pixel's surroundings; nullptr: no Highlights
// and Shadows there.
void TouchMove::four(float* px, const float* plain, const float* const around[4]) const {
    Rgb c = load(px);
    V y = c.light();

    // Saturation and Vibrance come before Warmth and Tint: they are taken away after these, and laid on before them.
    const bool off = undo_ || pale_, on = strong_ || lay_;
    V faint = 0.0f;  // where they have left too little of a color to tell what it was
    const auto uncolor = [&](Lab& p) {
        if (undo_) {
            const V share = p.share();
            p.a = p.a - share * was_->to_a_, p.b = p.b - share * was_->to_b_;
        }
        if (!pale_) return;
        V apart, by = Chroma(was_->chroma_, p).take(apart);
        if (plain) faint = fade((apart - 2.0f) * (1.0f / 3.0f));
        else by = least(by, 4.0f);
        p.a = p.a * by, p.b = p.b * by;
    };
    const auto color = [&](Lab& p) {
        if (strong_) {
            const V by = Chroma(now_->chroma_, p).lay();
            p.a = p.a * by, p.b = p.b * by;
        }
        if (!lay_) return;
        const V share = p.share();
        p.a = p.a + share * now_->to_a_, p.b = p.b + share * now_->to_b_;
    };

    const bool curved = was_ && was_->curved_, local = around[0] != nullptr;
    // What of a pixel cannot be told any more: at white, in one channel or in all, how far past it the position before has gone; and at 0 how far
    // colors that were laid on have pushed a channel below that.
    V lost = 0.0f;
    if (plain && (curved || local || undo_)) {
        lost = fade((c.top() - 0.93f) * (1.0f / 0.07f));
        if (undo_ || laid_) lost = most(lost, fade(1.0f - least(least(c.r, c.g), c.b) * (1.0f / 0.0009f)));
    }

    Lab lab{};
    if (laid_ || off || !tones_) {
        lab = Lab(c, y);
        if (off) uncolor(lab);
        if (!tones_ && !any(most(lost, faint) > 0.0f)) {
            if (on) color(lab);
            store(lab.rgb(y), px);
            return;
        }
        if (!laid_ && off) c = lab.rgb(y);
    }
    Rgb seen{};  // the picture without any sliders
    V seen_y = 0.0f;
    if (plain) seen = load(plain), seen_y = seen.light();

    // Back to the photo's light.
    V before = y, apart = 1.0f;
    if (local) {
        const V a = _mm_loadu_ps(around[0]), b = _mm_loadu_ps(around[1]);
        const auto gain = [&](V l) { return look(was_->gain_, least(most(a * l + b, 0.0f), 100.0f) * (kAroundSteps / 100.0f)).v; };
        V by;
        if (plain) by = gain(There{*was_}(seen_y).w);
        else {
            by = 1.0f;
            for (int k = 0; k < 4; ++k) by = 0.5f * (by + gain(lightness(y / by)));
        }
        before = before / by, apart = root(1.0f / by);
    }
    if (curved) {
        const Two back = look(was_->back_, steps_of(before));
        before = back.v, apart = apart * back.w;
    }
    if (plain) lost = most(lost, fade((apart - 2.0f) * (1.0f / 3.0f)));  // where one step of a byte was several
    // And forward from there.
    const bool some = plain && any(lost > 0.0f), paler = plain && any(faint > 0.0f);
    if (some && laid_) before = before + lost * (seen_y - before);
    const auto forward = [&](V light) {
        if (!now_ || !(now_->curved_ || around[2])) return light;
        const Two there = There{*now_}(light);
        if (!around[2]) return there.v;
        const V l = plain ? There{*now_}(seen_y).w : there.w;
        const V place = least(most(V(_mm_loadu_ps(around[2])) * l + V(_mm_loadu_ps(around[3])), 0.0f), 100.0f);
        return there.v * look(now_->gain_, place * (kAroundSteps / 100.0f)).v;
    };

    if (laid_) {
        const V after = forward(before);
        if (some || paler) {
            const Lab s(seen, seen_y);
            const V share = most(lost, faint);
            lab.a = lab.a + share * (s.a - lab.a), lab.b = lab.b + share * (s.b - lab.b);
        }
        lab.f = f_of(after);
        if (on) color(lab);
        store(lab.rgb(after), px);
        return;
    }

    // Colors follow the light, but not without a limit where it is nearly black: see touch_tones_apply.
    const auto limit = [](V top) { return kMost * least(most(top * (1.0f / kDark), 1.0f), 4.0f); };
    V back = (most(y, 0.0f) + kFloor) / (most(before, 0.0f) + kFloor);  // how much stronger the position before had made the colors
    if (any(back > kMost)) {
        // The limit goes by the strongest channel of the photo, which has the light `before` and (top - y) / back more.
        const V k = kMost / kDark, half = 0.5f * k * before;
        back = least(back, least(most(half + root(half * half + k * most(c.top() - y, 0.0f)), kMost), 4.0f * kMost));
    }
    V flat = c.gray();
    if (some || paler) {
        c = spread(c, y, 1.0f / back, before);
        if (paler) c = mix(c, spread(seen, seen_y, least((most(before, 0.0f) + kFloor) / (most(seen_y, 0.0f) + kFloor), 4.0f), before), faint);
        if (some) c = mix(c, seen, lost);
        y = before = c.light();
        back = 1.0f;
        flat = c.gray();
    }
    const V after = forward(before);
    V by = (most(after, 0.0f) + kFloor) / (most(before, 0.0f) + kFloor);
    if (any(by > kMost)) by = least(by, limit(before + (c.top() - y) / back));
    c = spread(c, y, by / back, after);
    c = {pick(flat, after, c.r), pick(flat, after, c.g), pick(flat, after, c.b)};
    if (on) {
        Lab p(c, after);
        color(p);
        c = p.rgb(after);
    }
    store(c, px);
}

// The two numbers of the surroundings along the rows of a picture: linear between the middles of the cells, beyond the outer ones as there.
struct TouchMove::Around {
    const TouchPosition* of = nullptr;  // nullptr: none
    int w = 0, first = 0, last = 0;     // the columns of cells that count
    std::vector<int> column;
    std::vector<float> part, line, a, b;

    Around(const TouchPosition* p, const TouchArea& at, int width) : w(width) {
        if (!p || !p->around_) return;
        of = p;
        const size_t n = static_cast<size_t>(w) + 3;  // whole fours
        column.resize(n), part.resize(n), a.resize(n), b.resize(n);
        for (int x = 0; x < w; ++x) place((at.x + (x + 0.5) * at.w / w) * p->across_ - 0.5, p->w_, column[x], part[x]);
        first = column[0], last = std::min(column[w - 1] + 1, p->w_ - 1);
        line.resize(2 * (static_cast<size_t>(last - first) + 2));
    }
    static void place(double at, int cells, int& i, float& part) {
        const double held = std::clamp(at, 0.0, cells - 1.0);
        i = static_cast<int>(held), part = static_cast<float>(held - i);
    }
    void row(double y) {
        if (!of) return;
        int j;
        float t;
        place(y * of->down_ - 0.5, of->h_, j, t);
        const size_t up = static_cast<size_t>(j) * of->w_, down = static_cast<size_t>(std::min(j + 1, of->h_ - 1)) * of->w_;
        const float *sa = of->around_->a.data(), *sb = of->around_->b.data();
        for (int i = first; i <= last; ++i) {
            float* to = &line[2 * static_cast<size_t>(i - first)];
            to[0] = sa[up + i] + t * (sa[down + i] - sa[up + i]);
            to[1] = sb[up + i] + t * (sb[down + i] - sb[up + i]);
        }
        const size_t end = 2 * static_cast<size_t>(last - first);
        line[end + 2] = line[end], line[end + 3] = line[end + 1];
        for (int x = 0; x < w; ++x) {
            const float* p = &line[2 * static_cast<size_t>(column[x] - first)];
            a[x] = p[0] + part[x] * (p[2] - p[0]);
            b[x] = p[1] + part[x] * (p[3] - p[1]);
        }
    }
};

void TouchMove::apply(float* rgb, int stride, int w, int h, const TouchArea& at, const float* plain) const {
    if (nothing() || w <= 0 || h <= 0) return;
    const bool needed = tones_ || ((undo_ || pale_) && plain);
    Around was(needed ? was_ : nullptr, at, w), now(needed ? now_ : nullptr, at, w);
    for (int y = 0; y < h; ++y) {
        const double middle = at.y + (y + 0.5) * at.h / h;
        was.row(middle), now.row(middle);
        float* p = rgb + static_cast<size_t>(y) * (stride ? stride : w) * 3;
        const float* q = plain ? plain + static_cast<size_t>(y) * w * 3 : nullptr;
        const auto pixels = [&](int x, float* to, const float* beside) {
            const float* const around[4] = {was.of ? &was.a[x] : nullptr, was.of ? &was.b[x] : nullptr, now.of ? &now.a[x] : nullptr,
                                            now.of ? &now.b[x] : nullptr};
            four(to, beside, around);
        };
        int x = 0;
        for (; x + 4 <= w; x += 4) pixels(x, p + 3 * static_cast<size_t>(x), q ? q + 3 * static_cast<size_t>(x) : nullptr);
        if (x == w) continue;
        // the last ones, with black beside them
        float some[12] = {}, beside[12] = {};
        const size_t bytes = static_cast<size_t>(w - x) * 3 * sizeof(float);
        std::memcpy(some, p + 3 * static_cast<size_t>(x), bytes);
        if (q) std::memcpy(beside, q + 3 * static_cast<size_t>(x), bytes);
        pixels(x, some, q ? beside : nullptr);
        std::memcpy(p + 3 * static_cast<size_t>(x), some, bytes);
    }
}

}  // namespace srup
