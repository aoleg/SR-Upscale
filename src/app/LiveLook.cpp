#include "LiveLook.h"

#include "ImageOps.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <new>

namespace srup_app
{
    namespace
    {
        // As shaders/Move.hlsli has them.
        float Lin(float c) { return c > 0.04045f ? std::pow((c + 0.055f) / 1.055f, 2.4f) : c / 12.92f; }
        float Srgb(float l) { return l > 0.0031308f ? 1.055f * std::pow(l, 1 / 2.4f) - 0.055f : 12.92f * l; }
        float F(float v) { return v > 0.008856f ? std::cbrt(v) : 7.787f * v + 16.0f / 116.0f; }
        float Finv(float f) { return f > 0.206893f ? f * f * f : (f - 16.0f / 116.0f) / 7.787f; }
        void ToLab(float r, float g, float b, float (&lab)[3])
        {
            float const x = F((0.412453f * r + 0.357580f * g + 0.180423f * b) / 0.95047f), y = F(0.212671f * r + 0.715160f * g + 0.072169f * b),
                        z = F((0.019334f * r + 0.119193f * g + 0.950227f * b) / 1.08883f);
            lab[0] = 116 * y - 16, lab[1] = 500 * (x - y), lab[2] = 200 * (y - z);
        }

        void Shift(float (&lab)[3], bool colors, float const (&was)[3], float const (&now)[3])
        {
            lab[0] = std::clamp(lab[0] + now[0] - was[0], 0.0f, 100.0f);
            if (colors) lab[1] += now[1] - was[1], lab[2] += now[2] - was[2];
        }
        void Back(float const (&lab)[3], float (&rgb)[3])
        {
            float const f = (lab[0] + 16) / 116, x = 0.95047f * Finv(f + lab[1] / 500), y = Finv(f), z = 1.08883f * Finv(f - lab[2] / 200);
            rgb[0] = 3.240481343f * x - 1.537151516f * y - 0.498536326f * z;
            rgb[1] = -0.969254950f * x + 1.875990001f * y + 0.041555927f * z;
            rgb[2] = 0.055646639f * x - 0.204041338f * y + 1.057311070f * z;
        }

        // Of bytes, and back to them: a picture of 24 million pixels is to take no longer than a moment.
        struct Tables
        {
            std::array<float, 256> light;
            std::array<uint8_t, 4097> dark;   // up to 1/64, where the curve is steep
            std::array<uint8_t, 16385> all;
            Tables()
            {
                for (int i = 0; i < 256; ++i) light[size_t(i)] = Lin(float(i) / 255);
                auto const byte = [](float l) { return uint8_t(std::clamp(Srgb(l) * 255 + 0.5f, 0.0f, 255.0f)); };
                for (size_t i = 0; i < dark.size(); ++i) dark[i] = byte(float(i) / 4096 / 64);
                for (size_t i = 0; i < all.size(); ++i) all[i] = byte(float(i) / 16384);
            }
            uint8_t Byte(float l) const
            {
                if (!(l > 0)) return 0;
                return l < 1.0f / 64 ? dark[size_t(l * 64 * 4096 + 0.5f)] : all[size_t(std::min(l, 1.0f) * 16384 + 0.5f)];
            }
        };
        Tables const& T()
        {
            static Tables const t;
            return t;
        }
    }

    bool AddLook(LookMaps& maps, int which, float const* rgb, uint32_t w, uint32_t h, uint32_t most)
    {
        if (!rgb || !w || !h || which < 0 || which > 2) return false;
        double const by = std::min(1.0, double(most) / std::max(w, h));
        uint32_t const tw = std::max(1u, uint32_t(std::lround(w * by))), th = std::max(1u, uint32_t(std::lround(h * by)));
        if (maps.w && (maps.w != tw || maps.h != th)) return false;
        maps.w = tw, maps.h = th;
        std::vector<float> to(size_t(tw) * th * 4);
        ParallelFor(int32_t(th), [&](int32_t from, int32_t end) {
            for (int32_t y = from; y < end; ++y)
            {
                uint32_t const y0 = uint32_t(uint64_t(y) * h / th), y1 = std::max(y0 + 1, uint32_t(uint64_t(y + 1) * h / th));
                for (uint32_t x = 0; x < tw; ++x)
                {
                    uint32_t const x0 = uint32_t(uint64_t(x) * w / tw), x1 = std::max(x0 + 1, uint32_t(uint64_t(x + 1) * w / tw));
                    float sum[3] = {};
                    for (uint32_t sy = y0; sy < y1; ++sy)
                        for (uint32_t sx = x0; sx < x1; ++sx)
                        {
                            float const* const s = rgb + (size_t(sy) * w + sx) * 3;
                            float lab[3];
                            ToLab(Lin(std::clamp(s[0], 0.0f, 1.0f)), Lin(std::clamp(s[1], 0.0f, 1.0f)), Lin(std::clamp(s[2], 0.0f, 1.0f)), lab);
                            for (int c = 0; c < 3; ++c) sum[c] += lab[c];
                        }
                    float const n = float(size_t(y1 - y0) * (x1 - x0));
                    float* const d = to.data() + (size_t(y) * tw + x) * 4;
                    for (int c = 0; c < 3; ++c) d[c] = sum[c] / n;
                }
            }
        });
        maps.lab[which] = std::move(to);
        return true;
    }

    KnotWeights LookWeights(double at)
    {
        KnotWeights w{};
        for (size_t i = 0; i < 3; ++i)
        {
            double by = 1;
            for (size_t j = 0; j < 3; ++j)
                if (j != i) by *= (at - LookMaps::kPlaces[j]) / (LookMaps::kPlaces[i] - LookMaps::kPlaces[j]);
            w[i] = float(by);
        }
        return w;
    }

    void LookAt(float (&rgb)[3], bool colors, float const (&was)[3], float const (&now)[3])
    {
        float lab[3], to[3];
        ToLab(Lin(rgb[0]), Lin(rgb[1]), Lin(rgb[2]), lab);
        Shift(lab, colors, was, now);
        Back(lab, to);
        for (int c = 0; c < 3; ++c) rgb[c] = std::clamp(Srgb(std::max(to[c], 0.0f)), 0.0f, 1.0f);
    }

    std::shared_ptr<ImagePyramid> WithLook(ImagePyramid const& of, PhotoLook const& look, std::function<bool()> const& stopped)
    {
        if (of.levels.empty() || !look) return nullptr;
        LookMaps const& m = *look.maps;
        KnotWeights const was = LookWeights(look.was), now = LookWeights(look.now);
        Tables const& t = T();
        std::shared_ptr<ImagePyramid> made;
        try
        {
            made = std::make_shared<ImagePyramid>();
            made->levels.resize(of.levels.size());
        }
        catch (std::bad_alloc const&)
        {
            return nullptr;
        }
        std::atomic<bool> ended{false};
        for (size_t l = 0; l < of.levels.size(); ++l)
        {
            HostImage const& from = of.levels[l];
            HostImage& to = made->levels[l];
            if (!to.Allocate(from.w, from.h)) return nullptr;
            double const across = double(m.w) / from.w, down = double(m.h) / from.h;
            ParallelFor(int32_t(from.h), [&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y)
                {
                    if (ended || (stopped && stopped()))
                    {
                        ended = true;
                        return;
                    }
                    float const cy = float(std::clamp((y + 0.5) * down - 0.5, 0.0, double(m.h - 1)));
                    size_t const j = size_t(cy), jj = std::min(j + 1, size_t(m.h - 1));
                    float const v = cy - float(j);
                    uint8_t const* s = from.Row(uint32_t(y));
                    uint8_t* d = to.Row(uint32_t(y));
                    for (uint32_t x = 0; x < from.w; ++x, s += 4, d += 4)
                    {
                        uint8_t const a = s[3];
                        if (!a)
                        {
                            d[0] = d[1] = d[2] = d[3] = 0;
                            continue;
                        }
                        float const cx = float(std::clamp((x + 0.5) * across - 0.5, 0.0, double(m.w - 1)));
                        size_t const i = size_t(cx), ii = std::min(i + 1, size_t(m.w - 1));
                        float const u = cx - float(i);
                        float const by[4] = {(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
                        size_t const at[4] = {(j * m.w + i) * 4, (j * m.w + ii) * 4, (jj * m.w + i) * 4, (jj * m.w + ii) * 4};
                        float wasLab[3] = {}, nowLab[3] = {};
                        for (size_t k = 0; k < 3; ++k)
                            for (int c = 0; c < (m.colors ? 3 : 1); ++c)
                            {
                                float const* const px = m.lab[k].data() + c;
                                float const value = by[0] * px[at[0]] + by[1] * px[at[1]] + by[2] * px[at[2]] + by[3] * px[at[3]];
                                wasLab[c] += was[k] * value, nowLab[c] += now[k] * value;
                            }
                        float lab[3], rgb[3];
                        if (a == 255) ToLab(t.light[s[2]], t.light[s[1]], t.light[s[0]], lab);
                        else
                        {
                            auto const own = [&](uint8_t p) { return Lin(std::min(float(p) / a, 1.0f)); };
                            ToLab(own(s[2]), own(s[1]), own(s[0]), lab);
                        }
                        Shift(lab, m.colors, wasLab, nowLab);
                        Back(lab, rgb);
                        for (int c = 0; c < 3; ++c)
                        {
                            uint32_t const b = t.Byte(rgb[2 - c]);
                            d[c] = uint8_t(a == 255 ? b : (b * a + 127) / 255);
                        }
                        d[3] = a;
                    }
                }
            });
            if (ended) return nullptr;
        }
        return made;
    }
}
