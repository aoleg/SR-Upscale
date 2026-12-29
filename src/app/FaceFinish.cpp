#include "FaceFinish.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "SmallFaces.h"

namespace srup_app
{
    namespace
    {
        constexpr int32_t kEnlargeReach = 4;     // pixels of the 4x upscale beside a window that its enlargement reads, with some to spare
        constexpr int32_t kBlendReach = 24 + 31; // and beside those, in which lie tiles that they depend on (srup_job_blend)

        // How soft a head is made
        constexpr double kDetailSide = 0.45; // half the side of the square that is measured, of the head's height
        constexpr double kDetailShare = 0.92;
        constexpr int kBlurSteps = 16;       // of 0.1 pixels of the 4x picture
        // The bands of the grain: what is between two blurs. LayGrain has the same.
        struct GrainRule
        {
            double around, inside, calm; // half the side of the squares for the picture and for the head, of the head's height; and which part of either is taken for calm
            bool careful;                // the picture counts where it is calmer, around the head or in it, and no band is stronger than the finer one before it
        };
        // At 2x eyes and hair are as fine as grain, so it is measured farther around. There leaves and cloth can be all there is: they are coarse, and grain is not.
        constexpr GrainRule RuleFor(int32_t scale) { return scale > 2 ? GrainRule{0.55, 0.55, 0.2, false} : GrainRule{1.3, 0.4, 0.1, true}; }

        PixelRect Within(int32_t x0, int32_t y0, int32_t x1, int32_t y1, PixelRect const& in)
        {
            x0 = std::max(x0, in.x), y0 = std::max(y0, in.y), x1 = std::min(x1, in.x + in.w), y1 = std::min(y1, in.y + in.h);
            return x0 < x1 && y0 < y1 ? PixelRect{x0, y0, x1 - x0, y1 - y0} : PixelRect{};
        }

        struct Head // itself, also where more than it is drawn (CrowdBox)
        {
            double cx, cy, height;
        };
        Head HeadIn(HeadBox const& box, double scale) // in pixels of a picture that is `scale` times the photo
        {
            double const h = box.Height() / (box.crowd ? 1.4 : 1.0);
            return {(box.x0 + box.x1) / 2 * scale, ((box.y0 + box.y1) / 2 - (box.crowd ? 0.15 * h : 0)) * scale, h * scale};
        }

        float Light(float const* p) { return 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]; }

        struct Plane
        {
            int32_t w = 0, h = 0;
            std::vector<float> v;
        };
        Plane LightOf(FloatImage const& image, PixelRect const& part)
        {
            Plane out{part.w, part.h, {}};
            out.v.reserve(size_t(part.w) * part.h);
            for (int32_t y = 0; y < part.h; ++y)
                for (int32_t x = 0; x < part.w; ++x) out.v.push_back(Light(image.Row(part.y + y) + size_t(part.x + x) * 3));
            return out;
        }

        // Standard deviation of the Laplacian of a Gaussian (1 pixel) in the square around the middle of a head
        double DetailIn(Plane const& light, PixelRect const& square)
        {
            Plane const first = {light.w, light.h, GaussFiltered(light.v, light.w, light.h, 1.0, 1, 2, 0)};
            Plane const second = {light.w, light.h, GaussFiltered(light.v, light.w, light.h, 1.0, 1, 0, 2)};
            double sum = 0, squares = 0;
            for (int32_t y = square.y; y < square.y + square.h; ++y)
                for (int32_t x = square.x; x < square.x + square.w; ++x)
                {
                    double const v = double(first.v[size_t(y) * light.w + x]) + second.v[size_t(y) * light.w + x];
                    sum += v, squares += v * v;
                }
            double const n = double(square.w) * square.h, mean = sum / n;
            return std::sqrt(std::max(0.0, squares / n - mean * mean));
        }

        // The blur that a head needs, in tenths of a pixel. The detail falls with it, so the first one that does is found by halves.
        int BlurFor(FloatImage const& drawn, FloatImage const& source, Head const& head)
        {
            PixelRect const all{0, 0, drawn.w, drawn.h};
            double const half = kDetailSide * head.height;
            PixelRect const square = Within(int32_t(head.cx - half), int32_t(head.cy - half), int32_t(head.cx + half), int32_t(head.cy + half), all);
            if (square.w < 4 || square.h < 4) return 0;
            constexpr int32_t kAround = 4 + 7; // of the measure, and of the widest blur
            PixelRect const part = Within(square.x - kAround, square.y - kAround, square.x + square.w + kAround, square.y + square.h + kAround, all);
            PixelRect const in{square.x - part.x, square.y - part.y, square.w, square.h};
            double const most = kDetailShare * DetailIn(LightOf(source, part), in);
            Plane const light = LightOf(drawn, part);
            auto const enough = [&](int step) {
                return DetailIn(step ? Plane{light.w, light.h, GaussFiltered(light.v, light.w, light.h, step / 10.0, 1, 0, 0)} : light, in) <= most;
            };
            if (enough(0)) return 0;
            int least = 0, last = kBlurSteps; // `least` is too little
            while (last - least > 1) (enough((least + last) / 2) ? last : least) = (least + last) / 2;
            return last;
        }

        // Each head as soft as `source` has it, both at 4x of the photo. Where two lie over each other, each pixel is that of the head it lies deeper in.
        FloatImage TakesSoftness(FloatImage const& drawn, FloatImage const& source, std::vector<LayMask> const& ellipses, std::vector<Head> const& heads)
        {
            FloatImage out = drawn;
            std::vector<float> deepest(size_t(drawn.w) * drawn.h, std::numeric_limits<float>::max());
            for (size_t i = 0; i < heads.size(); ++i)
            {
                LayMask const& m = ellipses[i];
                double const rx = m.rx * m.none, ry = m.ry * m.none;
                PixelRect const all{0, 0, drawn.w, drawn.h};
                PixelRect const at = Within(int32_t(std::floor(m.cx - rx)), int32_t(std::floor(m.cy - ry)), int32_t(std::ceil(m.cx + rx)), int32_t(std::ceil(m.cy + ry)), all);
                if (!at.w) continue;
                int const blur = BlurFor(drawn, source, heads[i]);
                constexpr int32_t kAround = 7;
                PixelRect const part = Within(at.x - kAround, at.y - kAround, at.x + at.w + kAround, at.y + at.h + kAround, all);
                std::vector<float> px;
                px.reserve(size_t(part.w) * part.h * 3);
                for (int32_t y = 0; y < part.h; ++y)
                {
                    float const* const row = drawn.Row(part.y + y) + size_t(part.x) * 3;
                    px.insert(px.end(), row, row + size_t(part.w) * 3);
                }
                if (blur) px = GaussFiltered(px, part.w, part.h, blur / 10.0, 3, 0, 0);
                for (int32_t y = at.y; y < at.y + at.h; ++y)
                    for (int32_t x = at.x; x < at.x + at.w; ++x)
                    {
                        double const dx = (x + 0.5 - m.cx) / m.rx, dy = (y + 0.5 - m.cy) / m.ry;
                        float const d = float(dx * dx + dy * dy);
                        float& best = deepest[size_t(y) * drawn.w + x];
                        if (d >= m.none * m.none || d >= best) continue;
                        best = d;
                        std::copy_n(px.data() + (size_t(y - part.y) * part.w + (x - part.x)) * 3, 3, out.px.data() + (size_t(y) * drawn.w + x) * 3);
                    }
            }
            return out;
        }

        // The strength of a band where it is calm: the root of the mean square around each pixel, 7 x 7, of which `share` of those in `at` have less.
        // `only`: which of these count, row by row.
        double Calm(std::vector<float> const& band, int32_t w, int32_t h, PixelRect const& at, double share, std::vector<bool> const* only = nullptr)
        {
            constexpr int32_t kHalf = 3;
            auto const mirror = [](int32_t i, int32_t n) {
                while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i;
                return i;
            };
            // Sums of whole numbers, so that they do not depend on where a square begins
            std::vector<uint64_t> column(size_t(at.w) + 2 * kHalf), all;
            std::vector<float> mean;
            mean.reserve(size_t(at.w) * at.h);
            auto const square = [&](int32_t x, int32_t y) {
                double const v = double(band[size_t(mirror(y, h)) * w + size_t(mirror(x, w))]) * (1 << 20);
                return uint64_t(v * v / (1 << 12));
            };
            for (int32_t y = 0; y < at.h; ++y)
            {
                for (size_t i = 0; i < column.size(); ++i)
                {
                    int32_t const x = at.x - kHalf + int32_t(i);
                    if (y == 0)
                    {
                        column[i] = 0;
                        for (int32_t k = -kHalf; k <= kHalf; ++k) column[i] += square(x, at.y + k);
                    }
                    else column[i] += square(x, at.y + y + kHalf) - square(x, at.y + y - 1 - kHalf);
                }
                uint64_t sum = 0;
                for (int32_t i = 0; i < 2 * kHalf; ++i) sum += column[size_t(i)];
                for (int32_t x = 0; x < at.w; ++x)
                {
                    sum += column[size_t(x) + 2 * kHalf];
                    if (!only || (*only)[size_t(y) * at.w + x]) mean.push_back(float(double(sum) / 49 / (1 << 28)));
                    sum -= column[size_t(x)];
                }
            }
            double const place = share * double(mean.size() - 1);
            size_t const k = size_t(place);
            std::nth_element(mean.begin(), mean.begin() + ptrdiff_t(k), mean.end());
            double const low = std::sqrt(double(mean[k]));
            double const high = k + 1 < mean.size() ? std::sqrt(double(*std::min_element(mean.begin() + ptrdiff_t(k) + 1, mean.end()))) : low;
            return low + (place - double(k)) * (high - low);
        }

        std::vector<std::vector<float>> BandsOf(std::vector<float> const& light, int32_t w, int32_t h)
        {
            std::vector<std::vector<float>> out;
            std::vector<float> fine = light;
            for (double const sigma : kGrainBlurs)
            {
                std::vector<float> broad = GaussFiltered(light, w, h, sigma, 1, 0, 0);
                for (size_t i = 0; i < fine.size(); ++i) fine[i] -= broad[i];
                out.push_back(std::move(fine));
                fine = std::move(broad);
            }
            return out;
        }

        // The soft edge of a head: from here to there from the middle of its ellipse, in half axes
        constexpr double kRingFrom = 0.8, kRingTo = 1.1;
        constexpr double kRingCalm = 0.3; // which part of it is taken for calm. With less the edge gets too much: the noise is least at its outer side, what is mixed at the inner one

        // How much of each band of the noise a head needs to have the grain of what is around it. `edges`: and how much its soft edge, to have what was there
        void FillGrain(LayFit& fit, std::vector<Head> const& heads, int32_t scale, PixelSize size, PlainPart const& plain, PixelRect const& part, bool edges)
        {
            FloatImage before;
            before.w = part.w, before.h = part.h;
            before.px.reserve(size_t(part.w) * part.h * 3);
            for (int32_t y = 0; y < part.h; ++y)
            {
                float const* const row = plain.rgb + size_t(part.y - plain.at.y + y) * plain.stride + size_t(part.x - plain.at.x) * 3;
                before.px.insert(before.px.end(), row, row + size_t(part.w) * 3);
            }
            FloatImage laid = before;
            LayOptions alone;
            alone.threads = 1;
            LayOn(laid.px.data(), size_t(part.w) * 3, part, size, {fit}, alone);
            PixelRect const all{0, 0, part.w, part.h};
            auto const had = BandsOf(LightOf(before, all).v, part.w, part.h), has = BandsOf(LightOf(laid, all).v, part.w, part.h);
            std::vector<std::vector<float>> noise(kGrainBands);
            for (size_t b = 0; b < kGrainBands; ++b)
                for (int32_t y = 0; y < part.h; ++y)
                    for (int32_t x = 0; x < part.w; ++x) noise[b].push_back(GrainNoise(b, part.x + x, part.y + y));
            GrainRule const rule = RuleFor(scale);
            for (Head const& head : heads)
            {
                std::array<float, kGrainBands> gain{};
                auto const square = [&](double half) {
                    half *= head.height;
                    double const x = head.cx - part.x, y = head.cy - part.y;
                    return Within(int32_t(std::floor(x - half)), int32_t(std::floor(y - half)), int32_t(std::floor(x + half)), int32_t(std::floor(y + half)), all);
                };
                PixelRect const around = square(rule.around), inside = square(rule.inside);
                if (int64_t(around.w) * around.h >= 100 && int64_t(inside.w) * inside.h >= 64)
                    for (size_t b = 0; b < kGrainBands; ++b)
                    {
                        double p = Calm(had[b], part.w, part.h, around, rule.calm);
                        if (rule.careful) p = std::min(p, Calm(had[b], part.w, part.h, inside, rule.calm));
                        double const m = Calm(has[b], part.w, part.h, inside, rule.calm);
                        double const n = Calm(noise[b], part.w, part.h, around, rule.calm);
                        if (p > m && n > 0) gain[b] = float(std::sqrt(p * p - m * m) / n);
                        if (rule.careful && b > 0) gain[b] = std::min(gain[b], gain[b - 1]);
                    }
                fit.grain.push_back(gain);
            }
            if (!edges) return;
            // What mixing old and new grain leaves to be filled
            std::vector<float> weight(size_t(part.w) * part.h);
            auto const away = [&](LayMask const& m, int32_t x, int32_t y) { return std::hypot((part.x + x + 0.5 - m.cx) / m.rx, (part.y + y + 0.5 - m.cy) / m.ry); };
            auto const box = [&](LayMask const& m, double far) {
                return Within(int32_t(std::floor(m.cx - far * m.rx)) - part.x, int32_t(std::floor(m.cy - far * m.ry)) - part.y, int32_t(std::ceil(m.cx + far * m.rx)) - part.x,
                              int32_t(std::ceil(m.cy + far * m.ry)) - part.y, all);
            };
            for (LayMask const& m : fit.masks)
            {
                PixelRect const b = box(m, m.none);
                for (int32_t y = b.y; y < b.y + b.h; ++y)
                    for (int32_t x = b.x; x < b.x + b.w; ++x) weight[size_t(y) * part.w + x] += float(std::clamp((m.none - away(m, x, y)) / (m.none - m.full), 0.0, 1.0));
            }
            for (size_t i = 0; i < weight.size(); ++i)
            {
                float const w = std::min(weight[i], 1.0f), lacks = std::sqrt(w * (2 - w));
                for (auto& band : noise) band[i] *= lacks;
            }
            for (LayMask const& m : fit.masks)
            {
                std::array<float, kGrainBands> gain{};
                PixelRect const b = box(m, kRingTo);
                std::vector<bool> ring;
                for (int32_t y = b.y; y < b.y + b.h; ++y)
                    for (int32_t x = b.x; x < b.x + b.w; ++x)
                    {
                        double const d = away(m, x, y);
                        ring.push_back(d > kRingFrom && d < kRingTo);
                    }
                if (std::count(ring.begin(), ring.end(), true) >= 64)
                    for (size_t k = 0; k < kGrainBands; ++k)
                    {
                        double const p = Calm(had[k], part.w, part.h, b, kRingCalm, &ring), now = Calm(has[k], part.w, part.h, b, kRingCalm, &ring),
                                     n = Calm(noise[k], part.w, part.h, b, kRingCalm, &ring);
                        if (p > now && n > 0) gain[k] = float(std::sqrt(p * p - now * now) / n);
                        if (k > 0) gain[k] = std::min(gain[k], gain[k - 1]);
                    }
                fit.edgeGrain.push_back(gain);
            }
        }

        std::vector<uint16_t> Deep(FloatImage const& image)
        {
            std::vector<uint16_t> out;
            out.reserve(image.px.size());
            for (float const v : image.px) out.push_back(uint16_t(std::clamp(v, 0.0f, 1.0f) * 65535 + 0.5f));
            return out;
        }
    }

    srup_job_settings DrawingOf(srup_job_settings settings, float timestep)
    {
        settings.scale = 1;
        settings.timestep = timestep;
        return settings;
    }

    PixelRect SourcePart(PixelRect const& cut, PixelSize photo)
    {
        int32_t const s = kSourceScale;
        return Within(cut.x * s - kEnlargeReach, cut.y * s - kEnlargeReach, (cut.x + cut.w) * s + kEnlargeReach, (cut.y + cut.h) * s + kEnlargeReach,
                      {0, 0, int32_t(photo.w) * s, int32_t(photo.h) * s});
    }

    std::vector<uint8_t> EnlargedSource(std::vector<uint8_t> const& part, PixelRect const& at, PixelRect const& cut)
    {
        int32_t const s = kSourceScale;
        return CutOut(part.data(), {uint32_t(at.w), uint32_t(at.h)}, {cut.x * s - at.x, cut.y * s - at.y, cut.w * s, cut.h * s}, kSourceSteps.enlarge);
    }

    std::vector<int32_t> SourceTiles(srup_grid const& grid, PixelRect const& cut, PixelSize photo, decltype(&srup_grid_tile) tile)
    {
        PixelRect const at = SourcePart(cut, photo);
        std::vector<int32_t> out;
        for (int32_t i = 0; i < grid.tile_count; ++i)
        {
            srup_tile_info t{};
            t.size = sizeof(t);
            if (tile(&grid, i, 0, &t) != SRUP_OK) continue;
            srup_rect const& v = t.visible;
            if (v.x < at.x + at.w + kBlendReach && at.x - kBlendReach < v.x + v.width && v.y < at.y + at.h + kBlendReach && at.y - kBlendReach < v.y + v.height) out.push_back(i);
        }
        return out;
    }

    RedrawKey KeyOfTiles(uint8_t const* rgb, PixelSize photo, PixelRect const& cut, srup_grid const& grid, std::wstring const& settings, decltype(&srup_grid_tile) tile)
    {
        int32_t x0 = cut.x, y0 = cut.y, x1 = cut.x + cut.w, y1 = cut.y + cut.h;
        for (int32_t const i : SourceTiles(grid, cut, photo, tile))
        {
            srup_tile_info t{};
            t.size = sizeof(t);
            tile(&grid, i, 0, &t);
            int32_t const s = kSourceScale;
            x0 = std::min(x0, t.visible.x / s), y0 = std::min(y0, t.visible.y / s);
            x1 = std::max(x1, (t.visible.x + t.visible.width + s - 1) / s), y1 = std::max(y1, (t.visible.y + t.visible.height + s - 1) / s);
        }
        PixelRect const seen = Within(x0, y0, x1, y1, {0, 0, int32_t(photo.w), int32_t(photo.h)}); // (KeyOf adds what an enlargement reads beside it)
        std::wstring made = L"|upscaled";
        for (int32_t const v : {cut.x, cut.y, cut.w, cut.h}) made += L"," + std::to_wstring(v);
        return KeyOf(rgb, photo, seen, RedrawMethod::Faithful, 2, settings + made);
    }

    RedrawKey KeyOfSource(std::vector<uint8_t> const& part, PixelRect const& cut, PixelSize photo, std::wstring const& settings)
    {
        PixelRect const at = SourcePart(cut, photo);
        std::wstring made = L"|upscaled";
        for (int32_t const v : {cut.x, cut.y, cut.w, cut.h, int32_t(photo.w), int32_t(photo.h)}) made += L"," + std::to_wstring(v);
        return KeyOf(part.data(), {uint32_t(at.w), uint32_t(at.h)}, {0, 0, at.w, at.h}, RedrawMethod::Faithful, kSourceScale, settings + made);
    }

    double KeepDrawing(FloatImage const& large, std::vector<uint8_t> const& part, PixelRect const& at, PixelRect const& cut, int32_t scale, RedrawnCut& out)
    {
        FloatImage four = Reduced(large, kSourceSteps.enlarge);
        out.picture = Reduced(four, kSourceScale / 2);
        double const share = FineShare(out.picture);
        out.haze = share < kHazeShare;
        if (scale == kSourceScale)
        {
            out.picture = std::move(four);
            return share;
        }
        out.fine = Deep(four);
        int32_t const s = kSourceScale, x = cut.x * s - at.x, y = cut.y * s - at.y;
        for (int32_t row = 0; row < cut.h * s; ++row)
        {
            uint8_t const* const p = part.data() + (size_t(y + row) * at.w + x) * 3;
            out.source.insert(out.source.end(), p, p + size_t(cut.w) * s * 3);
        }
        return share;
    }

    PixelRect FinishPart(RedrawPlace const& place, int32_t scale, PixelSize size)
    {
        PixelRect const at = WindowAt(place, scale);
        int32_t around = 0;
        if (place.upscaled)
        {
            constexpr int32_t kBand = 11 + 3; // of the broadest blur, and of the mean square
            around = kBand;
            for (HeadBox const& h : place.heads)
            {
                Head const head = HeadIn(h, scale);
                double const half = RuleFor(scale).around * head.height;
                double const past = std::max({at.x - (head.cx - half), at.y - (head.cy - half), head.cx + half - (at.x + at.w), head.cy + half - (at.y + at.h), 0.0});
                around = std::max(around, int32_t(std::ceil(std::min(past, 512.0))) + kBand);
            }
        }
        return Within(at.x - around, at.y - around, at.x + at.w + around, at.y + at.h + around, {0, 0, int32_t(size.w), int32_t(size.h)});
    }

    std::optional<LayFit> FitFaces(RedrawPlace const& place, RedrawnCutPtr const& drawn, int32_t scale, PixelSize size, PlainPart const& plain, FaceSteps const& steps)
    {
        std::optional<LayWindow> window = FaceWindowOf(place, drawn, scale);
        if (!window) return std::nullopt;
        window->whole = steps.whole;
        PixelRect const& at = window->at;
        float const* const under = plain.rgb + size_t(at.y - plain.at.y) * plain.stride + size_t(at.x - plain.at.x) * 3;
        if (!place.upscaled) return FitWindow(*window, under, plain.stride);
        std::vector<Head> heads; // one for each mask
        std::vector<HeadBox> boxes;
        for (HeadBox const& h : place.heads)
            if (LiesIn(h, place.cut, place.input)) heads.push_back(HeadIn(h, scale)), boxes.push_back(h);
        if (steps.softness)
        {
            int32_t const s = kSourceScale;
            FloatImage four, source;
            source.w = place.cut.w * s, source.h = place.cut.h * s;
            source.px.reserve(size_t(source.w) * source.h * 3);
            if (scale == s)
                for (int32_t y = 0; y < source.h; ++y) source.px.insert(source.px.end(), under + size_t(y) * plain.stride, under + size_t(y) * plain.stride + size_t(source.w) * 3);
            else
            {
                four.w = source.w, four.h = source.h;
                for (uint16_t const v : drawn->fine) four.px.push_back(float(v) / 65535);
                for (uint8_t const v : drawn->source) source.px.push_back(float(v) / 255);
            }
            FloatImage const& picture = scale == s ? drawn->picture : four;
            if (picture.px.size() == source.px.size())
            {
                std::vector<LayMask> ellipses;
                std::vector<Head> large;
                for (HeadBox const& h : boxes)
                {
                    LayMask m = HeadMask(h.x0 * s, h.y0 * s, h.x1 * s, h.y1 * s);
                    Head head = HeadIn(h, s);
                    m.cx -= place.cut.x * s, m.cy -= place.cut.y * s, head.cx -= place.cut.x * s, head.cy -= place.cut.y * s;
                    ellipses.push_back(m), large.push_back(head);
                }
                FloatImage soft = TakesSoftness(picture, source, ellipses, large);
                window->redrawn = std::make_shared<FloatImage const>(scale == s ? std::move(soft) : Reduced(soft, s / scale));
            }
        }
        LayFit fit = FitWindow(*window, under, plain.stride);
        if (steps.grain && heads.size() == fit.masks.size()) FillGrain(fit, heads, scale, size, plain, FinishPart(place, scale, size), !steps.whole);
        return fit;
    }
}
