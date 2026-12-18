#include "Buckets.h"

#include "Measures.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

namespace srup_app
{
    bool IsTier(int32_t t)
    {
        return std::find(std::begin(kTiers), std::end(kTiers), t) != std::end(kTiers);
    }

    int32_t FamilyOf(int32_t w, int32_t h)
    {
        double const r = double(w) / double(h);
        int32_t best = 0;
        double bestDiff = std::abs(r - kFamilies[0].ratio);
        for (int32_t i = 1; i < kFamilyCount; ++i)
        {
            double const d = std::abs(r - kFamilies[i].ratio);
            if (d < bestDiff) // the first wins a tie
            {
                best = i;
                bestDiff = d;
            }
        }
        return best;
    }

    namespace
    {
        // Python's round(): halves to the even integer (the default rounding mode of the floating-point unit).
        double PyRound(double v) { return std::nearbyint(v); }

        // round(x, 6) of a non-negative value, as Python compares it: the nearest multiple of 1e-6.
        double Round6(double v) { return std::nearbyint(v * 1e6) / 1e6; }

        PixelSize AiToolkitBucket(int32_t tier, double nominal)
        {
            double const t2 = double(tier) * tier;
            double const target = std::log(nominal);
            PixelSize best{};
            double bestKey = 0;
            int64_t bestArea = -1;
            for (int32_t w = 64; w <= 4 * tier; w += 64)
                for (int32_t h = 64; h <= 4 * tier; h += 64)
                {
                    int64_t const area = int64_t(w) * h;
                    if (double(area) < 0.80 * t2 || double(area) > t2) continue;
                    double const key = Round6(std::abs(std::log(double(w) / double(h)) - target));
                    bool better = bestArea < 0 || key < bestKey;
                    if (!better && key == bestKey)
                        better = area > bestArea || (area == bestArea && w < int32_t(best.w));
                    if (better)
                    {
                        best = {uint32_t(w), uint32_t(h)};
                        bestKey = key;
                        bestArea = area;
                    }
                }
            return best;
        }

        PixelSize MusubiBucket(int32_t tier, double nominal)
        {
            int64_t const area = int64_t(tier) * tier;
            int64_t const s = int64_t(std::floor(std::sqrt(double(area))));
            int64_t const minSize = (s / 2) / 16 * 16;
            std::set<std::pair<int64_t, int64_t>> sizes; // sorted by (w, h)
            for (int64_t w = minSize; w < s + 16; w += 16)
            {
                int64_t const h = (area / w) / 16 * 16;
                sizes.insert({w, h});
                sizes.insert({h, w});
            }
            PixelSize best{};
            double bestDiff = 0;
            bool first = true;
            for (auto const& [w, h] : sizes)
            {
                if (w <= 0 || h <= 0) continue;
                double const d = std::abs(double(w) / double(h) - nominal);
                if (first || d < bestDiff)
                {
                    best = {uint32_t(w), uint32_t(h)};
                    bestDiff = d;
                    first = false;
                }
            }
            return best;
        }
    }

    PixelSize BucketOf(Trainer trainer, int32_t tier, int32_t family)
    {
        family = std::clamp(family, 0, kFamilyCount - 1);
        double const nominal = kFamilies[family].ratio;
        return trainer == Trainer::Musubi ? MusubiBucket(tier, nominal) : AiToolkitBucket(tier, nominal);
    }

    CropBox CropFor(PixelSize source, PixelSize bucket)
    {
        int32_t const w = int32_t(source.w), h = int32_t(source.h);
        double const ar = double(bucket.w) / double(bucket.h);
        int32_t cw, ch;
        if (double(w) / double(h) > ar)
        {
            cw = int32_t(PyRound(double(h) * ar));
            ch = h;
        }
        else
        {
            cw = w;
            ch = int32_t(PyRound(double(w) / ar));
        }
        cw = std::clamp(cw, 1, std::max(1, w));
        ch = std::clamp(ch, 1, std::max(1, h));
        CropBox b;
        b.width = cw;
        b.height = ch;
        b.left = int32_t(double(w - cw) * 0.5);
        // Python: int((h - ch) * (1/3)) for portrait targets, int((h - ch) * 0.5) otherwise.
        b.top = ar < 1.0 ? int32_t(double(h - ch) * (1.0 / 3.0)) : int32_t(double(h - ch) * 0.5);
        return b;
    }

    bool Reaches(CropBox const& crop, PixelSize bucket, int32_t scale)
    {
        // Python: cw * ch * s * s * 1.03 * 1.03 >= bw * bh (integers first, then the factors, left to right).
        double const area = double(int64_t(crop.width) * crop.height * scale * scale);
        return area * kReachTolerance * kReachTolerance >= double(int64_t(bucket.w) * bucket.h);
    }

    Placement Place(PixelSize source, BucketSettings const& s)
    {
        Placement p;
        if (source.w == 0 || source.h == 0) return p;
        p.family = FamilyOf(int32_t(source.w), int32_t(source.h));
        bool const x4 = s.tooSmall == TooSmall::X4ThenLowerTier;
        for (int32_t tier : kTiers)
        {
            if (tier > s.resolution) continue;
            if (tier < s.minimumTier) break;
            PixelSize const bucket = BucketOf(s.trainer, tier, p.family);
            CropBox const crop = CropFor(source, bucket);
            for (int32_t scale : {2, 4})
            {
                if (scale == 4 && !x4) break;
                if (Reaches(crop, bucket, scale))
                {
                    p.skipped = false;
                    p.tier = tier;
                    p.scale = scale;
                    p.bucket = bucket;
                    p.crop = crop;
                    return p;
                }
            }
        }
        // Skipped: described at the minimum tier.
        p.tier = s.minimumTier;
        p.bucket = BucketOf(s.trainer, s.minimumTier, p.family);
        p.crop = CropFor(source, p.bucket);
        return p;
    }

    char const* RecipeKey(Recipe r)
    {
        switch (r)
        {
        case Recipe::Cheap: return "cheap";
        case Recipe::Full: return "full";
        case Recipe::X4: return "x4";
        default: return "reduced";
        }
    }

    std::string RecipeLabel(Recipe r)
    {
        switch (r)
        {
        case Recipe::Cheap: return "cheap";
        case Recipe::X4: return "x4";
        default: return "faithful";
        }
    }

    int32_t TilesAlong(int32_t side)
    {
        if (side <= 1024) return 1;
        return 1 + (side - 1024 + 767) / 768;
    }

    int32_t ReducedCap(int32_t tier)
    {
        int32_t cap = 1024;
        while (double(cap + 768) <= 1.75 * tier) cap += 768;
        return cap;
    }

    namespace
    {
        RecipeGeometry Make(PixelSize input, int32_t scale)
        {
            RecipeGeometry g;
            g.input = input;
            g.output = Upscaled(input, scale);
            g.tiles = TilesAlong(int32_t(g.output.w)) * TilesAlong(int32_t(g.output.h));
            return g;
        }
    }

    RecipeGeometry NominalGeometry(Recipe recipe, PixelSize bucket, int32_t tier)
    {
        uint32_t const bw = bucket.w, bh = bucket.h;
        uint32_t const L = std::max(bw, bh);
        PixelSize const cheap{bw / 2, bh / 2}; // every bucket side is even
        switch (recipe)
        {
        case Recipe::Cheap: return Make(cheap, 2);
        case Recipe::Full: return Make(bucket, 2);
        case Recipe::X4: return Make(bucket, 4); // not used for a crop large enough
        default: break;
        }
        uint32_t const cap = uint32_t(ReducedCap(tier));
        if (cap >= 2 * L) return Make(bucket, 2);
        if (cap <= L) return Make(cheap, 2);
        uint32_t const longIn = cap / 2;
        uint32_t const shortBucket = std::min(bw, bh);
        uint32_t const shortIn = uint32_t(std::floor(double(shortBucket) * (double(cap) / 2.0) / double(L) + 0.5));
        PixelSize const in = bw >= bh ? PixelSize{longIn, shortIn} : PixelSize{shortIn, longIn};
        return Make(in, 2);
    }

    RecipeGeometry GeometryOf(Recipe recipe, Placement const& p)
    {
        PixelSize const crop{uint32_t(p.crop.width), uint32_t(p.crop.height)};
        if (recipe == Recipe::X4 || p.scale == 4)
        {
            RecipeGeometry g = Make(crop, p.scale);
            g.limited = true;
            return g;
        }
        RecipeGeometry g = NominalGeometry(recipe, p.bucket, p.tier);
        if (crop.w < g.input.w || crop.h < g.input.h)
        {
            g = Make(crop, p.scale);
            g.limited = true;
        }
        return g;
    }

    RecipeChoice ChooseRecipe(Placement const& p, BucketSettings const& s, PictureMeasures const& m)
    {
        RecipeChoice c;
        if (p.scale == 4)
        {
            c.recipe = Recipe::X4;
            c.reasons = "too small for x2";
            return c;
        }
        Recipe const faithful = s.faithful == FaithfulSize::Full ? Recipe::Full : Recipe::Reduced;
        // A printed screen: only the cheap recipe removes the dots (the faithful ones keep them).
        if (m.screenMeasured && m.screened)
        {
            c.recipe = Recipe::Cheap;
            c.reasons = "screened";
            return c;
        }
        // Smaller than its bucket: no pixels to spare.
        if (int64_t(p.crop.width) * p.crop.height < int64_t(p.bucket.w) * p.bucket.h)
        {
            c.recipe = faithful;
            c.reasons = "smaller than its bucket";
            return c;
        }
        // Not measured (planning before the pixels are read): the faithful recipe, as the larger estimate.
        if (!m.detailMeasured)
        {
            c.recipe = faithful;
            c.reasons = "not measured";
            return c;
        }
        measure::DetailCut const cut = measure::kDetailCuts[std::clamp(s.slider, 0, measure::kSliderCount - 1)];
        if (m.top > cut.top || m.grain > cut.grain)
        {
            c.recipe = faithful;
            c.reasons = m.top > cut.top && m.grain > cut.grain ? "detail and grain" : m.top > cut.top ? "detail" : "grain";
            return c;
        }
        c.recipe = Recipe::Cheap;
        c.reasons = "plain";
        return c;
    }

    InputPlan PlanInput(PixelSize source, UpscaleOptions const& o, PictureMeasures const& measures)
    {
        InputPlan plan;
        if (o.resize.mode != ResizeMode::Auto)
        {
            plan.region = SourceRegion(source, o.resize);
            plan.input = PreResize(source, o.resize);
            plan.scale = o.scale;
            plan.modelOutput = Upscaled(plan.input, o.scale);
            plan.result = plan.modelOutput;
            return plan;
        }
        plan.automatic = true;
        plan.placement = Place(source, o.buckets);
        Placement const& p = plan.placement;
        plan.region = {double(p.crop.left), double(p.crop.top), double(p.crop.width), double(p.crop.height)};
        plan.scale = p.scale;
        plan.result = p.bucket;
        if (p.skipped || source.w == 0)
        {
            plan.skipped = true;
            plan.input = {};
            plan.modelOutput = {};
            return plan;
        }
        plan.choice = ChooseRecipe(p, o.buckets, measures);
        plan.geometry = GeometryOf(plan.choice.recipe, p);
        plan.input = plan.geometry.input;
        plan.modelOutput = plan.geometry.output;
        return plan;
    }

    // ---- filters ---------------------------------------------------------------------------------------------------

    namespace
    {
        // The source pixels (relative to the start of the box side) and weights of each output pixel along one axis.
        struct Taps
        {
            std::vector<int32_t> first, count;
            std::vector<double> weight; // count[i] weights from offset[i]
            std::vector<size_t> offset;
        };

        // Exact area average: output pixel i covers [i * s, (i + 1) * s) of the source, s = n / d (> 1).
        Taps AreaTaps(int32_t n, int32_t d)
        {
            Taps t;
            t.first.resize(size_t(d));
            t.count.resize(size_t(d));
            t.offset.resize(size_t(d));
            double const s = double(n) / double(d);
            for (int32_t i = 0; i < d; ++i)
            {
                // In units of 1/d source pixels, the edges are exact integers: i * n and (i + 1) * n.
                int64_t const a = int64_t(i) * n, b = int64_t(i + 1) * n;
                int32_t const x0 = int32_t(a / d), x1 = int32_t(std::min<int64_t>((b + d - 1) / d, n));
                t.first[size_t(i)] = x0;
                t.count[size_t(i)] = x1 - x0;
                t.offset[size_t(i)] = t.weight.size();
                double sum = 0;
                for (int32_t x = x0; x < x1; ++x)
                {
                    int64_t const lo = std::max<int64_t>(a, int64_t(x) * d), hi = std::min<int64_t>(b, int64_t(x + 1) * d);
                    double const w = double(hi - lo) / double(d) / s;
                    t.weight.push_back(w);
                    sum += w;
                }
                // The weights are exact fractions summing to 1; scaled so that rounding in them cannot move a constant.
                for (size_t k = t.offset[size_t(i)]; k < t.weight.size(); ++k) t.weight[k] /= sum;
            }
            return t;
        }

        double Mitchell(double x)
        {
            constexpr double B = 1.0 / 3.0, C = 1.0 / 3.0;
            x = std::abs(x);
            if (x < 1) return ((12 - 9 * B - 6 * C) * x * x * x + (-18 + 12 * B + 6 * C) * x * x + (6 - 2 * B)) / 6;
            if (x < 2) return ((-B - 6 * C) * x * x * x + (6 * B + 30 * C) * x * x + (-12 * B - 48 * C) * x + (8 * B + 24 * C)) / 6;
            return 0;
        }

        // Mitchell-Netravali enlargement (d > n), centres aligned, edges repeated.
        Taps MitchellTaps(int32_t n, int32_t d)
        {
            Taps t;
            t.first.resize(size_t(d));
            t.count.resize(size_t(d));
            t.offset.resize(size_t(d));
            double const s = double(n) / double(d);
            for (int32_t i = 0; i < d; ++i)
            {
                double const c = (i + 0.5) * s - 0.5;
                int32_t const x0 = int32_t(std::floor(c)) - 1;
                t.offset[size_t(i)] = t.weight.size();
                double sum = 0;
                // Taps clamped to the edges are folded into the edge pixel, so first/count stay a plain run.
                int32_t const lo = std::clamp(x0, 0, n - 1), hi = std::clamp(x0 + 3, 0, n - 1);
                t.first[size_t(i)] = lo;
                t.count[size_t(i)] = hi - lo + 1;
                std::vector<double> w(size_t(hi - lo + 1), 0.0);
                for (int32_t x = x0; x <= x0 + 3; ++x)
                {
                    double const k = Mitchell(double(x) - c);
                    w[size_t(std::clamp(x, 0, n - 1) - lo)] += k;
                    sum += k;
                }
                for (double v : w) t.weight.push_back(v / sum);
            }
            return t;
        }

        Taps CopyTaps(int32_t n)
        {
            Taps t;
            t.first.resize(size_t(n));
            t.count.assign(size_t(n), 1);
            t.offset.resize(size_t(n));
            for (int32_t i = 0; i < n; ++i)
            {
                t.first[size_t(i)] = i;
                t.offset[size_t(i)] = size_t(i);
                t.weight.push_back(1.0);
            }
            return t;
        }

        Taps TapsFor(int32_t n, int32_t d) { return d < n ? AreaTaps(n, d) : d > n ? MitchellTaps(n, d) : CopyTaps(n); }
    }

    std::vector<uint8_t> ResampleBox8(uint8_t const* src, int32_t sw, int32_t sh, size_t stride, int32_t channels, CropBox box, int32_t dw,
                                      int32_t dh)
    {
        box.left = std::clamp(box.left, 0, std::max(0, sw - 1));
        box.top = std::clamp(box.top, 0, std::max(0, sh - 1));
        box.width = std::clamp(box.width, 1, sw - box.left);
        box.height = std::clamp(box.height, 1, sh - box.top);
        int32_t const nc = channels;
        std::vector<uint8_t> out(size_t(dw) * dh * nc);
        if (dw <= 0 || dh <= 0) return out;
        Taps const tx = TapsFor(box.width, dw), ty = TapsFor(box.height, dh);
        // Row by row: the source rows an output row covers combined down (doubles, no rounding between the passes),
        // then across. Memory: one row of the box.
        std::vector<double> col(size_t(box.width) * nc);
        for (int32_t y = 0; y < dh; ++y)
        {
            std::fill(col.begin(), col.end(), 0.0);
            size_t const oy = ty.offset[size_t(y)];
            int32_t const fy = ty.first[size_t(y)];
            for (int32_t k = 0; k < ty.count[size_t(y)]; ++k)
            {
                double const w = ty.weight[oy + size_t(k)];
                uint8_t const* row = src + size_t(box.top + fy + k) * stride + size_t(box.left) * nc;
                for (size_t i = 0; i < col.size(); ++i) col[i] += w * row[i];
            }
            uint8_t* dst = out.data() + size_t(y) * dw * nc;
            for (int32_t x = 0; x < dw; ++x)
            {
                double acc[4] = {0, 0, 0, 0};
                size_t const o = tx.offset[size_t(x)];
                int32_t const f = tx.first[size_t(x)];
                for (int32_t k = 0; k < tx.count[size_t(x)]; ++k)
                {
                    double const w = tx.weight[o + size_t(k)];
                    double const* p = col.data() + size_t(f + k) * nc;
                    for (int32_t c = 0; c < nc; ++c) acc[c] += w * p[c];
                }
                for (int32_t c = 0; c < nc; ++c)
                {
                    double const v = std::floor(acc[c] + 0.5);
                    dst[size_t(x) * nc + c] = uint8_t(v <= 0 ? 0 : v >= 255 ? 255 : v);
                }
            }
        }
        return out;
    }

    void OverWhite(uint8_t* rgb, uint8_t const* alpha, size_t pixels)
    {
        for (size_t i = 0; i < pixels; ++i)
        {
            uint32_t const a = alpha[i];
            if (a == 255) continue;
            for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = uint8_t((rgb[i * 3 + c] * a + 255 * (255 - a) + 127) / 255);
        }
    }

    namespace
    {
        std::string Pair(uint32_t a, uint32_t b) { return "[" + std::to_string(a) + ", " + std::to_string(b) + "]"; }
    }

    std::string AutoRecordFields(BucketSettings const& b, InputPlan const& p)
    {
        Placement const& pl = p.placement;
        return "\"mode\": \"auto\", \"trainer\": \"" + std::string(b.trainer == Trainer::Musubi ? "musubi_tuner" : "ai_toolkit") +
               "\", \"resolution\": " + std::to_string(b.resolution) + ", \"too_small\": \"" +
               (b.tooSmall == TooSmall::X4ThenLowerTier ? "x4_then_lower_tier" : "lower_tier") + "\", \"minimum_tier\": " +
               std::to_string(b.minimumTier) + ", \"faithful\": \"" + (b.faithful == FaithfulSize::Full ? "full" : "reduced") +
               "\", \"slider\": " + std::to_string(b.slider) + ", \"creativity\": " + std::to_string(b.creativity) +
               ", \"picture\": {\"family\": \"" + kFamilies[pl.family].name + "\", \"tier\": " + std::to_string(pl.tier) +
               ", \"bucket\": " + Pair(pl.bucket.w, pl.bucket.h) + ", \"crop\": [" + std::to_string(pl.crop.left) + ", " +
               std::to_string(pl.crop.top) + ", " + std::to_string(pl.crop.width) + ", " + std::to_string(pl.crop.height) +
               "], \"scale\": " + std::to_string(p.scale) + ", \"recipe\": \"" + RecipeKey(p.choice.recipe) + "\", \"input\": " +
               Pair(p.input.w, p.input.h) + "}";
    }
}
