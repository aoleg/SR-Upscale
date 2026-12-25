#include "job.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>

#include "api_internal.h"
#include "parallel.h"
#include "upscale_kernels.h"
#include "upscaler.h"
#include "wavelet.h"

// The blend must give the GPU blend's bytes on every machine: plain IEEE float32 operations in a fixed order, no
// contraction into fused multiply-add (and the engine is built without /arch, so x64's SSE2 baseline is used and no
// FMA or AVX code path exists), no fast-math.
#pragma fp_contract(off)

namespace srup {

namespace {

#include "window_table.inc"  // kWindowBits[1024]: the GPU kernel's hann(i, 1024) values, as float bits

float bits_to_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct WindowTable {
    float v[kTileOut];
    WindowTable() {
        for (int i = 0; i < kTileOut; ++i) v[i] = bits_to_float(kWindowBits[i]);
    }
};

// hann(i, T) of the blend kernel for any T: for T = 1024 the GPU kernel's values (the table); otherwise the same
// float32 steps, with the cosine in double rounded to float (the GPU's cosf is within 2 ulp of it).
std::vector<float> window_values(int T) {
    std::vector<float> v(T);
    if (T == kTileOut) {
        static const WindowTable t;
        std::copy(t.v, t.v + kTileOut, v.begin());
        return v;
    }
    for (int i = 0; i < T; ++i) {
        const float a = (static_cast<float>(i) * 6.283185307179586f) / static_cast<float>(T);
        const float c = static_cast<float>(std::cos(static_cast<double>(a)));
        v[i] = 0.5f - 0.5f * c;
    }
    return v;
}

// The grids' weights along one axis, as earlier versions and the reference blend: hann(i, T), and 1 on a half that lies
// towards the picture's edge.
std::vector<float> window_weights(int T, bool first_one, bool second_one) {
    std::vector<float> v = window_values(T);
    if (first_one) std::fill(v.begin(), v.begin() + T / 2, 1.0f);
    if (second_one) std::fill(v.begin() + T / 2, v.end(), 1.0f);
    return v;
}

// Tiling::Area's: 1, with a step from 0 to 1 in the middle of the overlap with the neighbour before, and one back in the
// overlap with the neighbour after (0: there is none). The step is kBlendBand pixels wide, or as wide as the overlap
// where that is narrower; the rest of the overlap only gives the model a wider view. A tile's pixels near its edge are the
// worst it has, and the mean of two tiles is softer than either, so a narrow step far from the edges keeps the most
// texture. The steps of two neighbours add up to 1.
constexpr int kBlendBand = 64;
std::vector<float> band_weights(int T, int before, int after) {
    // the step over an overlap of n pixels, at the centre of its pixel i
    auto step = [](int i, int n) {
        const int band = std::min(kBlendBand, n);
        const double u = std::clamp((i + 0.5 - (n - band) * 0.5) / band, 0.0, 1.0);
        return static_cast<float>(u * u * (3.0 - 2.0 * u));
    };
    std::vector<float> v(T, 1.0f);
    for (int i = 0; i < before; ++i) v[i] = step(i, before);
    for (int i = 0; i < after; ++i) v[T - after + i] = v[T - after + i] * (1.0f - step(i, after));
    return v;
}

// the pipeline's pixel value of a stored tile element: (clamp(v) + 1) * 0.5 in float32 (v already clamped), v held in
// BF16 or (the FP16 VAE) in FP16
inline float tile_value(uint16_t b, bool f16) {
    const float v = f16 ? f16_to_f32(b) : bits_to_float(static_cast<uint32_t>(b) << 16);
    return (v + 1.0f) * 0.5f;
}

template <typename F>
void parallel_for(int n, F&& fn) {
    const int nt = std::max(1, std::min<int>({static_cast<int>(std::thread::hardware_concurrency()), 16, n}));
    parallel_strided(n, nt, fn);  // an exception in a worker is rethrown here, not std::terminate
}

void put_pixel(srup_pixel_format fmt, uint8_t* row, int x, float r, float g, float b) {
    switch (fmt) {
        case SRUP_FORMAT_RGB8:
            row[3 * x] = to_u8(r), row[3 * x + 1] = to_u8(g), row[3 * x + 2] = to_u8(b);
            break;
        case SRUP_FORMAT_BGRA8:
            row[4 * x] = to_u8(b), row[4 * x + 1] = to_u8(g), row[4 * x + 2] = to_u8(r), row[4 * x + 3] = 255;
            break;
        default: {
            float* f = reinterpret_cast<float*>(row) + 3 * x;
            f[0] = r, f[1] = g, f[2] = b;
        }
    }
}

size_t format_bytes(srup_pixel_format fmt) {
    switch (fmt) {
        case SRUP_FORMAT_RGB8: return 3;
        case SRUP_FORMAT_BGRA8: return 4;
        case SRUP_FORMAT_RGB_F32: return 12;
    }
    throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown pixel format");
}

}  // namespace

uint8_t to_u8(float v) {
    // reference: tensor.mul(255).clamp(0, 255).to(uint8), i.e. truncation
    const float s = std::min(std::max(v * 255.0f, 0.0f), 255.0f);
    return static_cast<uint8_t>(s);
}

const float* window_table() {
    static const WindowTable t;
    return t.v;
}

int window_formula_mismatches(int T) {
    std::vector<float> gpu(T);
    blend_window_table(gpu.data(), T);
    std::vector<float> host(T);
    for (int i = 0; i < T; ++i) {
        const float a = (static_cast<float>(i) * 6.283185307179586f) / static_cast<float>(T);
        host[i] = 0.5f - 0.5f * static_cast<float>(std::cos(static_cast<double>(a)));
    }
    int bad = 0;
    for (int i = 0; i < T; ++i)
        if (std::memcmp(&gpu[i], &host[i], 4) != 0) ++bad;
    return bad;
}

int window_table_mismatches() {
    std::vector<float> gpu(kTileOut);
    blend_window_table(gpu.data(), kTileOut);
    int bad = 0;
    for (int i = 0; i < kTileOut; ++i)
        if (std::memcmp(&gpu[i], &window_table()[i], 4) != 0) ++bad;
    return bad;
}

Job::Job(const uint8_t* rgb, int W, int H, const srup_job_settings& s) : set_(s) {
    grid_ = make_grid(W, H, s.scale, s.overlap,
                      s.tiling == SRUP_TILING_GRID1024 ? Tiling::Grid1024
                      : s.tiling == SRUP_TILING_WHOLE  ? Tiling::Whole
                      : s.tiling == SRUP_TILING_AREA   ? Tiling::Area
                                                       : Tiling::Fitted);
    // (the grids' weights depend on which sides have a neighbour, not on how far it overlaps)
    const bool area = grid_.tiling == Tiling::Area;
    std::map<std::array<int, 3>, int> made;
    auto profile = [&](int T, int before, int after) {
        if (!area) before = before != 0, after = after != 0;
        const auto [it, fresh] = made.try_emplace({T, before, after}, static_cast<int>(profiles_.size()));
        if (fresh) {
            Profile p;
            p.w = area ? band_weights(T, before, after) : window_weights(T, !before, !after);
            p.hi = T;
            while (p.lo < p.hi && p.w[p.lo] == 0.0f) ++p.lo;
            while (p.hi > p.lo && p.w[p.hi - 1] == 0.0f) --p.hi;
            profiles_.push_back(std::move(p));
        }
        return it->second;
    };
    for (const Tile& t : grid_.tiles) weights_.push_back({profile(t.out.w, t.left, t.right), profile(t.out.h, t.top, t.bottom)});
    // planar float32 v / 255 (as the reference's NumPy conversion), replicate-padded to at least one tile
    std::vector<float> planar(static_cast<size_t>(3) * W * H);
    const size_t n = static_cast<size_t>(W) * H;
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) planar[c * n + i] = static_cast<float>(rgb[i * 3 + c]) / 255.0f;
    padded_ = pad_replicate(std::move(planar), H, W, grid_.Hp, grid_.Wp);
    tiles_.resize(grid_.count());
}

bool Job::has(int i) const {
    std::shared_lock lk(m_);
    return i >= 0 && i < static_cast<int>(tiles_.size()) && tiles_[i] != nullptr;
}

const uint16_t* Job::tile(int i) const {
    std::shared_lock lk(m_);
    return i >= 0 && i < static_cast<int>(tiles_.size()) ? tiles_[i].get() : nullptr;
}

void Job::store(int i, std::unique_ptr<uint16_t[]> t) {
    std::unique_lock lk(m_);
    if (tiles_[i]) return;  // tiles are immutable once stored
    tiles_[i] = std::move(t);
    done_.fetch_add(1);
}

bool Job::tiles_f16() const {
    std::lock_guard lk(binding_mutex);
    return binding.bound && binding.vae_precision == SRUP_VAE_FP16;
}

void Job::tile_pixels(int i, srup_pixel_format fmt, void* dst, size_t stride) const {
    if (i < 0 || i >= grid_.count()) throw ApiError(SRUP_E_INVALID_ARGUMENT, "tile index out of range");
    const size_t px = format_bytes(fmt);
    const int tw = grid_.output_rect(i).w, th = grid_.output_rect(i).h;
    if (!dst || stride < px * tw) throw ApiError(SRUP_E_INVALID_ARGUMENT, "destination or stride too small");
    const uint16_t* t = tile(i);
    if (!t) throw ApiError(SRUP_E_TILES_MISSING, "tile " + std::to_string(i) + " is not computed");
    const size_t n = grid_.pixels(i);
    const bool f16 = tiles_f16();
    parallel_for(th, [&](int y) {
        uint8_t* row = static_cast<uint8_t*>(dst) + static_cast<size_t>(y) * stride;
        for (int x = 0; x < tw; ++x) {
            const size_t o = static_cast<size_t>(y) * tw + x;
            put_pixel(fmt, row, x, tile_value(t[o], f16), tile_value(t[n + o], f16), tile_value(t[2 * n + o], f16));
        }
    });
}

void Job::blend(const srup_blend_options& o, CancelFlag cancel) const {
    const Grid& g = grid_;
    const size_t px = format_bytes(o.format);
    Rect r{o.region.x, o.region.y, o.region.width, o.region.height};
    if (r.w == 0 || r.h == 0) r = Rect{0, 0, g.outW, g.outH};
    // (in 64 bits: a region from the caller can be near INT_MAX)
    if (r.x < 0 || r.y < 0 || r.w < 0 || r.h < 0 || static_cast<int64_t>(r.x) + r.w > g.outW ||
        static_cast<int64_t>(r.y) + r.h > g.outH)
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "region outside the result");
    if (!o.pixels || o.stride < px * r.w) throw ApiError(SRUP_E_INVALID_ARGUMENT, "destination or stride too small");
    if (o.coverage && o.coverage_stride < static_cast<size_t>(r.w))
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "coverage stride too small");
    if (o.mode != SRUP_BLEND_FINAL && o.mode != SRUP_BLEND_PARTIAL)
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown blend mode");
    if (o.layer != SRUP_LAYER_MODEL && o.layer != SRUP_LAYER_BICUBIC)
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown layer");
    const bool partial = o.mode == SRUP_BLEND_PARTIAL;
    const bool bicubic = o.layer == SRUP_LAYER_BICUBIC;
    if (hold_ && !bicubic) {
        std::vector<Rect> tiles(g.count());
        for (int i = 0; i < g.count(); ++i) tiles[i] = g.visible_rect(i);
        hold_->measure(tiles, [this](int i) { return has(i); },
                       [&](const Rect& part, const RowSink& sink) { blend_rows(part, true, false, cancel, sink); });
        const std::shared_ptr<const ColorHold::Now> now = hold_->now();
        blend_out(o, r, cancel, [&](int y, float* rgb, const uint8_t* any) { hold_->row(*now, y, r.x, r.w, any, rgb); });
        return;
    }
    bool flash = false;
    {
        std::lock_guard lk(binding_mutex);
        flash = binding.bound && binding.transformer.variant == SRUP_VARIANT_FLASH;
    }
    // (a whole picture's one tile has had the wavelet step on the device: flash_pipeline.h)
    if (flash && !bicubic && g.tiling != Tiling::Whole) {
        // partial: only where every tile the step reads is present
        bool complete = true;
        for (int i = 0; partial && i < g.count(); ++i) {
            const Rect& t = g.output_rect(i);
            if (t.x < r.x + r.w + kWaveletReach && t.x + t.w > r.x - kWaveletReach && t.y < r.y + r.h + kWaveletReach &&
                t.y + t.h > r.y - kWaveletReach && !has(i))
                complete = false;
        }
        if (complete) {
            blend_wavelet(o, r, cancel);
            return;
        }
    }
    blend_out(o, r, cancel, {});
}

void Job::blend_out(const srup_blend_options& o, const Rect& r, CancelFlag cancel,
                    const std::function<void(int y, float* rgb, const uint8_t* any)>& alter) const {
    blend_rows(r, o.mode == SRUP_BLEND_PARTIAL, o.layer == SRUP_LAYER_BICUBIC, cancel, [&](int y, const float* v, const uint8_t* any) {
        std::vector<float> altered;
        if (alter) {
            altered.assign(v, v + static_cast<size_t>(3) * r.w);
            alter(y, altered.data(), any);
            v = altered.data();
        }
        uint8_t* row = static_cast<uint8_t*>(o.pixels) + static_cast<size_t>(y - r.y) * o.stride;
        uint8_t* cov = o.coverage ? o.coverage + static_cast<size_t>(y - r.y) * o.coverage_stride : nullptr;
        for (int j = 0; j < r.w; ++j) {
            if (!any[j]) {
                if (cov) cov[j] = 0;
                continue;
            }
            put_pixel(o.format, row, j, v[3 * j], v[3 * j + 1], v[3 * j + 2]);
            if (cov) cov[j] = 1;
        }
    });
}

// Flash's final blend, and a partial one with every tile present: in bands of output rows, the blend of the band grown
// by the wavelet step's reach (31 px, less at the picture's edges), the whole-picture bicubic enlargement of the same
// rectangle, the wavelet step, and the band's own pixels written. Float until put_pixel.
void Job::blend_wavelet(const srup_blend_options& o, const Rect& r, CancelFlag cancel) const {
    const Grid& g = grid_;
    constexpr int kBand = 512;
    const int x0 = std::max(0, r.x - kWaveletReach), x1 = std::min(g.outW, r.x + r.w + kWaveletReach);
    const int w = x1 - x0;
    std::vector<float> sr, ref;
    for (int by = r.y; by < r.y + r.h; by += kBand) {
        check_cancel(cancel);
        const int by1 = std::min(r.y + r.h, by + kBand);
        const int y0 = std::max(0, by - kWaveletReach), y1 = std::min(g.outH, by1 + kWaveletReach);
        const int h = y1 - y0;
        const size_t plane = static_cast<size_t>(h) * w;
        sr.assign(3 * plane, 0.0f);
        ref.resize(3 * plane);
        blend_rows(Rect{x0, y0, w, h}, false, false, cancel, [&](int y, const float* v, const uint8_t*) {
            const size_t off = static_cast<size_t>(y - y0) * w;
            for (int j = 0; j < w; ++j)
                for (int c = 0; c < 3; ++c) sr[c * plane + off + j] = v[3 * j + c];
        });
        check_cancel(cancel);
        bicubic_region(padded_.data(), g.Hp, g.Wp, g.H, g.W, g.scale, x0, y0, w, h, ref.data());
        wavelet_correct(sr.data(), ref.data(), w, h);
        parallel_for(by1 - by, [&](int k) {
            const int y = by + k;
            uint8_t* row = static_cast<uint8_t*>(o.pixels) + static_cast<size_t>(y - r.y) * o.stride;
            uint8_t* cov = o.coverage ? o.coverage + static_cast<size_t>(y - r.y) * o.coverage_stride : nullptr;
            const size_t off = static_cast<size_t>(y - y0) * w + (r.x - x0);
            for (int j = 0; j < r.w; ++j) {
                put_pixel(o.format, row, j, sr[off + j], sr[plane + off + j], sr[2 * plane + off + j]);
                if (cov) cov[j] = 1;
            }
        });
    }
}

void Job::blend_rows(const Rect& r, bool partial, bool bicubic, CancelFlag cancel, const RowSink& sink) const {
    const Grid& g = grid_;
    // Area's weights add up to 1 where every tile is there, and are 0 over much of an overlap; the grids' are divided by
    // their sum, and every tile takes part in it with whatever weight it has.
    const bool area = g.tiling == Tiling::Area;
    std::vector<int> covering;  // the tiles that cover the region, by index
    for (int i = 0; i < g.count(); ++i) {
        const Rect& t = g.output_rect(i);
        if (t.x < r.x + r.w && t.x + t.w > r.x && t.y < r.y + r.h && t.y + t.h > r.y) covering.push_back(i);
    }

    // which of them are present; the final blend needs all
    const bool f16 = tiles_f16();
    std::vector<const uint16_t*> stored(g.count(), nullptr);
    {
        std::shared_lock lk(m_);
        for (const int i : covering) stored[i] = tiles_[i].get();
    }
    auto present = [&](int idx) { return bicubic ? (!partial || stored[idx] != nullptr) : stored[idx] != nullptr; };
    if (!partial) {
        const auto missing = std::count_if(covering.begin(), covering.end(), [&](int i) { return !present(i); });
        if (missing)
            throw ApiError(SRUP_E_TILES_MISSING, std::to_string(missing) + " tile(s) covering the region are not computed");
    }

    // Bands of output rows over which the set of covering tiles does not change; bicubic tiles are computed for one
    // band's tiles at a time.
    std::vector<int> cuts{r.y, r.y + r.h};
    for (const int i : covering)
        for (int e : {g.output_rect(i).y, g.output_rect(i).y + g.output_rect(i).h})
            if (e > r.y && e < r.y + r.h) cuts.push_back(e);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

    std::map<int, std::vector<float>> bic;  // bicubic tiles of the current band (planar float32 [3, h, w])
    for (size_t b = 0; b + 1 < cuts.size(); ++b) {
        check_cancel(cancel);
        const int y0 = cuts[b], y1 = cuts[b + 1];
        std::vector<int> here;
        for (const int i : covering)
            if (g.output_rect(i).y < y1 && g.output_rect(i).y + g.output_rect(i).h > y0) here.push_back(i);
        if (bicubic) {
            std::map<int, std::vector<float>> next;
            for (const int idx : here) {
                if (!present(idx)) continue;
                auto it = bic.find(idx);
                if (it != bic.end()) {
                    next[idx] = std::move(it->second);
                    continue;
                }
                const Rect in = g.input_rect(idx), &out = g.output_rect(idx);
                std::vector<float> t(3 * g.pixels(idx));
                bicubic_tile(padded_.data(), g.Hp, g.Wp, in.y, in.x, in.w, in.h, out.w, out.h, t.data());
                next[idx] = std::move(t);
                check_cancel(cancel);
            }
            bic = std::move(next);
        }
        parallel_for(y1 - y0, [&](int k) {
            if (cancel_requested(cancel)) return;
            const int y = y0 + k;
            const int w = r.w;
            std::vector<float> acc(3 * static_cast<size_t>(w), 0.0f), ws(w, 0.0f), first(3 * static_cast<size_t>(w));
            std::vector<uint8_t> any(w, 0), complete(w, 1);
            for (const int idx : here) {
                const Rect& t = g.output_rect(idx);
                const Profile &px = profiles_[weights_[idx].x], &py = profiles_[weights_[idx].y];
                const int ty = y - t.y;
                const float hy = py.w[ty];
                int xa = std::max(r.x, t.x), xb = std::min(r.x + r.w, t.x + t.w);
                const bool there = present(idx);
                if (area && (!partial || !there)) {  // only where it weighs something
                    if (hy == 0.0f) continue;
                    xa = std::max(xa, t.x + px.lo), xb = std::min(xb, t.x + px.hi);
                }
                if (!there) {
                    for (int x = xa; x < xb; ++x) complete[x - r.x] = 0;
                    continue;
                }
                const size_t n = g.pixels(idx), row_off = static_cast<size_t>(ty) * t.w;
                const uint16_t* st = bicubic ? nullptr : stored[idx];
                const float* bt = bicubic ? bic.find(idx)->second.data() : nullptr;
                for (int x = xa; x < xb; ++x) {
                    const int tx = x - t.x;
                    const float hx = px.w[tx];
                    const float wgt = hy * hx;
                    const size_t e = row_off + tx;
                    float v[3];
                    for (int c = 0; c < 3; ++c) v[c] = bicubic ? bt[c * n + e] : tile_value(st[c * n + e], f16);
                    const int j = x - r.x;
                    if (!any[j]) {
                        any[j] = 1;
                        first[3 * j] = v[0], first[3 * j + 1] = v[1], first[3 * j + 2] = v[2];
                    }
                    for (int c = 0; c < 3; ++c) {
                        const float prod = v[c] * wgt;
                        acc[3 * j + c] = acc[3 * j + c] + prod;
                    }
                    ws[j] = ws[j] + wgt;
                }
            }
            // the blended row, in place of the sums (interleaved RGB; `any` marks the pixels a present tile covers)
            for (int j = 0; j < w; ++j) {
                if (!any[j]) continue;
                if (partial && ws[j] == 0.0f && !complete[j]) {
                    // next to a missing neighbour, where a tile weighs nothing: the tile's own value
                    for (int c = 0; c < 3; ++c) acc[3 * j + c] = first[3 * j + c];
                } else if (!area || !complete[j]) {
                    // (the GPU blend and the reference divide by at least 1e-6, which darkens the pixels that weigh less)
                    const float d = ws[j] > 0.0f ? ws[j] : 1e-6f;
                    for (int c = 0; c < 3; ++c) acc[3 * j + c] = acc[3 * j + c] / d;
                }
            }
            sink(y, acc.data(), any.data());
        });
        check_cancel(cancel);
    }
}

}  // namespace srup
