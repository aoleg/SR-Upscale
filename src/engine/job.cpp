#include "job.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>

#include "api_internal.h"
#include "parallel.h"
#include "upscale_kernels.h"
#include "upscaler.h"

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

// hann(i, T, first_half_one, second_half_one) of the blend kernel, from the table
inline float window(int i, bool first_one, bool second_one) {
    static const WindowTable t;
    if (i < kTileOut / 2 && first_one) return 1.0f;
    if (i >= kTileOut / 2 && second_one) return 1.0f;
    return t.v[i];
}

// the pipeline's pixel value of a stored tile element: (clamp(v) + 1) * 0.5 in float32 (v already clamped)
inline float tile_value(uint16_t b) {
    const float v = bits_to_float(static_cast<uint32_t>(b) << 16);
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

int window_table_mismatches() {
    std::vector<float> gpu(kTileOut);
    blend_window_table(gpu.data(), kTileOut);
    int bad = 0;
    for (int i = 0; i < kTileOut; ++i)
        if (std::memcmp(&gpu[i], &window_table()[i], 4) != 0) ++bad;
    return bad;
}

Job::Job(const uint8_t* rgb, int W, int H, const srup_job_settings& s) : set_(s) {
    grid_ = make_grid(W, H, s.scale, s.overlap, s.tiling == SRUP_TILING_GRID1024 ? Tiling::Grid1024 : Tiling::Fitted);
    // planar float32 v / 255 (as the reference's NumPy conversion), replicate-padded to at least one tile
    std::vector<float> planar(static_cast<size_t>(3) * W * H);
    const size_t n = static_cast<size_t>(W) * H;
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) planar[c * n + i] = static_cast<float>(rgb[i * 3 + c]) / 255.0f;
    int Hp = 0, Wp = 0;
    padded_ = pad_to_min_tile(std::move(planar), H, W, grid_.lq, Hp, Wp);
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

void Job::tile_pixels(int i, srup_pixel_format fmt, void* dst, size_t stride) const {
    if (i < 0 || i >= grid_.count()) throw ApiError(SRUP_E_INVALID_ARGUMENT, "tile index out of range");
    const size_t px = format_bytes(fmt);
    if (!dst || stride < px * kTileOut) throw ApiError(SRUP_E_INVALID_ARGUMENT, "destination or stride too small");
    const uint16_t* t = tile(i);
    if (!t) throw ApiError(SRUP_E_TILES_MISSING, "tile " + std::to_string(i) + " is not computed");
    const size_t n = static_cast<size_t>(kTileOut) * kTileOut;
    parallel_for(kTileOut, [&](int y) {
        uint8_t* row = static_cast<uint8_t*>(dst) + static_cast<size_t>(y) * stride;
        for (int x = 0; x < kTileOut; ++x) {
            const size_t o = static_cast<size_t>(y) * kTileOut + x;
            put_pixel(fmt, row, x, tile_value(t[o]), tile_value(t[n + o]), tile_value(t[2 * n + o]));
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

    // tiles covering the region along each axis (output coordinates)
    auto covering = [](const std::vector<int>& pos, int scale, int a, int b) {
        std::vector<int> v;
        for (int i = 0; i < static_cast<int>(pos.size()); ++i)
            if (pos[i] * scale < b && pos[i] * scale + kTileOut > a) v.push_back(i);
        return v;
    };
    const std::vector<int> rows = covering(g.tops, g.scale, r.y, r.y + r.h);
    const std::vector<int> cols = covering(g.lefts, g.scale, r.x, r.x + r.w);

    // which covering tiles are present; the final blend needs all of them
    std::vector<const uint16_t*> stored(g.count(), nullptr);
    {
        std::shared_lock lk(m_);
        for (int ri : rows)
            for (int ci : cols) stored[ri * g.cols() + ci] = tiles_[ri * g.cols() + ci].get();
    }
    auto present = [&](int idx) { return bicubic ? (!partial || stored[idx] != nullptr) : stored[idx] != nullptr; };
    if (!partial) {
        int missing = 0;
        for (int ri : rows)
            for (int ci : cols)
                if (!present(ri * g.cols() + ci)) ++missing;
        if (missing)
            throw ApiError(SRUP_E_TILES_MISSING, std::to_string(missing) + " tile(s) covering the region are not computed");
    }

    // Bands of output rows over which the set of covering tile rows does not change; bicubic tiles are computed for
    // one band's tile rows at a time.
    std::vector<int> cuts{r.y, r.y + r.h};
    for (int ri : rows)
        for (int e : {g.tops[ri] * g.scale, g.tops[ri] * g.scale + kTileOut})
            if (e > r.y && e < r.y + r.h) cuts.push_back(e);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

    std::map<int, std::vector<float>> bic;  // bicubic tiles of the current band (planar float32 [3, T, T])
    const size_t n = static_cast<size_t>(kTileOut) * kTileOut;
    for (size_t b = 0; b + 1 < cuts.size(); ++b) {
        check_cancel(cancel);
        const int y0 = cuts[b], y1 = cuts[b + 1];
        std::vector<int> brows;
        for (int ri : rows)
            if (g.tops[ri] * g.scale < y1 && g.tops[ri] * g.scale + kTileOut > y0) brows.push_back(ri);
        if (bicubic) {
            std::map<int, std::vector<float>> next;
            for (int ri : brows)
                for (int ci : cols) {
                    const int idx = ri * g.cols() + ci;
                    if (!present(idx)) continue;
                    auto it = bic.find(idx);
                    if (it != bic.end()) {
                        next[idx] = std::move(it->second);
                        continue;
                    }
                    std::vector<float> t(3 * n);
                    bicubic_tile(padded_.data(), g.Hp, g.Wp, g.tops[ri], g.lefts[ci], g.lq, kTileOut, t.data());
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
            for (int ri : brows) {
                const int ty = y - g.tops[ri] * g.scale;
                const float hy = window(ty, ri == 0, ri + 1 == g.rows());
                for (int ci : cols) {
                    const int idx = ri * g.cols() + ci;
                    const int left = g.lefts[ci] * g.scale;
                    const int xa = std::max(r.x, left), xb = std::min(r.x + r.w, left + kTileOut);
                    if (!present(idx)) {
                        for (int x = xa; x < xb; ++x) complete[x - r.x] = 0;
                        continue;
                    }
                    const size_t row_off = static_cast<size_t>(ty) * kTileOut;
                    const uint16_t* st = bicubic ? nullptr : stored[idx];
                    const float* bt = bicubic ? bic[idx].data() : nullptr;
                    for (int x = xa; x < xb; ++x) {
                        const int tx = x - left;
                        const float hx = window(tx, ci == 0, ci + 1 == g.cols());
                        const float wgt = hy * hx;
                        const size_t e = row_off + tx;
                        float v[3];
                        for (int c = 0; c < 3; ++c) v[c] = bicubic ? bt[c * n + e] : tile_value(st[c * n + e]);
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
            }
            uint8_t* row = static_cast<uint8_t*>(o.pixels) + static_cast<size_t>(y - r.y) * o.stride;
            uint8_t* cov = o.coverage ? o.coverage + static_cast<size_t>(y - r.y) * o.coverage_stride : nullptr;
            for (int j = 0; j < w; ++j) {
                if (!any[j]) {
                    if (cov) cov[j] = 0;
                    continue;
                }
                float out[3];
                if (partial && ws[j] == 0.0f && !complete[j]) {
                    // a tile's first row or column next to a missing neighbour: the tile's own value
                    out[0] = first[3 * j], out[1] = first[3 * j + 1], out[2] = first[3 * j + 2];
                } else {
                    const float d = std::max(ws[j], 1e-6f);
                    for (int c = 0; c < 3; ++c) out[c] = acc[3 * j + c] / d;
                }
                put_pixel(o.format, row, j, out[0], out[1], out[2]);
                if (cov) cov[j] = 1;
            }
        });
        check_cancel(cancel);
    }
}

}  // namespace srup
