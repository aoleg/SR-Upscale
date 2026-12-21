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

// The bicubic layer of a whole-picture job: PyTorch's CUDA upsample_bicubic2d (A = -0.75, align_corners = false,
// scale factor s, as the reference's GPU interpolation), clamped to [0, 1]. Written with the CUDA kernel's operations;
// the GPU may fuse some into multiply-adds, so a value can differ from the GPU's in its last bit.
float cubic1(float x) {
    const float A = -0.75f;
    return ((A + 2) * x - (A + 3)) * x * x + 1;
}
float cubic2(float x) {
    const float A = -0.75f;
    return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
}
struct Cubic {
    int idx[4];
    float w[4];
};
// the taps of output position o along a side of n input pixels at scale s
Cubic cubic_at(int o, int n, int s) {
    const float real = (1.0f / static_cast<float>(s)) * (static_cast<float>(o) + 0.5f) - 0.5f;
    const int i = static_cast<int>(std::floor(real));
    const float t = real - static_cast<float>(i);
    const float u = 1.0f - t;
    Cubic c;
    c.w[0] = cubic2(t + 1.0f), c.w[1] = cubic1(t), c.w[2] = cubic1(u), c.w[3] = cubic2(u + 1.0f);
    for (int k = 0; k < 4; ++k) c.idx[k] = std::min(std::max(i - 1 + k, 0), n - 1);
    return c;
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
    grid_ = s.whole_picture ? make_grid_whole(W, H, s.scale) : make_grid(W, H, s.scale, s.overlap);
    // planar float32 v / 255 (as the reference's NumPy conversion), replicate-padded to at least one tile
    std::vector<float> planar(static_cast<size_t>(3) * W * H);
    const size_t n = static_cast<size_t>(W) * H;
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) planar[c * n + i] = static_cast<float>(rgb[i * 3 + c]) / 255.0f;
    if (grid_.whole) {
        padded_ = std::move(planar);  // the whole picture is upscaled first and padded on the device
    } else {
        int Hp = 0, Wp = 0;
        padded_ = pad_to_min_tile(std::move(planar), H, W, grid_.lq, Hp, Wp);
        tiles_.resize(grid_.count());
    }
}

bool Job::has(int i) const {
    std::shared_lock lk(m_);
    if (grid_.whole) return i == 0 && whole_ != nullptr;
    return i >= 0 && i < static_cast<int>(tiles_.size()) && tiles_[i] != nullptr;
}

const uint16_t* Job::tile(int i) const {
    std::shared_lock lk(m_);
    return i >= 0 && i < static_cast<int>(tiles_.size()) ? tiles_[i].get() : nullptr;
}

const float* Job::whole() const {
    std::shared_lock lk(m_);
    return whole_.get();
}

void Job::store_whole(std::unique_ptr<float[]> px) {
    std::unique_lock lk(m_);
    if (whole_) return;  // immutable once stored
    whole_ = std::move(px);
    done_.fetch_add(1);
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
    if (grid_.whole) {
        if (!dst || stride < px * grid_.outW)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "destination or stride too small");
        const float* w = whole();
        if (!w) throw ApiError(SRUP_E_TILES_MISSING, "the picture is not computed");
        const size_t n = static_cast<size_t>(grid_.outW) * grid_.outH;
        parallel_for(grid_.outH, [&](int y) {
            uint8_t* row = static_cast<uint8_t*>(dst) + static_cast<size_t>(y) * stride;
            for (int x = 0; x < grid_.outW; ++x) {
                const size_t o = static_cast<size_t>(y) * grid_.outW + x;
                put_pixel(fmt, row, x, w[o], w[n + o], w[2 * n + o]);
            }
        });
        return;
    }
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
    if (g.whole) {
        blend_whole(o, r.x, r.y, r.w, r.h, partial, bicubic, cancel);
        return;
    }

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
                    const float* bt = bicubic ? bic.find(idx)->second.data() : nullptr;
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

void Job::blend_whole(const srup_blend_options& o, int rx, int ry, int rw, int rh, bool partial, bool bicubic,
                      CancelFlag cancel) const {
    const Grid& g = grid_;
    const float* w = whole();
    // as for tiles: the bicubic layer of the final blend needs no computed picture, of the partial blend it does
    if (!(bicubic ? (!partial || w) : w)) {
        if (!partial) throw ApiError(SRUP_E_TILES_MISSING, "the picture is not computed");
        if (o.coverage)
            for (int y = 0; y < rh; ++y) std::memset(o.coverage + static_cast<size_t>(y) * o.coverage_stride, 0, rw);
        return;
    }
    const size_t n = static_cast<size_t>(g.outW) * g.outH;
    std::vector<Cubic> cx;
    if (bicubic && g.scale != 1) {
        cx.resize(rw);
        for (int j = 0; j < rw; ++j) cx[j] = cubic_at(rx + j, g.W, g.scale);
    }
    const size_t plane = static_cast<size_t>(g.W) * g.H;
    parallel_for(rh, [&](int k) {
        if (cancel_requested(cancel)) return;
        const int y = ry + k;
        uint8_t* row = static_cast<uint8_t*>(o.pixels) + static_cast<size_t>(k) * o.stride;
        if (o.coverage) std::memset(o.coverage + static_cast<size_t>(k) * o.coverage_stride, 1, rw);
        if (!bicubic) {
            for (int j = 0; j < rw; ++j) {
                const size_t e = static_cast<size_t>(y) * g.outW + rx + j;
                put_pixel(o.format, row, j, w[e], w[n + e], w[2 * n + e]);
            }
            return;
        }
        auto clamp01 = [](float v) { return std::min(std::max(v, 0.0f), 1.0f); };
        if (g.scale == 1) {
            for (int j = 0; j < rw; ++j) {
                const size_t e = static_cast<size_t>(y) * g.W + rx + j;
                put_pixel(o.format, row, j, clamp01(padded_[e]), clamp01(padded_[plane + e]),
                          clamp01(padded_[2 * plane + e]));
            }
            return;
        }
        const Cubic cy = cubic_at(y, g.H, g.scale);
        for (int j = 0; j < rw; ++j) {
            const Cubic& c = cx[j];
            float v[3];
            for (int ch = 0; ch < 3; ++ch) {
                const float* p = padded_.data() + ch * plane;
                float co[4];
                for (int a = 0; a < 4; ++a) {
                    const float* src = p + static_cast<size_t>(cy.idx[a]) * g.W;
                    co[a] = src[c.idx[0]] * c.w[0] + src[c.idx[1]] * c.w[1] + src[c.idx[2]] * c.w[2] +
                            src[c.idx[3]] * c.w[3];
                }
                v[ch] = clamp01(co[0] * cy.w[0] + co[1] * cy.w[1] + co[2] * cy.w[2] + co[3] * cy.w[3]);
            }
            put_pixel(o.format, row, j, v[0], v[1], v[2]);
        }
    });
    check_cancel(cancel);
}

}  // namespace srup
