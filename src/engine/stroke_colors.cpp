#include "stroke_colors.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "cielab.h"

namespace srup {

namespace {

// Threads that wait between the many short loops here; starting them for each would take longer than the loops.
class Crew {
public:
    Crew() {
        const int n = static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)) - 1;
        threads_.reserve(n);
        try {
            for (int k = 0; k < n; ++k) threads_.emplace_back([this, k] { work(k + 1); });
        } catch (...) {  // fewer do it too
        }
        size_ = static_cast<int>(threads_.size()) + 1;
    }
    ~Crew() {
        {
            std::lock_guard lk(m_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : threads_) t.join();
    }
    Crew(const Crew&) = delete;
    Crew& operator=(const Crew&) = delete;

    // fn(from, to) for parts of [0, n), all at the same time; what a part computes must not depend on where it begins.
    template <typename F>
    void parts(int n, F&& fn) {
        const std::function<void(int)> job = [&](int k) {
            const int a = static_cast<int>(static_cast<long long>(n) * k / size_), b = static_cast<int>(static_cast<long long>(n) * (k + 1) / size_);
            if (a < b) fn(a, b);
        };
        if (size_ == 1) return job(0);
        {
            std::lock_guard lk(m_);
            job_ = &job, left_ = size_ - 1, first_ = nullptr, ++round_;
        }
        wake_.notify_all();
        std::exception_ptr mine;
        try {
            job(0);
        } catch (...) {
            mine = std::current_exception();
        }
        std::unique_lock lk(m_);
        done_.wait(lk, [&] { return left_ == 0; });
        job_ = nullptr;
        if (!mine) mine = first_;
        lk.unlock();
        if (mine) std::rethrow_exception(mine);
    }

private:
    void work(int k) {
        unsigned long long seen = 0;
        std::unique_lock lk(m_);
        for (;;) {
            wake_.wait(lk, [&] { return stop_ || round_ != seen; });
            if (stop_) return;
            seen = round_;
            const auto* job = job_;
            const bool in = k < size_;
            lk.unlock();
            std::exception_ptr e;
            try {
                if (in && job) (*job)(k);
            } catch (...) {
                e = std::current_exception();
            }
            lk.lock();
            if (e && !first_) first_ = e;
            if (in && --left_ == 0) done_.notify_one();
        }
    }
    std::vector<std::thread> threads_;
    int size_ = 1;
    std::mutex m_;
    std::condition_variable wake_, done_;
    const std::function<void(int)>* job_ = nullptr;
    int left_ = 0;
    unsigned long long round_ = 0;
    bool stop_ = false;
    std::exception_ptr first_;
};

float fade(float v, float lo, float hi) {
    const float t = std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Memory of the planes: dozens of the same size, one after the other. While a PlanePool lives on this thread, what one leaves is the next one's: new
// pages cost more than most of the loops here.
class PlanePool {
public:
    PlanePool() : before_(current) { current = this; }
    ~PlanePool() {
        current = before_;
        for (auto& [bytes, p] : free_) ::operator delete(p);
    }
    PlanePool(const PlanePool&) = delete;
    PlanePool& operator=(const PlanePool&) = delete;

    static void* take(size_t bytes) {
        if (current && bytes >= kLeast)
            for (auto& f : current->free_)
                if (f.first == bytes) {
                    void* const p = f.second;
                    f = current->free_.back();
                    current->free_.pop_back();
                    return p;
                }
        return ::operator new(bytes);
    }
    static void give(void* p, size_t bytes) noexcept {
        if (current && bytes >= kLeast && current->free_.size() < kMost) try {
                current->free_.emplace_back(bytes, p);
                return;
            } catch (...) {
            }
        ::operator delete(p);
    }

private:
    static constexpr size_t kLeast = 1 << 16, kMost = 24;
    static inline thread_local PlanePool* current = nullptr;
    PlanePool* before_;
    std::vector<std::pair<size_t, void*>> free_;
};
template <typename T>
struct Pooled {
    using value_type = T;
    Pooled() = default;
    template <typename U>
    Pooled(const Pooled<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(PlanePool::take(n * sizeof(T))); }
    void deallocate(T* p, size_t n) noexcept { PlanePool::give(p, n * sizeof(T)); }
    template <typename U>
    void construct(U* p) noexcept {  // Plane(n) is not filled: who makes one writes all of it
        ::new (static_cast<void*>(p)) U;
    }
    template <typename U, typename... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
    template <typename U>
    bool operator==(const Pooled<U>&) const { return true; }
};
using Plane = std::vector<float, Pooled<float>>;
using Stored = std::vector<float>;  // what lives longer
constexpr int kStrip = 64;          // columns done together going down

float unit(float v) { return v >= 0 ? std::min(v, 1.0f) : 0.0f; }  // (not a number: 0)

struct Field {
    int w, h;
    Crew& crew;

    size_t size() const { return static_cast<size_t>(w) * h; }

    template <typename F>
    void each(F&& fn) const {  // fn(pixel)
        crew.parts(h, [&](int y0, int y1) {
            for (size_t i = static_cast<size_t>(y0) * w, n = static_cast<size_t>(y1) * w; i < n; ++i) fn(i);
        });
    }
    template <typename P = Plane, typename F>
    P make(F&& fn) const {
        P p(size());
        each([&](size_t i) { p[i] = fn(i); });
        return p;
    }
    // The sum of fn(pixel): row by row, so that it does not depend on the threads.
    template <typename F>
    double sum(F&& fn) const {
        std::vector<double> rows(h);
        crew.parts(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                double s = 0;
                for (size_t i = static_cast<size_t>(y) * w, n = i + w; i < n; ++i) s += fn(i);
                rows[y] = s;
            }
        });
        double s = 0;
        for (const double r : rows) s += r;
        return s;
    }
    // The pixels that fn holds for, in their order.
    template <typename F>
    std::vector<int> where(F&& fn) const {
        std::vector<std::vector<int>> rows((h + kStrip - 1) / kStrip);
        crew.parts(static_cast<int>(rows.size()), [&](int s0, int s1) {
            for (int s = s0; s < s1; ++s)
                for (size_t i = static_cast<size_t>(s) * kStrip * w, n = static_cast<size_t>(std::min(h, (s + 1) * kStrip)) * w; i < n; ++i)
                    if (fn(i)) rows[s].push_back(static_cast<int>(i));
        });
        std::vector<int> r;
        for (const auto& row : rows) r.insert(r.end(), row.begin(), row.end());
        return r;
    }

    // Mean of the (2 r + 1)^2 pixels around each, of those that exist.
    Plane box(const Plane& in, int r) const {
        Plane mid(size()), out(size());
        crew.parts(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const float* s = in.data() + static_cast<size_t>(y) * w;
                float* d = mid.data() + static_cast<size_t>(y) * w;
                double sum = 0;
                for (int x = 0; x < std::min(r, w); ++x) sum += s[x];
                for (int x = 0; x < w; ++x) {
                    if (x + r < w) sum += s[x + r];
                    if (x - r - 1 >= 0) sum -= s[x - r - 1];
                    d[x] = static_cast<float>(sum / (std::min(w - 1, x + r) - std::max(0, x - r) + 1));
                }
            }
        });
        crew.parts((w + kStrip - 1) / kStrip, [&](int s0, int s1) {
            for (int i = s0; i < s1; ++i) {
                const int x0 = i * kStrip, n = std::min(kStrip, w - x0);
                double sum[kStrip] = {};
                for (int y = 0; y < std::min(r, h); ++y)
                    for (int x = 0; x < n; ++x) sum[x] += mid[static_cast<size_t>(y) * w + x0 + x];
                for (int y = 0; y < h; ++y) {
                    if (y + r < h)
                        for (int x = 0; x < n; ++x) sum[x] += mid[static_cast<size_t>(y + r) * w + x0 + x];
                    if (y - r - 1 >= 0)
                        for (int x = 0; x < n; ++x) sum[x] -= mid[static_cast<size_t>(y - r - 1) * w + x0 + x];
                    const double count = std::min(h - 1, y + r) - std::max(0, y - r) + 1;
                    for (int x = 0; x < n; ++x) out[static_cast<size_t>(y) * w + x0 + x] = static_cast<float>(sum[x] / count);
                }
            }
        });
        return out;
    }

    // The highest value within r pixels, across and down (van Herk: three comparisons a pixel, however wide).
    Plane widest(const Plane& in, int r) const {
        Plane mid(size()), out(size());
        crew.parts(h, [&](int y0, int y1) {
            Plane room(2 * (static_cast<size_t>(w) + 2 * r));
            for (int y = y0; y < y1; ++y) highest<1>(in.data() + static_cast<size_t>(y) * w, 1, w, r, 1, room, mid.data() + static_cast<size_t>(y) * w);
        });
        crew.parts((w + kStrip - 1) / kStrip, [&](int s0, int s1) {
            Plane room(2 * (static_cast<size_t>(h) + 2 * r) * kStrip);
            for (int s = s0; s < s1; ++s) {
                const int x0 = s * kStrip, n = std::min(kStrip, w - x0);
                highest<kStrip>(mid.data() + x0, w, h, r, n, room, out.data() + x0);
            }
        });
        return out;
    }
    Plane narrowest(const Plane& in, int r) const {
        const Plane p = widest(make([&](size_t i) { return -in[i]; }), r);
        return make([&](size_t i) { return -p[i]; });
    }

    // Gaussian of the width sigma; a wide one at a half or a quarter of the size.
    Plane gauss(const Plane& in, double sigma) const {
        const int q = sigma < 6 ? 1 : sigma < 14 ? 2 : 4;
        if (q == 1) return blurred(in, sigma);
        const Field small{(w + q - 1) / q, (h + q - 1) / q, crew};
        Plane s(small.size());
        crew.parts(small.h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y)
                for (int x = 0; x < small.w; ++x) {
                    float sum = 0;
                    int n = 0;
                    for (int v = y * q; v < std::min(h, (y + 1) * q); ++v)
                        for (int u = x * q; u < std::min(w, (x + 1) * q); ++u) sum += in[static_cast<size_t>(v) * w + u], ++n;
                    s[static_cast<size_t>(y) * small.w + x] = sum / n;
                }
        });
        s = small.blurred(s, sigma / q);
        Plane out(size());
        const auto at = [](int i, int from, int to, int& i0, int& i1, float& f) {
            const float v = std::max(0.0f, (i + 0.5f) * from / to - 0.5f);
            i0 = std::min(static_cast<int>(v), from - 1), i1 = std::min(i0 + 1, from - 1), f = v - i0;
        };
        struct Column {
            int i0, i1;
            float f;
        };
        std::vector<Column> cols(w);
        for (int x = 0; x < w; ++x) at(x, small.w, w, cols[x].i0, cols[x].i1, cols[x].f);
        crew.parts(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                int v0, v1;
                float g;
                at(y, small.h, h, v0, v1, g);
                const float *u = s.data() + static_cast<size_t>(v0) * small.w, *d = s.data() + static_cast<size_t>(v1) * small.w;
                float* o = out.data() + static_cast<size_t>(y) * w;
                for (int x = 0; x < w; ++x) {
                    const Column& c = cols[x];
                    const float a = u[c.i0] + c.f * (u[c.i1] - u[c.i0]), b = d[c.i0] + c.f * (d[c.i1] - d[c.i0]);
                    o[x] = a + g * (b - a);
                }
            }
        });
        return out;
    }

    // The middle value at the pixels of `on`; 0 where there are none.
    static float middle(const Plane& p, const std::vector<int>& on, Plane& room) {
        if (on.empty()) return 0;
        room.clear();
        room.reserve(on.size());
        for (const int i : on) room.push_back(p[i]);
        const auto m = room.begin() + (room.size() - 1) / 2;
        std::nth_element(room.begin(), m, room.end());
        return *m;
    }

private:
    // Of `lines` lines beside each other, each of n numbers that lie `step` apart: with r numbers of nothing at both ends, in blocks as long as the
    // window: a window ends one block's part and begins the next one's.
    template <int L>
    static void highest(const float* s, size_t step, int n, int r, int lines, Plane& room, float* d) {
        const int k = 2 * r + 1, all = n + 2 * r;
        float *a = room.data(), *b = a + static_cast<size_t>(all) * L;  // up to here from the block's beginning, and from here to its end
        float none[L];
        std::fill_n(none, L, -1e30f);
        const auto at = [&](int i) { return i < r || i >= n + r ? none : s + static_cast<size_t>(i - r) * step; };
        for (int from = 0; from < all; from += k) {
            const int to = std::min(from + k, all);
            std::copy_n(at(from), lines, a + static_cast<size_t>(from) * L);
            for (int i = from + 1; i < to; ++i) {
                const float *v = at(i), *p = a + static_cast<size_t>(i - 1) * L;
                float* o = a + static_cast<size_t>(i) * L;
                for (int x = 0; x < lines; ++x) o[x] = std::max(p[x], v[x]);
            }
            std::copy_n(at(to - 1), lines, b + static_cast<size_t>(to - 1) * L);
            for (int i = to - 2; i >= from; --i) {
                const float *v = at(i), *p = b + static_cast<size_t>(i + 1) * L;
                float* o = b + static_cast<size_t>(i) * L;
                for (int x = 0; x < lines; ++x) o[x] = std::max(p[x], v[x]);
            }
        }
        for (int i = 0; i < n; ++i) {
            const float *u = b + static_cast<size_t>(i) * L, *v = a + static_cast<size_t>(i + 2 * r) * L;
            float* o = d + static_cast<size_t>(i) * step;
            for (int x = 0; x < lines; ++x) o[x] = std::max(u[x], v[x]);
        }
    }
    Plane blurred(const Plane& in, double sigma) const {
        const int n = static_cast<int>(3 * sigma + 1);
        std::vector<float> k(2 * n + 1);
        double sum = 0;
        for (int i = -n; i <= n; ++i) sum += std::exp(-double(i) * i / (2 * sigma * sigma));
        for (int i = -n; i <= n; ++i) k[i + n] = static_cast<float>(std::exp(-double(i) * i / (2 * sigma * sigma)) / sum);
        Plane mid(size()), out(size());
        crew.parts(h, [&](int y0, int y1) {
            Plane line(static_cast<size_t>(w) + 2 * n);
            for (int y = y0; y < y1; ++y) {
                const float* s = in.data() + static_cast<size_t>(y) * w;
                std::fill_n(line.begin(), n, s[0]);
                std::copy_n(s, w, line.begin() + n);
                std::fill_n(line.begin() + n + w, n, s[w - 1]);
                float* d = mid.data() + static_cast<size_t>(y) * w;
                std::fill_n(d, w, 0.0f);
                for (int j = 0; j <= 2 * n; ++j) {
                    const float f = k[j];
                    const float* l = line.data() + j;
                    for (int x = 0; x < w; ++x) d[x] += f * l[x];
                }
            }
        });
        crew.parts(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                float* d = out.data() + static_cast<size_t>(y) * w;
                std::fill_n(d, w, 0.0f);
                for (int j = -n; j <= n; ++j) {
                    const float f = k[j + n];
                    const float* s = mid.data() + static_cast<size_t>(std::clamp(y + j, 0, h - 1)) * w;
                    for (int x = 0; x < w; ++x) d[x] += f * s[x];
                }
            }
        });
        return out;
    }
};

struct Chroma {
    Plane a, b;
};
Chroma chroma_of(const Field& f, const float* ab) {
    return {Plane(ab, ab + f.size()), Plane(ab + f.size(), ab + 2 * f.size())};
}
Chroma gauss(const Field& f, const Chroma& c, double sigma) { return {f.gauss(c.a, sigma), f.gauss(c.b, sigma)}; }

// Under a stroke: where at least half of it is laid.
std::vector<int> under(const Field& f, const Stored& s) {
    const float half = 0.5f * std::min(1.0f, *std::max_element(s.begin(), s.end()));
    return f.where([&](size_t i) { return s[i] > half; });
}

struct Shared {  // what every wish needs of the photo and the answers
    Plane light, light_box, light_var, light_soft;  // L*, its mean and its spread around each pixel (a guided filter's), softened
    Chroma plain, plain_soft, made, made_soft;
};

// Which pixels went the way of the stroke, 0..1. change: from the plain answer to the one with it. share: how far a pixel is this stroke's
// and no other's. close: gets what lies within 8 pixels of the stroke, 0 or 1.
Plane thing_of(const Field& f, const Shared& g, const Chroma& change, const Stored& shape, const Plane& share, const std::vector<int>& on, Plane& close) {
    Plane room;
    const float da = f.middle(change.a, on, room), db = f.middle(change.b, on, room), n = std::hypot(da, db);
    const float ua = da / std::max(n, 1e-3f), ub = db / std::max(n, 1e-3f), at = f.middle(g.light, on, room);
    const float pa = f.middle(g.plain_soft.a, on, room), pb = f.middle(g.plain_soft.b, on, room), pp = std::max(pa * pa + pb * pb, 9.0f);
    Plane sign = f.make([&](size_t i) {
        const float along = change.a[i] * ua + change.b[i] * ub, side = std::fabs(change.a[i] * ub - change.b[i] * ua);
        // what is darker than the place of the stroke can change less
        const float can = std::max(n, 4.0f) * std::clamp((g.light[i] + 16) / (at + 16), 0.4f, 1.0f);
        // and what had another color than that place, whatever its strength, is hardly the same thing
        const float a = g.plain_soft.a[i], b = g.plain_soft.b[i], t = std::clamp((a * pa + b * pb) / pp, 0.3f, 3.0f);
        const float other = std::max(0.0f, std::hypot(a - pa * t, b - pb * t) - 8);
        return along / can * (1 - fade(side / std::max(along, 1.0f), 0.5f, 1.1f)) / (1 + other / 12);
    });
    // How far the thing went beside the stroke: under it the model follows more.
    const Plane laid = f.make([&](size_t i) { return shape[i] > 0.02f ? 1.0f : 0.0f; });
    const Plane wide = f.widest(laid, 45);
    close = f.widest(laid, 8);
    const std::vector<int> ring = f.where([&](size_t i) { return wide[i] > close[i] && sign[i] > 0.15f && share[i] > 0.5f; });
    const float level = ring.size() > 200 ? std::clamp(f.middle(sign, ring, room), 0.3f, 1.0f) : 1.0f;
    f.each([&](size_t i) { sign[i] = std::clamp(sign[i] / level, 0.0f, 1.2f); });
    {  // smooth, with the edges of the lightness
        const Plane ms = f.box(sign, 6), ls = f.box(f.make([&](size_t i) { return g.light[i] * sign[i]; }), 6);
        const Plane k = f.make([&](size_t i) { return (ls[i] - g.light_box[i] * ms[i]) / (g.light_var[i] + 9.0f); });
        const Plane c = f.box(f.make([&](size_t i) { return ms[i] - k[i] * g.light_box[i]; }), 6), kk = f.box(k, 6);
        f.each([&](size_t i) { sign[i] = kk[i] * g.light[i] + c[i]; });
    }
    Plane m = f.make([&](size_t i) { return fade(sign[i], 0.25f, 0.6f); });
    // Gaps: with the thing all around, and like it, a weaker sign is enough.
    const Plane near = f.gauss(m, 10), na = f.gauss(f.make([&](size_t i) { return m[i] * g.plain.a[i]; }), 10),
                nb = f.gauss(f.make([&](size_t i) { return m[i] * g.plain.b[i]; }), 10), nl = f.gauss(f.make([&](size_t i) { return m[i] * g.light[i]; }), 10);
    f.each([&](size_t i) {
        if (near[i] <= 0.4f) return;
        const float like = fade(near[i], 0.4f, 0.7f) * (1 - fade(std::hypot(g.plain_soft.a[i] - na[i] / near[i], g.plain_soft.b[i] - nb[i] / near[i]), 4, 9)) *
                           (1 - fade(std::fabs(g.light_soft[i] - nl[i] / near[i]), 10, 20));
        m[i] = std::max(m[i], like * std::max(fade(sign[i], 0.06f, 0.25f), shape[i] > 0.5f ? 1.0f : 0.0f));
    });
    return m;
}

float cube_or_line(float f) { return f > 0.206893f ? f * f * f : (f - 16.0f / 116.0f) / 7.787f; }

}  // namespace

void possible_color(float light, float a, float b, float& pa, float& pb) {
    const float fy = (light + 16) / 116, Y = cube_or_line(fy);
    const auto shows = [&](float t) {
        const float X = cube_or_line(fy + a * t / 500) * 0.95047f, Z = cube_or_line(fy - b * t / 200) * 1.08883f;
        for (int c = 0; c < 3; ++c) {
            const float v = kLab.minv[3 * c] * X + kLab.minv[3 * c + 1] * Y + kLab.minv[3 * c + 2] * Z;
            if (!(v > -0.002f && v < 1.01f)) return false;
        }
        return true;
    };
    float t = 1;
    if (!shows(1)) {
        float lo = 0, hi = 1;
        for (int i = 0; i < 7; ++i) {
            const float m = (lo + hi) / 2;
            (shows(m) ? lo : hi) = m;
        }
        t = lo;
    }
    pa = a * t, pb = b * t;
}

void lightness_of(const float* rgb, int w, int h, float* light) {
    Crew crew;
    Field{w, h, crew}.each([&](size_t i) {
        float fy, a, b;
        lab_from_srgb(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], fy, a, b);
        light[i] = 116 * fy - 16;
    });
}

void colors_of(const float* planes, int w, int h, float* ab) {
    Crew crew;
    const size_t n = static_cast<size_t>(w) * h;
    Field{w, h, crew}.each([&](size_t i) {
        float fy;
        lab_from_srgb(std::clamp(planes[i], 0.0f, 1.0f), std::clamp(planes[n + i], 0.0f, 1.0f), std::clamp(planes[2 * n + i], 0.0f, 1.0f), fy, ab[i], ab[n + i]);
    });
}

StrokeColors::StrokeColors(const StrokeRule& rule, const float* light, int w, int h, std::vector<StrokeWish> wishes, std::function<void()> check)
    : rule_(rule), light_(light), w_(w), h_(h), wishes_(std::move(wishes)), check_(std::move(check)) {
    PlanePool pool;
    Crew crew;
    const Field f{w, h, crew};
    // What the later ones leave: of a stroke by all that they have painted, of an area by what is shown of them.
    Plane free(f.size(), 1.0f), beside(f.size(), 1.0f);
    const int count = static_cast<int>(wishes_.size());
    const auto all_of = [](const StrokeWish& p) { return p.painted ? p.painted : p.shape; };
    const auto thin = [](const StrokeWish& p) { return p.filled && p.strength < 0.995f; };  // an area that others show through
    std::vector<int> taken;  // strokes that later ones lie on
    for (int k = count - 1; k >= 0; --k) {
        this->check();
        StrokeWish& wish = wishes_[k];
        wish.strength = unit(wish.strength);
        if (!(wish.strength > 0)) continue;
        const Plane& over = wish.filled ? beside : free;
        Plane below;  // of a thin area: what the earlier ones leave of what is shown
        if (thin(wish)) {
            below.assign(f.size(), 1.0f);
            for (int j = 0; j < k; ++j) {
                const StrokeWish& p = wishes_[j];
                if (!(p.strength > 0)) continue;
                f.each([&](size_t i) { below[i] *= 1 - unit(p.shape[i]); });
                // One that would lie around a stroke would take its thing from it.
                if (!p.filled && f.sum([&](size_t i) { return unit(p.shape[i]) * unit(wish.shape[i]); }) >= 0.5 * f.sum([&](size_t i) { return unit(p.shape[i]); }))
                    below.assign(f.size(), 0.0f);
            }
        }
        Shown s;
        s.wish = k;
        s.shape = f.make<Stored>([&](size_t i) { return unit(wish.shape[i]) * over[i]; });
        const double all = f.sum([&](size_t i) { return unit(wish.shape[i]); }), left = f.sum([&](size_t i) { return s.shape[i]; });
        // Half painted over, a stroke is taken back rather than meant; of an area what is left is still one.
        bool shown = left >= 4 && left >= (wish.filled ? 0.02 : 0.5) * all;
        if (wish.filled) {
            s.area = s.shape;
            if (!below.empty()) f.each([&](size_t i) { s.shape[i] *= below[i]; });
            if (const double seen = f.sum([&](size_t i) { return s.shape[i]; }); shown && seen >= 4) {
                const Plane in = f.narrowest(f.make([&](size_t i) { return s.shape[i]; }), 4);  // the edges may be a little off the thing's
                if (f.sum([&](size_t i) { return in[i]; }) > 0.3 * seen) s.shape.assign(in.begin(), in.end());
            }
        } else if (!shown && all >= 4) taken.push_back(k);
        if (shown && wish.painted) s.painted = f.make<Stored>([&](size_t i) { return unit(wish.painted[i]) * free[i]; });
        if (!thin(wish)) f.each([&](size_t i) { free[i] *= 1 - unit(all_of(wish)[i]), beside[i] *= 1 - unit(wish.shape[i]); });
        if (shown) shown_.push_back(std::move(s));
    }
    std::reverse(shown_.begin(), shown_.end());
    // Of a stroke that a weak one was laid on, which the model is not shown, the color goes into that one's. From the lowest up.
    for (auto t = taken.rbegin(); t != taken.rend(); ++t) {
        const StrokeWish& low = wishes_[*t];
        const double all = f.sum([&](size_t i) { return unit(low.shape[i]); });
        int on = -1;
        double most = 0;
        for (int k = *t + 1; k < count && most < 0.5 * all; ++k) {
            if (!(wishes_[k].strength > 0) || thin(wishes_[k])) continue;
            const float* const high = all_of(wishes_[k]);
            const double both = f.sum([&](size_t i) { return unit(low.shape[i]) * unit(high[i]); });
            if (both > most) most = both, on = k;
        }
        this->check();
        if (on < 0) continue;
        StrokeWish& high = wishes_[on];
        const float through_it = (1 - high.strength) * low.strength, s = high.strength + through_it;
        high.a = (high.strength * high.a + through_it * low.a) / s, high.b = (high.strength * high.b + through_it * low.b) / s;
        high.strength = s;
    }
}

bool StrokeColors::needs_plain() const {
    return std::any_of(shown_.begin(), shown_.end(), [](const Shown& s) { return s.area.empty(); });
}

void StrokeColors::show(float* rgb, const std::vector<bool>* opposite) const {
    Crew crew;
    const Field f{w_, h_, crew};
    crew.parts(h_, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < w_; ++x) {
                const size_t i = static_cast<size_t>(y) * w_ + x;
                float a = 0, b = 0;
                for (size_t k = 0; k < shown_.size(); ++k) {
                    const float s = shown_[k].shape[i];
                    if (s <= 0) continue;
                    const StrokeWish& wish = wishes_[shown_[k].wish];
                    float wa = wish.a, wb = wish.b, n = std::hypot(wa, wb);
                    if (opposite && (*opposite)[k]) {
                        wa = n > 8 ? -wa / n * 40 : 34, wb = n > 8 ? -wb / n * 40 : 21;
                        n = 40;
                    }
                    const float m = static_cast<float>(std::clamp((rule_.mark_none - n) / (rule_.mark_none - rule_.mark_below), 0.0, 1.0)) *
                                    ((x / rule_.cell + y / rule_.cell) % 2 ? -1 : 1);
                    a += s * static_cast<float>(wa * rule_.shown + rule_.mark_a * m);  // (each has what the later ones leave of it)
                    b += s * static_cast<float>(wb * rule_.shown + rule_.mark_b * m);
                }
                srgb_from_lab((light_[i] + 16) / 116, a, b, rgb + i * 3);
            }
    });
}

std::vector<bool> StrokeColors::unanswered(const float* plain, const float* made) const {
    PlanePool pool;
    Crew crew;
    const Field f{w_, h_, crew};
    const size_t n = f.size();
    const Plane da = f.gauss(f.make([&](size_t i) { return made[i] - plain[i]; }), 1.0), db = f.gauss(f.make([&](size_t i) { return made[n + i] - plain[n + i]; }), 1.0);
    std::vector<bool> r(shown_.size(), false);
    bool any = false;
    Plane room;
    for (size_t k = 0; k < shown_.size(); ++k) {
        if (!shown_[k].area.empty()) continue;
        const std::vector<int> on = under(f, shown_[k].shape);
        r[k] = std::hypot(f.middle(da, on, room), f.middle(db, on, room)) < 7;
        any = any || r[k];
    }
    if (!any) r.clear();
    return r;
}

void StrokeColors::apply(const float* plain, const float* made, const float* other, const std::vector<bool>* opposite, float* layer) const {
    PlanePool pool;
    Crew crew;
    const Field f{w_, h_, crew};
    const size_t n = f.size(), count = shown_.size();
    std::fill_n(layer, 3 * n, 0.0f);
    if (!any()) return;
    Shared g;
    g.light.assign(light_, light_ + n);
    g.made = chroma_of(f, made);

    // How much each has at a pixel, laid in their order (before: of a thin area, how much those before it have); and which pixels say what is
    // missing to its color (without those that a later one covers, which are of another color in the answer).
    std::vector<Plane> weight(count), counts(count), close(count), before(count);
    std::vector<size_t> strokes;
    for (size_t k = 0; k < count; ++k) {
        if (shown_[k].area.empty()) {
            strokes.push_back(k);
            continue;
        }
        const float* all = wishes_[shown_[k].wish].shape;
        weight[k] = f.make([&](size_t i) { return unit(all[i]); });
        counts[k].assign(shown_[k].area.begin(), shown_[k].area.end());
    }
    if (!strokes.empty()) {
        g.plain = chroma_of(f, plain);
        g.plain_soft = gauss(f, g.plain, 1.5), g.made_soft = gauss(f, g.made, 1.5);
        g.light_soft = f.gauss(g.light, 1.5), g.light_box = f.box(g.light, 6);
        g.light_var = f.box(f.make([&](size_t i) { return g.light[i] * g.light[i]; }), 6);
        f.each([&](size_t i) { g.light_var[i] -= g.light_box[i] * g.light_box[i]; });
        const auto change_to = [&](const float* to) {
            return Chroma{f.gauss(f.make([&](size_t i) { return to[i] - plain[i]; }), 1.0), f.gauss(f.make([&](size_t i) { return to[n + i] - plain[n + i]; }), 1.0)};
        };
        const Chroma change = change_to(made);
        const bool twice = other && opposite && opposite->size() == count;
        const Chroma change_other = twice ? change_to(other) : Chroma{};

        std::vector<std::vector<int>> on(count);
        for (const size_t k : strokes) on[k] = under(f, shown_[k].shape);
        // With several strokes a pixel is that one's whose color it has in the answer, paler or stronger; the pixels around it count too.
        std::vector<Plane> share(count);
        if (strokes.size() == 1) share[strokes[0]] = Plane(n, 1.0f);
        else {
            Plane room, least(n, 1e9f), sum(n, 0.0f);
            for (const size_t k : strokes) {
                check();
                const float a = f.middle(g.made_soft.a, on[k], room), b = f.middle(g.made_soft.b, on[k], room), aa = a * a + b * b;
                share[k] = f.make([&](size_t i) {
                    const float x = g.made_soft.a[i], y = g.made_soft.b[i], t = aa > 36 ? std::clamp((x * a + y * b) / aa, 0.5f, 1.5f) : 1.0f;
                    const float ex = x - a * t, ey = y - b * t;
                    return (ex * ex + ey * ey) / 32;
                });
                f.each([&](size_t i) { least[i] = std::min(least[i], share[k][i]); });
            }
            for (const size_t k : strokes) {
                f.each([&](size_t i) { share[k][i] = std::min(share[k][i] - least[i], 6.0f); });
                share[k] = f.gauss(share[k], 4);
                f.each([&](size_t i) { sum[i] += share[k][i] = std::exp(-2 * share[k][i]); });
            }
            for (const size_t k : strokes) f.each([&](size_t i) { share[k][i] /= sum[i]; });
        }
        std::vector<Plane> area(count);
        for (const size_t k : strokes) {
            check();
            area[k] = thing_of(f, g, twice && (*opposite)[k] ? change_other : change, shown_[k].shape, share[k], on[k], close[k]);
        }
        // Strokes of one color share what each of them has found; between others the color decides.
        const auto alike = [&](size_t i, size_t k) {
            const StrokeWish &p = wishes_[shown_[i].wish], &q = wishes_[shown_[k].wish];
            return std::hypot(p.a - q.a, p.b - q.b) < 3 && std::fabs(p.strength - q.strength) < 0.02f;
        };
        Plane all, own, high;
        std::vector<size_t> with, last;  // whose sums these are
        for (const size_t k : strokes) {
            with.clear();
            for (const size_t j : strokes)
                if (alike(j, k)) with.push_back(j);
            if (with != last) {
                check();
                all.assign(n, 0.0f), own.assign(n, 0.0f), high.assign(n, 0.0f);
                for (const size_t j : with)
                    f.each([&](size_t i) { all[i] += area[j][i] * share[j][i], own[i] += share[j][i], high[i] = std::max(high[i], area[j][i]); });
                last = with;
            }
            weight[k] = f.make([&](size_t i) { return all[i] > 1e-6f ? own[i] * high[i] * area[k][i] * share[k][i] / all[i] : 0.0f; });
            double under_it = 0;
            for (const int i : on[k]) under_it += all[i] > 1e-6f ? own[i] * high[i] : 0.0f;
            // The model did not follow at all: then what is under the stroke has its color, and nothing else.
            if (!on[k].empty() && under_it < 0.3 * on[k].size()) {
                const Stored& laid = shown_[k].painted.empty() ? shown_[k].shape : shown_[k].painted;
                f.each([&](size_t i) { weight[k][i] = std::max(weight[k][i], laid[i]); });
            }
            // An area filled by hand is that color's, unless the stroke lies in it. (A later one is laid over the stroke's in any case.)
            counts[k] = weight[k];
            for (size_t j = 0; j < count; ++j) {
                if (shown_[j].area.empty()) continue;
                double in = 0;
                for (const int i : on[k]) in += unit(wishes_[shown_[j].wish].shape[i]);
                if (in >= 0.2 * on[k].size()) continue;
                f.each([&](size_t i) { counts[k][i] *= 1 - weight[j][i]; });
                if (j < k) f.each([&](size_t i) { weight[k][i] *= 1 - weight[j][i]; });
            }
        }
    }

    for (size_t k = 0; k < count; ++k) {
        const StrokeWish& wish = wishes_[shown_[k].wish];
        if (!wish.filled || wish.strength >= 0.995f || k == 0) continue;
        Plane rest(n, 1.0f);
        for (size_t j = 0; j < k; ++j) f.each([&](size_t i) { rest[i] *= 1 - std::min(weight[j][i], 1.0f); });
        before[k] = f.make([&](size_t i) { return 1 - rest[i]; });
    }

    // In their order, a filled area over what was there before; strokes beside each other have parts that add up.
    float *la = layer, *lb = layer + n, *lw = layer + 2 * n;
    Plane run_a(n, 0.0f), run_b(n, 0.0f), run_w(n, 0.0f);
    bool open = false;
    const auto lay = [&] {
        if (!open) return;
        f.each([&](size_t i) {
            const float w = std::min(run_w[i], 1.0f), k = run_w[i] > 1 ? 1 / run_w[i] : 1.0f;
            la[i] = la[i] * (1 - w) + run_a[i] * k, lb[i] = lb[i] * (1 - w) + run_b[i] * k, lw[i] = lw[i] * (1 - w) + w;
            run_a[i] = run_b[i] = run_w[i] = 0;
        });
        open = false;
    };
    // m: how much of it is at a pixel; from: the pixels that say what is missing.
    const auto add = [&](size_t k, const Plane& m, const Plane& from) {
        const StrokeWish& wish = wishes_[shown_[k].wish];
        const bool filled = !shown_[k].area.empty();
        // What is missing to the color asked for, as a smooth field: beside the stroke finer, for the model follows more under it.
        Plane ea(n), eb(n);
        f.each([&](size_t i) {
            ea[i] = eb[i] = 0;
            if (!(from[i] > 0)) return;  // it does not count
            possible_color(g.light[i], wish.a, wish.b, ea[i], eb[i]);
            ea[i] -= g.made.a[i], eb[i] -= g.made.b[i];
        });
        const auto spread = [&](const Plane& v, double sigma, Plane& a, Plane& b, Plane& s) {
            a = f.gauss(f.make([&](size_t i) { return ea[i] * v[i]; }), sigma);
            b = f.gauss(f.make([&](size_t i) { return eb[i] * v[i]; }), sigma);
            s = f.gauss(v, sigma);
        };
        Plane wa, wb, ws, fa, fb, fs, near;
        spread(from, 32, wa, wb, ws);
        if (!filled) {
            near = f.gauss(close[k], 4);
            close[k] = Plane();
            Plane oa, ob, os;
            spread(f.make([&](size_t i) { return from[i] * (1 - near[i]); }), 32, oa, ob, os);
            f.each([&](size_t i) { wa[i] = oa[i] + 0.05f * wa[i], wb[i] = ob[i] + 0.05f * wb[i], ws[i] = os[i] + 0.05f * ws[i]; });
            spread(from, 6, fa, fb, fs);
        }
        f.each([&](size_t i) {
            const float v = m[i] * wish.strength * (wish.kept ? unit(wish.kept[i]) : 1.0f);
            if (v <= 0) return;
            const float s = std::max(ws[i], 1e-4f);
            float ca = wa[i] / s, cb = wb[i] / s;
            if (!filled) {
                const float t = std::max(fs[i], 1e-3f);
                ca += (fa[i] / t - ca) * near[i], cb += (fb[i] / t - cb) * near[i];
            }
            float a, b;
            possible_color(g.light[i], g.made.a[i] + ca, g.made.b[i] + cb, a, b);
            run_a[i] += v * a, run_b[i] += v * b, run_w[i] += v;
        });
        open = true;
    };
    for (size_t k = 0; k < count; ++k) {
        check();
        const Plane m = std::move(weight[k]), from = std::move(counts[k]);
        const bool filled = !shown_[k].area.empty();
        if (filled) lay();
        if (const Plane& p = before[k]; p.empty() || f.sum([&](size_t i) { return from[i] * p[i]; }) < 4) add(k, m, from);
        else {  // on the earlier ones the answer has their colors, and something else is missing than beside them
            add(k, f.make([&](size_t i) { return m[i] * p[i]; }), f.make([&](size_t i) { return from[i] * p[i]; }));
            add(k, f.make([&](size_t i) { return m[i] * (1 - p[i]); }), f.make([&](size_t i) { return from[i] * (1 - p[i]); }));
        }
        if (filled) lay();
    }
    lay();
}

}  // namespace srup
