#include "Measures.h"

#include "Buckets.h" // CropBox
#include "Sizes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>

namespace srup_app
{
    using namespace measure;

    void PillowLuma(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, int32_t channels, std::vector<uint8_t>& out)
    {
        out.resize(size_t(width) * size_t(height));
        for (int32_t y = 0; y < height; ++y)
        {
            uint8_t const* p = rgb + size_t(y) * stride;
            uint8_t* d = out.data() + size_t(y) * size_t(width);
            for (int32_t x = 0; x < width; ++x, p += channels)
                d[x] = uint8_t((19595u * p[0] + 38470u * p[1] + 7471u * p[2] + 0x8000u) >> 16);
        }
    }

    // ---- the print-screen score ------------------------------------------------------------------------------

    namespace
    {
        constexpr int32_t N = kScreenPatch;
        constexpr int32_t kLog2N = 8;
        static_assert((1 << kLog2N) == N);

        using Complex = std::complex<double>;

        // What does not change between patches: the window, the FFT's twiddles and bit reversal, the bins of each
        // ring and the bins searched.
        struct ScreenTables
        {
            std::array<double, N> hann{};
            std::array<Complex, N / 2> twiddle{};
            std::array<int32_t, N> reversed{};
            // Per ring kScreenRingLow..kScreenRingHigh: the bins (index (fy + N/2) * N + fx + N/2) whose
            // floor(radius) is that ring.
            std::vector<std::vector<int32_t>> rings;
            struct Searched
            {
                int32_t bin;
                int32_t ring;
                double radius;
            };
            std::vector<Searched> searched; // 42 <= radius < 127, |fx| > 2, |fy| > 2, fy >= 0

            ScreenTables()
            {
                double const pi = std::numbers::pi;
                for (int32_t i = 0; i < N; ++i) hann[i] = 0.5 - 0.5 * std::cos(2 * pi * i / (N - 1));
                for (int32_t i = 0; i < N / 2; ++i) twiddle[i] = std::polar(1.0, -2 * pi * i / N);
                for (int32_t i = 0; i < N; ++i)
                {
                    int32_t r = 0;
                    for (int32_t b = 0; b < kLog2N; ++b)
                        if (i & (1 << b)) r |= 1 << (kLog2N - 1 - b);
                    reversed[i] = r;
                }
                rings.resize(kScreenRingHigh - kScreenRingLow + 1);
                for (int32_t fy = -N / 2; fy < N / 2; ++fy)
                    for (int32_t fx = -N / 2; fx < N / 2; ++fx)
                    {
                        double const radius = std::sqrt(double(fx * fx + fy * fy));
                        int32_t const ring = int32_t(std::floor(radius));
                        int32_t const bin = (fy + N / 2) * N + fx + N / 2;
                        if (ring >= kScreenRingLow && ring <= kScreenRingHigh) rings[ring - kScreenRingLow].push_back(bin);
                        if (radius >= kScreenRingLow && radius < kScreenRingHigh && std::abs(fx) > kScreenMinAxis && std::abs(fy) > kScreenMinAxis && fy >= 0)
                            searched.push_back({bin, ring, radius});
                    }
            }
        };

        ScreenTables const& Tables()
        {
            static ScreenTables const t;
            return t;
        }

        // In-place radix-2 FFT of N packed values.
        void Fft(Complex* a, ScreenTables const& t)
        {
            for (int32_t i = 0; i < N; ++i)
                if (int32_t const j = t.reversed[i]; i < j) std::swap(a[i], a[j]);
            for (int32_t len = 2; len <= N; len <<= 1)
            {
                int32_t const half = len / 2, stride = N / len;
                for (int32_t i = 0; i < N; i += len)
                    for (int32_t k = 0; k < half; ++k)
                    {
                        Complex const u = a[i + k];
                        Complex const w = t.twiddle[k * stride], x = a[i + k + half];
                        Complex const v(x.real() * w.real() - x.imag() * w.imag(), x.real() * w.imag() + x.imag() * w.real());
                        a[i + k] = u + v;
                        a[i + k + half] = u - v;
                    }
            }
        }

        // The 2-D FFT of a real N x N patch, columns fx = 0..N/2 only (the others are the conjugates of their
        // mirror images): out[fx * N + fy]. Two rows go through one complex FFT; the column pass reads packed values.
        void RealFft2(double const* patch, std::vector<Complex>& out, std::vector<Complex>& row, ScreenTables const& t)
        {
            constexpr int32_t H = N / 2 + 1;
            out.resize(size_t(H) * N);
            row.resize(N);
            for (int32_t y = 0; y < N; y += 2)
            {
                double const* a = patch + size_t(y) * N;
                double const* b = a + N;
                for (int32_t x = 0; x < N; ++x) row[x] = Complex(a[x], b[x]);
                Fft(row.data(), t);
                for (int32_t k = 0; k < H; ++k)
                {
                    Complex const z = row[k], m = std::conj(row[(N - k) % N]);
                    out[size_t(k) * N + y] = (z + m) * 0.5;                    // the first row's spectrum
                    out[size_t(k) * N + y + 1] = (z - m) * Complex(0, -0.5); // the second's
                }
            }
            for (int32_t k = 0; k < H; ++k) Fft(out.data() + size_t(k) * N, t);
        }

        // numpy's median: the middle value, or the mean of the two middle values.
        double Median(std::vector<double>& v)
        {
            size_t const n = v.size(), mid = n / 2;
            std::nth_element(v.begin(), v.begin() + mid, v.end());
            double const upper = v[mid];
            if (n % 2) return upper;
            double const lower = *std::max_element(v.begin(), v.begin() + mid);
            return (lower + upper) / 2;
        }

        // numpy.linspace(0, last, count).astype(int).
        std::vector<int32_t> Spread(int32_t last, int32_t count)
        {
            std::vector<int32_t> out;
            for (int32_t i = 0; i < count; ++i) out.push_back(count == 1 ? 0 : int32_t(double(last) * i / (count - 1)));
            return out;
        }
    }

    ScreenResult MeasureScreen(uint8_t const* luma, int32_t width, int32_t height)
    {
        ScreenResult result;
        if (width < N || height < N) return result;
        ScreenTables const& t = Tables();
        int32_t const ny = std::min(kScreenMaxPatches, height / N), nx = std::min(kScreenMaxPatches, width / N);
        std::vector<double> patch(size_t(N) * N);
        std::vector<Complex> spectrum, fftRow;
        std::vector<double> magnitude(size_t(N) * N), ringValues;
        // The product of each searched bin's ratios over the patches (at most 36 factors, each at least 0.25: no
        // overflow or underflow in a double); the geometric mean is its root.
        std::vector<double> product(t.searched.size(), 1.0);
        std::vector<double> median(t.rings.size());
        int32_t used = 0;
        for (int32_t top : Spread(height - N, ny))
            for (int32_t left : Spread(width - N, nx))
            {
                double mean = 0;
                for (int32_t y = 0; y < N; ++y)
                {
                    uint8_t const* src = luma + size_t(top + y) * size_t(width) + left;
                    for (int32_t x = 0; x < N; ++x) mean += src[x];
                }
                mean /= double(N) * N;
                if (mean < kScreenDarkest || mean > kScreenBrightest) continue;
                ++used;
                for (int32_t y = 0; y < N; ++y)
                {
                    uint8_t const* src = luma + size_t(top + y) * size_t(width) + left;
                    for (int32_t x = 0; x < N; ++x) patch[size_t(y) * N + x] = (src[x] - mean) * t.hann[y] * t.hann[x];
                }
                RealFft2(patch.data(), spectrum, fftRow, t);
                // The magnitudes of the ring bins (every searched bin is in a ring), shifted: bin (fy, fx) with
                // frequencies -N/2..N/2-1; a negative fx is read from its mirror image (-fy, -fx).
                for (size_t r = 0; r < t.rings.size(); ++r)
                {
                    ringValues.clear();
                    for (int32_t bin : t.rings[r])
                    {
                        int32_t const fy = bin / N - N / 2, fx = bin % N - N / 2;
                        Complex const z = fx >= 0 ? spectrum[size_t(fx) * N + (fy + N) % N] : spectrum[size_t(-fx) * N + (N - fy) % N];
                        double const m = std::abs(z);
                        magnitude[bin] = m;
                        ringValues.push_back(m);
                    }
                    median[r] = Median(ringValues) + kScreenMedianEps;
                }
                for (size_t i = 0; i < t.searched.size(); ++i)
                {
                    auto const& s = t.searched[i];
                    product[i] *= std::max(magnitude[s.bin] / median[s.ring - kScreenRingLow], kScreenFloor);
                }
            }
        result.patches = used;
        if (used < kScreenMinPatches) return result;
        size_t best = 0;
        for (size_t i = 1; i < product.size(); ++i)
            if (product[i] > product[best]) best = i;
        result.score = std::pow(product[best], 1.0 / used);
        result.period = double(N) / t.searched[best].radius;
        return result;
    }

    // ---- detail and grain --------------------------------------------------------------------------------------

    namespace
    {
        // Pillow's Resample.c: the filters, their taps, 22-bit fixed point, 8-bit output per pass.
        constexpr int32_t kPrecisionBits = 32 - 8 - 2;

        double BoxFilter(double x) { return x > -0.5 && x <= 0.5 ? 1.0 : 0.0; }

        double BicubicFilter(double x)
        {
            constexpr double a = -0.5;
            if (x < 0) x = -x;
            if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
            if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
            return 0;
        }

        struct Taps
        {
            int32_t first = 0;
            std::vector<int32_t> k;
        };

        std::vector<Taps> PillowTaps(int32_t inSize, double in0, double in1, int32_t outSize, PillowFilter filter)
        {
            double const baseSupport = filter == PillowFilter::Box ? 0.5 : 2.0;
            auto const f = filter == PillowFilter::Box ? BoxFilter : BicubicFilter;
            double const scale = (in1 - in0) / outSize;
            double const filterscale = std::max(scale, 1.0);
            double const support = baseSupport * filterscale;
            double const ss = 1.0 / filterscale;
            std::vector<Taps> out(outSize);
            std::vector<double> w;
            for (int32_t xx = 0; xx < outSize; ++xx)
            {
                double const center = in0 + (xx + 0.5) * scale;
                int32_t xmin = int32_t(center - support + 0.5);
                if (xmin < 0) xmin = 0;
                int32_t xmax = int32_t(center + support + 0.5);
                if (xmax > inSize) xmax = inSize;
                xmax -= xmin;
                w.assign(size_t(std::max(xmax, 0)), 0.0);
                double sum = 0;
                for (int32_t x = 0; x < xmax; ++x) sum += w[x] = f((x + xmin - center + 0.5) * ss);
                out[xx].first = xmin;
                for (int32_t x = 0; x < xmax; ++x)
                {
                    double const v = (sum != 0 ? w[x] / sum : w[x]) * double(1 << kPrecisionBits);
                    out[xx].k.push_back(int32_t(v < 0 ? std::trunc(v - 0.5) : std::trunc(v + 0.5)));
                }
            }
            return out;
        }

        uint8_t Clip8(int64_t ss)
        {
            int64_t const v = ss >> kPrecisionBits;
            return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v);
        }
    }

    std::vector<uint8_t> PillowResize(uint8_t const* src, int32_t width, int32_t height, size_t stride, int32_t channels, SourceBox box,
                                      int32_t outWidth, int32_t outHeight, PillowFilter filter)
    {
        // Horizontal first, over the rows the vertical pass reads, to 8 bits; then vertical (as Pillow does).
        auto const hx = PillowTaps(width, box.left, box.right, outWidth, filter);
        auto const vy = PillowTaps(height, box.top, box.bottom, outHeight, filter);
        int32_t first = height, last = 0;
        for (auto const& t : vy)
        {
            first = std::min(first, t.first);
            last = std::max(last, t.first + int32_t(t.k.size()));
        }
        size_t const rowBytes = size_t(outWidth) * size_t(channels);
        std::vector<uint8_t> mid(size_t(std::max(last - first, 0)) * rowBytes);
        for (int32_t y = first; y < last; ++y)
        {
            uint8_t const* row = src + size_t(y) * stride;
            uint8_t* d = mid.data() + size_t(y - first) * rowBytes;
            for (int32_t x = 0; x < outWidth; ++x)
                for (int32_t c = 0; c < channels; ++c)
                {
                    int64_t ss = int64_t(1) << (kPrecisionBits - 1);
                    for (size_t i = 0; i < hx[x].k.size(); ++i) ss += int64_t(row[size_t(hx[x].first + int32_t(i)) * channels + c]) * hx[x].k[i];
                    d[size_t(x) * channels + c] = Clip8(ss);
                }
        }
        std::vector<uint8_t> out(size_t(outHeight) * rowBytes);
        for (int32_t y = 0; y < outHeight; ++y)
            for (size_t x = 0; x < rowBytes; ++x)
            {
                int64_t ss = int64_t(1) << (kPrecisionBits - 1);
                for (size_t i = 0; i < vy[y].k.size(); ++i) ss += int64_t(mid[size_t(vy[y].first - first + int32_t(i)) * rowBytes + x]) * vy[y].k[i];
                out[size_t(y) * rowBytes + x] = Clip8(ss);
            }
        return out;
    }

    namespace
    {
        // Pillow's BoxBlur.c: the box radius that approximates a Gaussian in `passes` passes.
        float GaussianBoxRadius(float radius, int32_t passes)
        {
            float const sigma2 = radius * radius / passes;
            float const L = std::sqrt(12.0f * sigma2 + 1.0f);
            float const l = std::floor((L - 1.0f) / 2.0f);
            float a = (2 * l + 1) * (l * (l + 1) - 3 * sigma2);
            a /= 6 * (sigma2 - (l + 1) * (l + 1));
            return l + a;
        }

        // One pass of ImagingLineBoxBlur8 along `count` values `step` apart, in place (through `line`).
        void BoxLine(uint8_t* p, int32_t count, size_t step, float floatRadius, std::vector<uint8_t>& line)
        {
            int32_t const radius = int32_t(floatRadius);
            uint32_t const ww = uint32_t(float(1 << 24) / (floatRadius * 2 + 1));
            uint32_t const fw = ((1u << 24) - uint32_t(radius * 2 + 1) * ww) / 2;
            line.resize(count);
            for (int32_t i = 0; i < count; ++i) line[i] = p[size_t(i) * step];
            auto at = [&](int32_t i) { return uint32_t(line[std::clamp(i, 0, count - 1)]); };
            for (int32_t x = 0; x < count; ++x)
            {
                uint32_t acc = 0;
                for (int32_t k = -radius; k <= radius; ++k) acc += at(x + k);
                uint32_t const bulk = acc * ww + (at(x - radius - 1) + at(x + radius + 1)) * fw;
                p[size_t(x) * step] = uint8_t((bulk + (1u << 23)) >> 24);
            }
        }
    }

    std::vector<uint8_t> PillowGaussianBlur(uint8_t const* luma, int32_t width, int32_t height, float radius, int32_t passes)
    {
        std::vector<uint8_t> out(luma, luma + size_t(width) * size_t(height));
        float const box = GaussianBoxRadius(radius, passes);
        if (box == 0) return out;
        std::vector<uint8_t> line;
        for (int32_t pass = 0; pass < passes; ++pass)
            for (int32_t y = 0; y < height; ++y) BoxLine(out.data() + size_t(y) * size_t(width), width, 1, box, line);
        for (int32_t pass = 0; pass < passes; ++pass)
            for (int32_t x = 0; x < width; ++x) BoxLine(out.data() + x, height, size_t(width), box, line);
        return out;
    }

    double PercentileLinear(std::vector<double>& values, double percent)
    {
        if (values.empty()) return 0;
        std::sort(values.begin(), values.end());
        double const rank = percent / 100.0 * double(values.size() - 1);
        size_t const lo = size_t(std::floor(rank)), hi = std::min(lo + 1, values.size() - 1);
        return values[lo] + (values[hi] - values[lo]) * (rank - double(lo));
    }

    DetailResult MeasureDetail(uint8_t const* luma, uint8_t const* half, int32_t width, int32_t height)
    {
        DetailResult r;
        size_t const n = size_t(width) * size_t(height);
        if (width < 2 || height < 2) return r;
        // top: R minus the half-size picture enlarged back (bicubic), its standard deviation.
        int32_t const hw = width / 2, hh = height / 2;
        auto const back = PillowResize(half, hw, hh, size_t(hw), 1, {0, 0, double(hw), double(hh)}, width, height, PillowFilter::Bicubic);
        double sum = 0, sum2 = 0;
        for (size_t i = 0; i < n; ++i)
        {
            double const d = double(luma[i]) - double(back[i]);
            sum += d;
            sum2 += d * d;
        }
        double const mean = sum / double(n);
        r.top = std::sqrt(std::max(0.0, sum2 / double(n) - mean * mean));
        // grain: R minus its Gaussian blur, the standard deviation of each whole 16 x 16 block, the 20th percentile.
        auto const blurred = PillowGaussianBlur(luma, width, height, kGrainBlurRadius, kGrainBlurPasses);
        std::vector<double> deviations;
        for (int32_t by = 0; by + kGrainBlock <= height; by += kGrainBlock)
            for (int32_t bx = 0; bx + kGrainBlock <= width; bx += kGrainBlock)
            {
                double s = 0, s2 = 0;
                for (int32_t y = by; y < by + kGrainBlock; ++y)
                    for (int32_t x = bx; x < bx + kGrainBlock; ++x)
                    {
                        size_t const i = size_t(y) * size_t(width) + x;
                        double const d = double(luma[i]) - double(blurred[i]);
                        s += d;
                        s2 += d * d;
                    }
                double const m = s / (kGrainBlock * kGrainBlock);
                deviations.push_back(std::sqrt(std::max(0.0, s2 / (kGrainBlock * kGrainBlock) - m * m)));
            }
        r.grain = PercentileLinear(deviations, kGrainPercentile);
        return r;
    }

    PictureMeasures MeasurePicture(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, CropBox const& crop, PixelSize bucket)
    {
        PictureMeasures m;
        std::vector<uint8_t> luma;
        PillowLuma(rgb, width, height, stride, 3, luma);
        ScreenResult const screen = MeasureScreen(luma.data(), width, height);
        m.screenMeasured = true;
        m.screenScore = screen.score;
        m.screenPeriod = screen.period;
        m.screened = screen.score >= kScreenCut;
        int64_t const cropArea = int64_t(crop.width) * crop.height, bucketArea = int64_t(bucket.w) * bucket.h;
        if (bucket.w >= 2 && bucket.h >= 2 && cropArea >= bucketArea)
        {
            SourceBox const box{double(crop.left), double(crop.top), double(crop.left + crop.width), double(crop.top + crop.height)};
            int32_t const bw = int32_t(bucket.w), bh = int32_t(bucket.h);
            auto const reduced = PillowResize(rgb, width, height, stride, 3, box, bw, bh, PillowFilter::Box);
            auto const halved = PillowResize(rgb, width, height, stride, 3, box, bw / 2, bh / 2, PillowFilter::Box);
            std::vector<uint8_t> r, h;
            PillowLuma(reduced.data(), bw, bh, size_t(bw) * 3, 3, r);
            PillowLuma(halved.data(), bw / 2, bh / 2, size_t(bw / 2) * 3, 3, h);
            DetailResult const d = MeasureDetail(r.data(), h.data(), bw, bh);
            m.detailMeasured = true;
            m.top = d.top;
            m.grain = d.grain;
        }
        return m;
    }
}
