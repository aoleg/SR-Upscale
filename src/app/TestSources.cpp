#include "TestSources.h"

#include <windows.h>
#include <shlwapi.h>

#include <algorithm>
#include <cstring>

namespace srup_app
{
    ReadResult TestSourceBase::Readable(int64_t index) const
    {
        if (index < 0) return ReadResult::Error;
        if (index >= m_info.frameCount) return ReadResult::EndOfStream;
        int64_t const readable = m_readable.load();
        if (readable == kNoPts || m_info.startPts + index > readable)
            return m_growing.load() ? ReadResult::NotYet : ReadResult::EndOfStream;
        return ReadResult::Ok;
    }

    // ---- numbered frames ------------------------------------------------------------------------------------------

    namespace
    {
        // Seven segments: a (top), b (upper right), c (lower right), d (bottom), e (lower left), f (upper left), g (middle).
        constexpr uint8_t kDigits[10] = {0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F};
        constexpr int kDigitCount = 4;

        struct DigitLayout
        {
            int32_t x0 = 0, y0 = 0, dw = 0, dh = 0, t = 0, gap = 0;
            int32_t X(int digit) const { return x0 + digit * (dw + gap); }
        };

        DigitLayout LayoutFor(int32_t w, int32_t h)
        {
            DigitLayout l;
            l.dh = std::max(14, int32_t(h * 0.36));
            l.dw = std::max(8, int32_t(l.dh * 0.55));
            l.t = std::max(2, l.dh / 9);
            l.gap = std::max(2, l.dw / 3);
            int32_t const total = kDigitCount * l.dw + (kDigitCount - 1) * l.gap;
            l.x0 = (w - total) / 2;
            l.y0 = (h - l.dh) / 2;
            return l;
        }

        void Fill(HostImage& img, int32_t x, int32_t y, int32_t w, int32_t h, uint8_t r, uint8_t g, uint8_t b)
        {
            int32_t const x1 = std::min<int32_t>(img.w, x + w), y1 = std::min<int32_t>(img.h, y + h);
            for (int32_t yy = std::max(0, y); yy < y1; ++yy)
            {
                uint8_t* p = img.Row(uint32_t(yy));
                for (int32_t xx = std::max(0, x); xx < x1; ++xx)
                {
                    p[xx * 4 + 0] = b;
                    p[xx * 4 + 1] = g;
                    p[xx * 4 + 2] = r;
                    p[xx * 4 + 3] = 255;
                }
            }
        }

        // The rectangle of segment s (0 = a .. 6 = g) of a digit at x, and the point read back for it.
        void Segment(DigitLayout const& l, int32_t x, int s, int32_t& rx, int32_t& ry, int32_t& rw, int32_t& rh, int32_t& px, int32_t& py)
        {
            int32_t const y = l.y0, dw = l.dw, dh = l.dh, t = l.t, half = dh / 2;
            switch (s)
            {
            case 0: rx = x, ry = y, rw = dw, rh = t, px = x + dw / 2, py = y + t / 2; break;
            case 1: rx = x + dw - t, ry = y, rw = t, rh = half, px = x + dw - t / 2 - 1, py = y + dh / 4; break;
            case 2: rx = x + dw - t, ry = y + half, rw = t, rh = dh - half, px = x + dw - t / 2 - 1, py = y + 3 * dh / 4; break;
            case 3: rx = x, ry = y + dh - t, rw = dw, rh = t, px = x + dw / 2, py = y + dh - t / 2 - 1; break;
            case 4: rx = x, ry = y + half, rw = t, rh = dh - half, px = x + t / 2, py = y + 3 * dh / 4; break;
            case 5: rx = x, ry = y, rw = t, rh = half, px = x + t / 2, py = y + dh / 4; break;
            default: rx = x, ry = y + half - t / 2, rw = dw, rh = t, px = x + dw / 2, py = y + half; break;
            }
        }
    }

    NumberedSource::NumberedSource(int32_t width, int32_t height, int64_t frames, int32_t rateNum, int32_t rateDen, bool after)
        : m_after(after)
    {
        m_info.width = width;
        m_info.height = height;
        m_info.timeBase = {rateDen, rateNum}; // one unit per frame
        m_info.frameRate = double(rateNum) / rateDen;
        m_info.startPts = 0;
        m_info.durationPts = frames;
        m_info.frameCount = frames;
        m_readable = frames - 1;
    }

    VideoFrame NumberedSource::Make(int64_t index) const
    {
        auto img = std::make_shared<HostImage>();
        uint32_t const w = uint32_t(m_info.width), h = uint32_t(m_info.height);
        if (!img->Allocate(w, h)) return {};
        // Background: a gradient that moves with the frame number, and for "after" a fine checker (detail to look at).
        for (uint32_t y = 0; y < h; ++y)
        {
            uint8_t* p = img->Row(y);
            for (uint32_t x = 0; x < w; ++x)
            {
                uint8_t const shade = uint8_t((x + y + index * 4) * 60 / (w + h) % 60);
                bool const fine = m_after && ((x / 2 + y / 2) & 1);
                p[x * 4 + 0] = m_after ? uint8_t(20 + shade / 2) : uint8_t(80 + shade);
                p[x * 4 + 1] = m_after ? uint8_t(50 + shade + (fine ? 25 : 0)) : uint8_t(30 + shade / 2);
                p[x * 4 + 2] = uint8_t(20 + shade / 3);
                p[x * 4 + 3] = 255;
            }
        }
        DigitLayout const l = LayoutFor(m_info.width, m_info.height);
        int64_t value = (m_info.startPts + index) % 10000;
        for (int d = kDigitCount - 1; d >= 0; --d, value /= 10)
        {
            uint8_t const bits = kDigits[value % 10];
            for (int s = 0; s < 7; ++s)
            {
                if (!(bits & (1 << s))) continue;
                int32_t rx, ry, rw, rh, px, py;
                Segment(l, l.X(d), s, rx, ry, rw, rh, px, py);
                if (m_after) Fill(*img, rx, ry, rw, rh, 255, 214, 0);
                else Fill(*img, rx, ry, rw, rh, 255, 255, 255);
            }
        }
        // A bar along the bottom: how far into the clip the frame is.
        int32_t const bar = std::max<int32_t>(2, m_info.height / 60);
        Fill(*img, 0, m_info.height - bar, int32_t(m_info.width * (index + 1) / std::max<int64_t>(1, m_info.frameCount)), bar, 230, 230, 230);
        VideoFrame f;
        f.pts = m_info.startPts + index;
        f.duration = 1;
        f.image = std::move(img);
        return f;
    }

    ReadResult NumberedSource::Next(VideoFrame& out)
    {
        ReadResult const r = Readable(m_next);
        if (r != ReadResult::Ok) return r;
        out = Make(m_next++);
        return out.Empty() ? ReadResult::Error : ReadResult::Ok;
    }

    ReadResult NumberedSource::Seek(int64_t pts, VideoFrame& out)
    {
        int64_t const index = std::clamp<int64_t>(pts - m_info.startPts, 0, m_info.frameCount - 1);
        ReadResult const r = Readable(index);
        if (r != ReadResult::Ok) return r;
        out = Make(index);
        m_next = index + 1;
        return out.Empty() ? ReadResult::Error : ReadResult::Ok;
    }

    int64_t ReadFrameNumber(HostImage const& image)
    {
        if (image.w < 16 || image.h < 16) return -1;
        DigitLayout const l = LayoutFor(int32_t(image.w), int32_t(image.h));
        int64_t value = 0;
        for (int d = 0; d < kDigitCount; ++d)
        {
            uint8_t bits = 0;
            for (int s = 0; s < 7; ++s)
            {
                int32_t rx, ry, rw, rh, px, py;
                Segment(l, l.X(d), s, rx, ry, rw, rh, px, py);
                if (px < 0 || py < 0 || px >= int32_t(image.w) || py >= int32_t(image.h)) return -1;
                uint8_t const red = image.Row(uint32_t(py))[px * 4 + 2];
                if (red > 200) bits |= uint8_t(1 << s);
            }
            int digit = -1;
            for (int k = 0; k < 10; ++k)
                if (kDigits[k] == bits) digit = k;
            if (digit < 0) return -1;
            value = value * 10 + digit;
        }
        return value;
    }

    // ---- a folder of pictures ---------------------------------------------------------------------------------------

    bool ImageSequenceSource::Open(std::wstring const& folder, int32_t rateNum, int32_t rateDen, std::wstring& error)
    {
        m_files.clear();
        std::wstring dir = folder;
        if (!dir.empty() && dir.back() != L'\\' && dir.back() != L'/') dir += L'\\';
        WIN32_FIND_DATAW fd;
        HANDLE h = FindFirstFileW((dir + L"*").c_str(), &fd);
        if (h == INVALID_HANDLE_VALUE)
        {
            error = L"Folder not found: " + folder;
            return false;
        }
        do
        {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            std::wstring const name = fd.cFileName;
            wchar_t const* ext = PathFindExtensionW(name.c_str());
            for (wchar_t const* e : {L".png", L".jpg", L".jpeg", L".bmp", L".tif", L".tiff", L".webp"})
                if (_wcsicmp(ext, e) == 0) m_files.push_back(dir + name);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
        std::sort(m_files.begin(), m_files.end(), [](std::wstring const& a, std::wstring const& b) { return StrCmpLogicalW(a.c_str(), b.c_str()) < 0; });
        if (m_files.empty())
        {
            error = L"No pictures in " + folder;
            return false;
        }
        HostImage first;
        if (DecodeImage(m_files[0], {}, first) != DecodeResult::Ok)
        {
            error = L"Cannot read " + m_files[0];
            return false;
        }
        m_info.width = int32_t(first.w);
        m_info.height = int32_t(first.h);
        m_info.timeBase = {rateDen, rateNum};
        m_info.frameRate = double(rateNum) / rateDen;
        m_info.startPts = 0;
        m_info.frameCount = int64_t(m_files.size());
        m_info.durationPts = m_info.frameCount;
        m_readable = m_info.frameCount - 1;
        m_next = 0;
        return true;
    }

    ReadResult ImageSequenceSource::Load(int64_t index, VideoFrame& out)
    {
        auto img = std::make_shared<HostImage>();
        if (DecodeImage(m_files[size_t(index)], {}, *img) != DecodeResult::Ok) return ReadResult::Error;
        out.pts = m_info.startPts + index;
        out.duration = 1;
        out.image = std::move(img);
        return ReadResult::Ok;
    }

    ReadResult ImageSequenceSource::Next(VideoFrame& out)
    {
        ReadResult const r = Readable(m_next);
        if (r != ReadResult::Ok) return r;
        ReadResult const l = Load(m_next, out);
        if (l == ReadResult::Ok) ++m_next;
        return l;
    }

    ReadResult ImageSequenceSource::Seek(int64_t pts, VideoFrame& out)
    {
        int64_t const index = std::clamp<int64_t>(pts - m_info.startPts, 0, m_info.frameCount - 1);
        ReadResult const r = Readable(index);
        if (r != ReadResult::Ok) return r;
        ReadResult const l = Load(index, out);
        if (l == ReadResult::Ok) m_next = index + 1;
        return l;
    }
}
