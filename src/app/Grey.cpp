#include "Grey.h"

#include <cmath>
#include <cstdlib>

namespace srup_app
{
    GreyMeasure MeasureGrey(uint8_t const* rgb, int32_t width, int32_t height, size_t stride)
    {
        GreyMeasure m;
        if (!rgb || width < 1 || height < 1) return m;
        uint64_t hist[256] = {};
        uint64_t sum = 0;
        for (int32_t y = 0; y < height; ++y)
        {
            uint8_t const* p = rgb + static_cast<size_t>(y) * stride;
            uint64_t rowSum = 0;
            for (int32_t x = 0; x < width; ++x, p += 3)
            {
                int const rg = std::abs(int(p[0]) - int(p[1]));
                int const gb = std::abs(int(p[1]) - int(p[2]));
                int const d = rg > gb ? rg : gb;
                ++hist[d];
                rowSum += static_cast<uint64_t>(d);
            }
            sum += rowSum;
        }
        uint64_t const n = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
        m.meanD = static_cast<double>(sum) / static_cast<double>(n);
        // The smallest d with at least 99.9 % of the pixels at or below it.
        uint64_t const need = static_cast<uint64_t>(std::ceil(kGreyPercentile * static_cast<double>(n)));
        uint64_t seen = 0;
        for (int d = 0; d < 256; ++d)
        {
            seen += hist[d];
            if (seen >= need)
            {
                m.percentileD = d;
                break;
            }
        }
        m.grey = m.meanD <= kGreyMeanMax && m.percentileD <= kGreyPercentileMax;
        return m;
    }

    void LumaFromRgb(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, std::vector<uint8_t>& out)
    {
        out.assign(static_cast<size_t>(width) * static_cast<size_t>(height), 0);
        for (int32_t y = 0; y < height; ++y)
        {
            uint8_t const* p = rgb + static_cast<size_t>(y) * stride;
            uint8_t* d = out.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
            for (int32_t x = 0; x < width; ++x, p += 3)
                d[x] = static_cast<uint8_t>((299u * p[0] + 587u * p[1] + 114u * p[2] + 500u) / 1000u);
        }
    }
}
