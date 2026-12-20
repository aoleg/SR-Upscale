#include "VideoJob.h"

#include <algorithm>

namespace srup_app
{
    double VideoSecondsLeft(VideoJobProgress const& p)
    {
        if (p.framesPerSecond <= 0 || p.framesTotal <= 0) return -1;
        return double(std::max<int64_t>(0, p.framesTotal - p.framesDone)) / p.framesPerSecond;
    }

    std::wstring VideoJobFileFor(std::wstring const& output) { return output + L".srjob"; }

    std::wstring VideoPartialPathFor(std::wstring const& output)
    {
        size_t const slash = output.find_last_of(L"\\/");
        size_t const dot = output.find_last_of(L'.');
        if (dot == std::wstring::npos || (slash != std::wstring::npos && dot < slash)) return output + L".partial";
        return output.substr(0, dot) + L".partial" + output.substr(dot);
    }

    char const* VideoModeName(VideoMode mode)
    {
        switch (mode)
        {
        case VideoMode::Hd: return "hd";
        case VideoMode::FullHd: return "fullhd";
        case VideoMode::X2: return "2x";
        case VideoMode::X4: return "4x";
        }
        return "fullhd";
    }

    bool ParseVideoMode(std::string const& name, VideoMode& out)
    {
        for (VideoMode m : {VideoMode::Hd, VideoMode::FullHd, VideoMode::X2, VideoMode::X4})
            if (name == VideoModeName(m))
            {
                out = m;
                return true;
            }
        return false;
    }
}
