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

    FrameFunctionModel ModelOfFrameFunction(std::string const& identity)
    {
        FrameFunctionModel m;
        if (identity.rfind("F0", 0) != 0) return m;
        static constexpr char kCreativity[] = "Creativity ";
        if (size_t const c = identity.find(kCreativity); c != std::string::npos)
        {
            size_t i = c + sizeof kCreativity - 1;
            int32_t v = 0;
            bool any = false;
            for (; i < identity.size() && identity[i] >= '0' && identity[i] <= '9'; ++i, any = true) v = v * 10 + (identity[i] - '0');
            if (any) m.creativity = v;
        }
        static constexpr char kTransformer[] = "transformer ";
        size_t const at = identity.find(kTransformer);
        if (at == std::string::npos) return m;
        size_t const from = at + sizeof kTransformer - 1;
        size_t const end = identity.find_first_of(",; ", from);
        m.fingerprint = identity.substr(from, end == std::string::npos ? std::string::npos : end - from);
        static constexpr char kWith[] = "F0 with ";
        size_t const colon = identity.find(": ");
        if (identity.rfind(kWith, 0) == 0 && colon != std::string::npos && colon < at)
            m.headline = identity.substr(sizeof kWith - 1, colon - (sizeof kWith - 1));
        return m;
    }

    std::string SpeedKeyOf(std::string const& identity)
    {
        FrameFunctionModel const m = ModelOfFrameFunction(identity);
        return m.Known() ? m.fingerprint : std::string("stand-in");
    }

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
