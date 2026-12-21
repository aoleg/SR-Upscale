#include "Progress.h"

#include <algorithm>

namespace srup_app
{
    ProgressCount CountProgress(std::vector<ProgressFile> const& files, bool sizesPending)
    {
        ProgressCount p;
        for (ProgressFile const& f : files)
        {
            int64_t const tiles = std::max<int64_t>(0, f.tiles);
            int64_t const tilesDone = std::clamp<int64_t>(f.tilesDone, 0, tiles);
            p.total += tiles + 1;
            switch (f.stage)
            {
            case ProgressFile::Stage::Upscaling:
                p.done += tilesDone;
                p.tilesLeft += tiles - tilesDone;
                p.workLeft += double(tiles - tilesDone) * std::max(0.0, f.tileWeight);
                p.writeAhead = p.writeAhead || f.writes;
                break;
            case ProgressFile::Stage::Writing:
                p.done += tiles;
                p.writeAhead = true;
                break;
            case ProgressFile::Stage::Done: p.done += tiles + 1; break;
            }
        }
        p.known = !sizesPending && p.total > 0;
        return p;
    }

    double SecondsLeft(ProgressCount const& p, double secondsPerTile, double secondsPerWrite)
    {
        double s = std::max(0.0, secondsPerTile) * p.workLeft;
        if (p.writeAhead) s += std::max(0.0, secondsPerWrite);
        return s;
    }
}
