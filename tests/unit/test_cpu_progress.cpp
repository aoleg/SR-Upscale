// Tests of the run's progress bar and time left (src/app/Progress.cpp).
#include <cmath>

#include "Progress.h"
#include "test.h"

using namespace srup_app;

namespace {

ProgressFile File(ProgressFile::Stage stage, int64_t tiles, int64_t tilesDone, bool writes = true)
{
    ProgressFile f;
    f.stage = stage;
    f.tiles = tiles;
    f.tilesDone = tilesDone;
    f.writes = writes;
    return f;
}

bool Near(double a, double b) { return std::fabs(a - b) < 1e-9; }

}  // namespace

TEST(progress_is_full_only_when_every_file_is_written)
{
    using S = ProgressFile::Stage;
    // Every tile done, the last file still being written: not full.
    ProgressCount p = CountProgress({File(S::Done, 4, 4), File(S::Writing, 6, 6)}, false);
    CHECK(p.known);
    CHECK(p.total == 12);  // 10 tiles + one end per file
    CHECK(p.done == 11);
    CHECK(p.done < p.total);
    CHECK(p.tilesLeft == 0);
    CHECK(p.writeAhead);
    // Written: full.
    p = CountProgress({File(S::Done, 4, 4), File(S::Done, 6, 6)}, false);
    CHECK(p.done == p.total);
    CHECK(!p.writeAhead);
}

TEST(progress_counts_failed_skipped_and_unsaved_files_as_done)
{
    using S = ProgressFile::Stage;
    // A failed file part way, a skipped one (no tiles), one kept for Save as: nothing is left, the bar is full.
    ProgressCount p = CountProgress({File(S::Done, 8, 3), File(S::Done, 0, 0), File(S::Done, 5, 5, false)}, false);
    CHECK(p.done == p.total);
    CHECK(p.total == 16);
    CHECK(p.tilesLeft == 0);
}

TEST(progress_is_unknown_while_sizes_are_read)
{
    using S = ProgressFile::Stage;
    ProgressCount p = CountProgress({File(S::Upscaling, 0, 0), File(S::Upscaling, 0, 0)}, true);
    CHECK(!p.known);
    // Read, but a size Windows could not read stays 0 tiles: the file still counts as one step.
    p = CountProgress({File(S::Upscaling, 12, 0), File(S::Upscaling, 0, 0)}, false);
    CHECK(p.known);
    CHECK(p.total == 14);
    CHECK(p.tilesLeft == 12);
    // No files at all: nothing to show a value for.
    CHECK(!CountProgress({}, false).known);
}

TEST(progress_clamps_odd_tile_counts)
{
    using S = ProgressFile::Stage;
    ProgressCount p = CountProgress({File(S::Upscaling, 4, 9), File(S::Upscaling, -3, -1)}, false);
    CHECK(p.total == 6);
    CHECK(p.done == 4);
    CHECK(p.tilesLeft == 0);
}

TEST(time_left_adds_one_write_to_the_tiles_left)
{
    using S = ProgressFile::Stage;
    // Two files to go, 10 tiles left: 10 tiles at 1.5 s, plus one write of 2 s (the first file's write overlaps the
    // second's tiles).
    ProgressCount p = CountProgress({File(S::Writing, 4, 4), File(S::Upscaling, 10, 0)}, false);
    CHECK(Near(SecondsLeft(p, 1.5, 2.0), 17.0));
    // No write measured yet: the tiles alone.
    CHECK(Near(SecondsLeft(p, 1.5, 0.0), 15.0));
    // Saving automatically off: no write ahead.
    p = CountProgress({File(S::Upscaling, 10, 4, false)}, false);
    CHECK(!p.writeAhead);
    CHECK(Near(SecondsLeft(p, 1.0, 2.0), 6.0));
    // Only the last write left.
    p = CountProgress({File(S::Done, 4, 4), File(S::Writing, 4, 4)}, false);
    CHECK(Near(SecondsLeft(p, 1.0, 2.5), 2.5));
}
