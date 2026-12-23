// The structure of the writer's output files, for appending and resuming (not part of the module's interface):
// where the pieces are (MP4 fragments: a moof with its mdat; MKV clusters), where the last whole one ends, and what the
// last pieces hold (the last timestamp of each stream), read through libavformat from the header plus those pieces.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "VideoTypes.h"
#include "Writer.h"

namespace srup_video::detail
{
    // Offset of the first piece in the start of a muxer's output (MP4: the first top-level moof; MKV: the first
    // Cluster inside the Segment); SIZE_MAX when the bytes do not reach it yet.
    size_t FindFirstPiece(uint8_t const* data, size_t size, Container c);

    struct PieceScan
    {
        uint64_t fileSize = 0;
        uint64_t headerEnd = 0;              // start of the first piece
        uint64_t validEnd = 0;               // end of the last whole piece (the file is cut here); 0 when none
        std::vector<uint64_t> pieceStarts;   // of the whole pieces
        uint32_t lastFragmentSequence = 0;   // MP4: the last whole moof's sequence number
        int64_t videoFrames = 0;             // video samples in the whole pieces
        std::vector<int64_t> trackShift;     // MP4: per track (file order), what the edit list adds to the media
                                             // times, in the track's time scale (empty edits less the media start)
        std::map<uint32_t, size_t> lastPieceOf; // MP4: per track ID, the last piece with a sample of it
        bool finished = false;               // a finished file: an MP4 no longer fragmented (finished hybrid), an MKV
                                             // whose segment size is written
    };
    // Reads the file's structure without changing it. A file without a whole header has no whole piece (pieceStarts
    // empty): the job starts the output again.
    Status ScanPieces(std::wstring const& path, Container c, PieceScan& out);

    struct TailFacts
    {
        struct Stream
        {
            int index = -1;
            int id = 0; // MP4: the track ID
            bool video = false;
            bool attachment = false; // has no packets
            Rational timeBase;
            int64_t lastPts = kNoTimestamp; // largest pts in the pieces read; kNoTimestamp if none
        };
        std::vector<Stream> streams;           // the file's streams in order
        int64_t firstVideoPts = kNoTimestamp;  // video stream time base: smallest video pts in the pieces read
        Rational videoTimeBase;
    };
    // Reads the whole pieces from `first` up to but not including `end` (with the header) through libavformat, no decoding.
    Status ReadTail(std::wstring const& path, Container c, PieceScan const& scan, size_t first, size_t end, TailFacts& out);
    // How far each copied stream got, as timestamps in its own time base. `tail` holds the pieces from `first` to the
    // last. A stream that has nothing there is looked for further back; kNoTimestamp when the file has nothing of it.
    Status CopiedUpTo(std::wstring const& path, Container c, PieceScan const& scan, TailFacts const& tail, size_t first, size_t copies,
                      std::vector<int64_t>& out);

    // Cuts a file to `size` bytes.
    Status TruncateFile(std::wstring const& path, uint64_t size);
}
