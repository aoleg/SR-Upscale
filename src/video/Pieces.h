// The structure of the writer's output files, for appending and resuming (not part of the module's interface):
// where the pieces are (MP4 fragments: a moof with its mdat; MKV clusters), where the last whole one ends, and what the
// last pieces hold (the last timestamp of each stream), read through libavformat from the header plus those pieces.
#pragma once

#include <cstddef>
#include <cstdint>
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
            bool video = false;
            Rational timeBase;
            int64_t lastPts = kNoTimestamp; // largest pts in the pieces read; kNoTimestamp if none
        };
        std::vector<Stream> streams;           // the file's streams in order
        int64_t tailFirstVideoDts = kNoTimestamp; // video stream time base: first video packet of the pieces read
        Rational videoTimeBase;
    };
    // Reads the last `pieces` whole pieces (with the header) through libavformat, no decoding.
    Status ReadTail(std::wstring const& path, Container c, PieceScan const& scan, size_t pieces, TailFacts& out);

    // Cuts a file to `size` bytes.
    Status TruncateFile(std::wstring const& path, uint64_t size);
}
