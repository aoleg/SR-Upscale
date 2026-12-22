// Fitting text into one line: a file name shortened in the middle, so that what follows it in a status line (the
// frame, the tile, the time left) stays in view. Plain C++, no WinRT: unit-tested.
#pragma once

#include <algorithm>
#include <string>

namespace srup_app
{
    // A file name in the status line under Upscale: at most this long, so that what follows it fits in its two lines.
    constexpr size_t kStatusName = 40;

    // `name` in at most `keep` characters: its start, an ellipsis, and its end with the extension
    // ("holiday_in_the_mount…_2024.mp4"). Unchanged when it fits; never shorter than 5 characters.
    inline std::wstring ShortenMiddle(std::wstring const& name, size_t keep)
    {
        keep = std::max<size_t>(keep, 5);
        if (name.size() <= keep) return name;
        size_t const room = keep - 1; // one for the ellipsis
        size_t const dot = name.rfind(L'.');
        size_t const ext = dot == std::wstring::npos || dot == 0 ? 0 : name.size() - dot;
        // The end keeps the extension and a few characters before it, the start the rest (most names differ there).
        size_t tail = std::min(room / 2, std::max<size_t>(ext + 4, room / 3));
        tail = std::min(tail, room - 1);
        size_t const head = room - tail;
        return name.substr(0, head) + L"\u2026" + name.substr(name.size() - tail);
    }
}
