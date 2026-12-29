// The build switch SRUP_FACE_LAB: whether this build has what is still being worked on: the Restore brush in the panel, and Small face fix together with
// True size. An MSBuild property here (build-app.cmd <configuration> face-lab sets it), a CMake option of the same name for the command-line tool and the
// tests, off by default. Nothing is left out of either build: a result that was saved with faces or strokes of the other one still opens with them.
#pragma once

#ifndef SRUP_FACE_LAB
#define SRUP_FACE_LAB 0
#endif

namespace srup_app
{
    inline constexpr bool kFaceLab = SRUP_FACE_LAB != 0;

    // Whether small faces are looked for at this scale (of the job: 4 for the first pass of 16x).
    constexpr bool FacesAt(int scale) { return scale == 2 || scale == 4; }
}
