// Recover tones on screen while it changes, before its tiles are made. The photo is made without the model at three places of the slider, in small; what is on screen
// takes the difference of two of these. The card does it for each frame (LookPass.h), and once the slider rests the processor for the picture itself, so that the new
// tiles can take its place one by one. What is saved never comes from here. Plain C++.
#pragma once

#include "ImageDecode.h"
#include "Knots.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace srup_app
{
    struct LookMaps
    {
        static constexpr double kPlaces[3] = {0, 0.5, 1};
        uint32_t w = 0, h = 0;
        bool colors = true;        // these change, too; false: those on screen stay, as they come after the tones
        std::vector<float> lab[3]; // w * h * 4: L*, a*, b*, 0
        bool Ready() const { return w && h && !lab[0].empty() && !lab[1].empty() && !lab[2].empty(); }
    };
    // The photo (0..1, sRGB) at place `which`: reduced to `most` pixels along its longer side. false: of another size than the ones before. Throws std::bad_alloc.
    bool AddLook(LookMaps& maps, int which, float const* rgb, uint32_t w, uint32_t h, uint32_t most = 1280);

    struct PhotoLook
    {
        std::shared_ptr<LookMaps const> maps;
        double was = 0, now = 0; // places of the slider: of what is on screen, and as it is to be seen
        explicit operator bool() const { return maps && maps->Ready() && was != now; }
    };
    KnotWeights LookWeights(double at); // how much of each of the three

    // One pixel, 0..1 in sRGB. The reference for the shader. was, now: L*, a*, b* there.
    void LookAt(float (&rgb)[3], bool colors, float const (&was)[3], float const (&now)[3]);

    // The same picture with the look laid on, all levels (BGRA, premultiplied; what is clear stays so). On several threads. nullptr: no memory, or stopped.
    std::shared_ptr<ImagePyramid> WithLook(ImagePyramid const& of, PhotoLook const& look, std::function<bool()> const& stopped = {});
}
