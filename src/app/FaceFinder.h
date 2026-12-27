// Finds the faces in a photo, also very small ones, for rebuilding those that are too small to come out well. The network is YuNet (MIT; see
// THIRD_PARTY_NOTICES.md), run on the processor. Plain C++ without WinRT and without the engine, testable on its own.
//
// It looks at a copy of the photo enlarged three times, 24 million pixels too: the copy goes through the network from the top down, a strip at a
// time, and of each step's outcome only the rows stay that the next ones still need. So there are no pieces with borders where a face could be
// found twice or missed, the outcome is that of the whole copy at once, and the memory grows with the photo's width alone.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "FaceRules.h" // FaceBox
#include "ForEach.h"   // StopAsked
#include "ImageOps.h"  // FloatImage

namespace srup_app
{
    // A photo, read row by row, from several threads at once: `row` writes w pixels RGB, 0 to 255.
    struct FacePhoto
    {
        int32_t w = 0, h = 0;
        std::function<void(int32_t y, float* rgb)> row;
    };
    // Of pixels that stay where they are meanwhile. 8 bits: `channels` bytes a pixel, red first or (`bgr`) blue first.
    FacePhoto PhotoOf(uint8_t const* px, int32_t w, int32_t h, size_t stride, int channels, bool bgr);
    FacePhoto PhotoOf(FloatImage const& picture); // 0 to 1

    struct FaceSearch
    {
        double enlarged = 3;     // how much larger the copy is; at least 1, for what is smaller should be a mean and is none here
        float sure = 0.5f;       // the least score
        float overlap = 0.3f;    // of two boxes with more in common than this (of what they cover together) the surer one stays
        size_t threads = 8;
        bool plain = false;      // without AVX2 (for the tests)
        StopAsked stop;
    };

    class FaceNet
    {
    public:
        // Reads the model file, a safetensors file of kind "face-finder", format 1. nullptr: `error` says why, for the log.
        static std::shared_ptr<FaceNet const> Load(std::wstring const& path, std::string& error);

        // Any thread, several at once. The surest face first. false: stopped, or the photo is empty, and `found` is empty.
        bool Find(FacePhoto const& photo, FaceSearch const& how, std::vector<FaceBox>& found) const;

        // The same for several pictures, side by side: the second search in the windows that were drawn again.
        bool FindAll(std::vector<FacePhoto> const& photos, FaceSearch const& how, std::vector<std::vector<FaceBox>>& found) const;

        // The network's own answers for a picture whose sides are multiples of 32, not enlarged: for each cell of 8, then 16, then 32 pixels six
        // numbers: class and object before the sigmoid, then the box. For the tests.
        std::vector<float> Answers(FacePhoto const& photo, bool plain) const;

        struct Unit // a step of the network: every channel from all of the last, then each with its neighbors
        {
            int in = 0, out = 0;
            std::vector<float> pointW, pointB, depthW, depthB; // laid out as FaceLanes.h has them
        };

    private:
        FaceNet() = default;
        std::map<std::string, Unit> m_units;
        struct Run;
    };
}
