// The selection network: the object at a point of a photo (srup.h, "selection").
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace srup {

class SelectionNet {
public:
    static constexpr int kSide = 256, kAreas = 3;

    // What the network has seen of a photo, in ordinary memory.
    struct Photo {
        std::vector<float> values;
    };
    struct Click {
        float share[kAreas] = {}, score[kAreas] = {};  // from the smallest area to the largest
        double milliseconds = 0;
    };

    // Reads the file and uploads the weights to `device` (selected by the caller). Throws on another kind of file.
    SelectionNet(const std::filesystem::path& path, int device);
    ~SelectionNet();
    SelectionNet(const SelectionNet&) = delete;
    SelectionNet& operator=(const SelectionNet&) = delete;

    const std::string& id() const { return id_; }
    int device() const { return device_; }

    // rgb: interleaved 8-bit, stride in bytes. gray: looked at without its colors.
    Photo prepare(const uint8_t* rgb, int width, int height, size_t stride, bool gray);
    // x, y: 0..1. maps: kAreas x kSide x kSide values, above 0 inside.
    Click click(const Photo& photo, float x, float y, float* maps);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string id_;
    int device_ = 0;
};

}  // namespace srup
