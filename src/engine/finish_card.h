// The final adjustments of a finished picture on a card (srup.h, srup_finish_apply).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "device.h"

namespace srup {

constexpr int kFinishLevels = 5;
enum class FinishSharpen { None, Bilateral, Unsharp, Deconvolution, HighPass, Wavelet };

struct Finish {
    const float* original = nullptr;  // as large as the picture
    int wavelet = 0;                  // levels
    bool lightness = false, shifted = false;
    float scale[3] = {1, 1, 1}, shift[3] = {};
    float fidelity = 0;
    float* before = nullptr;  // gets the picture before Sharpen
    FinishSharpen sharpen = FinishSharpen::None;
    float amount = 0;
};

// Its working memory stays: the screen asks for small pieces many times a second. One call at a time, on the thread's current device.
class FinishCard {
public:
    explicit FinishCard(int device);  // DeviceOutOfMemory: not even room for a little
    ~FinishCard();
    FinishCard(const FinishCard&) = delete;
    FinishCard& operator=(const FinishCard&) = delete;
    // In strips of rows. When it throws, rgb is as it was (unless the card is lost during the very last copy). most_pixels: in a strip, with the rows around it; 0: as many as there is room for.
    void apply(const Finish& f, float* rgb, int w, int h, size_t most_pixels);

private:
    void strip(const Finish& f, const float* in, const float* original, int w, int h);  // the picture is in plane(0) then
    float* plane(int i) const { return room_.as<float>() + kTables + i * plane_; }
    static constexpr size_t kTables = 4096;
    int device_;
    cudaStream_t stream_ = nullptr;
    DeviceBuffer room_;
    size_t plane_ = 0;  // floats
};

}  // namespace srup
