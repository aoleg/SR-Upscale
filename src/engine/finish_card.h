// The final adjustments of a finished picture on a card (srup.h, srup_finish_apply).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "adapter_fields.h"
#include "device.h"
#include "skin_tones.h"

namespace srup {

constexpr int kFinishLevels = 5;
enum class FinishSharpen { None, Bilateral, Unsharp, Deconvolution, HighPass, Wavelet };

// The color steps, in this order; a null pointer leaves one out. Their planes are stretched over the whole picture, `place`; `kept` lies on the piece.
struct FinishColors {
    FieldRect place;
    const float* light = nullptr;  // paint_tones
    int light_w = 0, light_h = 0;
    RestoreCurve light_curve;
    float from = 0, to = 0;
    const float* fields = nullptr;  // restore_apply
    int fields_w = 0, fields_h = 0;
    RestoreCurve fields_curve;
    float weight = 0, keep_tint = 0;
    bool contrast = false, curved = false;  // srup_contrast_apply_kept
    RestoreCurve curve;                     // (the share of it already)
    float strength = 1;
    const float* kept = nullptr;
    const SkinMap* skin = nullptr;
    SkinCorrection correction;
    const float* skin_kept = nullptr;  // 0..1: so much of a pixel stays as it was before
    const int8_t* grain = nullptr;     // lay_grain, after Sharpen
    int grain_w = 0, grain_h = 0;
    float amount = 0;
};

struct Finish {
    const FinishColors* colors = nullptr;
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
    // The colors of the rows first .. first + n of the piece, then the grain. Their planes go where plane(1) begins.
    void color(const FinishColors& c, int first, int w, int n);
    void grain(const FinishColors& c, int first, int w, int n);
    float* plane(int i) const { return room_.as<float>() + kTables + i * plane_; }
    static constexpr size_t kTables = 4096;
    int device_;
    cudaStream_t stream_ = nullptr;
    DeviceBuffer room_;
    size_t plane_ = 0;  // floats
    size_t beside_ = 0; // bytes from plane(1) on
};

}  // namespace srup
