// Colour restoration of faded prints: a small learned model judges a picture from a 256 x 256 copy and returns one
// global colour transform (three monotone curves in density, a 3 x 3 matrix and an offset), applied to every pixel
// of the result in float. The transform cannot change detail, only colour and tone. Model file: safetensors, float32,
// kind "color-restore" format 1 (tests/color_restore/export.py writes it; tests/color_restore/reference.py is the
// reference this code is checked against).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace srup {

constexpr int kColorKnots = 40;
constexpr int kColorInput = 256;  // the copy the model judges is kColorInput x kColorInput

// What the model predicts for one picture, and what the engine measures of it.
struct ColorTransform {
    std::array<std::array<float, kColorKnots>, 3> curves{};  // output density at input densities k * dmax / (knots - 1)
    float dmax = 4.0f;
    std::array<float, 9> matrix{};  // row-major, applied to the curved densities
    std::array<float, 3> offset{};
    float change = 0;       // mean CIE76 colour difference the transform makes on the 256 x 256 copy
    float residual = 0;     // mean chroma left after each tone's own tint: about 0 for black-and-white and toned prints
    float chroma_out = 0;   // mean CIELAB chroma of the transformed copy: how colourful the corrected picture is
    float white = 0;        // lightness (L*) of the copy's lightest 1% (the 99th percentile): dull whites mark a fade
    float tone_shift = 0;   // length of the difference of mean a*b* between the darkest and the lightest third
    float auto_score = 0;   // log-odds that the picture needs correcting (probability 1 / (1 + exp(-score)))
    float auto_weight = 0;  // what Auto applies: 0 when surely not needed, 1 when surely needed, graded between
};

// Auto (see ColorTransform::auto_weight). 0 for monochrome pictures (residual below kAutoMonochrome) and for those
// the transform hardly changes (change below kAutoMinChange). Otherwise a linear score of four measures, fitted
// (logistic regression) on eye-labelled pictures so that slight casts that may pass for the look of the period are
// left alone and moderate or severe fades are corrected:
//   score = kAutoBias + kAutoChange * change + kAutoChromaOut * chroma_out + kAutoWhite * white + kAutoToneShift * tone_shift
// The score is a log-odds: p = 1 / (1 + exp(-score)) is how sure the rule is that the picture needs correcting.
// Below kAutoSureNot the picture is left alone, above kAutoSure corrected in full, and in between it gets a share
// of the correction that grows with p: weight = (p - kAutoSureNot) / (kAutoSure - kAutoSureNot). The measures come
// from the transform the model predicts, so the rule holds for any model file of this format.
constexpr float kAutoMonochrome = 1.0f, kAutoMinChange = 4.0f;
constexpr float kAutoBias = 2.102f, kAutoChange = 0.2580f, kAutoChromaOut = -0.1800f, kAutoWhite = -0.04629f,
                kAutoToneShift = 0.05342f, kAutoSureNot = 0.25f, kAutoSure = 0.75f;

class ColorModel {
public:
    // Reads the file; with device >= 0 the weights go to that CUDA device (the caller has selected it), with -1 the
    // model runs on the CPU. Throws on a file that is not a colour-restoration model.
    ColorModel(const std::filesystem::path& path, int device);
    ~ColorModel();
    ColorModel(const ColorModel&) = delete;
    ColorModel& operator=(const ColorModel&) = delete;

    const std::string& id() const { return id_; }
    const std::string& name() const { return name_; }
    float kept_tint() const { return kept_tint_; }  // share of the original's tint the model was trained to keep
    int device() const { return device_; }

    // The transform for an 8-bit RGB picture (interleaved, stride 3 * width).
    ColorTransform predict(const uint8_t* rgb, int width, int height) const;

    // The features the head reads (exposed for tests): 280 numbers from the 256 x 256 planar copy.
    std::vector<float> features(const std::vector<float>& small) const;

private:
    struct Layer {
        int cin = 0, cout = 0;
        std::vector<float> w, b;  // host copies (OIHW)
    };
    std::array<Layer, 5> conv_;
    std::vector<float> fc1w_, fc1b_, fc2w_, fc2b_, raw0_;
    float dmax_ = 4.0f, off_scale_ = 0.6f, slope_ = 0.2f, kept_tint_ = 0;
    std::string id_, name_;
    int device_ = -1;
    struct Gpu;
    std::unique_ptr<Gpu> gpu_;  // device copies of the convolution weights, when device >= 0

    void conv_features_cpu(const std::vector<float>& small, float* avg_max) const;
};

// The 256 x 256 copy: area average (PyTorch's adaptive average pooling) of the 8-bit picture, planar float in [0, 1].
std::vector<float> color_model_input(const uint8_t* rgb, int width, int height);

// Applies the transform to interleaved float RGB (sRGB, [0, 1]) in place. weight scales the whole correction (1 =
// the model's, 0 = none); keep_tint (0..1) returns that share of the original's tint (CIELAB a*, b*) while keeping
// the corrected lightness. weight 1, keep_tint 0 is the transform itself, exactly.
void color_apply(const ColorTransform& t, float weight, float keep_tint, float* rgb, size_t pixels);

// The transform of one pixel (sRGB in, sRGB out), without weight or tint.
void color_transform_pixel(const ColorTransform& t, const float in[3], float out[3]);

// The measures and the Auto weight of a transform on its 256 x 256 copy (planar).
void color_measure(ColorTransform& t, const std::vector<float>& small);

// The device part (color_restore_kernels.cu): the five convolutions with LeakyReLU, then the mean and the maximum of
// each of the last layer's 128 channels over its 8 x 8 positions, written to avg_max_device (256 floats). Queued on
// stream (a cudaStream_t); the caller synchronises.
struct ColorGpuLayer {
    int cin, cout;
    const float* w;  // device
    const float* b;  // device
};
void color_conv_features_gpu(const ColorGpuLayer* layers, const float* input_device, float* scratch_a, float* scratch_b,
                             float slope, float* avg_max_device, void* stream);

}  // namespace srup
