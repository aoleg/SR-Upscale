// Places of a photo that are drawn once more, larger, and laid onto the upscale: small faces, letters and other fine things, which the model
// garbles at the size they have and draws well when it sees them enlarged. The places come from a stroke of the Restore brush or from a finder
// of faces; nothing here asks from which. (Not to be confused with a signal that draws a whole photo anew: RedrawsPhoto, Adapters.h.)
//
// Here is what the processor works out: which part of the photo is cut out for a place, how it is enlarged and brought back to the size of the
// result, how the drawings that were made are known again, and which of them came out soft. RedrawRun.h has the passes on the graphics card,
// LayBack.h lays the outcome onto the result. All of it is in pixels of the job's input, unless it says otherwise. Plain C++ without WinRT.
#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "FaceRules.h"
#include "ImageOps.h"
#include "LayBack.h"
#include "TouchUp.h"

namespace srup_app
{
    // ---- the methods -----------------------------------------------------------------------------------------------

    struct RedrawSteps // of a RedrawMethod (TouchUp.h)
    {
        bool signal = false;  // the signal comes first
        int32_t enlarge = 1;  // then the plain enlargement (2, or 1: none), ...
        int32_t passes = 1;   // ... and so many passes at 4x, the picture halved between two
        int32_t canvas() const { return enlarge * 4 * (passes == 2 ? 2 : 1); } // of the last pass, for one pixel of the input
        bool operator==(RedrawSteps const&) const = default;
    };
    RedrawSteps StepsOf(RedrawMethod method);
    inline constexpr RedrawSteps kPlainTile{}; // the cut-out as it is at 4x: what a soft drawing is told by, and what takes its place

    // ---- which parts of the photo ----------------------------------------------------------------------------------

    inline constexpr int32_t kRedrawCut = 128;    // the least side of a cut-out: at 8x one tile of the model
    inline constexpr int32_t kRedrawMargin = 14;  // of real surroundings around the place
    inline constexpr int32_t kRedrawMostCut = 512; // the most: a longer place is drawn in several cut-outs that go over into each other
    inline constexpr int64_t kRedrawMostPixels = int64_t(1) << 20; // of all cut-outs of one stroke: about 80 tiles, some 20 seconds

    // How much of the redrawn detail each pixel is to have, 0..1.
    struct RedrawMask
    {
        PixelRect at;
        std::vector<float> weight; // at.w * at.h; empty with at.w = 0: nothing anywhere
        bool Empty() const { return at.w <= 0 || at.h <= 0; }
    };
    // Of a stroke, whatever its tool is: its shape alone, less what the strokes of the Eraser among `later` have taken away.
    RedrawMask MaskOf(TouchAction const& stroke, std::vector<TouchActionPtr> const& later, TouchPlace const& place);
    // A later drawing lies on top: `below` gives way to it, so that the two are never mixed where that one counts in full.
    void GiveWay(RedrawMask& below, RedrawMask const& above);

    struct RedrawPart
    {
        PixelRect cut;   // the part of the input that is redrawn, ...
        RedrawMask mask; // ... and what of it is laid back; inside `cut`
    };
    // The cut-outs for one stroke, or for one face: one, where one is as good, and several for a long stroke or for things far apart. The
    // masks of all together are `mask`: where a place is divided, one goes over into the other. Too much of the photo at once (kRedrawMostPixels):
    // none, and `tooLarge`.
    std::vector<RedrawPart> PartsOf(RedrawMask const& mask, PixelSize input, bool* tooLarge = nullptr);
    // The cut-out for a place: with its margin, not under kRedrawCut where the photo is as large, and inside the photo.
    PixelRect CutFor(PixelRect const& place, PixelSize input);

    // Another try. The model has no dice: the same pixels always give the same drawing. Seen from a few pixels beside, it draws a face a little
    // differently. `attempt` 0 is the cut-out itself. `place`: stays inside.
    PixelRect MovedCut(PixelRect const& cut, PixelRect const& place, int32_t attempt, PixelSize input);
    // Which try the stroke `index` is: how many of those before it, with the same tool and method, were painted over the same place. By the
    // strokes alone, so that the preview, the saved file and the picture opened again have the same.
    struct RedrawStroke
    {
        RedrawMethod method;
        PixelRect at; // of its mask, before any Eraser
    };
    int32_t AttemptOf(std::vector<RedrawStroke> const& strokes, size_t index);

    // ---- the pixels ------------------------------------------------------------------------------------------------

    // `cut` of an 8-bit RGB picture, `by` times as large (1 or 2): bicubic, with the pixels around the cut-out at its edges.
    std::vector<uint8_t> CutOut(uint8_t const* rgb, PixelSize size, PixelRect const& cut, int32_t by);
    // The other way: rows y0..y1 of a picture `by` times smaller than one of `height` rows, of which `rows` has those from `top` on: Lanczos, as
    // image editors reduce. The values are cut to 0..1 first. `out` has the whole smaller picture's size. ReduceReach: so many rows of the
    // larger picture are needed above y0 * by and below y1 * by, where there are any.
    int32_t ReduceReach(int32_t by);
    void ReduceRows(FloatImage const& rows, int32_t top, int32_t height, int32_t by, int32_t y0, int32_t y1, FloatImage& out);
    FloatImage Reduced(FloatImage const& image, int32_t by);

    // ---- soft drawings ---------------------------------------------------------------------------------------------

    // Of a photo that is itself a little blurred, the enlarged cut-out can come out softer than a plain 4x tile of the same cut-out, which would
    // then take its place. Told by the fine detail, the picture without its blur of 1.5 pixels, with both brought back to the size of the photo.
    // Off: the tile of a cut-out is itself softer than one of a whole photo, so the two lie close together. In 10 faces of a blurred photo the
    // drawing had 0.87 to 0.96 of its detail, in the same 10 without the blur 0.94 to 1.08, and none looked better replaced.
    inline constexpr bool kReplaceSoft = false;
    inline constexpr double kSoftDetail = 0.86; // of the plain tile's
    // How strong it is in the part `at` of a picture: its standard deviation there. `weight`: at.w * at.h, how much each pixel counts; nullptr: all alike.
    double FineDetail(FloatImage const& image, PixelRect const& at, float const* weight);
    inline bool CanBeSoft(RedrawMethod method, bool replace = kReplaceSoft) { return replace && method == RedrawMethod::Faithful; }

    // ---- what is kept ----------------------------------------------------------------------------------------------

    // A cut-out as it was redrawn, at the size of the result.
    struct RedrawnCut
    {
        FloatImage picture; // 0..1
        FloatImage plain;   // of the plain 4x tile, when it was asked for; else empty
        size_t Bytes() const { return (picture.px.size() + plain.px.size()) * sizeof(float); }
    };
    using RedrawnCutPtr = std::shared_ptr<RedrawnCut const>;

    // What a drawing is known again by: the pixels that it was made of, and how it was made. Two that are equal are the same drawing to the last bit.
    struct RedrawKey
    {
        uint64_t pixels = 0, more = 0; // of the cut-out and what its enlargement saw around it, in two ways
        std::wstring made;
        bool operator==(RedrawKey const&) const = default;
    };
    // `settings`: all that the model's tiles depend on but for the photo (MainWindow::JobKeyBase). `cut` as it is used, after MovedCut.
    RedrawKey KeyOf(uint8_t const* rgb, PixelSize size, PixelRect const& cut, RedrawMethod method, int32_t scale, bool withPlain, std::wstring const& settings);

    // The drawings of the photos that were worked on: undo, redo and a stroke elsewhere need no graphics card. Those that somebody still uses do
    // not count and do not go: to forget them here would free nothing, and they would have to be drawn again. Thread-safe.
    class RedrawStore
    {
    public:
        static constexpr uint64_t kMost = uint64_t(1) << 29; // bytes: some 700 cut-outs at 2x, 170 at 4x
        RedrawnCutPtr Find(RedrawKey const& key); // and it is the newest from then on; nullptr: not there
        void Keep(RedrawKey key, RedrawnCutPtr cut);
        void Trim(uint64_t most); // the oldest go first
        uint64_t Bytes() const;

    private:
        mutable std::mutex m_lock;
        std::deque<std::pair<RedrawKey, RedrawnCutPtr>> m_kept; // the newest last
    };

    // ---- laying back -----------------------------------------------------------------------------------------------

    // The mask at the size of the result, for LayWindow: 0 wherever the stroke has nothing.
    LayMask LayMaskOf(RedrawMask const& mask, int32_t scale);
    // How broad tones are that stay the normal result's: half the brush's radius, at least 4 pixels of the original photo. `radius` in those,
    // `place`: how the input lies on it. In pixels of the result.
    double LaySigma(double radius, TouchPlace const& place, int32_t scale);
    // Blurred: the drawing has colors of its own, often wrong ones. `redrawn` with the lightness that it has and the colors of `normal`, which has the same size.
    FloatImage LightnessOnly(FloatImage const& redrawn, float const* normal, size_t stride);

    // ---- from the strokes to the windows ---------------------------------------------------------------------------

    struct RedrawWish // a stroke of the Restore brush
    {
        TouchActionPtr stroke;
        RedrawMethod method = RedrawMethod::Faithful;
        std::vector<TouchActionPtr> later; // the strokes of the Eraser after it; others are left alone
        bool off = false; // it cannot be drawn here (Blurred without its signal): no place, and the strokes under it stay
    };
    std::vector<RedrawWish> RedrawWishesOf(std::vector<TouchActionPtr> const& actions); // of a touch-up, in its order
    struct RedrawPlace // what is redrawn and laid back in one piece
    {
        size_t wish = 0; // of which stroke; kFoundPlace: a window with small faces (SmallFaces.h)
        RedrawMethod method = RedrawMethod::Faithful;
        PixelRect cut;       // of the input; as it is redrawn
        RedrawMask mask;     // in pixels of the input
        double sigma = 0;    // LaySigma
        bool ask = false;    // it can come out soft, and is compared with the plain 4x tile, ...
        bool plain = false;  // ... which has to be drawn too: at 4x the upscale itself is that
        PixelSize input;               // of a window with faces: the photo's, ...
        std::vector<HeadBox> heads;    // ... and the heads, instead of the mask: only these are laid back, ...
        std::vector<RedrawMask> above; // ... less what strokes of the Restore brush have there
        bool Found() const { return !heads.empty(); }
    };
    inline constexpr size_t kFoundPlace = SIZE_MAX;
    // In the order of the strokes, the ones first that are to be drawn first. A stroke on another gives way to nobody: the older one keeps what
    // is left of it. `tooLarge`: the strokes that want too much at once (PartsOf), and have no place here; those under them stay whole.
    std::vector<RedrawPlace> PlacesOf(std::vector<RedrawWish> const& wishes, TouchPlace const& place, int32_t scale, std::vector<size_t>* tooLarge = nullptr);
    // A drawn place, ready for LayBack.h. `normal`: the upscale under the whole of the window, whose rows are `stride` values apart. A drawing that came
    // out soft: the plain tile instead, and at 4x nothing at all, for that is what is there.
    std::optional<LayWindow> WindowOf(RedrawPlace const& place, RedrawnCutPtr const& drawn, int32_t scale, float const* normal, size_t stride);
    PixelRect WindowAt(RedrawPlace const& place, int32_t scale); // where it will lie, before there is a drawing
}
