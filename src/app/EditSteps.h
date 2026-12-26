// Undo and redo: one list of steps for each photo (TouchHistory), with the settings of the left pane among them as long as the photo is
// shown; and what has been changed but is not a step yet, because a slider is on its way. Plain C++, for one thread.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

#include "Settings.h"
#include "TouchUp.h"

namespace srup_app
{
    // The settings an upscale of a still and its operations are made with: all that a job's key has, and the operations.
    struct SettingsStep
    {
        UpscaleOptions options;
        double overlap = 0.10;
        Tiling tiling = Tiling::Fitted;
        std::wstring model;
        VaePrecision vaePrecision = VaePrecision::Fp16;
        bool fastVae = false, flashAttention = true, int8Attention = false, int8Fused = true;
        bool operator==(SettingsStep const&) const = default;
    };

    // What a step has changed, for the names of Undo and Redo.
    enum class StepName : uint8_t
    {
        None,
        Brush, Eraser, Dodge, Burn, Fill,    // one more action
        LastColor, LastStrength, LastArea,   // the last one, changed
        AutoLevels, Brightness, Contrast, Highlights, Shadows, Warmth, Tint,
        Reset,
        Touch,                               // any other change of the touch-up
        Model, Scale, Creativity, Fidelity, Sharpen, SharpenMethod, ColorFix, RestoreColors, ColorModel, Colors, KeepTone,
        AutoContrast, FilmGrain, SkinTones, RecoverTones, ToneHighlights, ToneShadows, Resize, Seed,
        Settings,                            // several of these, or something that has no row in the left pane
        Count
    };
    // Worked out, not kept: None when the two are equal.
    StepName NameOf(TouchUp const& from, TouchUp const& to);
    StepName NameOf(SettingsStep const& from, SettingsStep const& to);

    // What is to be another in the last stroke or fill.
    struct LastChange
    {
        std::optional<std::pair<int16_t, int16_t>> color; // a* and b* in hundredths: Brush, Fill
        std::optional<uint8_t> strength;                  // all but the Eraser
        std::shared_ptr<FillMap const> map;               // Fill, with its area
        uint8_t area = 1;
    };
    // nullopt: there is nothing it could change, or it is so already.
    std::optional<TouchUp> ChangeLast(TouchUp const& now, LastChange const& change);

    // `now` everywhere: the settings as they are at this moment.
    class EditSteps
    {
    public:
        using Step = TouchHistory<SettingsStep>::Step;

        // Another photo is shown (0: none). A slider on its way becomes a step of the one before, whose steps of the settings go: these are common
        // to all photos. `undo`: false for a video, and for a result shown on its own. false: it is the one that was shown already.
        bool Show(uint64_t photo, bool undo, SettingsStep const& now);
        void Forget(uint64_t photo); // removed, or another picture under its number
        void ForgetAll();

        // The settings may have changed: true when they have. They become a step with Settle.
        bool Note(SettingsStep const& now);
        // The touch-up was `from` and is `to`: a step at once, ...
        void Did(TouchUp from, TouchUp to, SettingsStep const& now);
        // ... or a slider on its way: all its moves until Settle, or until something else is changed, are one step.
        void Moves(StepName slider, TouchUp const& from, TouchUp to, SettingsStep const& now);
        void Settle(SettingsStep const& now);
        // The settings were put right, not chosen: no step. After a Settle before the change.
        void Renew(SettingsStep const& now) { m_settled = now; }

        // Of the step that Look would give; None: there is none.
        StepName Name(int by, SettingsStep const& now) const;
        // The step to take back (by < 0) or to take again, after a Settle; nullptr: none. It stays where it is until Took. Good until the next call.
        Step const* Look(int by, SettingsStep const& now);
        void Took(int by, SettingsStep const& now); // `now`: the settings as they could be set

        // Until something else is done, a change of the color or the strength goes for the last stroke too.
        bool LastOpen() const { return m_last; }
        void CloseLast() { m_last = false; }

    private:
        struct Moving
        {
            StepName slider;
            TouchUp from, to;
        };
        void SettleMoves();
        std::unordered_map<uint64_t, TouchHistory<SettingsStep>> m_photos;
        uint64_t m_photo = 0;
        bool m_undo = false;
        bool m_gone = false; // the photo shown was forgotten: the same number is another one now
        bool m_last = false;
        SettingsStep m_settled;        // the settings at the last step
        std::optional<Moving> m_moves; // no step yet
    };
}
