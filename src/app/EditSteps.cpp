#include "EditSteps.h"

#include <algorithm>

namespace srup_app
{
    namespace
    {
        // Equal but for the last one, which both have.
        bool SameBefore(std::vector<TouchActionPtr> const& a, std::vector<TouchActionPtr> const& b, size_t count)
        {
            TouchUp x, y;
            x.actions.assign(a.begin(), a.begin() + std::ptrdiff_t(count));
            y.actions.assign(b.begin(), b.begin() + std::ptrdiff_t(count));
            return x == y;
        }

        StepName ToolName(TouchTool tool)
        {
            switch (tool)
            {
            case TouchTool::Brush: return StepName::Brush;
            case TouchTool::Eraser: return StepName::Eraser;
            case TouchTool::Dodge: return StepName::Dodge;
            case TouchTool::Burn: return StepName::Burn;
            case TouchTool::Fill: return StepName::Fill;
            }
            return StepName::Touch;
        }

        StepName SliderName(ToneSliders const& a, ToneSliders const& b)
        {
            StepName name = StepName::None;
            auto const differs = [&](bool yes, StepName n) {
                if (yes) name = name == StepName::None ? n : StepName::Touch;
            };
            differs(a.autoLevels != b.autoLevels, StepName::AutoLevels);
            differs(a.brightness != b.brightness, StepName::Brightness);
            differs(a.contrast != b.contrast, StepName::Contrast);
            differs(a.highlights != b.highlights, StepName::Highlights);
            differs(a.shadows != b.shadows, StepName::Shadows);
            differs(a.warmth != b.warmth, StepName::Warmth);
            differs(a.tint != b.tint, StepName::Tint);
            return name;
        }
    }

    StepName NameOf(TouchUp const& from, TouchUp const& to)
    {
        if (from == to) return StepName::None;
        size_t const n = from.actions.size(), m = to.actions.size();
        if (from.tones == to.tones)
        {
            if (m == n + 1 && SameBefore(from.actions, to.actions, n)) return ToolName(to.actions.back()->tool);
            if (m == n && n > 0 && SameBefore(from.actions, to.actions, n - 1))
            {
                TouchAction const &a = *from.actions.back(), &b = *to.actions.back();
                if (a.tool == b.tool && a.points && b.points && *a.points == *b.points)
                {
                    if (a.area != b.area) return StepName::LastArea;
                    if (a.a != b.a || a.b != b.b) return StepName::LastColor;
                    if (a.strength != b.strength) return StepName::LastStrength;
                }
            }
        }
        else if (n == m && SameBefore(from.actions, to.actions, n))
            if (StepName const slider = SliderName(from.tones, to.tones); slider != StepName::Touch) return slider;
        return to.Empty() ? StepName::Reset : StepName::Touch;
    }

    StepName NameOf(SettingsStep const& from, SettingsStep const& to)
    {
        if (from == to) return StepName::None;
        if (from.model != to.model) return StepName::Model; // the scale may have followed it
        SettingsStep rest = from;
        UpscaleOptions& a = rest.options;
        UpscaleOptions const& b = to.options;
        StepName name = StepName::None;
        auto const row = [&](StepName n, auto&... fields) { // pairs of a field before and after
            bool other = false;
            auto const each = [&](auto& self, auto& x, auto const& y, auto&... more) -> void {
                if (!(x == y)) other = true, x = y;
                if constexpr (sizeof...(more) > 0) self(self, more...);
            };
            each(each, fields...);
            if (other) name = name == StepName::None ? n : StepName::Settings;
        };
        row(StepName::Scale, a.scale, b.scale, a.twice, b.twice);
        row(StepName::Creativity, a.creativity, b.creativity, a.buckets.creativity, b.buckets.creativity);
        row(StepName::Fidelity, a.fidelity, b.fidelity);
        row(StepName::Sharpen, a.sharpen, b.sharpen);
        row(StepName::SharpenMethod, a.sharpenMethod, b.sharpenMethod);
        row(StepName::ColorFix, a.colorFix, b.colorFix);
        row(StepName::RestoreColors, a.colorRestore, b.colorRestore);
        row(StepName::ColorModel, a.colorModel, b.colorModel);
        row(StepName::Colors, a.colorInput, b.colorInput);
        row(StepName::KeepTone, a.keepTint, b.keepTint);
        row(StepName::AutoContrast, a.contrast, b.contrast);
        row(StepName::FilmGrain, a.filmGrain, b.filmGrain);
        row(StepName::SkinTones, a.skinTones, b.skinTones);
        row(StepName::RecoverTones, a.tone, b.tone);
        row(StepName::ToneHighlights, a.toneHighlights, b.toneHighlights);
        row(StepName::ToneShadows, a.toneShadows, b.toneShadows);
        row(StepName::Resize, a.resize, b.resize);
        row(StepName::Seed, a.seed, b.seed);
        return rest == to && name != StepName::None ? name : StepName::Settings; // something without a row, also one that is new here
    }

    std::optional<TouchUp> ChangeLast(TouchUp const& now, LastChange const& change)
    {
        if (now.actions.empty()) return {};
        TouchAction last = *now.actions.back();
        bool const color = last.tool == TouchTool::Brush || last.tool == TouchTool::Fill;
        if (change.color && color) last.a = change.color->first, last.b = change.color->second;
        if (change.strength && last.tool != TouchTool::Eraser) last.strength = *change.strength;
        if (change.map && last.tool == TouchTool::Fill) last.map = change.map, last.area = change.area;
        TouchActionPtr const made = MakeAction(std::move(last));
        if (!made) return {};
        TouchUp next = now;
        next.actions.back() = made;
        if (next == now) return {};
        return next;
    }

    // ---- the steps ---------------------------------------------------------------------------------------------

    bool EditSteps::Show(uint64_t photo, bool undo, SettingsStep const& now)
    {
        if (photo == m_photo && !m_gone) return false;
        // Not Settle: settings that changed on the way here (16x goes off with a new picture) would become a step of the photo that
        // goes, and with it would go what was undone there.
        SettleMoves();
        if (auto const it = m_photos.find(m_photo); it != m_photos.end())
        {
            it->second.DropSettings();
            if (it->second.Size() == 0) m_photos.erase(it);
        }
        m_photo = photo;
        m_undo = undo;
        m_gone = false;
        m_last = false;
        m_settled = now;
        return true;
    }

    void EditSteps::Forget(uint64_t photo)
    {
        m_photos.erase(photo);
        if (photo != m_photo) return;
        m_gone = true;
        m_undo = false;
        m_last = false;
        m_moves.reset();
    }

    void EditSteps::ForgetAll()
    {
        m_photos.clear();
        Forget(m_photo);
    }

    bool EditSteps::Note(SettingsStep const& now)
    {
        if (!m_undo || now == m_settled) return false; // also a second, late note of the same change
        SettleMoves();
        m_last = false;
        return true;
    }

    void EditSteps::Did(TouchUp from, TouchUp to, SettingsStep const& now)
    {
        if (!m_undo) return;
        Settle(now);
        StepName const name = NameOf(from, to);
        if (name == StepName::None) return;
        m_last = name == StepName::Brush || name == StepName::Fill || name == StepName::Dodge || name == StepName::Burn || name == StepName::LastColor ||
                 name == StepName::LastStrength || name == StepName::LastArea;
        m_photos[m_photo].Add(std::move(from), std::move(to));
    }

    void EditSteps::Moves(StepName slider, TouchUp const& from, TouchUp to, SettingsStep const& now)
    {
        if (!m_undo) return;
        if (m_moves && m_moves->slider == slider && now == m_settled) m_moves->to = std::move(to);
        else
        {
            Settle(now);
            m_moves = Moving{slider, from, std::move(to)};
        }
        if (slider != StepName::LastStrength) m_last = false;
    }

    void EditSteps::SettleMoves()
    {
        std::optional<Moving> moved;
        std::swap(moved, m_moves);
        if (moved && m_undo) m_photos[m_photo].Add(std::move(moved->from), std::move(moved->to));
    }

    // At most one of the two is open: Note closes a slider on its way, and Moves settles changed settings first. So the steps are in the order in
    // which the user began them.
    void EditSteps::Settle(SettingsStep const& now)
    {
        SettleMoves();
        if (m_undo && !(now == m_settled))
        {
            m_photos[m_photo].AddSettings(m_settled, now);
            m_last = false;
        }
        m_settled = now;
    }

    StepName EditSteps::Name(int by, SettingsStep const& now) const
    {
        if (!m_undo) return StepName::None;
        StepName open = m_moves ? NameOf(m_moves->from, m_moves->to) : StepName::None;
        if (!(now == m_settled)) open = NameOf(m_settled, now);
        if (open != StepName::None) return by < 0 ? open : StepName::None; // a new step: there is nothing to take again
        auto const it = m_photos.find(m_photo);
        Step const* const next = it == m_photos.end() ? nullptr : by < 0 ? it->second.NextUndo() : it->second.NextRedo();
        return !next ? StepName::None : next->settings ? NameOf(next->from, next->to) : NameOf(next->touchFrom, next->touchTo);
    }

    EditSteps::Step const* EditSteps::Look(int by, SettingsStep const& now)
    {
        if (!m_undo) return nullptr;
        Settle(now);
        auto const it = m_photos.find(m_photo);
        return it == m_photos.end() ? nullptr : by < 0 ? it->second.NextUndo() : it->second.NextRedo();
    }

    void EditSteps::Took(int by, SettingsStep const& now)
    {
        if (auto const it = m_photos.find(m_photo); it != m_photos.end()) by < 0 ? it->second.Undo() : it->second.Redo();
        m_settled = now;
        m_last = false;
    }
}
