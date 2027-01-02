// Recover tones in the viewer while it changes (LiveLook.h): Highlights, Shadows and the switch. The photo is made at three places of the slider, without the model and in
// small, when the pointer rests over it; from then on the card changes every frame. No tile is made while the pointer is down. Once it is let go what is on screen is
// changed for good, and then the tiles are made as for any other change: they take its place one by one. Typing, the arrow keys and Undo go the same way. Where this
// cannot be, the tiles come as for any other change. What is saved never comes from here.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        constexpr wchar_t kLook[] = L"look"; // m_afterSignature of a picture that was changed here
        constexpr double kMostTone = 1.5;    // of Highlights and Shadows

        std::shared_ptr<LookMaps> MapsOf(HostImage const& photo, ToneStep tone, std::function<void(ToneStep&, double)> const& at, bool colors)
        {
            auto maps = std::make_shared<LookMaps>();
            maps->colors = colors;
            std::vector<float> rgb(size_t(photo.w) * photo.h * 3), px;
            for (uint32_t y = 0; y < photo.h; ++y)
            {
                uint8_t const* s = photo.Row(y);
                float* d = rgb.data() + size_t(y) * photo.w * 3;
                for (uint32_t x = 0; x < photo.w; ++x, s += 4, d += 3) d[0] = s[2] / 255.0f, d[1] = s[1] / 255.0f, d[2] = s[0] / 255.0f;
            }
            for (int i = 0; i < 3; ++i)
            {
                px = rgb;
                ToneStep step = tone;
                at(step, LookMaps::kPlaces[i]);
                ApplyToneStep(step, px.data(), int32_t(photo.w), int32_t(photo.h), {});
                if (!AddLook(*maps, i, px.data(), photo.w, photo.h, 1024)) return nullptr;
            }
            return maps;
        }
    }

    SerialWorker& MainWindow::LookWorker()
    {
        if (!m_lookWorker)
        {
            m_lookWorker = std::make_unique<SerialWorker>();
            m_lookWorker->Post([] { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL); });
        }
        return *m_lookWorker;
    }

    void MainWindow::SetupLook()
    {
        for (auto const& [slider, kind] : {std::pair{ToneHighlightsSlider(), LookKind::Highlights}, std::pair{ToneShadowsSlider(), LookKind::Shadows}})
        {
            slider.PointerEntered([this, kind = kind](auto const&, auto const&) {
                m_lookHovers = kind;
                if (!m_lookHover)
                {
                    m_lookHover = DispatcherQueue().CreateTimer();
                    m_lookHover.Interval(std::chrono::milliseconds(150)); // (not for one that only passes)
                    m_lookHover.IsRepeating(false);
                    m_lookHover.Tick([weak = get_weak()](auto const&, auto const&) {
                        if (auto const self = weak.get(); self && !self->m_closing) self->PrepareLook(self->m_lookHovers);
                    });
                }
                m_lookHover.Stop();
                m_lookHover.Start();
            });
            slider.PointerExited([this](auto const&, auto const&) {
                if (m_lookHover) m_lookHover.Stop();
            });
            auto const mouse = [](Input::PointerRoutedEventArgs const& e) { return e.Pointer().PointerDeviceType() == Microsoft::UI::Input::PointerDeviceType::Mouse; };
            slider.AddHandler(UIElement::PointerPressedEvent(), box_value(Input::PointerEventHandler([this, kind = kind, mouse](IInspectable const& sender, Input::PointerRoutedEventArgs const& e) {
                if (!e.GetCurrentPoint(sender.as<UIElement>()).Properties().IsLeftButtonPressed()) return;
                SliderHeld(true, mouse(e), e.Pointer().PointerId());
                if (m_tonesMoved) LookSlides(); // a press beside the thumb has moved it already
                else PrepareLook(kind);
            })), true);
            auto const released = box_value(Input::PointerEventHandler([this, mouse](auto const&, Input::PointerRoutedEventArgs const& e) { SliderHeld(false, mouse(e), e.Pointer().PointerId()); }));
            for (RoutedEvent const& e : {UIElement::PointerReleasedEvent(), UIElement::PointerCanceledEvent(), UIElement::PointerCaptureLostEvent()}) slider.AddHandler(e, released, true);
        }
    }

    // One of them has moved. true: under the pointer, so only the card follows, if it can; the rest hears of it at the end (SliderLetGo).
    bool MainWindow::LookSlides()
    {
        if (!m_slider.held) return false;
        if (!m_slider.moved) *m_lookNewest = ++m_look.number, TouchNote("the slider moves, and no tile is made"); // (nor does what it was let go at before get into the picture)
        SliderMoves();
        if (m_afterTimer) m_afterTimer.Stop();
        m_tonesMoved = m_look.wanted = false;
        m_look.due = true;
        if (LookNext const next = LookMoves(); next == LookNext::Same || next == LookNext::No) LookEnds();
        NoteStep();
        return true;
    }

    // Another photo, or none.
    void MainWindow::ForgetLook()
    {
        LookEnds();
        uint64_t const number = m_look.number + 1;
        m_look = {};
        m_look.number = number;
        *m_lookNewest = number;
    }

    void MainWindow::LookEnds(bool laid)
    {
        if (!std::exchange(m_look.on, false) || !m_renderer) return;
        if (laid) m_renderer->LeaveLook();
        else m_renderer->SetLook({});
        RequestRender();
    }

    // All that the tiles come of, but for this control and the touch-up.
    std::wstring MainWindow::LookRest(UpscaleOptions o, LookKind kind) const
    {
        switch (kind)
        {
        case LookKind::Highlights: o.toneHighlights = -1; break; // a place that it never has: so the text stays the same
        case LookKind::Shadows: o.toneShadows = -1; break;
        case LookKind::Tones: o.tone = false; break;
        }
        return std::to_wstring(m_current) + L"|" + JobKeyBase(m_current, o);
    }

    // Where the control stands, 0..1.
    double MainWindow::LookPlace(LookKind kind, UpscaleOptions const& o)
    {
        switch (kind)
        {
        case LookKind::Highlights: return o.toneHighlights / kMostTone;
        case LookKind::Shadows: return o.toneShadows / kMostTone;
        default: return o.tone ? 1 : 0;
        }
    }

    // The picture on screen stays as it is while the card changes it.
    bool MainWindow::LookHolds() const { return m_look.on && m_look.rest == LookRest(InEffect(m_current), m_look.kind); }
    // The "after" side is one that was changed here, and its tiles are still to come.
    bool MainWindow::LookKept() const { return m_after && m_afterSignature == kLook && !m_look.kept.empty() && m_look.kept == LookRest(InEffect(m_current), m_look.keptKind); }

    // Where the control stood for what is on screen; nothing: that is not known, or not of this photo with the other settings as they are.
    std::optional<double> MainWindow::LookShown(LookKind kind) const
    {
        if (m_look.on) return kind == m_look.kind ? std::optional(m_look.look.was) : std::nullopt;
        auto const it = m_work.find(m_current);
        if (it == m_work.end()) return std::nullopt;
        ItemWork const& w = it->second;
        // Where there is no tile the photo is seen, and it has to have the tones, too.
        if (m_standInShown != m_standInAsked && !(m_after && w.job && w.job->TilesDone() == w.job->Grid().tile_count)) return std::nullopt;
        auto const as = [&](UpscaleOptions const& from) { // the settings as they are, but for this one
            UpscaleOptions to = InEffect(m_current);
            if (kind == LookKind::Highlights) to.toneHighlights = from.toneHighlights;
            else if (kind == LookKind::Shadows) to.toneShadows = from.toneShadows;
            else to.tone = from.tone;
            return to;
        };
        if (!m_look.kept.empty())
            if (UpscaleOptions const to = as(m_look.keptOptions); JobKeyBase(m_current, to) == JobKeyBase(m_current, m_look.keptOptions)) return LookPlace(kind, to);
        if (!w.job) return std::nullopt;
        UpscaleOptions const to = as(w.options);
        return JobKeyBase(m_current, to) == w.base ? std::optional(LookPlace(kind, to)) : std::nullopt;
    }

    // What the adapter for the tones has seen of this photo; nullptr: nothing yet.
    Engine::Fields MainWindow::LookFields() const
    {
        Adapters::Entry const* const tone = InstalledTone();
        auto const it = m_work.find(m_current);
        if (!tone || !m_image || it == m_work.end()) return nullptr;
        auto const fields = it->second.fields.find(tone->Key());
        return fields == it->second.fields.end() ? nullptr : fields->second;
    }

    // Of which photo the small pictures are, with what else is set; empty: they cannot be.
    std::wstring MainWindow::LookMapsKey(LookKind kind) const
    {
        Engine::Fields const fields = LookFields();
        if (!fields) return {};
        UpscaleOptions const o = InEffect(m_current);
        auto const number = [](void const* p) { return std::to_wstring(reinterpret_cast<uintptr_t>(p)) + L","; };
        return std::to_wstring(int(kind)) + L"," + number(fields.get()) + number(m_image.get()) + (kind == LookKind::Highlights ? L"" : std::to_wstring(o.toneHighlights)) + L"," +
               (kind == LookKind::Shadows ? L"" : std::to_wstring(o.toneShadows)) + L"," + std::to_wstring(int(o.colorRestore)) + (GuidedIn(o) ? L"g" : L"");
    }

    // The three small pictures.
    void MainWindow::PrepareLook(LookKind kind)
    {
        if (m_closing || !m_renderer || !m_renderer->CanLook()) return;
        std::wstring const key = LookMapsKey(kind);
        if (key.empty() || key == m_look.mapsKey) return; // there, on its way, or it has failed
        ItemWork const& w = m_work.find(m_current)->second;
        UpscaleOptions const o = InEffect(m_current);
        // Colors that a model gives come after the tones, and the change leaves them as they are.
        bool const colors = o.colorRestore == ColorRestoreMode::Never || (o.colorRestore != ColorRestoreMode::Always && !GuidedIn(o) && w.chroma.empty() && w.overlay.empty() && !w.painted);
        m_look.maps = nullptr;
        m_look.mapsKey = key;
        m_look.making = true;
        LookWorker().Post([weak = get_weak(), dispatcher = DispatcherQueue(), photo = std::shared_ptr<ImagePyramid const>(m_image), kind, colors, key,
                           tone = ToneStep{Ctx().engine.srup_tone_apply, LookFields(), o.toneHighlights, o.toneShadows}] {
            std::shared_ptr<LookMaps> maps;
            try
            {
                HostImage const* from = &photo->levels[0];
                for (HostImage const& l : photo->levels)
                    if (std::max(l.w, l.h) >= 1024 && l.w < from->w) from = &l;
                maps = MapsOf(*from, tone, [kind](ToneStep& step, double at) {
                    if (kind == LookKind::Highlights) step.highlights = at * kMostTone;
                    else if (kind == LookKind::Shadows) step.shadows = at * kMostTone;
                    else step.highlights *= at, step.shadows *= at;
                }, colors);
            }
            catch (std::bad_alloc const&)
            {
            }
            dispatcher.TryEnqueue([weak, maps, key] {
                if (auto const self = weak.get()) self->LookReady(key, maps);
            });
        });
    }

    void MainWindow::LookReady(std::wstring const& key, std::shared_ptr<LookMaps const> maps)
    {
        if (m_closing || key != m_look.mapsKey) return;
        m_look.making = false;
        if (maps) m_look.maps = std::move(maps), TouchNote("the slider can move");
        if (std::exchange(m_look.wanted, false) && m_look.maps) LookMoves();
        if (!m_slider.held && std::exchange(m_look.due, false)) OnJobOptionsChanged();
    }

    MainWindow::LookNext MainWindow::LookMoves()
    {
        if (m_look.on && !LookHolds()) LookEnds();
        UpscaleOptions const o = InEffect(m_current);
        if (!m_renderer || !m_renderer->CanLook() || !m_image || !HasImage(m_view) || o.resize.mode == ResizeMode::Auto) return LookNext::No; // (training buckets show a part of the photo)
        bool same = false;
        for (LookKind const kind : {LookKind::Highlights, LookKind::Shadows, LookKind::Tones}) // the one that is elsewhere
        {
            auto const shown = LookShown(kind);
            if (!shown) continue;
            double const now = LookPlace(kind, o);
            if (!m_look.on && now == *shown)
            {
                same = true;
                continue;
            }
            std::wstring const key = LookMapsKey(kind);
            if (key.empty()) return LookNext::No;
            PrepareLook(kind);
            if (m_look.mapsKey != key || (!m_look.maps && !m_look.making)) return LookNext::No;
            if (!m_look.maps) return m_look.wanted = true, LookNext::Comes;
            if (!m_look.on) m_look.kind = kind, m_look.rest = LookRest(o, kind), TouchNote("the slider goes by the card");
            m_look.on = true;
            m_look.look = {m_look.maps, *shown, now};
            m_renderer->SetLook(m_look.look);
            TimeMove(MoveTime::Moved);
            RequestRender();
            return now == *shown ? LookNext::Same : LookNext::Shows;
        }
        return same ? LookNext::Same : LookNext::No;
    }

    // Other tiles are wanted (OnJobOptionsChanged). true: only since one of these is elsewhere, and what is on screen comes first; then it is asked again.
    bool MainWindow::LookTakes()
    {
        if (m_lookPasses) return false;
        if (m_slider.held && m_slider.moved && m_look.due) return true; // whatever asks
        *m_lookNewest = ++m_look.number;
        m_look.due = m_look.wanted = false;
        LookNext const next = LookMoves();
        if (next == LookNext::Comes) return m_look.due = true;
        if (next != LookNext::Shows)
        {
            LookEnds();
            if (next == LookNext::No) m_look.kept.clear();
            return false;
        }
        if (m_laying || !m_partsToLay.empty()) // it is not to be read while a tile goes in
        {
            OnToneStrengthChanged();
            return true;
        }
        KeepSide();
        ++*m_afterGeneration;
        if (m_composer) m_composer->Clear();
        m_patchesDue = 0;
        m_recolor.Stops();
        m_afterSignature.clear();
        // (With every tile there nothing else is seen, and it is made anew anyway.)
        auto const work = m_work.find(m_current);
        bool const covered = m_after && work != m_work.end() && work->second.job && work->second.job->TilesDone() == work->second.job->Grid().tile_count;
        LookWorker().Post([weak = get_weak(), dispatcher = DispatcherQueue(), after = std::shared_ptr<ImagePyramid const>(m_after), look = m_look.look, number = m_look.number, newest = m_lookNewest,
                           below = covered ? nullptr : LookBelow()]() mutable {
            auto const stopped = [&] { return *newest != number; };
            std::shared_ptr<ImagePyramid> made = after ? WithLook(*after, look, stopped) : nullptr, madeBelow = below ? WithLook(*below, look, stopped) : nullptr;
            dispatcher.TryEnqueue([weak, after = std::move(after), below = std::move(below), made, madeBelow, number] {
                if (auto const self = weak.get()) self->LookLaid(number, after, made, below, madeBelow);
            });
        });
        return true;
    }

    // What is seen where there is no tile.
    std::shared_ptr<ImagePyramid const> MainWindow::LookBelow() const { return m_standIn ? m_standIn : std::shared_ptr<ImagePyramid const>(m_image); }

    // The picture on screen has it now, in the same frame as the card stops.
    void MainWindow::LookLaid(uint64_t number, std::shared_ptr<ImagePyramid const> const& after, std::shared_ptr<ImagePyramid> const& made, std::shared_ptr<ImagePyramid const> const& below,
                              std::shared_ptr<ImagePyramid> const& madeBelow)
    {
        if (m_closing || number != m_look.number || !m_look.on) return;
        m_look.kept.clear();
        if ((!after || made) && (!below || madeBelow) && after == m_after && (!below || below == LookBelow()))
        {
            m_look.kept = m_look.rest;
            m_look.keptKind = m_look.kind;
            m_look.keptOptions = InEffect(m_current);
            if (made)
            {
                auto old = std::exchange(m_after, made);
                GiveBack(std::exchange(m_afterPlain, nullptr));
                m_plainKey.clear();
                m_afterBase.clear();
                m_afterStep = {};
                m_afterJobId = m_afterSettled = 0;
                m_afterJob.reset();
                m_afterWhole = false;
                AfterIsWhole(false);
                m_afterSignature = kLook;
                m_renderer->SetAfter(m_after);
                GiveBack(std::move(old));
            }
            TouchNote("the slider is in the picture");
            if (madeBelow)
            {
                SourceRect const all{0, 0, double(below->Width()), double(below->Height())};
                bool const first = m_standIn && m_standInFirst;
                SetStandIn(madeBelow, m_standIn ? m_standInRegion : all, m_standIn ? m_standInMade : TouchMade{}, first);
                m_afterSourceKey = kLook; // it is made properly now, and this one stays until then
            }
        }
        LookEnds(!m_look.kept.empty());
        m_lookPasses = true;
        OnJobOptionsChanged();
        m_lookPasses = false;
        RequestRender();
    }
}
