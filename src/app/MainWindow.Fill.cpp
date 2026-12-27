// Fill in Touch-up: a click finds the object there and lays the color on it (ObjectFinder.h). The network looks at the photo as soon as the
// tool is chosen, on a thread of its own, so that a click is answered at once; it always sees the photo as it was read, whatever the sliders
// say. The fill is one more action of the photo, like a stroke (EditTouch), and keeps the area that was found: nothing is looked for again.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    // Fill is chosen and can be used; also while the eyedropper picks a color for it.
    bool MainWindow::FillReady() const
    {
        ViewTool const tool = ActiveTool();
        return (tool == ViewTool::Fill || (tool == ViewTool::Pick && m_toolBefore == ViewTool::Fill)) && m_image && m_objects && m_fillWorker && HasSelectionModel();
    }

    ObjectFinder::Where MainWindow::FinderWhere() const { return {SelectionModelFile(), ColorizeDevice()}; }

    // Wherever the tool, the photo or the model may have become another. What the network needs on the card is there only as long as the tool is.
    void MainWindow::SyncFill()
    {
        if (!m_objects || !m_fillWorker) return;
        if (m_fillsAsked && m_fillAskedOf.lock() != m_image) DropFills();
        std::shared_ptr<ImagePyramid const> photo = FillReady() ? m_image : nullptr;
        if (photo == m_fillPhoto) return;
        m_fillPhoto = photo;
        uint64_t const number = ++*m_fillNumber;
        if (!photo)
        {
            m_fillWorker->Post([finder = m_objects, newest = m_fillNumber, number] {
                if (*newest == number) finder->Release();
            });
            return;
        }
        m_fillWorker->Post([finder = m_objects, where = FinderWhere(), seen = std::weak_ptr(photo), newest = m_fillNumber, number] {
            if (*newest != number) return; // the list is being gone through
            auto const photo = seen.lock(); // held only now: many may wait here while a model is loaded
            if (!photo) return;
            try
            {
                finder->Look(where, photo); // what goes wrong here goes wrong at the click too, which tells
            }
            catch (std::bad_alloc const&)
            {
            }
        });
    }

    void MainWindow::FillAt(ViewPoint at)
    {
        ViewPlace const place = PhotoPlace();
        if (ActiveTool() != ViewTool::Fill || !FillReady() || !place.Ok() || !Reaches(place, at, {})) return; // without the model the panel says what is missing
        // The second click of a double-click is no other fill, and it may have moved by a pixel, to a point with an area a little different.
        TouchPanel const& values = Ctx().settings.touch;
        FillPress const press{GetTickCount64(), m_current, at, values.color, values.strength, values.area};
        double const reach = 6 * ViewerPanel().CompositionScaleX();
        bool const twice = m_fillPress && press.ms - m_fillPress->ms <= GetDoubleClickTime() && m_fillPress->item == press.item && m_fillPress->color == press.color &&
                           m_fillPress->strength == press.strength && m_fillPress->area == press.area && std::hypot(at.x - m_fillPress->at.x, at.y - m_fillPress->at.y) <= reach;
        m_fillPress = press;
        if (twice) return;
        SyncFill();
        SettleMoving(); // its step comes before this one
        StopPreview();  // it would keep the card until its next tile is there, and with this fill the tile is of no use
        PixelSize const size{m_image->Width(), m_image->Height()};
        TouchPoint point = TouchPointAt(place, at);
        point.x = std::clamp(point.x, 0, int32_t(4 * size.w) - 1); // the right and the bottom edge belong to the last pixel
        point.y = std::clamp(point.y, 0, int32_t(4 * size.h) - 1);
        ++m_fillsAsked;
        m_fillAskedOf = m_image;
        TouchNote("a click of Fill");
        FindObject({m_current, m_image, point, float(point.x / 4.0 / size.w), float(point.y / 4.0 / size.h)});
        UpdateToolPointer();
        UpdateTouchUi(); // Undo
    }

    void MainWindow::FindObject(FillClick click)
    {
        m_fillWorker->Post([weak = get_weak(), dispatcher = DispatcherQueue(), finder = m_objects, where = FinderWhere(), click = std::move(click), number = m_fillClicks] {
            FoundAreas areas;
            EngineError error;
            try
            {
                error = finder->Find(where, click.photo, click.x, click.y, areas);
            }
            catch (std::bad_alloc const&)
            {
                error.status = SRUP_E_HOST_OUT_OF_MEMORY;
            }
            if (click.again) finder->Release(); // on so full a card the next tiles need its place
            dispatcher.TryEnqueue([weak, click, number, areas, error] {
                if (auto self = weak.get(); self && !self->m_closing) self->OnFillAnswer(click, number, areas, error);
            });
        });
    }

    void MainWindow::OnFillAnswer(FillClick click, uint64_t number, FoundAreas const& areas, EngineError const& error)
    {
        if (error.status == SRUP_E_DEVICE_LOST && m_engine) // whoever asked: nothing on the card can be used any more
            m_engine->DeviceLost([weak = get_weak()] {
                auto self = weak.get();
                if (!self || self->m_closing) return;
                self->m_modelState = ModelState::NotLoaded;
                self->m_loadedModel.clear();
                self->UpdateModelUi();
            });
        if (number != m_fillClicks) return; // taken back
        if (error.status == SRUP_E_DEVICE_OUT_OF_MEMORY && !click.again && m_engine && !m_running && !m_videoRunning)
        {
            // The upscaler may keep more for its next tiles than this needs.
            click.again = true;
            m_engine->Trim([weak = get_weak(), click, number] {
                if (auto self = weak.get(); self && !self->m_closing && number == self->m_fillClicks) self->FindObject(click);
            });
            return;
        }
        --m_fillsAsked;
        bool const added = click.item == m_current && click.photo == m_image && OnObjectFound(click.point, areas, error);
        if (!added) RequestPreview(); // the click has stopped it
        UpdateToolPointer();
        UpdateTouchUi();
    }

    // Takes back the clicks that still wait for their object. false: there are none.
    bool MainWindow::DropFills()
    {
        if (!m_fillsAsked) return false;
        m_fillsAsked = 0;
        ++m_fillClicks;
        m_fillPress.reset();
        UpdateToolPointer();
        RequestPreview(); // the click has stopped it
        return true;
    }

    // true: the photo has the fill.
    bool MainWindow::OnObjectFound(TouchPoint point, FoundAreas const& areas, EngineError const& error)
    {
        if (EditsOff() || !StepsHere()) return false;
        if (m_stroke) return false; // another tool draws already
        if (!error.Ok())
        {
            if (error.status == SRUP_E_NOT_FOUND) RenewSelectionModel(); // the file is gone: the panel offers it again
            ShowMessage(error.status == SRUP_E_DEVICE_OUT_OF_MEMORY ? StrF(L"MsgFillNoMemory", {FormatBytes(error.neededBytes), FormatBytes(error.freeBytes)})
                        : error.status == SRUP_E_HOST_OUT_OF_MEMORY ? Str(L"MsgHostMemory")
                        : error.status == SRUP_E_DEVICE_LOST        ? Str(L"MsgDeviceLost")
                                                                    : StrF(L"MsgFillFailed", {std::wstring(to_hstring(error.message))}),
                        InfoBarSeverity::Error);
            return false;
        }
        SettleMoving();
        TouchPanel const& values = Ctx().settings.touch;
        size_t const area = size_t(std::clamp(values.area, 0, int32_t(areas.size()) - 1));
        if (!areas[area])
        {
            m_steps.CloseLast(); // another Area is meant for the next click, not for the fill before this one
            ShowMessage(Str(L"MsgFillNothing"), InfoBarSeverity::Informational);
            return false;
        }
        TouchAction fill;
        fill.tool = TouchTool::Fill;
        fill.a = values.color.a;
        fill.b = values.color.b;
        fill.strength = uint8_t(values.strength);
        fill.area = uint8_t(area);
        fill.points = std::make_shared<std::vector<TouchPoint> const>(1, point);
        fill.map = areas[area];
        TouchUp next = TouchSeen();
        // A second click on the same thing, as of a double-click: it is filled already.
        if (!next.actions.empty() && fill.strength == 100)
            if (TouchAction const& last = *next.actions.back();
                last.tool == TouchTool::Fill && last.strength == 100 && last.a == fill.a && last.b == fill.b && *last.map == *fill.map)
                return false;
        TouchActionPtr const action = MakeAction(std::move(fill));
        if (!action) return false;
        next.actions.push_back(action);
        if (!FitsRecord(next.actions))
        {
            ShowMessage(Str(L"MsgTouchUpFull"), InfoBarSeverity::Warning);
            return false;
        }
        // Its tiles first, from the click on.
        if (ViewPlace const place = PhotoPlace(); place.Ok())
        {
            double const z = m_view.zoom * m_shownReduction;
            ViewPoint const at = ScreenAt(place, {point.x / 4.0, point.y / 4.0});
            m_previewFocusX = (at.x - m_view.ox) / z;
            m_previewFocusY = (at.y - m_view.oy) / z;
            m_previewFocusSet = true;
        }
        m_fillFound = {m_current, point, areas};
        EditTouch(std::move(next));
        if (!FillReady()) m_steps.CloseLast(); // the tool was left meanwhile: its color is no longer this fill's
        TouchNote("an object is filled");
        return true;
    }

    // Another Area is chosen: the last fill gets it, as long as nothing else was done.
    void MainWindow::ChangeFillArea()
    {
        TouchUp const now = TouchSeen();
        if (m_gesture.Strokes() || now.actions.empty() || m_fillFound.item != m_current) return;
        TouchAction const& last = *now.actions.back();
        if (last.tool != TouchTool::Fill || !(last.points->front() == m_fillFound.point)) return;
        LastChange change;
        change.area = uint8_t(std::clamp(Ctx().settings.touch.area, 0, int32_t(m_fillFound.areas.size()) - 1));
        change.map = m_fillFound.areas[change.area];
        if (change.map) ChangeLastTouch(change, false);
    }
}
