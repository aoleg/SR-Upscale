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
        m_fillWorker->Post([finder = m_objects, where = FinderWhere(), photo, newest = m_fillNumber, number] {
            if (*newest != number) return; // the list is being gone through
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
        SyncFill();
        SettleMoving(); // its step comes before this one
        PixelSize const size{m_image->Width(), m_image->Height()};
        TouchPoint point = TouchPointAt(place, at);
        point.x = std::clamp(point.x, 0, int32_t(4 * size.w) - 1); // the right and the bottom edge belong to the last pixel
        point.y = std::clamp(point.y, 0, int32_t(4 * size.h) - 1);
        ++m_fillsAsked;
        UpdateToolPointer();
        TouchNote("a click of Fill");
        m_fillWorker->Post([weak = get_weak(), dispatcher = DispatcherQueue(), finder = m_objects, where = FinderWhere(), photo = m_image, id = m_current, point, size] {
            FoundAreas areas;
            EngineError error;
            try
            {
                error = finder->Find(where, photo, float(point.x / 4.0 / size.w), float(point.y / 4.0 / size.h), areas);
            }
            catch (std::bad_alloc const&)
            {
                error.status = SRUP_E_HOST_OUT_OF_MEMORY;
            }
            dispatcher.TryEnqueue([weak, id, photo, point, areas, error] {
                auto self = weak.get();
                if (!self) return;
                --self->m_fillsAsked;
                if (self->m_closing) return;
                self->UpdateToolPointer();
                if (id == self->m_current && photo == self->m_image) self->OnObjectFound(point, areas, error);
            });
        });
    }

    void MainWindow::OnObjectFound(TouchPoint point, FoundAreas const& areas, EngineError const& error)
    {
        if (EditsOff() || !StepsHere()) return;
        if (m_stroke) return; // another tool draws already
        if (!error.Ok())
        {
            if (error.status == SRUP_E_NOT_FOUND) RenewSelectionModel(); // the file is gone: the panel offers it again
            ShowMessage(error.status == SRUP_E_DEVICE_OUT_OF_MEMORY ? StrF(L"MsgFillNoMemory", {FormatBytes(error.neededBytes), FormatBytes(error.freeBytes)})
                        : error.status == SRUP_E_HOST_OUT_OF_MEMORY ? Str(L"MsgHostMemory")
                        : error.status == SRUP_E_DEVICE_LOST        ? Str(L"MsgDeviceLost")
                                                                    : StrF(L"MsgFillFailed", {std::wstring(to_hstring(error.message))}),
                        InfoBarSeverity::Error);
            return;
        }
        SettleMoving();
        TouchPanel const& values = Ctx().settings.touch;
        size_t const area = size_t(std::clamp(values.area, 0, int32_t(areas.size()) - 1));
        if (!areas[area])
        {
            ShowMessage(Str(L"MsgFillNothing"), InfoBarSeverity::Informational);
            return;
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
                return;
        TouchActionPtr const action = MakeAction(std::move(fill));
        if (!action) return;
        next.actions.push_back(action);
        if (!FitsRecord(next.actions))
        {
            ShowMessage(Str(L"MsgTouchUpFull"), InfoBarSeverity::Warning);
            return;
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
    }

    // Another Area is chosen: the last fill gets it, as long as nothing else was done.
    void MainWindow::ChangeFillArea()
    {
        TouchUp const now = TouchSeen();
        if (m_gesture.Drawing() || now.actions.empty() || m_fillFound.item != m_current) return;
        TouchAction const& last = *now.actions.back();
        if (last.tool != TouchTool::Fill || !(last.points->front() == m_fillFound.point)) return;
        LastChange change;
        change.area = uint8_t(std::clamp(Ctx().settings.touch.area, 0, int32_t(m_fillFound.areas.size()) - 1));
        change.map = m_fillFound.areas[change.area];
        if (change.map) ChangeLastTouch(change, false);
    }
}
