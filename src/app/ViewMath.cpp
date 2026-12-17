#include "ViewMath.h"

#include <algorithm>
#include <cmath>

namespace srup_app
{
    namespace
    {
        constexpr double kEpsilon = 1e-9;

        double ClampAxis(double offset, double scaled, double view)
        {
            if (scaled <= view + kEpsilon) return (view - scaled) / 2; // does not fill the axis: centred
            return std::clamp(offset, view - scaled, 0.0);
        }
    }

    bool HasImage(ViewState const& v) { return v.imageW > 0 && v.imageH > 0 && v.viewW > 0 && v.viewH > 0; }

    double FitZoom(ViewState const& v)
    {
        if (!HasImage(v)) return 1;
        return std::min({v.viewW / v.imageW, v.viewH / v.imageH, kMaxZoom});
    }

    double CoverZoom(ViewState const& v)
    {
        if (!HasImage(v)) return 1;
        return std::max(v.viewW / v.imageW, v.viewH / v.imageH);
    }

    void Clamp(ViewState& v)
    {
        if (!HasImage(v)) return;
        v.ox = ClampAxis(v.ox, v.imageW * v.zoom, v.viewW);
        v.oy = ClampAxis(v.oy, v.imageH * v.zoom, v.viewH);
    }

    void SetFit(ViewState& v)
    {
        v.fit = true;
        v.zoom = FitZoom(v);
        Clamp(v);
    }

    void ZoomAt(ViewState& v, double zoom, double sx, double sy)
    {
        if (!HasImage(v)) return;
        double const fit = FitZoom(v);
        if (zoom <= fit + kEpsilon)
        {
            SetFit(v);
            return;
        }
        double const px = (sx - v.ox) / v.zoom, py = (sy - v.oy) / v.zoom;
        v.zoom = zoom;
        v.fit = false;
        v.ox = sx - px * zoom;
        v.oy = sy - py * zoom;
        Clamp(v);
    }

    void ToggleZoomAt(ViewState& v, double sx, double sy)
    {
        if (!HasImage(v)) return;
        if (!v.fit)
        {
            SetFit(v);
            return;
        }
        double const zoom = std::max(1.0, CoverZoom(v));
        if (zoom <= FitZoom(v) + kEpsilon) return; // already shows every pixel and fills the pane
        double const px = std::clamp((sx - v.ox) / v.zoom, 0.0, v.imageW);
        double const py = std::clamp((sy - v.oy) / v.zoom, 0.0, v.imageH);
        v.zoom = zoom;
        v.fit = false;
        v.ox = v.viewW / 2 - px * zoom;
        v.oy = v.viewH / 2 - py * zoom;
        Clamp(v);
    }

    void WheelZoom(ViewState& v, double notches, double sx, double sy)
    {
        if (!HasImage(v) || notches == 0) return;
        double const fit = FitZoom(v);
        double const top = std::max(kMaxZoom, fit);
        double const from = v.zoom;
        double to = from * std::pow(kWheelStep, notches);
        // Snap to the first of 100 %, 200 % and 400 % passed on the way.
        if (to > from)
        {
            for (double s : {1.0, 2.0, 4.0})
                if (from < s - kEpsilon && to > s)
                {
                    to = s;
                    break;
                }
        }
        else
        {
            for (double s : {4.0, 2.0, 1.0})
                if (from > s + kEpsilon && to < s)
                {
                    to = s;
                    break;
                }
        }
        to = std::clamp(to, fit, top);
        ZoomAt(v, to, sx, sy);
    }

    void PanBy(ViewState& v, double dx, double dy)
    {
        v.ox += dx;
        v.oy += dy;
        Clamp(v);
    }

    void ResizeView(ViewState& v, double viewW, double viewH)
    {
        double const cx = v.viewW / 2, cy = v.viewH / 2;
        double const px = v.zoom > 0 ? (cx - v.ox) / v.zoom : 0, py = v.zoom > 0 ? (cy - v.oy) / v.zoom : 0;
        v.viewW = viewW;
        v.viewH = viewH;
        if (!HasImage(v)) return;
        if (v.fit || v.zoom <= FitZoom(v) + kEpsilon)
        {
            SetFit(v);
            return;
        }
        v.ox = viewW / 2 - px * v.zoom;
        v.oy = viewH / 2 - py * v.zoom;
        Clamp(v);
    }

    void SetImage(ViewState& v, double imageW, double imageH)
    {
        v.imageW = imageW;
        v.imageH = imageH;
        SetFit(v);
    }

    void PictureSpan(ViewState const& v, double& left, double& right)
    {
        left = 0;
        right = 1;
        if (!HasImage(v) || v.viewW <= 0) return;
        left = std::clamp(v.ox / v.viewW, 0.0, 1.0);
        right = std::clamp((v.ox + v.imageW * v.zoom) / v.viewW, left, 1.0);
    }
}
