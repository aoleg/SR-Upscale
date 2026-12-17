// Zoom and pan arithmetic of the viewer (UI design 5.1), in physical pixels. Plain C++, testable on its own.
//
// The image is the displayed output: source times scale, reduced when it is over the size a graphics card can show in
// one piece (UI design 5.5). Zoom is screen pixels per image pixel; 1 is 100 %.
#pragma once

namespace srup_app
{
    struct ViewState
    {
        double imageW = 0, imageH = 0; // the displayed image at 100 %
        double viewW = 0, viewH = 0;   // the pane
        double zoom = 1;               // screen pixels per image pixel
        double ox = 0, oy = 0;         // the image's top-left corner in the pane
        bool fit = true;               // follows the pane's size
    };

    constexpr double kMaxZoom = 4.0;   // the wheel stops at 400 %
    constexpr double kWheelStep = 1.25; // zoom factor per wheel notch

    bool HasImage(ViewState const& v);
    // The whole image in the pane (capped at 400 % for a tiny image).
    double FitZoom(ViewState const& v);
    // The zoom at which the image covers the pane in both directions.
    double CoverZoom(ViewState const& v);
    // Centres an axis the image does not fill; otherwise keeps the image's edges at or beyond the pane's.
    void Clamp(ViewState& v);
    void SetFit(ViewState& v);
    // Zooms so that the image point under (sx, sy) stays there, then clamps. At or below fit the view becomes fit.
    void ZoomAt(ViewState& v, double zoom, double sx, double sy);
    // A click: from fit to 100 % (or the zoom that covers the pane, if more), centred on the clicked point; from any
    // zoomed level back to fit.
    void ToggleZoomAt(ViewState& v, double sx, double sy);
    // Wheel notches (fractions for fine wheels and touchpads; positive zooms in): 1.25 per notch, snapping to 100 %,
    // 200 % and 400 % when passing them, between fit and 400 %.
    void WheelZoom(ViewState& v, double notches, double sx, double sy);
    void PanBy(ViewState& v, double dx, double dy);
    // The part of the pane's width the picture covers, as fractions of the width (0 to 1): where the before | after
    // divider may go. Without an image, the whole width.
    void PictureSpan(ViewState const& v, double& left, double& right);
    // A new pane size: fit stays fit; a zoomed view keeps its centre point.
    void ResizeView(ViewState& v, double viewW, double viewH);
    // A new image size (another file, or another scale): back to fit.
    void SetImage(ViewState& v, double imageW, double imageH);
}
