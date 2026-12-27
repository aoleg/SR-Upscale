#include "pch.h"
#include "ViewRenderer.h"

#include <microsoft.ui.xaml.media.dxinterop.h>

#include <atomic>
#include <cfloat>

namespace srup_app
{
    namespace
    {
        constexpr uint32_t kTile = 512;                    // tile size on the graphics card, before its border
        constexpr uint32_t kBorder = 8;                    // neighbours' pixels around each tile, for filtering
        // The layers, bottom first: the top two bits of a cached tile's key.
        constexpr uint64_t kSourceLayer = uint64_t(ViewLayer::Before), kAfterSourceLayer = uint64_t(ViewLayer::StandIn), kAfterLayer = uint64_t(ViewLayer::After);
        constexpr size_t kAlone = 65536; // pixels to paint that are not worth starting threads for
        constexpr int32_t kRows = 64;    // of a tile that a thread paints at a time
        constexpr D2D1_PIXEL_FORMAT kFormat{DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED};

        double Now()
        {
            static LARGE_INTEGER freq = [] {
                LARGE_INTEGER f;
                QueryPerformanceFrequency(&f);
                return f;
            }();
            LARGE_INTEGER t;
            QueryPerformanceCounter(&t);
            return t.QuadPart * 1000.0 / freq.QuadPart;
        }

        D2D1_POINT_2F Apply(D2D1_MATRIX_3X2_F const& m, float x, float y)
        {
            return {x * m._11 + y * m._21 + m._31, x * m._12 + y * m._22 + m._32};
        }

        // A cached tile's key: the layer in the top two bits, then the level and the place.
        uint64_t KeyOf(uint64_t layer, int level, uint32_t tx, uint32_t ty) { return (layer << 62) | (uint64_t(level) << 48) | (uint64_t(ty) << 24) | tx; }

        int LevelOf(uint64_t key) { return int((key >> 48) & 0x3FFF); }

        // The part of a level of `size` that such a tile holds, with its border.
        PixelRect TileRect(PixelSize size, uint32_t tx, uint32_t ty)
        {
            uint32_t const x0 = tx * kTile, y0 = ty * kTile;
            uint32_t const bx0 = x0 > kBorder ? x0 - kBorder : 0, by0 = y0 > kBorder ? y0 - kBorder : 0;
            uint32_t const bx1 = std::min(size.w, x0 + kTile + kBorder), by1 = std::min(size.h, y0 + kTile + kBorder);
            return {int32_t(bx0), int32_t(by0), int32_t(bx1 - bx0), int32_t(by1 - by0)};
        }

        PixelRect Both(PixelRect const& a, PixelRect const& b) // what they share; w = 0: nothing
        {
            int32_t const x0 = std::max(a.x, b.x), y0 = std::max(a.y, b.y), x1 = std::min(a.x + a.w, b.x + b.w), y1 = std::min(a.y + a.h, b.y + b.h);
            return x1 > x0 && y1 > y0 ? PixelRect{x0, y0, x1 - x0, y1 - y0} : PixelRect{};
        }

        bool Within(PixelRect const& a, PixelRect const& b) // a in b
        {
            return a.w <= 0 || (b.w > 0 && a.x >= b.x && a.y >= b.y && a.x + a.w <= b.x + b.w && a.y + a.h <= b.y + b.h);
        }

        // Pixels of level 0 in another level, with one more on each side: a reduced one mixes several of level 0.
        PixelRect InLevel(PixelRect const& part, HostImage const& all, HostImage const& lv)
        {
            double const fx = double(lv.w) / all.w, fy = double(lv.h) / all.h;
            int32_t const x0 = int32_t(std::floor(part.x * fx)) - 1, y0 = int32_t(std::floor(part.y * fy)) - 1;
            return {x0, y0, int32_t(std::ceil((double(part.x) + part.w) * fx)) + 1 - x0, int32_t(std::ceil((double(part.y) + part.h) * fy)) + 1 - y0};
        }

        PixelRect Around(PixelRect const& a, PixelRect const& b) // the smallest that has both
        {
            if (a.w <= 0) return b;
            if (b.w <= 0) return a;
            int32_t const x0 = std::min(a.x, b.x), y0 = std::min(a.y, b.y);
            return {x0, y0, std::max(a.x + a.w, b.x + b.w) - x0, std::max(a.y + a.h, b.y + b.h) - y0};
        }
    }

    ViewRenderer::ViewRenderer(winrt::Microsoft::UI::Xaml::Controls::SwapChainPanel const& panel) : m_panel(panel) {}

    ViewRenderer::~ViewRenderer()
    {
        if (m_panel)
            if (auto native = m_panel.try_as<ISwapChainPanelNative>()) native->SetSwapChain(nullptr);
        ReleaseDevice();
    }

    void ViewRenderer::ReleaseDevice()
    {
        m_tiles.clear();
        m_cacheBytes = 0;
        m_pass = nullptr;
        m_passFailed = false;
        m_streamBeforeBitmap = nullptr;
        m_streamAfterBitmap = nullptr;
        m_streamBeforeUploaded = m_streamAfterUploaded = nullptr;
        m_intermediate = nullptr;
        m_intermediateSize = {};
        m_target = nullptr;
        if (m_ctx) m_ctx->SetTarget(nullptr);
        m_ctx = nullptr;
        m_swapChain = nullptr;
        m_d2d = nullptr;
        m_factory = nullptr;
        m_d3d = nullptr;
    }

    bool ViewRenderer::CreateDevice()
    {
        D3D_FEATURE_LEVEL const levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0};
        UINT const flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
        HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, flags, levels, ARRAYSIZE(levels), D3D11_SDK_VERSION,
                                       m_d3d.put(), nullptr, nullptr);
        m_software = FAILED(hr);
        if (m_software)
            hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, flags, levels, ARRAYSIZE(levels), D3D11_SDK_VERSION, m_d3d.put(),
                                   nullptr, nullptr);
        if (FAILED(hr)) return false;
        D2D1_FACTORY_OPTIONS options{};
        if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, __uuidof(ID2D1Factory1), &options, m_factory.put_void()))) return false;
        auto dxgi = m_d3d.as<IDXGIDevice>();
        winrt::com_ptr<IDXGIAdapter> adapter;
        DXGI_ADAPTER_DESC card{};
        if (SUCCEEDED(dxgi->GetAdapter(adapter.put())) && SUCCEEDED(adapter->GetDesc(&card)) && card.VendorId == 0x1414 && card.DeviceId == 0x8C)
            m_software = true; // Windows' own, where there is no driver
        if (FAILED(m_factory->CreateDevice(dxgi.get(), m_d2d.put()))) return false;
        if (FAILED(m_d2d->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE, m_ctx.put()))) return false;
        m_ctx->SetUnitMode(D2D1_UNIT_MODE_PIXELS);
        CreateSwapChain();
        return m_swapChain != nullptr;
    }

    void ViewRenderer::CreateSwapChain()
    {
        auto dxgi = m_d3d.as<IDXGIDevice>();
        winrt::com_ptr<IDXGIAdapter> adapter;
        winrt::com_ptr<IDXGIFactory2> factory;
        if (FAILED(dxgi->GetAdapter(adapter.put())) || FAILED(adapter->GetParent(__uuidof(IDXGIFactory2), factory.put_void()))) return;
        DXGI_SWAP_CHAIN_DESC1 desc{};
        desc.Width = m_width;
        desc.Height = m_height;
        desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        desc.BufferCount = 2;
        desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
        desc.AlphaMode = DXGI_ALPHA_MODE_PREMULTIPLIED; // each frame is cleared opaque first (SetBackground)
        desc.Scaling = DXGI_SCALING_STRETCH;
        if (FAILED(factory->CreateSwapChainForComposition(m_d3d.get(), &desc, nullptr, m_swapChain.put()))) return;
        if (auto native = m_panel.try_as<ISwapChainPanelNative>()) native->SetSwapChain(m_swapChain.get());
        CreateTarget();
    }

    void ViewRenderer::CreateTarget()
    {
        m_target = nullptr;
        winrt::com_ptr<IDXGISurface> surface;
        if (FAILED(m_swapChain->GetBuffer(0, __uuidof(IDXGISurface), surface.put_void()))) return;
        auto props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW, kFormat);
        m_ctx->CreateBitmapFromDxgiSurface(surface.get(), &props, m_target.put());
        // One swap chain pixel per physical pixel: undo the panel's scaling to effective pixels.
        if (auto sc2 = m_swapChain.try_as<IDXGISwapChain2>())
        {
            DXGI_MATRIX_3X2_F inverse{1.0f / m_scaleX, 0, 0, 1.0f / m_scaleY, 0, 0};
            sc2->SetMatrixTransform(&inverse);
        }
    }

    void ViewRenderer::Resize(uint32_t width, uint32_t height, float scaleX, float scaleY)
    {
        width = std::max(1u, width);
        height = std::max(1u, height);
        if (width == m_width && height == m_height && scaleX == m_scaleX && scaleY == m_scaleY && m_swapChain) return;
        m_width = width;
        m_height = height;
        m_scaleX = scaleX > 0 ? scaleX : 1;
        m_scaleY = scaleY > 0 ? scaleY : 1;
        if (!m_swapChain) return; // created on the first render
        m_ctx->SetTarget(nullptr);
        m_target = nullptr;
        if (FAILED(m_swapChain->ResizeBuffers(2, m_width, m_height, DXGI_FORMAT_UNKNOWN, 0)))
        {
            ReleaseDevice();
            return;
        }
        CreateTarget();
    }

    void ViewRenderer::SetSource(std::shared_ptr<ImagePyramid const> source)
    {
        m_source = std::move(source);
        m_tiles.clear();
        m_cacheBytes = 0;
        if (m_pass) m_pass->Forget();
    }

    void ViewRenderer::SetAfter(std::shared_ptr<ImagePyramid const> after)
    {
        m_after = std::move(after);
        DropLayer(kAfterLayer);
    }

    void ViewRenderer::ReplaceAfter(std::shared_ptr<ImagePyramid const> copy) { m_after = std::move(copy); }

    void ViewRenderer::SetAfterSource(std::shared_ptr<ImagePyramid const> source, SourceRect region)
    {
        m_afterSource = std::move(source);
        m_afterSourceRegion = region;
        DropLayer(kAfterSourceLayer);
        DropPlain(); // (they are made of it, where there is one)
    }

    void ViewRenderer::DropLayer(uint64_t layer)
    {
        for (auto it = m_tiles.begin(); it != m_tiles.end();)
        {
            if (it->first >> 62 == layer)
            {
                m_cacheBytes -= it->second.bytes;
                it = m_tiles.erase(it);
            }
            else ++it;
        }
    }

    void ViewRenderer::SetStreamFrames(std::shared_ptr<HostImage const> before, std::shared_ptr<HostImage const> after)
    {
        // The frame in each texture is known by its address, which a later frame can get once this one is freed.
        if (before != m_streamBefore) m_streamBeforeUploaded = nullptr;
        if (after != m_streamAfter) m_streamAfterUploaded = nullptr;
        m_streamBefore = std::move(before);
        m_streamAfter = std::move(after);
    }

    void ViewRenderer::ClearStream()
    {
        m_streamBefore = nullptr;
        m_streamAfter = nullptr;
        m_streamBeforeBitmap = nullptr;
        m_streamAfterBitmap = nullptr;
        m_streamBeforeUploaded = m_streamAfterUploaded = nullptr;
    }

    ID2D1Bitmap1* ViewRenderer::StreamBitmap(std::shared_ptr<HostImage const> const& frame, winrt::com_ptr<ID2D1Bitmap1>& bitmap,
                                             HostImage const*& uploaded)
    {
        if (!frame || !frame->px) return nullptr;
        if (uploaded == frame.get() && bitmap) return bitmap.get();
        double const t0 = Now();
        if (bitmap)
        {
            D2D1_SIZE_U const size = bitmap->GetPixelSize();
            if (size.width != frame->w || size.height != frame->h) bitmap = nullptr;
        }
        if (!bitmap)
        {
            auto props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_NONE, kFormat);
            if (FAILED(m_ctx->CreateBitmap(D2D1::SizeU(frame->w, frame->h), frame->px.get(), static_cast<UINT32>(frame->stride), &props,
                                           bitmap.put())))
                return nullptr;
        }
        else if (FAILED(bitmap->CopyFromMemory(nullptr, frame->px.get(), static_cast<UINT32>(frame->stride))))
            return nullptr;
        uploaded = frame.get();
        ++m_stats.uploads;
        m_stats.uploadMs += Now() - t0;
        return bitmap.get();
    }

    // The player's frames: each one texture stretched over the displayed image (so a source with non-square pixels is
    // shown at its display aspect), smoothed when reduced, "after" with no smoothing when enlarged (its pixels are output
    // pixels), the "before" side enlarged with bicubic as for a still.
    void ViewRenderer::DrawStream(D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& afterPart)
    {
        D2D1_RECT_F const display = D2D1::RectF(0, 0, float(m_displayW), float(m_displayH));
        if (ID2D1Bitmap1* before = StreamBitmap(m_streamBefore, m_streamBeforeBitmap, m_streamBeforeUploaded))
        {
            m_ctx->SetTransform(displayToTarget);
            m_ctx->DrawBitmap(before, &display, 1.0f, D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC, nullptr, nullptr);
            m_ctx->SetTransform(D2D1::Matrix3x2F::Identity());
        }
        if (afterPart.left >= afterPart.right) return;
        ID2D1Bitmap1* after = StreamBitmap(m_streamAfter, m_streamAfterBitmap, m_streamAfterUploaded);
        if (!after) return;
        D2D1_SIZE_U const size = after->GetPixelSize();
        double const perPixel = std::min(m_displayW / size.width, m_displayH / size.height) * targetScale;
        m_ctx->PushAxisAlignedClip(afterPart, D2D1_ANTIALIAS_MODE_ALIASED);
        m_ctx->SetTransform(displayToTarget);
        m_ctx->DrawBitmap(after, &display, 1.0f,
                          perPixel < 1 - 1e-9 ? D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC : D2D1_INTERPOLATION_MODE_NEAREST_NEIGHBOR, nullptr, nullptr);
        m_ctx->SetTransform(D2D1::Matrix3x2F::Identity());
        m_ctx->PopAxisAlignedClip();
        ++m_stats.tilesDrawn;
    }

    void ViewRenderer::InvalidateAfter(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, bool later)
    {
        if (!m_after || m_after->levels.empty() || x1 <= x0 || y1 <= y0) return;
        for (auto& [key, tile] : m_tiles)
        {
            if (key >> 62 != kAfterLayer || size_t(LevelOf(key)) >= m_after->levels.size()) continue;
            HostImage const& lv = m_after->levels[size_t(LevelOf(key))];
            PixelRect const here = Both(InLevel({int32_t(x0), int32_t(y0), int32_t(x1 - x0), int32_t(y1 - y0)}, m_after->levels[0], lv),
                                        TileRect({lv.w, lv.h}, uint32_t(key & 0xFFFFFF), uint32_t((key >> 24) & 0xFFFFFF)));
            if (here.w <= 0) continue;
            Free(tile, true); // (it is of the pixels before)
            Changed(tile, here, later);
        }
    }

    void ViewRenderer::Changed(Tile& tile, PixelRect const& here, bool later)
    {
        tile.later = later && (tile.later || tile.dirty.w <= 0);
        tile.dirty = Around(tile.dirty, here);
        tile.fresh = {};
        tile.stamp = ++m_stamp;
        m_repaint = true;
    }

    void ViewRenderer::SetGeometry(SourceRect region, double displayW, double displayH)
    {
        if (region.x != m_region.x || region.y != m_region.y || region.w != m_region.w || region.h != m_region.h) DropPlain();
        m_region = region;
        m_displayW = displayW;
        m_displayH = displayH;
    }

    void ViewRenderer::Repaint(ViewLayer layer, PixelRect const& part, bool same)
    {
        if (part.w <= 0 || part.h <= 0) return;
        ImagePyramid const* const picture = (layer == ViewLayer::Before ? m_source : layer == ViewLayer::StandIn ? m_afterSource : m_after).get();
        if (!picture || picture->levels.empty()) return;
        for (auto& [key, tile] : m_tiles)
        {
            if (key >> 62 != uint64_t(layer)) continue;
            size_t const level = size_t((key >> 48) & 0x3FFF);
            if (level >= picture->levels.size()) continue;
            HostImage const& lv = picture->levels[level];
            PixelRect const here = Both(InLevel(part, picture->levels[0], lv), TileRect({lv.w, lv.h}, uint32_t(key & 0xFFFFFF), uint32_t((key >> 24) & 0xFFFFFF)));
            if (here.w <= 0) continue;
            Changed(tile, here, same);
        }
    }

    bool ViewRenderer::AfterHides(SourceRect const& part) const
    {
        if (!m_after || m_after->levels.empty()) return false;
        HostImage const& least = m_after->levels.back(); // (where a tile is missing, it is missing here too)
        auto const cut = [](double v, uint32_t size) { return int32_t(std::clamp(v, 0.0, double(size))); };
        int32_t const x0 = cut(std::floor(part.x * least.w) - 1, least.w), x1 = cut(std::ceil((part.x + part.w) * least.w) + 1, least.w);
        int32_t const y0 = cut(std::floor(part.y * least.h) - 1, least.h), y1 = cut(std::ceil((part.y + part.h) * least.h) + 1, least.h);
        for (int32_t y = y0; y < y1; ++y)
        {
            uint8_t const* const row = least.Row(uint32_t(y));
            for (int32_t x = x0; x < x1; ++x)
                if (row[size_t(x) * 4 + 3] != 255) return false;
        }
        return true;
    }

    bool ViewRenderer::Hidden(uint64_t layer, ImagePyramid const& src, SourceRect const& region, HostImage const& lv, PixelRect const& at) const
    {
        if (layer != kAfterSourceLayer) return false;
        double const fx = double(src.Width()) / lv.w / region.w, fy = double(src.Height()) / lv.h / region.h;
        return AfterHides({at.x * fx - region.x / region.w, at.y * fy - region.y / region.h, at.w * fx, at.h * fy});
    }

    void ViewRenderer::FindPieces(ImagePyramid const& src, SourceRect const& region, uint64_t layer, int level, uint32_t tx0, uint32_t ty0, uint32_t tx1, uint32_t ty1,
                                  PixelRect const& seen)
    {
        HostImage const& lv = src.levels[size_t(level)];
        bool const moving = m_moving && m_paint;
        for (uint32_t ty = ty0; ty <= ty1; ++ty)
            for (uint32_t tx = tx0; tx <= tx1; ++tx)
            {
                uint64_t const key = KeyOf(layer, level, tx, ty);
                PixelRect const all = TileRect({lv.w, lv.h}, tx, ty);
                auto const it = m_tiles.find(key);
                bool later = false;
                if (it != m_tiles.end())
                {
                    // (One that comes into view has an earlier picture yet.)
                    later = it->second.later = it->second.later && it->second.lastFrame + 1 >= m_frame;
                    it->second.lastFrame = m_frame;
                    if (it->second.dirty.w <= 0) continue;
                }
                PixelRect at = it != m_tiles.end() ? it->second.dirty : all;
                bool hidden = false;
                if (moving)
                {
                    at = Both(at, seen);
                    if (at.w <= 0 || (it != m_tiles.end() && Within(at, it->second.fresh))) continue;
                    hidden = Hidden(layer, src, region, lv, at);
                    if (hidden && it != m_tiles.end()) continue;
                }
                m_pieces.push_back({&src, region, key, all, at, hidden, later && !m_moving && !m_shot});
            }
    }

    bool ViewRenderer::Spent()
    {
        // (HIWORD: what waits in the queue now. A click must not wait for the rest of the portion.)
        if (m_portionFrom) return Now() - m_portionFrom >= m_portion || HIWORD(GetQueueStatus(QS_INPUT)) != 0;
        m_portionFrom = Now(); // each frame does at least one thing
        return false;
    }

    // What FindPieces has found goes to the graphics card; what can wait, once it is painted.
    void ViewRenderer::MakePieces()
    {
        std::vector<Piece> now, later;
        for (Piece& p : std::exchange(m_pieces, {})) (p.later ? later : now).push_back(std::move(p));
        MakeNow(now);
        if (m_rest) return;
        std::erase_if(later, [&](Piece const& p) {
            uint64_t const stamp = m_tiles.at(p.key).stamp;
            return std::any_of(m_late.begin(), m_late.end(), [&](auto const& l) { return l->key == p.key && l->stamp == stamp; });
        });
        if (!later.empty() && !PaintLate(later))
            for (Piece& p : later) // not beside this thread: a tile at a time, until the portion is used up
            {
                if (Spent())
                {
                    m_more = true;
                    break;
                }
                std::vector<Piece> one;
                one.push_back(std::move(p));
                MakeNow(one);
            }
        if (m_waits) m_latePainters.Wait();
        TakeLate();
    }

    // Hands them out. false: it cannot be done now.
    bool ViewRenderer::PaintLate(std::vector<Piece> const& pieces)
    {
        Paint const paint = m_paintNow ? m_paintNow() : nullptr;
        if (!paint) return false;
        std::vector<std::shared_ptr<Late>> late;
        std::vector<std::function<void()>> tasks;
        for (Piece const& p : pieces)
        {
            auto const l = std::make_shared<Late>();
            uint64_t const layer = p.key >> 62;
            l->src = layer == kAfterLayer ? m_after : layer == kAfterSourceLayer ? m_afterSource : m_source;
            l->region = p.region, l->key = p.key, l->stamp = m_tiles.at(p.key).stamp, l->tile = p.tile, l->at = p.at, l->paint = paint;
            l->px.reset(new (std::nothrow) uint8_t[p.Count() * 4]);
            if (!l->px) return false;
            for (int32_t y = 0; y < p.at.h; y += kRows)
            {
                ++l->left;
                tasks.push_back([l, r = PixelRect{p.at.x, p.at.y + y, p.at.w, std::min(kRows, p.at.h - y)}] {
                    // (The window's thread may lay new pixels into the picture meanwhile. Those read here are of no use then: the tile has another stamp.)
                    size_t const row = size_t(r.w) * 4;
                    uint8_t* const to = l->px.get() + size_t(r.y - l->at.y) * row;
                    int const level = LevelOf(l->key);
                    HostImage const& own = l->src->levels[size_t(level)];
                    try
                    {
                        if (l->paint(ViewLayer(l->key >> 62), *l->src, l->region, level, r, to, row)) l->painted = true;
                        else
                            for (int32_t i = 0; i < r.h; ++i) std::memcpy(to + size_t(i) * row, own.Row(uint32_t(r.y + i)) + size_t(r.x) * 4, row);
                    }
                    catch (...)
                    {
                        l->failed = true;
                    }
                    --l->left;
                });
            }
            late.push_back(l);
        }
        if (!m_latePainters.Add(std::move(tasks))) return false;
        m_late.insert(m_late.end(), late.begin(), late.end());
        return true;
    }

    ViewRenderer::Tile* ViewRenderer::Awaits(Late const& l)
    {
        auto const it = m_tiles.find(l.key);
        return it != m_tiles.end() && it->second.stamp == l.stamp && it->second.dirty.w > 0 && it->second.later ? &it->second : nullptr;
    }

    // Those that are finished, for as long as the portion lasts.
    void ViewRenderer::TakeLate()
    {
        double const t0 = Now();
        bool again = false;
        std::erase_if(m_late, [&](std::shared_ptr<Late> const& l) {
            Tile* const tile = Awaits(*l);
            if (!tile) return true;
            if (l->left > 0 || Spent()) return false;
            if (l->failed)
            {
                tile->later = false; // the next frame does it itself
                m_repaint = again = true;
                return true;
            }
            D2D1_RECT_U const to = D2D1::RectU(UINT32(l->at.x - l->tile.x), UINT32(l->at.y - l->tile.y), UINT32(l->at.x - l->tile.x + l->at.w), UINT32(l->at.y - l->tile.y + l->at.h));
            ++m_stats.uploads;
            if (l->painted) m_stats.painted += size_t(l->at.w) * size_t(l->at.h);
            if (SUCCEEDED(tile->bitmap->CopyFromMemory(&to, l->px.get(), UINT32(l->at.w) * 4))) Done(*tile, l->at);
            else
            {
                m_cacheBytes -= tile->bytes; // made anew by the next frame
                m_tiles.erase(l->key);
                again = true;
            }
            return true;
        });
        m_more = m_more || !m_late.empty() || again;
        m_stats.uploadMs += Now() - t0;
    }

    void ViewRenderer::DropLate()
    {
        m_latePainters.Clear();
        m_late.clear();
    }

    bool ViewRenderer::Arrived() const
    {
        return m_late.empty() || std::any_of(m_late.begin(), m_late.end(), [](auto const& l) { return l->left <= 0; });
    }

    void ViewRenderer::MakeNow(std::vector<Piece>& pieces)
    {
        if (pieces.empty()) return;
        auto const pictureOf = [&](Piece const& p) -> HostImage const& { return p.src->levels[size_t(LevelOf(p.key))]; };
        MovePieces(pieces);

        // Painted all together, before the first of them goes to the graphics card.
        if (m_paint)
        {
            double const t0 = Now();
            struct Rows
            {
                Piece* of;
                PixelRect at;
                bool painted = false;
            };
            std::vector<Rows> rows;
            size_t pixels = 0;
            for (Piece& p : pieces)
            {
                if (p.hidden || p.done) continue;
                pixels += p.Count();
                p.px.reset(new (std::nothrow) uint8_t[p.Count() * 4]); // (filled by the threads: new memory takes its time)
                if (!p.px) continue; // then without what is to be laid over it
                for (int32_t y = 0; y < p.at.h; y += kRows) rows.push_back({&p, {p.at.x, p.at.y + y, p.at.w, std::min(kRows, p.at.h - y)}});
            }
            auto const to = [&](Rows const& r) { return r.of->px.get() + size_t(r.at.y - r.of->at.y) * size_t(r.at.w) * 4; };
            auto const paint = [&](size_t i) {
                Rows& r = rows[i];
                Piece const& p = *r.of;
                r.painted = m_paint(ViewLayer(p.key >> 62), *p.src, p.region, LevelOf(p.key), r.at, to(r), size_t(r.at.w) * 4);
            };
            if (pixels < kAlone)
                for (size_t i = 0; i < rows.size(); ++i) paint(i);
            else m_painters.Run(rows.size(), paint);
            for (Rows const& r : rows) r.of->painted = r.of->painted || r.painted;
            for (Rows const& r : rows)
                if (r.of->painted && !r.painted)
                    for (int32_t y = 0; y < r.at.h; ++y)
                        std::memcpy(to(r) + size_t(y) * size_t(r.at.w) * 4, pictureOf(*r.of).Row(uint32_t(r.at.y + y)) + size_t(r.at.x) * 4, size_t(r.at.w) * 4);
            for (Piece const& p : pieces) // (where a picture only shows its own pixels, as with "Show original", the processor has nothing beside the card)
                if (p.painted) m_stats.painted += p.Count();
            m_stats.paintMs += Now() - t0;
        }

        double const t0 = Now();
        for (Piece const& p : pieces)
        {
            if (p.done) continue;
            HostImage const& lv = pictureOf(p);
            uint8_t const* const px = p.painted ? p.px.get() : lv.Row(uint32_t(p.at.y)) + size_t(p.at.x) * 4;
            UINT32 const stride = p.painted ? UINT32(p.at.w) * 4 : UINT32(lv.stride);
            ++m_stats.uploads;
            D2D1_RECT_U const to = D2D1::RectU(UINT32(p.at.x - p.tile.x), UINT32(p.at.y - p.tile.y), UINT32(p.at.x - p.tile.x + p.at.w), UINT32(p.at.y - p.tile.y + p.at.h));
            if (auto const it = m_tiles.find(p.key); it != m_tiles.end())
            {
                Tile& tile = it->second;
                Done(tile, p.at);
                if (SUCCEEDED(tile.bitmap->CopyFromMemory(&to, px, stride))) continue;
                m_cacheBytes -= it->second.bytes; // made anew by the next frame
                m_tiles.erase(it);
                continue;
            }
            Tile tile;
            auto const props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_NONE, kFormat);
            bool const whole = Within(p.tile, p.at);
            if (FAILED(m_ctx->CreateBitmap(D2D1::SizeU(UINT32(p.tile.w), UINT32(p.tile.h)), whole ? px : nullptr, whole ? stride : 0, &props, tile.bitmap.put()))) continue;
            if (!whole && FAILED(tile.bitmap->CopyFromMemory(&to, px, stride))) continue;
            if (!whole || p.hidden) tile.dirty = p.tile;
            if (!whole && !p.hidden) tile.fresh = p.at;
            tile.bordered = D2D1::RectF(float(p.tile.x), float(p.tile.y), float(p.tile.x + p.tile.w), float(p.tile.y + p.tile.h));
            tile.lastFrame = m_frame;
            tile.bytes = size_t(p.tile.w) * size_t(p.tile.h) * 4;
            m_cacheBytes += tile.bytes;
            m_tiles.emplace(p.key, std::move(tile));
        }
        m_stats.uploadMs += Now() - t0;
    }

    void ViewRenderer::Done(Tile& tile, PixelRect const& at)
    {
        if (Within(tile.dirty, at)) tile.dirty = tile.fresh = {};
        else tile.fresh = at;
    }

    // The slider was let go: the picture that stays is the processor's.
    void ViewRenderer::LeaveCard()
    {
        m_repaint = true;
        if (m_passFailed || m_cacheBytes > m_budget) FreeCard();
        for (auto& [key, tile] : m_tiles)
        {
            tile.later = tile.byCard || tile.dirty.w > 0; // (what is in view looks as it will)
            if (!std::exchange(tile.byCard, false)) continue;
            D2D1_RECT_F const& all = tile.bordered;
            tile.dirty = {int32_t(all.left), int32_t(all.top), int32_t(all.right - all.left), int32_t(all.bottom - all.top)};
            tile.fresh = {};
            tile.stamp = ++m_stamp;
        }
    }

    void ViewRenderer::Free(Tile& tile, bool own)
    {
        size_t const pixels = size_t(tile.bordered.right - tile.bordered.left) * size_t(tile.bordered.bottom - tile.bordered.top);
        size_t const bytes = (tile.plain ? pixels * SliderPass::kPlainBytes : 0) + (own && tile.own ? pixels * 4 : 0);
        tile.plain = {};
        if (own) tile.own = {};
        tile.bytes -= bytes;
        m_cacheBytes -= bytes;
    }

    void ViewRenderer::DropPlain()
    {
        for (auto& [key, tile] : m_tiles) Free(tile, false);
    }

    // What the card has kept for the next move: no use where it cannot do it, and in a large window too much to keep, for the next to need the card's memory is
    // the upscale. (Else it stays: the next press would wait for it.) The tiles stay as they are shown.
    void ViewRenderer::FreeCard()
    {
        for (auto& [key, tile] : m_tiles) Free(tile, true);
        if (m_pass) m_pass->Forget();
    }

    // `whole`: all of its pixels will be drawn now; else those that are shown stay.
    bool ViewRenderer::Ready(Piece const& p, Tile& tile, bool whole)
    {
        uint32_t const w = uint32_t(p.tile.w), h = uint32_t(p.tile.h);
        size_t const bytes = size_t(w) * h * 4;
        auto const grown = [&] { tile.bytes += bytes, m_cacheBytes += bytes; };
        if (!tile.own)
        {
            HostImage const& lv = p.src->levels[size_t(LevelOf(p.key))];
            double const t0 = Now();
            tile.own = m_pass->Pixels(w, h, lv.Row(uint32_t(p.tile.y)) + size_t(p.tile.x) * 4, lv.stride);
            if (!tile.own) return false;
            ++m_stats.uploads;
            m_stats.uploadMs += Now() - t0;
            grown();
        }
        if (tile.shown) return true;
        SliderPass::Picture shown = m_pass->Target(w, h);
        if (!shown) return false;
        auto const surface = shown.texture.try_as<IDXGISurface>();
        auto const props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_TARGET, kFormat);
        winrt::com_ptr<ID2D1Bitmap1> bitmap;
        if (!surface || FAILED(m_ctx->CreateBitmapFromDxgiSurface(surface.get(), &props, bitmap.put()))) return false;
        if (tile.bitmap && !whole && FAILED(bitmap->CopyFromBitmap(nullptr, tile.bitmap.get(), nullptr))) return false;
        if (!tile.bitmap) grown(); // else it takes the place of that
        tile.bitmap = std::move(bitmap);
        tile.shown = std::move(shown);
        return true;
    }

    // The photo below tiles that were made with sliders, for the threads to share. It is made once, and good for all moves.
    void ViewRenderer::MakePlain(std::vector<Piece*> const& pieces)
    {
        // Some tiles at a time, in the same memory: all of a large window would be some hundred MB.
        constexpr size_t kTogether = 8;
        constexpr size_t kMost = size_t(kTile + 2 * kBorder) * (kTile + 2 * kBorder) * 4;
        struct Rows
        {
            size_t of;
            int32_t y, h;
        };
        std::unique_ptr<uint16_t[]> pixels[kTogether];
        for (size_t from = 0; from < pieces.size(); from += kTogether)
        {
            size_t const count = std::min(kTogether, pieces.size() - from);
            std::atomic<bool> failed[kTogether]{};
            std::vector<Rows> rows;
            for (size_t i = 0; i < count; ++i)
            {
                if (!pixels[i]) pixels[i].reset(new (std::nothrow) uint16_t[kMost]);
                if (!pixels[i]) continue;
                for (int32_t y = 0; y < pieces[from + i]->tile.h; y += kRows) rows.push_back({i, y, std::min(kRows, pieces[from + i]->tile.h - y)});
            }
            m_painters.Run(rows.size(), [&](size_t i) {
                Rows const& r = rows[i];
                Piece const& p = *pieces[from + r.of];
                thread_local std::vector<float> rgb;
                size_t const row = size_t(p.tile.w), all = row * size_t(r.h);
                if (!m_way.plain(*p.src, p.region, LevelOf(p.key), {p.tile.x, p.tile.y + r.y, p.tile.w, r.h}, rgb) || rgb.size() < all * 3) failed[r.of] = true;
                else SliderPass::Halves(rgb.data(), all, pixels[r.of].get() + row * size_t(r.y) * 4);
            });
            for (size_t i = 0; i < count; ++i)
            {
                if (!pixels[i] || failed[i]) continue; // Paint does without it as well then
                Tile& tile = m_tiles.at(pieces[from + i]->key);
                PixelRect const& r = pieces[from + i]->tile;
                tile.plain = m_pass->Plain(uint32_t(r.w), uint32_t(r.h), pixels[i].get());
                if (!tile.plain) continue;
                size_t const bytes = size_t(r.w) * size_t(r.h) * SliderPass::kPlainBytes;
                tile.bytes += bytes, m_cacheBytes += bytes;
            }
        }
    }

    // Where nothing but the sliders is to change the card does it: every pixel anew from the tile's own, whatever is shown. What it cannot do stays for Paint.
    void ViewRenderer::MovePieces(std::vector<Piece>& pieces)
    {
        if (!m_onCard || !m_moving) return;
        double const t0 = Now();
        std::vector<Piece*> some, plain;
        for (Piece& p : pieces)
        {
            if (!p.hidden) p.move = m_way.ask(ViewLayer(p.key >> 62), *p.src, p.region, LevelOf(p.key), p.at);
            if (!p.move.can) continue;
            auto it = m_tiles.find(p.key);
            bool const is = it != m_tiles.end();
            if (!is)
            {
                Tile tile;
                tile.bordered = D2D1::RectF(float(p.tile.x), float(p.tile.y), float(p.tile.x + p.tile.w), float(p.tile.y + p.tile.h));
                tile.dirty = p.tile;
                tile.lastFrame = m_frame;
                it = m_tiles.emplace(p.key, std::move(tile)).first;
            }
            if (!Ready(p, it->second, !is || Within(p.tile, p.at)))
            {
                m_passFailed = true; // no memory: all by the processor from now on
                if (!is) m_cacheBytes -= it->second.bytes, m_tiles.erase(it);
                break;
            }
            some.push_back(&p);
            if (p.move.was && !it->second.plain) plain.push_back(&p);
        }
        if (some.empty()) return;
        if (!plain.empty()) MakePlain(plain);
        m_ctx->Flush();
        for (Piece* const p : some)
        {
            Tile& tile = m_tiles.at(p->key);
            PixelRect const part{p->at.x - p->tile.x, p->at.y - p->tile.y, p->at.w, p->at.h};
            if (!m_pass->Draw(p->move, m_way.on(*p->src, p->region, LevelOf(p->key), p->tile), uint32_t(p->tile.w), uint32_t(p->tile.h), tile.own,
                              tile.plain && p->move.was ? &tile.plain : nullptr, tile.shown, part))
            {
                m_passFailed = true;
                break;
            }
            p->done = tile.byCard = true;
            Done(tile, p->at);
            m_stats.painted += p->Count();
            m_stats.onCard += p->Count();
        }
        m_pass->Done();
        m_stats.paintMs += Now() - t0;
    }

    // Before the first move of a drag: the textures of the tiles in view, or that move would wait for all of them.
    bool ViewRenderer::PrepareTiles()
    {
        std::vector<Piece> pieces;
        for (auto const& [key, tile] : m_tiles)
        {
            if (tile.lastFrame != m_frame || (tile.own && tile.plain)) continue;
            ViewLayer const layer = ViewLayer(key >> 62);
            bool const after = layer == ViewLayer::After, below = layer == ViewLayer::StandIn;
            ImagePyramid const* const src = (after ? m_after : below ? m_afterSource : m_source).get();
            if (!src || size_t(LevelOf(key)) >= src->levels.size()) continue;
            HostImage const& lv = src->levels[size_t(LevelOf(key))];
            Piece p;
            p.src = src;
            p.region = after ? SourceRect{0, 0, double(src->levels[0].w), double(src->levels[0].h)} : below ? m_afterSourceRegion : m_region;
            p.key = key;
            p.tile = p.at = TileRect({lv.w, lv.h}, uint32_t(key & 0xFFFFFF), uint32_t((key >> 24) & 0xFFFFFF));
            if (!Hidden(key >> 62, *src, p.region, lv, p.at)) pieces.push_back(std::move(p));
        }
        for (Piece& p : pieces)
        {
            Tile& tile = m_tiles.at(p.key);
            p.move = m_way.ask(ViewLayer(p.key >> 62), *p.src, p.region, LevelOf(p.key), p.at);
            if (p.move.never || (tile.own && tile.shown && !p.move.was)) continue;
            if (Spent()) return false;
            if (!Ready(p, tile, false)) return true; // (the first move will find out)
            if (p.move.was && !tile.plain) MakePlain({&p});
        }
        return true;
    }

    void ViewRenderer::Trim()
    {
        if (m_cacheBytes <= m_budget) return;
        std::vector<std::pair<uint64_t, uint64_t>> byAge; // last frame, key
        for (auto const& [key, tile] : m_tiles)
            if (tile.lastFrame != m_frame) byAge.emplace_back(tile.lastFrame, key);
        std::sort(byAge.begin(), byAge.end());
        for (auto const& [frame, key] : byAge)
        {
            if (m_cacheBytes <= m_budget * 3 / 4) break;
            auto it = m_tiles.find(key);
            m_cacheBytes -= it->second.bytes;
            m_tiles.erase(it);
        }
    }

    void ViewRenderer::DrawLayer(ImagePyramid const& src, SourceRect const& region, uint64_t layer, D2D1_INTERPOLATION_MODE enlarge,
                                 D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& targetVisible)
    {
        double const ax = m_displayW / region.w, ay = m_displayH / region.h; // displayed pixels per source pixel
        double const perSource = std::min(ax, ay) * targetScale;                 // target pixels per source pixel
        int level = LevelFor(perSource, src.levels.size());
        bool const all = m_onCard && !m_beside && !m_down; // the card does not need it
        if (m_moving && !all && size_t(level) + 1 < src.levels.size() && std::ldexp(perSource, level) < 0.7071) ++level, m_stats.lighter = m_onCard && !m_beside;
        if (m_moving && m_down && size_t(level) + 1 < src.levels.size() && std::ldexp(perSource, level) < 1.001) ++level, m_stats.lighter = true;
        HostImage const& lv = src.levels[level];
        double const lx = double(src.Width()) / lv.w, ly = double(src.Height()) / lv.h; // source pixels per level pixel
        D2D1_MATRIX_3X2_F const levelToTarget = D2D1::Matrix3x2F::Scale(float(lx), float(ly)) *
                                                D2D1::Matrix3x2F::Translation(float(-region.x), float(-region.y)) *
                                                D2D1::Matrix3x2F::Scale(float(ax), float(ay)) * displayToTarget;
        m_stats.level = level;

        // Only the displayed image (a crop shows part of the source).
        m_ctx->SetTransform(displayToTarget);
        m_ctx->PushAxisAlignedClip(D2D1::RectF(0, 0, float(m_displayW), float(m_displayH)), D2D1_ANTIALIAS_MODE_ALIASED);

        // The visible area in level pixels, then the tiles that cover it.
        D2D1_MATRIX_3X2_F inverse = levelToTarget;
        if (!D2D1InvertMatrix(&inverse))
        {
            m_ctx->PopAxisAlignedClip();
            return;
        }
        D2D1_POINT_2F const a = Apply(inverse, targetVisible.left, targetVisible.top);
        D2D1_POINT_2F const b = Apply(inverse, targetVisible.right, targetVisible.bottom);
        auto tileRange = [](float lo, float hi, uint32_t size, uint32_t& first, uint32_t& last) {
            float const l = std::max(0.0f, std::min(lo, hi)), h = std::min(float(size), std::max(lo, hi));
            if (h <= l) return false;
            first = static_cast<uint32_t>(l) / kTile;
            last = std::min((size - 1) / kTile, static_cast<uint32_t>(h) / kTile);
            return true;
        };
        uint32_t tx0, tx1, ty0, ty1;
        if (tileRange(a.x, b.x, lv.w, tx0, tx1) && tileRange(a.y, b.y, lv.h, ty0, ty1))
        {
            // (As much around it as the filter reaches.)
            int32_t const x0 = int32_t(std::floor(std::min(a.x, b.x))) - int32_t(kBorder), y0 = int32_t(std::floor(std::min(a.y, b.y))) - int32_t(kBorder);
            int32_t const x1 = int32_t(std::ceil(std::max(a.x, b.x))) + int32_t(kBorder), y1 = int32_t(std::ceil(std::max(a.y, b.y))) + int32_t(kBorder);
            FindPieces(src, region, layer, level, tx0, ty0, tx1, ty1, {x0, y0, x1 - x0, y1 - y0});
            if (!m_finding) MakePieces();
            m_ctx->SetTransform(levelToTarget);
            for (uint32_t ty = ty0; !m_finding && ty <= ty1; ++ty)
                for (uint32_t tx = tx0; tx <= tx1; ++tx)
                {
                    auto const tile = m_tiles.find(KeyOf(layer, level, tx, ty));
                    if (tile == m_tiles.end()) continue;
                    D2D1_RECT_F const core = D2D1::RectF(float(tx * kTile), float(ty * kTile), float(std::min(lv.w, (tx + 1) * kTile)),
                                                         float(std::min(lv.h, (ty + 1) * kTile)));
                    m_ctx->PushAxisAlignedClip(core, D2D1_ANTIALIAS_MODE_ALIASED);
                    m_ctx->DrawBitmap(tile->second.bitmap.get(), &tile->second.bordered, 1.0f, perSource < 1 || level > 0 ? D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC : enlarge,
                                      nullptr, nullptr);
                    m_ctx->PopAxisAlignedClip();
                    ++m_stats.tilesDrawn;
                }
        }
        m_ctx->SetTransform(displayToTarget);
        m_ctx->PopAxisAlignedClip();
        m_ctx->SetTransform(D2D1::Matrix3x2F::Identity());
    }

    // The source, then the upscaled side over it in `afterPart`. Where the upscaled side is transparent (not computed yet) the source shows, in
    // its colours to come when they are known.
    void ViewRenderer::DrawBoth(D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& targetVisible, D2D1_RECT_F const& afterPart)
    {
        if (m_streamBefore)
        {
            DrawStream(displayToTarget, targetScale, afterPart);
            return;
        }
        // First all that is to be painted, of every picture, for the threads to share: one picture after the other they would wait for the last of each.
        if (!m_finding && m_paint && (m_moving || m_repaint))
        {
            m_repaint = false;
            m_finding = true;
            DrawBoth(displayToTarget, targetScale, targetVisible, afterPart);
            m_finding = false;
            MakePieces();
        }
        bool const after = m_after && !m_after->levels.empty();
        bool const afterSource = m_afterSource && !m_afterSource->levels.empty() && m_afterSourceRegion.w > 0 && m_afterSourceRegion.h > 0;
        bool const two = (after || afterSource) && afterPart.left < afterPart.right;
        // Below the source with its colors to come the source itself is not needed, but for one pixel at the divider.
        D2D1_RECT_F rest = targetVisible;
        auto const hidden = [&] { // nor is it below the upscale, where that is complete
            D2D1_MATRIX_3X2_F inverse = displayToTarget;
            if (!after || !D2D1InvertMatrix(&inverse)) return false;
            D2D1_POINT_2F const a = Apply(inverse, afterPart.left, afterPart.top), b = Apply(inverse, afterPart.right, afterPart.bottom);
            return AfterHides({a.x / m_displayW, a.y / m_displayH, (b.x - a.x) / m_displayW, (b.y - a.y) / m_displayH});
        };
        if (two && (afterSource || ((m_moving || m_prepare) && hidden())))
        {
            if (afterPart.left > targetVisible.left) rest.right = std::min(rest.right, afterPart.left + 1);
            else if (afterPart.right < targetVisible.right) rest.left = std::max(rest.left, afterPart.right - 1);
            else rest.right = rest.left;
        }
        if (rest.left < rest.right)
        {
            m_ctx->PushAxisAlignedClip(rest, D2D1_ANTIALIAS_MODE_ALIASED);
            DrawLayer(*m_source, m_region, kSourceLayer, D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC, displayToTarget, targetScale, rest);
            m_ctx->PopAxisAlignedClip();
        }
        if (!two) return;
        m_ctx->PushAxisAlignedClip(afterPart, D2D1_ANTIALIAS_MODE_ALIASED);
        if (afterSource)
            DrawLayer(*m_afterSource, m_afterSourceRegion, kAfterSourceLayer, D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC, displayToTarget, targetScale,
                      afterPart);
        if (after)
            DrawLayer(*m_after, {0, 0, double(m_after->levels[0].w), double(m_after->levels[0].h)}, kAfterLayer, D2D1_INTERPOLATION_MODE_NEAREST_NEIGHBOR,
                      displayToTarget, targetScale, afterPart);
        m_ctx->PopAxisAlignedClip();
    }

    bool ViewRenderer::ReadTarget(HostImage& out)
    {
        winrt::com_ptr<ID2D1Bitmap1> copy;
        auto const props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_CPU_READ | D2D1_BITMAP_OPTIONS_CANNOT_DRAW, kFormat);
        D2D1_MAPPED_RECT px{};
        if (!out.Allocate(m_width, m_height) || FAILED(m_ctx->CreateBitmap(D2D1::SizeU(m_width, m_height), nullptr, 0, &props, copy.put())) ||
            FAILED(copy->CopyFromBitmap(nullptr, m_target.get(), nullptr)) || FAILED(copy->Map(D2D1_MAP_OPTIONS_READ, &px)))
            return false;
        for (uint32_t y = 0; y < m_height; ++y) std::memcpy(out.Row(y), px.bits + size_t(y) * px.pitch, size_t(m_width) * 4);
        copy->Unmap();
        return true;
    }

    bool ViewRenderer::Render(ViewState const& view, double dividerX, Sides sides)
    {
        // The "after" side of a target, with the divider at `divider` (target x).
        auto const afterPart = [sides](D2D1_RECT_F part, float divider) {
            if (sides == Sides::BeforeAfter) part.left = std::max(part.left, divider);
            else if (sides == Sides::AfterBefore) part.right = std::min(part.right, divider);
            else if (sides == Sides::Before) part.right = part.left;
            return part;
        };
        double const t0 = Now();
        ++m_frame;
        m_stats = {};
        m_more = false;
        m_portionFrom = 0;
        if (!m_ctx && !CreateDevice())
        {
            ReleaseDevice();
            return true; // no device to lose: asking again at once would only loop
        }
        if (!m_target) return true;
        m_cardPace.Choose(m_choice, m_software);
        if (MovesOnCard() && !m_pass)
        {
            m_pass = SliderPass::Make(m_d3d.get(), m_way.numbers);
            m_passFailed = !m_pass;
        }
        m_onCard = MovesOnCard() && m_pass;
        m_ctx->SetTarget(m_target.get());
        m_ctx->BeginDraw();
        m_ctx->SetTransform(D2D1::Matrix3x2F::Identity());
        m_ctx->Clear(m_background);

        ViewState v = view;
        bool const content = m_streamBefore ? true : m_source && !m_source->levels.empty() && m_region.w > 0 && m_region.h > 0;
        if (content && HasImage(v))
        {
            double const z = v.zoom;
            if (z < 1 - 1e-9)
            {
                D2D1_MATRIX_3X2_F const m = D2D1::Matrix3x2F::Scale(float(z), float(z)) * D2D1::Matrix3x2F::Translation(float(v.ox), float(v.oy));
                D2D1_RECT_F const all = D2D1::RectF(0, 0, float(m_width), float(m_height));
                DrawBoth(m, z, all, afterPart(all, float(dividerX)));
            }
            else
            {
                // The visible output pixels, drawn at output size, then enlarged with no smoothing.
                double const dx0 = std::max(0.0, -v.ox / z), dy0 = std::max(0.0, -v.oy / z);
                double const dx1 = std::min(m_displayW, (m_width - v.ox) / z), dy1 = std::min(m_displayH, (m_height - v.oy) / z);
                int const x0 = static_cast<int>(std::floor(dx0)), y0 = static_cast<int>(std::floor(dy0));
                int const x1 = static_cast<int>(std::ceil(dx1)), y1 = static_cast<int>(std::ceil(dy1));
                UINT32 const rw = x1 > x0 ? x1 - x0 : 0, rh = y1 > y0 ? y1 - y0 : 0;
                if (rw > 0 && rh > 0)
                {
                    if (!m_intermediate || m_intermediateSize.width < rw || m_intermediateSize.height < rh)
                    {
                        m_intermediate = nullptr;
                        m_intermediateSize = D2D1::SizeU(std::max(rw, m_intermediateSize.width), std::max(rh, m_intermediateSize.height));
                        auto props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_TARGET, kFormat);
                        m_ctx->CreateBitmap(m_intermediateSize, nullptr, 0, &props, m_intermediate.put());
                    }
                    if (m_intermediate)
                    {
                        m_ctx->SetTarget(m_intermediate.get());
                        m_ctx->Clear(D2D1::ColorF(0, 0, 0, 0));
                        D2D1_RECT_F const all = D2D1::RectF(0, 0, float(rw), float(rh));
                        DrawBoth(D2D1::Matrix3x2F::Translation(float(-x0), float(-y0)), 1.0, all, afterPart(all, float((dividerX - v.ox) / z - x0)));
                        m_ctx->SetTarget(m_target.get());
                        D2D1_RECT_F const dest = D2D1::RectF(float(v.ox + x0 * z), float(v.oy + y0 * z), float(v.ox + x1 * z), float(v.oy + y1 * z));
                        D2D1_RECT_F const from = D2D1::RectF(0, 0, float(rw), float(rh));
                        m_ctx->DrawBitmap(m_intermediate.get(), &dest, 1.0f, D2D1_INTERPOLATION_MODE_NEAREST_NEIGHBOR, &from, nullptr);
                    }
                }
            }
        }

        if (m_prepare) // (a move makes the rest itself)
        {
            m_prepare = m_onCard && !m_streamBefore && !m_moving && !PrepareTiles();
            m_more = m_more || m_prepare;
        }
        if (m_moving && m_stats.painted)
        {
            m_beside = m_stats.painted > 2 * m_stats.onCard;
            if (!m_stats.onCard) m_cardPace.ProcessorTook(m_stats.paintMs);
        }
        if (m_pass)
            while (m_pass->Took(m_stats.cardMs)) m_cardPace.CardTook(m_stats.cardMs);
        HRESULT hr = m_ctx->EndDraw();
        if (HostImage* const shot = std::exchange(m_shot, nullptr); shot && (FAILED(hr) || !ReadTarget(*shot))) *shot = {};
        if (SUCCEEDED(hr)) hr = m_swapChain->Present(1, 0);
        bool presented = true;
        if (hr == D2DERR_RECREATE_TARGET || hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET)
        {
            ReleaseDevice(); // recreated on the next render
            // The caller asks for that next render once; if the new device fails too, it is not asked again until a
            // frame has been presented.
            presented = m_deviceLostReported;
            m_deviceLostReported = true;
        }
        else if (SUCCEEDED(hr))
        {
            m_deviceLostReported = false;
        }
        Trim();
        m_stats.cacheBytes = m_cacheBytes;
        m_stats.renderMs = Now() - t0;
        return presented;
    }
}
