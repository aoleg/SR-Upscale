// A look (LiveLook.h) on what the viewer has drawn, by a pixel shader, for each frame: one pass over the part of the screen that shows the photo. Direct3D 11, feature
// level 10.0. No WinUI: the unit tests compile it. One thread, that of the device's context.
#pragma once

#include "LiveLook.h"
#include "Sizes.h"

#include <d3d11.h>
#include <winrt/base.h>

#include <memory>

namespace srup_app
{
    class LookPass
    {
    public:
        static std::unique_ptr<LookPass> Make(ID3D11Device* device); // nullptr: this device cannot
        // `picture`: where all of the displayed image lies on `target`, in its pixels; only those in `part` change. The target is bound nowhere, and what was drawn into
        // it has been flushed. false: it is as it was.
        bool Draw(ID3D11Texture2D* target, SourceRect const& picture, D3D11_RECT const& part, PhotoLook const& look);
        void Forget() { m_of = nullptr, m_maps[0] = m_maps[1] = m_maps[2] = nullptr, m_copy = nullptr, m_copyView = nullptr; } // what it keeps from one frame to the next

    private:
        struct Constants;
        bool Maps(std::shared_ptr<LookMaps const> const& maps);
        winrt::com_ptr<ID3D11Device> m_device;
        winrt::com_ptr<ID3D11DeviceContext> m_context;
        winrt::com_ptr<ID3D11VertexShader> m_all;
        winrt::com_ptr<ID3D11PixelShader> m_look;
        winrt::com_ptr<ID3D11Buffer> m_numbers;
        winrt::com_ptr<ID3D11RasterizerState> m_raster;
        std::shared_ptr<LookMaps const> m_of;
        winrt::com_ptr<ID3D11ShaderResourceView> m_maps[3];
        winrt::com_ptr<ID3D11Texture2D> m_copy;
        winrt::com_ptr<ID3D11ShaderResourceView> m_copyView;
    };
}
