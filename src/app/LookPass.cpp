#include "LookPass.h"

#include <DirectXPackedVector.h>

#include <algorithm>
#include <cstring>
#include <new>

#include "shaders/LookPs.h" // made of the .hlsl files by the build
#include "shaders/TileVs.h"

namespace srup_app
{
    struct LookPass::Constants // as shaders/LookPs.hlsl has them
    {
        float cells[4], end[4], was[4], now[4];
    };

    std::unique_ptr<LookPass> LookPass::Make(ID3D11Device* device)
    {
        if (!device) return nullptr;
        std::unique_ptr<LookPass> p(new LookPass());
        p->m_device.copy_from(device);
        device->GetImmediateContext(p->m_context.put());
        D3D11_BUFFER_DESC const b{sizeof(Constants), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0};
        D3D11_RASTERIZER_DESC r{};
        r.FillMode = D3D11_FILL_SOLID;
        r.CullMode = D3D11_CULL_NONE;
        r.DepthClipEnable = TRUE;
        r.ScissorEnable = TRUE;
        if (FAILED(device->CreateVertexShader(kTileVs, sizeof(kTileVs), nullptr, p->m_all.put())) || FAILED(device->CreatePixelShader(kLookPs, sizeof(kLookPs), nullptr, p->m_look.put())) ||
            FAILED(device->CreateBuffer(&b, nullptr, p->m_numbers.put())) || FAILED(device->CreateRasterizerState(&r, p->m_raster.put())))
            return nullptr;
        return p;
    }

    bool LookPass::Maps(std::shared_ptr<LookMaps const> const& maps)
    {
        if (m_of == maps) return true;
        Forget();
        std::vector<DirectX::PackedVector::HALF> halves;
        try
        {
            halves.resize(size_t(maps->w) * maps->h * 4);
        }
        catch (std::bad_alloc const&)
        {
            return false;
        }
        for (int i = 0; i < 3; ++i)
        {
            DirectX::PackedVector::XMConvertFloatToHalfStream(halves.data(), sizeof(halves[0]), maps->lab[i].data(), sizeof(float), halves.size());
            D3D11_TEXTURE2D_DESC d{};
            d.Width = maps->w, d.Height = maps->h;
            d.MipLevels = d.ArraySize = 1;
            d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            d.SampleDesc.Count = 1;
            d.Usage = D3D11_USAGE_IMMUTABLE;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            D3D11_SUBRESOURCE_DATA const from{halves.data(), UINT(maps->w * 4 * sizeof(halves[0])), 0};
            winrt::com_ptr<ID3D11Texture2D> texture;
            if (FAILED(m_device->CreateTexture2D(&d, &from, texture.put())) || FAILED(m_device->CreateShaderResourceView(texture.get(), nullptr, m_maps[i].put()))) return Forget(), false;
        }
        m_of = maps;
        return true;
    }

    bool LookPass::Draw(ID3D11Texture2D* target, SourceRect const& picture, D3D11_RECT const& asked, PhotoLook const& look)
    {
        if (!target || !look || !(picture.w > 0) || !(picture.h > 0)) return false;
        D3D11_TEXTURE2D_DESC t{};
        target->GetDesc(&t);
        D3D11_RECT const part{std::max(asked.left, 0L), std::max(asked.top, 0L), std::min(asked.right, LONG(t.Width)), std::min(asked.bottom, LONG(t.Height))};
        if (part.left >= part.right || part.top >= part.bottom) return true;
        if (!Maps(look.maps)) return false;
        D3D11_TEXTURE2D_DESC has{};
        if (m_copy) m_copy->GetDesc(&has);
        if (!m_copy || has.Width != t.Width || has.Height != t.Height || has.Format != t.Format)
        {
            m_copy = nullptr, m_copyView = nullptr;
            D3D11_TEXTURE2D_DESC d = t;
            d.MipLevels = d.ArraySize = 1;
            d.Usage = D3D11_USAGE_DEFAULT;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            d.CPUAccessFlags = d.MiscFlags = 0;
            if (FAILED(m_device->CreateTexture2D(&d, nullptr, m_copy.put())) || FAILED(m_device->CreateShaderResourceView(m_copy.get(), nullptr, m_copyView.put())))
                return m_copy = nullptr, m_copyView = nullptr, false;
        }
        winrt::com_ptr<ID3D11RenderTargetView> to;
        if (FAILED(m_device->CreateRenderTargetView(target, nullptr, to.put()))) return false;
        LookMaps const& m = *look.maps;
        Constants c{};
        double const across = m.w / picture.w, down = m.h / picture.h;
        c.cells[0] = float(-0.5 - picture.x * across), c.cells[1] = float(-0.5 - picture.y * down);
        c.cells[2] = float(across), c.cells[3] = float(down);
        c.end[0] = float(m.w - 1), c.end[1] = float(m.h - 1), c.end[2] = m.colors ? 1.0f : 0.0f;
        KnotWeights const was = LookWeights(look.was), now = LookWeights(look.now);
        std::copy(was.begin(), was.end(), c.was);
        std::copy(now.begin(), now.end(), c.now);
        D3D11_MAPPED_SUBRESOURCE to_{};
        if (FAILED(m_context->Map(m_numbers.get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &to_))) return false;
        std::memcpy(to_.pData, &c, sizeof(c));
        m_context->Unmap(m_numbers.get(), 0);

        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        D3D11_BOX const box{UINT(part.left), UINT(part.top), 0, UINT(part.right), UINT(part.bottom), 1};
        m_context->CopySubresourceRegion(m_copy.get(), 0, UINT(part.left), UINT(part.top), 0, target, 0, &box);
        ID3D11ShaderResourceView* pictures[9] = {m_copyView.get(), nullptr, nullptr, nullptr, nullptr, nullptr, m_maps[0].get(), m_maps[1].get(), m_maps[2].get()};
        ID3D11Buffer* const numbers = m_numbers.get();
        ID3D11RenderTargetView* const into = to.get();
        D3D11_VIEWPORT const view{0, 0, float(t.Width), float(t.Height), 0, 1};
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->VSSetShader(m_all.get(), nullptr, 0);
        m_context->GSSetShader(nullptr, nullptr, 0);
        if (m_device->GetFeatureLevel() >= D3D_FEATURE_LEVEL_11_0)
        {
            m_context->HSSetShader(nullptr, nullptr, 0);
            m_context->DSSetShader(nullptr, nullptr, 0);
        }
        m_context->PSSetShader(m_look.get(), nullptr, 0);
        m_context->PSSetConstantBuffers(1, 1, &numbers);
        m_context->PSSetShaderResources(0, 9, pictures);
        m_context->RSSetState(m_raster.get());
        m_context->RSSetViewports(1, &view);
        m_context->RSSetScissorRects(1, &part);
        m_context->OMSetBlendState(nullptr, nullptr, ~0u);
        m_context->OMSetDepthStencilState(nullptr, 0);
        m_context->SetPredication(nullptr, FALSE);
        m_context->OMSetRenderTargets(1, &into, nullptr);
        m_context->Draw(3, 0);
        std::fill(std::begin(pictures), std::end(pictures), nullptr);
        m_context->PSSetShaderResources(0, 9, pictures);
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        return true;
    }
}
