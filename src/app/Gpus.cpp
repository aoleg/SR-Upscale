#include "Gpus.h"

#include "EngineApi.h"

#include <algorithm>

namespace srup_app
{
    std::string UuidToHex(uint8_t const* uuid16)
    {
        static constexpr char kDigits[] = "0123456789abcdef";
        std::string s;
        s.reserve(32);
        for (int i = 0; i < 16; ++i)
        {
            s.push_back(kDigits[uuid16[i] >> 4]);
            s.push_back(kDigits[uuid16[i] & 15]);
        }
        return s;
    }

    std::string NormalizeUuidHex(std::string_view text)
    {
        while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
        while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) text.remove_suffix(1);
        if (text.size() != 32) return {};
        std::string s;
        s.reserve(32);
        for (char c : text)
        {
            if (c >= 'A' && c <= 'F') c = static_cast<char>(c - 'A' + 'a');
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return {};
            s.push_back(c);
        }
        return s;
    }

    std::vector<std::string> NormalizeGpuList(std::vector<std::string> const& saved)
    {
        std::vector<std::string> out;
        for (auto const& entry : saved)
        {
            std::string const hex = NormalizeUuidHex(entry);
            if (hex.empty() || std::find(out.begin(), out.end(), hex) != out.end()) continue;
            out.push_back(hex);
            if (out.size() == kMaxGpus) break;
        }
        return out;
    }

    std::string JoinGpuList(std::vector<std::string> const& list)
    {
        std::string s;
        for (auto const& e : list)
        {
            if (!s.empty()) s += ',';
            s += e;
        }
        return s;
    }

    std::vector<std::string> SplitGpuList(std::string_view text)
    {
        std::vector<std::string> out;
        while (true)
        {
            size_t const comma = text.find(',');
            out.emplace_back(text.substr(0, comma));
            if (comma == std::string_view::npos) break;
            text = text.substr(comma + 1);
        }
        return out;
    }

    GpuChoice ResolveGpus(std::vector<std::string> const& saved, std::vector<GpuInfo> const& present)
    {
        GpuChoice choice;
        for (auto const& entry : saved)
        {
            std::string const hex = NormalizeUuidHex(entry);
            auto card = std::find_if(present.begin(), present.end(), [&](GpuInfo const& g) { return !hex.empty() && g.uuid == hex; });
            if (card == present.end() || !card->supported)
            {
                choice.dropped = true;
                continue;
            }
            if (std::find(choice.devices.begin(), choice.devices.end(), card->index) != choice.devices.end()) continue; // a repeat
            if (choice.devices.size() == kMaxGpus)
            {
                choice.dropped = true;
                continue;
            }
            choice.devices.push_back(card->index);
        }
        if (choice.devices.empty())
        {
            // The default, and the fallback when every saved card is gone: device 0, as before this choice existed.
            choice.dropped = !saved.empty();
            if (std::any_of(present.begin(), present.end(), [](GpuInfo const& g) { return g.index == 0; })) choice.devices.push_back(0);
        }
        return choice;
    }

    std::vector<std::string> GpusToSave(std::vector<GpuInfo> const& present, std::vector<int32_t> const& chosen)
    {
        std::vector<GpuInfo const*> cards;
        for (auto const& g : present)
            if (std::find(chosen.begin(), chosen.end(), g.index) != chosen.end()) cards.push_back(&g);
        std::sort(cards.begin(), cards.end(), [](GpuInfo const* a, GpuInfo const* b) { return a->index < b->index; });
        std::vector<std::string> out;
        for (auto const* g : cards) out.push_back(g->uuid);
        return NormalizeGpuList(out);
    }

    std::vector<GpuInfo> ListGpus(EngineApi const& api)
    {
        std::vector<GpuInfo> list;
        if (!api.srup_device_count || !api.srup_device_get_info) return list;
        int32_t count = 0;
        if (api.srup_device_count(&count) != SRUP_OK) return list;
        for (int32_t i = 0; i < count; ++i)
        {
            srup_device_info info{};
            info.size = sizeof(info);
            if (api.srup_device_get_info(i, &info) != SRUP_OK) continue;
            GpuInfo g;
            g.index = info.index;
            info.name[sizeof(info.name) - 1] = '\0';
            g.name = info.name;
            g.uuid = UuidToHex(info.uuid);
            g.supported = info.supported != 0;
            g.totalBytes = info.total_bytes;
            list.push_back(std::move(g));
        }
        return list;
    }

    std::string ShortGpuName(std::string_view name)
    {
        for (std::string_view prefix : {std::string_view("NVIDIA GeForce "), std::string_view("NVIDIA ")})
            if (name.size() > prefix.size() && name.substr(0, prefix.size()) == prefix)
            {
                name.remove_prefix(prefix.size());
                break;
            }
        return std::string(name);
    }
}
