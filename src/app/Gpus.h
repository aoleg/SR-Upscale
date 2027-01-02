// Which graphics cards the engine uses: the choice is remembered as card UUIDs (CUDA's indices can change with the
// card order), and resolved against the cards present into the CUDA indices the engine is loaded with.
// The resolution is plain C++ with no CUDA and no WinRT, so it can be tested on its own.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace srup_app
{
    struct EngineApi;

    // The most cards one engine can use (SRUP_MAX_DEVICES in srup.h).
    inline constexpr size_t kMaxGpus = 8;

    // One CUDA device as the engine reports it (srup_device_get_info).
    struct GpuInfo
    {
        int32_t index = 0;        // CUDA index
        std::string name;         // UTF-8, e.g. "NVIDIA GeForce RTX 5060 Ti"
        std::string uuid;         // 32 lowercase hex characters
        bool supported = false;   // RTX 20 series (compute capability 7.5 with tensor cores) or newer
        uint64_t totalBytes = 0;  // dedicated memory
    };

    // 16 UUID bytes as 32 lowercase hex characters.
    std::string UuidToHex(uint8_t const* uuid16);
    // `text` as 32 lowercase hex characters; empty when it is not 32 hex characters (spaces around it are ignored).
    std::string NormalizeUuidHex(std::string_view text);
    // A saved list cleaned: malformed entries and repeats dropped (the first stays), at most kMaxGpus.
    std::vector<std::string> NormalizeGpuList(std::vector<std::string> const& saved);
    // "a,b,c" <-> the list (the ini value).
    std::string JoinGpuList(std::vector<std::string> const& list);
    std::vector<std::string> SplitGpuList(std::string_view text);

    struct GpuChoice
    {
        std::vector<int32_t> devices; // CUDA indices to load on, in the saved order; empty only when there is no device 0
        bool dropped = false;         // a saved card is gone or not supported, or nothing was left of the saved list
    };

    // The saved UUIDs against the cards present. A saved card that is not present or not supported is skipped
    // (dropped = true). An empty saved list, or nothing left of it, gives {0} when device 0 exists (the default;
    // dropped is true only when the saved list was not empty).
    GpuChoice ResolveGpus(std::vector<std::string> const& saved, std::vector<GpuInfo> const& present);

    // The UUIDs to save for a set of ticked cards, in CUDA index order.
    std::vector<std::string> GpusToSave(std::vector<GpuInfo> const& present, std::vector<int32_t> const& chosen);

    // Every CUDA device the engine sees (srup_device_count and srup_device_get_info: no CUDA context is made).
    // Empty without an engine. Not part of the tested logic.
    std::vector<GpuInfo> ListGpus(EngineApi const& api);

    // Names for the window: "NVIDIA GeForce RTX 5060 Ti" -> "RTX 5060 Ti".
    std::string ShortGpuName(std::string_view name);
}
