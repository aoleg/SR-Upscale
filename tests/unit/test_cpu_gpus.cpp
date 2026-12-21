// Tests of the graphics-card choice (Gpus.cpp) and how it is stored in the settings file (Settings.cpp).
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "EngineApi.h"
#include "Gpus.h"
#include "Settings.h"
#include "test.h"

using namespace srup_app;

namespace {

std::string Hex(char c) { return std::string(32, c); }

GpuInfo Card(int32_t index, char uuidChar, bool supported = true, std::string name = "NVIDIA GeForce RTX 5060 Ti")
{
    GpuInfo g;
    g.index = index;
    g.name = std::move(name);
    g.uuid = Hex(uuidChar);
    g.supported = supported;
    g.totalBytes = 16ull << 30;
    return g;
}

bool Is(std::vector<int32_t> const& a, std::vector<int32_t> const& b) { return a == b; }

// A fake engine with three devices, for ListGpus.
srup_status FakeCount(int32_t* count)
{
    *count = 3;
    return SRUP_OK;
}

srup_status FakeInfo(int32_t index, srup_device_info* out)
{
    if (index < 0 || index > 2) return SRUP_E_INVALID_ARGUMENT;
    std::memset(out->name, 0, sizeof(out->name));
    std::snprintf(out->name, sizeof(out->name), "Card %d", index);
    out->index = index;
    out->total_bytes = uint64_t(index + 1) << 30;
    out->supported = index != 1;
    for (int i = 0; i < 16; ++i) out->uuid[i] = uint8_t(index * 16 + i);
    return SRUP_OK;
}

}

TEST(gpus_default_is_device_zero)
{
    std::vector<GpuInfo> present = {Card(0, 'a'), Card(1, 'b')};
    GpuChoice c = ResolveGpus({}, present);
    CHECK(Is(c.devices, {0}));
    CHECK(!c.dropped);
}

TEST(gpus_saved_order_is_kept)
{
    std::vector<GpuInfo> present = {Card(0, 'a'), Card(1, 'b'), Card(2, 'c')};
    GpuChoice c = ResolveGpus({Hex('c'), Hex('a')}, present);
    CHECK(Is(c.devices, {2, 0}));
    CHECK(!c.dropped);
}

TEST(gpus_follow_the_uuid_when_the_order_changes)
{
    // The same two cards, now in the other order: the UUIDs find them.
    std::vector<GpuInfo> before = {Card(0, 'a'), Card(1, 'b')};
    std::vector<GpuInfo> after = {Card(0, 'b'), Card(1, 'a')};
    std::vector<std::string> saved = GpusToSave(before, {1});
    CHECK(saved.size() == 1 && saved[0] == Hex('b'));
    CHECK(Is(ResolveGpus(saved, before).devices, {1}));
    CHECK(Is(ResolveGpus(saved, after).devices, {0}));
}

TEST(gpus_missing_card_is_skipped)
{
    std::vector<GpuInfo> present = {Card(0, 'a'), Card(1, 'b')};
    GpuChoice c = ResolveGpus({Hex('b'), Hex('9')}, present);
    CHECK(Is(c.devices, {1}));
    CHECK(c.dropped);
}

TEST(gpus_unsupported_card_is_skipped)
{
    std::vector<GpuInfo> present = {Card(0, 'a'), Card(1, 'b', false)};
    GpuChoice c = ResolveGpus({Hex('a'), Hex('b')}, present);
    CHECK(Is(c.devices, {0}));
    CHECK(c.dropped);
}

TEST(gpus_nothing_left_falls_back_to_device_zero)
{
    std::vector<GpuInfo> present = {Card(0, 'a'), Card(1, 'b')};
    GpuChoice c = ResolveGpus({Hex('9')}, present);
    CHECK(Is(c.devices, {0}));
    CHECK(c.dropped);
}

TEST(gpus_no_devices_gives_nothing)
{
    CHECK(ResolveGpus({}, {}).devices.empty());
    CHECK(ResolveGpus({Hex('a')}, {}).devices.empty());
}

TEST(gpus_repeats_and_malformed_entries_do_not_count)
{
    std::vector<GpuInfo> present = {Card(0, 'a'), Card(1, 'b')};
    GpuChoice c = ResolveGpus({Hex('b'), "nonsense", Hex('b')}, present);
    CHECK(Is(c.devices, {1}));
    CHECK(c.dropped); // "nonsense" matched no card
}

TEST(gpus_at_most_eight)
{
    std::vector<GpuInfo> present;
    std::vector<std::string> saved;
    for (int i = 0; i < 10; ++i)
    {
        present.push_back(Card(i, "0123456789abcdef"[i]));
        saved.push_back(Hex("0123456789abcdef"[i]));
    }
    GpuChoice c = ResolveGpus(saved, present);
    CHECK(c.devices.size() == 8);
    CHECK(c.dropped);
    CHECK(NormalizeGpuList(saved).size() == 8);
}

TEST(gpus_save_in_index_order_and_only_present_cards)
{
    std::vector<GpuInfo> present = {Card(0, 'a'), Card(1, 'b'), Card(2, 'c')};
    std::vector<std::string> saved = GpusToSave(present, {2, 0, 7});
    CHECK(saved.size() == 2 && saved[0] == Hex('a') && saved[1] == Hex('c'));
}

TEST(gpus_uuid_hex)
{
    uint8_t bytes[16];
    for (int i = 0; i < 16; ++i) bytes[i] = uint8_t(i * 17);
    std::string hex = UuidToHex(bytes);
    CHECK(hex == "00112233445566778899aabbccddeeff");
    CHECK(NormalizeUuidHex("  00112233445566778899AABBCCDDEEFF ") == hex);
    CHECK(NormalizeUuidHex("00112233445566778899aabbccddeef").empty());   // 31 characters
    CHECK(NormalizeUuidHex("00112233445566778899aabbccddeeffa").empty()); // 33 characters
    CHECK(NormalizeUuidHex("0011223344556677889g9aabbccddeeff").empty());
}

TEST(gpus_short_name)
{
    CHECK(ShortGpuName("NVIDIA GeForce RTX 5060 Ti") == "RTX 5060 Ti");
    CHECK(ShortGpuName("NVIDIA RTX A4000") == "RTX A4000");
    CHECK(ShortGpuName("RTX 4090") == "RTX 4090");
    CHECK(ShortGpuName("NVIDIA ") == "NVIDIA ");
}

TEST(gpus_list_reads_the_engine_table)
{
    EngineApi api;
    api.srup_device_count = &FakeCount;
    api.srup_device_get_info = &FakeInfo;
    std::vector<GpuInfo> list = ListGpus(api);
    CHECK(list.size() == 3);
    if (list.size() != 3) return;
    CHECK(list[2].index == 2 && list[2].name == "Card 2" && list[2].totalBytes == (3ull << 30) && list[2].supported);
    CHECK(!list[1].supported);
    CHECK(list[1].uuid == "101112131415161718191a1b1c1d1e1f");
    CHECK(ListGpus(EngineApi{}).empty()); // no engine
}

TEST(gpus_settings_default_is_empty_and_old_files_still_load)
{
    Settings d;
    d.Normalize();
    CHECK(d.gpus.empty());
    Settings s = ParseSettings("theme = dark\nscale = 4\n");
    CHECK(s.gpus.empty());
    CHECK(s.options.scale == 4);
    // The default is written as an empty value.
    CHECK(SerializeSettings(s).find("gpus = \n") != std::string::npos);
}

TEST(gpus_settings_round_trip)
{
    Settings s;
    s.gpus = {Hex('c'), Hex('1')};
    s.Normalize();
    Settings back = ParseSettings(SerializeSettings(s));
    CHECK(back.gpus.size() == 2 && back.gpus[0] == Hex('c') && back.gpus[1] == Hex('1'));
}

TEST(settings_fast_vae_is_off_by_default_and_round_trips)
{
    CHECK(!ParseSettings("theme = dark\n").fastVae); // older settings files: the VAE, as before
    Settings s;
    s.fastVae = true;
    CHECK(ParseSettings(SerializeSettings(s)).fastVae);
}

TEST(gpus_settings_normalize_cleans_the_list)
{
    std::string text = "gpus = " + Hex('A') + ", junk ,," + Hex('a') + "," + std::string(31, 'b') + "," + Hex('b') + "\n";
    Settings s = ParseSettings(text);
    CHECK(s.gpus.size() == 2);
    if (s.gpus.size() == 2)
    {
        CHECK(s.gpus[0] == Hex('a')); // lower case, the repeat dropped
        CHECK(s.gpus[1] == Hex('b'));
    }

    std::string many = "gpus = ";
    for (int i = 0; i < 12; ++i) many += Hex("0123456789abcdef"[i]) + ",";
    CHECK(ParseSettings(many + "\n").gpus.size() == 8);

    Settings direct;
    direct.gpus = {"zz", Hex('d'), Hex('d')};
    direct.Normalize();
    CHECK(direct.gpus.size() == 1 && direct.gpus[0] == Hex('d'));
}
