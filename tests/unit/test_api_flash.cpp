// Tests of the Flash (2B) parts of the engine on the CPU: identifying a Flash transformer, whole-picture grids and
// jobs, the memory estimate, and the VAE tile grid of the whole-picture pipeline. No GPU is used.
#include <windows.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "flash_pipeline.h"
#include "srup.h"
#include "test.h"

namespace fs = std::filesystem;

namespace {

fs::path scratch_dir() {
    static const fs::path p = [] {
        fs::path d = fs::temp_directory_path() / ("srup_unit_flash_" + std::to_string(GetCurrentProcessId()));
        std::error_code ec;
        fs::remove_all(d, ec);
        fs::create_directories(d);
        return d;
    }();
    return p;
}

struct Tensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
};

size_t dtype_bytes(const std::string& d) { return d == "F32" ? 4 : d == "BF16" ? 2 : 1; }

// A safetensors file of zero data with these tensors.
void write_safetensors(const fs::path& p, const std::vector<Tensor>& ts) {
    std::string json = "{";
    size_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        size_t n = dtype_bytes(ts[i].dtype);
        std::string shape = "[";
        for (size_t k = 0; k < ts[i].shape.size(); ++k) {
            shape += (k ? "," : "") + std::to_string(ts[i].shape[k]);
            n *= static_cast<size_t>(ts[i].shape[k]);
        }
        shape += "]";
        json += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype +
                "\",\"shape\":" + shape + ",\"data_offsets\":[" + std::to_string(off) + "," +
                std::to_string(off + n) + "]}";
        off += n;
    }
    json += "}";
    std::string out(8, '\0');
    const uint64_t len = json.size();
    std::memcpy(out.data(), &len, 8);
    out += json;
    out.append(off, '\0');
    std::ofstream f(p, std::ios::binary);
    f.write(out.data(), static_cast<std::streamsize>(out.size()));
}

// The tensors of a Flash transformer at a small width (one head of 128), `blocks` blocks of varying feed-forward
// widths, the 26 baked timesteps of the official files.
std::vector<Tensor> flash_like(int blocks) {
    const int64_t D = 128, T = 26;
    std::vector<Tensor> ts = {{"time_embed_table", "BF16", {T, 4}},
                              {"visual_embeddings.in_layer.weight", "BF16", {D, 64}},
                              {"visual_embeddings.in_layer.bias", "BF16", {D}},
                              {"out_layer.out_layer.weight", "BF16", {64, D}},
                              {"out_layer.out_layer.bias", "BF16", {64}},
                              {"out_layer.modulation.out_layer.weight", "BF16", {2 * D, 4}},
                              {"bridge.weight", "BF16", {D, D}},
                              {"bridge_bias", "F32", {D}}};
    for (int b = 0; b < blocks; ++b) {
        const std::string p = "visual_transformer_blocks." + std::to_string(b) + ".";
        const int64_t F = 64 + 64 * (b % 3);
        ts.push_back({p + "self_attention.qkv.weight", "BF16", {3 * D, D}});
        ts.push_back({p + "self_attention.qkv.bias", "BF16", {3 * D}});
        ts.push_back({p + "self_attention.out_layer.weight", "BF16", {D, D}});
        ts.push_back({p + "self_attention.query_norm.weight", "BF16", {128}});
        ts.push_back({p + "self_attention.key_norm.weight", "BF16", {128}});
        ts.push_back({p + "feed_forward.in_layer.weight", "BF16", {F, D}});
        ts.push_back({p + "feed_forward.out_layer.weight", "BF16", {D, F}});
        ts.push_back({p + "visual_modulation_table", "BF16", {T, 6 * D}});
        ts.push_back({p + "xattn_bias_table", "F32", {T, D}});
    }
    return ts;
}

srup_grid whole_grid(int w, int h, int scale) {
    srup_grid g{};
    g.size = sizeof g;
    CHECK(srup_grid_compute_whole(w, h, scale, &g) == SRUP_OK);
    return g;
}

srup_job* grey_whole_job(int w, int h, int scale) {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 3, 128);
    srup_image* img = nullptr;
    CHECK(srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, px.data(), static_cast<size_t>(w) * 3, &img) == SRUP_OK);
    srup_job_settings s;
    srup_job_settings_init(&s);
    s.scale = scale;
    s.whole_picture = 1;
    srup_job* job = nullptr;
    CHECK(srup_job_create(img, &s, &job) == SRUP_OK);
    srup_image_destroy(img);
    return job;
}

}  // namespace

TEST(identify_file_knows_a_flash_transformer) {
    const fs::path p = scratch_dir() / "flash_like.safetensors";
    write_safetensors(p, flash_like(47));
    srup_file_info info;
    srup_file_info_init(&info);
    CHECK(srup_identify_file(p.wstring().c_str(), &info) == SRUP_OK);
    if (info.kind != SRUP_FILE_TRANSFORMER) std::printf("  reason: %s\n", info.reason);
    CHECK(info.kind == SRUP_FILE_TRANSFORMER);
    CHECK(info.generation == SRUP_GEN_FLASH);
    CHECK(info.precision == SRUP_PRECISION_BF16);
    CHECK(info.scales == (SRUP_SCALE_X1 | SRUP_SCALE_X2 | SRUP_SCALE_X4));
    CHECK(info.device_bytes > 0);
}

TEST(identify_file_rejects_a_flash_transformer_with_the_wrong_block_count) {
    const fs::path p = scratch_dir() / "flash_46.safetensors";
    write_safetensors(p, flash_like(46));
    srup_file_info info;
    srup_file_info_init(&info);
    CHECK(srup_identify_file(p.wstring().c_str(), &info) == SRUP_OK);
    CHECK(info.kind != SRUP_FILE_TRANSFORMER);
    CHECK(std::string(info.reason).find("47") != std::string::npos);
}

TEST(whole_grid_is_one_tile_covering_the_result) {
    const srup_grid g = whole_grid(123, 77, 4);
    CHECK(g.whole_picture == 1);
    CHECK(g.rows == 1 && g.cols == 1 && g.tile_count == 1);
    CHECK(g.tile == 0 && g.input_tile == 0 && g.stride == 0);
    CHECK(g.padded_width == 123 && g.padded_height == 77);
    CHECK(g.output_width == 492 && g.output_height == 308);
    CHECK(g.tile_width == 492 && g.tile_height == 308);
    srup_tile_info t{};
    t.size = sizeof t;
    CHECK(srup_grid_tile(&g, 0, 7, &t) == SRUP_OK);
    CHECK(t.input.x == 0 && t.input.y == 0 && t.input.width == 123 && t.input.height == 77);
    CHECK(t.output.width == 492 && t.output.height == 308);
    CHECK(t.visible.width == 492 && t.visible.height == 308);
    CHECK(t.border == (SRUP_BORDER_TOP | SRUP_BORDER_BOTTOM | SRUP_BORDER_LEFT | SRUP_BORDER_RIGHT));
    CHECK(srup_grid_tile(&g, 1, 7, &t) == SRUP_E_INVALID_ARGUMENT);
    int32_t order[1] = {-1};
    CHECK(srup_grid_order_nearest(&g, 100, 100, order, 1) == SRUP_OK);
    CHECK(order[0] == 0);
    // a tiled grid still reports its tile square
    srup_grid tg{};
    tg.size = sizeof tg;
    CHECK(srup_grid_compute(1100, 600, 2, 0.25, &tg) == SRUP_OK);
    CHECK(tg.whole_picture == 0 && tg.tile == 1024 && tg.tile_width == 1024 && tg.tile_height == 1024);
}

TEST(whole_grid_rejects_bad_sizes_and_scales) {
    srup_grid g{};
    g.size = sizeof g;
    CHECK(srup_grid_compute_whole(100, 100, 3, &g) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_grid_compute_whole(0, 100, 2, &g) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_grid_compute_whole(8193, 100, 4, &g) == SRUP_E_INVALID_ARGUMENT);  // over 32768 output pixels
    CHECK(srup_grid_compute_whole(8192, 100, 4, &g) == SRUP_OK);
}

TEST(whole_job_has_no_pixels_before_it_runs_but_its_bicubic_layer_blends) {
    srup_job* job = grey_whole_job(123, 77, 2);
    if (!job) return;
    srup_grid g{};
    g.size = sizeof g;
    CHECK(srup_job_get_grid(job, &g) == SRUP_OK);
    CHECK(g.whole_picture == 1 && g.output_width == 246 && g.output_height == 154);
    CHECK(srup_job_tiles_done(job) == 0);
    std::vector<uint8_t> px(static_cast<size_t>(g.output_width) * g.output_height * 3, 7);
    CHECK(srup_job_tile_pixels(job, 0, SRUP_FORMAT_RGB8, px.data(), static_cast<size_t>(g.output_width) * 3) ==
          SRUP_E_TILES_MISSING);
    srup_blend_options o;
    srup_blend_options_init(&o);
    o.format = SRUP_FORMAT_RGB8;
    o.pixels = px.data();
    o.stride = static_cast<size_t>(g.output_width) * 3;
    CHECK(srup_job_blend(job, &o, nullptr) == SRUP_E_TILES_MISSING);  // the model layer needs the picture
    // the partial blend writes nothing and reports no coverage
    std::vector<uint8_t> cov(static_cast<size_t>(g.output_width) * g.output_height, 9);
    o.mode = SRUP_BLEND_PARTIAL;
    o.coverage = cov.data();
    o.coverage_stride = g.output_width;
    CHECK(srup_job_blend(job, &o, nullptr) == SRUP_OK);
    size_t covered = 0, touched = 0;
    for (uint8_t c : cov) covered += c != 0;
    for (uint8_t v : px) touched += v != 7;
    CHECK(covered == 0 && touched == 0);
    // the final bicubic layer: the bicubic upscale of the grey picture, every pixel covered
    o.mode = SRUP_BLEND_FINAL;
    o.layer = SRUP_LAYER_BICUBIC;
    CHECK(srup_job_blend(job, &o, nullptr) == SRUP_OK);
    size_t bad = 0;
    for (uint8_t v : px) bad += v < 126 || v > 130;
    for (uint8_t c : cov) covered += c == 1;
    CHECK(bad == 0);
    CHECK(covered == cov.size());
    // a region of it equals the same pixels of the whole
    std::vector<uint8_t> part(static_cast<size_t>(40) * 30 * 3);
    o.region = srup_rect{100, 50, 40, 30};
    o.pixels = part.data();
    o.stride = 40 * 3;
    o.coverage = nullptr;
    CHECK(srup_job_blend(job, &o, nullptr) == SRUP_OK);
    size_t diff = 0;
    for (int y = 0; y < 30; ++y)
        diff += std::memcmp(&part[static_cast<size_t>(y) * 120], &px[(static_cast<size_t>(50 + y) * 246 + 100) * 3], 120) != 0;
    CHECK(diff == 0);
    CHECK(srup_job_destroy(job) == SRUP_OK);
}

TEST(job_settings_whole_picture_must_be_zero_or_one) {
    std::vector<uint8_t> px(16 * 16 * 3, 0);
    srup_image* img = nullptr;
    CHECK(srup_image_from_pixels(16, 16, SRUP_FORMAT_RGB8, px.data(), 48, &img) == SRUP_OK);
    srup_job_settings s;
    srup_job_settings_init(&s);
    CHECK(s.whole_picture == 0);
    s.whole_picture = 2;
    srup_job* job = nullptr;
    CHECK(srup_job_create(img, &s, &job) == SRUP_E_INVALID_ARGUMENT);
    if (job) srup_job_destroy(job);
    srup_image_destroy(img);
}

TEST(flash_memory_estimate_grows_with_the_picture_and_needs_a_whole_grid) {
    srup_file_info t, v, b;
    srup_file_info_init(&t), srup_file_info_init(&v), srup_file_info_init(&b);
    t.kind = b.kind = SRUP_FILE_TRANSFORMER;
    t.generation = SRUP_GEN_FLASH, b.generation = SRUP_GEN_B;
    t.precision = b.precision = SRUP_PRECISION_BF16;
    t.device_bytes = t.device_bytes_dequant = 4ull << 30;
    b.device_bytes = b.device_bytes_dequant = 8ull << 30;
    v.kind = SRUP_FILE_VAE, v.vae_layout = SRUP_VAE_DIFFUSERS, v.device_bytes = 232ull << 20;
    srup_memory_estimate small{}, large{}, none{};
    small.size = large.size = none.size = sizeof small;
    const srup_grid gs = whole_grid(512, 512, 2), gl = whole_grid(2048, 2048, 2);
    CHECK(srup_estimate_memory(&t, &v, SRUP_INT8_DEFAULT, SRUP_ATTENTION_DEFAULT, &gs, &small) == SRUP_OK);
    CHECK(srup_estimate_memory(&t, &v, SRUP_INT8_DEFAULT, SRUP_ATTENTION_DEFAULT, &gl, &large) == SRUP_OK);
    CHECK(srup_estimate_memory(&t, &v, SRUP_INT8_DEFAULT, SRUP_ATTENTION_DEFAULT, nullptr, &none) == SRUP_OK);
    CHECK(none.device_scratch == small.device_scratch);  // without a grid: a 1024 x 1024 result
    // 4096 x 4096: 65536 tokens of about 36 KB (BF16), more than the VAE's 1 GiB arena
    CHECK(large.device_scratch > (2ull << 30) && large.device_scratch < (4ull << 30));
    CHECK(large.device_scratch > small.device_scratch);
    CHECK(large.host_job == 3ull * 2048 * 2048 * 4 + 3ull * 4096 * 4096 * 4);
    // a tiled grid with Flash, a whole one with the 4B model: refused
    srup_grid tg{};
    tg.size = sizeof tg;
    CHECK(srup_grid_compute(512, 512, 2, 0.25, &tg) == SRUP_OK);
    srup_memory_estimate e{};
    e.size = sizeof e;
    CHECK(srup_estimate_memory(&t, &v, SRUP_INT8_DEFAULT, SRUP_ATTENTION_DEFAULT, &tg, &e) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_estimate_memory(&b, &v, SRUP_INT8_DEFAULT, SRUP_ATTENTION_DEFAULT, &gs, &e) == SRUP_E_INVALID_ARGUMENT);
}

TEST(flash_vae_grid_matches_the_reference) {
    // fast.vae_grid(n, 1024, 0.25) of kandinsky-image-sr 1.2.0, computed by the reference function itself
    struct Case {
        int n, len;
        std::vector<int> pos;
    };
    const Case cases[] = {
        {496, 496, {0}},
        {1024, 1024, {0}},
        {1040, 656, {0, 384}},
        {1216, 736, {0, 480}},
        {1792, 1024, {0, 768}},
        {2096, 880, {0, 608, 1216}},
        {2304, 944, {0, 672, 1360}},
        {3328, 1024, {0, 768, 1536, 2304}},
        {4000, 1008, {0, 752, 1504, 2240, 2992}},  // 93.5 rounds to 94 (halves to even, as Python)
        {8192, 992, {0, 720, 1440, 2160, 2880, 3600, 4320, 5040, 5760, 6480, 7200}},
        {12352, 1024, {0, 752, 1504, 2272, 3024, 3776, 4528, 5280, 6048, 6800, 7552, 8304, 9056, 9824, 10576, 11328}},
    };
    for (const Case& c : cases) {
        const srup::FlashAxis a = srup::flash_vae_grid(c.n);
        if (a.len != c.len || a.pos != c.pos) std::printf("  n = %d: length %d\n", c.n, a.len);
        CHECK(a.len == c.len);
        CHECK(a.pos == c.pos);
    }
    CHECK(srup::flash_padded(1) == 496 && srup::flash_padded(495) == 496 && srup::flash_padded(496) == 496);
    CHECK(srup::flash_padded(497) == 512 && srup::flash_padded(1088) == 1088 && srup::flash_padded(2088) == 2096);
}
