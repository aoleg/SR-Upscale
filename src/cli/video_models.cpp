#include "video_models.h"

using namespace srup_video;

namespace {

// One list of srup_get_timesteps (SRUP_TIMESTEPS_BAKED, 1, 2 or 4).
Status timesteps(const std::wstring& path, int32_t list, std::vector<float>& out) {
    int32_t n = 0;
    srup_status s = srup_get_timesteps(path.c_str(), list, nullptr, 0, &n);
    if (s == SRUP_OK) {
        out.resize(static_cast<size_t>(n));
        s = srup_get_timesteps(path.c_str(), list, out.data(), n, &n);
    }
    if (s == SRUP_OK) return Status::Success();
    std::string m = std::string("The transformer cannot be used: ") + srup_status_name(s);
    const char* detail = srup_last_error_message();
    if (detail && *detail) m += " (" + std::string(detail) + ")";
    return Status::Error(s == SRUP_E_NOT_FOUND ? Code::NotFound : Code::InvalidArgument, m);
}

}  // namespace

Status LoadVideoModels(const VideoModelOptions& o, srup_engine** engine, TimestepTable& table, std::string& describe) {
    *engine = nullptr;
    for (auto [list, v] : {std::pair{SRUP_TIMESTEPS_BAKED, &table.baked}, std::pair{1, &table.x1}, std::pair{2, &table.x2},
                           std::pair{4, &table.x4}}) {
        Status s = timesteps(o.transformer, list, *v);
        if (!s) return s;
    }
    srup_engine_options eo;
    srup_engine_options_init(&eo);
    eo.transformer_path = o.transformer.c_str();
    eo.vae_path = o.vae.c_str();
    eo.device = o.device;
    eo.int8 = o.int8;
    eo.vae_precision = o.vae_precision;
    srup_status s = srup_engine_load(&eo, nullptr, engine);
    if (s != SRUP_OK) {
        std::string m = std::string("Loading the models failed: ") + srup_status_name(s);
        const char* detail = srup_last_error_message();
        if (detail && *detail) m += " (" + std::string(detail) + ")";
        return Status::Error(Code::Engine, m);
    }
    srup_file_info t;
    srup_file_info_init(&t);
    srup_engine_get_file_info(*engine, &t, nullptr);
    describe = std::string(t.precision == SRUP_PRECISION_BF16 ? "BF16" : "INT8 ConvRot") + " transformer on GPU " +
               std::to_string(o.device) + ", VAE in " + srup_vae_precision_name(o.vae_precision);
    return Status::Success();
}
