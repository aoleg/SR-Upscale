#include "video_models.h"

#include "model_info.h"
#include "safetensors.h"

using namespace srup_video;

Status LoadVideoModels(const VideoModelOptions& o, srup_engine** engine, TimestepTable& table, std::string& describe) {
    *engine = nullptr;
    table.x1 = srup::creativity_timesteps(1);
    table.x2 = srup::creativity_timesteps(2);
    table.x4 = srup::creativity_timesteps(4);
    try {
        srup::SafeTensors st(o.transformer);
        table.baked = srup::require_transformer(st).timesteps;
    } catch (const std::exception& e) {
        return Status::Error(Code::InvalidArgument, std::string("The transformer cannot be used: ") + e.what());
    }
    srup_engine_options eo;
    srup_engine_options_init(&eo);
    eo.transformer_path = o.transformer.c_str();
    eo.vae_path = o.vae.c_str();
    eo.device = o.device;
    eo.int8 = o.int8;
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
               std::to_string(o.device);
    return Status::Success();
}
