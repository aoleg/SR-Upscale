#include "model_info.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "common.h"
#include "json.h"

namespace srup {

namespace {

const std::vector<float> kTimesteps19 = {0.07f, 0.086f, 0.1f,  0.118f, 0.134f, 0.15f,  0.17f,
                                         0.18f, 0.1885f, 0.207f, 0.21f, 0.2255f, 0.244f, 0.27f,
                                         0.278f, 0.3f,  0.312f, 0.346f, 0.38f};
const std::vector<float> kTimesteps26 = {0.005f, 0.01f,  0.015f, 0.02f,  0.025f, 0.035f, 0.05f,
                                         0.07f,  0.086f, 0.1f,   0.118f, 0.134f, 0.15f,  0.17f,
                                         0.18f,  0.1885f, 0.207f, 0.21f, 0.2255f, 0.244f, 0.27f,
                                         0.278f, 0.3f,   0.312f, 0.346f, 0.38f};

std::vector<float> timesteps_from_json(const Json& j) {
    std::vector<float> v;
    for (const auto& x : j.array()) v.push_back(static_cast<float>(x.number()));
    return v;
}

bool contains_timestep(const std::vector<float>& table, float t) {
    for (float x : table)
        if (std::fabs(static_cast<double>(x) - t) <= 1e-6) return true;
    return false;
}

int count_blocks(const SafeTensors& st) {
    std::set<int> idx;
    const std::string prefix = "visual_transformer_blocks.";
    for (const auto& [name, _] : st.tensors()) {
        if (name.rfind(prefix, 0) != 0) continue;
        size_t dot = name.find('.', prefix.size());
        if (dot == std::string::npos) continue;
        idx.insert(std::stoi(name.substr(prefix.size(), dot - prefix.size())));
    }
    if (idx.empty()) return 0;
    if (*idx.begin() != 0 || *idx.rbegin() != static_cast<int>(idx.size()) - 1) return -1;
    return static_cast<int>(idx.size());
}

// Flash: each block's head count and feed-forward width from its tensor shapes, and the bridge.
bool identify_flash_blocks(const SafeTensors& st, TransformerInfo& t, std::string& why) {
    if (t.blocks != kFlashBlocks) {
        why = "a Flash transformer has " + std::to_string(kFlashBlocks) + " blocks, this one " +
              std::to_string(t.blocks);
        return false;
    }
    const int64_t D = t.model_dim, hd = t.head_dim;
    auto shape_is = [](const TensorInfo* x, std::initializer_list<int64_t> s) {
        return x && x->shape == std::vector<int64_t>(s);
    };
    const auto* bridge = st.find("bridge.weight");
    const auto* bridge_bias = st.find("bridge_bias");
    if (!shape_is(bridge, {D, D}) || !bridge_bias || bridge_bias->numel() != D) {
        why = "the bridge is not a " + std::to_string(D) + " x " + std::to_string(D) + " linear with its bias";
        return false;
    }
    t.ff_dim = 0;
    for (int b = 0; b < t.blocks; ++b) {
        const std::string p = "visual_transformer_blocks." + std::to_string(b) + ".";
        const auto* qkv = st.find(p + "self_attention.qkv.weight");
        const auto* out = st.find(p + "self_attention.out_layer.weight");
        const auto* fin = st.find(p + "feed_forward.in_layer.weight");
        const auto* fout = st.find(p + "feed_forward.out_layer.weight");
        if (!qkv || !out || !fin || !fout || qkv->shape.size() != 2 || fin->shape.size() != 2) {
            why = "block " + std::to_string(b) + " is missing its qkv, output or feed-forward linear";
            return false;
        }
        const int64_t rows = qkv->shape[0], F = fin->shape[0];
        if (qkv->shape[1] != D || rows <= 0 || rows % (3 * hd) != 0 || rows / (3 * hd) > t.heads ||
            !shape_is(out, {D, rows / 3}) || fin->shape[1] != D || F <= 0 || F > INT32_MAX ||
            !shape_is(fout, {D, F})) {
            why = "block " + std::to_string(b) + " has linears of mismatched shapes";
            return false;
        }
        t.block_heads.push_back(static_cast<int>(rows / (3 * hd)));
        t.block_ff.push_back(static_cast<int>(F));
        t.ff_dim = std::max(t.ff_dim, static_cast<int>(F));
    }
    return true;
}

bool identify_transformer(const SafeTensors& st, TransformerInfo& t, std::string& why) {
    // Flash (2B): a bridge linear and fused qkv linears in place of the query, key and value linears
    const bool flash = st.has("bridge.weight") && st.has("visual_transformer_blocks.0.self_attention.qkv.weight");
    const std::string lin0 =
        std::string("visual_transformer_blocks.0.self_attention.") + (flash ? "qkv" : "to_query");
    const auto* q = st.find(lin0 + ".weight");
    const auto* tet = st.find("time_embed_table");
    const auto* emb = st.find("visual_embeddings.in_layer.weight");
    const auto* out = st.find("out_layer.out_layer.weight");
    const auto* om = st.find("out_layer.modulation.out_layer.weight");
    if (!q || !tet || !emb || !out || !om) {
        why = "not an ImageSR transformer (missing block, embedding, output or time table tensors)";
        return false;
    }
    t.blocks = count_blocks(st);
    if (t.blocks <= 0) {
        why = "transformer block indices are not contiguous";
        return false;
    }
    // The sizes come from the file's tensor shapes: a shape with too few dimensions, a size of zero or one that does
    // not fit an int is a file that is not usable (and the head count below is a division by head_dim).
    const auto* qn = st.find("visual_transformer_blocks.0.self_attention.query_norm.weight");
    const auto* ff = st.find("visual_transformer_blocks.0.feed_forward.in_layer.weight");
    if (!qn || !ff) {
        why = "not an ImageSR transformer (missing query norm or feed-forward tensor)";
        return false;
    }
    bool shapes_ok = true;
    auto dim = [&](const TensorInfo* x, size_t axis) {
        if (axis >= x->shape.size() || x->shape[axis] <= 0 || x->shape[axis] > INT32_MAX) {
            shapes_ok = false;
            return 1;
        }
        return static_cast<int>(x->shape[axis]);
    };
    t.model_dim = flash ? dim(q, 1) : dim(q, 0);
    t.time_dim = dim(tet, 1);
    const int num_t = dim(tet, 0);
    t.head_dim = dim(qn, 0);
    t.ff_dim = dim(ff, 0);
    t.in_channels = dim(emb, 1) / 4;
    if (!shapes_ok) {
        why = "a tensor shape is missing a dimension or has a size of zero";
        return false;
    }
    if (t.model_dim % t.head_dim != 0) {
        why = "model width " + std::to_string(t.model_dim) + " is not a multiple of the head size " +
              std::to_string(t.head_dim);
        return false;
    }
    t.heads = t.model_dim / t.head_dim;
    if (flash && !identify_flash_blocks(st, t, why)) return false;

    const auto* table = st.find("visual_transformer_blocks.0.visual_modulation_table");
    const auto* lin = st.find("visual_transformer_blocks.0.visual_modulation.out_layer.weight");
    if (table && table->shape.size() == 2 && table->shape[1] == 6 * t.model_dim && table->shape[0] == num_t) {
        t.generation = flash ? 'F' : 'B';
    } else if (flash) {
        why = "a Flash transformer without block modulation tables";
        return false;
    } else if (lin && lin->shape.size() == 2 && lin->shape[0] == 9 * t.model_dim && lin->shape[1] == t.time_dim) {
        t.generation = 'A';
    } else {
        why = "unknown block modulation layout";
        return false;
    }

    if (q->dtype == DType::BF16) {
        t.precision = Precision::BF16;
    } else if (q->dtype == DType::I8) {
        const std::string marker = lin0 + ".comfy_quant";
        if (!st.has(marker) || !st.has(lin0 + ".weight_scale")) {
            why = "INT8 weights without ConvRot scales";
            return false;
        }
        auto bytes = st.read_bytes(marker);
        Json qj = Json::parse(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
        if (qj["format"].str() != "int8_tensorwise" || !qj.has("convrot") || !qj["convrot"].boolean()) {
            why = "unsupported quantization: " + std::string(bytes.begin(), bytes.end());
            return false;
        }
        t.convrot_group = qj.has("convrot_groupsize") ? static_cast<int>(qj["convrot_groupsize"].number()) : 256;
        if (t.convrot_group != 256) {
            why = "ConvRot group size " + std::to_string(t.convrot_group) + " is not supported (256 only)";
            return false;
        }
        t.precision = Precision::Int8ConvRot;
    } else {
        why = std::string("unsupported linear weight dtype ") + dtype_name(q->dtype);
        return false;
    }

    // Timesteps: header metadata, then a sibling config.json, then the built-in lists.
    const auto& meta = st.metadata();
    if (auto it = meta.find("baked_timesteps"); it != meta.end()) {
        t.timesteps = timesteps_from_json(Json::parse(it->second));
        t.timestep_source = "header metadata (baked_timesteps)";
    } else if (auto it2 = meta.find("kandinsky-imagesr.transformer_config"); it2 != meta.end()) {
        Json cfg = Json::parse(it2->second);
        if (cfg.has("baked_timesteps")) {
            t.timesteps = timesteps_from_json(cfg["baked_timesteps"]);
            t.timestep_source = "header metadata (kandinsky-imagesr.transformer_config)";
        }
    }
    if (t.timesteps.empty()) {
        auto cfg_path = st.path().parent_path() / "config.json";
        std::ifstream in(cfg_path, std::ios::binary);
        if (in) {
            std::stringstream ss;
            ss << in.rdbuf();
            try {
                Json cfg = Json::parse(ss.str());
                if (cfg.has("baked_timesteps")) {
                    auto v = timesteps_from_json(cfg["baked_timesteps"]);
                    if (static_cast<int>(v.size()) == num_t) {
                        t.timesteps = v;
                        t.timestep_source = "sibling config.json";
                    }
                }
            } catch (const std::exception&) {
            }
        }
    }
    if (t.timesteps.empty()) {
        if (num_t == 19) t.timesteps = kTimesteps19;
        else if (num_t == 26) t.timesteps = kTimesteps26;
        t.timestep_source = "built-in list";
    }
    if (static_cast<int>(t.timesteps.size()) != num_t) {
        why = "timestep table has " + std::to_string(num_t) + " rows but " + std::to_string(t.timesteps.size()) +
              " timesteps are known";
        return false;
    }
    for (int s : {1, 2, 4}) {
        bool all = true;
        for (float ts : creativity_timesteps(s)) all = all && contains_timestep(t.timesteps, ts);
        if (all) t.scales.push_back(s);
    }
    return true;
}

bool identify_vae(const SafeTensors& st, VaeInfo& v, std::string& why) {
    if (st.has("encoder.layers.0.weight") && st.has("decoder.layers.0.weight")) {
        // a tiny autoencoder (diffusers AutoencoderTiny, as TAEF1): the latent is the encoder's last output and the
        // decoder's first input
        const auto* dec_in = st.find("decoder.layers.0.weight");
        const auto* enc_out = st.find("encoder.layers.14.weight");
        if (!enc_out || dec_in->shape.size() != 4 || enc_out->shape.size() != 4) {
            why = "unknown tiny autoencoder layout";
            return false;
        }
        v.layout = VaeLayout::Taef1;
        v.dtype = dec_in->dtype;
        v.latent_channels = static_cast<int>(dec_in->shape[1]);
        if (enc_out->shape[0] != v.latent_channels) {
            why = "encoder output does not match the decoder's latent channels";
            return false;
        }
        if (v.dtype != DType::F32 && v.dtype != DType::BF16 && v.dtype != DType::F16) {
            why = std::string("unsupported VAE dtype ") + dtype_name(v.dtype);
            return false;
        }
        return true;
    }
    const auto* conv_in_dec = st.find("decoder.conv_in.weight");
    const auto* conv_out_enc = st.find("encoder.conv_out.weight");
    const auto* conv_in_enc = st.find("encoder.conv_in.weight");
    if (!conv_in_dec || !conv_out_enc || !conv_in_enc) {
        why = "not a VAE (missing encoder/decoder convolutions)";
        return false;
    }
    if (st.has("decoder.mid.attn_1.q.weight") && st.has("encoder.down.0.block.0.conv1.weight")) {
        v.layout = VaeLayout::BFL;
    } else if (st.has("decoder.mid_block.attentions.0.to_q.weight") &&
               st.has("encoder.down_blocks.0.resnets.0.conv1.weight")) {
        v.layout = VaeLayout::Diffusers;
    } else {
        why = "unknown VAE key layout";
        return false;
    }
    v.dtype = conv_in_dec->dtype;
    v.latent_channels = static_cast<int>(conv_in_dec->shape.at(1));
    if (conv_out_enc->shape.at(0) != 2 * v.latent_channels) {
        why = "encoder output does not match the decoder's latent channels";
        return false;
    }
    if (v.dtype != DType::F32 && v.dtype != DType::BF16 && v.dtype != DType::F16) {
        why = std::string("unsupported VAE dtype ") + dtype_name(v.dtype);
        return false;
    }
    return true;
}

}  // namespace

const std::vector<float>& creativity_timesteps(int scale) {
    static const std::vector<float> x1 = {0.005f, 0.015f, 0.025f, 0.035f, 0.05f, 0.07f, 0.086f, 0.10f, 0.118f};
    static const std::vector<float> x2 = {0.07f, 0.086f, 0.118f, 0.134f, 0.15f, 0.18f, 0.21f, 0.27f, 0.30f};
    static const std::vector<float> x4 = {0.17f, 0.1885f, 0.207f, 0.2255f, 0.244f, 0.278f, 0.312f, 0.346f, 0.38f};
    static const std::vector<float> none;
    switch (scale) {
        case 1: return x1;
        case 2: return x2;
        case 4: return x4;
        default: return none;
    }
}

ModelInfo identify(const SafeTensors& st) {
    ModelInfo info;
    std::string why_t, why_v;
    try {
        if (identify_transformer(st, info.transformer, why_t)) {
            info.kind = FileKind::Transformer;
            return info;
        }
    } catch (const Cancelled&) {
        throw;  // a load cancelled while the file is examined: not a reason to call the file unusable
    } catch (const HostOutOfMemory&) {
        throw;  // nor is a system out of memory
    } catch (const std::exception& e) {
        why_t = e.what();
    }
    try {
        if (identify_vae(st, info.vae, why_v)) {
            info.kind = FileKind::Vae;
            return info;
        }
    } catch (const Cancelled&) {
        throw;
    } catch (const HostOutOfMemory&) {
        throw;
    } catch (const std::exception& e) {
        why_v = e.what();
    }
    info.reason = "transformer: " + why_t + "; VAE: " + why_v;
    return info;
}

TransformerInfo require_transformer(const SafeTensors& st) {
    TransformerInfo t;
    std::string why;
    if (!identify_transformer(st, t, why))
        throw std::runtime_error(utf8_from_wide(st.path().wstring()) + " is not a supported transformer: " + why);
    return t;
}

VaeInfo require_vae(const SafeTensors& st) {
    VaeInfo v;
    std::string why;
    if (!identify_vae(st, v, why))
        throw std::runtime_error(utf8_from_wide(st.path().wstring()) + " is not a supported VAE: " + why);
    if (v.latent_channels != 16)
        throw std::runtime_error(utf8_from_wide(st.path().wstring()) + " is a VAE with " +
                                 std::to_string(v.latent_channels) +
                                 " latent channels; this model needs the 16-channel Flux VAE");
    return v;
}

std::string describe(const ModelInfo& info) {
    std::ostringstream o;
    if (info.kind == FileKind::Transformer) {
        const auto& t = info.transformer;
        o << "kind:        transformer\n";
        o << "generation:  " << t.generation
          << (t.generation == 'A'   ? " (repack: modulation linears, computed at load)"
              : t.generation == 'F' ? " (Flash 2B: neighbourhood attention, whole picture in one pass)"
                                    : " (official: modulation tables)")
          << "\n";
        o << "precision:   " << (t.precision == Precision::BF16 ? "BF16" : "INT8 ConvRot (group 256)") << "\n";
        o << "shape:       " << t.blocks << " blocks, width " << t.model_dim << ", " << t.heads << " heads of "
          << t.head_dim << ", feed-forward " << t.ff_dim << ", time " << t.time_dim << ", latent "
          << t.in_channels << " channels\n";
        if (t.generation == 'F') {
            int min_h = t.heads, max_h = 0, min_f = t.ff_dim;
            for (int h : t.block_heads) min_h = std::min(min_h, h), max_h = std::max(max_h, h);
            for (int f : t.block_ff) min_f = std::min(min_f, f);
            o << "blocks:      " << min_h << " to " << max_h << " heads, feed-forward " << min_f << " to " << t.ff_dim
              << " (each block its own); bridge before block " << kFlashBridgeBlock << "\n";
        }
        o << "timesteps:   " << t.timesteps.size() << " (" << t.timestep_source << "):";
        for (float x : t.timesteps) o << " " << x;
        o << "\n";
        o << "scales:      ";
        for (size_t i = 0; i < t.scales.size(); ++i) o << (i ? ", " : "") << "x" << t.scales[i];
        o << "\n";
    } else if (info.kind == FileKind::Vae) {
        const auto& v = info.vae;
        o << "kind:        VAE\n";
        o << "layout:      "
          << (v.layout == VaeLayout::BFL         ? "BFL (Flux original keys)"
              : v.layout == VaeLayout::Taef1 ? "tiny autoencoder (TAEF1: faster, less faithful)"
                                             : "diffusers")
          << "\n";
        o << "dtype:       " << dtype_name(v.dtype) << "\n";
        o << "latent:      " << v.latent_channels << " channels";
        if (v.latent_channels != 16) o << "  -> REJECTED: this model needs the 16-channel Flux VAE";
        o << "\n";
    } else {
        o << "kind:        unknown (" << info.reason << ")\n";
    }
    return o.str();
}

}  // namespace srup
