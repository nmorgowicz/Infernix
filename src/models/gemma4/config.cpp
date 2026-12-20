#include "models/gemma4/config.h"

#include "artifact/schema.h"
#include "models/registry.h"

#include <charconv>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>

namespace infernix::models::gemma4 {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) {
    return integer(config.at(name), name);
}

// A finite real value; positive: strictly greater than zero.
float real(const Json& config, const char* name, bool positive = true) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = static_cast<float>(value.get<double>());
    if (!std::isfinite(result) || (positive && result <= 0)) {
        throw ArtifactError(std::string(name) + (positive ? " must be positive finite FP32"
                                                          : " must be finite FP32"));
    }
    return result;
}

void require_string(const Json& config, const char* name, std::string_view expected) {
    const auto& value = config.at(name);
    if (!value.is_string() || value.get<std::string>() != expected) {
        throw ArtifactError(std::string(name) + " must be " + std::string(expected));
    }
}

std::vector<LayerKind> layer_kinds(const Json& value, std::uint32_t count, const char* label) {
    if (!value.is_array() || value.size() != count) {
        throw ArtifactError(std::string(label) + " must name every layer");
    }
    std::vector<LayerKind> out;
    out.reserve(count);
    for (const auto& kind : value) {
        if (kind == "sliding_attention") {
            out.push_back(LayerKind::Sliding);
        } else if (kind == "full_attention") {
            out.push_back(LayerKind::Global);
        } else {
            throw ArtifactError(std::string(label) + ": unknown layer type");
        }
    }
    return out;
}

void require_attention_geometry(std::uint32_t heads, std::uint32_t head_dim, std::uint32_t global_head_dim,
                                std::uint32_t kv_heads, std::uint32_t global_kv_heads,
                                std::string_view label) {
    if (heads % kv_heads != 0 || heads % global_kv_heads != 0) {
        throw ArtifactError(std::string(label) + ": query heads must be divisible by the KV head counts");
    }
    // Sliding layers rotate the whole head: half-split pairs.
    if (head_dim % 2 != 0 || global_head_dim % 2 != 0) {
        throw ArtifactError(std::string(label) + ": head dimensions must be even");
    }
}

void require_prope(std::uint32_t rotary_dim, std::uint32_t global_head_dim, float theta_eff,
                   std::string_view label) {
    if (rotary_dim % 2 != 0 || rotary_dim > global_head_dim) {
        throw ArtifactError(std::string(label) + ": prope_rotary_dim must be even and at most global_head_dim");
    }
    if (!std::isfinite(theta_eff) || theta_eff <= 0) {
        throw ArtifactError(std::string(label) + ": prope_theta_eff must be positive finite FP32");
    }
}

TextConfig text(const Json& value) {
    // The dense 31B route has no MoE keys. The 26B-A4B route needs the expert bank, router dimensions
    // and the explicit global K == V declaration; its capability admission is checked at the end of
    // this function and the stored expert-bank format is checked when the bank binds.
    bool moe = false, k_eq_v = false;
    if (value.contains("enable_moe_block")) {
        if (!value.at("enable_moe_block").is_boolean()) {
            throw ArtifactError("enable_moe_block must be a boolean");
        }
        moe = value.at("enable_moe_block").get<bool>();
    }
    if (value.contains("attention_k_eq_v")) {
        if (!value.at("attention_k_eq_v").is_boolean()) {
            throw ArtifactError("attention_k_eq_v must be a boolean");
        }
        k_eq_v = value.at("attention_k_eq_v").get<bool>();
    }
    require_members(
        value,
        {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
         "max_position_embeddings", "intermediate_size", "num_attention_heads", "head_dim",
         "global_head_dim", "num_key_value_heads", "num_global_key_value_heads", "layer_types",
         "sliding_window", "rms_norm_eps", "final_logit_softcapping", "tie_word_embeddings",
         "hidden_activation", "attention_scale", "embed_normalizer", "rope_sliding_theta",
         "rope_global_theta", "partial_rotary_factor", "prope_pairs", "prope_rotary_dim",
         "prope_theta_eff"},
        {"global_k_norm_scalar", "global_output_order", "enable_moe_block", "attention_k_eq_v",
         "num_experts", "moe_intermediate_size", "top_k_experts"}, "text config");
    const auto& names = value.at("architectures");
    if (!names.is_array() || names.size() != 1) {
        throw ArtifactError("architectures must name one implementation");
    }
    if (resolve_architecture(artifact::require_id(names[0], "architecture"),
                             artifact::require_id(value.at("model_type"), "model_type")) !=
        Architecture::Gemma4) {
        throw ArtifactError("text component is not Gemma4");
    }
    if (value.at("tie_word_embeddings") != true) {
        throw ArtifactError("Gemma4 requires tied word embeddings");
    }
    require_string(value, "hidden_activation", "gelu_pytorch_tanh");
    if (!value.at("attention_scale").is_number() || value.at("attention_scale").get<double>() != 1.0) {
        throw ArtifactError("Gemma4 attention_scale must be 1.0");
    }
    TextConfig out;
    out.hidden_size                 = dimension(value, "hidden_size");
    out.vocab_size                  = dimension(value, "vocab_size");
    out.num_hidden_layers           = dimension(value, "num_hidden_layers");
    out.max_position_embeddings     = dimension(value, "max_position_embeddings");
    out.intermediate_size           = dimension(value, "intermediate_size");
    out.num_attention_heads         = dimension(value, "num_attention_heads");
    out.head_dim                    = dimension(value, "head_dim");
    out.global_head_dim             = dimension(value, "global_head_dim");
    out.num_key_value_heads         = dimension(value, "num_key_value_heads");
    out.num_global_key_value_heads  = dimension(value, "num_global_key_value_heads");
    out.sliding_window              = dimension(value, "sliding_window");
    out.rms_norm_eps                = real(value, "rms_norm_eps");
    out.final_logit_softcapping     = real(value, "final_logit_softcapping");
    out.embed_normalizer            = real(value, "embed_normalizer");
    out.rope_sliding_theta          = real(value, "rope_sliding_theta");
    out.rope_global_theta           = real(value, "rope_global_theta");
    out.partial_rotary_factor       = real(value, "partial_rotary_factor");
    out.prope_pairs                 = dimension(value, "prope_pairs");
    out.prope_rotary_dim            = dimension(value, "prope_rotary_dim");
    out.prope_theta_eff             = real(value, "prope_theta_eff");
    out.enable_moe_block            = moe;
    out.attention_k_eq_v            = k_eq_v;
    if (moe) {
        out.num_experts             = dimension(value, "num_experts");
        out.moe_intermediate_size   = dimension(value, "moe_intermediate_size");
        out.top_k_experts           = dimension(value, "top_k_experts");
    }
    out.layer_types                 = layer_kinds(value.at("layer_types"), out.num_hidden_layers, "layer_types");
    require_attention_geometry(out.num_attention_heads, out.head_dim, out.global_head_dim,
                               out.num_key_value_heads, out.num_global_key_value_heads, "text config");
    if (out.partial_rotary_factor > 1.0F) {
        throw ArtifactError("partial_rotary_factor must be in (0, 1]");
    }
    if (std::uint64_t(out.prope_pairs) * 2 != out.prope_rotary_dim) {
        throw ArtifactError("prope_rotary_dim must be twice prope_pairs");
    }
    require_prope(out.prope_rotary_dim, out.global_head_dim, out.prope_theta_eff, "text config");
    for (std::uint32_t i = 0; i < out.num_hidden_layers; ++i) {
        (out.layer_types[i] == LayerKind::Global ? out.last_global_layer : out.last_sliding_layer) = i;
    }
    if (value.contains("global_k_norm_scalar")) {
        const auto& scalars = value.at("global_k_norm_scalar");
        if (!scalars.is_object()) { throw ArtifactError("global_k_norm_scalar must be an object"); }
        for (const auto& [key, scalar] : scalars.items()) {
            std::uint32_t layer = 0;
            const auto parsed   = std::from_chars(key.data(), key.data() + key.size(), layer);
            if (key.empty() || parsed.ec != std::errc{} || parsed.ptr != key.data() + key.size() ||
                layer >= out.num_hidden_layers || out.layer_types[layer] != LayerKind::Global) {
                throw ArtifactError("global_k_norm_scalar keys must be global layer indices");
            }
            if (!scalar.is_number() || !std::isfinite(scalar.get<double>())) {
                throw ArtifactError("global_k_norm_scalar values must be finite reals");
            }
            out.global_k_norm_scalar.emplace(layer, static_cast<float>(scalar.get<double>()));
        }
    }
    if (value.contains("global_output_order")) {
        if (value.at("global_output_order") != "source") { throw ArtifactError("global_output_order must be source"); }
        out.global_output_source_order = true;
    }
    // Capability admission for the one implemented 26B route: global K == V (attention_k_eq_v),
    // BF16 dense/router/norm tensors, one gemma4_expert_rs_k64_v1 bank per layer
    // (q4_g32, q4_g64 or q5_g64; the loader refuses other formats and the program requires one
    // format for every layer), and text only. Everything not in this list fails here, before
    // plan_load allocates anything.
    if (out.enable_moe_block) {
        if (!out.attention_k_eq_v) {
            throw ArtifactError("26B MoE text requires attention_k_eq_v: global layers store no V projection");
        }
        if (out.global_output_source_order) {
            throw ArtifactError("26B MoE text requires the converter's native global output permutation");
        }
        if (out.num_hidden_layers == 0) { throw ArtifactError("26B MoE text has no layers"); }
        if (out.hidden_size % 64 != 0 || out.moe_intermediate_size % 64 != 0) {
            throw ArtifactError("26B MoE expert geometry requires hidden_size and moe_intermediate_size divisible by 64");
        }
        if (out.num_experts < 8 || out.top_k_experts != 8) {
            throw ArtifactError("26B MoE text requires at least 8 experts and top_k_experts == 8 (the routed dispatch's slot count)");
        }
    }
    return out;
}

AssistantConfig assistant(const Json& value, const TextConfig& target) {
    require_members(
        value,
        {"architectures", "hidden_size", "backbone_hidden_size", "intermediate_size",
         "num_hidden_layers", "num_attention_heads", "head_dim", "global_head_dim",
         "num_key_value_heads", "num_global_key_value_heads", "layer_types", "kv_source_layers",
         "sliding_window", "rms_norm_eps", "vocab_size", "rope_sliding_theta", "prope_rotary_dim",
         "prope_theta_eff"},
        {}, "MTP config");
    const auto& names = value.at("architectures");
    if (!names.is_array() || names.size() != 1 ||
        artifact::require_id(names[0], "architecture") != "Gemma4Assistant") {
        throw ArtifactError("MTP component is not Gemma4Assistant");
    }
    AssistantConfig out;
    out.hidden_size                 = dimension(value, "hidden_size");
    out.backbone_hidden_size        = dimension(value, "backbone_hidden_size");
    out.intermediate_size           = dimension(value, "intermediate_size");
    out.num_hidden_layers           = dimension(value, "num_hidden_layers");
    out.num_attention_heads         = dimension(value, "num_attention_heads");
    out.head_dim                    = dimension(value, "head_dim");
    out.global_head_dim             = dimension(value, "global_head_dim");
    out.num_key_value_heads         = dimension(value, "num_key_value_heads");
    out.num_global_key_value_heads  = dimension(value, "num_global_key_value_heads");
    out.sliding_window              = dimension(value, "sliding_window");
    out.rms_norm_eps                = real(value, "rms_norm_eps");
    out.vocab_size                  = dimension(value, "vocab_size");
    out.rope_sliding_theta          = real(value, "rope_sliding_theta");
    out.prope_rotary_dim            = dimension(value, "prope_rotary_dim");
    out.prope_theta_eff             = real(value, "prope_theta_eff");
    out.layer_types                 = layer_kinds(value.at("layer_types"), out.num_hidden_layers, "layer_types");
    if (out.backbone_hidden_size != target.hidden_size) {
        throw ArtifactError("MTP backbone_hidden_size differs from the target hidden size");
    }
    if (out.vocab_size != target.vocab_size) {
        throw ArtifactError("MTP vocab_size differs from the target vocabulary");
    }
    require_attention_geometry(out.num_attention_heads, out.head_dim, out.global_head_dim,
                               out.num_key_value_heads, out.num_global_key_value_heads, "MTP config");
    require_prope(out.prope_rotary_dim, out.global_head_dim, out.prope_theta_eff, "MTP config");
    const auto& sources = value.at("kv_source_layers");
    if (!sources.is_array() || sources.size() != out.num_hidden_layers) {
        throw ArtifactError("kv_source_layers must name a target layer for every MTP layer");
    }
    for (std::uint32_t i = 0; i < out.num_hidden_layers; ++i) {
        const auto source = integer(sources[i], "kv_source_layers entry", false);
        if (source >= target.num_hidden_layers) {
            throw ArtifactError("MTP KV source is outside the target");
        }
        // The assistant's query reads the source layer's K/V, so the two attentions must match.
        const LayerKind kind = out.layer_types[i], source_kind = target.layer_types[source];
        if (kind != source_kind || out.head_dim_of(kind) != target.head_dim_of(source_kind) ||
            out.kv_heads_of(kind) != target.kv_heads_of(source_kind) ||
            out.window_of(kind) != target.window_of(source_kind)) {
            throw ArtifactError("MTP layer and its KV source layer disagree");
        }
        out.kv_source_layers.push_back(source);
    }
    return out;
}

} // namespace

namespace {
// The `vision` component's config (tools/convert/gemma4.py vision_config). Every arithmetic
// assumption the tower makes is checked here, before any weight is bound or allocated.
VisionConfig vision_config(const artifact::Json& config, const TextConfig& text) {
    require_string(config, "model_type", "gemma4_vision");
    if (!config.contains("hidden_activation")) { throw ArtifactError("vision.hidden_activation is required"); }
    require_string(config, "hidden_activation", "gelu_pytorch_tanh");
    VisionConfig out;
    out.hidden_size         = dimension(config, "hidden_size");
    out.text_hidden_size    = dimension(config, "text_hidden_size");
    out.intermediate_size   = dimension(config, "intermediate_size");
    out.num_hidden_layers   = dimension(config, "num_hidden_layers");
    out.num_attention_heads = dimension(config, "num_attention_heads");
    out.num_key_value_heads = dimension(config, "num_key_value_heads");
    out.head_dim            = dimension(config, "head_dim");
    out.patch_size          = dimension(config, "patch_size");
    out.patch_pixels        = dimension(config, "patch_pixels");
    out.pooling_kernel_size = dimension(config, "pooling_kernel_size");
    out.position_embedding_size = dimension(config, "position_embedding_size");
    out.default_output_length   = dimension(config, "default_output_length");
    out.rms_norm_eps            = real(config, "rms_norm_eps");
    out.rope_theta              = real(config, "rope_theta");
    if (out.text_hidden_size != text.hidden_size) {
        throw ArtifactError("vision.text_hidden_size differs from the text hidden size");
    }
    // MHA, no GQA, and the whole head rotates: 36 channels per spatial axis.
    if (out.num_key_value_heads != out.num_attention_heads ||
        out.hidden_size != out.num_attention_heads * out.head_dim) {
        throw ArtifactError("vision heads, head_dim and hidden_size must describe MHA");
    }
    if (out.head_dim % 4 != 0) { throw ArtifactError("vision.head_dim must be divisible by 4 for 2-D RoPE"); }
    // The ported attention and axial-RoPE Ops are specialized for this geometry (V1): 72 channels,
    // 36 per spatial axis, 16 heads.
    if (out.head_dim != 72 || out.num_attention_heads != 16) {
        throw ArtifactError("the vision Ops require head_dim 72 and 16 heads");
    }
    if (out.patch_pixels != 3 * out.patch_size * out.patch_size) {
        throw ArtifactError("vision.patch_pixels must be 3 * patch_size^2");
    }
    // The frontend plans 16x16 patches and the tower's patch Op reads that row width.
    if (out.patch_size != 16) { throw ArtifactError("vision.patch_size must be 16"); }
    if (!config.contains("standardize") || !config.at("standardize").is_boolean() ||
        !config.at("standardize").get<bool>()) {
        throw ArtifactError("vision.standardize must be true (the post-pool standardize)");
    }
    // The frontend plans an exact patch grid on the 3x3 bins this tower pools.
    if (out.pooling_kernel_size != 3) { throw ArtifactError("vision.pooling_kernel_size must be 3"); }
    // The 1120 budget puts 10,080 patches on one row of the widest plan: the table must hold it.
    if (out.position_embedding_size < 10080) {
        throw ArtifactError("vision.position_embedding_size cannot address a 1120-token image");
    }
    if (out.default_output_length != 70 && out.default_output_length != 140 &&
        out.default_output_length != 280 && out.default_output_length != 560 &&
        out.default_output_length != 1120) {
        throw ArtifactError("vision.default_output_length must be 70, 140, 280, 560 or 1120");
    }
    if (config.contains("attention_scale")) {
        if (!config.at("attention_scale").is_number() ||
            config.at("attention_scale").get<double>() != 1.0) {
            throw ArtifactError("vision.attention_scale must be 1.0 (the encoder is unscaled)");
        }
    }
    return out;
}

} // namespace

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        if (options.speculative != SpeculativeBackend::None && !options.mtp()) {
            throw ArtifactError("speculative decoding uses the MTP assistant (--spec mtp)");
        }
        if (options.mtp() && options.purpose != EnginePurpose::Generation) {
            throw ArtifactError("CausalScoring loads the text backbone only");
        }
        if (!options.draft_model.empty()) { throw ArtifactError("--draft-model is not supported"); }
        if (options.proposal_head != ProposalHead::Full) {
            throw ArtifactError("proposal heads are not supported");
        }
        if (options.rope_yarn_factor != 1.0F) { throw ArtifactError("YaRN is not supported"); }
        if (options.lossless || options.reference) {
            throw ArtifactError("the lossless route is not supported");
        }
        if (options.stream_experts) {
            throw ArtifactError("the weights are device-resident");
        }
        Config out;
        out.text = text(directory.component("text").config);
        out.has_mtp_component = directory.components.contains("mtp");
        out.has_vision_component = directory.components.contains("vision");
        if (out.has_vision_component) {
            const auto& vision_json = directory.component("vision").config;
            if (vision_json.contains("default_output_length")) {
                out.vision_default_soft_tokens =
                    integer(vision_json.at("default_output_length"), "vision.default_output_length");
            }
        }
        if (options.vision_offload && !options.vision) {
            throw ArtifactError("--vision-offload needs --vision");
        }
        if (options.vision) {
            if (!directory.components.contains("vision")) {
                throw ArtifactError("the artifact has no vision component");
            }
            const auto& component = directory.component("vision");
            if (component.target && *component.target != "text") {
                throw ArtifactError("the vision component must target the text component");
            }
            out.vision = vision_config(component.config, out.text);
        }
        if (options.gemma4_host_experts != 0 && options.gemma4_offload_frames != 0) {
            throw ArtifactError("--gemma4-host-experts and --gemma4-offload-frames are mutually exclusive");
        }
        if (options.gemma4_offload_frames != 0) {
            // The dynamic frame tier: 26B-A4B text only, an eager route, and no other host/streamed
            // placement that would give the same expert bytes a second meaning.
            if (!out.text.enable_moe_block) {
                throw ArtifactError("--gemma4-offload-frames is implemented only for the Gemma 4 26B-A4B MoE text route");
            }
            if (options.stream_experts) {
                throw ArtifactError("--gemma4-offload-frames is exclusive with --stream-experts");
            }
            if (options.gemma4_offload_frames < out.text.num_hidden_layers) {
                throw ArtifactError("--gemma4-offload-frames must provide at least one frame per routed layer");
            }
            if (options.gemma4_offload_frames >
                out.text.num_hidden_layers * static_cast<std::uint64_t>(out.text.num_experts - 1)) {
                throw ArtifactError("--gemma4-offload-frames exceeds every layer's routed experts");
            }
        }
        if (options.gemma4_host_experts != 0) {
            // One explicit experimental route: 26B-A4B text only, a proper prefix of each bank, and no
            // other host/streamed placement that would need a second meaning for the same bytes.
            if (!out.text.enable_moe_block) {
                throw ArtifactError("--gemma4-host-experts is implemented only for the Gemma 4 26B-A4B MoE text route");
            }
            if (options.stream_experts) {
                throw ArtifactError("--gemma4-host-experts is exclusive with --stream-experts");
            }
            if (options.gemma4_host_experts >= out.text.num_experts) {
                throw ArtifactError("--gemma4-host-experts must be smaller than the 128-experts bank");
            }
            // The 26B MTP route is qualified only with every routed expert device-resident. The host
            // tier's eager D2H handoff is a separate, unqualified draft path; refuse it here rather
            // than accept a combination whose assistant carry is computed beside a host tier.
            if (options.mtp()) {
                throw ArtifactError("26B MoE text does not support the MTP assistant with --gemma4-host-experts");
            }
        }
        if (options.mtp()) {
            if (!directory.components.contains("mtp")) {
                throw ArtifactError("the artifact has no MTP component");
            }
            const auto& component = directory.component("mtp");
            if (component.target != "text") { throw ArtifactError("MTP target must be text"); }
            out.mtp = assistant(component.config, out.text);
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Gemma4 config: ") + error.what());
    }
}

} // namespace infernix::models::gemma4
