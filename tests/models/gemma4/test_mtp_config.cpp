// Gemma 4 MTP config admission, CPU only: the 26B-A4B target now admits the plain assistant on the
// resident expert route and keeps its host-expert placement refused; the assistant's KV sources are
// the target's last layer of each kind; a foreign, mismatched or kind-diverging assistant is refused.
#include "artifact/schema.h"
#include "models/gemma4/config.h"
#include "models/load_options.h"

#include <iostream>
#include <string>
#include <string_view>

namespace {

using namespace infernix;
namespace g4 = infernix::models::gemma4;
using artifact::Json;

constexpr std::string_view kText = R"({
  "architectures": ["Gemma4ForCausalLM"],
  "model_type": "gemma4_text",
  "hidden_size": 2816,
  "vocab_size": 262144,
  "num_hidden_layers": 30,
  "max_position_embeddings": 262144,
  "intermediate_size": 2112,
  "num_attention_heads": 16,
  "head_dim": 256,
  "global_head_dim": 512,
  "num_key_value_heads": 8,
  "num_global_key_value_heads": 2,
  "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention",
                  "sliding_attention","full_attention","sliding_attention","sliding_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","sliding_attention",
                  "sliding_attention","full_attention","sliding_attention","sliding_attention",
                  "sliding_attention","sliding_attention","sliding_attention","full_attention",
                  "sliding_attention","sliding_attention","sliding_attention","sliding_attention",
                  "sliding_attention","full_attention"],
  "sliding_window": 1024,
  "rms_norm_eps": 0.000001,
  "final_logit_softcapping": 30.0,
  "tie_word_embeddings": true,
  "hidden_activation": "gelu_pytorch_tanh",
  "attention_scale": 1.0,
  "embed_normalizer": 53.0,
  "rope_sliding_theta": 10000.0,
  "rope_global_theta": 1000000.0,
  "partial_rotary_factor": 0.25,
  "prope_pairs": 64,
  "prope_rotary_dim": 128,
  "prope_theta_eff": 31.622776,
  "enable_moe_block": true,
  "attention_k_eq_v": true,
  "num_experts": 128,
  "moe_intermediate_size": 704,
  "top_k_experts": 8
})";

constexpr std::string_view kAssistant = R"({
  "architectures": ["Gemma4Assistant"],
  "hidden_size": 1024,
  "backbone_hidden_size": 2816,
  "intermediate_size": 8192,
  "num_hidden_layers": 4,
  "num_attention_heads": 16,
  "head_dim": 256,
  "global_head_dim": 512,
  "num_key_value_heads": 8,
  "num_global_key_value_heads": 2,
  "layer_types": ["sliding_attention","sliding_attention","sliding_attention","full_attention"],
  "kv_source_layers": [28,28,28,29],
  "sliding_window": 1024,
  "rms_norm_eps": 0.000001,
  "vocab_size": 262144,
  "rope_sliding_theta": 10000.0,
  "prope_rotary_dim": 128,
  "prope_theta_eff": 31.622776
})";

void fail(const std::string& message) {
    throw std::runtime_error(message);
}

void require(bool ok, std::string_view message) {
    if (!ok) { fail(std::string(message)); }
}

Json json(std::string_view text) { return artifact::parse_json(text, "test config"); }

artifact::Directory directory(bool moe = true, Json assistant = json(kAssistant)) {
    artifact::Directory out;
    out.components["text"].config = json(kText);
    if (!moe) {
        for (const char* key : {"enable_moe_block", "attention_k_eq_v", "num_experts", "moe_intermediate_size",
                                "top_k_experts"}) {
            out.components["text"].config.erase(key);
        }
    }
    out.components["mtp"].config = std::move(assistant);
    out.components["mtp"].target = "text";
    return out;
}

void refuses(const artifact::Directory& directory, const models::LoadOptions& options, std::string_view needle) {
    try {
        (void)g4::parse_config(directory, options);
    } catch (const std::exception& error) {
        if (std::string(error.what()).find(needle) == std::string::npos) {
            fail("refusal does not name " + std::string(needle) + ": " + error.what());
        }
        return;
    }
    fail("config accepted a route without " + std::string(needle));
}

void resident_26b_drafts() {
    models::LoadOptions options;
    options.speculative = SpeculativeBackend::Mtp;
    const auto config = g4::parse_config(directory(), options);
    require(config.mtp.has_value(), "resident 26B MTP was not parsed");
    require(config.text.enable_moe_block && config.text.attention_k_eq_v, "26B text identity changed");
    require(config.mtp->backbone_hidden_size == config.text.hidden_size, "backbone hidden differs");
    require(config.mtp->kv_source_layers == std::vector<std::uint32_t>{28, 28, 28, 29},
            "assistant KV sources are not the target's last layer of each kind");
    require(config.mtp->layer_types[3] == g4::LayerKind::Global, "the assistant's last layer is not global");
}

void host_experts_stay_refused() {
    models::LoadOptions options;
    options.speculative = SpeculativeBackend::Mtp;
    options.gemma4_host_experts = 32;
    refuses(directory(), options, "host-experts");
}

void other_purposes_stay_refused() {
    models::LoadOptions options;
    options.speculative = SpeculativeBackend::Mtp;
    options.purpose = EnginePurpose::CausalScoring;
    refuses(directory(), options, "CausalScoring");
    options.purpose = EnginePurpose::Generation;
    options.speculative = SpeculativeBackend::DFlash2;
    refuses(directory(), options, "MTP assistant");
}

void foreign_or_mismatched_assistant() {
    models::LoadOptions options;
    options.speculative = SpeculativeBackend::Mtp;
    auto wrong_arch = json(kAssistant);
    wrong_arch["architectures"] = {"Other"};
    refuses(directory(true, wrong_arch), options, "not Gemma4Assistant");

    auto wrong_backbone = json(kAssistant);
    wrong_backbone["backbone_hidden_size"] = 1024;
    refuses(directory(true, wrong_backbone), options, "backbone_hidden_size");

    auto wrong_vocab = json(kAssistant);
    wrong_vocab["vocab_size"] = 1234;
    refuses(directory(true, wrong_vocab), options, "vocab_size");

    auto wrong_source = json(kAssistant);
    wrong_source["kv_source_layers"] = {28, 28, 28, 28};
    refuses(directory(true, wrong_source), options, "disagree");

    auto wrong_window = json(kAssistant);
    wrong_window["sliding_window"] = 512;
    refuses(directory(true, wrong_window), options, "disagree");

    auto foreign_source = json(kAssistant);
    foreign_source["kv_source_layers"] = {28, 28, 28, 30};
    refuses(directory(true, foreign_source), options, "outside the target");
}

void dense_target_still_admits_the_assistant() {
    models::LoadOptions options;
    options.speculative = SpeculativeBackend::Mtp;
    const auto config = g4::parse_config(directory(false), options);
    require(config.mtp.has_value() && !config.text.enable_moe_block,
            "the dense target's assistant admission regressed");
}

} // namespace

int main() {
    try {
        resident_26b_drafts();
        host_experts_stay_refused();
        other_purposes_stay_refused();
        foreign_or_mismatched_assistant();
        dense_target_still_admits_the_assistant();
        std::cout << "gemma4 MTP config admission passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "gemma4 MTP config admission failed: " << error.what() << '\n';
        return 1;
    }
}
