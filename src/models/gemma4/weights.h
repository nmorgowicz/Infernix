#pragma once

// Logical parameter handles of a loaded Gemma 4 model. Names follow the converter
// (tools/convert/gemma4.py); handles index the frozen Model's bound weights.

#include "core/weight_view.h"
#include "infernix/ops/linear.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace infernix::models::gemma4 {

struct WeightId {
    std::size_t index                          = std::numeric_limits<std::size_t>::max();
    friend bool operator==(WeightId, WeightId) = default;
    [[nodiscard]] bool valid() const noexcept { return index != std::numeric_limits<std::size_t>::max(); }
};

struct WeightUseId {
    WeightId parameter;
    std::size_t use_index = std::numeric_limits<std::size_t>::max();
};

// One mathematical use of a parameter, as the artifact declares it. Gemma 4 formats carry no Use
// auxiliaries (no activation divisors or scales).
struct WeightUse {
    std::string input;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
};

struct BoundWeight {
    std::string name;
    std::vector<std::string> source_objects; // artifact object ID of each view part
    WeightView view;
    std::vector<WeightUse> uses;
};

// Query, key and value (rows of one stored parent, in this order) of a sliding layer.
struct SlidingAttentionWeights {
    WeightId query, key, value;
    WeightId query_norm, key_norm, output;
};

// Global layers store no value projection: V is K (the key's rows are both).
struct GlobalAttentionWeights {
    WeightId query, key;
    WeightId query_norm, key_norm, output;
};

// 26B-A4B routed-expert side of a block. The bank is one gemma4_expert_rs_k64_v1 object
// [experts, hidden, moe_intermediate]; the router tensors and the three extra norms are direct
// BF16 objects, never bank bytes. The block's layer scalar is the checkpoint's BF16 [1] word.
struct MoeLayerWeights {
    WeightId expert_bank;
    WeightId router_proj, router_scale, per_expert_scale;
    WeightId post_ffn_norm_1, pre_ffn_norm_2, post_ffn_norm_2;
    std::uint16_t layer_scalar_bf16 = 0x3C00; // BF16 1.0
};

struct LayerWeights {
    std::variant<SlidingAttentionWeights, GlobalAttentionWeights> attention;
    // gate and up are the consecutive row ranges of one stored parent.
    WeightId gate, up, down;
    WeightId input_norm, post_attention_norm, pre_feedforward_norm, post_feedforward_norm;
    // FP32 [1], Host-resident; layer_scalar_value is its value.
    WeightId layer_scalar;
    float layer_scalar_value = 1.0F;
    // Present only on the 26B-A4B route; absent on the dense 31B.
    std::optional<MoeLayerWeights> moe;
};

struct TextWeights {
    // The vocabulary table and the output head: two parameters (the head's Use is text/final_hidden,
    // A16Only) over the same stored object when embedding_shared. A shared table is the unscaled
    // one: the embedding gather applies TextConfig::embed_normalizer. Otherwise the table is stored
    // prescaled.
    WeightId token_embedding, output_head, final_norm;
    WeightUseId output_head_use;
    bool embedding_shared = false;
    std::vector<LayerWeights> layers;
};

// A query-only assistant layer: its K/V are the target's (AssistantConfig::kv_source_layers).
struct MtpLayerWeights {
    WeightId query, output;
    WeightId gate, up, down;
    WeightId query_norm;
    WeightId input_norm, post_attention_norm, pre_feedforward_norm, post_feedforward_norm;
    WeightId layer_scalar;
    float layer_scalar_value = 1.0F;
};

// Every Use is A16Only. output_projection and output_head each have one Use (mtp/final_hidden).
struct MtpWeights {
    WeightId input_projection, output_projection, output_head, final_norm;
    WeightUseId output_head_use;
    std::vector<MtpLayerWeights> layers;
};

// The vision tower's parameters (tools/convert/gemma4.py _add_vision). q/k/v are the consecutive
// row ranges of one stored parent and so are gate/up; each parent's format is the artifact's
// (q8_g32_fp16 RowSplit, fp8_e4m3fn_row_bf16 or BF16). The table, the standardize pair and every
// norm are direct BF16 tensors; layer_scalar is the checkpoint's absent constant, read but unused.
struct VisionLayerWeights {
    WeightId query, key, value, output;
    WeightId query_norm, key_norm;
    WeightId gate, up, down;
    WeightId input_norm, post_attention_norm, pre_feedforward_norm, post_feedforward_norm;
    WeightId layer_scalar;
    float layer_scalar_value = 1.0F;
};

struct VisionWeights {
    WeightId patch_projection, position_table, std_bias, std_scale, embedding_projection;
    std::vector<VisionLayerWeights> layers;
};

// Handles refer to the frozen model's weight array. No artifact ID lookup is needed in execution.
struct ModelWeights {
    TextWeights text;
    std::optional<MtpWeights> mtp;
    // Present when the load selected vision (LoadOptions::vision).
    std::optional<VisionWeights> vision;
};

} // namespace infernix::models::gemma4
