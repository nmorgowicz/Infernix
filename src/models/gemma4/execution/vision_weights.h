#pragma once

// The vision tower's device parameters and their allocation-time geometry
// (docs/plans/20261209-gemma4-vision-design.md §4.4). Three encodings reach the same ops::linear
// A16 route: BF16, q8_g32_fp16 in RowSplit and fp8_e4m3fn_row_bf16. q/k/v and gate/up are one
// stored parent each, so their fused Weight is one matrix and one call per layer.
//
// Program-free: no Program types and no allocation. `vision_parameters` requires a materialized
// (device-resident) Model; `vision_tower_geometry` runs on a plan-only Model too.

#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/linear.h"
#include "models/gemma4/model.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace infernix::models::gemma4::execution {

// One prepared projection. `policy` is the artifact's Use (A16Only for every vision projection).
struct VisionLinear {
    Weight weight;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    // The weight payload's device extent (its one parent region's bytes): the anchor an offload
    // window rebases the Weight's device pointers against (§5).
    const std::byte* storage      = nullptr;
    std::size_t storage_bytes = 0;

    [[nodiscard]] int rows() const noexcept { return weight.n; }
    [[nodiscard]] int input_width() const noexcept { return weight.k; }
};

// One encoder block's parameters. qkv is the fused [3H, H] query/key/value bank (Q rows first,
// then K, then V); gate_up is the fused [2I, H] gate/up bank.
struct VisionBlockParameters {
    VisionLinear qkv;
    VisionLinear output;
    VisionLinear gate_up;
    VisionLinear down;
    // BF16 [head_dim] per-head q/k scales; the v norm and the pre-projection norm are weightless.
    Tensor query_norm;
    Tensor key_norm;
    // BF16 [H] RMSNorm sandwich scales.
    Tensor input_norm;
    Tensor post_attention_norm;
    Tensor pre_feedforward_norm;
    Tensor post_feedforward_norm;
};

struct VisionParameters {
    VisionLinear patch_projection;      // [H, 3 * patch_size^2]
    VisionLinear embedding_projection;  // [text_hidden, H]
    // BF16 [H, 2 * position_embedding_size]: the x-table's rows then the y-table's, the layout
    // vision_pos_embed_add reads (index x, index N + y).
    Tensor position_table;
    Tensor std_bias;   // BF16 [H]
    Tensor std_scale;  // BF16 [H]
    std::vector<VisionBlockParameters> layers;
};

// Requires Model::weights_resident(); throws otherwise (a geometry-only model has no device data).
[[nodiscard]] VisionParameters vision_parameters(const Model& model);

// The native geometry each projection's scratch depends on: format, logical N/K and policy.
struct VisionLinearGeometry {
    QType qtype              = QType::BF16;
    std::int32_t n           = 0;
    std::int32_t k           = 0;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
};

struct VisionBlockGeometry {
    VisionLinearGeometry qkv, output, gate_up, down;
};

struct VisionTowerGeometry {
    VisionLinearGeometry patch_projection, embedding_projection;
    std::vector<VisionBlockGeometry> layers;
};

// From the bound weight views alone: valid on a plan-only Model (no device read).
[[nodiscard]] VisionTowerGeometry vision_tower_geometry(const Model& model);

// The byte extents the offloaded tower stages, in its phase order (execution/vision_offload.h): the prelude (patch
// projection, position table, std bias, std scale), the merger (embedding projection) and per layer qkv, output,
// gate_up, down, then the six norms. Valid on a plan-only Model (geometry only), so the planner can charge the window.
struct VisionStageExtents {
    std::vector<std::size_t> prelude, merger;
    std::vector<std::vector<std::size_t>> layers;
};
[[nodiscard]] VisionStageExtents vision_stage_extents(const Model& model);

} // namespace infernix::models::gemma4::execution
