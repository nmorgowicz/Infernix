#include "models/gemma4/execution/vision_weights.h"

#include "core/weight_view.h"
#include "infernix/ops/weight_input.h"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::gemma4::execution {
namespace {

int dimension(std::uint64_t value) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Vision parameters: dimension exceeds native tensor range");
    }
    return static_cast<int>(value);
}

// The one Use a vision projection declares; load.cpp already required A16Only.
ops::LinearPolicy policy_of(const BoundWeight& bound) {
    if (bound.uses.size() != 1) {
        throw std::invalid_argument(bound.name + ": a vision projection has exactly one Use");
    }
    return bound.uses.front().policy;
}

// Codec and extent metadata of one logical matrix view, without a device read.
VisionLinearGeometry linear_geometry(const WeightView& view, const BoundWeight& bound) {
    const auto region = contiguous_weight_region(view);
    const auto& g     = region.parent->geometry;
    // A row-scaled FP8 matrix addresses only its complete parent: a fused q/k/v or gate/up group
    // is checked as the joined view (all members, in order), never one member alone.
    if (view.shape.size() != 2 ||
        (g.layout != QuantLayout::Contiguous && (g.shape.size() != 2 || view.shape[1] != g.shape[1])) ||
        (g.layout == QuantLayout::RowScale && !is_complete_weight(view))) {
        throw std::invalid_argument(bound.name + ": unsupported vision matrix geometry");
    }
    VisionLinearGeometry out;
    out.qtype  = g.format;
    out.n      = dimension(view.shape[0]);
    out.k      = dimension(view.shape[1]);
    out.policy = policy_of(bound);
    return out;
}

VisionLinearGeometry linear_geometry(const BoundWeight& bound) {
    return linear_geometry(bound.view, bound);
}

// One fused projection (q/k/v or gate/up): the members' common K, format and policy, rows summed.
VisionLinearGeometry group_geometry(const Model& model, std::initializer_list<WeightId> ids) {
    const BoundWeight& first = model.weight(*ids.begin());
    WeightView joined;
    joined.shape = {0, first.view.shape.size() == 2 ? first.view.shape[1] : 0};
    for (const WeightId id : ids) {
        const BoundWeight& member = model.weight(id);
        if (member.view.shape.size() != 2 || member.view.shape[1] != joined.shape[1] ||
            policy_of(member) != policy_of(first) ||
            contiguous_weight_region(member.view).parent->geometry.format !=
                contiguous_weight_region(first.view).parent->geometry.format) {
            throw std::invalid_argument(first.name + ": a fused group must share one K, format and policy");
        }
        joined.shape[0] += member.view.shape[0];
        joined.parts.insert(joined.parts.end(), member.view.parts.begin(), member.view.parts.end());
    }
    return linear_geometry(joined, first);
}

// A device-resident contiguous BF16 direct tensor with `width` words on its fastest axis.
Tensor direct_tensor(const BoundWeight& bound, std::int32_t width) {
    constexpr std::uint64_t kWord = sizeof(std::uint16_t);
    const auto region             = contiguous_weight_region(bound.view);
    const auto& g                 = region.parent->geometry;
    if (width <= 0 || g.format != QType::BF16 || g.layout != QuantLayout::Contiguous) {
        throw std::invalid_argument(bound.name + ": expected a contiguous BF16 tensor");
    }
    if (region.parent->device == nullptr) {
        throw std::invalid_argument(bound.name + ": BF16 tensor is not device-visible");
    }
    const std::uint64_t words = region.end - region.begin;
    if (words % static_cast<std::uint64_t>(width) != 0) {
        throw std::invalid_argument(bound.name + ": logical tensor shape differs from its weight");
    }
    Tensor out;
    out.data  = const_cast<std::byte*>(region.parent->device) + region.begin * kWord;
    out.dtype = DType::BF16;
    out.ne[0] = width;
    out.ne[1] = static_cast<std::int32_t>(words / static_cast<std::uint64_t>(width));
    out.ne[2] = out.ne[3] = 1;
    out.nb[0] = static_cast<std::int64_t>(kWord);
    out.nb[1] = static_cast<std::int64_t>(width) * static_cast<std::int64_t>(kWord);
    out.nb[2] = out.nb[3] = 0;
    return out;
}

// The stored extent an offload window stages for a projection (or fused group): a contiguous BF16 matrix is the words
// from its first member's begin to its last member's end; every other layout addresses its codes, high plane and
// scales by parent offsets, so its extent is the whole parent's bytes. Reads geometry only.
std::size_t storage_extent(const Model& model, std::initializer_list<WeightId> ids) {
    constexpr std::uint64_t kWord = sizeof(std::uint16_t);
    const auto region = contiguous_weight_region(model.weight(*ids.begin()).view);
    if (region.parent->geometry.layout != QuantLayout::Contiguous) {
        return static_cast<std::size_t>(region.parent->geometry.bytes);
    }
    std::uint64_t last_end = region.end;
    for (const WeightId id : ids) {
        const auto member = contiguous_weight_region(model.weight(id).view);
        if (member.parent != region.parent) {
            throw std::invalid_argument(model.weight(id).name + ": a fused vision group must share one parent");
        }
        last_end = std::max(last_end, member.end);
    }
    return static_cast<std::size_t>((last_end - region.begin) * kWord);
}

// A direct BF16 tensor's bytes (every word of its region).
std::size_t direct_extent(const Model& model, WeightId id) {
    const auto region = contiguous_weight_region(model.weight(id).view);
    return static_cast<std::size_t>((region.end - region.begin) * sizeof(std::uint16_t));
}

VisionLinear prepare(const Model& model, std::initializer_list<WeightId> ids) {
    std::vector<ops::WeightInput> rows;
    rows.reserve(ids.size());
    const auto& bound = model.weight(*ids.begin());
    const auto region = contiguous_weight_region(bound.view);
    constexpr std::uint64_t kWord = sizeof(std::uint16_t);
    for (const WeightId id : ids) {
        const auto& entry = model.weight(id);
        rows.push_back({entry.view, policy_of(entry)});
    }
    VisionLinear out;
    out.weight        = ops::prepare_linear_weight(std::span<const ops::WeightInput>(rows)).weight;
    // prepare_linear_weight addresses the parent's host `data`; a pinned parent (--vision-offload on) is read by the
    // device at its mapped alias (`device`), and for device memory the two are the same address.
    if (!region.parent->device) { throw std::invalid_argument(bound.name + ": the weight is not device-visible"); }
    const auto alias = [&](const void*& p) {
        if (p != nullptr) { p = region.parent->device + (static_cast<const std::byte*>(p) - region.parent->data); }
    };
    alias(out.weight.payload);
    alias(out.weight.qdata);
    alias(out.weight.qhigh);
    alias(out.weight.scales);
    alias(out.weight.escapes);
    alias(out.weight.row_scales);
    out.policy        = policy_of(bound);
    out.storage_bytes = storage_extent(model, ids);
    out.storage       = region.parent->geometry.layout == QuantLayout::Contiguous
                            ? region.parent->device + region.begin * kWord
                            : region.parent->device;
    return out;
}

Tensor direct_vector(const Model& model, WeightId id) {
    const auto& bound = model.weight(id);
    if (bound.view.shape.size() != 1) {
        throw std::invalid_argument(bound.name + ": a vision norm is one-dimensional");
    }
    return direct_tensor(bound, dimension(bound.view.shape[0]));
}

const VisionWeights& bound_vision(const Model& model) {
    if (!model.weights().vision) {
        throw std::invalid_argument("the model was loaded without the vision component");
    }
    return *model.weights().vision;
}

} // namespace

VisionParameters vision_parameters(const Model& model) {
    if (!model.weights_resident()) {
        throw std::invalid_argument("Vision parameters require a materialized model");
    }
    const VisionWeights& w = bound_vision(model);
    VisionParameters out;
    out.patch_projection     = prepare(model, {w.patch_projection});
    out.embedding_projection = prepare(model, {w.embedding_projection});
    out.std_bias             = direct_vector(model, w.std_bias);
    out.std_scale            = direct_vector(model, w.std_scale);
    // The stored table is [2, N, H]; the Op reads a [H, 2N] view (x rows, then y rows) over the
    // same bytes — a zero-copy reinterpretation, not a transpose.
    const auto& table = model.weight(w.position_table);
    if (table.view.shape.size() != 3 || table.view.shape[0] != 2) {
        throw std::invalid_argument(table.name + ": the position table is [2, N, H]");
    }
    out.position_table = direct_tensor(table, dimension(table.view.shape[2]));
    if (out.position_table.ne[1] != static_cast<std::int32_t>(2 * table.view.shape[1])) {
        throw std::invalid_argument(table.name + ": the position table must hold exactly two tables");
    }
    out.layers.reserve(w.layers.size());
    for (const VisionLayerWeights& layer : w.layers) {
        VisionBlockParameters block;
        block.qkv     = prepare(model, {layer.query, layer.key, layer.value});
        block.output  = prepare(model, {layer.output});
        block.gate_up = prepare(model, {layer.gate, layer.up});
        block.down    = prepare(model, {layer.down});
        block.query_norm            = direct_vector(model, layer.query_norm);
        block.key_norm              = direct_vector(model, layer.key_norm);
        block.input_norm            = direct_vector(model, layer.input_norm);
        block.post_attention_norm   = direct_vector(model, layer.post_attention_norm);
        block.pre_feedforward_norm  = direct_vector(model, layer.pre_feedforward_norm);
        block.post_feedforward_norm = direct_vector(model, layer.post_feedforward_norm);
        out.layers.push_back(std::move(block));
    }
    return out;
}

VisionStageExtents vision_stage_extents(const Model& model) {
    const VisionWeights& w = bound_vision(model);
    VisionStageExtents out;
    out.prelude = {storage_extent(model, {w.patch_projection}), direct_extent(model, w.position_table),
                   direct_extent(model, w.std_bias), direct_extent(model, w.std_scale)};
    out.merger  = {storage_extent(model, {w.embedding_projection})};
    out.layers.reserve(w.layers.size());
    for (const VisionLayerWeights& layer : w.layers) {
        out.layers.push_back({storage_extent(model, {layer.query, layer.key, layer.value}),
                              storage_extent(model, {layer.output}),
                              storage_extent(model, {layer.gate, layer.up}),
                              storage_extent(model, {layer.down}),
                              direct_extent(model, layer.query_norm), direct_extent(model, layer.key_norm),
                              direct_extent(model, layer.input_norm), direct_extent(model, layer.post_attention_norm),
                              direct_extent(model, layer.pre_feedforward_norm),
                              direct_extent(model, layer.post_feedforward_norm)});
    }
    return out;
}
VisionTowerGeometry vision_tower_geometry(const Model& model) {
    const VisionWeights& w = bound_vision(model);
    VisionTowerGeometry out;
    out.patch_projection     = linear_geometry(model.weight(w.patch_projection));
    out.embedding_projection = linear_geometry(model.weight(w.embedding_projection));
    out.layers.reserve(w.layers.size());
    for (const VisionLayerWeights& layer : w.layers) {
        VisionBlockGeometry block;
        block.qkv     = group_geometry(model, {layer.query, layer.key, layer.value});
        block.gate_up = group_geometry(model, {layer.gate, layer.up});
        block.output  = linear_geometry(model.weight(layer.output));
        block.down    = linear_geometry(model.weight(layer.down));
        out.layers.push_back(block);
    }
    return out;
}

} // namespace infernix::models::gemma4::execution
