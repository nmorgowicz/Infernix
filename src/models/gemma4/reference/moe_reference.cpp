#include "models/gemma4/reference/moe_reference.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::gemma4::reference {
namespace {

using ops::canon::GateFunction;
namespace canon = ops::canon;

[[noreturn]] void fail(const std::string& detail) {
    throw std::invalid_argument("gemma4 moe reference: " + detail);
}

// The planes are little-endian, like every RowSplit payload in this tree.
std::uint16_t load_u16_le(const std::byte* data) {
    std::uint16_t word = 0;
    std::memcpy(&word, data, sizeof word);
    return word;
}

// Exact binary16 -> binary32 widening. The bank stores only finite nonnegative scales in logical
// groups; the NaN/Inf branches exist so a corrupt bank is detected, not propagated.
float fp16_to_f32(std::uint16_t word) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(word) & 0x8000U) << 16;
    const std::uint32_t exponent = (static_cast<std::uint32_t>(word) >> 10) & 0x1FU;
    std::uint32_t mantissa = static_cast<std::uint32_t>(word) & 0x3FFU;
    if (exponent == 0) {
        if (mantissa == 0) { return canon::f32_from_bits(sign); }
        // Subnormal half: normalize the mantissa and adjust the exponent.
        int e = -14;
        while ((mantissa & 0x400U) == 0) {
            mantissa <<= 1;
            --e;
        }
        mantissa &= 0x3FFU;
        return canon::f32_from_bits(sign | (static_cast<std::uint32_t>(e + 127) << 23) |
                                    (mantissa << 13));
    }
    if (exponent == 0x1FU) {
        return canon::f32_from_bits(sign | 0x7F800000U | (mantissa << 13));
    }
    return canon::f32_from_bits(sign | ((exponent - 15 + 127) << 23) | (mantissa << 13));
}

bool bf16_finite(std::uint16_t word) { return (word & 0x7F80U) != 0x7F80U; }

std::uint64_t logical_groups(const RowSplitMatrixPlan& plan, std::uint64_t group_size) {
    return plan.k / group_size;
}

// The stored group scale, validated. This is where a corrupt bank in a group the reference
// actually reads fails closed.
float group_scale(const RowSplitMatrixPlan& plan, const std::byte* matrix, std::uint64_t row,
                  std::uint64_t group, const char* matrix_name) {
    if (plan.scale_offset + row * plan.scale_row_bytes + (group + 1) * 2 > plan.payload_bytes) {
        fail(std::string(matrix_name) + ": scale word lies outside the matrix payload");
    }
    const float scale =
        fp16_to_f32(load_u16_le(matrix + plan.scale_offset + row * plan.scale_row_bytes + group * 2));
    if (!std::isfinite(scale) || scale < 0.0F) {
        fail(std::string(matrix_name) + ": a logical group scale is not finite and nonnegative");
    }
    return scale;
}

// Signed code of one lane in one stored group. Nibble pairing is the row_split_k128_v1 rule
// (byte j low nibble = lane 2j, high nibble = lane 2j+1); Q5's high bit of lane l is bit l%8 of
// high byte l/8.
int signed_code(const RowSplitMatrixPlan& plan, const std::byte* matrix, std::uint64_t row,
                std::uint64_t group, std::uint64_t lane, unsigned bits) {
    const std::byte* base = matrix + row * plan.base_row_bytes + group * plan.base_bytes_per_group;
    const std::uint8_t byte = static_cast<std::uint8_t>(base[lane / 2]);
    unsigned code = (lane & 1U) != 0 ? (byte >> 4) : (byte & 0x0FU);
    if (bits == 5) {
        const std::byte* high =
            matrix + plan.high_offset + row * plan.high_row_bytes + group * plan.high_bytes_per_group;
        const std::uint8_t bits_byte = static_cast<std::uint8_t>(high[lane / 8]);
        code |= ((bits_byte >> (lane % 8)) & 1U) << 4;
        return (code & 0x10U) != 0 ? static_cast<int>(code) - 32 : static_cast<int>(code);
    }
    return (code & 0x08U) != 0 ? static_cast<int>(code) - 16 : static_cast<int>(code);
}

// c_g = fl32(P_g) * 2^(emax - 147) * scale_g, with the power-of-two factor in two exact steps and
// one final rounding by scale_g. The constants mirror a16_row_output_f32's k = emax - 157 form
// shifted by 2^10 (the bank's group scale replaces the record multiplier).
float group_contribution(std::int64_t sum, int emax, float scale) {
    const int exponent = emax - 147;
    const int high = exponent / 2;
    const int low = exponent - high;
    const float step_high = canon::f32_from_bits(static_cast<std::uint32_t>(high + 127) << 23);
    const float step_low = canon::f32_from_bits(static_cast<std::uint32_t>(low + 127) << 23);
    return canon::mul_rn(
        canon::mul_rn(canon::mul_rn(canon::i64_to_f32_rn(sum), step_high), step_low), scale);
}

// Exact integer sum of one logical group. kSplitGroup is the contract's second path: two exact
// int64 partials added before the cast. Both forms produce the same int64.
std::int64_t group_integer_sum(const RowSplitMatrixPlan& plan, const std::byte* matrix,
                               std::uint64_t row, std::uint64_t group, std::uint64_t group_size,
                               unsigned bits, const A16Column& column,
                               ExpertAccumulation accumulation) {
    const std::uint64_t begin = group * group_size;
    std::int64_t sum = 0;
    if (accumulation == ExpertAccumulation::kSplitGroup) {
        const std::uint64_t half = group_size / 2;
        std::int64_t first = 0;
        for (std::uint64_t lane = 0; lane < half; ++lane) {
            first += static_cast<std::int64_t>(signed_code(plan, matrix, row, group, lane, bits)) *
                     column.x[begin + lane];
        }
        std::int64_t second = 0;
        for (std::uint64_t lane = half; lane < group_size; ++lane) {
            second += static_cast<std::int64_t>(signed_code(plan, matrix, row, group, lane, bits)) *
                      column.x[begin + lane];
        }
        return first + second;
    }
    for (std::uint64_t lane = 0; lane < group_size; ++lane) {
        sum += static_cast<std::int64_t>(signed_code(plan, matrix, row, group, lane, bits)) *
               column.x[begin + lane];
    }
    return sum;
}

// One output row of one stored matrix: the fixed ascending-group binary32 fold, one final BF16
// rounding. A non-finite activation column takes the canonical A16 NaN output.
std::uint16_t projection_row(const RowSplitMatrixPlan& plan, const std::byte* matrix,
                             std::uint64_t row, const A16Column& column, std::uint64_t group_size,
                             unsigned bits, const char* matrix_name,
                             ExpertAccumulation accumulation) {
    if (column.exponent == canon::kA16NonFinite) { return 0x7FC0U; }
    float accumulator = 0.0F;
    const std::uint64_t groups = logical_groups(plan, group_size);
    const bool tiled = accumulation == ExpertAccumulation::kTile128;
    const std::uint64_t groups_per_tile = std::max<std::uint64_t>(1, 128 / group_size);
    const std::uint64_t tile_count =
        tiled ? (groups + groups_per_tile - 1) / groups_per_tile : 1;
    for (std::uint64_t tile = 0; tile < tile_count; ++tile) {
        const std::uint64_t first = tiled ? tile * groups_per_tile : 0;
        const std::uint64_t last = tiled ? std::min(first + groups_per_tile, groups) : groups;
        for (std::uint64_t group = first; group < last; ++group) {
            const float scale = group_scale(plan, matrix, row, group, matrix_name);
            const std::int64_t sum =
                group_integer_sum(plan, matrix, row, group, group_size, bits, column, accumulation);
            accumulator =
                canon::add_rn(accumulator, group_contribution(sum, column.exponent, scale));
        }
    }
    return canon::f32_to_bf16_rn(accumulator);
}

std::uint16_t gate_mul(GateFunction gate, std::uint16_t gate_bf16, std::uint16_t up_bf16) {
    switch (gate) {
    case GateFunction::kSwiglu:
        return canon::gate_mul_bf16<GateFunction::kSwiglu>(gate_bf16, up_bf16);
    case GateFunction::kGegluTanh:
        return canon::gate_mul_bf16<GateFunction::kGegluTanh>(gate_bf16, up_bf16);
    case GateFunction::kGegluTanhTwoRound:
        return canon::gate_mul_bf16<GateFunction::kGegluTanhTwoRound>(gate_bf16, up_bf16);
    }
    fail("unknown gate function");
}

void require(bool condition, const char* message) {
    if (!condition) { fail(message); }
}

// The dense branch's BF16 linear: binary32 fma over ascending K, one BF16 rounding per element.
void dense_linear(const std::uint16_t* weight, const std::uint16_t* x, std::uint16_t* out,
                  std::uint64_t rows, std::uint64_t k) {
    for (std::uint64_t row = 0; row < rows; ++row) {
        float accumulator = 0.0F;
        const std::uint16_t* w = weight + row * k;
        for (std::uint64_t column = 0; column < k; ++column) {
            accumulator = canon::fma_rn(canon::bf16_to_f32(w[column]), canon::bf16_to_f32(x[column]),
                                        accumulator);
        }
        out[row] = canon::f32_to_bf16_rn(accumulator);
    }
}

float element_value(std::uint16_t word) { return canon::bf16_to_f32(word); }
float element_value(float value) { return value; }

// RMSNorm reduction shared by the BF16 and binary32 inputs: ss in binary32 ascending h, then
// binary32 division, sqrt and reciprocal; each normalized value is BF16.
template <class Value>
void rmsnorm_impl(std::span<const Value> x, std::span<const std::uint16_t> gain, float eps,
                  std::span<std::uint16_t> out) {
    float sum_squares = 0.0F;
    for (const Value value : x) {
        const float v = element_value(value);
        sum_squares = canon::fma_rn(v, v, sum_squares);
    }
    const float mean = canon::div_rn(sum_squares, static_cast<float>(x.size()));
    const float denominator = std::sqrt(canon::add_rn(mean, eps));
    const float inverse = canon::div_rn(1.0F, denominator);
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = canon::f32_to_bf16_rn(canon::mul_rn(
            canon::mul_rn(element_value(x[i]), inverse), canon::bf16_to_f32(gain[i])));
    }
}

float bf16_value(std::uint16_t word) { return canon::bf16_to_f32(word); }

} // namespace

A16Column encode_a16_column(std::span<const std::uint16_t> values) {
    A16Column column;
    column.exponent = canon::a16_column_exponent(values.data(), static_cast<int>(values.size()));
    column.x.assign(values.size(), 0);
    if (column.exponent != canon::kA16NonFinite) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            column.x[i] = canon::a16_value(values[i], column.exponent);
        }
    }
    return column;
}

void expert_forward(const Gemma4ExpertBankGeometry& geometry, std::span<const std::byte> bank,
                    std::uint64_t expert, std::span<const std::uint16_t> x,
                    std::span<std::uint16_t> y, GateFunction gate, ExpertTrace* trace,
                    ExpertAccumulation accumulation) {
    require(geometry.experts > 0 && geometry.hidden > 0 && geometry.intermediate > 0,
            "expert bank geometry has a zero dimension");
    require(geometry.group_size == 32 || geometry.group_size == 64 ||
                geometry.group_size == 128 || geometry.group_size == 256,
            "expert bank gate/up group is not 32, 64, 128 or 256");
    require(geometry.bits == 4 || geometry.bits == 5, "expert bank word size is neither 4 nor 5 bits");
    require(geometry.down_group_size == 32 || geometry.down_group_size == 64,
            "expert bank down group is neither 32 nor 64");
    require(geometry.down_bits == 4 || geometry.down_bits == 5,
            "expert bank down word size is neither 4 nor 5 bits");
    require(geometry.gate.n == geometry.intermediate && geometry.gate.k == geometry.hidden &&
                geometry.up.n == geometry.intermediate && geometry.up.k == geometry.hidden &&
                geometry.down.n == geometry.hidden && geometry.down.k == geometry.intermediate,
            "expert bank matrix dimensions do not match [E,H,I]");
    require(geometry.gate.k % geometry.group_size == 0 &&
                geometry.up.k % geometry.group_size == 0,
            "a gate/up logical K is not a whole number of groups");
    require(geometry.down.k % geometry.down_group_size == 0,
            "the down logical K is not a whole number of groups");
    require(geometry.down_offset() + geometry.down.payload_bytes <= geometry.record_bytes &&
                geometry.record_bytes <= geometry.record_stride,
            "expert bank record offsets are inconsistent");
    require(bank.size() == geometry.payload_bytes(), "bank byte count differs from the geometry");
    require(expert < geometry.experts, "expert index is outside the bank");
    require(x.size() == geometry.hidden && y.size() == geometry.hidden,
            "expert activation/output width differs from hidden");

    const std::byte* record = bank.data() + geometry.record_offset(expert);
    const std::byte* gate_matrix = record;
    const std::byte* up_matrix = record + geometry.gate.payload_bytes;
    const std::byte* down_matrix = record + geometry.down_offset();

    const A16Column input = encode_a16_column(x);
    const std::uint64_t intermediate = geometry.intermediate;
    std::vector<std::uint16_t> gate_values(intermediate);
    std::vector<std::uint16_t> up_values(intermediate);
    std::vector<std::uint16_t> middle(intermediate);
    for (std::uint64_t row = 0; row < intermediate; ++row) {
        gate_values[row] = projection_row(geometry.gate, gate_matrix, row, input,
                                          geometry.group_size, geometry.bits, "gate", accumulation);
        up_values[row] = projection_row(geometry.up, up_matrix, row, input, geometry.group_size,
                                        geometry.bits, "up", accumulation);
        middle[row] = gate_mul(gate, gate_values[row], up_values[row]);
    }

    const A16Column hidden = encode_a16_column(middle);
    for (std::uint64_t row = 0; row < geometry.hidden; ++row) {
        y[row] = projection_row(geometry.down, down_matrix, row, hidden, geometry.down_group_size,
                                geometry.down_bits, "down", accumulation);
    }

    if (trace != nullptr) {
        trace->gate = gate_values;
        trace->up = up_values;
        trace->middle = middle;
    }
}

void rmsnorm_bf16(std::span<const std::uint16_t> x, std::span<const std::uint16_t> gain, float eps,
                  std::span<std::uint16_t> out) {
    require(x.size() == gain.size() && x.size() == out.size() && !x.empty(),
            "rmsnorm_bf16 dimensions are inconsistent");
    rmsnorm_impl(x, gain, eps, out);
}

void rmsnorm_f32(std::span<const float> x, std::span<const std::uint16_t> gain, float eps,
                 std::span<std::uint16_t> out) {
    require(x.size() == gain.size() && x.size() == out.size() && !x.empty(),
            "rmsnorm_f32 dimensions are inconsistent");
    rmsnorm_impl(x, gain, eps, out);
}

RouterResult route_from_logits(std::span<const float> logits,
                               std::span<const std::uint16_t> per_expert_scale) {
    require(logits.size() >= kRouterTopK, "router needs at least eight experts");
    require(logits.size() == per_expert_scale.size(),
            "router logits and per-expert scales differ in length");
    for (const float logit : logits) {
        require(std::isfinite(logit), "router logit is not finite");
    }
    for (const std::uint16_t scale : per_expert_scale) {
        require(bf16_finite(scale), "router per-expert scale is not finite");
    }

    float maximum = -std::numeric_limits<float>::infinity();
    for (const float logit : logits) { maximum = std::max(maximum, logit); }

    std::vector<float> probabilities(logits.size());
    float total = 0.0F;
    for (std::size_t e = 0; e < logits.size(); ++e) {
        probabilities[e] = canon::exp_c(logits[e] - maximum);
        total = canon::add_rn(total, probabilities[e]);
    }
    require(std::isfinite(total) && total > 0.0F, "router softmax total is not positive finite");
    for (float& p : probabilities) { p = canon::div_rn(p, total); }

    // Stable top-8: scan ids ascending and keep the first maximum, so an exact tie goes to the
    // lower expert id.
    RouterResult result;
    result.logits.assign(logits.begin(), logits.end());
    std::vector<bool> used(logits.size(), false);
    for (std::size_t slot = 0; slot < kRouterTopK; ++slot) {
        std::size_t best = logits.size();
        float best_p = -std::numeric_limits<float>::infinity();
        for (std::size_t e = 0; e < logits.size(); ++e) {
            if (!used[e] && probabilities[e] > best_p) {
                best_p = probabilities[e];
                best = e;
            }
        }
        require(best < logits.size(), "router could not select eight distinct experts");
        used[best] = true;
        result.ids[slot] = static_cast<std::uint32_t>(best);
        result.softmax[slot] = best_p;
    }

    float selected = 0.0F;
    for (const float p : result.softmax) { selected = canon::add_rn(selected, p); }
    require(std::isfinite(selected) && selected > 0.0F, "router selected total is not positive finite");
    for (std::size_t slot = 0; slot < kRouterTopK; ++slot) {
        const float normalized = canon::div_rn(result.softmax[slot], selected);
        result.weights[slot] = canon::mul_rn(
            normalized, bf16_value(per_expert_scale[result.ids[slot]]));
        require(std::isfinite(result.weights[slot]),
                "router combine weight overflowed with finite inputs");
    }
    return result;
}

RouterResult router(const RouterWeights& weights, std::span<const std::uint16_t> residual,
                    float eps) {
    const std::size_t hidden = weights.scale.size();
    const std::size_t experts = weights.per_expert_scale.size();
    require(hidden > 0 && experts >= kRouterTopK, "router dimensions are empty or too small");
    require(weights.projection.size() == hidden * experts,
            "router projection size is not [experts, hidden]");
    require(residual.size() == hidden, "router residual width differs from hidden");
    require(std::isfinite(eps) && eps > 0.0F, "router eps is not positive finite");
    for (const std::uint16_t word : residual) {
        require(bf16_finite(word), "router residual is not finite");
    }
    for (const std::uint16_t word : weights.scale) {
        require(bf16_finite(word), "router scale is not finite");
    }
    for (const std::uint16_t word : weights.projection) {
        require(bf16_finite(word), "router projection is not finite");
    }

    float sum_squares = 0.0F;
    for (const std::uint16_t word : residual) {
        const float value = bf16_value(word);
        sum_squares = canon::fma_rn(value, value, sum_squares);
    }
    // Finite inputs can still overflow the binary32 sum of squares. This is a fail-closed
    // policy: a non-finite RMS intermediate is not routed as a uniform distribution.
    require(std::isfinite(sum_squares), "router RMS sum of squares is not finite");
    const float mean = canon::div_rn(sum_squares, static_cast<float>(hidden));
    const float denominator = std::sqrt(canon::add_rn(mean, eps));
    const float inverse = canon::div_rn(1.0F, denominator);
    require(std::isfinite(mean) && std::isfinite(denominator) && std::isfinite(inverse) &&
                inverse > 0.0F,
            "router RMS inverse is not positive finite");
    const float inverse_sqrt_hidden =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(hidden)));

    std::vector<float> query(hidden);
    for (std::size_t h = 0; h < hidden; ++h) {
        // The pinned HF Gemma4TextRouter produces BF16 tensors at the norm output and after each
        // of the two scale multiplies.
        const float normalized =
            bf16_value(canon::f32_to_bf16_rn(canon::mul_rn(bf16_value(residual[h]), inverse)));
        const float scaled = bf16_value(
            canon::f32_to_bf16_rn(canon::mul_rn(normalized, bf16_value(weights.scale[h]))));
        query[h] = bf16_value(
            canon::f32_to_bf16_rn(canon::mul_rn(scaled, inverse_sqrt_hidden)));
        require(std::isfinite(query[h]), "router normalized value overflowed with finite inputs");
    }

    std::vector<float> logits(experts);
    for (std::size_t e = 0; e < experts; ++e) {
        float accumulator = 0.0F;
        const std::uint16_t* row = weights.projection.data() + e * hidden;
        for (std::size_t h = 0; h < hidden; ++h) {
            accumulator = canon::fma_rn(bf16_value(row[h]), query[h], accumulator);
        }
        // The projection is a BF16 nn.Linear: its output tensor is BF16.
        logits[e] = bf16_value(canon::f32_to_bf16_rn(accumulator));
    }
    for (const float logit : logits) {
        require(std::isfinite(logit), "router logit is not finite");
    }
    RouterResult result = route_from_logits(logits, weights.per_expert_scale);
    result.query = std::move(query);
    return result;
}

void moe_block_forward(const MoeBlockWeights& weights, std::span<const std::uint16_t> residual,
                       std::span<std::uint16_t> out, BlockTrace* trace) {
    const std::uint64_t hidden = weights.geometry.hidden;
    require(hidden > 0 && weights.dense_intermediate > 0, "block has a zero width");
    require(weights.geometry.experts >= kRouterTopK, "block needs at least eight routed experts");
    require(residual.size() == hidden && out.size() == hidden,
            "block residual/output width differs from hidden");
    require(weights.dense_gate.size() == weights.dense_intermediate * hidden &&
                weights.dense_up.size() == weights.dense_intermediate * hidden &&
                weights.dense_down.size() == hidden * weights.dense_intermediate,
            "dense GeGLU matrix sizes are inconsistent");
    const auto norm_ok = [&](std::span<const std::uint16_t> norm) {
        return norm.size() == hidden;
    };
    require(norm_ok(weights.pre_ffn_norm) && norm_ok(weights.post_ffn_norm_1) &&
                norm_ok(weights.pre_ffn_norm_2) && norm_ok(weights.post_ffn_norm_2) &&
                norm_ok(weights.post_ffn_norm),
            "block norm sizes are inconsistent");
    require(weights.router_weights.scale.size() == hidden &&
                weights.router_weights.per_expert_scale.size() == weights.geometry.experts &&
                weights.router_weights.projection.size() == hidden * weights.geometry.experts,
            "block router sizes are inconsistent");
    require(weights.bank.size() == weights.geometry.payload_bytes(),
            "block bank byte count differs from the geometry");
    require(std::isfinite(weights.eps) && weights.eps > 0.0F,
            "block eps is not positive finite");
    require((weights.layer_scalar & 0x7F80U) != 0x7F80U,
            "block layer scalar is not finite");

    const std::size_t dense_intermediate = weights.dense_intermediate;
    std::vector<std::uint16_t> pre(hidden);
    std::vector<std::uint16_t> dense_out(hidden);
    std::vector<std::uint16_t> gate_values(dense_intermediate);
    std::vector<std::uint16_t> up_values(dense_intermediate);
    std::vector<std::uint16_t> dense_middle(dense_intermediate);

    rmsnorm_bf16(residual, weights.pre_ffn_norm, weights.eps, pre);
    dense_linear(weights.dense_gate.data(), pre.data(), gate_values.data(), dense_intermediate,
                 hidden);
    dense_linear(weights.dense_up.data(), pre.data(), up_values.data(), dense_intermediate, hidden);
    for (std::size_t i = 0; i < dense_intermediate; ++i) {
        dense_middle[i] = gate_mul(GateFunction::kGegluTanh, gate_values[i], up_values[i]);
    }
    dense_linear(weights.dense_down.data(), dense_middle.data(), dense_out.data(), hidden,
                 dense_intermediate);

    std::vector<std::uint16_t> h1(hidden);
    rmsnorm_bf16(dense_out, weights.post_ffn_norm_1, weights.eps, h1);

    // The experts consume a different norm than the dense branch, both of the raw residual.
    std::vector<std::uint16_t> expert_input(hidden);
    rmsnorm_bf16(residual, weights.pre_ffn_norm_2, weights.eps, expert_input);

    const RouterResult routed = router(weights.router_weights, residual, weights.eps);

    std::vector<std::vector<std::uint16_t>> expert_outputs(kRouterTopK);
    for (std::size_t slot = 0; slot < kRouterTopK; ++slot) {
        expert_outputs[slot].resize(hidden);
        expert_forward(weights.geometry, weights.bank, routed.ids[slot], expert_input,
                       expert_outputs[slot], weights.gate);
    }
    // The pinned HF expert loop index_add_s each expert's BF16 contribution into a BF16 tensor in
    // ascending expert-id order, so both the product and every add round to BF16.
    std::vector<std::uint16_t> moe_out(hidden, 0);
    std::vector<bool> used(kRouterTopK, false);
    for (std::size_t rank = 0; rank < kRouterTopK; ++rank) {
        std::size_t selected_slot = kRouterTopK;
        std::uint32_t selected_id = std::numeric_limits<std::uint32_t>::max();
        for (std::size_t slot = 0; slot < kRouterTopK; ++slot) {
            if (!used[slot] && routed.ids[slot] < selected_id) {
                selected_id = routed.ids[slot];
                selected_slot = slot;
            }
        }
        require(selected_slot < kRouterTopK, "combine could not order the selected experts");
        used[selected_slot] = true;
        for (std::uint64_t h = 0; h < hidden; ++h) {
            const float product =
                canon::mul_rn(routed.weights[selected_slot], bf16_value(expert_outputs[selected_slot][h]));
            require(std::isfinite(product), "routed combine product overflowed with finite inputs");
            const std::uint16_t term = canon::f32_to_bf16_rn(product);
            require((term & 0x7F80U) != 0x7F80U,
                    "routed combine product overflowed BF16 with finite inputs");
            const float sum = canon::add_rn(bf16_value(moe_out[h]), bf16_value(term));
            require(std::isfinite(sum), "routed combine overflowed with finite inputs");
            moe_out[h] = canon::f32_to_bf16_rn(sum);
            require((moe_out[h] & 0x7F80U) != 0x7F80U,
                    "routed combine overflowed BF16 with finite inputs");
        }
    }

    std::vector<std::uint16_t> h2(hidden);
    rmsnorm_bf16(moe_out, weights.post_ffn_norm_2, weights.eps, h2);

    // HF adds the two BF16 branch norms as BF16 tensors before the final norm.
    std::vector<float> mixed(hidden);
    for (std::uint64_t h = 0; h < hidden; ++h) {
        mixed[h] = bf16_value(
            canon::f32_to_bf16_rn(canon::add_rn(bf16_value(h1[h]), bf16_value(h2[h]))));
    }
    std::vector<std::uint16_t> final_norm(hidden);
    rmsnorm_f32(mixed, weights.post_ffn_norm, weights.eps, final_norm);
    for (std::uint64_t h = 0; h < hidden; ++h) {
        // HF rounds the residual + final-norm add to BF16 before the BF16 layer-scalar multiply.
        const std::uint16_t summed = canon::f32_to_bf16_rn(
            canon::add_rn(bf16_value(residual[h]), bf16_value(final_norm[h])));
        out[h] = canon::f32_to_bf16_rn(
            canon::mul_rn(bf16_value(summed), bf16_value(weights.layer_scalar)));
    }

    if (trace != nullptr) {
        trace->router = routed;
        trace->dense_gate = std::move(gate_values);
        trace->dense_up = std::move(up_values);
        trace->dense_middle = std::move(dense_middle);
        trace->dense_out = std::move(dense_out);
        trace->h1 = std::move(h1);
        trace->moe_out = std::move(moe_out);
        trace->h2 = std::move(h2);
        trace->mixed = std::move(mixed);
        trace->final_norm = std::move(final_norm);
        trace->expert_out = std::move(expert_outputs);
    }
}

} // namespace infernix::models::gemma4::reference
