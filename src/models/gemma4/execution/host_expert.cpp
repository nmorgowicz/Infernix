#include "models/gemma4/execution/host_expert.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::gemma4::host {
namespace {

namespace canon = ops::canon;

// A16Planes<G>::kA16KTile: the limb plane's 64-element K tile (one g64 group, two g32 groups).
constexpr std::uint64_t kKTileElements = 64;
constexpr std::uint64_t kRowSplitKAlignment = 128;

[[noreturn]] void reject(const std::string& detail) {
    throw std::invalid_argument("gemma4 host expert: " + detail);
}

[[nodiscard]] std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

[[nodiscard]] std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, const std::string& matrix,
                                        const char* field) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        reject(matrix + ": " + field + " overflows a 64-bit byte count");
    }
    return a * b;
}

// The planes are little-endian (every RowSplit payload in this tree).
[[nodiscard]] std::uint16_t load_u16_le(const std::byte* data) {
    std::uint16_t word = 0;
    std::memcpy(&word, data, sizeof word);
    return word;
}

// Exact binary16 -> binary32 widening. The bank stores only finite nonnegative scales in logical
// groups; the NaN/Inf branches exist so a corrupt bank is detected, not propagated.
[[nodiscard]] float widen_fp16(std::uint16_t word) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(word) & 0x8000U) << 16;
    const std::uint32_t exponent = (static_cast<std::uint32_t>(word) >> 10) & 0x1FU;
    std::uint32_t mantissa = static_cast<std::uint32_t>(word) & 0x3FFU;
    if (exponent == 0) {
        if (mantissa == 0) { return canon::f32_from_bits(sign); }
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

// The stored scale of one logical group, widened exactly and validated. A corrupt logical group
// fails closed here, before it can contribute.
[[nodiscard]] float group_scale(const RowSplitMatrixPlan& plan, const std::byte* matrix,
                                std::uint64_t row, std::uint64_t group,
                                const std::string& matrix_name) {
    if (plan.scale_offset + row * plan.scale_row_bytes + (group + 1) * 2 > plan.payload_bytes) {
        reject(matrix_name + ": scale word lies outside the matrix payload");
    }
    const float scale =
        widen_fp16(load_u16_le(matrix + plan.scale_offset + row * plan.scale_row_bytes + group * 2));
    if (!std::isfinite(scale) || scale < 0.0F) {
        reject(matrix_name + ": a logical group scale is not finite and nonnegative");
    }
    return scale;
}

// row_split_k128_v1 nibble pairing: byte j low nibble = lane 2j, high nibble = lane 2j+1; Q5's
// high bit of lane l is bit l%8 of high byte l/8.
[[nodiscard]] int signed_code(const RowSplitMatrixPlan& plan, const std::byte* matrix,
                              std::uint64_t row, std::uint64_t group, std::uint64_t lane,
                              unsigned bits) {
    const std::byte* base = matrix + row * plan.base_row_bytes + group * plan.base_bytes_per_group;
    const std::uint8_t byte = static_cast<std::uint8_t>(base[lane / 2]);
    unsigned code = (lane & 1U) != 0 ? (byte >> 4) : (byte & 0x0FU);
    if (bits == 5) {
        const std::byte* high = matrix + plan.high_offset + row * plan.high_row_bytes +
                                group * plan.high_bytes_per_group;
        const std::uint8_t high_byte = static_cast<std::uint8_t>(high[lane / 8]);
        code |= ((high_byte >> (lane % 8)) & 1U) << 4;
        return (code & 0x10U) != 0 ? static_cast<int>(code) - 32 : static_cast<int>(code);
    }
    return (code & 0x08U) != 0 ? static_cast<int>(code) - 16 : static_cast<int>(code);
}

// c_g = fl32(P_g) * 2^(emax - 147) * scale_g: the power-of-two factor in two exact steps, then one
// binary32 rounding by the group's stored scale.
[[nodiscard]] float group_contribution(std::int64_t sum, int emax, float scale) {
    const int exponent = emax - 147;
    const int high = exponent / 2;
    const int low = exponent - high;
    const float step_high = canon::f32_from_bits(static_cast<std::uint32_t>(high + 127) << 23);
    const float step_low = canon::f32_from_bits(static_cast<std::uint32_t>(low + 127) << 23);
    return canon::mul_rn(
        canon::mul_rn(canon::mul_rn(canon::i64_to_f32_rn(sum), step_high), step_low), scale);
}

// The canonical A16 encoding of one BF16 activation column, written into caller-owned storage.
// A non-finite column zeroes the integers (the callers then emit canonical NaNs instead of reading
// them), so the workspace never exposes stale values from a previous call.
void encode_into(std::span<const std::uint16_t> values, std::span<std::int32_t> encoded,
                 int& exponent) {
    if (values.size() != encoded.size()) { reject("encoded column width differs from the activation"); }
    exponent = canon::a16_column_exponent(values.data(), static_cast<int>(values.size()));
    if (exponent == canon::kA16NonFinite) {
        std::fill(encoded.begin(), encoded.end(), 0);
        return;
    }
    for (std::size_t i = 0; i < values.size(); ++i) {
        encoded[i] = canon::a16_value(values[i], exponent);
    }
}

// One stored row through the K64 limb tiles: every tile covers 64 logical elements (one g64 group
// or two g32 groups), and the groups are folded in ascending order in binary32 with one BF16
// rounding at the end. A non-finite column yields the canonical A16 NaNs.
[[nodiscard]] std::uint16_t projection_row(const RowSplitMatrixPlan& plan, const std::byte* matrix,
                                           std::uint64_t row, const std::int32_t* x,
                                           int exponent, std::uint64_t group_size, unsigned bits,
                                           const std::string& matrix_name) {
    if (exponent == canon::kA16NonFinite) { return 0x7FC0U; }
    const std::uint64_t groups = plan.k / group_size;
    const std::uint64_t groups_per_tile = kKTileElements / group_size;
    float accumulator = 0.0F;
    for (std::uint64_t tile = 0; tile * groups_per_tile < groups; ++tile) {
        const std::uint64_t first = tile * groups_per_tile;
        const std::uint64_t last = std::min(first + groups_per_tile, groups);
        for (std::uint64_t group = first; group < last; ++group) {
            const std::uint64_t begin = group * group_size;
            std::int64_t sum = 0;
            for (std::uint64_t lane = 0; lane < group_size; ++lane) {
                sum += static_cast<std::int64_t>(signed_code(plan, matrix, row, group, lane, bits)) *
                       x[begin + lane];
            }
            const float scale = group_scale(plan, matrix, row, group, matrix_name);
            accumulator =
                canon::add_rn(accumulator, group_contribution(sum, exponent, scale));
        }
    }
    return canon::f32_to_bf16_rn(accumulator);
}

[[nodiscard]] std::uint16_t gate_mul(canon::GateFunction gate, std::uint16_t gate_bf16,
                                     std::uint16_t up_bf16) {
    switch (gate) {
    case canon::GateFunction::kSwiglu:
        return canon::gate_mul_bf16<canon::GateFunction::kSwiglu>(gate_bf16, up_bf16);
    case canon::GateFunction::kGegluTanh:
        return canon::gate_mul_bf16<canon::GateFunction::kGegluTanh>(gate_bf16, up_bf16);
    case canon::GateFunction::kGegluTanhTwoRound:
        return canon::gate_mul_bf16<canon::GateFunction::kGegluTanhTwoRound>(gate_bf16, up_bf16);
    }
    reject("unknown gate function");
}

[[nodiscard]] bool same_plan(const RowSplitMatrixPlan& a, const RowSplitMatrixPlan& b) {
    return a.n == b.n && a.k == b.k && a.padded_columns == b.padded_columns &&
           a.groups_per_row == b.groups_per_row &&
           a.base_bytes_per_group == b.base_bytes_per_group &&
           a.high_bytes_per_group == b.high_bytes_per_group && a.base_row_bytes == b.base_row_bytes &&
           a.high_row_bytes == b.high_row_bytes && a.scale_row_bytes == b.scale_row_bytes &&
           a.base_bytes == b.base_bytes && a.high_offset == b.high_offset &&
           a.high_bytes == b.high_bytes && a.scale_offset == b.scale_offset &&
           a.scale_bytes == b.scale_bytes && a.payload_bytes == b.payload_bytes;
}

// The payload's three planes must be exactly where the plan puts them. Cheap enough for every call;
// the plan arithmetic itself is validated once by Workspace::prepare.
void require_pointers(const artifact::Gemma4MatrixBinding& matrix, const std::string& name) {
    if (matrix.payload.size() != matrix.plan.payload_bytes) {
        reject(name + ": payload byte count differs from the plan");
    }
    const std::byte* base = matrix.payload.data();
    if (matrix.codes != base) { reject(name + ": codes does not start the payload"); }
    if (matrix.bits == 5) {
        if (matrix.high != base + matrix.plan.high_offset) {
            reject(name + ": Q5 high plane is not at the plan's high offset");
        }
    } else if (matrix.high != nullptr) {
        reject(name + ": a Q4 matrix carries a high-plane pointer");
    }
    if (matrix.scales != base + matrix.plan.scale_offset) {
        reject(name + ": scales is not at the plan's scale offset");
    }
}

void require_plan(const artifact::Gemma4MatrixBinding& matrix, const std::string& name) {
    const auto& plan = matrix.plan;
    if (plan.n == 0 || plan.k == 0) { reject(name + ": zero matrix dimension"); }
    if (matrix.group_size != 32 && matrix.group_size != 64) {
        reject(name + ": group size is neither 32 nor 64");
    }
    if (matrix.bits != 4 && matrix.bits != 5) {
        reject(name + ": code width is neither 4 nor 5 bits");
    }
    if (plan.k % matrix.group_size != 0) {
        reject(name + ": logical K is not a whole number of stored groups");
    }
    if (plan.k % kKTileElements != 0) {
        reject(name + ": logical K is not a whole number of K64 limb tiles");
    }
    if (plan.padded_columns != align_up(plan.k, kRowSplitKAlignment)) {
        reject(name + ": padded columns are not K aligned to 128");
    }
    if (plan.groups_per_row != plan.padded_columns / matrix.group_size) {
        reject(name + ": group count disagrees with the padded columns");
    }
    // The base plane always stores four bits per weight; Q5 adds a separate one-bit high plane.
    const std::uint64_t code_bytes = matrix.group_size * 4 / 8;
    const std::uint64_t high_bytes = matrix.bits == 5 ? matrix.group_size / 8 : 0;
    if (plan.base_bytes_per_group != code_bytes) {
        reject(name + ": code bytes per group disagree with group size and width");
    }
    if (plan.high_bytes_per_group != high_bytes) {
        reject(name + ": high-plane bytes per group disagree with the format");
    }
    if (plan.base_row_bytes != checked_mul(plan.groups_per_row, code_bytes, name, "base row bytes")) {
        reject(name + ": base row bytes disagree with the group plane");
    }
    if (plan.high_row_bytes != checked_mul(plan.groups_per_row, high_bytes, name, "high row bytes")) {
        reject(name + ": high row bytes disagree with the Q5 plane");
    }
    if (plan.scale_row_bytes != checked_mul(plan.groups_per_row, 2, name, "scale row bytes")) {
        reject(name + ": scale row bytes disagree with the group count");
    }
    if (plan.base_bytes != checked_mul(plan.n, plan.base_row_bytes, name, "base bytes")) {
        reject(name + ": base plane bytes disagree with the row count");
    }
    if (plan.high_offset != align_up(plan.base_bytes, 256)) {
        reject(name + ": high-plane offset is not the aligned base plane");
    }
    if (plan.high_bytes != checked_mul(plan.n, plan.high_row_bytes, name, "high bytes")) {
        reject(name + ": high plane bytes disagree with the row count");
    }
    if (plan.scale_offset != plan.high_offset + align_up(plan.high_bytes, 256)) {
        reject(name + ": scale-plane offset is not the aligned high plane");
    }
    if (plan.scale_bytes != checked_mul(plan.n, plan.scale_row_bytes, name, "scale bytes")) {
        reject(name + ": scale plane bytes disagree with the row count");
    }
    if (plan.payload_bytes != plan.scale_offset + plan.scale_bytes) {
        reject(name + ": payload bytes are not the three planes");
    }
    require_pointers(matrix, name);
}

} // namespace

void require_binding(const artifact::Gemma4ExpertBinding& binding) {
    require_plan(binding.gate, "gate");
    require_plan(binding.up, "up");
    require_plan(binding.down, "down");
    if (binding.gate.group_size != binding.up.group_size ||
        binding.gate.group_size != binding.down.group_size ||
        binding.gate.bits != binding.up.bits || binding.gate.bits != binding.down.bits) {
        reject("the three matrices disagree on group size or code width");
    }
    if (binding.gate.plan.n != binding.up.plan.n) {
        reject("gate and up intermediate rows differ");
    }
    if (binding.gate.plan.k != binding.up.plan.k) {
        reject("gate and up hidden widths differ");
    }
    if (binding.down.plan.n != binding.gate.plan.k) {
        reject("down row count differs from the hidden width");
    }
    if (binding.down.plan.k != binding.gate.plan.n) {
        reject("down logical K differs from the intermediate width");
    }
    if (binding.gate.plan.n != binding.down.plan.k) {
        reject("gate/up rows and down K disagree");
    }
}

void Workspace::prepare(const artifact::Gemma4ExpertBinding& binding, bool with_trace) {
    require_binding(binding);
    hidden_       = binding.gate.plan.k;
    intermediate_ = binding.gate.plan.n;
    group_size_   = binding.gate.group_size;
    bits_         = binding.gate.bits;
    gate_plan_    = binding.gate.plan;
    up_plan_      = binding.up.plan;
    down_plan_    = binding.down.plan;
    trace_        = with_trace;
    x_exponent_   = canon::kA16NonFinite;
    encoded_      = false;

    x_encoded_.resize(static_cast<std::size_t>(hidden_));
    middle_encoded_.resize(static_cast<std::size_t>(intermediate_));
    middle_.resize(static_cast<std::size_t>(intermediate_));
    gate_values_.resize(with_trace ? static_cast<std::size_t>(intermediate_) : 0);
    up_values_.resize(with_trace ? static_cast<std::size_t>(intermediate_) : 0);
}

bool Workspace::matches(const artifact::Gemma4ExpertBinding& binding) const noexcept {
    if (!prepared()) { return false; }
    return binding.gate.plan.k == hidden_ && binding.gate.plan.n == intermediate_ &&
           binding.gate.group_size == group_size_ && binding.gate.bits == bits_ &&
           binding.up.group_size == group_size_ && binding.down.group_size == group_size_ &&
           binding.up.bits == bits_ && binding.down.bits == bits_ &&
           same_plan(binding.gate.plan, gate_plan_) && same_plan(binding.up.plan, up_plan_) &&
           same_plan(binding.down.plan, down_plan_);
}

void encode_activation(std::span<const std::uint16_t> x, Workspace& workspace) {
    if (!workspace.prepared()) { reject("workspace is not prepared"); }
    if (x.size() != workspace.hidden_) {
        reject("activation width differs from the bound hidden width");
    }
    encode_into(x, workspace.x_encoded_, workspace.x_exponent_);
    workspace.encoded_ = true;
}

void expert_forward_encoded(const artifact::Gemma4ExpertBinding& binding, canon::GateFunction gate,
                            std::span<std::uint16_t> y, Workspace& workspace, ExpertTrace* trace) {
    if (!workspace.prepared()) { reject("workspace is not prepared"); }
    if (!workspace.matches(binding)) {
        reject("workspace was prepared for a different binding geometry");
    }
    if (trace != nullptr && !workspace.trace_) {
        reject("workspace was prepared without trace support");
    }
    if (y.size() != workspace.hidden_) {
        reject("output width differs from the bound hidden width");
    }
    if (!workspace.encoded_) { reject("workspace has no encoded activation"); }
    require_pointers(binding.gate, "gate");
    require_pointers(binding.up, "up");
    require_pointers(binding.down, "down");
    const int exponent = workspace.x_exponent_;
    for (std::uint64_t row = 0; row < workspace.intermediate_; ++row) {
        const std::uint16_t gate_value =
            projection_row(binding.gate.plan, binding.gate.codes, row, workspace.x_encoded_.data(),
                           exponent, binding.gate.group_size, binding.gate.bits, "gate");
        const std::uint16_t up_value =
            projection_row(binding.up.plan, binding.up.codes, row, workspace.x_encoded_.data(),
                           exponent, binding.up.group_size, binding.up.bits, "up");
        workspace.middle_[static_cast<std::size_t>(row)] = gate_mul(gate, gate_value, up_value);
        if (trace != nullptr) {
            workspace.gate_values_[static_cast<std::size_t>(row)] = gate_value;
            workspace.up_values_[static_cast<std::size_t>(row)] = up_value;
        }
    }

    int middle_exponent = canon::kA16NonFinite;
    encode_into(workspace.middle_, workspace.middle_encoded_, middle_exponent);
    for (std::uint64_t row = 0; row < workspace.hidden_; ++row) {
        y[static_cast<std::size_t>(row)] = projection_row(
            binding.down.plan, binding.down.codes, row, workspace.middle_encoded_.data(),
            middle_exponent, binding.down.group_size, binding.down.bits, "down");
    }

    if (trace != nullptr) {
        *trace = ExpertTrace{std::span<const std::uint16_t>(workspace.gate_values_),
                             std::span<const std::uint16_t>(workspace.up_values_),
                             std::span<const std::uint16_t>(workspace.middle_)};
    }
}

void expert_forward(const artifact::Gemma4ExpertBinding& binding, canon::GateFunction gate,
                    std::span<const std::uint16_t> x, std::span<std::uint16_t> y,
                    Workspace& workspace, ExpertTrace* trace) {
    encode_activation(x, workspace);
    expert_forward_encoded(binding, gate, y, workspace, trace);
}

} // namespace infernix::models::gemma4::host
