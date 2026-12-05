#include "models/gemma4/execution/gpu_expert.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::gemma4::gpu {
namespace {

namespace gpuops = ops::gemma4_moe;

[[noreturn]] void reject(const std::string& detail) {
    throw std::invalid_argument("gemma4 gpu expert: " + detail);
}

bool same_plan_fields(const RowSplitMatrixPlan& a, const RowSplitMatrixPlan& b) noexcept {
    return a.n == b.n && a.k == b.k && a.padded_columns == b.padded_columns &&
           a.groups_per_row == b.groups_per_row &&
           a.base_bytes_per_group == b.base_bytes_per_group &&
           a.high_bytes_per_group == b.high_bytes_per_group && a.base_row_bytes == b.base_row_bytes &&
           a.high_row_bytes == b.high_row_bytes && a.scale_row_bytes == b.scale_row_bytes &&
           a.base_bytes == b.base_bytes && a.high_offset == b.high_offset &&
           a.high_bytes == b.high_bytes && a.scale_offset == b.scale_offset &&
           a.scale_bytes == b.scale_bytes && a.payload_bytes == b.payload_bytes;
}

gpuops::RowSplitMatrix describe(const RowSplitMatrixPlan& plan, std::uint64_t group_size,
                                std::uint64_t bits) {
    gpuops::RowSplitMatrix matrix;
    matrix.rows            = static_cast<std::int32_t>(plan.n);
    matrix.k               = static_cast<std::int32_t>(plan.k);
    matrix.padded_columns  = static_cast<std::int32_t>(plan.padded_columns);
    matrix.groups_per_row  = static_cast<std::int32_t>(plan.groups_per_row);
    matrix.base_row_bytes  = static_cast<std::int32_t>(plan.base_row_bytes);
    matrix.high_row_bytes  = static_cast<std::int32_t>(plan.high_row_bytes);
    matrix.scale_row_bytes = static_cast<std::int32_t>(plan.scale_row_bytes);
    matrix.group_size      = static_cast<std::int32_t>(group_size);
    matrix.bits            = static_cast<std::int32_t>(bits);
    return matrix;
}

// Attach one expert matrix's three plane pointers. The arithmetic is the registered plan's; the
// caller has already verified the bank bytes, so this only forms addresses.
void attach(gpuops::RowSplitMatrix& matrix, const RowSplitMatrixPlan& plan, const std::byte* base,
            std::uint64_t bits) {
    matrix.codes  = reinterpret_cast<const std::uint8_t*>(base);
    matrix.high   = bits == 5 ? reinterpret_cast<const std::uint8_t*>(base + plan.high_offset)
                              : nullptr;
    matrix.scales = reinterpret_cast<const std::uint8_t*>(base + plan.scale_offset);
}

gpuops::Expert describe_geometry(const Gemma4ExpertBankGeometry& geometry) {
    return gpuops::Expert{describe(geometry.gate, geometry.group_size, geometry.bits),
                          describe(geometry.up, geometry.group_size, geometry.bits),
                          describe(geometry.down, geometry.down_group_size, geometry.down_bits)};
}

void require_fit(const Gemma4ExpertBankGeometry& geometry) {
    constexpr std::uint64_t kMax = std::numeric_limits<std::int32_t>::max();
    if (geometry.hidden == 0 || geometry.intermediate == 0 || geometry.experts == 0 ||
        geometry.hidden > kMax || geometry.intermediate > kMax) {
        reject("the bank geometry has an empty or int32-inadmissible dimension");
    }
}

} // namespace

void Workspace::prepare(const Gemma4ExpertBankGeometry& geometry, bool with_trace) {
    require_fit(geometry);
    const gpuops::Expert described = describe_geometry(geometry);
    gpuops::require_geometry(described); // one-time plan/geometry validation

    hidden_       = geometry.hidden;
    intermediate_ = geometry.intermediate;
    trace_        = with_trace;
    geometry_     = geometry;

    x_encoded_       = DeviceBuffer(static_cast<std::size_t>(hidden_) * sizeof(std::int32_t));
    x_exponent_      = DeviceBuffer(sizeof(std::int32_t));
    middle_encoded_  = DeviceBuffer(static_cast<std::size_t>(intermediate_) * sizeof(std::int32_t));
    middle_exponent_ = DeviceBuffer(sizeof(std::int32_t));
    middle_          = DeviceBuffer(static_cast<std::size_t>(intermediate_) * sizeof(std::uint16_t));
    gate_values_     = DeviceBuffer(with_trace ? static_cast<std::size_t>(intermediate_) *
                                                     sizeof(std::uint16_t)
                                               : 0);
    up_values_       = DeviceBuffer(with_trace ? static_cast<std::size_t>(intermediate_) *
                                                     sizeof(std::uint16_t)
                                               : 0);

    device_.x_encoded = static_cast<std::int32_t*>(x_encoded_.p);
    device_.x_exponent = static_cast<std::int32_t*>(x_exponent_.p);
    device_.middle_encoded = static_cast<std::int32_t*>(middle_encoded_.p);
    device_.middle_exponent = static_cast<std::int32_t*>(middle_exponent_.p);
    device_.middle     = static_cast<std::uint16_t*>(middle_.p);
    device_.gate_values = with_trace ? static_cast<std::uint16_t*>(gate_values_.p) : nullptr;
    device_.up_values   = with_trace ? static_cast<std::uint16_t*>(up_values_.p) : nullptr;
}

bool Workspace::matches(const Gemma4ExpertBankGeometry& geometry) const noexcept {
    if (!prepared()) { return false; }
    return geometry.format == geometry_.format &&
           geometry.down_format == geometry_.down_format &&
           geometry.group_size == geometry_.group_size && geometry.bits == geometry_.bits &&
           geometry.down_group_size == geometry_.down_group_size &&
           geometry.down_bits == geometry_.down_bits && geometry.experts == geometry_.experts &&
           geometry.hidden == geometry_.hidden && geometry.intermediate == geometry_.intermediate &&
           geometry.record_bytes == geometry_.record_bytes &&
           geometry.record_stride == geometry_.record_stride &&
           same_plan_fields(geometry.gate, geometry_.gate) &&
           same_plan_fields(geometry.up, geometry_.up) &&
           same_plan_fields(geometry.down, geometry_.down);
}

void validate_expert_bank_geometry(const Gemma4ExpertBankGeometry& geometry) {
    require_fit(geometry);
    gpuops::require_geometry(describe_geometry(geometry));
}

gpuops::Expert device_expert(const Gemma4ExpertBankGeometry& geometry, const std::byte* device_bank,
                             std::uint64_t expert) {
    if (device_bank == nullptr) { reject("the device bank pointer is null"); }
    if (expert >= geometry.experts) { reject("expert index is outside the bank"); }
    gpuops::Expert described   = describe_geometry(geometry);
    const std::byte* record    = device_bank + geometry.record_offset(expert);
    attach(described.gate, geometry.gate, record, geometry.bits);
    attach(described.up, geometry.up, record + geometry.gate.payload_bytes, geometry.bits);
    attach(described.down, geometry.down, record + geometry.down_offset(), geometry.down_bits);
    return described;
}

void encode_activation(const Workspace& workspace, const std::uint16_t* x, cudaStream_t stream) {
    if (!workspace.prepared()) { reject("workspace is not prepared"); }
    if (x == nullptr) { reject("activation pointer is null"); }
    gpuops::encode_a16_launch(x, static_cast<std::int32_t>(workspace.hidden()),
                              workspace.device().x_encoded, workspace.device().x_exponent, stream);
}

void expert_forward(const Gemma4ExpertBankGeometry& geometry, const std::byte* device_bank,
                    std::uint64_t expert, const std::uint16_t* x, std::uint16_t* y,
                    const Workspace& workspace, ops::canon::GateFunction gate, cudaStream_t stream,
                    gpuops::Traversal traversal) {
    if (!workspace.matches(geometry)) {
        reject("workspace was prepared for a different bank geometry");
    }
    if (x == nullptr || y == nullptr) { reject("activation or output pointer is null"); }
    gpuops::expert_forward_launch(device_expert(geometry, device_bank, expert), x, y,
                                  workspace.device(), gate, traversal, stream);
}

void expert_forward_encoded(const Gemma4ExpertBankGeometry& geometry,
                            const std::byte* device_bank, std::uint64_t expert, std::uint16_t* y,
                            const Workspace& workspace, ops::canon::GateFunction gate,
                            cudaStream_t stream, gpuops::Traversal traversal) {
    if (!workspace.matches(geometry)) {
        reject("workspace was prepared for a different bank geometry");
    }
    if (y == nullptr) { reject("output pointer is null"); }
    gpuops::expert_forward_encoded_launch(device_expert(geometry, device_bank, expert), y,
                                          workspace.device(), gate, traversal, stream);
}

void moe_experts_forward(const Gemma4ExpertBankGeometry& geometry, const std::byte* device_bank,
                         std::span<const std::uint32_t> expert_ids, const std::uint16_t* x,
                         std::uint16_t* expert_outputs, const float* weights,
                         std::uint16_t* moe_out, const Workspace& workspace,
                         ops::canon::GateFunction gate, cudaStream_t stream,
                         gpuops::Traversal traversal) {
    if (!workspace.matches(geometry)) {
        reject("workspace was prepared for a different bank geometry");
    }
    if (device_bank == nullptr || x == nullptr || expert_outputs == nullptr ||
        weights == nullptr || moe_out == nullptr) {
        reject("a selected-expert pipeline argument is a null device pointer");
    }
    if (expert_ids.empty()) { reject("the selected-expert set is empty"); }
    for (const std::uint32_t expert : expert_ids) {
        if (expert >= geometry.experts) { reject("a selected expert is outside the bank"); }
    }
    gpuops::encode_a16_launch(x, static_cast<std::int32_t>(workspace.hidden()),
                              workspace.device().x_encoded, workspace.device().x_exponent, stream);
    const std::uint64_t hidden = workspace.hidden();
    for (std::size_t slot = 0; slot < expert_ids.size(); ++slot) {
        gpuops::expert_forward_encoded_launch(
            device_expert(geometry, device_bank, expert_ids[slot]),
            expert_outputs + slot * hidden, workspace.device(), gate, traversal, stream);
    }
    gpuops::combine_launch(expert_outputs, hidden, weights,
                           static_cast<std::int32_t>(expert_ids.size()), moe_out,
                           static_cast<std::int32_t>(hidden), stream);
}

} // namespace infernix::models::gemma4::gpu
