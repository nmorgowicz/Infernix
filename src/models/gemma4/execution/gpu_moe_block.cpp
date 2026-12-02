#include "models/gemma4/execution/gpu_moe_block.h"

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/geglu.h"
#include "infernix/ops/linear.h"
#include "models/gemma4/execution/gpu_expert.h"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::gemma4::gpu {
namespace {

namespace gpuops = ops::gemma4_moe;

[[noreturn]] void reject(const std::string& detail) {
    throw std::invalid_argument("gemma4 moe block: " + detail);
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

std::size_t bytes_of(std::uint64_t count, std::uint64_t element) {
    const std::uint64_t limit = std::numeric_limits<std::size_t>::max();
    if (count != 0 && element > limit / count) { reject("a workspace size overflows size_t"); }
    return static_cast<std::size_t>(count * element);
}

// One dense projection through the registered production BF16 Linear problem. The workspace views
// are contiguous [rows][columns] (row fastest), which is the linear op's [N,T] column layout.
void registered_dense(const std::uint16_t* weights, const std::uint16_t* x, std::uint16_t* out,
                      std::int32_t rows, std::int32_t k, std::int32_t columns,
                      cudaStream_t stream) {
    Weight weight;
    weight.qtype  = QType::BF16;
    weight.layout = QuantLayout::Contiguous;
    weight.qdata  = weights;
    weight.n      = rows;
    weight.k      = k;
    Tensor x_tensor(const_cast<std::uint16_t*>(x), DType::BF16, {k, columns});
    Tensor out_tensor(out, DType::BF16, {rows, columns});
    ops::linear(x_tensor, weight, out_tensor, stream);
}

// The registered GeGLU op in the caller's evaluation form. The production 26B boundary is
// canonical one-round (`kCanonical`); the HF two-round diagnostic selects `kHfTwoRound`, the same
// boundary the routed experts evaluate under `kGegluTanhTwoRound`. `kTanh` is not a 26B gate.
void registered_geglu(const std::uint16_t* gate, const std::uint16_t* up, std::uint16_t* out,
                      std::int32_t rows, std::int32_t columns, ops::canon::GateFunction gate_function,
                      cudaStream_t stream) {
    ops::GegluVariant variant = ops::GegluVariant::kCanonical;
    switch (gate_function) {
    case ops::canon::GateFunction::kGegluTanh: break;
    case ops::canon::GateFunction::kGegluTanhTwoRound: variant = ops::GegluVariant::kHfTwoRound; break;
    default: reject("the dense block's gate function is not GeGLU");
    }
    Tensor gate_tensor(const_cast<std::uint16_t*>(gate), DType::BF16, {rows, columns});
    Tensor up_tensor(const_cast<std::uint16_t*>(up), DType::BF16, {rows, columns});
    Tensor out_tensor(out, DType::BF16, {rows, columns});
    ops::geglu(gate_tensor, up_tensor, out_tensor, stream, nullptr, nullptr, variant);
}

} // namespace

void BlockWorkspace::Region::allocate(std::size_t payload_bytes) {
    if (payload_bytes == 0) { reject("a block workspace region is empty"); }
    storage_      = DeviceBuffer(payload_bytes + 2 * kGuard);
    payload_bytes_ = payload_bytes;
    storage_.fill(0xA5);
}

void* BlockWorkspace::Region::payload() noexcept {
    return static_cast<std::uint8_t*>(storage_.p) + kGuard;
}

const void* BlockWorkspace::Region::payload() const noexcept {
    return static_cast<const std::uint8_t*>(storage_.p) + kGuard;
}

bool BlockWorkspace::Region::guards_intact() const {
    if (storage_.p == nullptr) { return true; }
    std::array<std::uint8_t, kGuard> bytes{};
    storage_.copy_to_host(bytes.data(), kGuard, 0);
    for (const std::uint8_t value : bytes) {
        if (value != 0xA5) { return false; }
    }
    storage_.copy_to_host(bytes.data(), kGuard, kGuard + payload_bytes_);
    for (const std::uint8_t value : bytes) {
        if (value != 0xA5) { return false; }
    }
    return true;
}

std::uint64_t BlockWorkspace::workspace_bytes(const Gemma4ExpertBankGeometry& geometry,
                                              std::uint64_t dense_intermediate,
                                              std::int32_t columns) {
    if (columns <= 0 || dense_intermediate == 0) { reject("the block plan has an empty extent"); }
    validate_expert_bank_geometry(geometry);
    const std::uint64_t c = static_cast<std::uint64_t>(columns);
    const std::uint64_t slots = gpuops::kRouterTopK;
    const std::uint64_t hidden_columns = c * geometry.hidden;
    const std::uint64_t intermediate_columns = c * slots * geometry.intermediate;
    const std::uint64_t dense_columns = c * dense_intermediate;
    const std::uint64_t payload =
        2 * hidden_columns + 2 * hidden_columns + 2 * dense_columns + 2 * dense_columns +
        2 * dense_columns + 2 * hidden_columns + 2 * hidden_columns + 2 * hidden_columns +
        2 * hidden_columns + 4 * hidden_columns + 2 * hidden_columns + 4 * hidden_columns +
        4 * c * geometry.experts + 4 * c * slots + 4 * c * slots + 4 * c + 4 * hidden_columns +
        4 * c + 4 * intermediate_columns + 4 * c * slots + 2 * intermediate_columns +
        2 * hidden_columns * slots;
    constexpr std::uint64_t kRegions = 22;
    return payload + 2 * 256 * kRegions;
}

void BlockWorkspace::prepare(const Gemma4ExpertBankGeometry& geometry,
                             std::uint64_t dense_intermediate, std::int32_t columns) {
    if (columns <= 0) { reject("the block column count is not positive"); }
    if (dense_intermediate == 0) { reject("the dense intermediate width is zero"); }
    validate_expert_bank_geometry(geometry);

    geometry_           = geometry;
    hidden_             = geometry.hidden;
    intermediate_       = geometry.intermediate;
    dense_intermediate_ = dense_intermediate;
    columns_            = columns;
    slots_              = gpuops::kRouterTopK;

    const std::uint64_t c = static_cast<std::uint64_t>(columns);
    const std::uint64_t slots = static_cast<std::uint64_t>(slots_);
    const std::uint64_t hidden_columns = c * hidden_;
    const std::uint64_t intermediate_columns = c * slots * intermediate_;
    const std::uint64_t dense_columns = c * dense_intermediate_;

    pre_norm_.allocate(bytes_of(hidden_columns, 2));
    expert_input_.allocate(bytes_of(hidden_columns, 2));
    dense_gate_values_.allocate(bytes_of(dense_columns, 2));
    dense_up_values_.allocate(bytes_of(dense_columns, 2));
    dense_middle_.allocate(bytes_of(dense_columns, 2));
    dense_out_.allocate(bytes_of(hidden_columns, 2));
    h1_.allocate(bytes_of(hidden_columns, 2));
    moe_out_.allocate(bytes_of(hidden_columns, 2));
    h2_.allocate(bytes_of(hidden_columns, 2));
    mixed_.allocate(bytes_of(hidden_columns, 4));
    final_norm_.allocate(bytes_of(hidden_columns, 2));
    router_normalized_.allocate(bytes_of(hidden_columns, 4));
    router_logits_.allocate(bytes_of(c * geometry.experts, 4));
    router_ids_.allocate(bytes_of(c * slots, 4));
    router_weights_.allocate(bytes_of(c * slots, 4));
    router_error_.allocate(bytes_of(c, 4));
    x_encoded_.allocate(bytes_of(hidden_columns, 4));
    x_exponent_.allocate(bytes_of(c, 4));
    middle_encoded_.allocate(bytes_of(intermediate_columns, 4));
    middle_exponent_.allocate(bytes_of(c * slots, 4));
    middle_.allocate(bytes_of(intermediate_columns, 2));
    expert_outputs_.allocate(bytes_of(hidden_columns * slots, 2));

    router_scratch_.normalized = f32(router_normalized_);
    router_scratch_.logits     = f32(router_logits_);
    router_scratch_.ids        = u32(router_ids_);
    router_scratch_.weights    = f32(router_weights_);
    router_scratch_.error      = i32(router_error_);

    dispatch_scratch_.x_encoded       = i32(x_encoded_);
    dispatch_scratch_.x_exponent      = i32(x_exponent_);
    dispatch_scratch_.middle_encoded  = i32(middle_encoded_);
    dispatch_scratch_.middle_exponent = i32(middle_exponent_);
    dispatch_scratch_.middle          = bf16(middle_);
    dispatch_scratch_.expert_outputs  = bf16(expert_outputs_);

    prepared_ = true;
}

bool BlockWorkspace::matches(const Gemma4ExpertBankGeometry& geometry,
                             std::uint64_t dense_intermediate,
                             std::int32_t columns) const noexcept {
    if (!prepared_) { return false; }
    return columns == columns_ && dense_intermediate == dense_intermediate_ &&
           geometry.format == geometry_.format && geometry.group_size == geometry_.group_size &&
           geometry.bits == geometry_.bits && geometry.experts == geometry_.experts &&
           geometry.hidden == geometry_.hidden && geometry.intermediate == geometry_.intermediate &&
           geometry.record_bytes == geometry_.record_bytes &&
           geometry.record_stride == geometry_.record_stride &&
           same_plan_fields(geometry.gate, geometry_.gate) &&
           same_plan_fields(geometry.up, geometry_.up) &&
           same_plan_fields(geometry.down, geometry_.down);
}

bool BlockWorkspace::guards_intact() const {
    const Region* regions[] = {
        &pre_norm_,          &expert_input_,     &dense_gate_values_, &dense_up_values_,
        &dense_middle_,      &dense_out_,        &h1_,                &moe_out_,
        &h2_,                &mixed_,            &final_norm_,        &router_normalized_,
        &router_logits_,     &router_ids_,       &router_weights_,    &router_error_,
        &x_encoded_,         &x_exponent_,       &middle_encoded_,    &middle_exponent_,
        &middle_,            &expert_outputs_,
    };
    for (const Region* region : regions) {
        if (!region->guards_intact()) { return false; }
    }
    return true;
}

void moe_block_forward(const Gemma4ExpertBankGeometry& geometry, const std::byte* device_bank,
                       const BlockWeights& weights, const std::uint16_t* residual,
                       std::uint16_t* out, BlockWorkspace& workspace,
                       ops::canon::GateFunction expert_gate, cudaStream_t stream,
                       gpuops::Traversal traversal, DenseRoute dense_route, std::int32_t columns) {
    if (device_bank == nullptr || residual == nullptr || out == nullptr) {
        reject("the block received a null device pointer");
    }
    if (!workspace.prepared()) { reject("the block workspace is not prepared"); }
    if (!workspace.matches(geometry, weights.dense_intermediate, workspace.columns())) {
        reject("the block workspace was prepared for a different geometry or dense width");
    }
    if (weights.dense_gate == nullptr || weights.dense_up == nullptr ||
        weights.dense_down == nullptr || weights.pre_ffn_norm == nullptr ||
        weights.post_ffn_norm_1 == nullptr || weights.pre_ffn_norm_2 == nullptr ||
        weights.post_ffn_norm_2 == nullptr || weights.post_ffn_norm == nullptr) {
        reject("a block norm or dense weight pointer is null");
    }
    if (weights.router.projection == nullptr || weights.router.scale == nullptr ||
        weights.router.per_expert_scale == nullptr) {
        reject("a router weight pointer is null");
    }
    if (weights.router.hidden != static_cast<std::int32_t>(geometry.hidden) ||
        weights.router.experts != static_cast<std::int32_t>(geometry.experts)) {
        reject("the router dimensions disagree with the expert bank geometry");
    }
    if (!(weights.eps > 0.0F) || !std::isfinite(weights.eps)) {
        reject("the block eps is not positive finite");
    }
    if ((weights.layer_scalar & 0x7F80U) == 0x7F80U) {
        reject("the block layer scalar is not finite");
    }

    if (columns == 0) { columns = workspace.columns(); }
    if (columns <= 0 || columns > workspace.columns()) {
        reject("the active column count exceeds the prepared block workspace");
    }
    const std::int32_t slots   = workspace.slots_;
    const std::int32_t hidden  = static_cast<std::int32_t>(geometry.hidden);
    const std::int32_t dense_intermediate = static_cast<std::int32_t>(weights.dense_intermediate);

    gpuops::router_launch(weights.router, residual, columns, weights.eps,
                          workspace.router_scratch_, stream);

    // Dense GeGLU branch from its own pre-FFN norm.
    gpuops::rmsnorm_bf16_launch(residual, weights.pre_ffn_norm, weights.eps,
                                workspace.pre_norm_view(), hidden, columns, stream);
    if (dense_route == DenseRoute::kRegistered) {
        registered_dense(weights.dense_gate, workspace.pre_norm_view(),
                         workspace.dense_gate_values_view(), dense_intermediate, hidden, columns,
                         stream);
        registered_dense(weights.dense_up, workspace.pre_norm_view(),
                         workspace.dense_up_values_view(), dense_intermediate, hidden, columns,
                         stream);
        registered_geglu(workspace.dense_gate_values_view(), workspace.dense_up_values_view(),
                         workspace.dense_middle_view(), dense_intermediate, columns, expert_gate,
                         stream);
        registered_dense(weights.dense_down, workspace.dense_middle_view(),
                         workspace.dense_out_view(), hidden, dense_intermediate, columns, stream);
    } else {
        // Exact-serial diagnostic arm: one thread per output, ascending-K fold. Selected only by
        // the reference tests; never a production route.
        gpuops::dense_launch(weights.dense_gate, workspace.pre_norm_view(),
                             workspace.dense_gate_values_view(), dense_intermediate, hidden, columns,
                             stream);
        gpuops::dense_launch(weights.dense_up, workspace.pre_norm_view(),
                             workspace.dense_up_values_view(), dense_intermediate, hidden, columns,
                             stream);
        gpuops::geglu_canon_launch(
            workspace.dense_gate_values_view(), workspace.dense_up_values_view(),
            workspace.dense_middle_view(),
            static_cast<std::int32_t>(static_cast<std::int64_t>(columns) * dense_intermediate),
            expert_gate, stream);
        gpuops::dense_launch(weights.dense_down, workspace.dense_middle_view(),
                             workspace.dense_out_view(), hidden, dense_intermediate, columns,
                             stream);
    }
    gpuops::rmsnorm_bf16_launch(workspace.dense_out_view(), weights.post_ffn_norm_1, weights.eps,
                                workspace.h1_view(), hidden, columns, stream);

    // The experts consume a DIFFERENT norm of the same raw residual.
    gpuops::rmsnorm_bf16_launch(residual, weights.pre_ffn_norm_2, weights.eps,
                                workspace.expert_input_view(), hidden, columns, stream);

    const gpuops::Expert expert0 = device_expert(geometry, device_bank, 0);
    gpuops::dispatch_launch(expert0, geometry.record_stride,
                            static_cast<std::uint32_t>(geometry.experts),
                            workspace.router_scratch_.ids, workspace.router_scratch_.error,
                            workspace.expert_input_view(), columns, slots,
                            workspace.dispatch_scratch_, expert_gate, traversal, stream);

    gpuops::combine_bf16_launch(workspace.dispatch_scratch_.expert_outputs, geometry.hidden,
                                workspace.router_scratch_.weights,
                                workspace.router_scratch_.ids, slots, columns,
                                workspace.router_scratch_.error, workspace.moe_out_view(), hidden,
                                stream);
    gpuops::rmsnorm_bf16_launch(workspace.moe_out_view(), weights.post_ffn_norm_2, weights.eps,
                                workspace.h2_view(), hidden, columns, stream);
    gpuops::mix_launch(workspace.h1_view(), workspace.h2_view(), workspace.mixed_view(), hidden,
                       columns, stream);
    gpuops::rmsnorm_f32_launch(workspace.mixed_view(), weights.post_ffn_norm, weights.eps,
                               workspace.final_norm_view(), hidden, columns, stream);
    gpuops::final_scale_launch(residual, workspace.final_norm_view(), weights.layer_scalar, out,
                               hidden, columns, stream);
}

} // namespace infernix::models::gemma4::gpu
