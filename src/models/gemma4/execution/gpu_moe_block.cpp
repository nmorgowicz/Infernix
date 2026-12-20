#include "models/gemma4/execution/gpu_moe_block.h"

#include "core/device.h"
#include "core/graph_timing.h"
#include "core/phase_timing.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/gemma4/execution/host_expert.h"
#include "infernix/ops/geglu.h"
#include "infernix/ops/linear.h"
#include "models/gemma4/execution/gpu_expert.h"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::gemma4::gpu {
namespace {

namespace gpuops = ops::gemma4_moe;

// The early norm fork is a narrow decode/verify schedule: plain decode (1 column) and MTP round
// graphs (draft_tokens + 1, at most 8). Captured prefill chunk graphs keep the retained order,
// whose dense branch already overlaps the experts and whose router is long; no node is added there.
constexpr std::int32_t kEarlyNormOverlapMaxColumns = 8;

[[noreturn]] void reject(const std::string& detail) {
    throw std::invalid_argument("gemma4 moe block: " + detail);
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

OverlapStreams::~OverlapStreams() { destroy(); }

OverlapStreams::OverlapStreams(OverlapStreams&& other) noexcept
    : branch_(other.branch_), fork_(other.fork_), norm_ready_(other.norm_ready_),
      join_(other.join_) {
    other.branch_     = nullptr;
    other.fork_       = nullptr;
    other.norm_ready_ = nullptr;
    other.join_       = nullptr;
}

OverlapStreams& OverlapStreams::operator=(OverlapStreams&& other) noexcept {
    if (this == &other) { return *this; }
    destroy();
    branch_     = other.branch_;
    fork_       = other.fork_;
    norm_ready_ = other.norm_ready_;
    join_       = other.join_;
    other.branch_     = nullptr;
    other.fork_       = nullptr;
    other.norm_ready_ = nullptr;
    other.join_       = nullptr;
    return *this;
}

void OverlapStreams::destroy() noexcept {
    if (branch_ != nullptr) { (void)cudaStreamDestroy(branch_); branch_ = nullptr; }
    if (fork_ != nullptr) { (void)cudaEventDestroy(fork_); fork_ = nullptr; }
    if (norm_ready_ != nullptr) { (void)cudaEventDestroy(norm_ready_); norm_ready_ = nullptr; }
    if (join_ != nullptr) { (void)cudaEventDestroy(join_); join_ = nullptr; }
}

void OverlapStreams::prepare() {
    if (branch_ != nullptr) { return; }
    cudaStream_t branch = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&branch, cudaStreamNonBlocking));
    cudaEvent_t fork = nullptr, norm_ready = nullptr, join = nullptr;
    cudaError_t status = cudaEventCreateWithFlags(&fork, cudaEventDisableTiming);
    if (status == cudaSuccess) {
        status = cudaEventCreateWithFlags(&norm_ready, cudaEventDisableTiming);
    }
    if (status == cudaSuccess) {
        status = cudaEventCreateWithFlags(&join, cudaEventDisableTiming);
    }
    if (status != cudaSuccess) {
        (void)cudaStreamDestroy(branch);
        if (fork != nullptr) { (void)cudaEventDestroy(fork); }
        if (norm_ready != nullptr) { (void)cudaEventDestroy(norm_ready); }
        if (join != nullptr) { (void)cudaEventDestroy(join); }
        CUDA_CHECK(status);
    }
    branch_     = branch;
    fork_       = fork;
    norm_ready_ = norm_ready;
    join_       = join;
}

HostTransferWorkspace::~HostTransferWorkspace() {
    if (event_ != nullptr) { (void)cudaEventDestroy(event_); }
}

HostTransferWorkspace::HostTransferWorkspace(HostTransferWorkspace&& other) noexcept
    : prepared_(other.prepared_), columns_(other.columns_), slots_(other.slots_), hidden_(other.hidden_),
      input_(std::move(other.input_)), ids_(std::move(other.ids_)), weights_(std::move(other.weights_)),
      errors_(std::move(other.errors_)), outputs_(std::move(other.outputs_)), event_(other.event_),
      stats_(other.stats_) {
    other.event_ = nullptr;
}

HostTransferWorkspace& HostTransferWorkspace::operator=(HostTransferWorkspace&& other) noexcept {
    if (this == &other) { return *this; }
    if (event_ != nullptr) { (void)cudaEventDestroy(event_); }
    prepared_ = other.prepared_;
    columns_  = other.columns_;
    slots_    = other.slots_;
    hidden_   = other.hidden_;
    input_    = std::move(other.input_);
    ids_      = std::move(other.ids_);
    weights_  = std::move(other.weights_);
    errors_   = std::move(other.errors_);
    outputs_  = std::move(other.outputs_);
    event_    = other.event_;
    stats_    = other.stats_;
    other.event_ = nullptr;
    return *this;
}

void HostTransferWorkspace::prepare(std::int32_t columns, std::uint64_t hidden, std::int32_t slots) {
    if (columns <= 0 || hidden == 0 || slots <= 0) { reject("the host transfer extents are empty"); }
    const std::uint64_t c = static_cast<std::uint64_t>(columns);
    const std::uint64_t s = static_cast<std::uint64_t>(slots);
    if (c * hidden > std::numeric_limits<std::size_t>::max() ||
        c * s * hidden > std::numeric_limits<std::size_t>::max()) {
        reject("a host transfer size overflows size_t");
    }
    input_   = std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(c * hidden * 2));
    ids_     = std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(c * s * 4));
    weights_ = std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(c * s * 4));
    errors_  = std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(c * 4));
    outputs_ = std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(c * s * hidden * 2));
    if (event_ == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
    }
    columns_ = columns;
    slots_   = slots;
    hidden_  = hidden;
    prepared_ = true;
    stats_ = {};
}

bool HostTransferWorkspace::matches(std::int32_t columns, std::uint64_t hidden,
                                    std::int32_t slots) const noexcept {
    // Prepared for the widest column count; a decode or short prompt call is narrower and reuses
    // the same bounded pinned buffers.
    return prepared_ && columns > 0 && columns <= columns_ && hidden == hidden_ && slots == slots_;
}

std::uint16_t* HostTransferWorkspace::input() noexcept {
    return static_cast<std::uint16_t*>(input_->data());
}
std::uint32_t* HostTransferWorkspace::ids() noexcept {
    return static_cast<std::uint32_t*>(ids_->data());
}
float* HostTransferWorkspace::weights() noexcept {
    return static_cast<float*>(weights_->data());
}
std::int32_t* HostTransferWorkspace::errors() noexcept {
    return static_cast<std::int32_t*>(errors_->data());
}
std::uint16_t* HostTransferWorkspace::outputs() noexcept {
    return static_cast<std::uint16_t*>(outputs_->data());
}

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
        2 * hidden_columns * slots + 4 * (geometry.experts + 1) + 4 * c * slots;
    constexpr std::uint64_t kRegions = 24;
    return payload + 2 * 256 * kRegions;
}

void BlockWorkspace::prepare(const Gemma4ExpertBankGeometry& geometry,
                             std::uint64_t dense_intermediate, std::int32_t columns,
                             std::uint32_t host_experts, bool offload) {
    if (columns <= 0) { reject("the block column count is not positive"); }
    if (dense_intermediate == 0) { reject("the dense intermediate width is zero"); }
    if (offload && host_experts != 0) {
        reject("the dynamic frame tier and the static host prefix are mutually exclusive");
    }
    if (host_experts >= geometry.experts) { reject("the host expert count is not a proper prefix of the bank"); }
    validate_expert_bank_geometry(geometry);

    geometry_           = geometry;
    hidden_             = geometry.hidden;
    intermediate_       = geometry.intermediate;
    dense_intermediate_ = dense_intermediate;
    columns_            = columns;
    slots_              = gpuops::kRouterTopK;
    host_experts_       = host_experts;
    offload_            = offload;
    if (host_experts != 0 || offload) { host_transfer_.prepare(columns, geometry.hidden, slots_); }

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
    group_offsets_.allocate(bytes_of(geometry.experts + 1, 4));
    group_pairs_.allocate(bytes_of(c * slots, 4));
    group_chunks_.allocate(bytes_of(geometry.experts + 1, 4));
    group_work_.allocate(bytes_of(1, 4));

    router_scratch_.normalized = f32(router_normalized_);
    router_scratch_.logits     = f32(router_logits_);
    router_scratch_.ids        = u32(router_ids_);
    router_scratch_.weights    = f32(router_weights_);
    router_scratch_.error      = i32(router_error_);

    dispatch_scratch_.x_encoded       = i32(x_encoded_);
    dispatch_scratch_.x_exponent      = i32(x_exponent_);
    // The decode gate/up limb planes alias the int32 x_encoded region (same 4 bytes per element); the
    // wide routes use that region as A16/A8 codes, never in the same call.
    dispatch_scratch_.x_limbs         = reinterpret_cast<std::uint8_t*>(i32(x_encoded_));
    dispatch_scratch_.middle_encoded  = i32(middle_encoded_);
    // The decode down limb planes alias the int32 middle encoding (same 4 bytes per element); the
    // stock down route uses the int32 region in the same call, so only one layout is live at a time.
    dispatch_scratch_.middle_limbs    = reinterpret_cast<std::uint8_t*>(i32(middle_encoded_));
    dispatch_scratch_.middle_exponent = i32(middle_exponent_);
    dispatch_scratch_.middle          = bf16(middle_);
    dispatch_scratch_.expert_outputs  = bf16(expert_outputs_);
    // The INT8 activation planes alias the 4x-larger A16 encode regions: codes first, then one
    // A8Meta per 32 K values (the coarsest group either route can ask for). Total 1.25x the region.
    auto* x_region = reinterpret_cast<std::uint8_t*>(i32(x_encoded_));
    dispatch_scratch_.x_a8_codes = reinterpret_cast<std::int8_t*>(x_region);
    dispatch_scratch_.x_a8_meta  = reinterpret_cast<gpuops::A8Meta*>(
        x_region + static_cast<std::size_t>(c) * hidden_);
    auto* middle_region = reinterpret_cast<std::uint8_t*>(i32(middle_encoded_));
    dispatch_scratch_.middle_a8_codes = reinterpret_cast<std::int8_t*>(middle_region);
    dispatch_scratch_.middle_a8_meta  = reinterpret_cast<gpuops::A8Meta*>(
        middle_region + static_cast<std::size_t>(c * slots) * intermediate_);

    group_scratch_.offsets = i32(group_offsets_);
    group_scratch_.pairs   = i32(group_pairs_);
    group_scratch_.chunks  = i32(group_chunks_);
    group_scratch_.work    = i32(group_work_);

    // The captured resident overlap's stream/events: created here, before any capture or forward,
    // and owned by this workspace for its whole life (a captured graph's fork/join nodes reference
    // them). Idempotent; a workspace that is never re-prepared keeps one set.
    overlap_.prepare();
    prepared_ = true;
}

bool BlockWorkspace::matches(const Gemma4ExpertBankGeometry& geometry,
                             std::uint64_t dense_intermediate,
                             std::int32_t columns, std::uint32_t host_experts,
                             bool offload) const noexcept {
    if (!prepared_) { return false; }
    // The scratch regions are sized by the bank's dimensions (hidden, intermediate, experts) and
    // the column count, not by a role format or record stride: one prepared workspace serves every
    // layer of a per-layer-format artifact. The block forwards its own geometry to the kernels.
    return columns == columns_ && dense_intermediate == dense_intermediate_ &&
           host_experts == host_experts_ && offload == offload_ &&
           (!(host_experts_ != 0 || offload_) || host_transfer_.matches(columns, geometry.hidden, slots_)) &&
           geometry.experts == geometry_.experts && geometry.hidden == geometry_.hidden &&
           geometry.intermediate == geometry_.intermediate;
}

bool BlockWorkspace::guards_intact() const {
    const Region* regions[] = {
        &pre_norm_,          &expert_input_,     &dense_gate_values_, &dense_up_values_,
        &dense_middle_,      &dense_out_,        &h1_,                &moe_out_,
        &h2_,                &mixed_,            &final_norm_,        &router_normalized_,
        &router_logits_,     &router_ids_,       &router_weights_,    &router_error_,
        &x_encoded_,         &x_exponent_,       &middle_encoded_,    &middle_exponent_,
        &middle_,            &expert_outputs_,   &group_offsets_,     &group_pairs_,
        &group_chunks_,      &group_work_,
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
                       gpuops::Traversal traversal, DenseRoute dense_route, std::int32_t columns,
                       const OffloadPlan* offload) {
    if (residual == nullptr || out == nullptr) {
        reject("the block received a null device pointer");
    }
    if (offload == nullptr && device_bank == nullptr) {
        reject("the resident route received a null device bank");
    }
    if (!workspace.prepared()) { reject("the block workspace is not prepared"); }
    if (!workspace.matches(geometry, weights.dense_intermediate, workspace.columns(),
                           workspace.host_experts(), offload != nullptr)) {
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
    const bool host_tier = weights.host != nullptr && weights.host->experts != 0;
    const bool offload_tier = offload != nullptr;
    HostTransferWorkspace* transfer = nullptr;
    if (host_tier && offload_tier) {
        reject("the static host prefix and the dynamic frame tier are mutually exclusive");
    }
    if (offload_tier) {
        const OffloadPlan& plan = *offload;
        if (!workspace.offload() || workspace.host_experts() != 0) {
            reject("the dynamic frame tier needs a workspace prepared for offload");
        }
        if (plan.experts != geometry.experts || plan.bindings == nullptr ||
            plan.workspace == nullptr || plan.frame_table == nullptr ||
            plan.host_frame_table == nullptr || plan.frame_base == nullptr ||
            plan.route_log == nullptr || plan.frame_count == 0 ||
            plan.frame_pitch < geometry.record_stride ||
            plan.route_stride < static_cast<std::uint64_t>(columns) * slots) {
            reject("the dynamic frame plan is incomplete or disagrees with the geometry");
        }
        for (std::uint32_t expert = 0; expert < plan.experts; ++expert) {
            const std::int32_t frame = plan.host_frame_table[expert];
            if (frame >= 0 && static_cast<std::uint32_t>(frame) >= plan.frame_count) {
                reject("a dynamic frame table entry is outside the frame run");
            }
        }
        transfer = workspace.host_transfer();
        if (transfer == nullptr || !transfer->matches(columns, geometry.hidden, slots)) {
            reject("the host transfer workspace does not cover this call's columns");
        }
    } else if (host_tier) {
        if (workspace.host_experts() != weights.host->experts) {
            reject("the host expert plan disagrees with the prepared workspace");
        }
        if (weights.host->experts >= geometry.experts || weights.host->bindings == nullptr ||
            weights.host->workspace == nullptr) {
            reject("the host expert plan is incomplete");
        }
        transfer = workspace.host_transfer();
        if (transfer == nullptr || !transfer->matches(columns, geometry.hidden, slots)) {
            reject("the host transfer workspace does not cover this call's columns");
        }
    } else if (workspace.host_experts() != 0 || workspace.offload()) {
        reject("the workspace was prepared for a host/frame tier but the block has no plan");
    }

    core::phase_enter(core::Phase::kMoeDense, stream);

    // The captured resident overlap: the dense branch runs on the workspace's branch stream beside
    // this stream's router, routed experts, combine and h2 norm. Scope: the registered dense route
    // only (the serial diagnostic arm keeps its one-stream order), the plain resident tier only, and
    // only while this stream is actively capturing a CUDA graph. Captured prefill chunk graphs
    // (512/1,024/2,048 columns and the wider prompt cells) take the retained branch order below; an
    // eager call keeps the one-stream serial order, because its fork/readiness/join would be host
    // event records and waits on every block. The capture query reads the actual stream state, not a
    // model-level graph flag.
    //
    // Narrow decode/verify graphs take the early fork: the fork is recorded before the router, the
    // branch's first kernel is the experts' input norm (which reads the same raw residual as the
    // router and the dense pre-norm), the branch records norm_ready immediately after it, and the
    // caller waits that event only before the expert dispatch. The router/selection and the experts
    // therefore never wait for the dense pre-norm or the dense branch. The branch then runs the
    // dense pre-norm and dense path; the join (after the branch's dense post-norm, before the tail
    // mix) orders the mix behind it. Wide captured prefill graphs keep the retained order: fork
    // after the router and dense pre-norm, dense path on the branch, expert input norm on the
    // caller stream; norm_ready is unused there. Every buffer the branch touches (pre_norm, gate/up
    // values, middle, dense_out, h1) is written and read only by the branch; the expert side touches
    // none of them, and the registered linear's TMA descriptors are staged per stream (captured
    // copies are immutable), so the two streams share no mutable scratch.
    //
    // The graph-timing marks stay on the caller's stream, in their original phase order: under
    // overlap the dense pre-norm and expert-input-norm marks are adjacent marker nodes there rather
    // than kernel durations (those kernels run on the branch), so their phase intervals are never
    // read as kernel times; the caller-stream expert marks still measure the experts' own spans.
    const bool overlap_scope = dense_route == DenseRoute::kRegistered && !host_tier &&
                               !offload_tier;
    bool overlap = false;
    if (overlap_scope) {
        // The overlap is recorded only into an active capture: every fork/readiness/join becomes a
        // graph node and replay pays nothing for the host-side ordering. Eager execution would pay
        // the event records and waits on every block, so it keeps the one-stream serial order.
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        overlap = capture == cudaStreamCaptureStatusActive;
    }
    const bool early_norm_overlap = overlap && columns <= kEarlyNormOverlapMaxColumns;
    cudaStream_t branch = stream;
    if (overlap) { branch = workspace.overlap_.branch(); }
    if (early_norm_overlap) {
        CUDA_CHECK(cudaEventRecord(workspace.overlap_.fork(), stream));
        CUDA_CHECK(cudaStreamWaitEvent(branch, workspace.overlap_.fork(), 0));
        // The experts' input norm runs first on the branch; its readiness is the only thing the
        // caller's expert dispatch waits for. The dense pre-norm follows on the branch and is not
        // part of that readiness.
        gpuops::rmsnorm_bf16_launch(residual, weights.pre_ffn_norm_2, weights.eps,
                                    workspace.expert_input_view(), hidden, columns, branch);
        CUDA_CHECK(cudaEventRecord(workspace.overlap_.norm_ready(), branch));
    }

    gpuops::router_launch(weights.router, residual, columns, weights.eps,
                          workspace.router_scratch_, stream);

    // Dense GeGLU branch from its own pre-FFN norm.
    core::graph_timing_mark_custom(core::GraphPhase::kDensePreNorm, true, stream);
    gpuops::rmsnorm_bf16_launch(residual, weights.pre_ffn_norm, weights.eps,
                                workspace.pre_norm_view(), hidden, columns,
                                early_norm_overlap ? branch : stream);
    core::graph_timing_mark_custom(core::GraphPhase::kDensePreNorm, false, stream);
    if (overlap && !early_norm_overlap) {
        // Retained wide order: the branch starts after the router and the dense pre-norm.
        CUDA_CHECK(cudaEventRecord(workspace.overlap_.fork(), stream));
        CUDA_CHECK(cudaStreamWaitEvent(branch, workspace.overlap_.fork(), 0));
    }
    if (dense_route == DenseRoute::kRegistered) {
        // The branch's own stream: `branch` is the caller's stream unless the captured overlap moved
        // it. The graph-timing marks stay on the caller's stream (the probe's captured stream).
        core::graph_timing_mark_custom(core::GraphPhase::kDenseGateUp, true, stream);
        registered_dense(weights.dense_gate, workspace.pre_norm_view(),
                         workspace.dense_gate_values_view(), dense_intermediate, hidden, columns,
                         branch);
        registered_dense(weights.dense_up, workspace.pre_norm_view(),
                         workspace.dense_up_values_view(), dense_intermediate, hidden, columns,
                         branch);
        core::graph_timing_mark_custom(core::GraphPhase::kDenseGateUp, false, stream);
        core::graph_timing_mark_custom(core::GraphPhase::kDenseActivation, true, stream);
        registered_geglu(workspace.dense_gate_values_view(), workspace.dense_up_values_view(),
                         workspace.dense_middle_view(), dense_intermediate, columns, expert_gate,
                         branch);
        core::graph_timing_mark_custom(core::GraphPhase::kDenseActivation, false, stream);
        core::graph_timing_mark_custom(core::GraphPhase::kDenseDown, true, stream);
        registered_dense(weights.dense_down, workspace.dense_middle_view(),
                         workspace.dense_out_view(), hidden, dense_intermediate, columns, branch);
        core::graph_timing_mark_custom(core::GraphPhase::kDenseDown, false, stream);
    } else {
        // Exact-serial diagnostic arm: one thread per output, ascending-K fold. Selected only by
        // the reference tests; never a production route.
        core::graph_timing_mark_custom(core::GraphPhase::kDenseGateUp, true, stream);
        gpuops::dense_launch(weights.dense_gate, workspace.pre_norm_view(),
                             workspace.dense_gate_values_view(), dense_intermediate, hidden, columns,
                             stream);
        gpuops::dense_launch(weights.dense_up, workspace.pre_norm_view(),
                             workspace.dense_up_values_view(), dense_intermediate, hidden, columns,
                             stream);
        core::graph_timing_mark_custom(core::GraphPhase::kDenseGateUp, false, stream);
        core::graph_timing_mark_custom(core::GraphPhase::kDenseActivation, true, stream);
        gpuops::geglu_canon_launch(
            workspace.dense_gate_values_view(), workspace.dense_up_values_view(),
            workspace.dense_middle_view(),
            static_cast<std::int32_t>(static_cast<std::int64_t>(columns) * dense_intermediate),
            expert_gate, stream);
        core::graph_timing_mark_custom(core::GraphPhase::kDenseActivation, false, stream);
        core::graph_timing_mark_custom(core::GraphPhase::kDenseDown, true, stream);
        gpuops::dense_launch(weights.dense_down, workspace.dense_middle_view(),
                             workspace.dense_out_view(), hidden, dense_intermediate, columns,
                             stream);
        core::graph_timing_mark_custom(core::GraphPhase::kDenseDown, false, stream);
    }
    // The dense post-norm reads dense_out and writes h1, both branch-only buffers; it runs on the
    // branch (the caller's stream when not overlapping) so the expert work runs beside it.
    core::graph_timing_mark_custom(core::GraphPhase::kDensePostNorm, true, stream);
    gpuops::rmsnorm_bf16_launch(workspace.dense_out_view(), weights.post_ffn_norm_1, weights.eps,
                                workspace.h1_view(), hidden, columns, branch);
    core::graph_timing_mark_custom(core::GraphPhase::kDensePostNorm, false, stream);

    // The experts consume a DIFFERENT norm of the same raw residual. Under the narrow early fork it
    // already ran first on the branch (before the dense pre-norm); here the caller only waits for
    // its readiness, so the experts start as soon as the router/selection and that norm are
    // complete, without waiting for the dense branch. Wide captured calls keep the retained order:
    // the norm runs here on the caller stream. The marks stay on the caller's stream in phase order
    // and are adjacent marker nodes under the early fork, not kernel durations.
    core::graph_timing_mark_custom(core::GraphPhase::kExpertInputNorm, true, stream);
    if (!early_norm_overlap) {
        gpuops::rmsnorm_bf16_launch(residual, weights.pre_ffn_norm_2, weights.eps,
                                    workspace.expert_input_view(), hidden, columns, stream);
    }
    core::graph_timing_mark_custom(core::GraphPhase::kExpertInputNorm, false, stream);
    if (early_norm_overlap) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, workspace.overlap_.norm_ready(), 0));
    }
    core::phase_tick(core::Phase::kMoeDense, stream);
    core::phase_enter(core::Phase::kMoeExperts, stream);

    if (!host_tier && !offload_tier) {
        const gpuops::Expert expert0 = device_expert(geometry, device_bank, 0);
        if (columns >= kGroupedDispatchMinColumns &&
            geometry.experts <= gpuops::kGroupedDispatchMaxExperts) {
            if (weights.expert_prefill != gpuops::ExpertPrefill::A16 &&
                gpuops::expert_a8_supported(expert0, weights.expert_prefill)) {
                gpuops::dispatch_grouped_a8_launch(
                    expert0, geometry.record_stride, static_cast<std::uint32_t>(geometry.experts),
                    workspace.router_scratch_.ids, workspace.router_scratch_.error,
                    workspace.expert_input_view(), columns, slots, workspace.dispatch_scratch_,
                    workspace.group_scratch_, expert_gate, weights.expert_prefill, stream,
                    nullptr, nullptr, weights.expert_kernel_wide);
            } else {
                gpuops::dispatch_grouped_launch(
                    expert0, geometry.record_stride, static_cast<std::uint32_t>(geometry.experts),
                    workspace.router_scratch_.ids, workspace.router_scratch_.error,
                    workspace.expert_input_view(), columns, slots, workspace.dispatch_scratch_,
                    workspace.group_scratch_, expert_gate, traversal, stream);
            }
        } else {
            gpuops::dispatch_launch(expert0, geometry.record_stride,
                                    static_cast<std::uint32_t>(geometry.experts),
                                    workspace.router_scratch_.ids,
                                    workspace.router_scratch_.error,
                                    workspace.expert_input_view(), columns, slots,
                                    workspace.dispatch_scratch_, expert_gate, traversal, stream, 0,
                                    nullptr, nullptr, weights.expert_decode_mma);
        }
    } else if (offload_tier) {
        const OffloadPlan& plan = *offload;
        auto& stats = transfer->mutable_stats();
        ++stats.calls;
        if (plan.bank != nullptr) {
            // Device-only prefill turn: the frames hold the resident set, the layer bank holds the
            // rest, and this call waits for the slab's copies instead of handing anything to the
            // CPU. Both arenas are read by the resident route's own kernels, so the outputs are the
            // resident route's bits.
            if (plan.bank->pitch(plan.layer) != plan.frame_pitch) {
                reject("the prefill layer bank's pitch disagrees with the frame pitch");
            }
            plan.bank->acquire(plan.layer, stream);
            const gpuops::Expert expert0 = device_expert(
                geometry, reinterpret_cast<const std::byte*>(plan.frame_base), 0);
            const gpuops::Expert bank0 = device_expert(
                geometry, reinterpret_cast<const std::byte*>(plan.bank->slab(plan.layer)), 0);
            const gpuops::StreamedBank bank{&bank0, plan.bank->slots(plan.layer)};
            if (columns >= kGroupedDispatchMinColumns &&
                geometry.experts <= gpuops::kGroupedDispatchMaxExperts) {
                if (weights.expert_prefill != gpuops::ExpertPrefill::A16 &&
                    gpuops::expert_a8_supported(expert0, weights.expert_prefill)) {
                    gpuops::dispatch_grouped_a8_launch(
                        expert0, plan.frame_pitch, plan.experts,
                        workspace.router_scratch_.ids, workspace.router_scratch_.error,
                        workspace.expert_input_view(), columns, slots, workspace.dispatch_scratch_,
                        workspace.group_scratch_, expert_gate, weights.expert_prefill, stream,
                        plan.frame_table, &bank, weights.expert_kernel_wide);
                } else {
                    gpuops::dispatch_grouped_launch(
                        expert0, plan.frame_pitch, plan.experts,
                        workspace.router_scratch_.ids, workspace.router_scratch_.error,
                        workspace.expert_input_view(), columns, slots, workspace.dispatch_scratch_,
                        workspace.group_scratch_, expert_gate, traversal, stream, plan.frame_table,
                        &bank);
                }
            } else {
                gpuops::dispatch_launch(
                    expert0, plan.frame_pitch, plan.experts,
                    workspace.router_scratch_.ids, workspace.router_scratch_.error,
                    workspace.expert_input_view(), columns, slots, workspace.dispatch_scratch_,
                    expert_gate, traversal, stream, 0, plan.frame_table, &bank,
                    weights.expert_decode_mma);
            }
            plan.bank->release(plan.layer, stream);
            ++stats.prefill_calls;
            if (plan.layer < stats.layers.size()) { ++stats.layers[plan.layer].calls; }
        } else if (plan.assist != nullptr && columns < kGroupedDispatchMinColumns) {
            // Narrow (decode/verification) call: download the router data, then let the assist split
            // the host misses between its CPU team and the staged device records. It enqueues the
            // copies and the device dispatch before the host work, so the three sides overlap.
            const std::size_t input_bytes =
                static_cast<std::size_t>(columns) * static_cast<std::size_t>(hidden) * sizeof(std::uint16_t);
            const std::size_t slots_bytes =
                static_cast<std::size_t>(columns) * static_cast<std::size_t>(slots) * sizeof(std::uint32_t);
            const std::size_t error_bytes = static_cast<std::size_t>(columns) * sizeof(std::int32_t);
            CUDA_CHECK(cudaMemcpyAsync(transfer->input(), workspace.expert_input_view(), input_bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(transfer->ids(), workspace.router_scratch_.ids, slots_bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(transfer->errors(), workspace.router_scratch_.error, error_bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaEventRecord(transfer->event(), stream));
            CUDA_CHECK(cudaEventSynchronize(transfer->event()));
            ++stats.host_syncs;
            stats.d2h_bytes += input_bytes + slots_bytes + error_bytes;

            const auto before = plan.assist->stats();
            DecodeMissAssist::Call call;
            call.geometry = &geometry;
            call.layer = plan.layer;
            call.columns = columns;
            call.slots = slots;
            call.hidden = geometry.hidden;
            call.input_host = transfer->input();
            call.outputs_host = transfer->outputs();
            call.ids_host = transfer->ids();
            call.errors_host = transfer->errors();
            call.host_frame_table = plan.host_frame_table;
            call.input_device = workspace.expert_input_view();
            call.ids_device = workspace.router_scratch_.ids;
            call.errors_device = workspace.router_scratch_.error;
            call.frame_table_device = plan.frame_table;
            call.frame_base = plan.frame_base;
            call.frame_pitch = plan.frame_pitch;
            call.outputs_device = workspace.dispatch_scratch_.expert_outputs;
            call.scratch = &workspace.dispatch_scratch_;
            call.gate = expert_gate;
            call.traversal = traversal;
            call.stream = stream;
            call.decode_mma = weights.expert_decode_mma;
            plan.assist->execute(call);
            const auto& after = plan.assist->stats();
            const std::uint64_t cpu_pairs = after.cpu_pairs - before.cpu_pairs;
            const std::uint64_t staged_pairs = after.device_pairs - before.device_pairs;
            const std::uint64_t resident_pairs = after.resident_pairs - before.resident_pairs;

            // This call's routed ids feed the round's residency policy (the same upload as the
            // serial handoff).
            const std::size_t routed_count = static_cast<std::size_t>(columns) * slots;
            CUDA_CHECK(cudaMemcpyAsync(plan.route_log + plan.layer * plan.route_stride, transfer->ids(),
                                       routed_count * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                                       stream));
            stats.route_upload_bytes += routed_count * sizeof(std::uint32_t);
            stats.routed_slots += static_cast<std::uint64_t>(columns) * slots;
            stats.host_slots += cpu_pairs;
            stats.staged_slots += staged_pairs;
            stats.resident_slots += resident_pairs;
            stats.h2d_bytes += cpu_pairs * static_cast<std::uint64_t>(hidden) * sizeof(std::uint16_t);
            if (plan.layer < stats.layers.size()) {
                auto& layer_stats = stats.layers[plan.layer];
                ++layer_stats.calls;
                layer_stats.host_slots += cpu_pairs;
                layer_stats.staged_slots += staged_pairs;
                layer_stats.resident_slots += resident_pairs;
            }
        } else {
            // The dynamic tier needs the same bounded D2H handoff as the static CPU prefix: the router's
            // ids/weights/error and the expert input decide which experts are framed and which the CPU
            // executes. One event orders the copies; no later kernel observes a half copy.
            const std::size_t input_bytes =
                static_cast<std::size_t>(columns) * static_cast<std::size_t>(hidden) * sizeof(std::uint16_t);
            const std::size_t slots_bytes =
                static_cast<std::size_t>(columns) * static_cast<std::size_t>(slots) * sizeof(std::uint32_t);
            const std::size_t route_bytes =
                static_cast<std::size_t>(columns) * static_cast<std::size_t>(slots) * sizeof(float);
            const std::size_t error_bytes = static_cast<std::size_t>(columns) * sizeof(std::int32_t);
            CUDA_CHECK(cudaMemcpyAsync(transfer->input(), workspace.expert_input_view(), input_bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(transfer->ids(), workspace.router_scratch_.ids, slots_bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(transfer->weights(), workspace.router_scratch_.weights, route_bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(transfer->errors(), workspace.router_scratch_.error, error_bytes,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaEventRecord(transfer->event(), stream));
            CUDA_CHECK(cudaEventSynchronize(transfer->event()));
            ++stats.host_syncs;
            stats.d2h_bytes += input_bytes + slots_bytes + route_bytes + error_bytes;

            const std::uint16_t* input = transfer->input();
            const std::uint32_t* routed_ids = transfer->ids();
            const std::int32_t* routed_errors = transfer->errors();
            std::uint16_t* outputs = transfer->outputs();
            std::uint64_t host_slots = 0, resident_slots = 0;
            for (std::int32_t column = 0; column < columns; ++column) {
                if (routed_errors[column] != 0) { continue; } // the device route fails the whole column
                const std::uint16_t* x = input + static_cast<std::size_t>(column) * hidden;
                bool encoded = false;
                for (std::int32_t slot = 0; slot < slots; ++slot) {
                    const std::size_t pair = static_cast<std::size_t>(column) * slots + slot;
                    const std::uint32_t id = routed_ids[pair];
                    if (id >= geometry.experts) { continue; } // the device dispatch sets the error word
                    if (plan.host_frame_table[id] < 0) {
                        if (!encoded) {
                            host::encode_activation(std::span<const std::uint16_t>(x, hidden),
                                                    *plan.workspace);
                            encoded = true;
                        }
                        std::uint16_t* y = outputs + pair * hidden;
                        host::expert_forward_encoded(plan.bindings[id], expert_gate,
                                                     std::span<std::uint16_t>(y, hidden),
                                                     *plan.workspace);
                        ++host_slots;
                    } else {
                        ++resident_slots;
                    }
                }
            }
            stats.routed_slots += static_cast<std::uint64_t>(columns) * slots;
            stats.host_slots += host_slots;
            stats.resident_slots += resident_slots;
            if (plan.layer < stats.layers.size()) {
                auto& layer_stats = stats.layers[plan.layer];
                ++layer_stats.calls;
                layer_stats.host_slots += host_slots;
                layer_stats.resident_slots += resident_slots;
            }

            // This call's routed ids feed the round's residency policy. The copy is on the caller's
            // stream; after the forward the Program downloads the whole log and runs after_round.
            const std::size_t routed_count = static_cast<std::size_t>(columns) * slots;
            CUDA_CHECK(cudaMemcpyAsync(plan.route_log + plan.layer * plan.route_stride, routed_ids,
                                       routed_count * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                       stream));
            stats.route_upload_bytes += routed_count * sizeof(std::int32_t);

            // Framed experts read their frame records; unframed slots receive canonical NaN and the CPU
            // results below fill them before the combine (the same fail-closed merge as the prefix).
            const gpuops::Expert expert0 = device_expert(
                geometry, reinterpret_cast<const std::byte*>(plan.frame_base), 0);
            gpuops::dispatch_launch(expert0, plan.frame_pitch, plan.experts,
                                    workspace.router_scratch_.ids, workspace.router_scratch_.error,
                                    workspace.expert_input_view(), columns, slots,
                                    workspace.dispatch_scratch_, expert_gate, traversal, stream,
                                    0, plan.frame_table, nullptr, weights.expert_decode_mma);

            const std::size_t output_bytes = static_cast<std::size_t>(hidden) * sizeof(std::uint16_t);
            std::uint64_t uploaded = 0;
            for (std::int32_t column = 0; column < columns; ++column) {
                if (routed_errors[column] != 0) { continue; }
                for (std::int32_t slot = 0; slot < slots; ++slot) {
                    const std::size_t pair = static_cast<std::size_t>(column) * slots + slot;
                    const std::uint32_t id = routed_ids[pair];
                    if (id >= geometry.experts || plan.host_frame_table[id] >= 0) { continue; }
                    CUDA_CHECK(cudaMemcpyAsync(
                        workspace.dispatch_scratch_.expert_outputs + pair * hidden,
                        outputs + pair * hidden, output_bytes, cudaMemcpyHostToDevice, stream));
                    stats.h2d_bytes += output_bytes;
                    ++uploaded;
                }
            }
            if (uploaded != host_slots) {
                reject("a host-routed expert output was not merged into its slot");
            }
        }
    } else {
        const HostExpertPlan& plan = *weights.host;
        const std::uint32_t resident = static_cast<std::uint32_t>(geometry.experts) - plan.experts;
        auto& stats = transfer->mutable_stats();
        ++stats.calls;

        // Explicit bounded D2H of exactly what the CPU experts need. Every copy is on the caller's
        // compute stream and one event orders them; no later kernel may observe a half copy.
        const std::size_t input_bytes =
            static_cast<std::size_t>(columns) * static_cast<std::size_t>(hidden) * sizeof(std::uint16_t);
        const std::size_t slots_bytes =
            static_cast<std::size_t>(columns) * static_cast<std::size_t>(slots) * sizeof(std::uint32_t);
        const std::size_t route_bytes =
            static_cast<std::size_t>(columns) * static_cast<std::size_t>(slots) * sizeof(float);
        const std::size_t error_bytes = static_cast<std::size_t>(columns) * sizeof(std::int32_t);
        CUDA_CHECK(cudaMemcpyAsync(transfer->input(), workspace.expert_input_view(), input_bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(transfer->ids(), workspace.router_scratch_.ids, slots_bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(transfer->weights(), workspace.router_scratch_.weights, route_bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(transfer->errors(), workspace.router_scratch_.error, error_bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaEventRecord(transfer->event(), stream));
        CUDA_CHECK(cudaEventSynchronize(transfer->event()));
        ++stats.host_syncs;
        stats.d2h_bytes += input_bytes + slots_bytes + route_bytes + error_bytes;

        const std::uint16_t* input = transfer->input();
        const std::uint32_t* routed_ids = transfer->ids();
        const std::int32_t* routed_errors = transfer->errors();
        std::uint16_t* outputs = transfer->outputs();
        std::uint64_t host_slots = 0, resident_slots = 0;
        for (std::int32_t column = 0; column < columns; ++column) {
            if (routed_errors[column] != 0) { continue; } // the device route fails the whole column
            const std::uint16_t* x = input + static_cast<std::size_t>(column) * hidden;
            // One A16 encode per column, shared by every host expert routed to it.
            bool encoded = false;
            for (std::int32_t slot = 0; slot < slots; ++slot) {
                const std::size_t pair = static_cast<std::size_t>(column) * slots + slot;
                const std::uint32_t id = routed_ids[pair];
                if (id < plan.experts) {
                    if (!encoded) {
                        host::encode_activation(std::span<const std::uint16_t>(x, hidden),
                                                *plan.workspace);
                        encoded = true;
                    }
                    std::uint16_t* y = outputs + pair * hidden;
                    host::expert_forward_encoded(plan.bindings[id], expert_gate,
                                                 std::span<std::uint16_t>(y, hidden),
                                                 *plan.workspace);
                    ++host_slots;
                } else if (id < geometry.experts) {
                    ++resident_slots;
                }
            }
        }
        stats.routed_slots += static_cast<std::uint64_t>(columns) * slots;
        stats.host_slots += host_slots;
        stats.resident_slots += resident_slots;
        if (plan.layer < stats.layers.size()) {
            auto& layer_stats = stats.layers[plan.layer];
            ++layer_stats.calls;
            layer_stats.host_slots += host_slots;
            layer_stats.resident_slots += resident_slots;
        }

        // The resident dispatch writes canonical NaN for every host slot, so a missing CPU result can
        // never be mistaken for a resident one; it runs before the host results are uploaded.
        const gpuops::Expert expert0 = device_expert(geometry, device_bank, 0);
        gpuops::dispatch_launch(expert0, geometry.record_stride, resident,
                                workspace.router_scratch_.ids, workspace.router_scratch_.error,
                                workspace.expert_input_view(), columns, slots,
                                workspace.dispatch_scratch_, expert_gate, traversal, stream,
                                plan.experts, nullptr, nullptr, weights.expert_decode_mma);

        // Bounded H2D of the CPU results only; resident slots are never overwritten. The count is
        // checked below so a partial merge can never reach the combine.
        const std::size_t output_bytes = static_cast<std::size_t>(hidden) * sizeof(std::uint16_t);
        std::uint64_t uploaded = 0;
        for (std::int32_t column = 0; column < columns; ++column) {
            if (routed_errors[column] != 0) { continue; }
            for (std::int32_t slot = 0; slot < slots; ++slot) {
                const std::size_t pair = static_cast<std::size_t>(column) * slots + slot;
                if (routed_ids[pair] >= plan.experts) { continue; }
                CUDA_CHECK(cudaMemcpyAsync(
                    workspace.dispatch_scratch_.expert_outputs + pair * hidden,
                    outputs + pair * hidden, output_bytes, cudaMemcpyHostToDevice, stream));
                stats.h2d_bytes += output_bytes;
                ++uploaded;
            }
        }
        if (uploaded != host_slots) {
            reject("a host-routed expert output was not merged into its slot");
        }
    }

    core::graph_timing_mark_custom(core::GraphPhase::kExpertCombine, true, stream);
    gpuops::combine_bf16_launch(workspace.dispatch_scratch_.expert_outputs, geometry.hidden,
                                workspace.router_scratch_.weights,
                                workspace.router_scratch_.ids, slots, columns,
                                workspace.router_scratch_.error, workspace.moe_out_view(), hidden,
                                stream);
    core::graph_timing_mark_custom(core::GraphPhase::kExpertCombine, false, stream);
    core::phase_tick(core::Phase::kMoeExperts, stream);
    core::phase_enter(core::Phase::kTail, stream);
    gpuops::rmsnorm_bf16_launch(workspace.moe_out_view(), weights.post_ffn_norm_2, weights.eps,
                                workspace.h2_view(), hidden, columns, stream);
    if (overlap) {
        // The join: the branch's last kernel (the dense post-norm) is recorded on the branch
        // stream, and the caller's stream waits for it before the tail mix reads h1 and h2. The
        // experts, combine and h2 norm above ran on the caller's stream beside the branch.
        CUDA_CHECK(cudaEventRecord(workspace.overlap_.join(), branch));
        CUDA_CHECK(cudaStreamWaitEvent(stream, workspace.overlap_.join(), 0));
    }
    gpuops::post_ffn_tail_launch(workspace.h1_view(), workspace.h2_view(), weights.post_ffn_norm,
                                 weights.eps, residual, weights.layer_scalar,
                                 workspace.mixed_view(), workspace.final_norm_view(), out, hidden,
                                 columns, stream);
}

} // namespace infernix::models::gemma4::gpu
