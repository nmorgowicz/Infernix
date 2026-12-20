#pragma once

// Runtime entry point of the GPU RowSplit A16 GeGLU expert operator for a bound
// gemma4_expert_rs_k64_v1 bank. It adapts one expert's registered plan/plane arithmetic (the same
// `gemma4_expert_planes` derivation the binder and host tier use) to ops::gemma4_moe's device
// kernels and owns the per-geometry device scratch. The numeric contract, the representation/reuse
// boundary and the reachability guards are in ops/gemma4_moe/rowsplit_a16_expert.h,
// docs/maintainer/gemma4-model.md and addendum §9.10-§9.12:
//
//   exact int64 sum of signed code * A16 integer X per logical group, FP16 group scale widened
//   exactly, ascending binary32 group fold, one BF16 rounding, canonical GeGLU, and the block's
//   combine m = bf16(sum_slot fl32(w_slot * expert_out_slot)) in ascending slot order.
//
// Steady state allocates and copies nothing. Workspace::prepare() is the only allocating step and
// validates the whole plan/geometry contract once; each call reuses its device buffers, and the
// selected-expert pipeline encodes the activation once for all selected experts. `x`, expert
// outputs, combine weights and `moe_out` are caller-owned DEVICE memory; `expert_ids` is a HOST
// array (the router's slot order) and is consumed by host-side bank-record arithmetic. There is no
// device->host copy or stream synchronization inside this module, but a device-side router cannot
// feed the pipeline without either an explicit readback of the ids (which forces a synchronization
// at the call site) or a future device-ID dispatch kernel. This module is host-ID-selected, not a
// device-routed pipeline.
//
// Reachability is deliberately narrow and unchanged. This module is compiled into
// infernix_model_runtime (which a future resident expert tier links); no production loader, config,
// recipe, CLI, residency plan or Program calls it. `config.cpp::text` still refuses
// `enable_moe_block: true`, no `ExpertShape{2816,704}` is registered, `gate_admitted` still admits
// only SwiGLU, and the binder is uncalled by production. A 26B artifact cannot reach this route.
// The bank must have passed artifact::verify_gemma4_expert_bank (finite nonnegative scales, zero
// padding groups, plane alignment and record tail) before it is uploaded; the kernels trust that
// verification and never read padding groups or the record tail.

#include "artifact/gemma4_expert_bank.h"
#include "core/arena.h"
#include "ops/gemma4_moe/rowsplit_a16_expert.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::models::gemma4::gpu {

// Caller-owned device scratch for one bank geometry. prepare() sizes and validates it; copy is
// disabled so a workspace is never duplicated accidentally.
class Workspace {
public:
    Workspace() = default;
    Workspace(const Workspace&)            = delete;
    Workspace& operator=(const Workspace&) = delete;
    Workspace(Workspace&&) noexcept            = default;
    Workspace& operator=(Workspace&&) noexcept = default;

    // Validate the geometry's plan arithmetic once and allocate the encoded activation, encoded
    // middle and BF16 middle. `with_trace` also allocates the gate/up arrays. Throws
    // std::invalid_argument naming the disagreeing field/rule.
    void prepare(const Gemma4ExpertBankGeometry& geometry, bool with_trace = false);

    [[nodiscard]] bool prepared() const noexcept { return hidden_ != 0 && intermediate_ != 0; }
    [[nodiscard]] std::uint64_t hidden() const noexcept { return hidden_; }
    [[nodiscard]] std::uint64_t intermediate() const noexcept { return intermediate_; }
    [[nodiscard]] bool trace_enabled() const noexcept { return trace_; }
    [[nodiscard]] bool matches(const Gemma4ExpertBankGeometry& geometry) const noexcept;

    // Non-owning device views. The trace arrays are null without trace support; all device pointers
    // are overwritten in place by the next call through this workspace.
    [[nodiscard]] const ops::gemma4_moe::Workspace& device() const noexcept { return device_; }

private:
    std::uint64_t hidden_       = 0;
    std::uint64_t intermediate_ = 0;
    bool trace_                 = false;
    Gemma4ExpertBankGeometry geometry_{};
    ops::gemma4_moe::Workspace device_{};
    DeviceBuffer x_encoded_;
    DeviceBuffer x_exponent_;
    DeviceBuffer middle_encoded_;
    DeviceBuffer middle_exponent_;
    DeviceBuffer middle_;
    DeviceBuffer gate_values_;
    DeviceBuffer up_values_;
};

// Validate one bank geometry's plan arithmetic and [I,H]/[H,I] relation without a bank/workspace.
// Throws std::invalid_argument naming the disagreeing field/rule.
void validate_expert_bank_geometry(const Gemma4ExpertBankGeometry& geometry);

// The three device plane views of one expert over an uploaded bank. `device_bank` must span
// geometry.payload_bytes() and must be the verified bank's bytes. Throws std::invalid_argument for
// an index outside [0, experts) or a null bank.
[[nodiscard]] ops::gemma4_moe::Expert device_expert(const Gemma4ExpertBankGeometry& geometry,
                                                    const std::byte* device_bank,
                                                    std::uint64_t expert);

// Encode `x` (device BF16 [hidden]) into the workspace once, for reuse by several experts.
void encode_activation(const Workspace& workspace, const std::uint16_t* x, cudaStream_t stream);

// y = expert(x) for one bound expert. `x` and `y` are device BF16 [hidden]. Throws
// std::invalid_argument for an unprepared/mismatched workspace, a null device pointer or an
// expert outside the bank.
void expert_forward(const Gemma4ExpertBankGeometry& geometry, const std::byte* device_bank,
                    std::uint64_t expert, const std::uint16_t* x, std::uint16_t* y,
                    const Workspace& workspace, ops::canon::GateFunction gate, cudaStream_t stream,
                    ops::gemma4_moe::Traversal traversal = ops::gemma4_moe::Traversal::k64);

// The same expert over the activation already encoded by encode_activation().
void expert_forward_encoded(const Gemma4ExpertBankGeometry& geometry,
                            const std::byte* device_bank, std::uint64_t expert, std::uint16_t* y,
                            const Workspace& workspace, ops::canon::GateFunction gate, cudaStream_t stream,
                            ops::gemma4_moe::Traversal traversal =
                                ops::gemma4_moe::Traversal::k64);

// One routed block's selected experts from a HOST id list: encode x once, then dispatch one expert
// kernel per slot (sequential launches on `stream`, not one fused width-batched kernel), storing
// each expert's BF16 output contiguously in `expert_outputs` ([count][hidden]) and combining in
// ascending slot order into `moe_out`. Every slot may name a different expert and carry a different
// binary32 weight; all slots share the one encoded activation column `x` -- this is a
// selected-expert-count axis, not a token/column batch. `weights` is device binary32 [count].
// `expert_ids` is host memory: a device-produced router result must be read back by the caller (or
// dispatched by a future device-ID kernel) before this call. No allocation, host-device copy or
// stream synchronization happens inside.
void moe_experts_forward(const Gemma4ExpertBankGeometry& geometry, const std::byte* device_bank,
                         std::span<const std::uint32_t> expert_ids, const std::uint16_t* x,
                         std::uint16_t* expert_outputs, const float* weights,
                         std::uint16_t* moe_out, const Workspace& workspace, ops::canon::GateFunction gate,
                         cudaStream_t stream,
                         ops::gemma4_moe::Traversal traversal =
                             ops::gemma4_moe::Traversal::k64);

} // namespace infernix::models::gemma4::gpu
