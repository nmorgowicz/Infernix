#pragma once

// Host-tier (CPU) execution of one routed expert of a bound gemma4_expert_rs_k64_v1 bank. It consumes
// the binder's plane view (Gemma4ExpertBinding: the gate/up/down RowSplitMatrixPlans and their
// codes / Q5 high / FP16 scale pointers) and implements the pinned A16 expert contract of
// docs/maintainer/gemma4-model.md and the addendum §9.12:
//
//   per logical stored group (G = 32/64), P_g = exact int64 sum of signed code * X
//   c_g = fl32(P_g) * 2^(emax - 147) * scale_g   (FP16 scale widened exactly; one binary32 rounding)
//   acc = (((c_0 + c_1) + c_2) + ...)            (ascending logical group, every add binary32 RN)
//   output = bf16_rn(acc)                        (one BF16 rounding)
//
// The activation is traversed in 64-element K tiles (A16Planes<G>'s kA16KTile), so H=2816 and I=704
// are whole tiles; each tile covers one g64 group or two g32 groups and the accumulator order is the
// contract's ascending logical-group fold. Physical K padding, padding groups, plane alignment bytes
// and the record tail are never read. GeGLU (kGegluTanh) is the checkpoint's gelu_pytorch_tanh via
// canon::gate_mul_bf16; kSwiglu exists for the same axis.
//
// This is a distinct implementation, not a reuse of the offloaded_sparse_moe NVFP4 A16 route
// (w4a16_expert.cpp): that route's record is 16-element blocks with E4M3 scales and one int64
// accumulation into a16_row_output (2^(emax-157) * multiplier), which cannot represent this bank's
// per-logical-group FP16 scales and ascending binary32 group fold. Only canonical primitives
// (ops/common/canonical_math.h) are shared with the rest of the engine. The test-only CPU reference
// (models/gemma4/reference/moe_reference.cpp) remains an independent implementation; equality between
// the two is a real comparison, and the NumPy FP64 oracle stays the numeric authority.
//
// Steady-state calls allocate nothing. A caller creates one Workspace per bank geometry (prepare()
// sizes and validates it), then reuses it for every selected expert and every call. The gate/up
// arrays exist only when the workspace was prepared with trace support. The returned trace spans
// point into the workspace and are overwritten by the next call.
//
// Reachability is deliberately narrow. This module is compiled into infernix_model_runtime, which
// the loader library (infernix_model_loading) does not link: no production loader, config, recipe,
// CLI, residency plan or Program calls it. A 26B artifact cannot reach it because (a)
// `config.cpp::text` refuses `enable_moe_block: true` before plan_load binds anything, (b) no
// `ExpertShape{2816,704}` is registered, so the offloaded-expert routes and `gate_admitted` still
// refuse the geometry and GeGLU, and (c) the binder is never called by production loading. The
// function exists so a test (and a future host-expert tier) can execute a bank that a test packer
// wrote and the binder opened.

#include "artifact/gemma4_moe_binding.h"
#include "ops/common/canonical_math.h"

#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::gemma4::host {

// Non-owning views of one call's pre-gate BF16 gate/up rows and BF16 middle. The spans point into
// the Workspace and are invalidated by the next call through that workspace.
struct ExpertTrace {
    std::span<const std::uint16_t> gate;   // [I]
    std::span<const std::uint16_t> up;     // [I]
    std::span<const std::uint16_t> middle; // [I]
};

// Caller-owned, reusable buffers for one bank geometry. prepare() validates the binding's plans and
// pointers and sizes the buffers; it is the only allocating step and must run outside the per-expert
// loop. Copying is disabled so a workspace is never duplicated accidentally.
class Workspace {
public:
    Workspace() = default;
    Workspace(const Workspace&)            = delete;
    Workspace& operator=(const Workspace&) = delete;
    Workspace(Workspace&&) noexcept            = default;
    Workspace& operator=(Workspace&&) noexcept = default;

    // Validate `binding` (the full plan/pointer/count contract) and size the activation, middle and
    // optional trace buffers. `with_trace` allocates the gate/up arrays; without it the workspace
    // only keeps the middle, so a trace request is refused instead of allocating mid-call.
    void prepare(const artifact::Gemma4ExpertBinding& binding, bool with_trace = false);

    [[nodiscard]] bool prepared() const noexcept { return hidden_ != 0 && intermediate_ != 0; }
    [[nodiscard]] std::uint64_t hidden() const noexcept { return hidden_; }
    [[nodiscard]] std::uint64_t intermediate() const noexcept { return intermediate_; }
    [[nodiscard]] bool trace_enabled() const noexcept { return trace_; }
    [[nodiscard]] bool matches(const artifact::Gemma4ExpertBinding& binding) const noexcept;

private:
    friend void expert_forward(const artifact::Gemma4ExpertBinding&, ops::canon::GateFunction,
                               std::span<const std::uint16_t>, std::span<std::uint16_t>, Workspace&,
                               ExpertTrace*);
    friend void encode_activation(std::span<const std::uint16_t>, Workspace&);
    friend void expert_forward_encoded(const artifact::Gemma4ExpertBinding&, ops::canon::GateFunction,
                                       std::span<std::uint16_t>, Workspace&, ExpertTrace*);

    std::uint64_t hidden_       = 0;
    std::uint64_t intermediate_ = 0;
    std::uint64_t group_size_   = 0;
    unsigned bits_              = 0;
    std::uint64_t down_group_size_ = 0;
    unsigned down_bits_         = 0;
    bool trace_                 = false;
    RowSplitMatrixPlan gate_plan_{};
    RowSplitMatrixPlan up_plan_{};
    RowSplitMatrixPlan down_plan_{};
    std::vector<std::int32_t> x_encoded_;       // [H]
    int x_exponent_ = 0;                        // the encoded column's A16 exponent
    bool encoded_   = false;                    // encode_activation() ran since prepare()
    std::vector<std::int32_t> middle_encoded_;  // [I]
    std::vector<std::uint16_t> middle_;         // [I]
    std::vector<std::uint16_t> gate_values_;    // [I], trace only
    std::vector<std::uint16_t> up_values_;      // [I], trace only
};

// Validate a bound expert: group/bits agreement, a whole number of K64 limb tiles, the canonical
// row_split_k128_v1 plane arithmetic, the pointers inside `payload`, and the [I,H]/[H,I] matrix
// relation. Throws std::invalid_argument naming the matrix and the disagreeing field/rule. Does not
// read the payload's codes or scales (a corrupt logical scale fails closed during execution).
void require_binding(const artifact::Gemma4ExpertBinding& binding);

// y = expert(x), both BF16 [H], for one bound expert through a prepared workspace. `gate` selects
// the expert's activation (kGegluTanh is the checkpoint's gelu_pytorch_tanh; kSwiglu exists for the
// same contract path).
//
// NaN/scaling policy: a non-finite activation column does NOT throw. It yields the canonical A16
// NaNs (0x7FC0) for the outputs, as the pinned contract requires. A negative or non-finite stored
// logical-group scale, a malformed binding, a workspace prepared for a different geometry, an
// unprepared/short workspace trace, or a wrong activation/output width throws std::invalid_argument.
// `trace`, when non-null, must be paired with a workspace prepared with trace support and receives
// non-owning spans into that workspace; the next call through the same workspace overwrites them.
void expert_forward(const artifact::Gemma4ExpertBinding& binding, ops::canon::GateFunction gate,
                    std::span<const std::uint16_t> x, std::span<std::uint16_t> y, Workspace& workspace,
                    ExpertTrace* trace = nullptr);

// Encode `x` once into a prepared workspace, for several experts that consume the same activation
// (all host slots of one block column). `expert_forward_encoded` then runs one expert over it.
void encode_activation(std::span<const std::uint16_t> x, Workspace& workspace);

// y = expert(x) over the column encode_activation() last wrote. Same checks and NaN policy as
// expert_forward; a workspace that has not been encoded since prepare() is refused.
void expert_forward_encoded(const artifact::Gemma4ExpertBinding& binding, ops::canon::GateFunction gate,
                            std::span<std::uint16_t> y, Workspace& workspace,
                            ExpertTrace* trace = nullptr);

} // namespace infernix::models::gemma4::host
