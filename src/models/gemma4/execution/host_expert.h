#pragma once

// Host-tier (CPU) execution of one routed expert of a bound gemma4_expert_rs_k64_v1 bank. It consumes
// the binder's plane view (Gemma4ExpertBinding: the gate/up/down RowSplitMatrixPlans and their
// codes / Q5 high / FP16 scale pointers) and implements the pinned A16 expert contract of
// docs/maintainer/gemma4-model.md and the addendum §9.10:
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
// per-logical-group FP16 scales and ascending binary32 group fold. The two numeric contracts are
// genuinely different, so sharing that kernel would change the result. Only canonical primitives
// (ops/common/canonical_math.h) are shared with the rest of the engine. The test-only CPU reference
// (models/gemma4/reference/moe_reference.cpp) remains an independent implementation; equality
// between the two is a real comparison, and the NumPy FP64 oracle stays the numeric authority.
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

struct ExpertTrace {
    std::vector<std::uint16_t> gate;   // [I] BF16 before the gate product
    std::vector<std::uint16_t> up;     // [I] BF16 before the gate product
    std::vector<std::uint16_t> middle; // [I] BF16 gate(gate, up)
};

// Validate a bound expert: group/bits agreement, a whole number of K64 limb tiles, the canonical
// row_split_k128_v1 plane arithmetic, the pointers inside `payload`, and the [I,H]/[H,I] matrix
// relation. Throws std::invalid_argument naming the matrix and the disagreeing field/rule. Does not
// read the payload's codes or scales (a corrupt logical scale fails closed during execution).
void require_binding(const artifact::Gemma4ExpertBinding& binding);

// y = expert(x), both BF16 [H], for one bound expert. `gate` selects the expert's activation
// (kGegluTanh is the checkpoint's gelu_pytorch_tanh; kSwiglu exists for the shared contract path).
// Throws std::invalid_argument on a malformed binding, a wrong activation/output width, a
// non-finite or negative stored logical-group scale, or a non-finite activation column (which
// instead yields the canonical A16 NaNs of the contract). `trace`, when non-null, receives the
// pre-gate BF16 gate/up rows and the BF16 middle.
void expert_forward(const artifact::Gemma4ExpertBinding& binding, ops::canon::GateFunction gate,
                    std::span<const std::uint16_t> x, std::span<std::uint16_t> y,
                    ExpertTrace* trace = nullptr);

} // namespace infernix::models::gemma4::host
