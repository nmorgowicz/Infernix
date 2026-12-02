#pragma once

// CPU reference execution of one Gemma 4 26B-A4B MoE block over a packed gemma4_expert_rs_k64_v1
// bank, plus the router and the block composition. TEST-SUPPORT / REFERENCE MODULE: it is compiled
// only into infernix_gemma4_moe_reference_test (tests/models/gemma4/tests.cmake). No production
// library, binder, recipe, CLI, ExpertShape registry or gate admission links or calls it. 26B
// stays unsupported and unloadable; this file only pins the arithmetic a later GPU route must
// reproduce.
//
// ---------------------------------------------------------------------------------------------
// Expert numeric contract (pinned; GPU kernels must match this, not merely approach it)
// ---------------------------------------------------------------------------------------------
// One expert computes gate [I,H], up [I,H] and down [H,I] from the bank record. Both activations
// are BF16 and use the canonical A16 encoding of canonical_math.h:
//
//   emax = a16_column_exponent(bf16 column of K values)          (docs qwen3_8 §16.2.1)
//   X_j  = a16_value(v_j, emax)                                  (integer, |X_j| < 2^21)
//
// so a logical activation element is represented by the integer X_j, not by a per-element binary32
// fma of a decoded weight. This is the same X the K64 A16 limb planes (A16Planes<G>) carry: the
// limb split is exact, so the scalar integer sum below equals the limb route's MMA sum.
//
// A stored row of length K is traversed in its logical scale groups (G = 32 or 64). The physical
// K padding to 128 and every padding group are never read. For each logical group g:
//
//   P_g = sum_{lane in group} signed_code(row, g, lane) * X[g*G + lane]     (exact int64)
//   c_g = fl32(P_g) * 2^(emax - 147) * scale_g
//
// fl32 is round-to-nearest-even int64 -> binary32, scale_g is the stored FP16 widened exactly to
// binary32, the power-of-two factor is applied in two exact steps (a16_row_output_f32's discipline
// with the bank's own group scale in the multiplier role), and the final multiply by scale_g is one
// binary32 rounding. The row accumulator is folded in ASCENDING group order:
//
//   acc = (((c_0 + c_1) + c_2) + ...), every addition binary32 RN
//   output = bf16_rn(acc)
//
// The stored group is the accumulation unit because the bank carries exactly one FP16 scale per
// group. A K64 or K128 tile never splits a group (G <= 64 and both tiles are multiples of G), and a
// g32 K64/K128 tile contains two/four whole groups; a tiling change therefore cannot introduce an
// earlier rounding inside a group, and it cannot change the fixed ascending fold. The reference's
// second path (ExpertAccumulation::kSplitGroup) splits each group's integer sum into two exact
// int64 partials and adds them before the cast; it is bit-identical by construction.
//
// Overflow: |signed_code| <= 16 (Q5) and |X| < 2^21, so |P_g| < 64 * 16 * 2^21 = 2^31; int64 is
// exact and fl32(P_g) is finite. The i64 -> f32 cast is the earliest possible cast under the bank's
// per-group scales.
//
// A non-finite activation column (any Inf/NaN in the BF16 input) takes the canonical A16 route:
// every output of that projection is the canonical NaN 0x7FC0, matching expert_forward_a16.
//
// ---------------------------------------------------------------------------------------------
// Router contract
// ---------------------------------------------------------------------------------------------
// The router consumes the raw post-attention residual r (BF16), never the experts' pre_ffn_norm_2
// input. It reproduces the pinned HF Gemma4TextRouter tensor boundaries (transformers 5.15.1,
// modeling_gemma4.py:1319-1370): the no-scale norm output is a BF16 tensor, the two scale
// multiplies each round back to BF16, and the projection is a BF16 nn.Linear output:
//
//   ss       = sum_h fl32(r_h * r_h)                    (binary32 fma, ascending h)
//   inv      = fl32(1 / fl32(sqrt(fl32(ss / H + eps)))) (binary32 division and sqrt)
//   n_h      = bf16(r_h * inv)                          (BF16 tensor)
//   q1_h     = bf16(n_h * scale_h)                      (BF16 tensor; direct BF16 gain)
//   q_h      = bf16(q1_h * fl32(1/sqrt(H)))             (BF16 tensor)
//   logit_e  = bf16(sum_h fl32(proj[e,h] * q_h))        (BF16 nn.Linear output)
//   p        = softmax(logits) over ALL E experts      (binary32 exp_c, ascending-e total)
//   ids      = top-8 by descending p; on an exact tie the LOWER expert id wins
//   weights  = (p[id] / sum_slot p) * per_expert_scale[id]   (FP32; no BF16 rounding)
//
// There is no shared expert, no E+1 row, no sigmoid gate, no routing bias and no renormalization
// after the per-expert scale. The selected sum is folded in slot order. 1/sqrt(H) is the binary32
// value of the binary64 1/sqrt(H). Router inputs must be finite: a non-finite residual, scale,
// projection or per-expert scale throws std::invalid_argument (fail closed; there is no defined
// finite routing of a NaN).
//
// ---------------------------------------------------------------------------------------------
// Block composition (norms and scalars are explicit inputs)
// ---------------------------------------------------------------------------------------------
//   pre   = rmsnorm_bf16(r, pre_ffn_norm)                 -> BF16
//   d     = dense_down(geglu(dense_gate(pre), dense_up(pre))) -> BF16
//   h1    = post_ffn_norm_1(d)                            -> BF16
//   ex    = rmsnorm_bf16(r, pre_ffn_norm_2)               -> BF16   (a DIFFERENT norm from pre)
//   ids,w = router(r, router scale, per_expert_scale)
//   term_slot = bf16(w_slot * bf16(expert_ids[slot](ex)))  (one BF16 product per slot)
//   m_h   = BF16 accumulation of term_slot in ascending EXPERT-ID order, one BF16 rounding/add
//   h2    = post_ffn_norm_2(m)                            -> BF16
//   sum_h = bf16(r_h + bf16(rmsnorm_bf16(bf16(h1 + h2), post_ffn_norm)_h))
//   out_h = bf16(sum_h * layer_scalar)                    (layer_scalar is the BF16 checkpoint word)
//
// BF16 storage boundaries are explicit: every rmsnorm result, dense gate/up/down result, expert
// gate/up/down result and the routed combine are stored BF16 before the next consumer, exactly as
// the production Ops store them. The pinned HF expert loop visits expert_hit in ascending expert-id
// order and index_add_s each BF16-contributed term into a BF16 tensor, so the combine order is by
// id, not router slot; the h1+h2 and residual+norm adds are BF16 tensor adds. The dense GeGLU
// branch is BF16 weights with binary32 fma accumulation in ascending K (it is not part of the
// quantized A16 expert contract).

#include "core/weight_view.h"
#include "ops/common/canonical_math.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::gemma4::reference {

inline constexpr std::size_t kRouterTopK = 8;

// The canonical A16 encoding of one BF16 activation column. exponent is
// ops::canon::kA16NonFinite for a column holding Inf/NaN, in which case x is all zero and the
// projection outputs are canonical NaN.
struct A16Column {
    int exponent = ops::canon::kA16NonFinite;
    std::vector<std::int32_t> x;
};

[[nodiscard]] A16Column encode_a16_column(std::span<const std::uint16_t> values);

// The alternate internal paths the contract permits; all must produce the reference bits.
// kSplitGroup splits every group's integer sum into two exact int64 partials and adds them before
// the cast. kTile128 walks the physical K in 128-element tiles (four g32 groups or two g64 groups
// per tile) and still folds the logical groups in ascending order, so no tile boundary can create
// an earlier rounding. kContract is the reference path.
enum class ExpertAccumulation : std::uint8_t { kContract, kSplitGroup, kTile128 };

struct ExpertTrace {
    std::vector<std::uint16_t> gate;   // [I] BF16 before the gate product
    std::vector<std::uint16_t> up;     // [I] BF16 before the gate product
    std::vector<std::uint16_t> middle; // [I] BF16 gate(gate, up)
};

// y = expert(x) for one 26B-A4B expert of a packed bank. gate selects the gate product through
// canon::gate_mul_bf16's compile-time instantiations; kGegluTanh is the checkpoint's
// gelu_pytorch_tanh. Throws std::invalid_argument on a shape/geometry/bank-range mismatch, an
// expert index outside [0, experts), or a non-finite/negative stored scale in a logical group.
void expert_forward(const Gemma4ExpertBankGeometry& geometry, std::span<const std::byte> bank,
                    std::uint64_t expert, std::span<const std::uint16_t> x,
                    std::span<std::uint16_t> y, ops::canon::GateFunction gate,
                    ExpertTrace* trace = nullptr,
                    ExpertAccumulation accumulation = ExpertAccumulation::kContract);

// One BF16 vector's RMSNorm with an explicit weight and eps; the result is stored BF16. The
// production rmsnorm Op's BF16 output boundary (include/infernix/ops/rmsnorm.h) is what this
// mirrors.
void rmsnorm_bf16(std::span<const std::uint16_t> x, std::span<const std::uint16_t> gain,
                  float eps, std::span<std::uint16_t> out);
// The same norm for the final BF16 h1 + h2 tensor add, widened to binary32 for the reduction.
void rmsnorm_f32(std::span<const float> x, std::span<const std::uint16_t> gain, float eps,
                 std::span<std::uint16_t> out);

struct RouterWeights {
    std::span<const std::uint16_t> projection;      // [experts, hidden] BF16, row major
    std::span<const std::uint16_t> scale;           // [hidden] BF16
    std::span<const std::uint16_t> per_expert_scale; // [experts] BF16
};

struct RouterResult {
    std::array<std::uint32_t, kRouterTopK> ids{};
    std::array<float, kRouterTopK> softmax{};
    std::array<float, kRouterTopK> weights{};
    std::vector<float> query;  // [hidden] BF16-valued q after both scale multiplies
    std::vector<float> logits; // [experts] BF16-valued projection output
};

// The full router over the raw post-attention residual (contract above). Throws
// std::invalid_argument on a non-finite input, inconsistent sizes, experts < 8 or eps <= 0.
[[nodiscard]] RouterResult router(const RouterWeights& weights,
                                  std::span<const std::uint16_t> residual, float eps);

// Softmax -> stable top-8 (lower id on exact ties) -> renormalize -> per-expert scale. Exposed so
// tie, uniform-logit and non-finite cases can be exercised without a projection; the full router
// calls exactly this function. Logits must be finite.
[[nodiscard]] RouterResult route_from_logits(std::span<const float> logits,
                                             std::span<const std::uint16_t> per_expert_scale);

struct MoeBlockWeights {
    // Dense GeGLU branch, BF16 matrices in logical row-major order.
    std::span<const std::uint16_t> dense_gate; // [dense_intermediate, hidden]
    std::span<const std::uint16_t> dense_up;   // [dense_intermediate, hidden]
    std::span<const std::uint16_t> dense_down; // [hidden, dense_intermediate]
    // The five named norms of the 26B block, each BF16 [hidden].
    std::span<const std::uint16_t> pre_ffn_norm;
    std::span<const std::uint16_t> post_ffn_norm_1;
    std::span<const std::uint16_t> pre_ffn_norm_2;
    std::span<const std::uint16_t> post_ffn_norm_2;
    std::span<const std::uint16_t> post_ffn_norm;
    RouterWeights router_weights;
    // The routed expert layer bank. geometry.hidden/intermediate must equal hidden/dense expert
    // widths; bank must be exactly geometry.payload_bytes().
    Gemma4ExpertBankGeometry geometry;
    std::span<const std::byte> bank;
    std::uint64_t dense_intermediate = 0;
    float eps = 0.0F;
    std::uint16_t layer_scalar = 0; // the checkpoint's BF16 [1] word
    // The routed-expert gate. The dense GeGLU branch is always kGegluTanh (the checkpoint's
    // dense FFN), independent of this selector; it exists so the expert gate axis can be
    // exercised.
    ops::canon::GateFunction gate = ops::canon::GateFunction::kGegluTanh;
};

struct BlockTrace {
    RouterResult router;
    std::vector<std::uint16_t> dense_gate;   // [dense_intermediate] BF16
    std::vector<std::uint16_t> dense_up;     // [dense_intermediate] BF16
    std::vector<std::uint16_t> dense_middle; // [dense_intermediate] BF16 GeGLU product
    std::vector<std::uint16_t> dense_out;    // [hidden] BF16
    std::vector<std::uint16_t> h1;           // [hidden] BF16 post_ffn_norm_1(dense_out)
    std::vector<std::uint16_t> moe_out;      // [hidden] BF16 routed combine before post_ffn_norm_2
    std::vector<std::uint16_t> h2;           // [hidden] BF16 post_ffn_norm_2(moe_out)
    std::vector<float> mixed;                // [hidden] BF16 h1+h2, widened
    std::vector<std::uint16_t> final_norm;   // [hidden] BF16 post_ffn_norm(mixed)
    // One [hidden] BF16 output per selected slot, in the router's slot order.
    std::vector<std::vector<std::uint16_t>> expert_out;
};

// The complete block of the contract above. out and residual are BF16 [hidden]. Throws
// std::invalid_argument on any inconsistent size, a non-finite router input, a non-finite eps or
// layer_scalar, or a corrupt expert bank (expert_forward's checks).
void moe_block_forward(const MoeBlockWeights& weights, std::span<const std::uint16_t> residual,
                       std::span<std::uint16_t> out, BlockTrace* trace = nullptr);

} // namespace infernix::models::gemma4::reference
