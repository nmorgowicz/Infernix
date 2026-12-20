#pragma once

// Device primitives of one Gemma 4 26B-A4B MoE block, over a bound gemma4_expert_rs_k64_v1 bank:
// the router, the dense GeGLU branch, the block's RMS norms, the routed combine and the final
// add/scale. These are the pieces the expert operator (rowsplit_a16_expert.h) does not own.
//
// The arithmetic is pinned by docs/maintainer/gemma4-model.md and addendum §9.10/§9.14 and is the
// same canonical_math.h sequence the test-only CPU reference evaluates:
//
//   router: ss = fma_rn ascending; inv = div_rn(1, sqrt(div_rn(ss, H) + eps));
//           n_h = bf16_rn(mul_rn(r_h, inv));                       (BF16 tensor boundary)
//           q_h = bf16_rn(mul_rn(bf16_rn(mul_rn(n_h, scale_h)), H^-1/2));
//           logit_e = bf16_rn(fma_rn over ascending h);             (BF16 projection output)
//           softmax over all E with canon::exp_c; stable top-8 (lower id wins an exact tie);
//           renormalize in binary32, then multiply the BF16 per-expert scale (no rounding).
//   norms:  one thread folds ss over ascending h in binary32, then every element is
//           bf16_rn(mul_rn(mul_rn(x, inv), gain)); the final norm consumes the BF16 h1+h2 sum.
//   dense:  BF16 weights. The production entry (gpu_moe_block's DenseRoute::kRegistered) runs the
//           registered BF16 Linear problems and the registered GeGLU op in canonical form; the
//           kernels below are the exact-serial diagnostic route (one ascending-K fold, one BF16
//           rounding per output) selected explicitly by the reference tests.
//   GeGLU:  canon::gate_mul_bf16<kGegluTanh> (the diagnostic route; kRegistered uses the registered
//           op's GegluVariant::kCanonical, the same canonical_math.h function).
//   combine: each expert's BF16 y is multiplied by its binary32 weight and rounded to BF16;
//            those products are added into a BF16 accumulator in ascending expert-id order (the
//            pinned HF Gemma4TextExperts loop's index_add_ order), one BF16 rounding per add.
//
// One thread per output row is the exact-serial diagnostic route used to pin and test the declared
// native boundary: it reproduces the test-only CPU reference's ascending fold bit for bit. It is
// NOT the production route and carries no throughput claim. The production entry calls the
// registered `[2112,2816]`/`[2816,2112]` BF16 problems and the registered GeGLU op under the
// declared FP32-summation + BF16-storage envelope (docs/maintainer/gemma4-model.md); serial bit
// identity is not imposed on those kernels. The real layer-0 trace showed the registered dense
// gate/up producing the same bits and one BF16-ulp difference in the down projection, well inside
// the bound.
// These are single-token/verify-column operators and carry no throughput claim.
//
// There is no host-device copy and no stream synchronization in any launcher here. A router error
// (non-finite residual, scale, projection result or per-expert scale) is reported through the
// caller's device `error` word, and the experts/dispatch path turns that column into canonical NaN
// instead of routing it silently.

#include "ops/gemma4_moe/rowsplit_a16_expert.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::gemma4_moe {

inline constexpr std::int32_t kRouterTopK = 8;

// Router tensors of one layer (the binder's direct BF16 objects, never bank bytes).
struct RouterWeights {
    const std::uint16_t* projection      = nullptr; // [experts, hidden] BF16 row major
    const std::uint16_t* scale           = nullptr; // [hidden] BF16
    const std::uint16_t* per_expert_scale = nullptr; // [experts] BF16
    std::int32_t experts                = 0;
    std::int32_t hidden                 = 0;
};

// Caller-owned device scratch. Layouts are column-major in the independent-column axis.
struct RouterScratch {
    float* normalized  = nullptr; // [columns][hidden]
    float* logits      = nullptr; // [columns][experts]
    std::uint32_t* ids  = nullptr; // [columns][8]
    float* weights      = nullptr; // [columns][8]
    std::int32_t* error = nullptr; // [columns], 1 on a fail-closed router input
};

// residual is device BF16 [columns][hidden]. No readback: ids/weights stay on device for dispatch.
void router_launch(const RouterWeights& weights, const std::uint16_t* residual,
                   std::int32_t columns, float eps, const RouterScratch& scratch,
                   cudaStream_t stream);

// Unweighted RMSNorm at the block's BF16 boundary and the same norm over the BF16 h1+h2 add.
void rmsnorm_bf16_launch(const std::uint16_t* x, const std::uint16_t* gain, float eps,
                         std::uint16_t* out, std::int32_t hidden, std::int32_t columns,
                         cudaStream_t stream);
void rmsnorm_f32_launch(const float* x, const std::uint16_t* gain, float eps, std::uint16_t* out,
                        std::int32_t hidden, std::int32_t columns, cudaStream_t stream);

// out[column][row] = plain BF16-weight linear over ascending K, one BF16 rounding per element.
void dense_launch(const std::uint16_t* weights, const std::uint16_t* x, std::uint16_t* out,
                  std::int32_t rows, std::int32_t k, std::int32_t columns, cudaStream_t stream);

// GeGLU over `count` flattened BF16 elements (gate/up already computed), with the caller-selected
// gate-function boundary (kGegluTanh is the canonical one-round form; kGegluTanhTwoRound the HF
// diagnostic two-round form). kSwiglu has no dense analogue in this block and is rejected.
void geglu_canon_launch(const std::uint16_t* gate, const std::uint16_t* up, std::uint16_t* out,
                        std::int32_t count, canon::GateFunction gate_function,
                        cudaStream_t stream);

// mixed = BF16(h1 + h2) widened to binary32, the input of the final norm.
void mix_launch(const std::uint16_t* h1, const std::uint16_t* h2, float* mixed,
                std::int32_t hidden, std::int32_t columns, cudaStream_t stream);

// m[column][h] follows the pinned HF expert loop: for each selected expert, term = BF16(w * y);
// the terms are added into a BF16 accumulator in ascending expert-id order, rounding after every
// add. outputs is [columns][slots][hidden] in router slot order, weights [columns][slots], ids
// [columns][slots]. A finite input whose product or accumulation overflows binary32/BF16 fails
// closed: column_error[column] is set and the value is the canonical NaN, never a finite inf.
void combine_bf16_launch(const std::uint16_t* outputs, std::uint64_t stride, const float* weights,
                         const std::uint32_t* ids, std::int32_t slots, std::int32_t columns,
                         std::int32_t* column_error, std::uint16_t* out, std::int32_t hidden,
                         cudaStream_t stream);

// out = BF16(BF16(residual + final_norm) * layer_scalar), two BF16 tensor roundings with the
// checkpoint's BF16 layer scalar (the pinned HF residual add precedes the scalar multiply).
void final_scale_launch(const std::uint16_t* residual, const std::uint16_t* final_norm,
                        std::uint16_t layer_scalar, std::uint16_t* out, std::int32_t hidden,
                        std::int32_t columns, cudaStream_t stream);

// Narrow post-FFN tail: one kernel computes mixed = BF16(h1 + h2) widened to binary32 and writes
// every output (mixed, final_norm = rmsnorm_f32(mixed, post_ffn_norm), out = BF16(BF16(residual
// + final_norm) * layer_scalar)) with the stock canonical fold, casts and scale order. Eligible
// only for columns <= 8, hidden divisible by 8, shared staging <= 48 KiB and 16-byte-aligned
// pointers; every other shape runs the stock three-launch sequence bit-for-bit.
void post_ffn_tail_launch(const std::uint16_t* h1, const std::uint16_t* h2,
                          const std::uint16_t* post_ffn_norm, float eps,
                          const std::uint16_t* residual, std::uint16_t layer_scalar,
                          float* mixed, std::uint16_t* final_norm, std::uint16_t* out,
                          std::int32_t hidden, std::int32_t columns, cudaStream_t stream);

} // namespace infernix::ops::gemma4_moe
