#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/gemma4_cache.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

// The decode/verification query width a width-independent attention plan covers
// (--gemma4-decode-invariant): at most eight columns share the one-column context split. A wider
// call (a prompt chunk or tail) keeps its own plan.
inline constexpr std::int32_t kGemma4InvariantMaxColumns = 8;

// The one-column chunk count of this shape's selected decode kernel: the plan a
// decode/verification call of at most kGemma4InvariantMaxColumns columns passes as plan_chunks,
// so every column is computed from the same chunk partition and the same intra-chunk reduction
// order a one-column decode uses.
[[nodiscard]] int gemma4_attention_invariant_chunks(std::int32_t head_dim, std::int32_t q_heads,
                                                    std::int32_t kv_heads);

// Workspace gemma4_attention takes from the arena for any call with at most T query tokens.
// Nonzero only when the grid is too small to fill the device and keys are split across blocks.
// D512 tensor-core splits reserve the context-independent bound before graph capture.
// A D=512 call also reserves one aligned I32 scalar for the value shadow's device-side last key.
// A nonzero plan_chunks (the pinned width-independent plan) widens the narrow-call bound.
// The active device and runtime switches must be selected before sizing/capture.
[[nodiscard]] std::size_t gemma4_attention_workspace_capacity_bytes(std::int32_t head_dim,
                                                                    std::int32_t q_heads,
                                                                    std::int32_t kv_heads,
                                                                    std::int32_t tokens,
                                                                    int plan_chunks = 0);

/**
 * Causal grouped-query attention over a Gemma paged KV cache.
 *
 *   score[j] = scale * dot(q[:,h,i], k[:,kv,j])
 *   out[:,h,i] = softmax(score) * v[:,kv,j]
 *
 * Key j is visible to query position p when j <= p and (window == 0 or p - j < window).
 * Query head h reads KV head floor(h / (Hq/Hkv)). Admitted profiles are D=256 with any
 * positive Hq divisible by Hkv, and D=512 with the same rule. Gemma 4 uses Hq=32, Hkv=16
 * (sliding, window 1024) and Hq=32, Hkv=4 (global, window 0), both with scale 1.
 *
 * q and out are contiguous, disjoint BF16 [D,Hq,T]. positions is contiguous I32 [T]
 * containing nonnegative absolute query positions. window is nonnegative; scale is
 * positive and finite. Output storage must not alias positions or any cache plane.
 *
 * cache follows Gemma4CacheView's plane layout. FP8 is accepted for D512/global (window zero)
 * and for D256 with a nonzero window (the opt-in FP8 sliding ring). With BF16 QK, each FP8 K/V
 * code times its stored FP16 group scale is multiplied in FP32 and rounded to BF16 before use;
 * every D256 FP8 read (decode and tensor-core prefill) uses that BF16 QK. Gemma4QkMode::Fp8 requires
 * a D512 FP8 cache; for T >= 64 it quantizes each query into two independent 256-element
 * E4M3 groups using the cache codec's represented FP16 scales and bounded reciprocal.
 * A zero group uses the codec's zero-row rule; any nonfinite query element poisons
 * its entire group with canonical E4M3 NaNs and unit scale. Cached K codes/scales
 * are consumed directly, without re-encoding. The QK dot is the sum over groups g
 * of dot(Q_codes[g], K_codes[g]) * (Q_scale[g] * K_scale[g]), accumulated in FP32;
 * scale multiplies that score. V retains the BF16 expansion described above.
 * For T < 64, QK uses the BF16 query and expanded K even when FP8 QK is selected.
 * Gemma4ValueSource::Key (no V planes) rebuilds each V row from the cached K codes and scales as
 * Gemma4CacheView describes, rounding it once to BF16 before PV; K and QK are unchanged. It is
 * served by the D=512 decode kernel (query group <= 8) and the tensor-core kernel only.
 *
 * block_table maps absolute key position j to physical page block_table[j/64],
 * slot j%64. Keys beyond the logical table, or in negative/out-of-range physical
 * pages, do not participate in softmax. A query with no visible mapped keys writes
 * an all-zero row. The Op writes all of out and never mutates the cache or inputs.
 *
 * A nonzero cache.v_bf16_pages selects the exact expanded-value route for a D=512 FP8-QK,
 * stored-value, global (window 0) call of at least 64 query rows: before the attention kernel,
 * every logical page whose first key is at or below max(positions[0..T)) is scanned and each
 * mapped key at or below that last key is written as BF16(code x its per-256 FP16 scale); mapped
 * tail slots past it are zero. Last key is reduced on the device and the fill grid is one CTA per
 * logical page, so capture and replay never read positions or page counts back to the host. The
 * shadow shape is [512,64,Hkv,physical_pages] and its storage is caller-owned, capacity-sized and
 * must stay alive across replays. Other routes ignore the plane and keep the pinned in-tile
 * expansion; a call may therefore attach it once for every global layer.
 * Context splitting can change FP32 reduction order; results need not be bit-exact
 * across split selections. A nonzero plan_chunks (gemma4_attention_invariant_chunks of this
 * shape) pins the one-column context split for calls of at most kGemma4InvariantMaxColumns
 * columns, so those calls' columns are bit-identical to a one-column call's; a wider call
 * ignores it.
 *
 * Workspace allocations are scoped to this call; the caller owns the arena storage
 * and must reserve the capacity above on the selected device before capture.
 * Keep device and temporary-switch selection fixed between sizing and capture.
 * All input, output and workspace storage must remain alive until stream work
 * completes, and captured addresses must remain valid for every graph replay.
 * Concurrent calls/replays must not reuse overlapping output or workspace storage.
 */
// Image spans of one prefill call (Gemma 4 vision, design §1.5): a query row inside span [begin, end) also sees every
// key of that span after it, up to window - 1 rows ahead (the window clause of HF's AND(sliding_window, OR(causal,
// blockwise))). Absolute key positions, ascending and disjoint; the call must hold each span whole (a span never
// straddles two prefill calls). Only a sliding D=256 prefill call takes spans (of any width: a call holding spans takes
// the tensor-core kernel, the only one with the mask); global layers and
// every decode/verification call stay causal.
inline constexpr std::int32_t kGemma4AttentionMaxSpans = 64;
struct Gemma4AttentionSpans {
    std::int32_t count = 0;
    std::int32_t begin[kGemma4AttentionMaxSpans] = {};
    std::int32_t end[kGemma4AttentionMaxSpans]   = {};
};

// `spans` (optional, non-empty only for a sliding D=256 prefill call, whatever its width) adds the bidirectional
// visibility inside each span: key j is also visible to the span's query row p when p < j < min(end, p + window).
void gemma4_attention(const Tensor& q, const Gemma4CacheView& cache,
                      const Tensor& positions, int window, float scale,
                      Tensor& out, WorkspaceArena& workspace, cudaStream_t stream,
                      int plan_chunks = 0, const Gemma4AttentionSpans* spans = nullptr);

} // namespace infernix::ops
