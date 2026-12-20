#pragma once

#include "core/tensor.h"
#include "infernix/ops/gemma4_attention.h"
#include "infernix/ops/gemma4_cache.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

// From one full 64-row query tile on, prefill goes through the tensor-core kernel; so does a call of any width holding
// image spans (it alone carries the span mask).
inline constexpr std::int32_t kGemma4AttentionMmaMinTokens = 64;

// Number of query rows in one D=512 tensor-core query tile.
inline constexpr std::int32_t kGemma4AttentionD512TileRows = 64;

// Number of context split-K segments the D=512 tensor-core kernel will use; 1 means the
// single-kernel path. pages <= 0 returns the context-unclamped bound used for workspace
// sizing. INFERNIX_TMP_GEMMA4_ATTN_SPLIT_K is read once before capture: 0 (unset)
// selects the wave-aware heuristic, 1 disables splitting, and 2..13 pins that many
// segments without a context clamp. The same selection sizes the workspace.
int gemma4_attention_mma_d512_segments(std::int32_t tokens, std::int32_t q_heads,
                                       std::int32_t pages, std::int32_t window);

// Number of key chunks per query; 1 means no split and no workspace.
int gemma4_attention_chunks(std::int32_t tokens, std::int32_t kv_heads);

// Diagnostic-only (test/experiment, addendum §9.31): a matching plan override for one SIMT
// attention shape, read once from INFERNIX_TMP_GEMMA4_ATTN_PLAN (`D:QH:KVH:T:CHUNKS:SPLITS`
// entries separated by `;`). On a match the out-parameters are replaced and true is returned;
// on no match or an unset variable they are untouched and false is returned. The variable is
// inert in production, and malformed entries throw rather than silently falling back.
bool gemma4_attention_diagnostic_plan(std::int32_t head_dim, std::int32_t q_heads,
                                      std::int32_t kv_heads, std::int32_t tokens,
                                      int& chunks, int& splits);

// Diagnostic-only launch tracing, read once from INFERNIX_TMP_GEMMA4_ATTN_TRACE (unset or "0":
// off). Prints the selected path, plan, grid and merge rule of every SIMT attention launch.
bool gemma4_attention_diagnostic_trace();

// Widest query group (query heads per KV head) the KV-head-shared D=512 decode kernel serves.
inline constexpr std::int32_t kGemma4DecodeD512MaxGroup = 8;

// True when (head_dim, q_heads, kv_heads) fits the
// KV-head-shared D=512 decode kernel (head_dim 512, group <= kGemma4DecodeD512MaxGroup).
bool gemma4_decode_d512_selected(std::int32_t head_dim, std::int32_t q_heads,
                                 std::int32_t kv_heads);

// Key chunks per query for the KV-head-shared D=512 decode kernel: the largest count whose
// (tokens x kv_heads x chunks) grid fits one wave of resident CTAs on this device, at most
// 128. Depends only on (tokens, kv_heads) and the device, never on the live context, so the
// grid and workspace stay fixed per CUDA-graph capture. 1 means no split and no workspace.
int gemma4_decode_d512_chunks(std::int32_t tokens, std::int32_t kv_heads);

// Chunk count the SIMT decode path (query widths < 64) uses for this shape: the shared
// D=512 kernel's when selected, else gemma4_attention_chunks. A nonzero plan_chunks is a pinned
// width-independent plan (the one-column count) and wins, for the decode/verification widths
// only.
int gemma4_attention_simt_chunks(std::int32_t tokens, std::int32_t q_heads,
                                 std::int32_t kv_heads, std::int32_t head_dim, int plan_chunks = 0);

// KV-head-shared D=512 decode kernel (BF16 or FP8 KV). partial/stats use the layout of
// gemma4_attention_launch with gemma4_decode_d512_chunks parts; plan_chunks pins the one-column
// count (--gemma4-decode-invariant).
void gemma4_attention_decode_d512_launch(const Tensor& q, const Gemma4CacheView& cache,
                                         const Tensor& positions, int window, float scale,
                                         Tensor& out, float* partial, float* partial_stats,
                                         cudaStream_t stream, int plan_chunks = 0);

// Head-group-packed narrow D=512 kernel: rows are (token, head_in_group) pairs of one KV head, so
// K/V are staged once per (KV head, chunk) and the score/PV products run on BF16 tensor cores.
// Same cache storage, rotary, output type and chunk plan as the stock narrow kernel, but a
// different reduction order and a hi+lo BF16 P representation (a labelled fidelity arm, not a
// bit-identical replacement). Selected for widths 1..8 with stored values; the stock kernel keeps
// key-derived values, wider widths and every other geometry.
bool gemma4_decode_d512_packed_supported(const Gemma4CacheView& cache, std::int32_t q_heads,
                                         std::int32_t kv_heads, std::int32_t tokens);
void gemma4_attention_decode_d512_packed_launch(const Tensor& q, const Gemma4CacheView& cache,
                                                const Tensor& positions, int window, float scale,
                                                Tensor& out, float* partial,
                                                float* partial_stats, cudaStream_t stream,
                                                int plan_chunks = 0);

// Diagnostic-only count of packed narrow launches (test seam; no production effect). Tests use it
// to prove the candidate path actually executed rather than inferring it from flags.
std::uint64_t gemma4_attention_packed_launches();

// The stock KV-head-shared decode kernel, i.e. the packed kernel's fallback for unsupported
// geometry. A microbenchmark calls it directly so the two schedules are timed on one cache,
// workspace and chunk plan.
void gemma4_attention_decode_d512_stock_launch(const Tensor& q, const Gemma4CacheView& cache,
                                               const Tensor& positions, int window, float scale,
                                               Tensor& out, float* partial, float* partial_stats,
                                               cudaStream_t stream, int plan_chunks = 0);

// partial is FP32 [D, parts, Hq, T] and stats FP32 [2, parts, Hq, T], unused for parts=1.
// parts is gemma4_attention_chunks for SIMT or gemma4_attention_mma_d512_segments for D512 MMA.
// plan_chunks pins the width-independent decode/verification plan (dropped for wider calls).
void gemma4_attention_launch(const Tensor& q, const Gemma4CacheView& cache,
                             const Tensor& positions, int window, float scale, Tensor& out,
                             float* partial, float* stats, cudaStream_t stream,
                             int plan_chunks = 0, const Gemma4AttentionSpans* spans = nullptr);

// Tensor-core path for wide prefill chunks (D=256 or 512). The D=512 kernel may split the
// context into segments and then needs the same partial/stats workspace as above.
void gemma4_attention_mma_launch(const Tensor& q, const Gemma4CacheView& cache,
                                 const Tensor& positions, int window, float scale, Tensor& out,
                                 float* partial, float* stats, cudaStream_t stream,
                                 const Gemma4AttentionSpans* spans = nullptr);

// Expanded BF16 V shadow prepass for the D512 tensor-core FP8 stored-value route. Writes every
// mapped key at or below max(positions[0..positions.ne[0])) into shadow [512,64,Hkv,physical_pages]
// as the exactly represented BF16 value (gemma4_fp8_expand), and zeroes mapped tail slots past that
// key. `last_key` is a device I32 scalar written by the same call (one fixed CTA), so the fill grid
// depends only on block_table.ne[0] and a captured graph replays without host readback.
std::size_t gemma4_attention_value_shadow_workspace_bytes();
void gemma4_attention_value_shadow_launch(const Tensor& v_codes, const Tensor& v_scales,
                                          const Tensor& block_table, const Tensor& positions,
                                          Tensor& shadow, std::int32_t* last_key,
                                          cudaStream_t stream);

// The D=512 kernel behind gemma4_attention_mma_launch.
void gemma4_attention_mma_d512_launch(const Tensor& q, const Gemma4CacheView& cache,
                                      const Tensor& positions, int window, float scale,
                                      Tensor& out, float* partial, float* partial_stats,
                                      cudaStream_t stream);

// Diagnostic query for the exact D512 specialization selected by the cache and
// QK mode. Call outside capture/timing; occupancy is the CUDA API limit,
// not a measured resident-warp guarantee.
struct Gemma4AttentionD512Resources {
    cudaFuncAttributes attributes{};
    std::size_t dynamic_shared_bytes = 0;
    int threads = 0;
    int active_blocks_per_sm = 0;
};
Gemma4AttentionD512Resources gemma4_attention_mma_d512_resources(const Gemma4CacheView& cache);

} // namespace infernix::ops::detail
