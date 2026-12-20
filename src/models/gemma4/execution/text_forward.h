#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/fp8_row_cublas.h"
#include "infernix/ops/gemma4_attention.h"
#include "infernix/ops/gemma4_cache.h"
#include "infernix/ops/linear.h"
#include "models/gemma4/execution/gpu_moe_block.h"
#include "models/gemma4/execution/projection.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <string_view>

namespace infernix::models::gemma4 {

// Contiguous BF16 matrix [rows, cols] stored with K fastest: index = k + cols * n.
[[nodiscard]] Weight bf16_matrix(const void* data, int rows, int cols);

struct Gemma4MoeWeights {
    Gemma4ExpertBankGeometry geometry;
    // Device base of the resident suffix [host.experts, geometry.experts), records counting from 0.
    const std::byte* bank = nullptr;
    gpu::HostExpertPlan host; // experts == 0: every expert is resident (bit-identical default)
    gpu::BlockWeights block;
};

// One Gemma 4 text block. x is contiguous BF16 [hidden, T] and is updated in place.
// qkv holds query rows, then key rows, then (sliding layers only) value rows;
// gate_up holds gate rows, then up rows. Policies are the artifact's input permissions. A projection
// stored as GGUF blocks has an active *_ggml (its Weight then only describes [N,K]).
struct Gemma4LayerWeights {
    const void* input_norm = nullptr;
    Weight qkv;
    const void* q_norm = nullptr;
    const void* k_norm = nullptr;
    Weight o_proj;
    const void* post_attn_norm = nullptr;
    const void* pre_ff_norm = nullptr;
    Weight gate_up;
    Weight down;
    ops::LinearPolicy qkv_policy = ops::LinearPolicy::A16Only;
    ops::LinearPolicy o_policy = ops::LinearPolicy::A16Only;
    ops::LinearPolicy gate_up_policy = ops::LinearPolicy::A16Only;
    ops::LinearPolicy down_policy = ops::LinearPolicy::A16Only;
    // --gemma4-q5-prefill (q5_prefill_routes): the route flag of this layer's native Q5 projections at 64 or more
    // columns; Exact is the stored-code A16 default.
    ops::LinearRoutes q5_routes = ops::LinearRoutes::Exact;
    // --gemma4-decode-invariant: this layer's row-scaled FP8 projections of at most
    // kDecodeInvariantMaxColumns columns take their registered column-invariant A16 route, and its
    // narrow attention calls pin the one-column context split, so a K-column verification computes
    // a column exactly as a one-column decode does.
    bool decode_invariant = false;
    // The width-invariant unsplit Q4 A8 trunk prefill schedule (false only with --gemma4-q4-a8-split-k on).
    bool q4_a8_unsplit = false;

    GgmlProjection qkv_ggml;
    GgmlProjection o_ggml;
    GgmlProjection gate_up_ggml;
    GgmlProjection down_ggml;
    const void* post_ff_norm = nullptr;
    float layer_scalar = 1.0f;
    int hidden = 0;
    int intermediate = 0;
    int head_dim = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int window = 0;
    int rotary_dim = 0;
    float rope_theta = 10000.0f;
    float rms_eps = 1.0e-6f;
    bool global_layer = false;
    // 26B-A4B only: the routed-expert block replaces the dense FFN tail of this layer. The device
    // bank pointer, router/norm tensors and resolved bank geometry are fixed at load time; the
    // caller-owned workspace is shared by every MoE layer of one Program.
    std::optional<Gemma4MoeWeights> moe;
};

// A test/diagnostic observer of named intermediate tensors. Values are device-resident views;
// the callback must consume or copy them before it returns. Never set on a captured graph path.
using Gemma4StageObserver =
    std::function<void(std::uint32_t, std::string_view, const Tensor&)>;

// A test/diagnostic observer of one MoE layer's actual top-k router ids. `ids` is the device
// workspace's [columns, slots] array in slot order; the callback must copy it before the next
// layer reuses the workspace. Never set on a captured graph path.
using Gemma4RouteObserver = std::function<void(std::uint32_t layer, std::uint32_t experts,
                                               const std::uint32_t* ids, std::uint32_t columns)>;

// Diagnostic only, set by INFERNIX_MM_ROUTE_SNAPSHOT=1 on a verification call: a device sink that
// receives a copy of each MoE layer's routed ids right after the router. The copy is one device-to-
// device memcpy node on the caller's stream, so it is legal inside a captured round and adds no host
// work; the caller reads the slab after the round's own synchronization. Null on every ordinary
// path (no allocation, no graph node).
struct Gemma4RouteSnapshot {
    std::uint32_t* slab = nullptr; // [layers][stride] u32
    std::uint32_t stride = 0;      // id words reserved per layer (>= columns * kRouterTopK)
};

void gemma4_layer(Tensor& x, const Gemma4LayerWeights& weights, const Tensor& positions,
                  const ops::Gemma4CacheView& cache, ops::Fp8RowCublasContext& gemm,
                  WorkspaceArena& workspace, cudaStream_t stream,
                  gpu::BlockWorkspace* moe_workspace = nullptr,
                  const Gemma4StageObserver* stage_observer = nullptr,
                  std::uint32_t layer_index = 0, bool hf_two_round_geglu = false,
                  const Gemma4RouteObserver* route_observer = nullptr,
                  const gpu::OffloadPlan* offload = nullptr,
                  const Gemma4RouteSnapshot* route_snapshot = nullptr);

// Complete arena capacity for every positive column count up to tokens, including native BF16
// projection scratch, ready-A8 producer storage and the attention context-split bound. Geometry-only
// Weight descriptors suffice; attention sizing requires the selected device and runtime switches.
[[nodiscard]] std::size_t gemma4_layer_workspace_bytes(const Gemma4LayerWeights& weights, int tokens);
[[nodiscard]] std::size_t gemma4_logits_workspace_bytes(const Weight& output_head, int tokens);

// The gather multiplies rows by this BF16-valued factor: one for prescaled stored rows,
// sqrt(hidden) when the output head shares the unscaled table.
struct Gemma4Embedding {
    Weight table;
    float scale = 1.0f;
};

using Gemma4CacheLayer = ops::Gemma4CacheView;

// The shared one-layer staging ring of a persistent sliding ring smaller than chunk + window - 1 rows.
// A sliding layer's prompt call of more than persistent_rows - (window - 1) tokens cannot run on its persistent
// ring (the chunk's own rows would overwrite window rows it still attends to), so it runs on `staging`, a
// ring of the layout the unstaged engine used: the window rows before the call are copied in from the
// persistent ring, the call appends and attends there, and the rows the persistent ring keeps (the last
// persistent_rows positions) are copied back. All bytes are copied, never re-encoded, so the call's
// arithmetic is the unstaged ring's. Narrower calls (decode, MTP rounds, short prompt tails) use the
// persistent ring directly.
struct Gemma4RingStage {
    ops::Gemma4CacheView staging;
    int persistent_rows = 0;
};

// A prefill call's image rows (Gemma 4 vision, design §1.3/§1.5). Soft-token rows replace the embedding of their
// placeholder columns as they are (not scaled by sqrt(hidden)); the sliding layers' attention sees `spans`
// bidirectionally (absolute positions); global layers stay causal. Only a prompt call holds one: decode,
// verification and drafting pass none.
struct Gemma4ImageRows {
    struct Run {
        std::int32_t column = 0; // first column of the call the rows replace
        std::int32_t count  = 0;
        const void* rows    = nullptr; // device BF16 [hidden, count]
    };
    std::span<const Run> runs;
    ops::Gemma4AttentionSpans spans;
};

// A test/diagnostic observer of one layer's output residual. Never set on a captured graph path.
using Gemma4LayerObserver = std::function<void(std::uint32_t, const Tensor&)>;

// Embed ids into hidden [hidden,T] and run every layer, appending K/V at positions. With
// final_hidden == false the last layer only writes its K/V (projection, norm, rope and cache append):
// its attention, output projection and FFN are skipped, and hidden is then not the model's final
// hidden state. Every layer's K/V is identical either way, because a layer's K/V depends only on the
// layer below it. The caller must not read hidden afterwards. `stage` (optional) is the shared staging
// ring of a smaller persistent sliding ring; prompt positions must then be contiguous from positions[0].
// `images` (optional) holds the call's whole image spans.
void gemma4_layers(const Tensor& ids, Tensor& hidden, const Gemma4Embedding& token_embedding,
                   std::span<const Gemma4LayerWeights> layers,
                   std::span<const Gemma4CacheLayer> caches, const Tensor& positions,
                   ops::Fp8RowCublasContext& gemm, WorkspaceArena& workspace, cudaStream_t stream,
                   bool final_hidden = true, const Gemma4RingStage* stage = nullptr,
                   gpu::BlockWorkspace* moe_workspace = nullptr,
                   const Gemma4LayerObserver* observer = nullptr,
                   const Gemma4StageObserver* stage_observer = nullptr,
                   bool hf_two_round_geglu = false,
                   const Gemma4RouteObserver* route_observer = nullptr,
                   const gpu::OffloadPlan* offload = nullptr,
                   const Gemma4ImageRows* images = nullptr,
                   const Gemma4RouteSnapshot* route_snapshot = nullptr);

// Final norm, A16-only output head and logit softcap for hidden [hidden,C] into logits [vocab,C].
// hidden is not modified. The Gemma FP8 vocabulary projection writes BF16 logits. decode_invariant
// puts a call of at most kDecodeInvariantMaxColumns columns on the head's registered column-invariant
// route, as the layer projections do (--gemma4-decode-invariant).
void gemma4_logits(const Tensor& hidden, Tensor& logits, const void* final_norm,
                   const Weight& output_head, float softcap, float rms_eps,
                   ops::Fp8RowCublasContext& gemm, WorkspaceArena& workspace, cudaStream_t stream,
                   bool decode_invariant = false, ops::LinearRoutes routes = ops::LinearRoutes::Exact);

// Embed, run every layer, final norm, output head, then logit softcap.
// hidden and logits are caller storage, [hidden,T] and [vocab,T].
void gemma4_prefill(const Tensor& ids, Tensor& hidden, Tensor& logits,
                    const Gemma4Embedding& token_embedding, const void* final_norm,
                    const Weight& output_head, float softcap, float rms_eps,
                    std::span<const Gemma4LayerWeights> layers,
                    std::span<const Gemma4CacheLayer> caches, const Tensor& positions,
                    ops::Fp8RowCublasContext& gemm, WorkspaceArena& workspace, cudaStream_t stream,
                    gpu::BlockWorkspace* moe_workspace = nullptr);

} // namespace infernix::models::gemma4
