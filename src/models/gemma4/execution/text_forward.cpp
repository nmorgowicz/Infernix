#include "models/gemma4/execution/text_forward.h"

#include "core/graph_timing.h"
#include "core/phase_timing.h"

#include "models/gemma4/execution/projection.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/gemma4_attention.h"
#include "infernix/ops/gemma4_qkv_prep.h"
#include "infernix/ops/gemma4_ring_copy.h"
#include "infernix/ops/gemma4_residual_norm.h"
#include "infernix/ops/geglu.h"
#include "infernix/ops/logit_softcap.h"
#include "infernix/ops/rmsnorm.h"
#include "models/gemma4/execution/gpu_moe_block.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::gemma4 {
namespace {

constexpr std::size_t kAllocations = 18;
constexpr std::size_t kAlignment = 256;

std::size_t add_bytes(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::overflow_error("Gemma4 forward: workspace size overflow");
    }
    return a + b;
}

std::size_t multiply_bytes(std::size_t a, std::size_t b) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("Gemma4 forward: workspace size overflow");
    }
    return a * b;
}

void require_matrix(const Weight& weight, int rows, int cols, const char* name) {
    if (weight.n != rows || weight.k != cols) {
        throw std::invalid_argument(std::string("gemma4_layer: ") + name + " must be [" +
                                    std::to_string(rows) + "," + std::to_string(cols) + "]");
    }
}

} // namespace

Weight bf16_matrix(const void* data, int rows, int cols) {
    Weight weight;
    weight.qtype = QType::BF16;
    weight.layout = QuantLayout::Contiguous;
    weight.qdata = data;
    weight.n = rows;
    weight.k = cols;
    weight.ndim = 2;
    weight.shape[0] = rows;
    weight.shape[1] = cols;
    return weight;
}

std::size_t gemma4_layer_workspace_bytes(const Gemma4LayerWeights& weights, int tokens) {
    if (tokens <= 0 || weights.q_heads <= 0 || weights.kv_heads <= 0 || weights.head_dim <= 0 ||
        weights.hidden <= 0 || weights.intermediate <= 0) {
        throw std::invalid_argument("Gemma4 forward: workspace extents must be positive");
    }
    const auto q = static_cast<std::size_t>(weights.q_heads) * weights.head_dim;
    const auto k = static_cast<std::size_t>(weights.kv_heads) * weights.head_dim;
    const auto h = static_cast<std::size_t>(weights.hidden);
    const auto inter = static_cast<std::size_t>(weights.intermediate);
    // qkv (the sliding upper bound), qn, attention; hidden_n, projected; gate_up, activated.
    const auto elements = add_bytes(add_bytes(3 * q, 2 * k), add_bytes(2 * h, 3 * inter));
    auto down_scratch = projection_bytes(weights.down, weights.down_ggml, weights.down_policy, tokens, weights.q5_routes);
    if (ops::allows_a8(weights.down_policy)) {
        // GeGLU's ready codes/scales stay live while linear_a8_ready takes its own scratch.
        down_scratch = add_bytes(down_scratch, down_a8_bytes(weights.intermediate, tokens));
    }
    const auto scratch = std::max({projection_bytes(weights.qkv, weights.qkv_ggml, weights.qkv_policy, tokens,
                                                    weights.q5_routes),
                                   projection_bytes(weights.o_proj, weights.o_ggml, weights.o_policy, tokens,
                                                    weights.q5_routes),
                                   projection_bytes(weights.gate_up, weights.gate_up_ggml, weights.gate_up_policy,
                                                    tokens, weights.q5_routes),
                                   down_scratch,
                                   ops::gemma4_attention_workspace_capacity_bytes(
                                       weights.head_dim, weights.q_heads, weights.kv_heads, tokens,
                                       weights.decode_invariant
                                           ? ops::gemma4_attention_invariant_chunks(
                                                 weights.head_dim, weights.q_heads, weights.kv_heads)
                                           : 0)});
    return add_bytes(add_bytes(multiply_bytes(elements, static_cast<std::size_t>(tokens) * 2), scratch),
                     kAllocations * kAlignment);
}

std::size_t gemma4_logits_workspace_bytes(const Weight& output_head, int tokens) {
    if (tokens <= 0 || output_head.k <= 0) {
        throw std::invalid_argument("Gemma4 logits: workspace extents must be positive");
    }
    return add_bytes(add_bytes(multiply_bytes(static_cast<std::size_t>(output_head.k),
                                              static_cast<std::size_t>(tokens) * 2),
                                projection_bytes(output_head, ops::LinearPolicy::A16Only, tokens)),
                     2 * kAlignment);
}

namespace {

// hidden_n is rmsnorm(x,input_norm) on entry. The FFN tail leaves the next layer's input norm
// there when next_input_norm is present; otherwise it is scratch.
void layer_body(Tensor& x, Tensor& hidden_n, const Gemma4LayerWeights& weights,
                const void* next_input_norm, const Tensor& positions,
                const ops::Gemma4CacheView& cache, ops::Fp8RowCublasContext& gemm,
                WorkspaceArena& workspace, cudaStream_t stream, bool kv_only,
                const Gemma4RingStage* stage = nullptr,
                gpu::BlockWorkspace* moe_workspace = nullptr,
                const Gemma4StageObserver* trace = nullptr,
                std::uint32_t layer_index = 0, bool hf_two_round_geglu = false,
                const Gemma4RouteObserver* route_observer = nullptr,
                const gpu::OffloadPlan* offload = nullptr,
                const ops::Gemma4AttentionSpans* spans = nullptr,
                const Gemma4RouteSnapshot* route_snapshot = nullptr) {
    const int tokens = x.ne[1];
    const int hidden = weights.hidden;
    const int dim = weights.head_dim;
    const int q_rows = weights.q_heads * dim;
    const int k_rows = weights.kv_heads * dim;
    const int inter = weights.intermediate;
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] != hidden || tokens <= 0 ||
        x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("gemma4_layer: x must be contiguous BF16 [hidden,T]");
    }
    const int qkv_rows = q_rows + (weights.global_layer ? 1 : 2) * k_rows;
    auto emit = [&](std::string_view name, const Tensor& values) {
        if (trace != nullptr) { (*trace)(layer_index, name, values); }
    };
    emit("input", x);
    require_matrix(weights.qkv, qkv_rows, hidden, "qkv");
    require_matrix(weights.o_proj, hidden, q_rows, "o_proj");
    require_matrix(weights.gate_up, 2 * inter, hidden, "gate_up");
    require_matrix(weights.down, hidden, inter, "down");

    auto qkv = workspace.alloc(DType::BF16, {qkv_rows, tokens});
    auto qn = workspace.alloc(DType::BF16, {q_rows, tokens});

    core::phase_enter(core::Phase::kAttention, stream);
    core::graph_timing_mark_custom(core::GraphPhase::kAttnProjection, true, stream);
    project(hidden_n, weights.qkv, weights.qkv_ggml, weights.qkv_policy, qkv, gemm, workspace, stream,
            weights.q5_routes, weights.decode_invariant, weights.q4_a8_unsplit);
    core::graph_timing_mark_custom(core::GraphPhase::kAttnProjection, false, stream);
    emit("qkv_projection", qkv);
    Tensor qn_heads(qn.data, DType::BF16, {dim, weights.q_heads, tokens});
    // A prompt call too wide for the persistent ring runs on the staging ring: window rows in, the call's
    // rows appended and attended there, the persistent ring's share of them copied back.
    const bool staged = stage != nullptr && !weights.global_layer && weights.window > 1 &&
                        tokens + (weights.window - 1) > stage->persistent_rows;
    const ops::Gemma4CacheView& kv = staged ? stage->staging : cache;
    core::graph_timing_mark_custom(core::GraphPhase::kAttnPrep, true, stream);
    if (staged) {
        ops::gemma4_ring_copy(cache, stage->staging, positions, ops::Gemma4RingCopyRows::Window, tokens,
                              weights.window - 1, stage->persistent_rows, stream);
    }
    ops::gemma4_qkv_prep(qkv, norm_weight(weights.q_norm, dim), norm_weight(weights.k_norm, dim),
                         positions, weights.rotary_dim, weights.rope_theta, weights.rms_eps,
                         weights.global_layer, qn_heads, kv, stream);
    emit("q_norm_rope", qn);
    if (staged) {
        ops::gemma4_ring_copy(stage->staging, cache, positions, ops::Gemma4RingCopyRows::Tail, tokens,
                              weights.window - 1, stage->persistent_rows, stream);
    }
    core::graph_timing_mark_custom(core::GraphPhase::kAttnPrep, false, stream);
    if (kv_only) {
        core::phase_tick(core::Phase::kAttention, stream);
        return; // the layer's K/V is written; nothing downstream reads its output
    }
    auto attn = workspace.alloc(DType::BF16, {q_rows, tokens});
    auto projected = workspace.alloc(DType::BF16, {hidden, tokens});
    Tensor attn_heads(attn.data, DType::BF16, {dim, weights.q_heads, tokens});
    // --gemma4-decode-invariant: a decode/verification call keeps the one-column context split, so
    // its columns are bit-identical to a one-column decode; a prompt call passes 0 and dispatches.
    const int plan_chunks =
        weights.decode_invariant && tokens <= ops::kGemma4InvariantMaxColumns
            ? ops::gemma4_attention_invariant_chunks(dim, weights.q_heads, weights.kv_heads)
            : 0;
    const auto attention_phase = weights.global_layer ? core::GraphPhase::kAttnGlobal
                                                      : core::GraphPhase::kAttnSliding;
    core::graph_timing_mark_custom(attention_phase, true, stream);
    ops::gemma4_attention(qn_heads, kv, positions, weights.window, 1.0f, attn_heads,
                          workspace, stream, plan_chunks,
                          !weights.global_layer && spans != nullptr && spans->count != 0 ? spans : nullptr);
    core::graph_timing_mark_custom(attention_phase, false, stream);
    emit("attention", attn);
    core::phase_tick(core::Phase::kAttention, stream);
    core::phase_enter(core::Phase::kOProj, stream);
    project(attn, weights.o_proj, weights.o_ggml, weights.o_policy, projected, gemm, workspace, stream,
            weights.q5_routes, weights.decode_invariant, weights.q4_a8_unsplit);
    emit("o_proj", projected);
    core::phase_tick(core::Phase::kOProj, stream);
    if (weights.moe) {
        if (moe_workspace == nullptr || !moe_workspace->prepared()) {
            throw std::invalid_argument("gemma4_layer: the 26B MoE block workspace is not prepared");
        }
        // The block starts from the post-attention residual, computes its own pre-FFN norms and
        // returns the complete layer output (HF boundaries). The next layer's input norm is computed
        // by gemma4_layers, because the block's tail writes the layer output directly.
        ops::gemma4_residual_norm(projected, norm_weight(weights.post_attn_norm, hidden), 1.0f,
                                  nullptr, weights.rms_eps, x, nullptr, stream);
        emit("post_attention_residual", x);
        gpu::moe_block_forward(weights.moe->geometry, weights.moe->bank, weights.moe->block,
                               static_cast<const std::uint16_t*>(x.data),
                               static_cast<std::uint16_t*>(x.data), *moe_workspace,
                               hf_two_round_geglu ? ops::canon::GateFunction::kGegluTanhTwoRound
                                                  : ops::canon::GateFunction::kGegluTanh,
                               stream,
                               ops::gemma4_moe::Traversal::k64, gpu::DenseRoute::kRegistered,
                               tokens, offload);
        if (route_snapshot != nullptr && route_snapshot->slab != nullptr &&
            route_snapshot->stride >= static_cast<std::uint32_t>(tokens) *
                                          static_cast<std::uint32_t>(ops::gemma4_moe::kRouterTopK)) {
            // Diagnostic only (INFERNIX_MM_ROUTE_SNAPSHOT): one D2D copy of this layer's routed ids
            // into its slab slot, ordered after the router on this stream. A captured graph carries
            // it as an ordinary memcpy node; nothing is allocated or synchronized here.
            const std::size_t ids = static_cast<std::size_t>(tokens) *
                                    static_cast<std::size_t>(ops::gemma4_moe::kRouterTopK);
            const cudaError_t status = cudaMemcpyAsync(
                route_snapshot->slab + static_cast<std::size_t>(layer_index) * route_snapshot->stride,
                const_cast<std::uint32_t*>(moe_workspace->router_ids()), ids * sizeof(std::uint32_t),
                cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("gemma4_layer: route snapshot copy failed: ") +
                                         cudaGetErrorString(status));
            }
        }
        if (trace != nullptr) {
            const auto columns = tokens;
            auto stage = [&](const void* data, DType dtype, int rows) {
                return Tensor(const_cast<void*>(data), dtype, {rows, columns});
            };
            const auto& ws = *moe_workspace;
            const auto h = static_cast<int>(weights.moe->geometry.hidden);
            const auto experts = static_cast<int>(weights.moe->geometry.experts);
            const auto dense = static_cast<int>(weights.moe->block.dense_intermediate);
            const auto slots = 8;
            emit("pre_ffn_norm", stage(ws.pre_norm(), DType::BF16, h));
            emit("router_normalized", stage(ws.router_normalized(), DType::FP32, h));
            emit("router_logits", stage(ws.router_logits(), DType::FP32, experts));
            emit("router_ids", stage(ws.router_ids(), DType::I32, slots));
            emit("router_weights", stage(ws.router_weights(), DType::FP32, slots));
            emit("expert_input", stage(ws.expert_input(), DType::BF16, h));
            emit("dense_gate", stage(ws.dense_gate_values(), DType::BF16, dense));
            emit("dense_up", stage(ws.dense_up_values(), DType::BF16, dense));
            emit("dense_middle", stage(ws.dense_middle(), DType::BF16, dense));
            emit("dense_out", stage(ws.dense_out(), DType::BF16, h));
            emit("h1", stage(ws.h1(), DType::BF16, h));
            emit("expert_outputs", stage(ws.expert_outputs(), DType::BF16, h * slots));
            emit("moe_out", stage(ws.moe_out(), DType::BF16, h));
            emit("h2", stage(ws.h2(), DType::BF16, h));
            emit("mixed", stage(ws.mixed(), DType::FP32, h));
            emit("final_norm", stage(ws.final_norm(), DType::BF16, h));
            emit("output", x);
        }
        if (route_observer != nullptr) {
            (*route_observer)(layer_index, static_cast<std::uint32_t>(weights.moe->geometry.experts),
                              moe_workspace->router_ids(), static_cast<std::uint32_t>(tokens));
        }
        return;
    }
    core::phase_enter(core::Phase::kMoeDense, stream);
    const Tensor pre_ff_norm = norm_weight(weights.pre_ff_norm, hidden);
    ops::gemma4_residual_norm(projected, norm_weight(weights.post_attn_norm, hidden), 1.0f,
                              &pre_ff_norm, weights.rms_eps, x, &hidden_n, stream);
    emit("post_attention_residual", x);
    emit("pre_ffn_norm", hidden_n);

    auto gate_up = workspace.alloc(DType::BF16, {2 * inter, tokens});
    project(hidden_n, weights.gate_up, weights.gate_up_ggml, weights.gate_up_policy, gate_up, gemm, workspace,
            stream, weights.q5_routes, weights.decode_invariant, weights.q4_a8_unsplit);
    const Tensor gate = gate_up.slice(0, 0, inter);
    const Tensor up = gate_up.slice(0, inter, inter);
    auto activated = workspace.alloc(DType::BF16, {inter, tokens});
    // --gemma4-decode-invariant takes the projected (policy-bearing) call at the decode widths, so an
    // FP8 down projection cannot slip onto an A8 ready-activation route there.
    const bool invariant_down = weights.decode_invariant && tokens <= kDecodeInvariantMaxColumns;
    const bool fused_down =
        !invariant_down && !weights.down_ggml.active() &&
        ops::linear_takes_a8_ready(weights.down, tokens, weights.down_policy);
    const DownA8 down_codes = fused_down ? prepare_down_a8(workspace, inter, tokens) : DownA8{};
    ops::geglu(gate, up, activated, stream, down_codes.codes, down_codes.scales,
               hf_two_round_geglu ? ops::GegluVariant::kHfTwoRound : ops::GegluVariant::kTanh);
    if (fused_down) {
        project_down_ready(activated, weights.down, weights.down_policy, projected, down_codes,
                           gemm, workspace, stream, weights.q4_a8_unsplit);
    } else {
        project(activated, weights.down, weights.down_ggml, weights.down_policy, projected, gemm, workspace,
                stream, weights.q5_routes, weights.decode_invariant, weights.q4_a8_unsplit);
    }
    core::phase_tick(core::Phase::kMoeDense, stream);
    core::phase_enter(core::Phase::kTail, stream);
    const Tensor next_norm = norm_weight(next_input_norm, hidden);
    ops::gemma4_residual_norm(projected, norm_weight(weights.post_ff_norm, hidden),
                              weights.layer_scalar,
                              next_input_norm != nullptr ? &next_norm : nullptr, weights.rms_eps, x,
                              next_input_norm != nullptr ? &hidden_n : nullptr, stream);
    core::phase_tick(core::Phase::kTail, stream);
}

} // namespace

void gemma4_layer(Tensor& x, const Gemma4LayerWeights& weights, const Tensor& positions,
                  const ops::Gemma4CacheView& cache, ops::Fp8RowCublasContext& gemm,
                  WorkspaceArena& workspace, cudaStream_t stream,
                  gpu::BlockWorkspace* moe_workspace,
                  const Gemma4StageObserver* stage_observer, std::uint32_t layer_index,
                  bool hf_two_round_geglu, const Gemma4RouteObserver* route_observer,
                  const gpu::OffloadPlan* offload, const Gemma4RouteSnapshot* route_snapshot) {
    auto scope = workspace.scope();
    core::GraphLayerScope graph_layer(static_cast<int>(layer_index));
    auto hidden_n = workspace.alloc(DType::BF16, {weights.hidden, x.ne[1]});
    ops::rmsnorm(x, norm_weight(weights.input_norm, weights.hidden), weights.rms_eps, false,
                 hidden_n, stream);
    if (stage_observer != nullptr) { (*stage_observer)(layer_index, "input_norm", hidden_n); }
    layer_body(x, hidden_n, weights, nullptr, positions, cache, gemm, workspace, stream, false,
               nullptr, moe_workspace, stage_observer, layer_index, hf_two_round_geglu,
               route_observer, offload, nullptr, route_snapshot);
}

void gemma4_layers(const Tensor& ids, Tensor& hidden, const Gemma4Embedding& token_embedding,
                   std::span<const Gemma4LayerWeights> layers,
                   std::span<const Gemma4CacheLayer> caches, const Tensor& positions,
                   ops::Fp8RowCublasContext& gemm, WorkspaceArena& workspace, cudaStream_t stream,
                   bool final_hidden, const Gemma4RingStage* stage,
                   gpu::BlockWorkspace* moe_workspace, const Gemma4LayerObserver* observer,
                   const Gemma4StageObserver* stage_observer,
                   bool hf_two_round_geglu, const Gemma4RouteObserver* route_observer,
                   const gpu::OffloadPlan* offload, const Gemma4ImageRows* images,
                   const Gemma4RouteSnapshot* route_snapshot) {
    if (layers.size() != caches.size()) {
        throw std::invalid_argument("gemma4_layers: one cache per layer");
    }
    // The arena grow (a cudaMalloc on a fresh pass) is setup, not embed time: keep it outside the
    // span so a synchronous allocation cannot be reported as device work.
    auto scope = workspace.scope();
    auto hidden_n = layers.empty() ? Tensor{} : workspace.alloc(DType::BF16, {hidden.ne[0], hidden.ne[1]});
    core::phase_enter(core::Phase::kEmbedNorm, stream);
    ops::embedding(ids, token_embedding.table, token_embedding.scale, hidden, stream);
    if (images != nullptr) {
        const auto row_bytes = static_cast<std::size_t>(hidden.ne[0]) * 2;
        for (const Gemma4ImageRows::Run& run : images->runs) {
            if (run.column < 0 || run.count <= 0 || run.column + run.count > hidden.ne[1] || run.rows == nullptr) {
                throw std::invalid_argument("gemma4_layers: an image run lies outside the call's columns");
            }
            const cudaError_t status = cudaMemcpyAsync(
                static_cast<std::byte*>(hidden.data) + static_cast<std::size_t>(run.column) * row_bytes, run.rows,
                static_cast<std::size_t>(run.count) * row_bytes, cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("gemma4_layers: placing image rows failed: ") +
                                         cudaGetErrorString(status));
            }
        }
    }
    if (layers.empty()) {
        core::phase_tick(core::Phase::kEmbedNorm, stream);
        return;
    }
    ops::rmsnorm(hidden, norm_weight(layers[0].input_norm, hidden.ne[0]), layers[0].rms_eps, false,
                 hidden_n, stream);
    core::phase_tick(core::Phase::kEmbedNorm, stream);
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        auto layer_scope = workspace.scope();
        // The phase brackets carry no layer identity of their own; this scope gives the dev graph
        // marker its sampled layer (inert unless INFERNIX_GRAPH_TIMING is set).
        core::GraphLayerScope graph_layer(static_cast<int>(layer));
        const bool last = layer + 1 == layers.size();
        const void* next = last ? nullptr : layers[layer + 1].input_norm;
        if (stage_observer != nullptr) {
            (*stage_observer)(static_cast<std::uint32_t>(layer), "input_norm", hidden_n);
        }
        layer_body(hidden, hidden_n, layers[layer], next, positions, caches[layer], gemm,
                   workspace, stream, last && !final_hidden, stage, moe_workspace, stage_observer,
                   static_cast<std::uint32_t>(layer), hf_two_round_geglu, route_observer,
                   offload == nullptr ? nullptr : &offload[layer],
                   images == nullptr ? nullptr : &images->spans, route_snapshot);
        if (layers[layer].moe && !last) {
            // The routed block writes the layer output directly, so the fused dense tail could not
            // pre-compute the next layer's input norm. Compute the same rmsnorm here.
            ops::rmsnorm(hidden, norm_weight(layers[layer + 1].input_norm, hidden.ne[0]),
                         layers[layer + 1].rms_eps, false, hidden_n, stream);
        } else if (layers[layer].moe) {
            // Last layer: hidden_n is dead.
        }
        if (layers[layer].moe) { core::phase_tick(core::Phase::kTail, stream); }
        if (observer != nullptr) { (*observer)(static_cast<std::uint32_t>(layer), hidden); }
    }
}

void gemma4_logits(const Tensor& hidden, Tensor& logits, const void* final_norm,
                   const Weight& output_head, float softcap, float rms_eps,
                   ops::Fp8RowCublasContext& gemm, WorkspaceArena& workspace, cudaStream_t stream,
                   bool decode_invariant, ops::LinearRoutes routes) {
    if (hidden.ne[1] != logits.ne[1]) {
        throw std::invalid_argument("gemma4_logits: one logits column per hidden column");
    }
    if (output_head.n != logits.ne[0] || output_head.k != hidden.ne[0]) {
        throw std::invalid_argument("gemma4_logits: output head must be [vocab,hidden]");
    }
    auto scope = workspace.scope();
    auto normed = workspace.alloc(DType::BF16, {hidden.ne[0], hidden.ne[1]});
    ops::rmsnorm(hidden, norm_weight(final_norm, hidden.ne[0]), rms_eps, false, normed, stream);
    project(normed, output_head, ops::LinearPolicy::A16Only, logits, gemm, workspace, stream,
            routes, decode_invariant);
    ops::logit_softcap(logits, softcap, stream);
}

void gemma4_prefill(const Tensor& ids, Tensor& hidden, Tensor& logits,
                    const Gemma4Embedding& token_embedding, const void* final_norm,
                    const Weight& output_head, float softcap, float rms_eps,
                    std::span<const Gemma4LayerWeights> layers,
                    std::span<const Gemma4CacheLayer> caches, const Tensor& positions,
                    ops::Fp8RowCublasContext& gemm, WorkspaceArena& workspace, cudaStream_t stream,
                    gpu::BlockWorkspace* moe_workspace) {
    gemma4_layers(ids, hidden, token_embedding, layers, caches, positions, gemm, workspace, stream,
                  true, nullptr, moe_workspace);
    gemma4_logits(hidden, logits, final_norm, output_head, softcap, rms_eps, gemm, workspace, stream);
}

} // namespace infernix::models::gemma4
