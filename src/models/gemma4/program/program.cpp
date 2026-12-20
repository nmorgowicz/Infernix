#include "models/gemma4/program/program.h"

#include "artifact/gemma4_moe_binding.h"
#include "models/gemma4/execution/layer_bank.h"

#include "core/arena.h"
#include "core/phase_timing.h"
#include "core/graph_timing.h"
#include "core/decode_graph.h"
#include "core/startup.h"
#include "core/vram_budget.h"
#include "models/gemma4/execution/gpu_moe_block.h"
#include "models/gemma4/execution/parameters.h"
#include "models/gemma4/program/kv_layout.h"
#include "models/gemma4/program/mtp_adaptive.h"
#include "infernix/types.h"
#include "models/gemma4/execution/draft_forward.h"
#include "models/gemma4/execution/projection.h"
#include "models/gemma4/execution/text_forward.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/fp8_row_cublas.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/target_logprobs.h"
#include "infernix/ops/top_logprobs.h"
#include "models/gemma4/execution/vision_offload.h"
#include "models/gemma4/execution/vision_tower.h"
#include "models/gemma4/execution/vision_weights.h"
#include "models/gemma4/program/image_spans.h"
#include "models/gemma4/program/prefix/layout_identity.h"
#include "models/gemma4/program/prefix/prefix_cache.h"
#include "models/gemma4/program/prefix/state_image.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/memory_plan.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::gemma4 {
namespace pc = runtime::prefix_cache;
namespace {
constexpr std::uint32_t kPage = ops::kGemma4KvPageTokens;
constexpr int kScoreTile = 128;
constexpr std::array<std::uint32_t, 7> kGraphWidths{32, 64, 128, 256, 512, 1024, 2048};
constexpr std::uint64_t kGraphGuardMargin = 256ULL << 20;
// The driver state a graph set holds: about 2.25 MiB per graph measured (18 MiB for 8 graphs, 14 MiB for 6).
constexpr std::uint64_t kGraphAllowance = 64ULL << 20;
// The same per adaptive-drafting graph (a draft step or a verify width), conservatively rounded up; the measured use is
// in the evidence (docs/gemma4-guide.md).
constexpr std::uint64_t kAdaptiveGraphAllowance = 3ULL << 20;
// The FP8 sliding ring's kernels bring in about 2 MiB at their first launch, whatever the chunk, with or without CUDA
// graphs (measured 2026-11-26: the graphs-off process grows by that much on its first requests, a graphs-on start inside
// prepare_graphs' warm launches, where the graph-memory measurement window also sees it). Every FP8-ring plan reserves
// 32 MiB for it so the KV sizing leaves it room: inside graph_allowance beside the graphs, or as ring_launch_allowance
// without them. The key-only layout and the BF16 ring have no such term.
constexpr std::uint64_t kFp8RingFirstLaunchAllowance = 32ULL << 20;
// A staged sliding ring keeps 24 pages (1,536 rows) per layer: the 1,023-row window plus 513 rows, so decode, MTP rounds
// and prompt calls up to 513 tokens run on it directly; wider prompt calls run on one shared staging ring of the full
// size pages_for(chunk + window - 1). It pays from a chunk of 1,024 (a chunk of 512 already needs only 24 pages).
constexpr std::uint32_t kStagedRingPages = 24;
constexpr std::uint32_t kStagingMinimumChunk = 1024;
// MTP rounds: at most kMaxDraftTokens drafts (the CLI's range). One I32 slot block carries a round's
// device inputs and outputs, so a captured round replays after one upload: the draft position, the
// anchor and drafts (verify ids), the verify positions, the target argmaxes, the licensed tokens and
// the accept op's per-row scalars.
constexpr std::uint32_t kMaxDraftTokens = 7;
constexpr std::uint32_t kRoundWidth = kMaxDraftTokens + 1;
enum RoundSlot : std::uint32_t {
    kRoundPosition = 0,
    kRoundIds = 1,
    kRoundVerify = kRoundIds + kRoundWidth,
    kRoundTargets = kRoundVerify + kRoundWidth,
    kRoundLicensed = kRoundTargets + kRoundWidth,
    kRoundExtent = kRoundLicensed + kRoundWidth,
    kRoundLength, kRoundAnchor, kRoundCount, kRoundAccepted,
    kRoundSlots,
    // Adaptive drafting only: FP32 bit patterns of the raw log P(draft i), written by the draft steps, beyond the fixed
    // round's block (which stays kRoundSlots wide when the round is fixed).
    kRoundConfidence = kRoundSlots,
    kRoundAdaptiveSlots = kRoundConfidence + kMaxDraftTokens
};
constexpr std::uint32_t kConfidenceSentinel = 0x7FC0A5A5U;
// Ranking only (CacheCostModel never decides feasibility): what a prefilled token costs against a
// restore's copy time when the cache chooses between sources and values snapshots.
constexpr double kCacheTokenSeconds = 1.0 / 1500.0;
PrefixReusePath reuse_path_for(pc::SnapshotKind kind) noexcept {
    return kind == pc::SnapshotKind::Endpoint ? PrefixReusePath::HybridEndpoint : PrefixReusePath::HybridSnapshot;
}
std::uint64_t aligned(std::uint64_t bytes) { return (bytes + 255) & ~std::uint64_t{255}; }
std::uint32_t pages_for(std::uint32_t tokens) { return (tokens + kPage - 1) / kPage; }
std::uint32_t ring_pages(std::uint32_t chunk, std::uint32_t window) {
    return pages_for(chunk + window - 1);
}
// The persistent ring's pages per layer and the shared staging ring's (0: none), given the full-size ring `full`.
struct RingShape { std::uint32_t persistent = 0, staging = 0; };
RingShape ring_shape(const ProgramOptions& o, std::uint32_t window, std::uint32_t full, bool uniform_sliding) {
    const bool staged = o.staged_sliding_ring && uniform_sliding && o.prefill_chunk >= kStagingMinimumChunk &&
                        full > kStagedRingPages && window != 0 &&
                        (window - 1) + 64U <= kStagedRingPages * kPage;
    return staged ? RingShape{kStagedRingPages, full} : RingShape{full, 0};
}
std::uint64_t io_bytes(const TextConfig& c, std::uint32_t chunk, std::uint32_t columns, bool mtp) {
    // Each item is a separate aligned arena allocation. Head and distribution staging are shared
    // by prefill readout, decode, MTP verification and scoring; no hot-path device allocation is required.
    return aligned(4ULL * chunk) * 2 + aligned(2ULL * c.hidden_size * chunk) +
        aligned(2ULL * c.vocab_size * columns) + aligned(sizeof(ops::SamplingConfig)) +
        aligned(4ULL * c.vocab_size) * 2 + aligned(4ULL * ((c.vocab_size + 31) / 32)) +
        aligned(4 * sizeof(std::int32_t)) +
        2 * aligned(4ULL * kMaximumScoreTopTokens * columns) +
        (mtp ? aligned(4ULL * kRoundAdaptiveSlots) + aligned(2ULL * c.hidden_size) : 0);
}
// The head's logits columns: a scoring tile, an MTP round's verified width, or one decode column.
std::uint32_t head_columns(const ProgramOptions& o) {
    return o.causal_scoring ? static_cast<std::uint32_t>(kScoreTile) : o.draft_tokens + 1;
}
// The dev diagnostics that mark or capture the fixed round's graph; adaptive drafting runs other graphs and refuses them.
bool diagnostics_block_adaptive() {
    const char* snapshot = std::getenv("INFERNIX_MM_ROUTE_SNAPSHOT");
    return core::graph_timing_enabled() || (snapshot != nullptr && *snapshot != '\0' && std::strcmp(snapshot, "0") != 0);
}
void validate_options(const Model& model, const ProgramOptions& o, std::uint32_t public_tokens) {
    const auto& c = model.config().text;
    if (o.max_context == 0 || o.max_context > c.max_position_embeddings ||
        o.max_context > static_cast<std::uint32_t>(INT32_MAX) - 64 ||
        public_tokens != c.vocab_size || c.hidden_size == 0 || c.layer_types.empty()) {
        throw std::invalid_argument("Gemma4: invalid context or model geometry");
    }
    if (o.max_concurrency != 1) { throw std::invalid_argument("Gemma4 requires max_concurrency=1"); }
    if (o.reproducible) { throw std::invalid_argument("Gemma4 does not support --reproducible yet"); }
    if (o.prefix_cache) {
        if (o.host_bytes == 0) {
            throw std::invalid_argument(
                "Gemma4's prefix cache needs a Host tier: --host-context-mib must be positive "
                "(0 is the off switch)");
        }
    } else if (o.host_bytes != 0) {
        throw std::invalid_argument("Gemma4 host context bytes require the prefix cache to be enabled");
    }
    (void)gemma4_kv_format(o.kv_cache);
    validate_gemma4_qk(o.qk_mode, true, o.kv_cache);
    if (o.global_kv_storage == KvStorageModel::ValueOnly) {
        (void)require_implemented_storage(KvLayerLayout{.storage = KvStorageModel::ValueOnly});
    }
    if (o.global_kv_storage == KvStorageModel::KeyOnly) {
        // V = unrope(K) / c needs FP8 D512 global layers rotating the 128-wide prefix, and every
        // global layer's key-norm weight one finite nonzero constant c (the converter records it;
        // the Program checks the loaded weights again).
        if (o.kv_cache != KvCacheStorage::Fp8E4M3Row256) {
            throw std::invalid_argument("Gemma4 key-only global KV requires --kv-dtype fp8");
        }
        if (c.global_head_dim != 512 || c.prope_rotary_dim != static_cast<std::uint32_t>(ops::kGemma4KeyValueRotaryDim)) {
            throw std::invalid_argument("Gemma4 key-only global KV requires D512 global layers rotating 128 dimensions");
        }
        for (std::uint32_t layer = 0; layer < c.layer_types.size(); ++layer) {
            if (c.layer_types[layer] != LayerKind::Global) { continue; }
            const auto scalar = c.global_k_norm_scalar.find(layer);
            if (scalar == c.global_k_norm_scalar.end() || !std::isfinite(scalar->second) || scalar->second == 0.0F) {
                throw std::invalid_argument("Gemma4 key-only global KV: global layer " + std::to_string(layer) +
                                            " has no constant finite nonzero key-norm weight, so V is not unrope(K) / c");
            }
        }
    }
    if (o.sliding_kv_cache != KvCacheStorage::BFloat16) {
        // The FP8 ring: FP8 E4M3 K and V with one FP16 scale per D256 row, beside FP8 global KV only.
        if (o.sliding_kv_cache != KvCacheStorage::Fp8E4M3Row256) {
            throw std::invalid_argument("Gemma4 sliding KV supports only bf16 and fp8");
        }
        if (o.kv_cache != KvCacheStorage::Fp8E4M3Row256) {
            throw std::invalid_argument("Gemma4 fp8 sliding KV requires --kv-dtype fp8");
        }
        if (c.head_dim != 256) {
            throw std::invalid_argument("Gemma4 fp8 sliding KV requires D256 sliding layers");
        }
    }
    if (model.config().mtp ? o.draft_tokens == 0 || o.draft_tokens > kMaxDraftTokens : o.draft_tokens != 0) {
        throw std::invalid_argument(model.config().mtp
            ? "Gemma4 MTP drafts 1.." + std::to_string(kMaxDraftTokens) + " tokens per round"
            : std::string("Gemma4 draft tokens need the MTP assistant (--spec mtp)"));
    }
    if (o.draft_tokens != 0 && o.causal_scoring) {
        throw std::invalid_argument("Gemma4 causal scoring does not draft");
    }
    if (o.adaptive_draft) {
        // The qualified routes (mtp_adaptive.h): the resident 26B MoE's MTP at six drafts a round, the dense 31B's at
        // three, both on CUDA graphs. Anything else is refused, never run without the cut.
        if (o.draft_tokens != adaptive_mtp_depth(c.enable_moe_block) || o.causal_scoring ||
            !o.use_cuda_graph || o.gemma4_host_experts != 0 || o.gemma4_offload_frames != 0 ||
            !o.gemma4_prefill_cold.empty()) {
            throw std::invalid_argument(
                "Gemma4 adaptive MTP drafting (--spec-min-p 0.9) is qualified for the resident 26B-A4B MoE with "
                "--draft-tokens 6 and the dense 31B with --draft-tokens 3, on CUDA graphs only: not another depth, "
                "--no-cuda-graph, host experts, offload frames or scoring");
        }
        if (diagnostics_block_adaptive()) {
            throw std::invalid_argument("Gemma4 adaptive MTP drafting (--spec-min-p) refuses the graph-attribution "
                                        "and route-snapshot diagnostics");
        }
    }
    if (o.prefill_chunk < 16 || o.prefill_chunk > 16384) {
        throw std::invalid_argument("Gemma4 prefill_chunk must be in [16,16384]");
    }
    if (o.kv_capacity_tokens != 0 && (o.kv_capacity_tokens > pages_for(o.max_context) * kPage ||
        o.kv_capacity_tokens % kPage != 0)) {
        throw std::invalid_argument("Gemma4 KV capacity must be page aligned and bounded by max_context");
    }
    if (c.enable_moe_block) {
        // The 26B route carries the 31B's attention KV levers unchanged: every cache format, sliding
        // ring and storage model above is planned and allocated from the same per-layer layout, and
        // the 26B global layers (D512, 2 KV heads, prope 128) and sliding layers (D256, 8 KV heads)
        // match those kernels' shapes. The former 26B-only BF16/K+V-only refusal was a bring-up
        // guard, not a kernel limit; 2026-12-07 measurements are in
        // docs/plans/20261207-dc-26b-kv-levers.md.
        if (o.draft_tokens != 0 && o.gemma4_host_experts != 0) {
            // MTP is qualified on the resident 26B route only; the host tier's expert placement is a
            // separate draft path and stays refused until it has its own oracle and receipts.
            throw std::invalid_argument("26B MoE host-expert placement does not support speculative drafts");
        }
        if (o.gemma4_host_experts != 0) {
            // The host tier synchronizes once per block to hand its CPU experts their ids/input. That
            // is not graph-capturable, so the route is eager and says so before any allocation.
            if (o.use_cuda_graph) {
                throw std::invalid_argument("--gemma4-host-experts requires --no-cuda-graph (the host tier's D2H handoff is eager)");
            }
            if (o.gemma4_host_experts >= c.num_experts) {
                throw std::invalid_argument("--gemma4-host-experts must be smaller than the expert count");
            }
        }
        if (o.gemma4_offload_frames != 0) {
            // The dynamic frame tier has the same per-block D2H handoff and adds round-boundary table
            // updates and promotion copies: eager, one placement, no drafts, and never beside the
            // static prefix (one meaning per expert byte).
            if (o.gemma4_host_experts != 0) {
                throw std::invalid_argument("--gemma4-offload-frames and --gemma4-host-experts are mutually exclusive");
            }
            if (o.use_cuda_graph) {
                throw std::invalid_argument("--gemma4-offload-frames requires --no-cuda-graph (the frame tier's handoff is eager)");
            }
            if (o.gemma4_offload_frames < c.num_hidden_layers ||
                o.gemma4_offload_frames >
                    c.num_hidden_layers * static_cast<std::uint64_t>(c.num_experts - 1)) {
                throw std::invalid_argument("--gemma4-offload-frames must be in [layers, layers * (experts - 1)]");
            }
        }
        if (!o.gemma4_prefill_cold.empty()) {
            // The prefill layer bank holds the profile's cold experts out of the frames: the home set
            // is the complement, one uniform frame count per routed layer.
            if (o.gemma4_offload_frames == 0) {
                throw std::invalid_argument("--gemma4-prefill-cold requires --gemma4-offload-frames");
            }
            const auto profile = execution::read_cold_profile(
                o.gemma4_prefill_cold, static_cast<std::uint32_t>(c.num_hidden_layers),
                static_cast<std::uint32_t>(c.num_experts));
            const std::uint64_t home =
                static_cast<std::uint64_t>(c.num_experts) - profile.per_layer();
            if (o.gemma4_offload_frames !=
                static_cast<std::uint64_t>(c.num_hidden_layers) * home) {
                throw std::invalid_argument(
                    "--gemma4-offload-frames must equal layers * (experts - cold experts) for "
                    "--gemma4-prefill-cold (" + std::to_string(c.num_hidden_layers) + " * (" +
                    std::to_string(c.num_experts) + " - " +
                    std::to_string(profile.per_layer()) + "))");
            }
        }
    }
}
// The tower's device needs beside the weights (slice V4): the workspace of one encode at the largest image the budget
// allows (a 3 x patches/3 grid has that patch count, and the plan depends on the count alone), the soft-token rows of
// one prefill call (a call holds at most `prefill_chunk` of them) and, with --vision-offload on, the staging window the
// pinned tower streams through (the tower's weights themselves are pinned host bytes, never device memory).
struct VisionSizing {
    std::uint64_t arena = 0, rows = 0, staging = 0;
};
VisionSizing vision_sizing(const Model& model, const ProgramOptions& options) {
    if (options.vision_soft_tokens == 0) { return {}; }
    const auto& config = model.config().vision;
    if (!config) { throw std::invalid_argument("Gemma4 vision needs a Model loaded with --vision"); }
    const std::int32_t patches = execution::vision_patches_for_soft_tokens(*config, options.vision_soft_tokens);
    const std::vector<std::uint16_t> pixels(static_cast<std::size_t>(patches) * config->patch_pixels);
    const std::vector<std::int32_t> positions(static_cast<std::size_t>(patches) * 2);
    const execution::VisionInput item{pixels, positions, 3, patches / 3};
    const auto plan = execution::plan_vision_workspace(*config, execution::vision_tower_geometry(model),
                                                      std::span<const execution::VisionInput>(&item, 1));
    return {.arena   = plan.bytes,
            .rows    = static_cast<std::uint64_t>(model.config().text.hidden_size) * options.prefill_chunk * 2,
            .staging = options.vision_offload
                           ? execution::vision_staging_bytes(execution::vision_stage_extents(model))
                           : 0};
}
} // namespace
bool adaptive_draft_diagnostics_active() { return diagnostics_block_adaptive(); }


bool Program::value_shadow_supported(const Model& model) noexcept {
    const auto& c = model.config().text;
    return c.global_head_dim == 512 && c.num_attention_heads == 16 &&
           c.num_global_key_value_heads == 2 &&
           std::any_of(c.layer_types.begin(), c.layer_types.end(),
                       [](LayerKind kind) { return kind == LayerKind::Global; });
}

std::uint64_t Program::value_shadow_bytes(std::uint32_t kv_pages) noexcept {
    return static_cast<std::uint64_t>(kv_pages) * kPage * 2ULL * 512ULL * sizeof(std::uint16_t);
}

ProgramDevicePlan Program::plan_device(const Model& model, const ProgramOptions& options,
                                        std::uint32_t public_tokens) {
    validate_options(model, options, public_tokens);
    const auto& c = model.config().text;
    const auto geometry = execution::Parameters::geometry(model);
    ProgramDevicePlan plan;
    plan.vision = vision_device_bytes(model, options);
    const std::uint32_t maximum_pages = pages_for(options.max_context);
    plan.kv_pages = options.kv_capacity_tokens ? options.kv_capacity_tokens / kPage : maximum_pages;
    // The value shadow is a constant additional reservation: it changes fixed_bytes and the capacity
    // curve's minimum, never the per-page slope. Admission is decided by the caller only when the same
    // resolved context still fits; plan_device never lowers kv_pages for it.
    if (options.value_shadow && options.kv_cache == KvCacheStorage::Fp8E4M3Row256 &&
        options.global_kv_storage == KvStorageModel::KeyEqualsValue &&
        options.qk_mode == ops::Gemma4QkMode::Fp8 && options.prefill_chunk >= 64 &&
        value_shadow_supported(model)) {
        plan.value_shadow = value_shadow_bytes(plan.kv_pages);
    }
    const auto rings = std::min(maximum_pages, ring_pages(options.prefill_chunk, c.sliding_window));
    std::uint64_t global_page_bytes = 0;
    std::uint64_t sliding_page_bytes = 0;
    std::uint64_t sliding_layer_bytes = 0;
    int sliding_head_dim = 0, sliding_kv_heads = 0;
    bool uniform_sliding = true;
    for (const auto& layer : geometry.layers) {
        // Global layers follow the requested format (FP8 codes plus FP16 scales); rings follow the sliding format.
        const std::uint64_t bytes =
            require_implemented_storage(
                kv_layer_layout(options.kv_layout(), layer.global_layer, layer.head_dim, layer.kv_heads))
                .page_bytes();
        (layer.global_layer ? global_page_bytes : sliding_page_bytes) += bytes;
        if (!layer.global_layer) {
            if (sliding_layer_bytes == 0) {
                sliding_layer_bytes = bytes; sliding_head_dim = layer.head_dim; sliding_kv_heads = layer.kv_heads;
            } else if (bytes != sliding_layer_bytes || layer.head_dim != sliding_head_dim ||
                       layer.kv_heads != sliding_kv_heads) {
                uniform_sliding = false;
            }
        }
        plan.workspace = std::max<std::uint64_t>(plan.workspace,
            gemma4_layer_workspace_bytes(layer, static_cast<int>(options.prefill_chunk)));
    }
    const auto shape = ring_shape(options, c.sliding_window, rings, uniform_sliding);
    plan.ring_pages = shape.persistent;
    plan.staging_pages = shape.staging;
    // Two page tables (global and ring), three when a staging ring has its own.
    const std::uint64_t table_bytes = shape.staging != 0 ? 12ULL : 8ULL;
    // One logits tile and the sampler share the arena, not concurrent layer intermediates. The
    // arena is sized for the 64-wide sampler, which serves requests with top_k above 20.
    plan.workspace = std::max<std::uint64_t>(plan.workspace,
        gemma4_logits_workspace_bytes(geometry.output_head, options.causal_scoring ? kScoreTile : 1));
    plan.workspace = std::max<std::uint64_t>(plan.workspace,
        gemma4_logits_workspace_bytes(geometry.output_head, 1) +
        ops::sampling_workspace_capacity_bytes(static_cast<int>(public_tokens), 1, 1, ops::kSamplingMaxTopK));
    if (geometry.draft) {
        // A round runs the drafter steps, then the K+1-column verify (within the prefill workspace
        // above), then its logits and the acceptance, each from a reset arena.
        const auto width = static_cast<std::int32_t>(options.draft_tokens + 1);
        plan.workspace = std::max<std::uint64_t>(plan.workspace, gemma4_draft_workspace_bytes(*geometry.draft));
        plan.workspace = std::max<std::uint64_t>(plan.workspace,
            gemma4_logits_workspace_bytes(geometry.output_head, width) +
            ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(static_cast<std::int32_t>(public_tokens),
                1, static_cast<std::int32_t>(options.draft_tokens), 1, 1, ops::kSamplingMaxTopK));
    }
    if (c.enable_moe_block) {
        if (geometry.layers.empty() || !geometry.layers.front().moe) {
            throw std::invalid_argument("26B MoE text has no bound expert bank geometry");
        }
        const auto& moe_geometry = geometry.layers.front().moe->geometry;
        std::uint64_t max_record_stride = 0;
        for (const auto& layer : geometry.layers) {
            // One prepared BlockWorkspace serves every layer: its scratch is sized by the bank's
            // dimensions, not by a role format or record stride. Formats and strides may differ per
            // layer and role; the dimensions may not.
            if (!layer.moe ||
                layer.moe->geometry.experts != moe_geometry.experts ||
                layer.moe->geometry.hidden != moe_geometry.hidden ||
                layer.moe->geometry.intermediate != moe_geometry.intermediate ||
                layer.intermediate != geometry.layers.front().intermediate) {
                throw std::invalid_argument(
                    "26B MoE text requires one expert-bank dimension (experts, hidden, "
                    "intermediate) for every layer; per-layer and per-role formats are admitted, "
                    "but the bank dimensions must agree");
            }
            max_record_stride = std::max(max_record_stride, layer.moe->geometry.record_stride);
        }
        plan.moe_workspace = gpu::BlockWorkspace::workspace_bytes(
            moe_geometry, static_cast<std::uint64_t>(geometry.layers.front().intermediate),
            static_cast<std::int32_t>(options.prefill_chunk));
        if (options.gemma4_offload_frames != 0) {
            const runtime::expert_offload::ExpertLayout layout{
                static_cast<std::uint32_t>(geometry.layers.size()),
                static_cast<std::uint32_t>(moe_geometry.experts),
                static_cast<std::uint32_t>(ops::gemma4_moe::kRouterTopK)};
            // Frames are pooled by record stride; resize() gives every layer the same frame count,
            // so the largest pitch bounds the arena's bytes.
            plan.moe_offload =
                static_cast<std::uint64_t>(options.gemma4_offload_frames) * max_record_stride +
                runtime::expert_offload::ExpertResidency::table_bytes(
                    layout, static_cast<std::int32_t>(options.prefill_chunk));
            if (!options.gemma4_prefill_cold.empty()) {
                // The prefill layer bank's device footprint: two slabs at the largest pitch and the
                // slot table. Its pinned host pool is host memory and is not charged here.
                const auto profile = execution::read_cold_profile(
                    options.gemma4_prefill_cold, static_cast<std::uint32_t>(geometry.layers.size()),
                    static_cast<std::uint32_t>(moe_geometry.experts));
                plan.moe_offload +=
                    2 * static_cast<std::uint64_t>(profile.per_layer()) * max_record_stride +
                    static_cast<std::uint64_t>(geometry.layers.size()) * moe_geometry.experts *
                        sizeof(std::int32_t);
            }
            if (options.gemma4_decode_assist) {
                // The decode miss assist's one shared staging buffer (largest-pitch slots) and its
                // per-layer slot tables.
                const std::uint32_t stage =
                    std::min(options.gemma4_decode_stage != 0 ? options.gemma4_decode_stage
                                                             : gpu::kDecodeAssistDefaultStage,
                             static_cast<std::uint32_t>(moe_geometry.experts));
                plan.moe_offload += static_cast<std::uint64_t>(stage) * max_record_stride +
                                    static_cast<std::uint64_t>(geometry.layers.size()) *
                                        moe_geometry.experts * sizeof(std::int32_t);
            }
        }
    }
    plan.workspace = aligned(plan.workspace + 4096);
    plan.prepared_row_scales = geometry.derived_device_bytes;
    // The affine capacity curve starts where all sliding rings have reached their fixed size.
    // Below that point both the global payload and every ring grow, so it is not one slope.
    const auto minimum_pages = sliding_page_bytes ? rings : 1U;
    if (plan.kv_pages < minimum_pages) {
        throw std::invalid_argument("Gemma4 KV capacity is below the sliding-ring capacity curve minimum");
    }
    plan.kv = global_page_bytes * plan.kv_pages + sliding_page_bytes * shape.persistent +
              sliding_layer_bytes * shape.staging + table_bytes * plan.kv_pages;
    plan.kv_max = global_page_bytes * maximum_pages + sliding_page_bytes * shape.persistent +
                  sliding_layer_bytes * shape.staging + table_bytes * maximum_pages;
    plan.io = io_bytes(c, options.prefill_chunk, head_columns(options), geometry.draft.has_value());
    const std::uint64_t ring_first_launch =
        options.sliding_kv_cache == KvCacheStorage::Fp8E4M3Row256 ? kFp8RingFirstLaunchAllowance : 0ULL;
    if (options.use_cuda_graph) {
        plan.graph_bound = 1;
        for (const auto width : kGraphWidths) {
            if (width <= options.prefill_chunk && width <= std::min(options.max_context, plan.kv_pages * kPage)) {
                ++plan.graph_bound;
            }
        }
        if (geometry.draft) { ++plan.graph_bound; } // the round graph
        // Adaptive drafting's per-draft and per-width graphs: 2 per draft slot.
        const std::uint64_t adaptive_graphs = geometry.draft && options.adaptive_draft ? 2ULL * options.draft_tokens : 0ULL;
        plan.graph_bound += static_cast<std::uint32_t>(adaptive_graphs);
        if (options.prefill_chunk <= std::min(options.max_context, plan.kv_pages * kPage) &&
            std::find(kGraphWidths.begin(), kGraphWidths.end(), options.prefill_chunk) != kGraphWidths.end()) {
            ++plan.graph_bound; // the tail-free prefill graph
        }
        // The warm launches fall inside the graph-memory window, so the ring's allowance rides in graph_allowance.
        plan.graph_allowance = kGraphAllowance + ring_first_launch + adaptive_graphs * kAdaptiveGraphAllowance;
    } else {
        plan.ring_launch_allowance = ring_first_launch;
    }
    plan.curve.main_page_tokens = kPage;
    plan.curve.minimum_main_page_groups = minimum_pages;
    plan.curve.maximum_main_page_groups = maximum_pages;
    plan.curve.bytes_per_additional_main_page_group = static_cast<std::size_t>(global_page_bytes + table_bytes);
    const auto without_global_tables = plan.fixed_bytes() - (global_page_bytes + table_bytes) * plan.kv_pages;
    plan.curve.minimum_device_reservation_bytes = static_cast<std::size_t>(
        without_global_tables + (global_page_bytes + table_bytes) * minimum_pages);
    return plan;
}

std::uint64_t Program::vision_device_bytes(const Model& model, const ProgramOptions& options) {
    const VisionSizing sizing = vision_sizing(model, options);
    return sizing.arena + sizing.rows + sizing.staging;
}

namespace detail {
struct RequestPlan {
    const void* owner = nullptr;
    runtime::RequestPlanSummary summary;
    std::vector<TokenId> tokens;
    ResolvedSamplingParameters sampling;
    std::vector<TokenId> readout_tokens;
    // The prefix cache serves this request (the cache exists and the request allows reuse), its
    // chained block hashes over `tokens` and the Frontend's tap hints.
    bool reuse = false;
    std::vector<std::uint64_t> block_hashes;
    // The prompt's images (empty for a text prompt) and the image key of each block of `block_hashes` (empty: every
    // key zero); both are part of a block's identity.
    PromptMedia media;
    std::vector<std::uint64_t> block_extras;
    std::vector<pc::TapHint> hints;
};
struct ResumeData {
    const void* owner = nullptr;
    std::shared_ptr<const RequestPlan> plan;
    std::vector<TokenId> ledger;
    std::uint32_t frontier = 0;
    bool prefilled = false;
    bool finishable = false;
    GenerationTimings timings;
    SpeculativeStats speculative;
    // The Begin the Engine committed at the request's first admission: it never changes, so a
    // resumed binding reports it again whatever source the resume restored from.
    runtime::BeginSummary begin;
};
struct ProgramImpl {
    const execution::Parameters& parameters;
    DeviceContext& device;
    ProgramOptions options;
    ProgramDevicePlan plan;
    cudaStream_t stream;
    ops::Fp8RowCublasContext gemm;
    CudaEventTimer prefill_timer;
    // The tower encode window's GPU events (design §1.5): started and stopped by prepare_images around the
    // vision_encode calls of one prefill call, consumed by run_layers after its stream synchronize. Absent
    // without a vision tower. Its interval is a subset of prefill_timer's: reported beside prefill_seconds,
    // never subtracted from it, and stated as nested (GenerationTimings::vision_in_prefill) so consumers
    // that total the phases do not count the overlap twice.
    std::optional<CudaEventTimer> vision_timer;
    bool vision_pending = false; // this call recorded a vision stop the consumer has not read yet
    DeviceArena workspace;
    DeviceArena io;
    DeviceBuffer global_table_storage, ring_table_storage;
    Tensor global_table, ring_table;
    // The shared staging ring (plan.staging_pages != 0): one layer's K/V pages in the layout of the full-size ring, its own
    // block table (logical page % staging pages), and the descriptor the wide prompt calls of every sliding layer use.
    DeviceBuffer staging_table_storage, staging_keys, staging_values, staging_key_scales, staging_value_scales;
    Tensor staging_table, staging_key_view, staging_value_view, staging_key_scale_view, staging_value_scale_view;
    Gemma4RingStage ring_stage;
    std::vector<DeviceBuffer> keys, values, key_scales, value_scales;
    std::vector<Tensor> key_views, value_views, key_scale_views, value_scale_views;
    // The automatically admitted 26B D512 BF16 V shadow (plan.value_shadow != 0): one capacity-sized
    // plane over the global cache's physical pages, reused by every global layer after a per-call
    // full-visible rebuild. Declared before caches so the views caches point to outlive them.
    DeviceBuffer value_shadow_storage;
    Tensor value_shadow_view;
    std::uint64_t global_payload_bytes = 0, sliding_payload_bytes = 0, staging_payload_bytes = 0;
    std::vector<Gemma4CacheLayer> caches;
    Tensor ids, positions, hidden, head, counts, prompt_counts, mask, step, distribution_ids,
        distribution_values;
    ops::SamplingConfig* sampling_device = nullptr;
    ops::SamplingConfig sampling_host;
    PinnedHostBuffer host_step{4 * sizeof(std::int32_t)};
    std::unique_ptr<gpu::BlockWorkspace> moe_workspace;
    // Dynamic 26B expert-frame tier (--gemma4-offload-frames): the shared ExpertResidency owns the
    // frames, tables and route log; each layer's block call reads one OffloadPlan view. Empty otherwise.
    std::unique_ptr<runtime::expert_offload::ExpertResidency> offload_residency;
    std::vector<gpu::OffloadPlan> offload_plans;
    std::uint32_t offload_frames_backed = 0;
    // The prefill layer bank (--gemma4-prefill-cold): a prompt turn's non-resident experts copied to
    // the device double-buffered and run on the GPU; null when the profile is absent.
    std::unique_ptr<execution::LayerBank> prefill_bank;
    // The frame tier's decode/verify miss assist (--gemma4-decode-assist): the narrow-call split between
    // the pinned CPU team and the staged device records. Null when disabled.
    std::unique_ptr<gpu::DecodeMissAssist> decode_assist;
    std::vector<std::int32_t> host_positions;
    std::vector<std::int32_t> host_counts;
    std::vector<std::int32_t> host_prompt_counts;
    std::vector<std::uint32_t> host_mask;
    std::vector<std::uint16_t> host_logits;
    // ScoreOptions::prompt_hidden_states: every layer's BF16 output at capture_column of the call.
    std::vector<std::uint16_t> hidden_capture;
    std::int32_t capture_column = -1;
    // ScoreOptions::route_observer: one MoE layer's router ids per call.
    ScoreOptions::RouteObserver route_observer;
    std::vector<std::uint32_t> route_ids_host;
    // Diagnostic-only verification route capture (INFERNIX_MM_ROUTE_SNAPSHOT=1): a device slab with
    // one identity slot per layer, filled by a single D2D copy inside the captured round, and the
    // host staging read once per round after its own synchronization. Empty and inactive unless the
    // environment variable is set, so ordinary runs allocate nothing and add no graph node.
    DeviceBuffer verify_route_slab;
    std::vector<std::uint32_t> verify_route_host;
    std::uint32_t verify_route_stride = 0;
    bool verify_route_enabled = false;
    // ScoreOptions::stage_observer: named stage tensors of the same capture column.
    ScoreOptions::StageObserver stage_observer;
    bool stage_full_columns = false;
    bool hf_two_round_geglu = false;
    std::vector<float> stage_host;
    std::vector<std::uint16_t> stage_u16;
    std::vector<std::int32_t> stage_i32;
    std::vector<std::uint16_t> observed_logits;
    // Dev-only graph attribution (core/graph_timing.h). Declared before every graph definition and
    // executable: C++ destroys members in reverse declaration order, so the probes' events (which
    // are graph nodes) are destroyed after the graphs that reference them.
    core::GraphProbe decode_probe;
    std::array<core::GraphProbe, kGraphWidths.size()> prefill_probes;
    core::GraphProbe partial_prefill_probe;
    core::GraphProbe round_probe;
    std::vector<int> graph_sampled_layers;
    DecodeGraphDefinition decode_definition;
    DecodeGraphExecutable decode_graph;
    struct PrefillGraph { DecodeGraphDefinition definition; DecodeGraphExecutable executable; };
    std::array<PrefillGraph, kGraphWidths.size()> prefill_graphs;
    PrefillGraph partial_prefill_graph; // the full-chunk forward without the last layer's tail
    std::size_t graph_measured_bytes = 0;
    // Sampling pipeline width: the 20-wide path serves requests with top_k <= 20 (every request the
    // fast path served before), the 64-wide path the rest. The decode graph embeds the sampler, so a
    // change recaptures it (select_sampler).
    std::int32_t sampler_capacity = ops::kSamplingFastTopK;
    // ---- MTP (options.draft_tokens != 0) ---------------------------------------------------------
    // round: the RoundSlot block; carry: the drafter's [backbone] input, the target's final-normed
    // hidden state of the last fed position. carry_column names the hidden column holding that
    // position after the latest forward of this sequence (none after a restore with no forward:
    // the next step then decodes plainly). The round graph serves full rounds (draft_tokens drafts).
    Tensor round, carry;
    PinnedHostBuffer host_round{kRoundAdaptiveSlots * sizeof(std::int32_t)};
    std::optional<std::int32_t> carry_column;
    DecodeGraphDefinition round_definition;
    DecodeGraphExecutable round_graph;
    // The pending round: its base frontier, drafts verified and accepted, and licensed tokens.
    bool pending_round = false;
    std::uint32_t round_base = 0, round_drafts = 0, round_accepted = 0;
    std::array<TokenId, kRoundWidth> round_tokens{};
    std::int32_t round_count = 0;
    // Adaptive drafting (options.adaptive_draft): one captured graph per draft step (the step, the raw log-probability of
    // its draft, and a copy of that float to host_confidence) and one per verify width (extent word, verify forward,
    // head, acceptance), launched by adaptive_round after one host read of each confidence.
    std::array<DecodeGraphDefinition, kMaxDraftTokens> adaptive_draft_definitions, adaptive_verify_definitions;
    std::array<DecodeGraphExecutable, kMaxDraftTokens> adaptive_draft_graphs, adaptive_verify_graphs;
    PinnedHostBuffer host_confidence{kMaxDraftTokens * sizeof(std::int32_t)};
    PinnedHostBuffer host_extents{kRoundWidth * sizeof(std::int32_t)};
    SpeculativeStats speculative;

    std::shared_ptr<const RequestPlan> request;
    std::unique_ptr<ResumeData> binding_resume;
    std::optional<ResumeState> paused;
    bool binding = false, occupied = false, prefilled = false, replaying = false, finishable = false;
    bool pending = false, state_valid = true;
    std::uint64_t epoch = 1, transaction = 0;
    // The ledger is only committed input/output. fed is the valid target-state frontier. Physical
    // writes can run ahead on failure; they never license a ledger entry or cache publication.
    std::vector<TokenId> ledger;
    std::uint32_t fed = 0, physical_written = 0, replay_target = 0;
    TokenId pending_token = 0;
    runtime::PendingRowFailure pending_failure = runtime::PendingRowFailure::None;
    bool pending_decode = false;
    GenerationTimings timings;
    // The Begin the Engine committed for this binding (its prompt, the source it quoted and that
    // source's path): every prefill progress reports it back unchanged.
    runtime::BeginSummary begin;

    // ---- prefix cache ---------------------------------------------------------------------------
    // The snapshot a binding resumes from (its `path` is the k = frontier / 64 full blocks).
    struct PrefixSelection {
        std::optional<pc::SnapshotRef> snapshot;
        pc::SnapshotKind kind = pc::SnapshotKind::Tap;
        std::uint32_t frontier = 0;
        std::vector<pc::NodeRef> path;
    };
    struct PrefixCandidates {
        std::vector<PrefixSelection> list;     // preference order, the root excluded
        std::uint32_t cached_tokens = 0;       // the prompt prefix held as cached blocks
        std::vector<std::uint32_t> existing;   // frontiers of the usable snapshots on the matched path
    };
    // What the live sequence owns in the cache. Every pin a sequence holds is released in
    // release_prefix, exactly once, whichever way the sequence ends.
    struct PrefixLane {
        bool active = false;
        std::vector<pc::NodeRef> path;                   // pinned: matched blocks, then published or found ones
        std::vector<std::uint64_t> hashes;               // chained over the ledger, extended as blocks publish
        std::vector<pc::TapHint> hints;
        std::vector<pc::PlannedTap> taps;                // not yet realized
        std::vector<std::uint32_t> call_ends;            // exclusive prefill call ends, ascending
        std::size_t next_call = 0;
        std::optional<pc::SnapshotRef> restore_snapshot; // selected at binding, restored by poll_context
        std::optional<pc::SnapshotRef> pinned_snapshot;  // the selection's pin, until the restore holds its own
        std::uint32_t live = 0;                          // the lane-resident frontier it continues at (no restore)
        std::optional<pc::SnapshotRef> resume;           // the snapshot the sequence was restored from
        std::optional<pc::SnapshotRef> superseded;       // the snapshot its first capture superseded
        std::uint32_t reused = 0;                        // the resume frontier
        std::uint32_t deepest = 0;                       // the deepest snapshot frontier of this lineage
        // Reproducible route (no free-cache-resume): the end of the prefix computed only by full, grid-aligned
        // prefill calls ([kC,(k+1)C) for chunk C), from the root or from a restore at a grid frontier: the
        // arithmetic a cold prefill of any longer prompt applies to those positions, bit for bit. Only blocks
        // and snapshots below it are published, so a restore reproduces a cold prefill exactly; a partial final
        // call, decode, forced feeds or an off-grid replay never reach the cache (plan §8.4, §17.6). With
        // free-cache-resume the publishable frontier is `fed` instead (ProgramImpl::publishable).
        std::uint32_t exact_through = 0;
        std::vector<pc::NodeRef> owned;                  // blocks whose Device copy this sequence inserted
        std::vector<std::uint64_t> captures;             // every capture it asked for
        bool captured = false;
        bool withdraw = false;                           // its state may be wrong: take back what it published
        bool close_endpoint = true;                      // the next turn may resume at this one's endpoint
    } pl;
    pc::Withdrawal prefix_withdrawal;                    // entries a pin kept from an earlier withdrawal
    std::uint64_t next_capture = 0;
    bool clear_prefix_after_release = false;
    std::uint32_t ring_pages_ = 0;
    // free-cache-resume: what the lane's Device state still holds after its last consistent sequence
    // (live reuse). Global KV of positions [0, tokens.size()) is in the sequence's pages;
    // the rings hold position p in [ring_low, ring_end) unless a later write reached p + ring capacity.
    // Every binding clears it before its first forward; a restore skips the parts it still holds.
    struct ResidentState {
        std::vector<TokenId> tokens;
        std::vector<ImageIdentity> media; // the images inside `tokens`, whole
        std::uint32_t ring_low = 0, ring_end = 0;
    } resident;
    // ---- vision (Gemma 4 images, design §1.3/§1.5, slice V4) ----
    // The tower's weights (resident, or streamed from pinned RAM), the workspace of one encode at the budget's largest
    // image and the soft-token rows of one prefill call. Absent without --vision.
    struct VisionRuntime {
        execution::VisionParameters parameters;
        execution::VisionTowerGeometry geometry;
        VisionConfig config;
        DeviceBuffer arena, rows;
        std::unique_ptr<execution::VisionOffloadedTower> offload;
    };
    std::unique_ptr<VisionRuntime> vision;
    // A scoring call's own media (causal_score binds no request); else the bound request's.
    const PromptMedia* scoring_media = nullptr;
    std::vector<Gemma4ImageRows::Run> image_runs;
    [[nodiscard]] const PromptMedia* media_of_call() const noexcept {
        if (scoring_media != nullptr) { return scoring_media; }
        return request ? &request->media : nullptr;
    }
    // The image key of block `block` of the bound request (zero for a block no image reaches).
    [[nodiscard]] std::uint64_t extra_of_block(std::size_t block) const noexcept {
        return request ? request->media.block_extra(block) : 0;
    }
    // The end of the prefill call [first, first + want) after no image span straddles it (image_spans.h).
    // `limit` is the last position the call may reach (its plan's end).
    [[nodiscard]] std::uint32_t call_width(std::uint32_t first, std::uint32_t want, std::uint32_t limit) const {
        const PromptMedia* media = media_of_call();
        if (media == nullptr || media->empty()) { return want; }
        return whole_span_call_end(*media, first, first + want, options.prefill_chunk, limit) - first;
    }
    // Encodes the images whose spans lie in the call [first, first + width) into `vision->rows` and describes their
    // rows and spans for the layers. False (nothing to do) for a call without images.
    bool prepare_images(std::uint32_t first, std::uint32_t width, Gemma4ImageRows& out) {
        const PromptMedia* media = media_of_call();
        if (media == nullptr || media->empty()) { return false; }
        image_runs.clear();
        const auto hidden_size = static_cast<std::size_t>(config().hidden_size);
        std::uint32_t used = 0;
        // The tower window: the events bracket exactly the vision_encode calls (and the offloaded tower's
        // begin/finish inside them), so the interval is the tower's GPU time alone -- host-side planning
        // between the records does not extend it. run_layers reads it after its stream synchronize.
        if (vision_timer) { vision_timer->start(); }
        for (const PromptImageSpan& image : media->images) {
            const auto begin = static_cast<std::uint32_t>(image.token_begin);
            const auto end   = static_cast<std::uint32_t>(image.token_end());
            if (end <= first) { continue; }
            if (begin >= first + width) { break; }
            if (begin < first || end > first + width) {
                throw std::logic_error("Gemma4 prefill call splits an image span");
            }
            if (!vision) { throw std::logic_error("Gemma4 prompt carries images but the Program has no vision tower"); }
            if (out.spans.count >= ops::kGemma4AttentionMaxSpans) {
                throw std::logic_error("Gemma4 prefill call holds too many image spans");
            }
            const VisionImagePlan& geometry = image.image->plan;
            const execution::VisionInput item{image.image->patches, image.image->positions, geometry.cols,
                                              geometry.rows};
            const auto workspace = execution::plan_vision_workspace(
                vision->config, vision->geometry, std::span<const execution::VisionInput>(&item, 1));
            if (workspace.total_soft_tokens != static_cast<std::int32_t>(image.soft_tokens) ||
                workspace.bytes > vision->arena.bytes) {
                throw std::logic_error("Gemma4 image outgrows the tower workspace sized at startup");
            }
            std::byte* destination = static_cast<std::byte*>(vision->rows.p) + std::size_t{used} * hidden_size * 2;
            Tensor rows(destination, DType::BF16,
                        {static_cast<std::int32_t>(hidden_size), static_cast<std::int32_t>(image.soft_tokens)});
            execution::vision_encode(device.execution_view(), vision->config, vision->parameters,
                                     std::span<const execution::VisionInput>(&item, 1), rows, workspace,
                                     DeviceSpan{vision->arena.p, vision->arena.bytes}, gemm, stream, {},
                                     vision->offload.get());
            image_runs.push_back({.column = static_cast<std::int32_t>(begin - first),
                                  .count   = static_cast<std::int32_t>(image.soft_tokens),
                                  .rows    = destination});
            out.spans.begin[out.spans.count] = static_cast<std::int32_t>(begin);
            out.spans.end[out.spans.count]   = static_cast<std::int32_t>(end);
            ++out.spans.count;
            used += static_cast<std::uint32_t>(image.soft_tokens);
        }
        if (image_runs.empty()) { return false; }
        if (vision_timer) { vision_timer->record_stop(); vision_pending = true; }
        out.runs = image_runs;
        return true;
    }
    std::uint32_t ring_low = 0; // the live sequence's lowest ring position holding its own state
    std::uint64_t prefix_publications_seen = 0;
    // Last: destroyed first, waiting for its copies before the Device buffers it reads are freed.
    std::unique_ptr<prefix::PrefixCache> prefix_cache;

    ProgramImpl(const execution::Parameters& p, DeviceContext& d, ProgramOptions o)
        : parameters(p), device(d), options(std::move(o)),
          plan(Program::plan_device(p.model, options, p.model.config().text.vocab_size)),
          stream(d.stream), gemm(stream), prefill_timer(d), workspace(static_cast<std::size_t>(plan.workspace)),
          io(static_cast<std::size_t>(plan.io)),
          global_table_storage(plan.kv_pages * sizeof(std::int32_t)),
          ring_table_storage(plan.kv_pages * sizeof(std::int32_t)) {
        const auto& c = config();
        const int columns = static_cast<int>(head_columns(options));
        ids = io.alloc(DType::I32, {static_cast<int>(options.prefill_chunk)});
        positions = io.alloc(DType::I32, {static_cast<int>(options.prefill_chunk)});
        hidden = io.alloc(DType::BF16, {static_cast<int>(c.hidden_size), static_cast<int>(options.prefill_chunk)});
        head = io.alloc(DType::BF16, {static_cast<int>(c.vocab_size), columns});
        sampling_device = static_cast<ops::SamplingConfig*>(io.alloc_bytes(sizeof(ops::SamplingConfig)).data);
        counts = io.alloc(DType::I32, {static_cast<int>(c.vocab_size)});
        prompt_counts = io.alloc(DType::I32, {static_cast<int>(c.vocab_size)});
        mask = io.alloc(DType::I32, {static_cast<int>((c.vocab_size + 31) / 32)});
        step = io.alloc(DType::I32, {4});
        distribution_ids = io.alloc(DType::I32, {static_cast<int>(kMaximumScoreTopTokens), columns});
        distribution_values = io.alloc(DType::FP32, {static_cast<int>(kMaximumScoreTopTokens), columns});
        if (p.draft) {
            round = io.alloc(DType::I32, {static_cast<int>(kRoundAdaptiveSlots)});
            carry = io.alloc(DType::BF16, {static_cast<int>(c.hidden_size), 1});
            auto* extents = static_cast<std::int32_t*>(host_extents.data());
            for (std::uint32_t k = 0; k < kRoundWidth; ++k) { extents[k] = static_cast<std::int32_t>(k); }
        }
        host_positions.resize(options.prefill_chunk);
        host_counts.resize(c.vocab_size);
        host_prompt_counts.resize(c.vocab_size);
        host_mask.resize((c.vocab_size + 31) / 32);
        if (options.causal_scoring) { host_logits.resize(static_cast<std::size_t>(c.vocab_size)); }
        ledger.reserve(capacity() + 1ULL);
        const auto ring_count = plan.ring_pages;
        ring_pages_ = ring_count;
        std::vector<std::int32_t> table(plan.kv_pages);
        std::iota(table.begin(), table.end(), 0);
        global_table_storage.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));
        for (auto& page : table) { page %= static_cast<int>(ring_count); }
        ring_table_storage.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));
        global_table = Tensor(global_table_storage.p, DType::I32, {static_cast<int>(plan.kv_pages)});
        ring_table = Tensor(ring_table_storage.p, DType::I32, {static_cast<int>(plan.kv_pages)});
        if (plan.value_shadow != 0) {
            int shadow_dim = 0, shadow_kv = 0;
            for (const auto& layer : p.layers) {
                if (layer.global_layer) {
                    shadow_dim = layer.head_dim;
                    shadow_kv  = layer.kv_heads;
                    break;
                }
            }
            if (shadow_dim != 512 || shadow_kv != 2) {
                throw std::logic_error("Gemma4 value shadow plan disagrees with its global geometry");
            }
            value_shadow_storage = DeviceBuffer(static_cast<std::size_t>(plan.value_shadow));
            value_shadow_view = Tensor(value_shadow_storage.p, DType::BF16,
                                       {shadow_dim, static_cast<int>(kPage), shadow_kv,
                                        static_cast<int>(plan.kv_pages)});
        }
        const auto layers = p.layers.size();
        for (auto* storage : {&keys, &values, &key_scales, &value_scales}) { storage->reserve(layers); }
        for (auto* views : {&key_views, &value_views, &key_scale_views, &value_scale_views}) { views->reserve(layers); }
        caches.reserve(layers);
        for (const auto& layer : p.layers) {
            const auto pages = layer.global_layer ? plan.kv_pages : ring_count;
            const auto layout = kv_layer_layout(options.kv_layout(), layer.global_layer, layer.head_dim,
                                                layer.kv_heads);
            const auto code_bytes = layout.code_page_bytes * pages;
            (layer.global_layer ? global_payload_bytes : sliding_payload_bytes) += layout.page_bytes() * pages;
            const std::initializer_list<std::int32_t> shape{
                layer.head_dim, static_cast<int>(kPage), layer.kv_heads, static_cast<int>(pages)};
            const std::initializer_list<std::int32_t> scale_shape{
                layout.scale_groups, static_cast<int>(kPage), layer.kv_heads, static_cast<int>(pages)};
            // Never-written rows must read as finite zeros (code 0, scale 0), including after recovery.
            keys.emplace_back(code_bytes); keys.back().fill(0);
            key_views.emplace_back(keys.back().p, layout.code_dtype, shape);
            key_scales.emplace_back(); key_scale_views.emplace_back();
            if (layout.scale_groups != 0) {
                key_scales.back() = DeviceBuffer(layout.scale_page_bytes * pages); key_scales.back().fill(0);
                key_scale_views.back() = Tensor(key_scales.back().p, DType::FP16, scale_shape);
            }
            // A key-only layer keeps no V planes; its value views stay empty.
            values.emplace_back(); value_views.emplace_back();
            value_scales.emplace_back(); value_scale_views.emplace_back();
            if (layout.stores_value()) {
                values.back() = DeviceBuffer(code_bytes); values.back().fill(0);
                value_views.back() = Tensor(values.back().p, layout.code_dtype, shape);
                if (layout.scale_groups != 0) {
                    value_scales.back() = DeviceBuffer(layout.scale_page_bytes * pages); value_scales.back().fill(0);
                    value_scale_views.back() = Tensor(value_scales.back().p, DType::FP16, scale_shape);
                }
            }
        }
        if (plan.staging_pages != 0) { create_staging_ring(); }
        if (options.vision_soft_tokens != 0) {
            const VisionSizing sizing = vision_sizing(p.model, options);
            auto runtime = std::make_unique<VisionRuntime>();
            runtime->config     = *p.model.config().vision;
            runtime->parameters = execution::vision_parameters(p.model);
            runtime->geometry   = execution::vision_tower_geometry(p.model);
            runtime->arena      = DeviceBuffer(static_cast<std::size_t>(sizing.arena));
            runtime->rows       = DeviceBuffer(static_cast<std::size_t>(sizing.rows));
            if (options.vision_offload) {
                runtime->offload = std::make_unique<execution::VisionOffloadedTower>(
                    device, runtime->parameters, p.model.pinned_bytes_range());
                if (runtime->offload->staging_bytes() != sizing.staging) {
                    throw std::logic_error("Gemma4 vision staging pricing disagrees with its allocation");
                }
            }
            vision = std::move(runtime);
            vision_timer.emplace(device);
        }
        // Every reserve() above is complete; the descriptors now point at stable Tensor storage.
        for (std::size_t i = 0; i < layers; ++i) {
            const auto& layer = p.layers[i];
            const bool global = layer.global_layer;
            const bool scaled = key_scale_views[i].data != nullptr;
            const bool stored = value_views[i].data != nullptr;
            caches.push_back({.format = scaled ? ops::Gemma4KvFormat::Fp8E4m3Row256 : ops::Gemma4KvFormat::BFloat16,
                .k_pages = &key_views[i], .v_pages = stored ? &value_views[i] : nullptr,
                .k_scales = scaled ? &key_scale_views[i] : nullptr,
                .v_scales = scaled && stored ? &value_scale_views[i] : nullptr,
                .block_table = global ? &global_table : &ring_table,
                .v_bf16_pages = plan.value_shadow != 0 && global ? &value_shadow_view : nullptr,
                // Sliding descriptors retain BF16 QK (on BF16 values expanded from an FP8 ring).
                .qk_mode = global ? options.qk_mode : ops::Gemma4QkMode::BFloat16});
            if (!stored) {
                auto& cache = caches.back();
                cache.value_source = ops::Gemma4ValueSource::Key;
                cache.value_scale = key_value_scale(i);
                cache.rope_theta = layer.rope_theta;
                cache.rotary_dim = layer.rotary_dim;
            }
        }
        if (c.enable_moe_block) {
            const std::uint32_t host_experts = p.layers.front().moe->host.experts;
            for (const auto& layer : p.layers) {
                if (!layer.moe || layer.moe->host.experts != host_experts) {
                    throw std::invalid_argument("26B MoE text requires one host-expert placement for every layer");
                }
            }
            moe_workspace = std::make_unique<gpu::BlockWorkspace>();
            moe_workspace->prepare(p.layers.front().moe->geometry,
                                   static_cast<std::uint64_t>(p.layers.front().intermediate),
                                   static_cast<std::int32_t>(options.prefill_chunk), host_experts,
                                   options.gemma4_offload_frames != 0);
            const auto actual = gpu::BlockWorkspace::workspace_bytes(
                p.layers.front().moe->geometry,
                static_cast<std::uint64_t>(p.layers.front().intermediate),
                static_cast<std::int32_t>(options.prefill_chunk));
            if (actual != plan.moe_workspace) {
                throw std::logic_error("Gemma4 MoE workspace pricing disagrees with its allocation");
            }
            if (p.draft) {
                // Diagnostic-only verification routing capture. The slab is allocated here, before any
                // graph is captured, so the captured round's per-layer copies reference steady storage;
                // when the variable is unset nothing is allocated and no node is recorded.
                const char* snapshot_env = std::getenv("INFERNIX_MM_ROUTE_SNAPSHOT");
                verify_route_enabled =
                    snapshot_env != nullptr && *snapshot_env != '\0' && std::strcmp(snapshot_env, "0") != 0;
                if (verify_route_enabled && options.adaptive_draft) {
                    throw std::invalid_argument("INFERNIX_MM_ROUTE_SNAPSHOT is a fixed-round diagnostic; adaptive MTP "
                                                "drafting (--spec-min-p) refuses it");
                }
                if (verify_route_enabled) {
                    const auto width = static_cast<std::uint32_t>(options.draft_tokens) + 1U;
                    verify_route_stride = width * static_cast<std::uint32_t>(ops::gemma4_moe::kRouterTopK);
                    verify_route_slab =
                        DeviceBuffer(p.layers.size() * static_cast<std::size_t>(verify_route_stride) *
                                     sizeof(std::uint32_t));
                    verify_route_host.assign(
                        p.layers.size() * static_cast<std::size_t>(verify_route_stride), 0xFFFFFFFFU);
                }
            }
            if (options.gemma4_offload_frames != 0) {
                // Memory admission: the shared ExpertResidency's own sizing decides, and a grow that
                // the driver refuses, places in system memory, or stops short of the requested frames
                // fails the route before any request runs. The plan has already charged the same bytes.
                const auto& geometry = p.layers.front().moe->geometry;
                const auto layers = static_cast<std::uint32_t>(p.layers.size());
                std::vector<const std::uint8_t*> banks;
                std::vector<std::uint64_t> record_strides;
                banks.reserve(layers);
                record_strides.reserve(layers);
                std::uint64_t max_record_stride = 0;
                for (std::uint32_t layer = 0; layer < layers; ++layer) {
                    if (layer >= p.moe_offload.size() ||
                        p.moe_offload[layer].bank == nullptr ||
                        p.moe_offload[layer].experts != geometry.experts ||
                        layer >= p.moe_offload_record_strides.size()) {
                        throw std::logic_error("Gemma4 offload bank views disagree with the block geometry");
                    }
                    banks.push_back(p.moe_offload[layer].bank);
                    record_strides.push_back(p.moe_offload_record_strides[layer]);
                    max_record_stride = std::max(max_record_stride, record_strides.back());
                }
                const runtime::expert_offload::ExpertLayout layout{
                    layers, static_cast<std::uint32_t>(geometry.experts),
                    static_cast<std::uint32_t>(ops::gemma4_moe::kRouterTopK)};
                offload_residency = std::make_unique<runtime::expert_offload::ExpertResidency>(
                    layout, std::move(banks), max_record_stride,
                    static_cast<std::int32_t>(options.prefill_chunk), device.device,
                    record_strides);
                auto budget = open_vram_budget_source(device.device, false, false);
                const runtime::expert_offload::GrowthLimit limit{
                    .headroom = 512ULL << 20, .reserve = 128ULL << 20};
                const auto grown = offload_residency->resize(
                    options.gemma4_offload_frames, stream, *budget, limit);
                if (grown.refused || grown.short_of_room || grown.spilled != 0 ||
                    grown.frames != options.gemma4_offload_frames ||
                    offload_residency->pools() != 1) {
                    throw std::runtime_error(
                        "Gemma4 offload: the requested expert frames were not admitted (refused=" +
                        std::to_string(grown.refused ? 1 : 0) + ", short_of_room=" +
                        std::to_string(grown.short_of_room ? 1 : 0) + ", spilled=" +
                        std::to_string(grown.spilled) + ", backed=" +
                        std::to_string(grown.frames) + " of " +
                        std::to_string(options.gemma4_offload_frames) + ")");
                }
                offload_frames_backed = grown.frames;
                offload_plans.resize(layers);
                for (std::uint32_t layer = 0; layer < layers; ++layer) {
                    auto& view = offload_plans[layer];
                    view.experts = static_cast<std::uint32_t>(geometry.experts);
                    view.layer = layer;
                    view.frame_table = offload_residency->table(layer);
                    view.frame_base = offload_residency->frame_base(layer);
                    view.frame_pitch = offload_residency->frame_pitch(layer);
                    view.frame_count = offload_frames_backed;
                    view.host_frame_table =
                        offload_residency->host_table() + static_cast<std::size_t>(layer) * geometry.experts;
                    view.bindings = p.moe_offload[layer].bindings;
                    view.workspace = p.moe_offload[layer].workspace;
                    view.route_log = offload_residency->route_log();
                    view.route_stride = offload_residency->route_stride();
                }
                for (std::uint32_t layer = 0; layer < layers; ++layer) {
                    if (offload_residency->frame_pitch(layer) != record_strides[layer]) {
                        throw std::runtime_error(
                            "Gemma4 offload: the frame pitch disagrees with the bank record stride");
                    }
                }
                if (!options.gemma4_prefill_cold.empty()) {
                    // Seed the home set: every expert the profile does not hold out becomes a frame,
                    // so the bank and the frame table partition every expert before the first call.
                    const auto profile = execution::read_cold_profile(
                        options.gemma4_prefill_cold, layers,
                        static_cast<std::uint32_t>(geometry.experts));
                    runtime::expert_offload::ExpertResidency::SavedState state;
                    state.counts.assign(
                        static_cast<std::size_t>(layers) * static_cast<std::size_t>(geometry.experts), 0);
                    for (std::uint32_t layer = 0; layer < layers; ++layer) {
                        const auto& cold = profile.cold[layer];
                        std::size_t next_cold = 0;
                        for (std::uint32_t expert = 0; expert < geometry.experts; ++expert) {
                            if (next_cold < cold.size() && cold[next_cold] == expert) { ++next_cold; continue; }
                            const auto key = static_cast<std::size_t>(layer) * geometry.experts + expert;
                            state.counts[key] = 1;
                            state.ranked.push_back(static_cast<std::uint32_t>(key));
                        }
                    }
                    const auto seeded =
                        offload_residency->warm_start(state, 1, offload_frames_backed, stream);
                    if (seeded != offload_frames_backed) {
                        throw std::runtime_error(
                            "Gemma4 prefill layer bank: seeded " + std::to_string(seeded) + " of " +
                            std::to_string(offload_frames_backed) + " frames");
                    }
                    std::vector<const std::uint8_t*> bank_views;
                    bank_views.reserve(layers);
                    for (std::uint32_t layer = 0; layer < layers; ++layer) {
                        bank_views.push_back(p.moe_offload[layer].bank);
                    }
                    prefill_bank = std::make_unique<execution::LayerBank>(
                        execution::LayerBank::Config{layers,
                                                     static_cast<std::uint32_t>(geometry.experts),
                                                     record_strides},
                        std::move(bank_views), profile);
                }
                if (options.gemma4_decode_assist) {
                    gpu::DecodeMissAssist::Config assist;
                    assist.layers = layers;
                    assist.experts = static_cast<std::uint32_t>(geometry.experts);
                    assist.stage_slots = options.gemma4_decode_stage;
                    assist.threads = options.gemma4_decode_threads;
                    assist.record_stride = max_record_stride;
                    assist.record_strides = record_strides;
                    assist.pinned_bank = prefill_bank.get();
                    const std::string& share = options.gemma4_decode_share;
                    if (share == "cpu") {
                        assist.share = gpu::DecodeMissAssist::Share::kCpu;
                    } else if (share == "device") {
                        assist.share = gpu::DecodeMissAssist::Share::kDevice;
                    } else if (share != "auto") {
                        assist.share = gpu::DecodeMissAssist::Share::kFraction;
                        try {
                            assist.fraction = std::stod(share);
                        } catch (const std::exception&) {
                            throw std::invalid_argument(
                                "--gemma4-decode-share must be auto, cpu, device or a fraction in [0,1]");
                        }
                        if (!(assist.fraction >= 0.0 && assist.fraction <= 1.0)) {
                            throw std::invalid_argument("--gemma4-decode-share's fraction must be in [0,1]");
                        }
                    }
                    assist.artifact_banks.reserve(layers);
                    assist.bindings.reserve(static_cast<std::size_t>(layers) * geometry.experts);
                    for (std::uint32_t layer = 0; layer < layers; ++layer) {
                        assist.artifact_banks.push_back(p.moe_offload[layer].bank);
                        for (std::uint32_t expert = 0; expert < geometry.experts; ++expert) {
                            assist.bindings.push_back(&p.moe_offload[layer].bindings[expert]);
                        }
                    }
                    decode_assist = std::make_unique<gpu::DecodeMissAssist>(std::move(assist));
                    for (auto& view : offload_plans) { view.assist = decode_assist.get(); }
                }
            }
        }
        if (options.prefix_cache) { create_prefix_cache(); }
        if (p.derived_device_bytes() != plan.prepared_row_scales) {
            throw std::logic_error("Gemma4 Parameters and device plan disagree on prepared row scales");
        }
        try {
            if (options.use_cuda_graph) {
                StartupPhaseScope graph_phase(options.startup_observer, StartupPhase::CudaGraphPrepare);
                // Prefer this process's own device usage (DXGI): the whole device's free delta also counts other programs
                // allocating meanwhile (a desktop under 2 GiB of other use tripped the guard at 327 MiB), so it stays the
                // fallback where the OS reports no per-process usage. Gross excess only is an error either way.
                const auto probe = open_vram_budget_source(device.device, false, false);
                const auto usage_before = probe->query();
                const auto free_before = device_free_bytes();
                prepare_graphs();
                const auto free_after = device_free_bytes();
                const auto usage_after = probe->query();
                graph_measured_bytes = usage_before.has_local_usage && usage_after.has_local_usage
                    ? (usage_after.local_usage > usage_before.local_usage
                           ? static_cast<std::size_t>(usage_after.local_usage - usage_before.local_usage) : 0U)
                    : (free_before > free_after ? free_before - free_after : 0U);
                if (graph_measured_bytes > plan.graph_allowance + kGraphGuardMargin) {
                    throw std::runtime_error("Gemma4 CUDA graph preparation exceeded its planned device allowance (" +
                        std::to_string(graph_measured_bytes >> 20) + " MiB measured, " +
                        std::to_string(plan.graph_allowance >> 20) + " MiB planned); reduce prefill_chunk or disable CUDA graphs");
                }
                graph_phase.complete();
            }
        }
        catch (...) { (void)settle_after_memory_exhausted(); throw; }
    }
    // The staging ring's pages and descriptor: one layer's worth of the layout every sliding layer shares. Never-written
    // rows read as finite zeros, as in the rings; its payload counts as sliding KV.
    void create_staging_ring() {
        const auto& layers = parameters.layers;
        const auto sliding = std::find_if(layers.begin(), layers.end(), [](const auto& l) { return !l.global_layer; });
        if (sliding == layers.end()) { throw std::logic_error("Gemma4 staging ring without a sliding layer"); }
        const std::uint32_t pages = plan.staging_pages;
        const auto layout = kv_layer_layout(options.kv_layout(), false, sliding->head_dim, sliding->kv_heads);
        std::vector<std::int32_t> table(plan.kv_pages);
        std::iota(table.begin(), table.end(), 0);
        for (auto& page : table) { page %= static_cast<int>(pages); }
        staging_table_storage = DeviceBuffer(table.size() * sizeof(std::int32_t));
        staging_table_storage.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));
        staging_table = Tensor(staging_table_storage.p, DType::I32, {static_cast<int>(plan.kv_pages)});
        const std::initializer_list<std::int32_t> shape{
            sliding->head_dim, static_cast<int>(kPage), sliding->kv_heads, static_cast<int>(pages)};
        const std::initializer_list<std::int32_t> scale_shape{
            layout.scale_groups, static_cast<int>(kPage), sliding->kv_heads, static_cast<int>(pages)};
        staging_keys = DeviceBuffer(layout.code_page_bytes * pages); staging_keys.fill(0);
        staging_values = DeviceBuffer(layout.code_page_bytes * pages); staging_values.fill(0);
        staging_key_view = Tensor(staging_keys.p, layout.code_dtype, shape);
        staging_value_view = Tensor(staging_values.p, layout.code_dtype, shape);
        const bool scaled = layout.scale_groups != 0;
        if (scaled) {
            staging_key_scales = DeviceBuffer(layout.scale_page_bytes * pages); staging_key_scales.fill(0);
            staging_value_scales = DeviceBuffer(layout.scale_page_bytes * pages); staging_value_scales.fill(0);
            staging_key_scale_view = Tensor(staging_key_scales.p, DType::FP16, scale_shape);
            staging_value_scale_view = Tensor(staging_value_scales.p, DType::FP16, scale_shape);
        }
        staging_payload_bytes = layout.page_bytes() * pages;
        sliding_payload_bytes += staging_payload_bytes;
        ring_stage.staging = {.format = scaled ? ops::Gemma4KvFormat::Fp8E4m3Row256 : ops::Gemma4KvFormat::BFloat16,
            .k_pages = &staging_key_view, .v_pages = &staging_value_view,
            .k_scales = scaled ? &staging_key_scale_view : nullptr,
            .v_scales = scaled ? &staging_value_scale_view : nullptr,
            .block_table = &staging_table, .qk_mode = ops::Gemma4QkMode::BFloat16};
        ring_stage.persistent_rows = static_cast<int>(ring_pages_ * kPage);
    }
    const Gemma4RingStage* stage() const noexcept { return plan.staging_pages != 0 ? &ring_stage : nullptr; }
    const TextConfig& config() const noexcept { return parameters.model.config().text; }
    // Key-only global layers: 1 / c for global layer `layer`, after checking on the loaded weights
    // that its key-norm weight is one finite nonzero BF16 constant c equal to the converter's
    // global_k_norm_scalar. Then k_norm(x) = c v_norm(x) element for element (both use the same
    // rms factor in gemma4_qkv_prep), so V = unrope(K) / c.
    float key_value_scale(std::size_t layer) const {
        const auto& weights = parameters.layers[layer];
        std::vector<std::uint16_t> host(static_cast<std::size_t>(weights.head_dim));
        CUDA_CHECK(cudaMemcpy(host.data(), weights.k_norm, host.size() * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost));
        const auto constant = std::all_of(host.begin(), host.end(), [&](std::uint16_t bits) { return bits == host[0]; });
        const float c = std::bit_cast<float>(static_cast<std::uint32_t>(host[0]) << 16);
        const auto recorded = config().global_k_norm_scalar.find(static_cast<std::uint32_t>(layer));
        if (host.empty() || !constant || !std::isfinite(c) || c == 0.0F ||
            recorded == config().global_k_norm_scalar.end() || recorded->second != c) {
            throw std::invalid_argument("Gemma4 key-only global KV: layer " + std::to_string(layer) +
                                        "'s loaded key-norm weight is not the recorded finite nonzero constant");
        }
        return 1.0F / c;
    }
    static std::size_t device_free_bytes() {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    }
    std::uint32_t capacity() const noexcept { return std::min(options.max_context, plan.kv_pages * kPage); }
    SequenceHandle handle() const noexcept {
        SequenceHandle h; h.owner_ = this; h.epoch_ = epoch; return h;
    }
    bool owns(SequenceHandle h) const noexcept {
        return occupied && h.owner_ == this && h.lane_ == 0 && h.epoch_ == epoch;
    }
    bool owns(const PendingBatch& batch) const noexcept {
        return pending && batch.owner_ == this && batch.transaction_ == transaction && owns(batch.sequence_);
    }
    void require(SequenceHandle sequence) const {
        if (!owns(sequence) || !state_valid) { throw std::logic_error("Gemma4 stale or invalid sequence"); }
    }
    std::exception_ptr clear() noexcept {
        // A sequence that ends with its state unknown (an exception left it invalid) takes back
        // what it published; every pin it holds goes back before the request itself is dropped.
        auto release_error = release_prefix(!state_valid);
        binding = occupied = prefilled = replaying = finishable = pending = false;
        state_valid = true;
        fed = physical_written = replay_target = 0;
        ledger.clear(); request.reset(); binding_resume.reset(); paused.reset();
        pending_failure = runtime::PendingRowFailure::None;
        timings = {};
        vision_pending = false; // a dropped call's unread window is not this request's time
        carry_column.reset(); pending_round = false; speculative = {};
        ++epoch; ++transaction;
        return release_error;
    }
    Tensor hidden_columns(int first, int n) const { return hidden.slice(1, first, n); }
    Tensor logits(int n) const { return head.slice(1, 0, n); }
    // The dynamic expert-frame tier's round boundaries. before_round publishes completed promotions
    // and uploads the frame tables the block calls will read; after_round downloads the round's route
    // log and runs the shared LFRU policy. Both are eager by construction (this route refuses graphs).
    void offload_begin_round() {
        if (offload_residency) { offload_residency->before_round(stream); }
    }
    void offload_end_round(std::uint32_t width, bool final_hidden, bool prefill, bool banked) {
        if (!offload_residency) { return; }
        if (prefill) {
            // A prompt turn admits, evicts and promotes nothing: the frame table is the decode
            // working set and stays untouched until the next decode round, and the route log is not
            // credited (the seeded route counts rank the decode set). The stream is synchronized so
            // the round's diagnostic copy/wait times are complete, as the eager handoff already
            // requires for its own rounds.
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (banked && prefill_bank) { prefill_bank->finish_chunk(); }
            if (decode_assist) { decode_assist->finish_round(); }
            return;
        }
        const auto& layers = parameters.layers;
        if (layers.empty()) { return; }
        const auto slots = static_cast<std::size_t>(ops::gemma4_moe::kRouterTopK);
        if (!final_hidden) {
            // The last layer wrote only K/V this call: its router never ran. Mark its round's route
            // ids invalid (-1) so the shared policy skips them instead of crediting a stale route.
            const auto last = static_cast<std::uint32_t>(layers.size() - 1);
            CUDA_CHECK(cudaMemsetAsync(
                offload_residency->route_log() + static_cast<std::size_t>(last) * offload_residency->route_stride(),
                0xFF, static_cast<std::size_t>(width) * slots * sizeof(std::int32_t), stream));
        }
        offload_residency->enqueue_route_download(stream, static_cast<std::int32_t>(width));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (decode_assist) { decode_assist->finish_round(); }
        // One admission per layer and round: enough to warm frames over repeated reads without
        // turning a narrow route into a copy storm; the shared policy still ranks and evicts.
        // --gemma4-decode-promote off sets the budget to zero (the optional between-token switch).
        offload_residency->after_round(stream, static_cast<std::int32_t>(width),
                                       options.gemma4_decode_promote ? 1 : 0);
    }
    void layers_body(std::uint32_t width, bool final_hidden = true, bool force_eager = false,
                     const Gemma4ImageRows* images = nullptr) {
        offload_begin_round();
        workspace.reset();
        auto input = ids.slice(0, 0, static_cast<int>(width));
        auto pos = positions.slice(0, 0, static_cast<int>(width));
        auto out = hidden_columns(0, static_cast<int>(width));
        Gemma4LayerObserver observer;
        const Gemma4LayerObserver* observer_ptr = nullptr;
        if (capture_column >= 0 && capture_column < static_cast<std::int32_t>(width) &&
            hidden_capture.size() == parameters.layers.size() * static_cast<std::size_t>(config().hidden_size)) {
            const auto hidden = config().hidden_size;
            observer = [this, hidden](std::uint32_t layer, const Tensor& values) {
                CUDA_CHECK(cudaMemcpyAsync(
                    hidden_capture.data() + static_cast<std::size_t>(layer) * hidden,
                    static_cast<const std::uint16_t*>(values.data) +
                        static_cast<std::size_t>(capture_column) * hidden,
                    hidden * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, stream));
            };
            observer_ptr = &observer;
        }
        Gemma4RouteObserver route_trace;
        const Gemma4RouteObserver* route_trace_ptr = nullptr;
        if (route_observer) {
            route_trace = [this](std::uint32_t layer, std::uint32_t experts,
                                 const std::uint32_t* ids, std::uint32_t columns) {
                if (ids == nullptr || columns == 0) { return; }
                const auto slots = static_cast<std::size_t>(ops::gemma4_moe::kRouterTopK);
                const auto count = static_cast<std::size_t>(columns) * slots;
                route_ids_host.resize(count);
                CUDA_CHECK(cudaMemcpyAsync(route_ids_host.data(), ids, count * sizeof(std::uint32_t),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                route_observer(layer, experts,
                               std::span<const std::uint32_t>(route_ids_host.data(), count), columns);
            };
            route_trace_ptr = &route_trace;
        }
        Gemma4StageObserver stage_trace;
        const Gemma4StageObserver* stage_trace_ptr = nullptr;
        if (stage_observer && capture_column >= 0) {
            stage_trace = [this](std::uint32_t layer, std::string_view name, const Tensor& values) {
                const auto rows = static_cast<std::size_t>(values.ne[0]);
                const auto columns = static_cast<std::size_t>(values.ne[1]);
                if (rows == 0 || columns == 0 || capture_column < 0 ||
                    static_cast<std::size_t>(capture_column) >= columns) {
                    return;
                }
                const auto count = stage_full_columns ? rows * columns : rows;
                const auto offset = stage_full_columns
                    ? std::size_t{0} : static_cast<std::size_t>(capture_column) * rows;
                CUDA_CHECK(cudaStreamSynchronize(stream));
                stage_host.resize(count);
                if (values.dtype == DType::BF16) {
                    stage_u16.resize(count);
                    CUDA_CHECK(cudaMemcpy(stage_u16.data(),
                        static_cast<const std::uint16_t*>(values.data) + offset,
                        count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
                    for (std::size_t i = 0; i < count; ++i) {
                        stage_host[i] = std::bit_cast<float>(
                            static_cast<std::uint32_t>(stage_u16[i]) << 16);
                    }
                } else if (values.dtype == DType::FP32) {
                    CUDA_CHECK(cudaMemcpy(stage_host.data(),
                        static_cast<const float*>(values.data) + offset,
                        count * sizeof(float), cudaMemcpyDeviceToHost));
                } else if (values.dtype == DType::I32) {
                    stage_i32.resize(count);
                    CUDA_CHECK(cudaMemcpy(stage_i32.data(),
                        static_cast<const std::int32_t*>(values.data) + offset,
                        count * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
                    for (std::size_t i = 0; i < count; ++i) {
                        stage_host[i] = static_cast<float>(stage_i32[i]);
                    }
                } else {
                    return;
                }
                stage_observer(layer, name, std::span<const float>(stage_host));
            };
            stage_trace_ptr = &stage_trace;
        }
        const bool banked =
            prefill_bank && width > 1 &&
            width >= static_cast<std::uint32_t>(gpu::kGroupedDispatchMinColumns) &&
            prefill_bank->begin_chunk(offload_residency->host_table(), stream);
        for (auto& view : offload_plans) { view.bank = banked ? prefill_bank.get() : nullptr; }
        gemma4_layers(input, out, parameters.embedding, parameters.layers, caches, pos,
            gemm, workspace, stream, final_hidden, stage(), moe_workspace.get(), observer_ptr,
            stage_trace_ptr, hf_two_round_geglu, route_trace_ptr,
            offload_plans.empty() ? nullptr : offload_plans.data(), images);
        offload_end_round(width, final_hidden, width > 1, banked);
        (void)force_eager;
    }
    void head_body(int first, int n, int output_first = 0) {
        workspace.reset();
        auto out = head.slice(1, output_first, n);
        // --gemma4-decode-invariant: a decode/verification head call (at most kDecodeInvariantMaxColumns
        // columns) uses the same column-invariant route its layer projections take; a prompt head call
        // keeps the artifact's A16 route (the width gate is inside project/gemma4_logits).
        const bool decode_invariant = !parameters.layers.empty() && parameters.layers.front().decode_invariant;
        core::phase_enter(core::Phase::kHead, stream);
        gemma4_logits(hidden_columns(first, n), out, parameters.final_norm, parameters.output_head,
                      config().final_logit_softcapping, config().rms_norm_eps, gemm, workspace, stream,
                      decode_invariant, parameters.layers.empty() ? ops::LinearRoutes::Exact
                                                                  : parameters.layers.front().q5_routes);
        core::phase_tick(core::Phase::kHead, stream);
    }
    void sample_body(std::int32_t purpose) {
        auto out = step.slice(0, 0, 1);
        auto logical = step.slice(0, 1, 1);
        auto values = logits(1);
        core::phase_enter(core::Phase::kSample, stream);
        ops::sample(values, out, static_cast<int>(config().vocab_size), sampling_device,
            logical, purpose, workspace, stream, sampler_capacity);
        core::phase_tick(core::Phase::kSample, stream);
    }
    void decode_body() {
        core::graph_timing_mark_region(core::GraphRegion::kDecodeBegin, stream);
        layers_body(1);
        core::graph_timing_mark_region(core::GraphRegion::kDecodeLayers, stream);
        head_body(0, 1);
        core::graph_timing_mark_region(core::GraphRegion::kDecodeHead, stream);
        sample_body(ops::kSamplePurposeDecode);
        core::graph_timing_mark_region(core::GraphRegion::kDecodeEnd, stream);
    }
    // The request's speculative statistics as a fresh binding starts them.
    SpeculativeStats fresh_speculative() const {
        SpeculativeStats s;
        if (options.draft_tokens == 0) { return s; }
        s.backend = SpeculativeBackend::Mtp; s.enabled = true; s.draft_window = options.draft_tokens;
        s.accepted_per_position.assign(options.draft_tokens, 0);
        s.rounds_by_draft_length.assign(options.draft_tokens, 0);
        s.round_steps.reserve(request->summary.effective_output_tokens);
        return s;
    }
    // carry = the target's final norm of hidden column `column` (the drafter's backbone input).
    void carry_from(std::int32_t column) {
        ops::rmsnorm(hidden_columns(column, 1), norm_weight(parameters.final_norm, static_cast<int>(config().hidden_size)),
            config().rms_norm_eps, false, carry, stream);
    }
    void observe_head(std::uint32_t first_predictor, std::uint32_t width) {
        if (!options.logits_observer) { return; }
        observed_logits.resize(static_cast<std::size_t>(config().vocab_size) * width);
        CUDA_CHECK(cudaMemcpyAsync(observed_logits.data(), head.data, observed_logits.size() * sizeof(std::uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        options.logits_observer(first_predictor, width, observed_logits);
    }
    // Diagnostic only (INFERNIX_MM_ROUTE_SNAPSHOT): after a verification round has synchronized, read
    // the per-layer slab the captured round filled right after each router and print one parseable
    // record per layer. The slab holds the latest round's ids; every layer of every round overwrites
    // its own slot, so no record outlives its round.
    void dump_verify_routes(std::uint32_t base, std::uint32_t width) {
        if (!verify_route_enabled || verify_route_slab.p == nullptr) { return; }
        const std::size_t ids = static_cast<std::size_t>(width) * ops::gemma4_moe::kRouterTopK;
        if (ids > verify_route_stride) { return; }
        CUDA_CHECK(cudaMemcpyAsync(verify_route_host.data(), verify_route_slab.p,
                                   verify_route_host.size() * sizeof(std::uint32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t layer = 0; layer < parameters.layers.size(); ++layer) {
            const std::uint32_t* row = verify_route_host.data() + layer * verify_route_stride;
            std::string line = "VERIFY_ROUTE base=" + std::to_string(base) + " width=" +
                               std::to_string(width) + " layer=" + std::to_string(layer) + " ids=";
            for (std::size_t i = 0; i < ids; ++i) {
                if (i != 0) { line += ','; }
                line += std::to_string(row[i]);
            }
            diagnostic(line);
        }
    }
    // One MTP round over the uploaded slots: `drafts` drafter steps from the carry, all querying at the
    // last fed position; the verify forward of the anchor and the drafts (writing their K/V); the
    // target's logits and argmaxes; then the acceptance (greedy prefix match, or for a sampled row
    // rejection sampling against the one-hot drafts), which writes the licensed tokens and counts.
    // Reads and writes only io, the caches and the workspace, so it is captured once and replayed.
    void round_body(std::uint32_t drafts) {
        core::graph_timing_mark_region(core::GraphRegion::kRoundBegin, stream);
        auto* slots = static_cast<std::int32_t*>(round.data);
        const Tensor position(slots + kRoundPosition, DType::I32, {1});
        for (std::uint32_t i = 0; i < drafts; ++i) {
            workspace.reset();
            const Tensor token(slots + kRoundIds + i, DType::I32, {1});
            Tensor next(slots + kRoundIds + i + 1, DType::I32, {1});
            gemma4_draft_step(token, position, carry, next, parameters.embedding, *parameters.draft, caches, gemm,
                workspace, device.execution_view());
        }
        core::graph_timing_mark_region(core::GraphRegion::kRoundDrafts, stream);
        verify_body(drafts);
    }
    // The verify half of a round for `drafts` drafts: the verify forward of the anchor and the drafts (K/V written at
    // fed..fed+drafts), the head, the argmaxes and the acceptance.
    void verify_body(std::uint32_t drafts) {
        auto* slots = static_cast<std::int32_t*>(round.data);
        const auto width = static_cast<int>(drafts + 1);
        workspace.reset();
        const Tensor verify_ids(slots + kRoundIds, DType::I32, {width});
        const Tensor verify_positions(slots + kRoundVerify, DType::I32, {width});
        auto columns = hidden_columns(0, width);
        // A verification round is a narrow decode round for the dynamic frame tier: no prefill bank,
        // the assist serves the misses, and the round boundary still runs the residency's policy.
        offload_begin_round();
        for (auto& view : offload_plans) { view.bank = nullptr; }
        Gemma4RouteSnapshot route_snapshot;
        const Gemma4RouteSnapshot* route_snapshot_ptr = nullptr;
        if (verify_route_enabled) {
            route_snapshot.slab = static_cast<std::uint32_t*>(verify_route_slab.p);
            route_snapshot.stride = verify_route_stride;
            route_snapshot_ptr = &route_snapshot;
        }
        gemma4_layers(verify_ids, columns, parameters.embedding, parameters.layers, caches, verify_positions, gemm,
            workspace, stream, true, nullptr, moe_workspace.get(), nullptr, nullptr, hf_two_round_geglu,
            nullptr, offload_plans.empty() ? nullptr : offload_plans.data(), nullptr,
            route_snapshot_ptr);
        offload_end_round(static_cast<std::uint32_t>(width), true, false, false);
        core::graph_timing_mark_region(core::GraphRegion::kRoundVerify, stream);
        head_body(0, width);
        const auto vocab = static_cast<std::int32_t>(config().vocab_size);
        const Tensor targets(slots + kRoundTargets, DType::I32, {width, 1});
        Tensor flat_targets(slots + kRoundTargets, DType::I32, {width});
        ops::argmax(logits(width), flat_targets, vocab, stream);
        core::graph_timing_mark_region(core::GraphRegion::kRoundHead, stream);
        const Tensor verify_logits(head.data, DType::BF16, {vocab, width, 1});
        const Tensor draft_ids(slots + kRoundIds + 1, DType::I32, {static_cast<int>(drafts), 1});
        const Tensor extents(slots + kRoundExtent, DType::I32, {1});
        Tensor lengths(slots + kRoundLength, DType::I32, {1});
        Tensor anchors(slots + kRoundAnchor, DType::I32, {1});
        Tensor licensed(slots + kRoundLicensed, DType::I32, {width, 1});
        Tensor licensed_counts(slots + kRoundCount, DType::I32, {1});
        Tensor accepted(slots + kRoundAccepted, DType::I32, {1});
        ops::speculative_accept_greedy_drafts(targets, verify_logits, draft_ids, extents, lengths, anchors, licensed,
            licensed_counts, accepted, vocab, sampling_device, workspace, stream, sampler_capacity);
        core::graph_timing_mark_region(core::GraphRegion::kRoundEnd, stream);
    }
    void capture_round_graph() {
        capture_probed(round_probe, "round",
                       round_definition, [this] { round_body(options.draft_tokens); });
        round_graph.instantiate(round_definition);
        round_graph.upload(stream);
    }
    // ---- adaptive MTP drafting (options.adaptive_draft, mtp_adaptive.h) -------------------------------
    // Draft step i: the production step from the carry (id i+1, the carry), the raw log-probability of id i+1 into slot
    // kRoundConfidence+i, and a copy of that one float to host_confidence[i] for the host's decision. The eager path
    // (graphs off, warm-up) runs this same body.
    void adaptive_draft_body(std::uint32_t i) {
        auto* slots = static_cast<std::int32_t*>(round.data);
        workspace.reset();
        const Tensor position(slots + kRoundPosition, DType::I32, {1});
        const Tensor token(slots + kRoundIds + i, DType::I32, {1});
        Tensor next(slots + kRoundIds + i + 1, DType::I32, {1});
        Tensor confidence(slots + kRoundConfidence + i, DType::FP32, {1, 1});
        gemma4_draft_step(token, position, carry, next, parameters.embedding, *parameters.draft, caches, gemm,
            workspace, device.execution_view(), nullptr, &confidence);
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(host_confidence.data()) + i, slots + kRoundConfidence + i,
                                   sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
    }
    // The verify half at `drafts` drafts, preceded by its extent word copied from the constant host table, so the host's
    // decision needs no upload before the launch.
    void adaptive_verify_body(std::uint32_t drafts) {
        auto* slots = static_cast<std::int32_t*>(round.data);
        CUDA_CHECK(cudaMemcpyAsync(slots + kRoundExtent, static_cast<std::int32_t*>(host_extents.data()) + drafts,
                                   sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        verify_body(drafts);
    }
    void capture_adaptive_draft_graphs() {
        for (std::uint32_t i = 0; i < options.draft_tokens; ++i) {
            adaptive_draft_graphs[i].reset();
            adaptive_draft_definitions[i].reset();
            adaptive_draft_definitions[i].capture(stream, [this, i] { adaptive_draft_body(i); });
            adaptive_draft_graphs[i].instantiate(adaptive_draft_definitions[i]);
            adaptive_draft_graphs[i].upload(stream);
        }
    }
    void capture_adaptive_verify_graphs() {
        for (std::uint32_t k = 1; k <= options.draft_tokens; ++k) {
            adaptive_verify_graphs[k - 1].reset();
            adaptive_verify_definitions[k - 1].reset();
            adaptive_verify_definitions[k - 1].capture(stream, [this, k] { adaptive_verify_body(k); });
            adaptive_verify_graphs[k - 1].instantiate(adaptive_verify_definitions[k - 1]);
            adaptive_verify_graphs[k - 1].upload(stream);
        }
    }
    // One adaptive round over uploaded slots and a set carry: draft up to `limit` tokens, reading each confidence on the
    // host and stopping at the first draft at or below the floor (the crossing draft is kept); then launch the verify
    // graph of exactly the drafts made, and return that count. Every draft launch is one graph; every
    // decision costs one stream synchronisation except after the last permitted draft; the verify launch is followed by
    // the caller's one readback synchronisation, as in a fixed round.
    std::uint32_t adaptive_round(std::uint32_t limit, runtime::ExecutionTimingRecorder& timing) {
        const auto* confidence = static_cast<const std::int32_t*>(host_confidence.data());
        std::uint32_t made = limit;
        for (std::uint32_t i = 0; i < limit; ++i) {
            adaptive_draft_graphs[i].launch(stream);
            if (i + 1 == limit) { break; }
            synchronize(&timing);
            timing.resume_submit();
            const float value = std::bit_cast<float>(confidence[i]);
            if (!adaptive_mtp_valid(value, static_cast<std::uint32_t>(parameters.draft->vocab))) {
                throw runtime::RecoverableExecutionError("Gemma4 adaptive MTP read an invalid draft confidence");
            }
            if (adaptive_mtp_crosses(value)) { made = i + 1; break; }
        }
        adaptive_verify_graphs[made - 1].launch(stream);
        return made;
    }
    // After the round has synchronised: the host's decision, the executed widths and every slot beyond them must agree
    // (nothing past the cut ran or wrote), and the confidence the host read must be the one the device wrote.
    void check_adaptive_round(const std::int32_t* slots, std::uint32_t limit, std::uint32_t made) const {
        const auto* host = static_cast<const std::uint32_t*>(host_confidence.data());
        const auto bad = [](const char* what) { throw runtime::RecoverableExecutionError(what); };
        if (made < 1 || made > limit || slots[kRoundExtent] != static_cast<std::int32_t>(made)) {
            bad("Gemma4 adaptive MTP round did not run the width the host chose");
        }
        for (std::uint32_t i = 0; i < kMaxDraftTokens; ++i) {
            const auto bits = static_cast<std::uint32_t>(slots[kRoundConfidence + i]);
            if (i >= made) {
                if (bits != kConfidenceSentinel || host[i] != kConfidenceSentinel || slots[kRoundIds + 1 + i] != 0) {
                    bad("Gemma4 adaptive MTP round wrote a draft past its cut");
                }
            } else if (bits != host[i] || !adaptive_mtp_valid(std::bit_cast<float>(bits),
                                                              static_cast<std::uint32_t>(parameters.draft->vocab))) {
                bad("Gemma4 adaptive MTP confidence is stale or invalid");
            }
        }
        for (std::uint32_t j = made + 1; j < kRoundWidth; ++j) {
            if (slots[kRoundTargets + j] != 0) { bad("Gemma4 adaptive MTP verify wrote past its width"); }
        }
    }
    // Dev-only graph attribution (core/graph_timing.h). A probe's event nodes live inside the graph
    // it captures, so the probe is armed immediately before the capture and closed after it; a
    // thrown capture aborts the arm so a stale thread-local capture cannot mark a later graph.
    template <typename Body>
    void capture_probed(core::GraphProbe& probe, const char* name, DecodeGraphDefinition& definition,
                        Body&& body) {
        probe.begin_capture(name, stream, graph_sampled_layers,
                            static_cast<int>(parameters.layers.size()));
        try {
            definition.capture(stream, body);
        } catch (...) {
            probe.abort_capture();
            throw;
        }
        probe.end_capture();
    }
    // The layers whose phase brackets are marked. Default: the first two (sliding) and the first
    // global layer, so one global-attention layer's K/V work is sampled beside a sliding one.
    // INFERNIX_GRAPH_TIMING_LAYERS=all marks every layer (a labelled high-overhead run), or a comma
    // list such as "0,15" marks exactly those layers.
    void select_graph_sampled_layers() {
        graph_sampled_layers.clear();
        if (!core::graph_timing_enabled()) { return; }
        const auto count = static_cast<int>(parameters.layers.size());
        if (count == 0) { return; }
        const char* text = std::getenv("INFERNIX_GRAPH_TIMING_LAYERS");
        if (text != nullptr && std::strcmp(text, "all") == 0) {
            for (int layer = 0; layer < count && layer < 32; ++layer) { graph_sampled_layers.push_back(layer); }
            return;
        }
        if (text != nullptr && *text != '\0') {
            const char* cursor = text;
            while (*cursor != '\0' && graph_sampled_layers.size() < 32) {
                char* end = nullptr;
                const long value = std::strtol(cursor, &end, 10);
                if (end == cursor) { break; }
                if (value >= 0 && value < count) { graph_sampled_layers.push_back(static_cast<int>(value)); }
                cursor = *end == ',' ? end + 1 : end;
            }
            return;
        }
        graph_sampled_layers.push_back(0);
        if (count > 1) { graph_sampled_layers.push_back(1); }
        for (int layer = 2; layer < count; ++layer) {
            if (parameters.layers[static_cast<std::size_t>(layer)].global_layer) {
                graph_sampled_layers.push_back(layer);
                break;
            }
        }
    }
    void prepare_graphs() {
        // All graphs are instantiated/uploaded at startup. Ordinary units only replay them.
        select_graph_sampled_layers();
        // Warm eager calls settle cuBLAS and module initialization before stream capture.
        CUDA_CHECK(cudaMemsetAsync(io.base(), 0, io.capacity(), stream));
        sampling_host.nonfinite = static_cast<std::int32_t*>(step.data) + 2;
        upload_pinned(sampling_device, &sampling_host, sizeof(sampling_host), stream);
        const auto width = std::min(options.prefill_chunk, capacity());
        std::iota(host_positions.begin(), host_positions.end(), 0);
        upload_pinned(positions.data, host_positions.data(), width * sizeof(std::int32_t), stream);
        layers_body(width);
        head_body(0, std::min<int>(width, options.causal_scoring ? kScoreTile : 1));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // Decode uses position zero during preparation; no live state exists yet.
        CUDA_CHECK(cudaMemsetAsync(positions.data, 0, sizeof(std::int32_t), stream));
        decode_body();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // Settle the wide sampler's module load eagerly: a later recapture of the decode graph for
        // a top_k above 20 must not meet a first kernel launch inside stream capture.
        sampler_capacity = ops::kSamplingMaxTopK;
        sample_body(ops::kSamplePurposeDecode);
        sampler_capacity = ops::kSamplingFastTopK;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        capture_probed(decode_probe, "decode", decode_definition, [this] { decode_body(); });
        decode_graph.instantiate(decode_definition);
        decode_graph.upload(stream);
        decode_graph.launch(stream);
        decode_probe.note_launch(stream);
        if (parameters.draft) {
            // A round at position zero (no live state yet), eagerly at both sampler widths first so no
            // module loads inside the capture; the full-width round is the graph's.
            for (const auto width : {ops::kSamplingMaxTopK, ops::kSamplingFastTopK}) {
                sampler_capacity = width;
                round_body(options.draft_tokens);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            capture_round_graph();
            round_graph.launch(stream);
            round_probe.note_launch(stream);
            if (options.adaptive_draft) {
                // Every draft step and verify width eagerly at both sampler widths first (module loads, cuBLAS shapes),
                // then one graph each; the warm launches fall inside the graph-memory window.
                for (const auto width : {ops::kSamplingMaxTopK, ops::kSamplingFastTopK}) {
                    sampler_capacity = width;
                    for (std::uint32_t i = 0; i < options.draft_tokens; ++i) { adaptive_draft_body(i); }
                    for (std::uint32_t k = 1; k <= options.draft_tokens; ++k) { adaptive_verify_body(k); }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                capture_adaptive_draft_graphs();
                capture_adaptive_verify_graphs();
                for (std::uint32_t i = 0; i < options.draft_tokens; ++i) { adaptive_draft_graphs[i].launch(stream); }
                for (std::uint32_t k = 1; k <= options.draft_tokens; ++k) { adaptive_verify_graphs[k - 1].launch(stream); }
            }
        }
        for (std::size_t i = 0; i < kGraphWidths.size(); ++i) {
            if (kGraphWidths[i] > options.prefill_chunk || kGraphWidths[i] > capacity()) { continue; }
            auto& graph = prefill_graphs[i];
            capture_probed(prefill_probes[i], "prefill", graph.definition, [this, i] {
                core::graph_timing_mark_region(core::GraphRegion::kPrefillBegin, stream);
                layers_body(kGraphWidths[i]);
                core::graph_timing_mark_region(core::GraphRegion::kPrefillLayers, stream);
            });
            graph.executable.instantiate(graph.definition);
            graph.executable.upload(stream);
            graph.executable.launch(stream);
            prefill_probes[i].note_launch(stream);
        }
        if (options.prefill_chunk <= capacity() &&
            std::find(kGraphWidths.begin(), kGraphWidths.end(), options.prefill_chunk) != kGraphWidths.end()) {
            // The full-chunk forward whose final hidden state nothing reads (an intermediate prompt chunk).
            capture_probed(partial_prefill_probe, "prefill-partial", partial_prefill_graph.definition, [this] {
                core::graph_timing_mark_region(core::GraphRegion::kPrefillBegin, stream);
                layers_body(options.prefill_chunk, false);
                core::graph_timing_mark_region(core::GraphRegion::kPrefillLayers, stream);
            });
            partial_prefill_graph.executable.instantiate(partial_prefill_graph.definition);
            partial_prefill_graph.executable.upload(stream);
            partial_prefill_graph.executable.launch(stream);
            partial_prefill_probe.note_launch(stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        workspace.reset();
    }
    void select_sampler(const ResolvedSamplingParameters& s) {
        const std::int32_t needed =
            s.top_k > ops::kSamplingFastTopK ? ops::kSamplingMaxTopK : ops::kSamplingFastTopK;
        if (needed == sampler_capacity) { return; }
        sampler_capacity = needed;
        if (!options.use_cuda_graph) { return; }
        // Earlier work on the stream finishes before the old executable is released.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        decode_graph.reset();
        decode_definition.reset();
        capture_probed(decode_probe, "decode", decode_definition, [this] { decode_body(); });
        decode_graph.instantiate(decode_definition);
        decode_graph.upload(stream);
        if (parameters.draft) {
            round_graph.reset();
            round_definition.reset();
            capture_round_graph();
            if (options.adaptive_draft) { capture_adaptive_verify_graphs(); } // they embed the sampler too
        }
    }
    void upload_sampler() {
        const auto& s = request->sampling;
        select_sampler(s);
        sampling_host = {};
        sampling_host.temperature = s.temperature; sampling_host.top_k = s.top_k;
        sampling_host.top_p = s.top_p; sampling_host.min_p = s.min_p;
        sampling_host.presence_penalty = s.presence_penalty;
        sampling_host.frequency_penalty = s.frequency_penalty;
        sampling_host.repetition_penalty = s.repetition_penalty; sampling_host.seed = s.seed;
        sampling_host.nonfinite = static_cast<std::int32_t*>(step.data) + 2;
        // Generated counts (presence/frequency, OpenAI semantics) vs prompt counts (the
        // repetition penalty's prompt-inclusive history basis): ledger[0, prompt) is the prompt,
        // the tail the committed output.
        std::fill(host_counts.begin(), host_counts.end(), 0);
        const std::size_t prompt_tokens = std::min(request->tokens.size(), ledger.size());
        for (std::size_t i = prompt_tokens; i < ledger.size(); ++i) { ++host_counts[ledger[i]]; }
        upload_pinned(counts.data, host_counts.data(), counts.bytes(), stream);
        if (s.presence_penalty != 0 || s.frequency_penalty != 0 || s.repetition_penalty != 1) {
            sampling_host.token_counts = static_cast<std::int32_t*>(counts.data);
        }
        if (s.repetition_penalty != 1) {
            std::fill(host_prompt_counts.begin(), host_prompt_counts.end(), 0);
            for (std::size_t i = 0; i < prompt_tokens; ++i) { ++host_prompt_counts[ledger[i]]; }
            upload_pinned(prompt_counts.data, host_prompt_counts.data(), prompt_counts.bytes(),
                          stream);
            sampling_host.prompt_counts = static_cast<std::int32_t*>(prompt_counts.data);
        }
        upload_pinned(sampling_device, &sampling_host, sizeof(sampling_host), stream);
    }
    void synchronize(runtime::ExecutionTimingRecorder* timing = nullptr) {
        if (timing) { timing->begin_wait(); }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (timing) { timing->end_wait(); }
    }
    runtime::ExecutionTiming charge(runtime::ExecutionTiming timing, bool decode_round) noexcept {
        const double seconds = static_cast<double>(timing.elapsed_ns()) * 1e-9;
        if (decode_round) {
            timings.decode_seconds += seconds;
            timings.decode_share_seconds += seconds; // This Program has one lane.
        } else { timings.prefill_seconds += seconds; }
        return timing;
    }
    void diagnostic(const std::string& text, DiagnosticLevel level = DiagnosticLevel::Info) const noexcept {
        try {
            if (options.diagnostics.callback) {
                options.diagnostics.callback(Diagnostic{.level = level, .message = text});
            } else {
                std::fprintf(stderr, "[engine] %s\n", text.c_str());
            }
        } catch (...) {}
    }

    // ---- prefix cache: construction -----------------------------------------------------------
    void create_prefix_cache() {
        const auto& c = config();
        std::vector<KvLayerFact> facts;
        facts.reserve(parameters.layers.size());
        for (const auto& layer : parameters.layers) {
            facts.push_back({layer.global_layer, layer.head_dim, layer.kv_heads});
        }
        const auto geometry = prefix_cache_geometry(facts, c.sliding_window, options.kv_layout());
        const auto identity = prefix::make_layout_identity(facts, c.sliding_window, options.prefill_chunk,
                                                           options.kv_layout(), options.qk_mode);
        std::vector<std::vector<prefix::DevicePlane>> global, sliding;
        for (std::size_t i = 0; i < parameters.layers.size(); ++i) {
            const auto& layer = parameters.layers[i];
            const auto layout = kv_layer_layout(options.kv_layout(), layer.global_layer, layer.head_dim,
                                                layer.kv_heads);
            // KvLayerLayout::planes() order: K codes, K scales (when scaled), then V codes and V
            // scales unless the layer is key-only.
            std::vector<prefix::DevicePlane> planes;
            planes.push_back({static_cast<std::byte*>(keys[i].p), layout.code_page_bytes});
            if (layout.scale_page_bytes != 0) {
                planes.push_back({static_cast<std::byte*>(key_scales[i].p), layout.scale_page_bytes});
            }
            if (layout.stores_value()) {
                planes.push_back({static_cast<std::byte*>(values[i].p), layout.code_page_bytes});
                if (layout.scale_page_bytes != 0) {
                    planes.push_back({static_cast<std::byte*>(value_scales[i].p), layout.scale_page_bytes});
                }
            }
            (layer.global_layer ? global : sliding).push_back(std::move(planes));
        }
        prefix::PrefixCacheConfig cache;
        cache.kv_pages = plan.kv_pages;
        cache.taps = prefix::derive_tap_config(geometry.image_bytes);
        cache.cost.chunk_tokens = options.prefill_chunk;
        cache.cost.token_seconds = kCacheTokenSeconds;
        prefix_cache = std::make_unique<prefix::PrefixCache>(
            cache, geometry, identity, prefix::plan_block_layout(facts, options.kv_layout()),
            prefix::plan_state_image(facts, c.sliding_window, options.kv_layout()), std::move(global),
            std::move(sliding), ring_pages_, options.host_bytes, stream);
    }

    // ---- prefix cache: admission --------------------------------------------------------------
    // The usable snapshots of `tokens` in preference order (the index's choice first; a resumed
    // request takes its deepest), none deeper than `maximum_frontier`. A candidate is usable when
    // its blocks are on the Host (none still being written), it is not on an SSD tier and its
    // image header validates against this process's layout identity.
    PrefixCandidates prefix_candidates(std::span<const TokenId> tokens, std::span<const std::uint64_t> hashes,
                                       std::span<const std::uint64_t> extras, const PromptMedia& media,
                                       std::uint32_t maximum_frontier, bool resumed) {
        PrefixCandidates out;
        const auto n = static_cast<std::uint32_t>(tokens.size());
        if (!prefix_cache || n <= 1 || hashes.size() != n / pc::kBlockTokens) { return out; }
        pc::PrefixCacheIndex& index = prefix_cache->index();
        prefix_cache->poll();
        // With no sequence mapping the cache, a Device copy is a leftover (a write refused its
        // block): none is worth keeping.
        if (!occupied && !binding) { prefix_cache->sweep_device_copies(); }
        pc::MatchResult match = index.match(tokens, hashes, extras, n);
        const auto filling = [](const pc::MatchResult& m) {
            return std::any_of(m.candidates.begin(), m.candidates.end(),
                               [](const pc::MatchCandidate& c) { return c.filling_blocks != 0; });
        };
        if (prefix_cache->transfers_pending() && filling(match)) {
            // Blocks being written land within a copy time: a cached source is not given up for them.
            prefix_cache->drain();
            match = index.match(tokens, hashes, extras, n);
        }
        out.cached_tokens = static_cast<std::uint32_t>(match.path.size()) * pc::kBlockTokens;
        // On the reproducible route only a grid frontier restores to a cold prefill's state
        // (PrefixLane::exact_through); a snapshot elsewhere is skipped. free-cache-resume takes any.
        std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
            return c.filling_blocks != 0 || c.ssd_only_blocks != 0 || c.image_on_ssd_only || c.tail_on_ssd_only ||
                   c.frontier > maximum_frontier || inside_image_span(media, c.frontier) ||
                   (!options.free_cache_resume && c.frontier % options.prefill_chunk != 0) ||
                   !prefix_cache->image_valid(c.snapshot);
        });
        for (const pc::MatchCandidate& c : match.candidates) { out.existing.push_back(c.frontier); }
        const pc::AdmissionChoice choice = index.choose(match, n);
        std::vector<std::size_t> order;
        if (choice.candidate) { order.push_back(*choice.candidate); }
        for (std::size_t i = 0; i < match.candidates.size(); ++i) {
            if (!choice.candidate || i != *choice.candidate) { order.push_back(i); }
        }
        // A resumed request takes its deepest state: a shallower one would replay the tokens past
        // it with prefill arithmetic.
        if (resumed) {
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                return match.candidates[a].frontier > match.candidates[b].frontier;
            });
        }
        for (const std::size_t i : order) {
            const pc::MatchCandidate& c = match.candidates[i];
            PrefixSelection s;
            s.snapshot = c.snapshot;
            s.kind = index.snapshot(c.snapshot).kind;
            s.frontier = c.frontier;
            s.path.assign(match.path.begin(), match.path.begin() + c.path_blocks);
            out.list.push_back(std::move(s));
        }
        return out;
    }

    // The prompt's prefill calls from the grid frontier `frontier`: the plain chunk grid, as a cold
    // prefill runs. The taps the planner places (the generation opener moves forward unless the
    // lineage echoes its replies) are realized at the first full-call boundary at or past them; on the
    // reproducible route none cuts a call, since a narrower call changes the arithmetic of the
    // positions it covers. With free-cache-resume the exact taps (message boundaries and the system
    // turns a frontend re-renders for every request) end a call: a snapshot taken past the point
    // where the next prompt diverges serves nothing.
    void plan_prefill(std::uint32_t frontier, std::span<const std::uint32_t> existing, bool follow_endpoint) {
        const std::uint32_t n = request->summary.prompt_tokens;
        pl.taps = pc::plan_taps(n, frontier, pl.hints, existing, {}, prefix_cache->taps(), !follow_endpoint);
        std::vector<std::uint32_t> cuts;
        if (options.free_cache_resume) {
            for (const pc::PlannedTap& tap : pl.taps) {
                if (tap.placement == pc::TapPlacement::Exact) { cuts.push_back(tap.position); }
            }
        }
        pl.call_ends = prefix::plan_call_ends(frontier, n, options.prefill_chunk, cuts);
        pl.next_call = 0;
    }

    // ---- free-cache-resume: the lane's resident state --------------------------------------------
    // Only on the free route: the reproducible route copies everything, so its bits never depend on
    // which call partition computed the resident state.
    // How many leading `tokens` the lane's Device state holds.
    [[nodiscard]] std::uint32_t resident_common(std::span<const TokenId> tokens, const PromptMedia* media) const {
        if (!options.free_cache_resume) { return 0; }
        const auto limit = std::min(resident.tokens.size(), tokens.size());
        std::size_t common = 0;
        while (common < limit && resident.tokens[common] == tokens[common]) { ++common; }
        // An image the resident state was computed from must be the same image (equal placeholder ids prove nothing),
        // and the shared prefix never ends inside a span.
        const std::vector<ImageIdentity> wanted =
            media == nullptr ? std::vector<ImageIdentity>{} : image_identities(*media, tokens.size());
        return common_image_prefix(resident.media, wanted, static_cast<std::uint32_t>(common));
    }
    // Whether the rings still hold the window [image_start, frontier) of the resident state: no later
    // write wrapped a ring over it.
    [[nodiscard]] bool resident_ring_holds(std::uint32_t frontier) const noexcept {
        const std::uint32_t start = prefix_cache->image_start(frontier);
        const std::uint64_t capacity = static_cast<std::uint64_t>(ring_pages_) * kPage;
        return start >= resident.ring_low && std::uint64_t{start} + capacity >= resident.ring_end;
    }
    // What the lane still holds of a restore at `frontier` for the bound ledger: blocks below the common
    // prefix, the tail page when that prefix reaches the frontier, and the ring window when it is intact.
    [[nodiscard]] prefix::ResidentParts resident_parts(std::uint32_t frontier) const {
        prefix::ResidentParts out;
        const std::uint32_t common = resident_common(ledger, request ? &request->media : nullptr);
        out.blocks = std::min(common, frontier) / pc::kBlockTokens;
        if (common == 0 || common < frontier) { return out; }
        out.tail = true;
        out.image = resident_ring_holds(frontier);
        return out;
    }
    // The frontier a request over `tokens` can continue the lane's state at without any copy (live reuse):
    // the common prefix, leaving at least the last prompt token to compute, when the rings
    // still hold its window; 0 when none.
    [[nodiscard]] std::uint32_t live_frontier(std::span<const TokenId> tokens, const PromptMedia* media,
                                              std::uint32_t maximum) const {
        if (!prefix_cache || tokens.size() < 2) { return 0; }
        const std::uint32_t live = std::min({resident_common(tokens, media), static_cast<std::uint32_t>(tokens.size() - 1),
                                             maximum});
        return live != 0 && resident_ring_holds(live) ? live : 0;
    }

    // Records a prefill or replay call over [first, first + width): a full call on the chunk grid that
    // continues the exact prefix extends it.
    void note_grid_call(std::uint32_t first, std::uint32_t width) noexcept {
        if (first == pl.exact_through && first % options.prefill_chunk == 0 && width == options.prefill_chunk) {
            pl.exact_through = first + width;
        }
    }

    // The end of the state the cache may take from this sequence: its valid frontier with
    // free-cache-resume, else the exact grid prefix.
    [[nodiscard]] std::uint32_t publishable() const noexcept {
        return options.free_cache_resume ? fed : pl.exact_through;
    }

    // Exclusive end of the prefill call that starts at `fed`. advance_prefill takes every prefill call's
    // end from here (a cache-off or non-reusing request has no planned calls and ends at the prompt, then
    // chunk-capped there).
    std::uint32_t next_call_end() {
        const std::uint32_t prompt = request->summary.prompt_tokens;
        while (pl.next_call < pl.call_ends.size() && pl.call_ends[pl.next_call] <= fed) { ++pl.next_call; }
        return pl.next_call < pl.call_ends.size() ? pl.call_ends[pl.next_call] : prompt;
    }

    // ---- prefix cache: publication ------------------------------------------------------------
    // Publishes the full blocks below `frontier` and below publishable(): positions whose input token is
    // in the committed ledger and whose KV this sequence computed (on the reproducible route, full grid
    // prefill calls only).
    // Nothing past `fed` is ever published, so a rejected or uncommitted write reaches no block and no
    // snapshot (plan §8.4 invariant 1). Each new block is written through to the Host at once; a block
    // already cached stays as it is.
    void publish_blocks(std::uint32_t frontier) {
        if (!prefix_cache || !pl.active) { return; }
        frontier = std::min({frontier, publishable(), static_cast<std::uint32_t>(ledger.size())});
        const std::uint32_t blocks = frontier / pc::kBlockTokens;
        std::vector<pc::NodeRef> fresh;
        std::vector<std::uint32_t> pages;
        while (pl.path.size() < blocks) {
            const auto b = static_cast<std::uint32_t>(pl.path.size());
            const std::span<const TokenId> tokens(ledger.data() + static_cast<std::size_t>(b) * pc::kBlockTokens,
                                                  pc::kBlockTokens);
            while (pl.hashes.size() <= b) {
                const std::size_t at = pl.hashes.size();
                const std::uint64_t previous = at == 0 ? pc::kRootLookupHash : pl.hashes[at - 1];
                pl.hashes.push_back(pc::block_lookup_hash(
                    previous, std::span<const TokenId>(ledger.data() + at * pc::kBlockTokens, pc::kBlockTokens),
                    extra_of_block(at)));
            }
            const pc::NodeRef parent = b == 0 ? pc::NodeRef{} : pl.path.back();
            const pc::InsertResult result = prefix_cache->insert_block(parent, pl.hashes[b], tokens, b, extra_of_block(b));
            pl.path.push_back(result.node);
            if (result.device_attached) {
                pl.owned.push_back(result.node);
                fresh.push_back(result.node);
                pages.push_back(b);
            }
        }
        prefix_cache->write_blocks(fresh, pages);
    }

    // A snapshot of the sequence's state at its frontier `fed`, Host-born; only where publishable() ends
    // (on the reproducible route, the end of the exact prefix: the one state a cold prefill reaches too).
    void prefix_capture(pc::SnapshotKind kind, bool resume_point) {
        const std::uint32_t F = fed;
        const std::uint32_t k = F / pc::kBlockTokens;
        if (F == 0 || F != publishable() || pl.path.size() < k || F > ledger.size()) { return; }
        pc::PrefixCacheIndex& index = prefix_cache->index();
        prefix::PrefixCache::Capture c;
        c.id = ++next_capture;
        c.anchor = k == 0 ? pc::NodeRef{} : pl.path[k - 1];
        c.frontier = F;
        c.tail.assign(ledger.begin() + static_cast<std::ptrdiff_t>(k) * pc::kBlockTokens,
                      ledger.begin() + static_cast<std::ptrdiff_t>(F));
        c.tail_page = k;
        c.kind = kind;
        // A paused request's frontier is its own resume point: its image is admitted over any
        // retained snapshot that is not pinned. The claim only admits it.
        c.claim = resume_point ? std::numeric_limits<double>::infinity()
                               : index.estimate_priority(pl.deepest, F, !c.tail.empty());
        c.meta.opener = kind != pc::SnapshotKind::Endpoint &&
                        std::any_of(pl.hints.begin(), pl.hints.end(), [&](const pc::TapHint& hint) {
                            return hint.kind == pc::TapHintKind::GenerationOpener && hint.position == F;
                        });
        c.meta.lineage_echo = pl.resume && index.valid(*pl.resume) &&
                              index.snapshot(*pl.resume).kind == pc::SnapshotKind::Endpoint;
        // The request's first capture supersedes the snapshot it resumed from, which then serves
        // only requests diverging before this one.
        const bool supersede = !pl.captured && pl.resume && index.valid(*pl.resume);
        if (supersede) {
            c.supersedes = *pl.resume;
            const std::uint32_t from = index.snapshot(*pl.resume).frontier;
            if (from < F) { c.continuation.assign(ledger.begin() + from, ledger.begin() + F); }
        }
        const std::uint64_t id = c.id;
        if (prefix_cache->capture(std::move(c))) {
            pl.captures.push_back(id);
            pl.captured = true;
            pl.deepest = F;
            if (supersede) { pl.superseded = pl.resume; }
        }
    }

    // Whether a snapshot at `boundary` still pays given the deepest one of the lineage.
    [[nodiscard]] bool tap_far_enough(std::uint32_t boundary, bool forward) const noexcept {
        return boundary >= pl.deepest + pc::kBlockTokens || (forward && boundary > pl.deepest);
    }

    // The planned taps due at call boundary `boundary`: an exact tap ends a call; a flexible one is
    // realized at the first boundary at or past it, or at the start of the prompt's final call.
    bool take_due_taps(std::uint32_t boundary, bool final_next, bool& is_boundary, bool& forward) {
        bool due = false;
        std::erase_if(pl.taps, [&](const pc::PlannedTap& tap) {
            if (tap.position > boundary && !(final_next && tap.placement == pc::TapPlacement::Flexible)) {
                return false;
            }
            due = true;
            is_boundary = is_boundary || tap.boundary;
            forward = forward || tap.forward;
            return true;
        });
        return due;
    }

    // After a prefill call ending at `fed`: publish its blocks and realize the taps due here. The
    // prompt's end is always offered as a tap, so a next turn that extends this prompt resumes there.
    // On the reproducible route that tap exists only when the prompt ends on the grid, so the prompt's
    // deepest grid state (the start of its final, partial call) is offered instead: a next turn then
    // replays at most one chunk of this prompt.
    void after_prefill_call() {
        if (!pl.active) { return; }
        publish_blocks(fed);
        const std::uint32_t prompt = request->summary.prompt_tokens;
        bool is_boundary = false, forward = false;
        if (fed >= prompt) {
            if (fed == publishable() && tap_far_enough(fed, true)) { prefix_capture(pc::SnapshotKind::Tap, false); }
            return;
        }
        const bool final_next = next_call_end() == prompt;
        const bool deepest = !options.free_cache_resume && final_next && prompt % options.prefill_chunk != 0;
        if (deepest) { forward = true; }
        if ((take_due_taps(fed, final_next, is_boundary, forward) || deepest) && tap_far_enough(fed, forward)) {
            prefix_capture(is_boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap, false);
        }
    }

    // Host captures land after the call that took them; only notify admission after publication.
    bool prefix_publications_observed() {
        if (!prefix_cache) { return false; }
        prefix_cache->poll();
        const auto& count = prefix_cache->counters();
        const auto now = count.taps_created + count.endpoints_created;
        return std::exchange(prefix_publications_seen, now) != now;
    }

    // The end of a consistent sequence (finish, abort, pause): its remaining blocks and an endpoint
    // snapshot at the committed frontier when publishable() reaches it (always with free-cache-resume; on
    // the reproducible route a pausing sequence past the exact prefix resumes from its last grid snapshot
    // and replays the rest on the chunk grid).
    std::exception_ptr prefix_finish(bool pausing) noexcept {
        if (!prefix_cache || !pl.active || !state_valid) { return {}; }
        try {
            publish_blocks(fed);
            const std::uint32_t F = fed;
            const bool far_enough = F >= pl.deepest + pc::kBlockTokens || (pausing && F > pl.deepest) ||
                                    (pl.close_endpoint && F >= pl.deepest + pc::kMinimumForwardTokens);
            if (far_enough && pl.path.size() >= F / pc::kBlockTokens) {
                prefix_capture(pc::SnapshotKind::Endpoint, pausing);
            }
            if (options.free_cache_resume) {
                resident.tokens.assign(ledger.begin(), ledger.begin() + static_cast<std::ptrdiff_t>(F));
                resident.media = request ? image_identities(request->media, F) : std::vector<ImageIdentity>{};
                resident.ring_low = ring_low;
                resident.ring_end = std::max(physical_written, fed);
            }
        } catch (const std::exception& error) {
            diagnostic(std::string("Gemma4: publishing the prefix cache failed: ") + error.what(),
                       DiagnosticLevel::Warning);
            pl.withdraw = true;
            clear_prefix_after_release = true;
            return std::current_exception();
        } catch (...) {
            pl.withdraw = true;
            clear_prefix_after_release = true;
            return std::current_exception();
        }
        return {};
    }

    // The prompt tokens past the reused prefix that this request's accepted captures made
    // reusable for a later request (Anthropic's cache_creation_input_tokens).
    [[nodiscard]] std::optional<std::uint32_t> prefix_created_tokens() const noexcept {
        if (!prefix_cache || !pl.active) { return std::nullopt; }
        const std::uint32_t deepest = std::min(pl.deepest, request->summary.prompt_tokens);
        return deepest > pl.reused ? deepest - pl.reused : 0U;
    }

    // ---- prefix cache: release ----------------------------------------------------------------
    // After a non-finite failure or an invalid state, once the pins are released
    // (hybrid-prefix-cache-spec §7.8): the sequence's captures land, then its blocks (with what
    // later requests built on them) and its snapshots leave the cache, so a resend resumes from
    // what was cached before it. What another pin still holds waits in prefix_withdrawal.
    std::exception_ptr prefix_withdraw() noexcept {
        try {
            prefix_cache->drain(); // each capture pins its anchor until it has landed and published
            for (const std::uint64_t id : pl.captures) {
                if (const auto result = prefix_cache->capture_result(id); result && result->created) {
                    prefix_withdrawal.snapshots.push_back(result->snapshot);
                }
                prefix_cache->forget_capture(id);
            }
            const bool published = !pl.captures.empty() || !pl.owned.empty();
            prefix_withdrawal.nodes.insert(prefix_withdrawal.nodes.end(), pl.owned.begin(), pl.owned.end());
            const std::uint32_t removed = prefix_cache->index().withdraw(prefix_withdrawal);
            // The snapshot its first capture superseded serves again.
            if (pl.superseded && prefix_cache->index().valid(*pl.superseded)) {
                prefix_cache->index().unsupersede(*pl.superseded);
            }
            if (published) {
                diagnostic("Gemma4: withdrew " + std::to_string(removed) +
                               " prefix-cache entries a failed request published",
                           DiagnosticLevel::Warning);
            }
        } catch (...) {
            // What it published cannot be told apart now: the cache is emptied.
            clear_prefix_after_release = true;
            return std::current_exception();
        }
        return {};
    }

    // Gives back everything the sequence holds in the cache: the selection's pins, the mapped
    // path, its Device copies (the pages go with the sequence; their bytes are on the Host) and,
    // for a failed sequence, what it published.
    std::exception_ptr release_prefix(bool invalid) noexcept {
        if (!prefix_cache) { return {}; }
        if (invalid && pl.active) { pl.withdraw = true; }
        if (invalid || pl.withdraw) { resident = {}; } // the Device state is not vouched for
        pc::PrefixCacheIndex& index = prefix_cache->index();
        std::exception_ptr failure;
        try {
            if (pl.pinned_snapshot) { index.unpin_snapshot(*pl.pinned_snapshot); }
            if (!pl.path.empty()) { index.release_path(pl.path); }
        } catch (...) {
            clear_prefix_after_release = true;
            failure = std::current_exception();
        }
        try {
            if (pl.withdraw) {
                if (auto error = prefix_withdraw(); !failure) { failure = std::move(error); }
            } else {
                for (const std::uint64_t id : pl.captures) { prefix_cache->forget_capture(id); }
                // Entries an earlier withdrawal found pinned go once nothing pins them.
                if (!prefix_withdrawal.empty()) { (void)index.withdraw(prefix_withdrawal); }
            }
            prefix_cache->poll();
            prefix_cache->sweep_device_copies();
        } catch (...) {
            clear_prefix_after_release = true;
            if (!failure) { failure = std::current_exception(); }
        }
        pl = PrefixLane{};
        if (clear_prefix_after_release) { reset_prefix_cache(); }
        return failure;
    }

    // The cache is emptied: after a failure it may hold state no one can vouch for.
    void reset_prefix_cache() noexcept {
        if (!prefix_cache) { return; }
        prefix_withdrawal = {};
        clear_prefix_after_release = false;
        pl = PrefixLane{};
        resident = {};
        prefix_cache->clear();
    }

    [[nodiscard]] HybridPrefixCacheStats prefix_stats() const noexcept {
        HybridPrefixCacheStats out;
        if (!prefix_cache) { return out; }
        const pc::PrefixIndexStats index = prefix_cache->index().stats();
        const prefix::PrefixCacheCounters& count = prefix_cache->counters();
        out.nodes = index.nodes;
        out.snapshots = index.snapshots;
        out.device_resident_blocks = index.device_resident_blocks;
        out.device_evictable_blocks = index.device_evictable_blocks;
        out.host_slabs = index.host_slab_limit;
        out.host_free_slabs = index.host_free_slabs;
        out.host_slab_bytes = prefix_cache->host_layout().slab_bytes;
        out.snapshot_hits = index.snapshot_hits;
        out.reused_tokens = count.reused_tokens;
        out.blocks_inserted = count.blocks_inserted;
        out.blocks_duplicate = count.blocks_duplicate;
        out.taps_created = count.taps_created;
        out.taps_skipped = count.taps_skipped;
        out.endpoints_created = count.endpoints_created;
        out.host_image_writes = count.host_image_writes;
        out.host_block_writes = count.host_block_writes;
        out.host_image_restores = count.host_image_restores;
        out.host_block_restores = count.host_block_restores;
        out.host_write_bytes = count.host_write_bytes;
        out.host_restore_bytes = count.host_restore_bytes;
        out.evicted_blocks = index.device_block_evictions;
        out.host_snapshot_evictions = index.host_snapshot_evictions;
        out.host_dead_reclaims = index.host_dead_reclaims;
        out.unbacked_node_losses = index.unbacked_node_losses;
        out.held_snapshots = index.held_snapshots;
        out.held_device_evictions = index.held_device_evictions;
        out.held_snapshot_losses = index.held_snapshot_losses;
        out.held_host_refusals = index.held_host_refusals;
        return out;
    }
    // final_hidden: whether anything reads this forward's final hidden state (the head, a scored column or
    // the MTP carry). When nothing does, skip the last layer's tail after its K/V append;
    // hidden then holds no model state, so carry_column is left unset.
    void run_layers(std::span<const TokenId> tokens, std::uint32_t first,
                    runtime::ExecutionTimingRecorder* timing = nullptr, bool final_hidden = true,
                    bool force_eager = false) {
        if (tokens.empty() || tokens.size() > options.prefill_chunk || first != fed ||
            tokens.size() > capacity() - first) {
            throw std::logic_error("Gemma4 forward exceeds the valid frontier or capacity");
        }
        if (timing) { timing->resume_submit(); prefill_timer.start(); }
        for (std::size_t i = 0; i < tokens.size(); ++i) { host_positions[i] = static_cast<int>(first + i); }
        upload_pinned(ids.data, tokens.data(), tokens.size_bytes(), stream);
        upload_pinned(positions.data, host_positions.data(), tokens.size() * sizeof(std::int32_t), stream);
        // Image spans of this call: encode each image and place its rows over the placeholder embeddings. The call
        // runs eagerly (the rows and span bounds are per-call kernel parameters no captured graph holds).
        Gemma4ImageRows images;
        const bool has_images = prepare_images(first, static_cast<std::uint32_t>(tokens.size()), images);
        if (has_images) { force_eager = true; }
        physical_written = first + static_cast<std::uint32_t>(tokens.size());
        const bool skip_tail = !final_hidden;
        bool graphed = false;
        bool tail_skipped = false;
        if (!force_eager && skip_tail && tokens.size() == options.prefill_chunk && partial_prefill_graph.executable.ready()) {
            partial_prefill_graph.executable.launch(stream); graphed = true; tail_skipped = true;
            partial_prefill_probe.note_launch(stream);
        }
        for (std::size_t i = 0; i < kGraphWidths.size() && !graphed && !force_eager; ++i) {
            if (tokens.size() == kGraphWidths[i] && prefill_graphs[i].executable.ready()) {
                prefill_graphs[i].executable.launch(stream); graphed = true;
                prefill_probes[i].note_launch(stream);
                break;
            }
        }
        if (!graphed) {
            layers_body(static_cast<std::uint32_t>(tokens.size()), !skip_tail, false, has_images ? &images : nullptr);
            tail_skipped = skip_tail;
        }
        if (timing) { prefill_timer.record_stop(); }
        synchronize(timing);
        if (timing) {
            runtime::ExecutionTiming gpu;
            gpu.gpu_elapsed_ns = static_cast<std::uint64_t>(prefill_timer.elapsed_ms() * 1e6);
            timing->include(gpu);
        }
        // The tower window's stop completed with the synchronize above: read it without waiting again and
        // accumulate it into the request's vision_seconds. Its interval lies inside prefill_timer's (the
        // encode runs on this stream between the two records), so the request states the nesting once,
        // here at the only producer: prefill_seconds keeps its existing whole-call meaning untouched.
        if (vision_pending) {
            vision_pending = false;
            if (const auto ms = vision_timer->try_elapsed_ms()) {
                timings.vision_seconds += *ms * 1e-3;
                timings.vision_in_prefill = true;
            }
        }
        fed = physical_written;
        if (tail_skipped) { carry_column.reset(); }
        else { carry_column = static_cast<std::int32_t>(tokens.size()) - 1; }
    }
    runtime::PendingRowFailure prepare_sample(runtime::TokenMaskProvider* masks, std::uint32_t logical) {
        runtime::PendingRowFailure failure = runtime::PendingRowFailure::None;
        sampling_host.mask = {};
        sampling_host.reasoning_close = -1;
        sampling_host.reasoning_ends[0] = sampling_host.reasoning_ends[1] = -1;
        sampling_host.reasoning_withheld = -1;
        if (masks) {
            const auto ban = masks->reasoning_ban(0);
            sampling_host.reasoning_close = ban.close;
            sampling_host.reasoning_ends[0] = ban.ends[0]; sampling_host.reasoning_ends[1] = ban.ends[1];
            sampling_host.reasoning_withheld = ban.withheld;
            if (masks->constrained(0)) {
                if (masks->fill(0, {}, host_mask, {}).dead != 0) {
                    failure = runtime::PendingRowFailure::ConstraintDeadEnd;
                }
                upload_pinned(mask.data, host_mask.data(), mask.bytes(), stream);
                masks->uploaded(0, mask.bytes());
                sampling_host.mask = {static_cast<const std::uint32_t*>(mask.data), static_cast<int>(host_mask.size())};
            }
        }
        auto* words = static_cast<std::int32_t*>(host_step.data());
        words[0] = 0; words[1] = static_cast<int>(logical); words[2] = 0; words[3] = 0;
        upload_pinned(step.data, words, step.bytes(), stream);
        upload_pinned(sampling_device, &sampling_host, sizeof(sampling_host), stream);
        return failure;
    }
    TokenId collect_sample(runtime::PendingRowFailure& failure, runtime::ExecutionTimingRecorder* timing) {
        timing->resume_submit();
        CUDA_CHECK(cudaMemcpyAsync(host_step.data(), step.data, step.bytes(), cudaMemcpyDeviceToHost, stream));
        synchronize(timing);
        const auto* words = static_cast<const std::int32_t*>(host_step.data());
        if (words[2] != 0 || runtime::testing::take_nonfinite_fault()) {
            failure = runtime::PendingRowFailure::NonFiniteLogits;
        }
        if (words[0] < 0 || static_cast<std::uint32_t>(words[0]) >= config().vocab_size) {
            throw runtime::RecoverableExecutionError("Gemma4 sampler returned an invalid token");
        }
        return words[0];
    }
    PendingBatch stage(TokenId token, runtime::PendingRowFailure failure, runtime::ExecutionTiming timing,
                       bool decode_round = false) {
        if (pending) { throw std::logic_error("Gemma4 already has a pending output transaction"); }
        pending = true; pending_token = token; pending_failure = failure; pending_decode = decode_round;
        PendingBatch result;
        result.owner_ = this; result.transaction_ = ++transaction; result.sequence_ = handle();
        result.tokens_ = {&pending_token, 1}; result.failure_ = failure; result.timing_ = timing;
        return result;
    }
    // A round's pending row: round_count licensed tokens of a round_drafts + 1 wide verification.
    PendingBatch stage_round(runtime::PendingRowFailure failure, runtime::ExecutionTiming timing) {
        if (pending) { throw std::logic_error("Gemma4 already has a pending output transaction"); }
        pending = true; pending_round = true; pending_failure = failure; pending_decode = true;
        PendingBatch result;
        result.owner_ = this; result.transaction_ = ++transaction; result.sequence_ = handle();
        result.tokens_ = {round_tokens.data(), round_drafts + 1U};
        result.row_counts_ = {&round_count, 1};
        result.row_stride_ = round_drafts + 1U;
        result.failure_ = failure; result.timing_ = timing;
        return result;
    }
    void consume(PendingBatch& batch) noexcept {
        batch.owner_ = nullptr; batch.transaction_ = 0; batch.tokens_ = {}; batch.row_counts_ = {};
        pending = false; pending_round = false;
    }
    // The drafts a round can verify now: the configured count, within the row's output budget (the
    // round licenses drafts + 1 tokens) and the capacity (it writes drafts + 1 positions). 0 decodes
    // plainly: no drafter, no carry yet (a restore with no forward since), or a constrained row (its
    // mask is one position's).
    std::uint32_t round_drafts_now(std::uint32_t remaining, runtime::TokenMaskProvider* masks) const {
        if (options.draft_tokens == 0 || !carry_column || fed == 0 || remaining < 2 ||
            (masks != nullptr && masks->constrained(0))) {
            return 0;
        }
        return std::min({options.draft_tokens, remaining - 1U, capacity() - fed - 1U});
    }
    void target_scores(const Tensor& values, std::span<const TokenId> targets, int per_column,
                       std::vector<float>& output, runtime::ExecutionTimingRecorder* timing = nullptr) {
        if (timing) { timing->resume_submit(); }
        const int columns = values.ne[1];
        Tensor target(distribution_ids.data, DType::I32, {per_column, columns});
        Tensor scores(distribution_values.data, DType::FP32, {per_column, columns});
        upload_pinned(target.data, targets.data(), targets.size_bytes(), stream);
        ops::target_logprobs(values, target, static_cast<int>(config().vocab_size), scores, stream);
        const auto offset = output.size(); output.resize(offset + targets.size());
        CUDA_CHECK(cudaMemcpyAsync(output.data() + offset, scores.data, scores.bytes(), cudaMemcpyDeviceToHost, stream));
        synchronize(timing);
        for (std::size_t i = offset; i < output.size(); ++i) {
            if (!std::isfinite(output[i])) {
                throw runtime::RecoverableExecutionError("Gemma4 scoring found non-finite logits");
            }
        }
    }
    void top_scores(const Tensor& values, std::uint32_t k, std::vector<TokenId>& out_ids,
                    std::vector<float>& out_values, runtime::ExecutionTimingRecorder* timing = nullptr) {
        if (timing) { timing->resume_submit(); }
        Tensor top_ids(distribution_ids.data, DType::I32, {static_cast<int>(k), values.ne[1]});
        Tensor top_values(distribution_values.data, DType::FP32, {static_cast<int>(k), values.ne[1]});
        ops::top_logprobs(values, static_cast<int>(config().vocab_size), top_ids, top_values, stream);
        const auto offset = out_ids.size();
        out_ids.resize(offset + static_cast<std::size_t>(top_ids.numel()));
        out_values.resize(out_ids.size());
        CUDA_CHECK(cudaMemcpyAsync(out_ids.data() + offset, top_ids.data, top_ids.bytes(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(out_values.data() + offset, top_values.data, top_values.bytes(), cudaMemcpyDeviceToHost, stream));
        synchronize(timing);
    }
};
} // namespace detail

const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept { return impl_->summary; }
ResumeState::ResumeState(std::unique_ptr<detail::ResumeData> data) noexcept : impl_(std::move(data)) {}
ResumeState::ResumeState(ResumeState&&) noexcept = default;
ResumeState& ResumeState::operator=(ResumeState&&) noexcept = default;
ResumeState::~ResumeState() = default;
std::uint32_t ResumeState::frontier() const noexcept { return impl_ ? impl_->frontier : 0; }
Program::Program(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options)
    : impl_(std::make_unique<detail::ProgramImpl>(parameters, device, std::move(options))) {}
Program::~Program() noexcept { shutdown_cleanup(); }
const ProgramDevicePlan& Program::device_plan() const noexcept { return impl_->plan; }
std::uint64_t Program::host_bytes() const noexcept { return impl_->options.host_bytes; }

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    const auto& tokens = prompt.tokens();
    if (tokens.empty() || tokens.size() > impl_->capacity() || options.requested_output_tokens == 0) {
        throw std::invalid_argument("Gemma4 request needs a nonempty prompt fitting the KV capacity and an output budget");
    }
    const auto vocab = impl_->config().vocab_size;
    for (const auto token : tokens) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= vocab) {
            throw std::invalid_argument("Gemma4 prompt token is outside the public vocabulary");
        }
    }
    for (const auto token : options.readout_tokens) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= vocab) {
            throw std::invalid_argument("Gemma4 readout token is outside the public vocabulary");
        }
    }
    const auto& s = options.sampling;
    if (!std::isfinite(s.temperature) || s.temperature < 0 || s.top_k < 1 || s.top_k > ops::kSamplingMaxTopK ||
        !std::isfinite(s.top_p) || s.top_p <= 0 || s.top_p > 1 ||
        !std::isfinite(s.min_p) || s.min_p < 0 || s.min_p > 1 ||
        !std::isfinite(s.presence_penalty) || !std::isfinite(s.frequency_penalty) ||
        !std::isfinite(s.repetition_penalty) ||
        s.repetition_penalty < static_cast<float>(kMinRepetitionPenalty) ||
        s.repetition_penalty > static_cast<float>(kMaxRepetitionPenalty)) {
        throw std::invalid_argument("Gemma4 sampling requires finite parameters and top_k in [1,64]");
    }
    auto plan = std::make_shared<detail::RequestPlan>();
    plan->owner = impl_.get();
    plan->reuse = impl_->prefix_cache != nullptr && options.allow_prefix_reuse;
    // The Frontend keys the prompt; a prompt whose keys do not cover its tokens (changed after
    // preparation) is keyed here.
    if (!prompt.media_.empty() && !impl_->vision) {
        throw std::invalid_argument("Gemma4 prompt carries images but the Program was planned without --vision");
    }
    plan->media = std::move(prompt.media_);
    if (prompt.block_hashes_.size() == tokens.size() / pc::kBlockTokens) {
        plan->block_hashes = std::move(prompt.block_hashes_);
        plan->block_extras = plan->media.block_extras(plan->block_hashes.size());
    } else {
        plan->block_extras = plan->media.block_extras(tokens.size() / pc::kBlockTokens);
        plan->block_hashes = pc::block_lookup_hashes(tokens, plan->block_extras);
    }
    plan->hints = std::move(prompt.tap_hints_);
    plan->tokens = std::move(prompt.tokens_);
    plan->sampling = s; plan->readout_tokens = options.readout_tokens;
    auto& summary = plan->summary;
    summary.prompt_tokens = static_cast<std::uint32_t>(plan->tokens.size());
    summary.requested_output_tokens = options.requested_output_tokens;
    summary.effective_output_tokens = std::min(options.requested_output_tokens,
        impl_->capacity() - summary.prompt_tokens + 1);
    summary.effective_limit_reason = summary.effective_output_tokens < options.requested_output_tokens
        ? FinishReason::ContextCapacity : FinishReason::OutputLimit;
    summary.publish_continuation = plan->reuse;
    return RequestBasePlan(std::move(plan));
}
std::vector<SourceCandidate> Program::hybrid_sources(const RequestBasePlan& base, const ResumeState* resume) {
    const std::uint32_t maximum_frontier = resume ? resume->frontier() : UINT32_MAX;
    if (!base.impl_ || base.impl_->owner != impl_.get()) { throw std::logic_error("Gemma4 foreign request plan"); }
    auto& p = *impl_;
    const auto& plan = *base.impl_;
    std::uint32_t cached = 0;
    std::vector<SourceCandidate> sources;
    if (p.prefix_cache && plan.reuse) {
        // The lane's own state when it continues further than any snapshot (free-cache-resume), the
        // index's choice, then a root start. A resumed request's quote is bounded by its frontier; its
        // binding re-selects over its whole ledger (and skips what the lane holds of that restore).
        const auto candidates = p.prefix_candidates(plan.tokens, plan.block_hashes, plan.block_extras, plan.media,
                                                    maximum_frontier, maximum_frontier != UINT32_MAX);
        cached = candidates.cached_tokens;
        const std::uint32_t snapshot = candidates.list.empty() ? 0U : candidates.list.front().frontier;
        const std::uint32_t live = resume ? 0U : p.live_frontier(plan.tokens, &plan.media, maximum_frontier);
        if (live > snapshot) { sources.push_back(SourceCandidate{live, PrefixReusePath::LaneResident, cached}); }
        if (!candidates.list.empty()) {
            const auto& best = candidates.list.front();
            sources.push_back(SourceCandidate{best.frontier, reuse_path_for(best.kind), cached});
        }
    }
    sources.push_back(SourceCandidate{0, PrefixReusePath::Root, cached});
    return sources;
}
BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId lane,
    const SourceCandidate& source, ResumeState* resume, ExecutionUnitKind, std::uint32_t) {
    auto& p = *impl_;
    if (!base.impl_ || base.impl_->owner != impl_.get()) { throw std::logic_error("Gemma4 foreign request plan"); }
    if (lane.value != 0) { throw std::invalid_argument("Gemma4 has only lane zero"); }
    const auto& plan = *base.impl_;
    const bool cached = p.prefix_cache && plan.reuse;
    if (source.reused_tokens != 0 && !cached) { return {.source_valid = false}; }
    if (p.binding || p.occupied || p.pending || p.paused) { return {}; }
    if (resume && (!resume->impl_ || resume->impl_->owner != &p || resume->impl_->plan != base.impl_)) {
        throw std::logic_error("Gemma4 foreign or consumed replay state");
    }
    // Stage all potentially throwing host copies before taking ownership of the binding.
    auto ledger = resume ? resume->impl_->ledger : plan.tokens;
    ledger.reserve(p.capacity() + 1ULL);
    // Re-select against the cache as it is now: the quote the Engine holds may be stale. A
    // resumed request re-selects over its whole ledger (its pause published the frontier).
    detail::ProgramImpl::PrefixCandidates candidates;
    std::optional<detail::ProgramImpl::PrefixSelection> selection;
    if (cached) {
        std::vector<std::uint64_t> ledger_hashes, ledger_extras;
        if (resume) {
            ledger_extras = plan.media.block_extras(ledger.size() / pc::kBlockTokens);
            ledger_hashes = pc::block_lookup_hashes(ledger, ledger_extras);
        }
        candidates = p.prefix_candidates(ledger, resume ? std::span<const std::uint64_t>(ledger_hashes)
                                                         : std::span<const std::uint64_t>(plan.block_hashes),
                                         resume ? std::span<const std::uint64_t>(ledger_extras)
                                                : std::span<const std::uint64_t>(plan.block_extras),
                                         plan.media, resume ? resume->impl_->frontier : UINT32_MAX, resume != nullptr);
        if (source.reuse_path == PrefixReusePath::LaneResident) {
            // The lane's own state, still exactly where the quote found it (no forward ran since).
            if (resume || source.reused_tokens == 0 ||
                p.live_frontier(ledger, &plan.media, UINT32_MAX) != source.reused_tokens) {
                return {.source_valid = false};
            }
        } else if (source.reused_tokens != 0) {
            for (auto& candidate : candidates.list) {
                if (resume || candidate.frontier == source.reused_tokens) {
                    selection = std::move(candidate);
                    break;
                }
            }
            // The quoted snapshot changed (evicted, superseded, its image no longer valid): the
            // Engine moves to the next source, the root.
            if (!selection) { return {.source_valid = false}; }
        }
        // Pin what the restore reads before anything can evict it.
        if (selection) {
            auto& index = p.prefix_cache->index();
            if (!selection->path.empty()) { index.acquire_path(selection->path); }
            try {
                index.pin_snapshot(*selection->snapshot);
            } catch (...) {
                if (!selection->path.empty()) { index.release_path(selection->path); }
                throw;
            }
        }
    }
    p.request = base.impl_; p.ledger = std::move(ledger);
    if (resume) { p.binding_resume = std::move(resume->impl_); }
    p.pl = {};
    if (cached) {
        p.pl.active = true;
        p.pl.hashes = plan.block_hashes;
        p.pl.hints = plan.hints;
        std::uint32_t frontier = 0;
        bool follow_endpoint = false;
        if (selection) {
            frontier = selection->frontier;
            follow_endpoint = selection->kind == pc::SnapshotKind::Endpoint;
            p.pl.path = std::move(selection->path);
            p.pl.restore_snapshot = selection->snapshot;
            p.pl.pinned_snapshot = selection->snapshot;
        } else if (source.reuse_path == PrefixReusePath::LaneResident) {
            frontier = p.pl.live = source.reused_tokens;
        }
        // A resumed request publishes blocks, not taps (its ledger is already cached up to where
        // it was); the call grid then is the plain chunk grid.
        if (!p.binding_resume) { p.plan_prefill(frontier, candidates.existing, follow_endpoint); }
    }
    // The Engine committed the Begin once, at the first admission: a resume keeps it (its own source
    // only decides where the state is rebuilt from), and a first binding reports the quote it got.
    p.begin = p.binding_resume ? p.binding_resume->begin
        : runtime::BeginSummary{.prompt_tokens = plan.summary.prompt_tokens,
                                .reused_prompt_tokens = source.reused_tokens,
                                .prefix_reuse_path = source.reused_tokens ? source.reuse_path : PrefixReusePath::Root};
    p.binding = true;
    return {.reserved = true};
}
ContextProgress Program::poll_context(runtime::CancellationFlagView cancellation) {
    auto& p = *impl_;
    ContextProgress progress;
    if (p.paused) {
        progress.kind = ContextOperationKind::Pause; progress.advanced = progress.complete = true;
        progress.paused.emplace(std::move(*p.paused)); p.paused.reset(); return progress;
    }
    if (!p.binding) { return progress; }
    progress.advanced = progress.complete = true;
    if (cancellation.requested()) { p.clear(); return progress; }
    try {
        p.upload_sampler();
        p.occupied = true; p.binding = false; p.fed = p.physical_written = 0;
        p.prefilled = false; p.finishable = false; p.timings = {};
        p.speculative = p.fresh_speculative(); p.carry_column.reset();
        p.ring_low = 0;
        if (p.pl.live != 0) {
            // The lane already holds the state at the live frontier: nothing to copy. Its blocks are
            // published from the ledger as the prefill goes, as a cold request's are.
            auto& cache = *p.prefix_cache;
            p.fed = p.physical_written = p.pl.live;
            p.ring_low = p.resident.ring_low;
            p.pl.reused = p.pl.deepest = p.pl.live;
            ++cache.counters().admissions;
            cache.counters().reused_tokens += p.pl.live;
        } else if (p.pl.restore_snapshot) {
            // The restore batch: blocks, tail page and ring window, enqueued in stream order ahead
            // of the first forward (the image header is validated again before any copy); what the
            // lane's Device state still holds of it is not copied (free-cache-resume).
            auto& cache = *p.prefix_cache;
            pc::PrefixCacheIndex& index = cache.index();
            const pc::SnapshotRef snapshot = *p.pl.restore_snapshot;
            const prefix::ResidentParts held = p.resident_parts(index.snapshot(snapshot).frontier);
            const prefix::RestoreResult restore = cache.restore(p.pl.path, snapshot, held);
            if (restore.restored) {
                const std::uint32_t frontier = index.snapshot(snapshot).frontier;
                p.fed = p.physical_written = frontier;
                p.ring_low = restore.image ? cache.image_start(frontier) : p.resident.ring_low;
                progress.operations.state_restores = 1;
                progress.operations.partial_tail_cow_pages = restore.tail ? 1U : 0U;
                index.note_hit(snapshot, !p.binding_resume); // a paused request's resume adds no frequency
                index.unpin_snapshot(snapshot); // the restore batch holds its own pin while it lands
                p.pl.pinned_snapshot.reset();
                p.pl.resume = snapshot;
                p.pl.reused = p.pl.deepest = p.pl.exact_through = frontier;
                ++cache.counters().admissions;
                cache.counters().reused_tokens += frontier;
            } else {
                // Refused before any copy (an image that no longer validates): start at the root.
                index.unpin_snapshot(snapshot);
                p.pl.pinned_snapshot.reset();
                if (!p.pl.path.empty()) { index.release_path(p.pl.path); }
                p.pl.path.clear();
                if (!p.binding_resume) { p.plan_prefill(0, {}, false); }
            }
            p.pl.restore_snapshot.reset();
        }
        p.resident = {}; // this binding's forwards overwrite the lane from here
        CUDA_CHECK(cudaStreamSynchronize(p.stream));
        if (p.prefix_cache) { p.prefix_cache->poll(); }
        if (p.binding_resume) {
            p.replay_target = p.binding_resume->frontier;
            p.prefilled = p.binding_resume->prefilled; p.finishable = p.binding_resume->finishable;
            p.timings = p.binding_resume->timings; p.replaying = p.replay_target > p.fed;
            p.speculative = p.binding_resume->speculative;
            p.binding_resume.reset();
        }
        progress.published = true; progress.sequence = p.handle(); progress.replaying = p.replaying;
        return progress;
    } catch (...) { p.state_valid = false; throw; }
}
bool Program::has_context_transaction() const noexcept { return impl_->binding || impl_->paused.has_value(); }
bool Program::context_blocks(SequenceHandle h) const noexcept {
    return impl_->owns(h) && (has_context_transaction() || impl_->pending);
}
runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    auto& p = *impl_;
    if (units.size() != 1) { throw std::logic_error("Gemma4 reserves exactly one execution lane"); }
    p.require(units[0].sequence);
    if (p.pending || has_context_transaction()) { throw std::logic_error("Gemma4 reservation overlaps a transaction"); }
    const auto& unit = units[0];
    if ((unit.kind == ExecutionUnitKind::Decode && (unit.tokens == 0 || !p.prefilled || p.finishable ||
        p.replaying || p.ledger.size() != p.fed + 1ULL)) ||
        (unit.kind == ExecutionUnitKind::Prefill && (p.prefilled || p.replaying)) ||
        (unit.kind == ExecutionUnitKind::Replay && !p.replaying)) {
        throw std::logic_error("Gemma4 unit does not match its sequence phase");
    }
    if (unit.kind == ExecutionUnitKind::Normalize) {
        throw std::invalid_argument("Gemma4 P4 has no normalization unit");
    }
    const auto needed = unit.kind == ExecutionUnitKind::Decode ? p.fed + 1ULL :
        unit.kind == ExecutionUnitKind::Control ? p.ledger.size() + unit.tokens : 0;
    if (needed > p.capacity()) {
        return {.shortage = {.main_kv_pages = pages_for(static_cast<std::uint32_t>(needed)) - p.plan.kv_pages}};
    }
    return {.reserved = true};
}
std::uint32_t Program::pause_replay_tokens(SequenceHandle sequence) const noexcept {
    const auto& p = *impl_;
    if (!p.owns(sequence)) { return 0; }
    const std::uint32_t target = p.fed;
    if (!p.prefix_cache || !p.pl.active) { return target; }
    const bool captures = p.state_valid && !p.pending && !p.binding && !p.replaying &&
                          target != 0 && target == p.publishable() && target <= p.ledger.size();
    const std::uint32_t cached = captures ? target : std::min(p.pl.deepest, target);
    return target - cached;
}
bool Program::start_pause(SequenceHandle sequence, runtime::ExecutionTiming* observed_timing) {
    auto& p = *impl_; p.require(sequence);
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Post, observed_timing);
    if (p.pending || has_context_transaction() || p.replaying) { return false; }
    // Publish what publishable() reached (and an endpoint when the committed frontier is its end), so
    // the resume restores the deepest published state instead of replaying from the root.
    p.prefix_finish(true);
    auto data = std::make_unique<detail::ResumeData>();
    data->owner = &p; data->plan = p.request; data->ledger = p.ledger;
    data->frontier = p.fed; data->prefilled = p.prefilled; data->finishable = p.finishable; data->timings = p.timings;
    data->speculative = p.speculative;
    data->begin = p.begin;
    // The deepest published snapshot is the state the resume restores from (the paused frontier itself
    // with free-cache-resume); replay then rebuilds the committed target frontier.
    p.clear(); p.paused.emplace(ResumeState(std::move(data))); return true;
}
ReplayProgress Program::advance_replay(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing) {
    auto& p = *impl_; p.require(sequence);
    if (!p.replaying || p.pending) { throw std::logic_error("Gemma4 sequence is not replaying"); }
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    try {
        const auto n = p.call_width(p.fed, std::min(p.options.prefill_chunk, p.replay_target - p.fed), p.replay_target);
        const std::uint32_t first = p.fed;
        // The replay's last call leaves the carry the next round starts from; earlier ones only rebuild K/V.
        p.run_layers(std::span<const TokenId>(p.ledger).subspan(p.fed, n), p.fed, &timing, first + n == p.replay_target);
        p.note_grid_call(first, n);
        p.publish_blocks(p.fed);
        p.replaying = p.fed != p.replay_target;
        return {.processed_tokens = n, .complete = !p.replaying, .timing = timing.finish()};
    } catch (...) { p.state_valid = false; throw; }
}
PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing,
    runtime::TokenMaskProvider* masks) {
    auto& p = *impl_; p.require(sequence);
    if (p.prefilled || p.replaying || p.pending || p.finishable) { throw std::logic_error("Gemma4 sequence is not prefilling"); }
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    try {
        const auto n = p.call_width(p.fed, std::min(p.options.prefill_chunk, p.next_call_end() - p.fed), p.next_call_end());
        const std::uint32_t first = p.fed;
        // The prompt's last call is the only one whose final hidden state is read (head, readout, MTP carry).
        p.run_layers(std::span<const TokenId>(p.ledger).subspan(p.fed, n), p.fed, &timing,
                     first + n == p.request->summary.prompt_tokens);
        p.note_grid_call(first, n);
        p.after_prefill_call();
        PrefillProgress progress;
        progress.summary = p.begin;
        progress.processed_prompt_tokens = n;
        progress.complete = p.fed == p.request->summary.prompt_tokens;
        if (progress.complete) {
            timing.resume_submit();
            p.head_body(static_cast<int>(n) - 1, 1);
            if (!p.request->readout_tokens.empty()) {
                PromptReadout readout;
                // Readout can name more than one staging column's 256 targets: tile the list.
                for (std::size_t first = 0; first < p.request->readout_tokens.size(); first += kMaximumScoreTopTokens) {
                    const auto targets = std::span<const TokenId>(p.request->readout_tokens).subspan(first,
                        std::min<std::size_t>(kMaximumScoreTopTokens, p.request->readout_tokens.size() - first));
                    p.target_scores(p.logits(1), targets, static_cast<int>(targets.size()), readout.logprobs, &timing);
                }
                std::vector<TokenId> ids; std::vector<float> values;
                p.top_scores(p.logits(1), 1, ids, values, &timing);
                readout.top_token = ids[0]; readout.top_logprob = values[0];
                progress.readout = std::move(readout);
            }
            timing.resume_submit();
            auto failure = p.prepare_sample(masks, p.fed);
            p.sample_body(ops::kSamplePurposePrefill);
            const auto token = p.collect_sample(failure, &timing);
            p.observe_head(p.fed - 1, 1);
            p.prefilled = true;
            progress.timing = p.charge(timing.finish(), false);
            progress.pending.emplace(p.stage(token, failure, progress.timing));
        } else { progress.timing = p.charge(timing.finish(), false); }
        progress.snapshot_published = p.prefix_publications_observed();
        return progress;
    } catch (...) {
        p.state_valid = false;
        const auto measured = p.charge(timing.finish(), false);
        if (failed_timing) { *failed_timing += measured; }
        throw;
    }
}
PendingBatch Program::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    auto& p = *impl_;
    if (sequences.size() != 1 || budgets.size() != 1) { throw std::logic_error("Gemma4 decode needs one row"); }
    p.require(sequences[0]);
    if (p.pending || !p.prefilled || p.replaying || p.finishable || p.ledger.size() != p.fed + 1ULL ||
        budgets[0].generated_tokens_remaining == 0 || p.fed >= p.capacity()) {
        throw std::logic_error("Gemma4 decode has no licensed input or capacity");
    }
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    try {
        auto failure = p.prepare_sample(masks, p.fed + 1);
        const auto drafts = p.round_drafts_now(budgets[0].generated_tokens_remaining, masks);
        if (drafts != 0) {
            // Host slots: the drafter queries at the last fed position; the verify forward feeds the
            // anchor and the drafts at fed..fed+drafts; the acceptance's logical length is fed.
            auto* slots = static_cast<std::int32_t*>(p.host_round.data());
            const bool adaptive = p.options.adaptive_draft;
            const std::uint32_t slot_count = adaptive ? kRoundAdaptiveSlots : kRoundSlots;
            std::fill(slots, slots + slot_count, 0);
            slots[kRoundPosition] = static_cast<std::int32_t>(p.fed) - 1;
            slots[kRoundIds] = p.ledger.back();
            for (std::uint32_t i = 0; i <= drafts; ++i) { slots[kRoundVerify + i] = static_cast<std::int32_t>(p.fed + i); }
            slots[kRoundExtent] = static_cast<std::int32_t>(drafts);
            slots[kRoundLength] = static_cast<std::int32_t>(p.fed);
            slots[kRoundAnchor] = p.ledger.back();
            if (adaptive) {
                // Unwritten confidence words read back as this NaN pattern; a written one never does.
                std::fill(slots + kRoundConfidence, slots + kRoundAdaptiveSlots,
                          static_cast<std::int32_t>(kConfidenceSentinel));
                std::fill_n(static_cast<std::int32_t*>(p.host_confidence.data()), kMaxDraftTokens,
                            static_cast<std::int32_t>(kConfidenceSentinel));
            }
            upload_pinned(p.round.data, slots, slot_count * sizeof(std::int32_t), p.stream);
            p.carry_from(*p.carry_column);
            p.physical_written = p.fed + drafts + 1;
            // The drafts the round verifies: all of them, or (adaptive) those up to the confidence cut.
            std::uint32_t made = drafts;
            if (adaptive) {
                made = p.adaptive_round(drafts, timing);
                p.physical_written = p.fed + made + 1;
            } else if (p.options.use_cuda_graph && drafts == p.options.draft_tokens) {
                p.round_graph.launch(p.stream);
                p.round_probe.note_launch(p.stream);
            } else { p.round_body(drafts); }
            CUDA_CHECK(cudaMemcpyAsync(slots, p.round.data, slot_count * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                p.stream));
            (void)p.collect_sample(failure, &timing); // the nonfinite word; the round's tokens are in its slots
            p.dump_verify_routes(p.fed, static_cast<std::uint32_t>(made) + 1);
            p.observe_head(p.fed, made + 1);
            if (adaptive) { p.check_adaptive_round(slots, drafts, made); }
            const std::int32_t count = slots[kRoundCount], accepted = slots[kRoundAccepted];
            if (count < 1 || count > static_cast<std::int32_t>(made) + 1 || accepted != count - 1) {
                throw runtime::RecoverableExecutionError("Gemma4 MTP acceptance returned an invalid count");
            }
            for (std::int32_t i = 0; i < count; ++i) {
                const auto token = slots[kRoundLicensed + i];
                if (token < 0 || static_cast<std::uint32_t>(token) >= p.config().vocab_size) {
                    throw runtime::RecoverableExecutionError("Gemma4 MTP acceptance returned an invalid token");
                }
            }
            std::copy(slots + kRoundLicensed, slots + kRoundLicensed + made + 1, p.round_tokens.begin());
            p.round_base = p.fed; p.round_drafts = made;
            p.round_accepted = static_cast<std::uint32_t>(accepted); p.round_count = count;
            return p.stage_round(failure, p.charge(timing.finish(), true));
        }
        const auto token = p.ledger.back();
        const auto position = static_cast<std::int32_t>(p.fed);
        upload_pinned(p.ids.data, &token, sizeof(token), p.stream);
        upload_pinned(p.positions.data, &position, sizeof(position), p.stream);
        p.physical_written = p.fed + 1;
        if (p.options.use_cuda_graph) {
            p.decode_graph.launch(p.stream);
            p.decode_probe.note_launch(p.stream);
        } else { p.decode_body(); }
        const auto next = p.collect_sample(failure, &timing);
        p.observe_head(p.fed, 1);
        p.fed = p.physical_written;
        p.carry_column = 0;
        if (p.options.draft_tokens != 0) { ++p.speculative.fallback_steps; }
        return p.stage(next, failure, p.charge(timing.finish(), true), true);
    } catch (...) {
        p.state_valid = false;
        const auto measured = p.charge(timing.finish(), true);
        if (failed_timing) { *failed_timing += measured; }
        throw;
    }
}
runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> sequences,
    std::span<const TokenId> tokens, std::uint32_t stride,
    std::span<const std::optional<std::uint32_t>> splits, runtime::ExecutionTiming* failed_timing) {
    auto& p = *impl_;
    if (sequences.size() != 1 || tokens.empty() || tokens.size() != stride ||
        (!splits.empty() && splits.size() != 1)) { throw std::invalid_argument("Gemma4 forced-token row shape"); }
    p.require(sequences[0]);
    if (p.pending || !p.prefilled || p.finishable || p.replaying || p.ledger.size() != p.fed + 1ULL ||
        p.ledger.size() + tokens.size() > p.capacity() + 1ULL) {
        throw std::logic_error("Gemma4 cannot append forced tokens in this state");
    }
    for (const auto token : tokens) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= p.config().vocab_size) {
            throw std::invalid_argument("Gemma4 forced token outside the public vocabulary");
        }
    }
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    try {
        // Host capacity was reserved at startup. Once forced output is licensed, feed the previous
        // anchor and all but its last token; the final token remains the next decode's anchor.
        p.ledger.insert(p.ledger.end(), tokens.begin(), tokens.end());
        while (p.fed + 1ULL < p.ledger.size()) {
            const auto n = std::min<std::size_t>(p.options.prefill_chunk, p.ledger.size() - p.fed - 1);
            p.run_layers(std::span<const TokenId>(p.ledger).subspan(p.fed, n), p.fed, &timing);
        }
        timing.resume_submit();
        p.upload_sampler(); p.synchronize(&timing);
        return p.charge(timing.finish(), true);
    } catch (...) {
        p.state_valid = false;
        const auto measured = p.charge(timing.finish(), true);
        if (failed_timing) { *failed_timing += measured; }
        throw;
    }
}
CommitResult Program::commit(PendingBatch&& batch, std::span<const runtime::CommitDecision> decisions,
    runtime::CommitObservation observation, runtime::ExecutionTiming* failed_timing) {
    auto& p = *impl_;
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Post, failed_timing);
    if (!p.owns(batch) || decisions.size() != 1 || !p.state_valid) {
        throw std::logic_error("Gemma4 commit does not own the pending transaction");
    }
    const auto& decision = decisions[0];
    const bool failed = decision.failed || p.pending_failure != runtime::PendingRowFailure::None;
    // A round licenses round_count tokens, a plain step one; a live row accepts all of them.
    const bool round = p.pending_round;
    const std::uint32_t produced = round ? static_cast<std::uint32_t>(p.round_count) : 1U;
    if (decision.accepted_tokens > produced ||
        ((failed || decision.cancelled) && (decision.accepted_tokens != 0 || !decision.terminal)) ||
        ((!failed && !decision.cancelled && !decision.terminal) && decision.accepted_tokens != produced) ||
        (decision.prefix_execution_split_after && *decision.prefix_execution_split_after > decision.accepted_tokens)) {
        throw std::logic_error("Gemma4 commit has an invalid accepted extent");
    }
    CommitResult result; result.row_count = 1;
    const bool keep = !failed && !decision.cancelled;
    if (round) {
        // The round fed the anchor and the drafts at round_base..; the first `accepted` licensed tokens
        // extend the ledger, so the target state is valid through round_base + accepted (the K/V written
        // past it is never read before the next round overwrites it). The last kept position's verify
        // column holds the next carry.
        const std::uint32_t accepted = keep ? decision.accepted_tokens : 0U;
        auto& s = p.speculative;
        ++s.rounds;
        s.drafted_tokens += p.round_drafts;
        const std::uint32_t drafted = std::min(p.round_accepted, accepted);
        s.accepted_tokens += drafted;
        for (std::uint32_t i = 0; i < drafted; ++i) { ++s.accepted_per_position[i]; }
        ++s.rounds_by_draft_length[p.round_drafts - 1];
        s.round_steps.push_back({.drafted = static_cast<std::uint16_t>(p.round_drafts),
                                 .accepted = static_cast<std::uint16_t>(drafted)});
        p.ledger.insert(p.ledger.end(), p.round_tokens.begin(), p.round_tokens.begin() + accepted);
        p.fed = p.round_base + accepted;
        if (accepted != 0) { p.carry_column = static_cast<std::int32_t>(accepted) - 1; }
    } else if (keep && decision.accepted_tokens == 1) {
        p.ledger.push_back(p.pending_token);
    }
    p.consume(batch);
    auto& row = result.rows[0];
    row.speculative_counters = {.rounds = p.speculative.rounds, .drafted_tokens = p.speculative.drafted_tokens,
        .accepted_tokens = p.speculative.accepted_tokens, .fallback_steps = p.speculative.fallback_steps};
    row.disposition = failed ? runtime::CommitDisposition::FailedReleased :
        decision.cancelled ? runtime::CommitDisposition::CancelledReleased :
        decision.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
    result.timing = p.charge(timing.finish(), p.pending_decode);
    if (observation == runtime::CommitObservation::AllRows || failed || decision.cancelled) { row.timings = p.timings; }
    if (failed || decision.cancelled) {
        row.speculative = std::move(p.speculative);
        // Non-finite logits make the sequence's state suspect: what it published is taken back.
        if (p.pending_failure == runtime::PendingRowFailure::NonFiniteLogits) { p.pl.withdraw = true; }
        p.clear();
    }
    else { p.finishable = decision.terminal; }
    return result;
}
DiscardResult Program::abort_pending(PendingBatch&& batch) noexcept {
    auto& p = *impl_;
    if (!p.owns(batch)) { return {}; }
    if (p.pending_failure == runtime::PendingRowFailure::NonFiniteLogits) { p.pl.withdraw = true; }
    p.consume(batch); p.clear();
    return {.status = runtime::ConsumeStatus::Consumed, .row_count = 1};
}
FinishResult Program::finish(SequenceHandle sequence) noexcept {
    auto& p = *impl_;
    if (!p.owns(sequence) || p.pending || !p.finishable || !p.state_valid) { return {}; }
    FinishResult result; result.status = runtime::ConsumeStatus::Consumed; result.timings = p.timings;
    result.speculative = std::move(p.speculative);
    result.device_error = p.prefix_finish(false);
    result.cache_created_prompt_tokens = p.prefix_created_tokens();
    auto release_error = p.clear();
    if (!result.device_error) { result.device_error = std::move(release_error); }
    return result;
}
AbortResult Program::abort(SequenceHandle sequence) noexcept {
    auto& p = *impl_;
    if (!p.owns(sequence)) { return {}; }
    AbortResult result; result.status = runtime::ConsumeStatus::Consumed; result.timings = p.timings;
    result.speculative = std::move(p.speculative);
    // A consistent abort (no unit in flight) leaves an endpoint a resend resumes from.
    if (!p.pending) { result.device_error = p.prefix_finish(false); }
    auto release_error = p.clear();
    if (!result.device_error) { result.device_error = std::move(release_error); }
    return result;
}
void Program::fail_all_cleanup() noexcept {
    (void)settle_after_memory_exhausted();
    impl_->clear();
    impl_->reset_prefix_cache();
}
bool Program::recover_after_failure() noexcept {
    // The caller has settled an OOM once already; this also checks the real stream/device state
    // for other recoverable failures. Never claim recovery while earlier writes are still live.
    const bool usable = settle_after_memory_exhausted();
    impl_->clear(); impl_->reset_prefix_cache(); return usable;
}
void Program::shutdown_cleanup() noexcept {
    if (!impl_) { return; }
    const auto status = cudaStreamSynchronize(impl_->stream);
    if (status != cudaSuccess) { report_cuda_cleanup_failure("Gemma4 shutdown synchronize", status); }
    impl_->clear();
}
void Program::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue,
                                std::span<const ResumeState* const> resumes) noexcept {
    auto& p = *impl_;
    if (!p.prefix_cache || resumes.size() != queue.size()) { return; }
    try {
        std::vector<pc::SnapshotRef> holds;
        for (std::size_t entry = 0; entry < queue.size(); ++entry) {
            if (holds.size() == pc::kMaxQueueHolds) { break; }
            const RequestBasePlan* base = queue[entry];
            if (base == nullptr || !base->impl_ || !base->impl_->reuse) { continue; }
            const auto& plan = *base->impl_;
            // A paused request holds the deepest source up to its paused frontier.
            const std::uint32_t bound = resumes[entry] ? resumes[entry]->frontier() : UINT32_MAX;
            const auto candidates = p.prefix_candidates(plan.tokens, plan.block_hashes, plan.block_extras, plan.media,
                                                        bound, bound != UINT32_MAX);
            if (!candidates.list.empty()) { holds.push_back(*candidates.list.front().snapshot); }
        }
        p.prefix_cache->index().set_queue_holds(holds);
    } catch (...) {}
}
void Program::hybrid_hold_continuation(std::chrono::steady_clock::time_point) {
    // HybridPrefixCacheOptions::tool_call_hold is refused for Gemma4 at startup (model_instance.cpp),
    // so the Engine never asks.
    throw std::logic_error("Gemma4's prefix cache has no tool-call holds (refused at startup)");
}
std::uint64_t Program::hybrid_cache_epoch() const noexcept {
    return impl_->prefix_cache ? impl_->prefix_cache->index().snapshot_epoch() : 0U;
}
std::uint32_t Program::hybrid_resume_grid() const noexcept {
    return impl_->options.free_cache_resume ? 1U : impl_->options.prefill_chunk;
}
HybridPrefixCacheStats Program::hybrid_stats() const noexcept { return impl_->prefix_stats(); }
runtime::prefix_cache::PersistResult Program::attach_prefix_cache_file(const std::filesystem::path&,
    std::string, const StartupObserver&) {
    throw std::invalid_argument("Gemma4's prefix cache is not persisted: --prefix-cache-file is unsupported");
}
PhysicalUsageSnapshot Program::physical_usage() const noexcept {
    PhysicalUsageSnapshot result;
    result.capacity.main_kv_pages = impl_->plan.kv_pages;
    result.capacity.state_slots = 1;
    if (impl_->occupied || impl_->binding) {
        // The lane has exclusive ownership of the complete fixed allocation from admission.
        result.occupied.main_kv_pages = impl_->plan.kv_pages; result.occupied.state_slots = 1;
    }
    return result;
}
std::optional<Gemma4HostExpertTotals> Program::gemma4_host_expert_totals() const noexcept {
    const auto& p = *impl_;
    if (!p.moe_workspace ||
        (p.moe_workspace->host_experts() == 0 && !p.moe_workspace->offload())) {
        return std::nullopt;
    }
    const auto* transfer = p.moe_workspace->host_transfer();
    if (transfer == nullptr) { return std::nullopt; }
    const auto& stats = transfer->stats();
    Gemma4HostExpertTotals out;
    const auto& layers = p.parameters.layers;
    if (layers.empty() || !layers.front().moe) { return std::nullopt; }
    const auto& geometry = layers.front().moe->geometry;
    out.offload = p.moe_workspace->offload();
    if (out.offload) {
        if (!p.offload_residency) { return std::nullopt; }
        const auto& residency = *p.offload_residency;
        out.frames_requested = p.options.gemma4_offload_frames;
        out.frames_backed    = p.offload_frames_backed;
        out.offload_layers   = static_cast<std::uint32_t>(layers.size());
        out.frame_bytes      = static_cast<std::uint64_t>(p.offload_frames_backed) * geometry.record_stride;
        out.table_bytes = p.plan.moe_offload > out.frame_bytes
                              ? p.plan.moe_offload - out.frame_bytes : 0;
        out.routed      = residency.stats().routed;
        out.hits        = residency.stats().hits;
        out.promotions  = residency.stats().promotions;
        out.promotion_bytes = residency.stats().promotion_bytes;
        out.host_mapped_bytes = static_cast<std::uint64_t>(layers.size()) *
                                geometry.experts * geometry.record_stride;
        out.route_upload_bytes = stats.route_upload_bytes;
        if (p.prefill_bank) {
            const auto& bank = p.prefill_bank->stats();
            out.bank_cold = p.prefill_bank->cold_per_layer();
            out.bank_slab_bytes = p.prefill_bank->slab_bytes();
            out.bank_device_bytes = p.prefill_bank->device_bytes();
            out.bank_pinned_bytes = p.prefill_bank->pinned_bytes();
            out.bank_refresh_bytes = bank.refresh_bytes;
            out.bank_copies = bank.copies;
            out.bank_copy_bytes = bank.bytes;
            out.bank_copy_us = bank.copy_us;
            out.bank_exposed_wait_us = bank.exposed_wait_us;
            out.bank_waits = bank.waits;
            out.bank_rounds_unserved = bank.rounds_unserved;
        }
        if (p.decode_assist) {
            const auto& assist = p.decode_assist->stats();
            out.assist_calls = assist.calls;
            out.assist_pairs = assist.pairs;
            out.assist_cpu_pairs = assist.cpu_pairs;
            out.assist_device_pairs = assist.device_pairs;
            out.assist_device_experts = assist.device_experts;
            out.assist_copy_bytes = assist.copy_bytes;
            out.assist_copy_us = assist.copy_us;
            out.assist_cpu_us = assist.cpu_us;
            out.assist_cpu_wall_us = assist.cpu_wall_us;
            out.assist_threads = assist.threads;
            out.assist_calls_cpu_only = assist.calls_cpu_only;
            out.assist_calls_partial = assist.calls_partial;
            out.assist_calls_device_all = assist.calls_device_all;
            out.assist_stage_bytes = p.decode_assist->stage_bytes();
            out.assist_dma_bytes_per_second = assist.dma_bytes_per_second;
            out.assist_cpu_task_us = assist.cpu_task_us;
        }
        out.staged_slots = stats.staged_slots;
    } else {
        out.host_experts = p.moe_workspace->host_experts();
        out.resident_experts =
            static_cast<std::uint32_t>(geometry.experts) - out.host_experts;
        for (const auto& layer : layers) {
            if (!layer.moe) { continue; }
            const auto& g = layer.moe->geometry;
            out.host_mapped_bytes += static_cast<std::uint64_t>(out.host_experts) * g.record_stride;
            out.resident_bank_bytes +=
                (g.experts - static_cast<std::uint64_t>(out.host_experts)) * g.record_stride;
        }
    }
    out.host_slots = stats.host_slots;
    out.resident_slots = stats.resident_slots;
    out.prepared_weights_bytes = p.parameters.derived_device_bytes();
    out.d2h_bytes = stats.d2h_bytes;
    out.h2d_bytes = stats.h2d_bytes;
    out.host_syncs = stats.host_syncs;
    out.prefill_device_calls = stats.prefill_calls;
    for (std::size_t i = 0; i < out.layers.size(); ++i) {
        out.layers[i].calls        = stats.layers[i].calls;
        out.layers[i].host_slots   = stats.layers[i].host_slots;
        out.layers[i].resident_slots = stats.layers[i].resident_slots;
    }
    return out;
}

MemorySummary Program::memory_summary() const noexcept {
    const auto& p = *impl_; MemorySummary result;
    result.device = p.device.device; result.max_context = p.options.max_context;
    const std::uint64_t prepared_weights =
        p.options.gemma4_host_experts != 0 ? p.parameters.derived_device_bytes() : 0;
    result.weights.capacity_bytes = static_cast<std::size_t>(
        p.parameters.model.storage_stats().device_capacity_bytes + prepared_weights);
    result.weights.used_bytes = result.weights.capacity_bytes;
    result.weights.peak_used_bytes = result.weights.capacity_bytes;
    result.prepared_weights_bytes = prepared_weights;
    result.kv_capacity = p.plan.kv_pages * kPage; result.kv_capacity_page_groups = p.plan.kv_pages;
    result.kv_capacity_max_page_groups = pages_for(p.options.max_context);
    // kv_cache is the global format; gemma4_kv states the sliding rings' format (bf16 or fp8) explicitly.
    result.kv_cache = p.options.kv_cache;
    result.gemma4_kv = Gemma4KvMemorySummary{
        .requested = p.options.kv_cache, .global = p.options.kv_cache, .sliding = p.options.sliding_kv_cache,
        .qk_mode = p.options.qk_mode, .global_key_only = p.options.global_kv_storage == KvStorageModel::KeyOnly,
        .global_payload_bytes = p.global_payload_bytes,
        .sliding_payload_bytes = p.sliding_payload_bytes};
    result.kv_payload_bytes = p.global_payload_bytes + p.sliding_payload_bytes;
    result.gemma4_host_experts = gemma4_host_expert_totals();
    result.sequence.capacity_bytes = static_cast<std::size_t>(p.plan.kv + p.plan.io);
    result.sequence.used_bytes = result.sequence.capacity_bytes;
    result.sequence.peak_used_bytes = result.sequence.capacity_bytes;
    result.workspace.capacity_bytes = p.workspace.capacity();
    result.workspace.used_bytes = p.workspace.used(); result.workspace.peak_used_bytes = p.workspace.peak_used();
    result.workspace_logical_peak_bytes = p.workspace.peak_used();
    result.gemma4_value_shadow_bytes = static_cast<std::size_t>(p.plan.value_shadow);
    result.cuda_graph_allowance_bytes = static_cast<std::size_t>(p.plan.graph_allowance);
    result.cuda_graph_measured_bytes = p.graph_measured_bytes;
    result.runtime_reservation_bytes = static_cast<std::size_t>(p.plan.fixed_bytes());
    result.minimum_runtime_reservation_bytes = p.plan.curve.minimum_device_reservation_bytes;
    result.kv_capacity_increment_bytes = p.plan.curve.bytes_per_additional_main_page_group;
    return result;
}
MemoryUsage Program::memory_usage() const noexcept {
    const auto& p = *impl_; MemoryUsage out;
    const auto& storage = p.parameters.model.storage_stats();
    // The materialized arena plus the row scales Parameters prepared from the FP8 projections.
    out.device.weights = storage.device_capacity_bytes + p.parameters.derived_device_bytes();
    // KV: every global and ring payload (codes and FP16 scales), the staging ring when there is one, and the page tables, all
    // reserved at construction.
    out.device.kv = p.plan.kv;
    if (p.occupied) {
        // The live request's tokens: global pages up to its frontier and the rings' filled share.
        const std::uint32_t pages = p.plan.kv_pages;
        const std::uint32_t used = std::min(pages, pages_for(std::max(p.fed, p.physical_written)));
        const std::uint32_t rings = std::min(pages, p.ring_pages_);
        std::uint64_t bytes = 8ULL * used;
        if (pages != 0) { bytes += p.global_payload_bytes * used / pages; }
        if (rings != 0) {
            bytes += (p.sliding_payload_bytes - p.staging_payload_bytes) * std::min(rings, used) / rings +
                     p.staging_payload_bytes;
        }
        out.device.kv_used = std::min<std::uint64_t>(bytes, out.device.kv);
    }
    out.device.state = p.plan.io; // call inputs and outputs (hidden, head, sampler and distribution buffers)
    out.device.workspace = p.workspace.capacity() + p.plan.value_shadow + p.plan.vision;
    out.device.cuda_graphs = p.graph_measured_bytes;
    out.host.weights = storage.pinned_bytes + storage.retained_host_bytes;
    out.host.staging = kUploadStagingRingBytes + p.host_step.size();
    return out;
}
void Program::reset_memory_peaks() noexcept { impl_->workspace.reset_peak(); }

ScoreResult Program::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options) {
    auto& p = *impl_;
    if (!p.options.causal_scoring) { throw std::logic_error("Gemma4 Program was not planned for causal scoring"); }
    if (p.occupied || has_context_transaction() || p.pending) { throw std::logic_error("Gemma4 scoring needs an idle Program"); }
    const auto& tokens = prompt.tokens(); const auto n = tokens.size();
    if (!prompt.media().empty() && !p.vision) {
        throw std::invalid_argument("Gemma4 prompt carries images but the Program was planned without --vision");
    }
    p.scoring_media = prompt.media().empty() ? nullptr : &prompt.media();
    struct ScoringMedia {
        const PromptMedia*& slot;
        ~ScoringMedia() { slot = nullptr; }
    } scoring_media{p.scoring_media};
    if (n < 2 || n > p.capacity() || first_target == 0 || first_target >= n) {
        throw std::invalid_argument("Gemma4 causal scoring window or first_target is invalid");
    }
    const auto scored = n - first_target;
    if (options.top_k > std::min(kMaximumScoreTopTokens, p.config().vocab_size) ||
        options.candidates_per_position > kMaximumScoreTopTokens ||
        options.candidates.size() != scored * options.candidates_per_position ||
        options.logits_positions.size() > kMaximumScoreLogitPositions) {
        throw std::invalid_argument("Gemma4 causal scoring distribution shape is invalid");
    }
    for (const auto token : tokens) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= p.config().vocab_size) {
            throw std::invalid_argument("Gemma4 score token outside public vocabulary");
        }
    }
    for (const auto token : options.candidates) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= p.config().vocab_size) {
            throw std::invalid_argument("Gemma4 score candidate outside public vocabulary");
        }
    }
    for (std::size_t i = 0; i < options.logits_positions.size(); ++i) {
        if (options.logits_positions[i] >= scored ||
            (i != 0 && options.logits_positions[i - 1] >= options.logits_positions[i])) {
            throw std::invalid_argument("Gemma4 score logits positions must be strictly ascending within the scored range");
        }
    }
    if (options.gemma4_hf_two_round_geglu && !p.config().enable_moe_block) {
        throw std::invalid_argument(
            "Gemma4 HF two-round GeGLU is a 26B-A4B diagnostic and this model is not that route");
    }
    if (options.stage_capture_position && *options.stage_capture_position >= n - 1) {
        throw std::invalid_argument("Gemma4 score stage capture position is not an input position");
    }
    ScoreResult result;
    result.logprobs.reserve(scored); result.top_ids.reserve(scored * options.top_k);
    result.top_logprobs.reserve(scored * options.top_k);
    result.candidate_logprobs.reserve(options.candidates.size());
    result.logits.reserve(options.logits_positions.size() * static_cast<std::size_t>(p.config().vocab_size));
    std::size_t selected = 0;
    p.occupied = true; p.fed = p.physical_written = 0;
    p.route_observer = options.route_observer;
    p.stage_observer = options.stage_observer;
    p.stage_full_columns = options.stage_full_columns;
    p.hf_two_round_geglu = options.gemma4_hf_two_round_geglu;
    const bool capture_hidden = options.prompt_hidden_states;
    bool hidden_captured = false;
    if (capture_hidden) {
        p.hidden_capture.assign(static_cast<std::size_t>(p.config().num_hidden_layers) * p.config().hidden_size, 0);
    } else {
        // A previous call on this Program may have captured hidden rows; the stage observer alone
        // must not run the hidden observer (its size check is the only guard).
        p.hidden_capture.clear();
    }
    try {
        for (std::uint32_t cursor = 0; cursor < n - 1;) {
            auto width = std::min<std::uint32_t>(p.options.prefill_chunk, static_cast<std::uint32_t>(n - 1) - cursor);
            if (options.incremental) {
                width = cursor < first_target ? std::min(width, first_target - cursor) : 1;
            }
            width = p.call_width(cursor, width, static_cast<std::uint32_t>(n - 1));
            // Only a chunk with a predictor reads its final hidden state; an earlier one only feeds K/V.
            const bool predicts = std::max(cursor, first_target - 1) < cursor + width;
            // The last input position scoring actually processes: tokens[n-1] is only a target, so
            // the comparable residual is at n-2 (HF hidden_states[:, -2]). A diagnostic capture may
            // name any earlier input position instead.
            const auto capture_position = options.stage_capture_position.value_or(n - 2);
            const bool capture_now = (capture_hidden || static_cast<bool>(options.stage_observer)) &&
                                     !hidden_captured && capture_position >= cursor &&
                                     capture_position < cursor + width;
            p.capture_column = capture_now ? static_cast<std::int32_t>(capture_position - cursor) : -1;
            p.run_layers(std::span<const TokenId>(tokens).subspan(cursor, width), cursor, nullptr, predicts,
                         capture_hidden || static_cast<bool>(options.stage_observer) ||
                             static_cast<bool>(options.route_observer) ||
                             options.gemma4_hf_two_round_geglu);
            if (capture_now) {
                hidden_captured = true;
                p.capture_column = -1;
            }
            const auto first = std::max(cursor, first_target - 1);
            for (auto predictor = first; predictor < cursor + width;) {
                const auto columns = std::min<std::uint32_t>(kScoreTile, cursor + width - predictor);
                p.head_body(static_cast<int>(predictor - cursor), static_cast<int>(columns));
                const auto values = p.logits(static_cast<int>(columns));
                const auto position = predictor + 1 - first_target;
                p.target_scores(values, std::span<const TokenId>(tokens).subspan(predictor + 1, columns), 1, result.logprobs);
                if (options.top_k) { p.top_scores(values, options.top_k, result.top_ids, result.top_logprobs); }
                if (options.candidates_per_position) {
                    const auto count = options.candidates_per_position;
                    p.target_scores(values, std::span<const TokenId>(options.candidates).subspan(
                        static_cast<std::size_t>(position) * count, static_cast<std::size_t>(columns) * count),
                        static_cast<int>(count), result.candidate_logprobs);
                }
                while (selected < options.logits_positions.size() && options.logits_positions[selected] < position + columns) {
                    const auto column = options.logits_positions[selected] - position;
                    const auto* source = static_cast<const std::uint16_t*>(values.data) +
                        static_cast<std::size_t>(column) * p.config().vocab_size;
                    CUDA_CHECK(cudaMemcpyAsync(p.host_logits.data(), source, p.host_logits.size() * sizeof(std::uint16_t),
                        cudaMemcpyDeviceToHost, p.stream));
                    CUDA_CHECK(cudaStreamSynchronize(p.stream));
                    for (const auto bits : p.host_logits) {
                        result.logits.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16));
                    }
                    ++selected;
                }
                predictor += columns;
            }
            cursor += width;
        }
        if (capture_hidden) {
            p.synchronize();
            result.hidden_state_layers = p.config().num_hidden_layers;
            result.hidden_states.reserve(p.hidden_capture.size());
            for (const auto bits : p.hidden_capture) {
                result.hidden_states.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16));
            }
        }
        p.route_observer = {};
        p.stage_observer = {};
        p.hf_two_round_geglu = false;
        p.clear();
        return result;
    } catch (...) {
        // Preserve the original recoverable CUDA exception; settlement must finish before a new
        // scoring call can reuse the rings, graph operands or staging addresses.
        const bool recovered = recover_after_failure();
        if (!recovered) { throw std::runtime_error("Gemma4 scoring failed and the device could not recover"); }
        throw;
    }
}

void Program::maintain() noexcept {
    if (!impl_->prefix_cache) { return; }
    try {
        impl_->prefix_cache->poll();
    } catch (const std::exception& error) {
        impl_->clear_prefix_after_release = true;
        try {
            impl_->diagnostic(std::string("Gemma4: retiring prefix-cache Host transfers failed: ") + error.what(),
                DiagnosticLevel::Warning);
        } catch (...) {}
    } catch (...) {
        impl_->clear_prefix_after_release = true;
        impl_->diagnostic("Gemma4: retiring prefix-cache Host transfers failed", DiagnosticLevel::Warning);
    }
}
void Program::maintain_busy() noexcept { maintain(); }

ScoreResult Program::diagnostic_score_bound(SequenceHandle sequence, std::uint32_t first_target,
    const std::function<void(std::span<const std::uint16_t>, std::int32_t, std::uint32_t)>& observer) {
    auto& p = *impl_;
    p.require(sequence);
    const auto n = static_cast<std::uint32_t>(p.ledger.size());
    if (!p.options.causal_scoring || !p.request || p.prefilled || p.replaying || p.pending ||
        p.finishable || has_context_transaction() || !observer || first_target == 0 ||
        first_target >= n || p.fed > first_target - 1) {
        throw std::logic_error("Gemma4 diagnostic scoring needs a bound prefill before its first predictor");
    }
    ScoreResult result;
    result.logprobs.reserve(n - first_target);
    try {
        // Unlike causal_score, do not reset fed: poll_context's Host restore is the input state.
        // Feed the full prompt, as serving does, including its final non-predictor input token.
        while (p.fed < n) {
            const auto cursor = p.fed;
            const auto width = p.call_width(cursor, std::min(p.options.prefill_chunk, p.next_call_end() - cursor), p.next_call_end());
            if (width == 0) { throw std::logic_error("Gemma4 diagnostic prefill made no progress"); }
            const bool predicts = std::max(cursor, first_target - 1) < std::min(cursor + width, n - 1);
            p.run_layers(std::span<const TokenId>(p.ledger).subspan(cursor, width), cursor, nullptr, predicts);
            p.note_grid_call(cursor, width);
            p.after_prefill_call();
            for (auto predictor = std::max(cursor, first_target - 1);
                 predictor < std::min(cursor + width, n - 1);) {
                const auto columns = std::min<std::uint32_t>(kScoreTile,
                    std::min(cursor + width, n - 1) - predictor);
                // Keep the serving GEMV head for every predictor; batch only transfer/reduction.
                for (std::uint32_t c = 0; c < columns; ++c) {
                    p.head_body(static_cast<int>(predictor - cursor + c), 1, static_cast<int>(c));
                }
                const auto values = p.logits(static_cast<int>(columns));
                p.target_scores(values, std::span<const TokenId>(p.ledger).subspan(predictor + 1, columns),
                    1, result.logprobs);
                const auto cells = static_cast<std::size_t>(columns) * p.config().vocab_size;
                if (p.host_logits.size() < cells) { p.host_logits.resize(cells); }
                CUDA_CHECK(cudaMemcpyAsync(p.host_logits.data(), values.data,
                    cells * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, p.stream));
                p.synchronize();
                observer(std::span<const std::uint16_t>(p.host_logits).first(cells),
                    static_cast<std::int32_t>(p.config().vocab_size),
                    predictor + 1 - first_target);
                predictor += columns;
            }
        }
        if (result.logprobs.size() != n - first_target) {
            throw std::logic_error("Gemma4 diagnostic scoring omitted suffix targets");
        }
        // Ordinary selected-logit scoring reuses this vector as exactly one vocabulary row.
        p.host_logits.resize(p.config().vocab_size);
        p.prefix_finish(false);
        p.route_observer = {};
        p.stage_observer = {};
        p.hf_two_round_geglu = false;
        p.clear();
        return result;
    } catch (...) {
        p.host_logits.resize(p.config().vocab_size);
        const bool recovered = recover_after_failure();
        if (!recovered) { throw std::runtime_error("Gemma4 diagnostic scoring failed and the device could not recover"); }
        throw;
    }
}
} // namespace infernix::models::gemma4
