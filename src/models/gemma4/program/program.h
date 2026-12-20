#pragma once

// Native single-lane Gemma 4 execution with a Host-tier prefix cache: global KV blocks are content
// addressed on the Host (one slab per 64-token page), snapshots keep the sliding rings' window, and
// a binding restores the deepest matching snapshot. No cached state is persisted (D5).
#include "models/gemma4/config.h"
#include "infernix/ops/gemma4_cache.h"
#include "models/gemma4/model.h"
#include "models/gemma4/frontend/frontend.h"
#include "models/gemma4/frontend/output_session.h"
#include "models/gemma4/frontend/prompt.h"
#include "models/gemma4/program/kv_layout.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/prefix_cache/persist_result.h"
#include "runtime/prefix_cache/ssd_stats.h"

#include <array>
#include <chrono>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::gemma4 {
namespace execution { class Parameters; }
namespace detail { struct ProgramImpl; struct RequestPlan; struct ResumeData; }

struct PhysicalUsageSnapshot {
    runtime::ContextResourceUsage occupied;
    runtime::ContextResourceUsage capacity;
};
struct HybridPrefixCacheStats {
    std::uint32_t nodes = 0, snapshots = 0, device_resident_blocks = 0,
        device_evictable_blocks = 0, host_slabs = 0, host_free_slabs = 0;
    std::uint64_t host_slab_bytes = 0, snapshot_hits = 0, reused_tokens = 0,
        blocks_inserted = 0, blocks_reattached = 0, blocks_duplicate = 0,
        taps_created = 0, taps_skipped = 0, endpoints_created = 0,
        host_image_writes = 0, host_block_writes = 0, host_image_restores = 0,
        host_block_restores = 0, prefetched_blocks = 0, host_write_bytes = 0,
        host_restore_bytes = 0, evicted_blocks = 0, host_snapshot_evictions = 0,
        host_dead_reclaims = 0, unbacked_node_losses = 0;
    std::uint32_t held_snapshots = 0;
    std::uint64_t held_device_evictions = 0, held_snapshot_losses = 0,
        held_host_refusals = 0, host_move_refusals = 0, tool_call_holds = 0;
    runtime::prefix_cache::SsdTierStats ssd;
};
class SequenceHandle {
public:
    SequenceHandle() noexcept = default;
    friend bool operator==(SequenceHandle, SequenceHandle) noexcept = default;
private:
    const void* owner_ = nullptr;
    std::uint32_t lane_ = 0;
    std::uint64_t epoch_ = 0;
    friend struct detail::ProgramImpl;
};
struct SourceCandidate {
    std::uint32_t reused_tokens = 0;
    PrefixReusePath reuse_path = PrefixReusePath::Root;
    std::uint32_t cached_block_tokens = 0;
};
struct BindingReservation {
    bool reserved = false;
    bool source_valid = true;
    bool capacity_possible = true;
    runtime::ContextResourceUsage shortage;
    // Whether evicting cached Device pages could cover the shortage: no cached block holds Device
    // memory here (hybrid_reclaim), so the Engine's reclaim finds nothing either way.
    bool reclaim_cache = true;
    std::exception_ptr refusal;
    explicit operator bool() const noexcept { return reserved; }
};
class RequestBasePlan {
public:
    RequestBasePlan(RequestBasePlan&&) noexcept = default;
    RequestBasePlan& operator=(RequestBasePlan&&) noexcept = default;
    RequestBasePlan(const RequestBasePlan&) = delete;
    RequestBasePlan& operator=(const RequestBasePlan&) = delete;
    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;
private:
    explicit RequestBasePlan(std::shared_ptr<const detail::RequestPlan> plan) : impl_(std::move(plan)) {}
    std::shared_ptr<const detail::RequestPlan> impl_;
    friend class Program;
};
class ResumeState {
public:
    ResumeState(ResumeState&&) noexcept;
    ResumeState& operator=(ResumeState&&) noexcept;
    ~ResumeState();
    ResumeState(const ResumeState&) = delete;
    ResumeState& operator=(const ResumeState&) = delete;
    [[nodiscard]] std::uint32_t frontier() const noexcept;
private:
    explicit ResumeState(std::unique_ptr<detail::ResumeData>) noexcept;
    std::unique_ptr<detail::ResumeData> impl_;
    friend class Program;
};
enum class ExecutionUnitKind : std::uint8_t { Prefill, Replay, Decode, Control, Normalize };
struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind = ExecutionUnitKind::Decode;
    std::uint32_t tokens = 0;
};
class PendingBatch {
public:
    PendingBatch() noexcept = default;
    PendingBatch(PendingBatch&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), transaction_(std::exchange(other.transaction_, 0)),
          sequence_(other.sequence_), tokens_(std::exchange(other.tokens_, {})),
          row_counts_(std::exchange(other.row_counts_, {})), row_stride_(other.row_stride_), timing_(other.timing_),
          failure_(other.failure_) {}
    PendingBatch& operator=(PendingBatch&&) = delete;
    PendingBatch(const PendingBatch&) = delete;
    PendingBatch& operator=(const PendingBatch&) = delete;
    [[nodiscard]] std::size_t row_count() const noexcept { return owner_ ? 1 : 0; }
    // A speculative round's row holds its licensed tokens (accepted drafts, then the correction or
    // bonus): row_counts() names how many, row_stride() the round's verified width.
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return tokens_; }
    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept { return row_counts_; }
    [[nodiscard]] std::uint32_t row_stride() const noexcept { return row_stride_; }
    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }
    [[nodiscard]] runtime::PendingRowFailure row_failure(std::size_t row) const {
        if (row >= row_count()) { throw std::out_of_range("Gemma4 pending row"); }
        return failure_;
    }
private:
    const void* owner_ = nullptr;
    std::uint64_t transaction_ = 0;
    SequenceHandle sequence_;
    std::span<const TokenId> tokens_;
    std::span<const std::int32_t> row_counts_;
    std::uint32_t row_stride_ = 1;
    runtime::ExecutionTiming timing_;
    runtime::PendingRowFailure failure_ = runtime::PendingRowFailure::None;
    friend struct detail::ProgramImpl;
};
struct PrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete = false;
    bool capacity_released = false;
    bool snapshot_published = false;
    runtime::ExecutionTiming timing;
    std::optional<PendingBatch> pending;
    std::optional<PromptReadout> readout;
};
struct CommitRowResult {
    runtime::CommitDisposition disposition = runtime::CommitDisposition::Active;
    GenerationTimings timings;
    SpeculativeStats speculative;
    struct SpeculativeCounters {
        std::uint64_t rounds = 0, drafted_tokens = 0, accepted_tokens = 0, fallback_steps = 0;
    } speculative_counters;
};
struct CommitResult {
    std::array<CommitRowResult, kMaximumConcurrency> rows{};
    std::size_t row_count = 0;
    runtime::ExecutionTiming timing;
};
struct DiscardResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    std::size_t row_count = 0;
};
struct FinishResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
    std::vector<ConstrainedDraw> constrained_draws;
    std::optional<ExpertCacheStats> expert_cache;
    std::optional<std::uint32_t> cache_created_prompt_tokens;
    // A release failure is reported after the lane is cleared, so the Engine can answer and recover.
    std::exception_ptr device_error;
};
struct AbortResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
    std::exception_ptr device_error;
};
struct ReplayProgress {
    std::uint32_t processed_tokens = 0;
    bool complete = false;
    runtime::ExecutionTiming timing;
};
enum class ContextOperationKind : std::uint8_t { Bind, Pause };
struct ContextProgress {
    ContextOperationKind kind = ContextOperationKind::Bind;
    bool advanced = false, complete = false, published = false;
    std::optional<SequenceHandle> sequence;
    std::optional<ResumeState> paused;
    bool replaying = false;
    runtime::ContextOperationCounts operations;
    std::optional<GenerationTimings> request_timings;
    SpeculativeStats request_speculative;
};
struct ProgramDevicePlan {
    std::uint32_t kv_pages = 0;
    // The sliding rings' pages per layer (persistent), and, when the prompt chunk is wide enough that a smaller persistent
    // ring pays (ProgramOptions::staged_sliding_ring), the pages of the one shared staging ring a wide prompt call runs on.
    std::uint32_t ring_pages = 0, staging_pages = 0;
    // KV includes global pools (BF16, or FP8 codes plus FP16 scales), the sliding rings (BF16, or FP8 codes plus
    // FP16 row scales), the shared staging ring when staged, and the page tables.
    std::uint64_t kv = 0, kv_max = 0, workspace = 0, state = 0, io = 0;
    // 26B D512 FP8 value shadow: one capacity-sized BF16 V plane reused by every global layer's wide
    // prefill call. It is a dedicated reservation charged here, not workspace the layer arena aliases.
    // 0 when the automatic value-shadow admission is off (other geometries, Key V, BF16/other QK).
    std::uint64_t value_shadow = 0;
    // 26B-A4B only: the shared routed-block scratch prepared for the prompt chunk's columns.
    std::uint64_t moe_workspace = 0;
    // 26B-A4B dynamic expert-frame tier: the price of its frames and tables (empty frames at startup,
    // filled by promotions during the run), charged in fixed_bytes.
    std::uint64_t moe_offload = 0;
    // Encoder arena, candidate-chunk soft-token rows and device tower staging; weights live in Model.
    std::uint64_t vision = 0;
    // graph_allowance: the CUDA graphs' memory, plus the FP8 ring's first-launch memory when graph preparation's warm
    // launches take it. ring_launch_allowance: that ring memory when there are no graphs (the first request takes it).
    std::uint64_t prepared_row_scales = 0, graph_allowance = 0, ring_launch_allowance = 0;
    std::uint32_t graph_bound = 0;
    runtime::SequenceCapacityCurve curve;
    [[nodiscard]] const runtime::SequenceCapacityCurve& capacity_curve() const noexcept { return curve; }
    [[nodiscard]] std::uint64_t fixed_bytes() const noexcept {
        return kv + workspace + state + io + value_shadow + prepared_row_scales + graph_allowance +
               ring_launch_allowance + moe_workspace + moe_offload + vision;
    }
};
struct ProgramOptions {
    std::uint32_t max_context = 0;
    std::uint32_t max_concurrency = 1;
    std::uint32_t prefill_chunk = 1024;
    std::uint32_t kv_capacity_tokens = 0;
    KvCacheStorage kv_cache = KvCacheStorage::BFloat16;
    // Global-layer storage model. KeyOnly (experimental, FP8 only) stores no V planes and rebuilds
    // V = unrope(K) / c in attention; the Program refuses it unless every global layer's key-norm
    // weight is one finite nonzero constant c (checked on the loaded weights).
    KvStorageModel global_kv_storage = KvStorageModel::KeyEqualsValue;
    // The staging ring's format: BF16 (default) or, opt-in, FP8 E4M3 K and V with one FP16 scale per D256 row
    // (requires FP8 global KV). Its own cache identity; combinable with KeyOnly and FP8 QK (global-only).
    KvCacheStorage sliding_kv_cache = KvCacheStorage::BFloat16;
    // Automatic value-shadow admission (not a user flag): the Engine turns it on only when this
    // start's exact geometry qualifies and the capacity-sized reservation fits without lowering the
    // resolved context. Direct Program users keep the pinned in-tile expansion.
    bool value_shadow = false;
    ops::Gemma4QkMode qk_mode = ops::Gemma4QkMode::BFloat16;
    [[nodiscard]] KvCacheLayout kv_layout() const noexcept { return {kv_cache, global_kv_storage, sliding_kv_cache}; }
    bool causal_scoring = false;
    // MTP drafts per round (1..kMaxDraftTokens) with the assistant loaded; 0 decodes plainly.
    std::uint32_t draft_tokens = 0;
    // Adaptive drafting (mtp_adaptive.h): each round stops at the first draft whose raw draft-head probability is at or
    // below 0.9 (keeping it) and verifies the drafts made, up to draft_tokens. Qualified for the resident 26B MoE with
    // draft_tokens 6 and the dense 31B with 3, on CUDA graphs; the Program refuses it elsewhere. False: every round
    // drafts and verifies draft_tokens.
    bool adaptive_draft = false;
    bool prefix_cache = false;
    // The prefix cache's pinned Host tier in bytes; 0 disables its construction (a cold lane).
    std::uint64_t host_bytes = 0;
    // free-cache-resume (the serving default; operator decision 2026-11-15, plan §17.11): blocks and
    // snapshots publish up to the valid frontier, including a prompt's end and decode-computed
    // endpoints, and a request resumes at any cached frontier. Without it (the
    // reproducible route) only state full prefill calls on the chunk grid computed is published and
    // restored, so a cached request's logits equal a cold prefill's bit for bit.
    bool free_cache_resume = false;
    bool reproducible = false;
    bool use_cuda_graph = true;
    DiagnosticObserver diagnostics;
    StartupObserver startup_observer;
    // Private numerical-evidence seam, never called during graph capture. Observes the already
    // produced BF16 [vocab,width] selecting logits after sampling/verification, before head reuse.
    // first_predictor is the absolute input position of column 0 (its output is at +1).
    // All host staging/copies are absent when unset; the span lives only for the callback.
    std::function<void(std::uint32_t first_predictor, std::uint32_t width,
                       std::span<const std::uint16_t>)> logits_observer;
    // Sliding rings of the prompt chunk's full size (pages_for(chunk + window - 1)) are kept at 24 pages per layer, plus
    // one shared staging ring of the full size, when the chunk is at least 1,024 and that is smaller. Not a serving
    // flag: false is the full-size ring on every layer, the reference the staged route is compared against.
    bool staged_sliding_ring = true;
    // 26B-A4B experimental host tier: the lowest N experts of every routed bank execute on the CPU,
    // the device bank holds only [N, 128). 0 is the resident route. Requires use_cuda_graph == false.
    std::uint32_t gemma4_host_experts = 0;
    // 26B-A4B dynamic expert-frame tier (--gemma4-offload-frames N): N device frames over the shared
    // ExpertResidency; framed experts run on the device, the rest on the CPU host tier. 0 is off, and the
    // route requires use_cuda_graph == false and no static host prefix or MTP drafts.
    std::uint32_t gemma4_offload_frames = 0;
    // 26B-A4B prefill layer bank (--gemma4-prefill-cold FILE): with gemma4_offload_frames, each prompt
    // turn copies the layer's non-resident experts to the device (double-buffered, one copy stream) and
    // runs them on the GPU; the file's cold experts are held out of the seeded home set. Empty is off.
    std::filesystem::path gemma4_prefill_cold;
    // 26B-A4B frame tier decode/verify miss assist: split narrow calls between the pinned CPU team and
    // the staged device records. Staging records, worker threads, the split override ("auto", "cpu",
    // "device" or a [0,1] fraction) and the between-token promotion switch.
    bool gemma4_decode_assist = true;
    std::uint32_t gemma4_decode_stage = 16;
    std::uint32_t gemma4_decode_threads = 0;
    std::string gemma4_decode_share = "auto";
    bool gemma4_decode_promote = true;
    // --vision (design §5, slice V4): the soft-token budget the vision tower is sized for (0: no tower, a text-only
    // Program that refuses a prompt carrying images) and whether the tower streams from pinned RAM. The Model must
    // have been loaded with LoadOptions::vision.
    std::uint32_t vision_soft_tokens = 0;
    bool vision_offload = false;
};
// Whether a dev diagnostic that adaptive MTP drafting cannot run beside is active (graph attribution, the
// INFERNIX_MM_ROUTE_SNAPSHOT route capture); the Engine's adaptive default stays off then.
[[nodiscard]] bool adaptive_draft_diagnostics_active();
class Program {
public:
    Program(const execution::Parameters&, DeviceContext&, ProgramOptions);
    ~Program() noexcept;
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    [[nodiscard]] static ProgramDevicePlan plan_device(const Model&, const ProgramOptions&, std::uint32_t public_tokens);
    // The exact stored-V geometry the automatic value shadow serves: global D=512, 16 query heads
    // and 2 global KV heads (the 26B route). No other provenance is needed; 31B's 32/4 shape and
    // every BF16/Key/other-QK route stay on the pinned in-tile expansion.
    [[nodiscard]] static bool value_shadow_supported(const Model&) noexcept;
    // One BF16 V plane for `kv_pages` physical pages: pages * 64 tokens * 2 KV heads * 512 dims * 2 B.
    [[nodiscard]] static std::uint64_t value_shadow_bytes(std::uint32_t kv_pages) noexcept;
    // The tower's device needs beside the weights (arena, candidate-chunk rows and offload staging).
    // Included once in plan_device's fixed reservation and capacity curve.
    [[nodiscard]] static std::uint64_t vision_device_bytes(const Model&, const ProgramOptions&);
    [[nodiscard]] const ProgramDevicePlan& device_plan() const noexcept;
    // The 26B static CPU prefix's cumulative placement/transfer counters, absent on every other route.
    [[nodiscard]] std::optional<Gemma4HostExpertTotals> gemma4_host_expert_totals() const noexcept;
    // The prefix cache's pinned Host tier the Program was constructed with (0: none constructed).
    [[nodiscard]] std::uint64_t host_bytes() const noexcept;
    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&&, const runtime::ResolvedExecutionOptions&);
    // A paused request's (`resume`) quote never passes its paused frontier.
    [[nodiscard]] std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan&, const ResumeState*);
    [[nodiscard]] BindingReservation start_binding(const RequestBasePlan&, runtime::LaneId,
        const SourceCandidate&, ResumeState* = nullptr, ExecutionUnitKind = ExecutionUnitKind::Decode, std::uint32_t = 1);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView);
    [[nodiscard]] bool has_context_transaction() const noexcept;
    [[nodiscard]] bool context_blocks(SequenceHandle) const noexcept;
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit>);
    void release_units(std::span<const SequenceHandle>) noexcept {}
    [[nodiscard]] bool recovery_pending(SequenceHandle) const noexcept { return false; }
    [[nodiscard]] bool start_pause(SequenceHandle, runtime::ExecutionTiming* = nullptr);
    // Prices the same frontier start_pause can capture: free-cache state, or an exact grid prefix.
    [[nodiscard]] std::uint32_t pause_replay_tokens(SequenceHandle) const noexcept;
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle, runtime::ExecutionTiming* = nullptr);
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle, runtime::ExecutionTiming* = nullptr,
        runtime::TokenMaskProvider* = nullptr);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle>, std::span<const runtime::RoundBudget>,
        runtime::ExecutionTiming* = nullptr, runtime::TokenMaskProvider* = nullptr);
    [[nodiscard]] runtime::ExecutionTiming append_forced_tokens(std::span<const SequenceHandle>,
        std::span<const TokenId>, std::uint32_t, std::span<const std::optional<std::uint32_t>>,
        runtime::ExecutionTiming* = nullptr);
    [[nodiscard]] CommitResult commit(PendingBatch&&, std::span<const runtime::CommitDecision>,
        runtime::CommitObservation = runtime::CommitObservation::AllRows, runtime::ExecutionTiming* = nullptr);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&&) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle) noexcept;
    void fail_all_cleanup() noexcept;
    [[nodiscard]] bool recover_after_failure() noexcept;
    void shutdown_cleanup() noexcept;
    // No elastic tiers or SSD producer. Maintenance nonblockingly retires completed Host
    // prefix-cache copies; the fixed Host capacity does not resize.
    void maintain() noexcept;
    void maintain_busy() noexcept;
    void set_maintenance_waker(std::function<void()>) noexcept {}
    [[nodiscard]] std::uint64_t engine_thread_cpus() const noexcept { return 0; }
    [[nodiscard]] std::optional<ExpertCacheTotals> expert_cache_totals() const noexcept { return std::nullopt; }
    // Global KV lives in the sequence's own contiguous pages, so no cached block holds Device
    // memory a shortage could reclaim and there is no spare Device cache to prefetch into.
    [[nodiscard]] bool hybrid_reclaim(runtime::ContextResourceUsage) noexcept { return false; }
    [[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan&, bool) const noexcept { return 0; }
    [[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept { return 0; }
    // Holds the snapshots the queued requests would resume from (hybrid-prefix-cache-spec §9.6);
    // `resumes` names each paused request's state (null for a fresh one).
    void hybrid_hold_queue(std::span<const RequestBasePlan* const>, std::span<const ResumeState* const>) noexcept;
    // Tool-call holds are refused at startup (model_instance.cpp); this is never reached.
    void hybrid_hold_continuation(std::chrono::steady_clock::time_point);
    [[nodiscard]] bool hybrid_holds_stale() const noexcept { return false; }
    // Changes whenever a snapshot is published or removed.
    [[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept;
    // There is no SSD tier: nothing is read from or written to storage.
    [[nodiscard]] bool hybrid_poll_storage() noexcept { return false; }
    [[nodiscard]] bool hybrid_source_pending() const noexcept { return false; }
    [[nodiscard]] bool hybrid_storage_due() const noexcept { return false; }
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> hybrid_storage_retry_at() const noexcept {
        return std::nullopt;
    }
    // A request resumes from any position with free-cache-resume (the grid is one token), else only
    // at multiples of the prefill chunk.
    [[nodiscard]] std::uint32_t hybrid_resume_grid() const noexcept;
    [[nodiscard]] HybridPrefixCacheStats hybrid_stats() const noexcept;
    [[nodiscard]] runtime::prefix_cache::PersistResult attach_prefix_cache_file(
        const std::filesystem::path&, std::string, const StartupObserver&);
    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> prefix_shutdown_save() const { return std::nullopt; }
    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> save_prefix_cache_now(const CancellationView&) { return std::nullopt; }
    [[nodiscard]] ScoreResult causal_score(PreparedPrompt&&, std::uint32_t, const ScoreOptions&);
    // Prefix-cache quality evidence seam (P7 conditional-distribution instrument): scores every suffix
    // predictor of an already bound prefill, preserving its restored frontier and serving call partition.
    // Observer receives BF16 [columns,vocab] tiles and the first scored-position offset.
    [[nodiscard]] ScoreResult diagnostic_score_bound(SequenceHandle, std::uint32_t first_target,
        const std::function<void(std::span<const std::uint16_t>, std::int32_t, std::uint32_t)>& observer);
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    // What the device and host hold now, by use (RuntimeStats::memory; the prefix cache's Host and SSD tiers and the
    // headroom are the Engine's to fill). Read from the plan and arena sizes already known; engine thread, O(1).
    [[nodiscard]] MemoryUsage memory_usage() const noexcept;
    void reset_memory_peaks() noexcept;
private:
    std::unique_ptr<detail::ProgramImpl> impl_;
};
struct RuntimeTypes {
    using Frontend = gemma4::Frontend;
    using PreparedPrompt = gemma4::PreparedPrompt;
    using NgramArchive = gemma4::NgramArchive;
    using OutputSession = gemma4::OutputSession;
    using PublishedOutput = gemma4::PublishedOutput;
    using RequestBasePlan = gemma4::RequestBasePlan;
    using SequenceHandle = gemma4::SequenceHandle;
    using SourceCandidate = gemma4::SourceCandidate;
    using ResumeState = gemma4::ResumeState;
    using ExecutionUnit = gemma4::ExecutionUnit;
    using ExecutionUnitKind = gemma4::ExecutionUnitKind;
    using ContextProgress = gemma4::ContextProgress;
    using PendingBatch = gemma4::PendingBatch;
    using PrefillProgress = gemma4::PrefillProgress;
    using ReplayProgress = gemma4::ReplayProgress;
    using CommitResult = gemma4::CommitResult;
    using DiscardResult = gemma4::DiscardResult;
    using FinishResult = gemma4::FinishResult;
    using AbortResult = gemma4::AbortResult;
    using BindingReservation = gemma4::BindingReservation;
    using Program = gemma4::Program;
};
} // namespace infernix::models::gemma4
