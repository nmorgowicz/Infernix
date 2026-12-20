#ifndef INFERNIX_CORE_PHASE_TIMING_H
#define INFERNIX_CORE_PHASE_TIMING_H

// Development-only phase timing (2026-12-12 26B performance campaign).
//
// Off unless INFERNIX_PHASE_TIMING is set to anything but "" or "0". Enablement is probed on the
// first phase call, on the first report and again at every phase_timing_begin(), so a caller that
// never asks phase_timing_enabled() still records (this was the original defect: every entry point
// read the false default and nothing ever read the environment). The disabled path is one atomic
// load per call and no CUDA call, so production behaviour, including its asynchrony, is unchanged.
//
// Semantics, deliberate:
//   * a phase is bracketed explicitly: phase_enter() records one event immediately before the
//     phase's kernels are enqueued, phase_tick() records one immediately after. The span between
//     them is the phase's device time. A host stall before the phase's entry is *outside* the span
//     (the entry event executes after the stall); the interval between one phase's exit and the
//     next phase's entry is reported as `gap`, never folded into a row.
//   * a phase span can still contain a host stall between two of its own kernel enqueues; that is
//     device idle inside the phase's execution period and is stated in the report.
//   * phase_timing_begin() is the request boundary: it re-probes the environment, discards the
//     load/warmup ticks (counted as `skipped_before_begin`) and resets the accumulators. A window
//     that is never begun records nothing.
//   * one stream per window. A call from a different stream is counted as `skipped_other_stream`
//     instead of mixing two timeline clocks.
//   * calls inside a stream capture are skipped and counted (`skipped_in_capture`): an event record
//     would become a graph node. Decode rounds run captured graphs, so the printed rows are eager
//     prefill spans; the graph aggregate must be compared separately (engine summary), and
//     --no-cuda-graph is the labelled way to get an eager decode breakdown.
//   * the event ring (4,096 events) drains with one cudaEventSynchronize per drain; the retained
//     final event becomes the next window's origin, so the interval across a drain is measured once
//     (as a gap or a span) rather than dropped or double counted.
//
// The numbers are per-phase device spans, not user throughput, and never a theoretical roofline.
#include <cstdint>
#include <cstdio>

namespace infernix::core {

enum class Phase : int {
    kEmbedNorm = 0, // token embedding and the per-layer input norm
    kAttention,     // qkv projection, prep/rope, attention
    kOProj,         // attention output projection
    kMoeDense,      // router, pre-FFN norms, dense gate/up/geglu/down and the expert activation norm
    kMoeExperts,    // expert dispatch (quantize, route, gate/up, down) and the combine
    kTail,          // post-FFN norms, mix, final scale, next-layer input norm
    kHead,          // final norm and the vocabulary head
    kSample,        // sampler
    kCount
};

constexpr int kPhaseCount = static_cast<int>(Phase::kCount);

constexpr const char* phase_name(Phase phase) {
    switch (phase) {
    case Phase::kEmbedNorm: return "embed_norm";
    case Phase::kAttention: return "attention_qkv";
    case Phase::kOProj: return "attn_out_proj";
    case Phase::kMoeDense: return "moe_dense";
    case Phase::kMoeExperts: return "moe_experts";
    case Phase::kTail: return "moe_tail_glue";
    case Phase::kHead: return "head_logits";
    case Phase::kSample: return "sample";
    default: return "?";
    }
}

bool phase_timing_enabled();

// One request's boundary. Re-reads INFERNIX_PHASE_TIMING, drops everything recorded so far (model
// load, graph warmup) and starts a window labelled `scope` (a literal; not copied).
void phase_timing_begin(const char* scope);

// `stream` is the caller's cudaStream_t as an opaque handle: this header stays CUDA-free so a
// host-only target (the CLI) can call the report. phase_enter is called before the phase's work is
// enqueued, phase_tick after it.
void phase_enter(Phase phase, void* stream);
void phase_tick(Phase phase, void* stream);

// What the timer holds, for tests and for callers that would rather read numbers than the table.
struct PhaseTimingStats {
    bool enabled   = false;
    bool recording = false;
    std::int64_t ticks[kPhaseCount]{};
    double phase_ms[kPhaseCount]{};
    double phase_max_ms[kPhaseCount]{};
    double gap_ms              = 0.0;
    std::int64_t gap_intervals = 0;
    std::int64_t skipped_before_begin = 0;
    std::int64_t skipped_in_capture   = 0;
    std::int64_t skipped_other_stream = 0;
    std::int64_t unpaired_entries     = 0;
};

PhaseTimingStats phase_timing_stats();

// Drains the ring and prints one table when enabled. Returns whether the timer is enabled.
bool phase_timing_report(std::FILE* out);

} // namespace infernix::core

#endif
