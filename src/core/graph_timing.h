#ifndef INFERNIX_CORE_GRAPH_TIMING_H
#define INFERNIX_CORE_GRAPH_TIMING_H

// Development-only timing of work that *executes inside* a captured CUDA graph (2026-12-13 26B
// performance campaign). The eager phase timer (core/phase_timing.h) skips every call made during a
// stream capture, so the decode/MTP round graphs it cannot see are the generation path's real cost.
//
// How it works, and why it is safe:
//   * While a DecodeGraphDefinition capture is open (`GraphProbe::begin_capture`), each mark enqueues
//     one one-thread kernel on the captured stream. During capture that launch becomes a kernel node
//     in the graph (a kernel is a node type every capture supports; a plain cudaEventRecord was
//     measured on this host to be accepted and silently dropped from the captured graph, so it is
//     not used). The marker kernel reads the device's `%globaltimer` (nanoseconds) and appends
//     `{timestamp, slot}` to a bounded device log with an atomic counter. The log belongs to the
//     probe and is freed only after the graph executables that write it (a Program declares its
//     probes before its graphs).
//   * Every replay executes the marker kernels, so the log accumulates *all* replays in the request
//     window, grouped by the graph's first region mark. The report prints per-round means over the
//     realized rounds and the count; it never divides a sum by a nominal number of rounds. The
//     launch counter (and launches on a stream other than the timed one) is kept so the report can
//     state what it aggregated.
//   * The report NEVER synchronizes on a graph event; there are none. It first requires a positive
//     launch count in the current request window, then cudaStreamQuery (no wait). Only a quiescent
//     stream is copied: a bounded cudaMemcpy of the counter and log. A captured-but-never-launched
//     graph wrote nothing and is classified from the host counter alone; a busy stream is reported
//     as busy without waiting; a truncated final group is dropped from the means and counted. There
//     is no drain wait of any kind.
//   * A request boundary (`graph_timing_begin_request`, called from phase_timing_begin) clears every
//     probe's launch counters, so graphs captured and warmed at load are not observations of the
//     measured request. A recapture inside the request (`select_sampler`) starts a new window too.
//   * Per-phase marks are only meaningful with a layer identity. The phase brackets record through a
//     thread-local layer scope set by `gemma4_layers`; marks for layers outside the sampled list are
//     skipped and counted. Coarse regions (round begin/drafts/verify/head/accept, decode
//     begin/layers/head/sample, prefill begin/layers) are recorded explicitly by the Program.
//   * Every marked graph is captured without conditional nodes: all its marks execute on every
//     replay, so each group in the log is one replay.
//   * The disabled path is one relaxed atomic load per phase bracket call, one per layer scope and
//     nothing per launch; no CUDA call, no allocation. Production behaviour is unchanged.
//
// The numbers are device intervals inside the executed graph, not user throughput, and the report
// states its sampling and overhead. This is application-level timing, never a hardware counter.

#include "core/phase_timing.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>

namespace infernix::core {

enum class GraphRegion : int {
    kRoundBegin = 0,  // the round body starts
    kRoundDrafts,     // after both assistant draft steps
    kRoundVerify,     // after the target verification forward (before the head)
    kRoundHead,       // after the head and its argmax
    kRoundEnd,        // after the speculative acceptance
    kDecodeBegin,     // the single-token decode body starts
    kDecodeLayers,    // after its layer stack
    kDecodeHead,      // after the head and its argmax
    kDecodeEnd,       // after the sampler
    kPrefillBegin,    // a prefill chunk graph starts
    kPrefillLayers,   // after its layer stack
    kCount
};

constexpr int kGraphRegionCount = static_cast<int>(GraphRegion::kCount);

// Sub-phases inside a layer block that the eager phase enum deliberately keeps coarse. They are
// recorded only by the graph collector, so they never disturb the eager phase table.
enum class GraphPhase : int {
    kRouter = 0,
    kRouterSelect,
    kDensePreNorm,
    kDenseGateUp,
    kDenseActivation,
    kDenseDown,
    kDensePostNorm,
    kExpertInputNorm,
    kExpertGateUp,
    kExpertMiddleEncode,
    kExpertDown,
    kExpertCombine,
    // Wide (INT8 A8) prefill sub-phases: the prefill chunk's expert bracket is split into the
    // activation quantizer, the route/prefix + invalid fill, and the two projections' quantizer.
    kExpertActivationQuantize,
    kExpertRoute,
    // The coarse kAttention bracket covers the QKV projection, KV preparation/write and the
    // attention kernel itself. These split it by the call that owns the time, and tag the MTP
    // assistant's own QKV projection and attention in the draft region.
    kAttnProjection,
    kAttnPrep,
    kAttnGlobal,
    kAttnSliding,
    kDraftQkv,
    kDraftAttention,
    kAttnD512Split,
    kAttnD512Combine,
    kAttnSimtSplit,
    kAttnSimtCombine,
    kCount
};

constexpr int kGraphPhaseCount = static_cast<int>(GraphPhase::kCount);

const char* graph_region_name(GraphRegion region);
const char* graph_phase_name(GraphPhase phase);

// False unless INFERNIX_GRAPH_TIMING is set to something other than "" or "0".
bool graph_timing_enabled();

// The request boundary: records the scope label, clears every registered probe's launch counters and
// observation state. Called from phase_timing_begin().
void graph_timing_begin_request(const char* scope = nullptr);

// One table when enabled, after the request's work has returned. Bounded: never synchronizes.
bool graph_timing_report(std::FILE* out);

// The layer the current phase brackets belong to. `layer < 0` is no layer: the bracket is not
// recorded as a phase mark. Inert (no CUDA call) when graph timing is disabled.
class GraphLayerScope {
public:
    explicit GraphLayerScope(int layer) noexcept;
    ~GraphLayerScope() noexcept;
    GraphLayerScope(const GraphLayerScope&) = delete;
    GraphLayerScope& operator=(const GraphLayerScope&) = delete;

private:
    int previous_;
};

namespace detail {
struct GraphProbeImpl;
}

// Called by the phase brackets. Outside a capture on this thread it is a no-op.
void graph_timing_mark_phase(Phase phase, bool begin, void* stream);
void graph_timing_mark_custom(GraphPhase phase, bool begin, void* stream);
void graph_timing_mark_region(GraphRegion region, void* stream);

// One graph template's markers. A probe is a Program member with a longer lifetime than the graph
// definitions/executables it marks; its events must outlive them.
class GraphProbe {
public:
    GraphProbe();
    ~GraphProbe();
    GraphProbe(const GraphProbe&) = delete;
    GraphProbe& operator=(const GraphProbe&) = delete;

    // Call immediately around DecodeGraphDefinition::capture. `sampled_layers` names the layers whose
    // phase brackets are marked (empty: coarse regions only). If `end_capture` is not reached (the
    // capture threw), call abort_capture().
    void begin_capture(const char* name, void* stream, std::span<const int> sampled_layers,
                       int layer_count = 0);
    void end_capture();
    void abort_capture();
    [[nodiscard]] bool capturing() const noexcept;

    // Call immediately after the graph executable's launch, on the launching stream.
    void note_launch(void* stream);

    // Clears this probe's request-window launch counters (the global boundary calls it).
    void reset_request();

    struct Stats {
        bool enabled   = false;
        bool capturing = false;
        bool captured  = false;
        bool never_launched = false; // captured, no replay in this request window
        bool busy           = false; // a replay (or later work) is still in flight: not sampled
        bool incomplete     = false; // the last mark has not completed: not sampled
        bool elapsed_error  = false; // the device rejected an interval
        bool stream_changed = false; // a replay ran on a stream other than the timed one
        bool mark_failed    = false; // an event could not be created or recorded
        std::uint64_t launches = 0;             // in this request window
        std::uint64_t other_stream_launches = 0;
        std::uint64_t marks = 0;                // recorded in the arm (capture order)
        std::uint64_t mark_failures = 0;
        std::uint64_t unmapped_marks = 0;       // phase marks for a layer outside sampled_layers
        std::uint64_t rounds = 0;               // complete replay groups in the log
        std::uint64_t dropped_records = 0;      // log overflow, or a truncated final group
        std::uint64_t intervals = 0;            // adjacent intervals actually timed
        int sampled_layers = 0;
        int layer_count = 0; // the model's layer count, for the labelled estimate
        // Mean per round of the interval from region r's mark to region r+1's mark.
        double region_ms[kGraphRegionCount]{};
        bool region_measured[kGraphRegionCount]{};
        // Mean per round of this phase's begin->end spans over the sampled layers.
        double phase_ms[static_cast<int>(Phase::kCount)]{};
        double phase_max_ms[static_cast<int>(Phase::kCount)]{};
        std::uint64_t phase_spans[static_cast<int>(Phase::kCount)]{};
        // The same means for the graph-only sub-phases inside the layer block.
        double custom_ms[kGraphPhaseCount]{};
        double custom_max_ms[kGraphPhaseCount]{};
        std::uint64_t custom_spans[kGraphPhaseCount]{};
        // Mean per round of the intervals that are neither a region step nor a phase bracket
        // (embedding, input norms, residual glue, inter-phase gaps) inside a region.
        double glue_ms = 0.0;
        double leaf_ms = 0.0;  // mean per round of non-nested (leaf) phase spans
        double total_ms = 0.0; // mean per round of first mark to last mark
    };

    // Bounded observation of the last completed replay. Never synchronizes, never blocks; classifies
    // every unavailable case instead of draining.
    [[nodiscard]] Stats stats() const;

    [[nodiscard]] const char* name() const noexcept;

private:
    std::unique_ptr<detail::GraphProbeImpl> impl_;
};

} // namespace infernix::core

#endif
