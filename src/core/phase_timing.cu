#include "core/phase_timing.h"

#include "core/graph_timing.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>

namespace infernix::core {
namespace {

constexpr int kRing = 4096;

enum class SlotKind : std::uint8_t { kBegin, kEnd };

struct Slot {
    Phase phase;
    SlotKind kind;
};

struct State {
    bool probed            = false;
    bool enabled           = false;
    bool recording         = false;
    const char* scope      = "";
    bool bound             = false;
    cudaStream_t stream    = nullptr;
    std::array<cudaEvent_t, kRing> events{};
    std::array<Slot, kRing> slots{};
    int pending            = 0;
    double phase_ms[kPhaseCount]      = {};
    double phase_max_ms[kPhaseCount] = {};
    std::int64_t ticks[kPhaseCount]   = {};
    double gap_ms                     = 0.0;
    std::int64_t gap_intervals        = 0;
    std::int64_t skipped_before_begin = 0;
    std::int64_t skipped_in_capture   = 0;
    std::int64_t skipped_other_stream = 0;
    std::int64_t unpaired_entries     = 0;
};

State& state() {
    static State value;
    return value;
}

std::mutex& mutex() {
    static std::mutex value;
    return value;
}

// The disabled fast path reads this and nothing else.
std::atomic<bool>& fast_enabled() {
    static std::atomic<bool> value{false};
    return value;
}

void probe_locked() {
    State& s         = state();
    const char* text = std::getenv("INFERNIX_PHASE_TIMING");
    s.enabled        = text != nullptr && *text != '\0' && std::strcmp(text, "0") != 0;
    s.probed         = true;
    fast_enabled().store(s.enabled, std::memory_order_relaxed);
}

bool ensure_event(State& s, int index) {
    if (s.events[index] != nullptr) { return true; }
    cudaEvent_t event = nullptr;
    if (cudaEventCreateWithFlags(&event, cudaEventDefault) != cudaSuccess) { return false; }
    s.events[index] = event;
    return true;
}

// Attributes every complete interval and keeps the final event as the next window's origin, so the
// interval that crosses a drain is measured once rather than dropped or double counted.
void drain_locked(State& s) {
    if (s.pending < 2) {
        s.pending = 0;
        return;
    }
    if (cudaEventSynchronize(s.events[s.pending - 1]) != cudaSuccess) {
        s.pending   = 0;
        s.recording = false;
        return;
    }
    for (int i = 1; i < s.pending; ++i) {
        float ms = 0.0F;
        if (cudaEventElapsedTime(&ms, s.events[i - 1], s.events[i]) != cudaSuccess || ms < 0.0F) {
            continue;
        }
        const Slot& previous = s.slots[i - 1];
        const Slot& current  = s.slots[i];
        if (current.kind == SlotKind::kEnd && previous.kind == SlotKind::kBegin &&
            current.phase == previous.phase) {
            const int index = static_cast<int>(current.phase);
            s.phase_ms[index] += static_cast<double>(ms);
            if (ms > s.phase_max_ms[index]) { s.phase_max_ms[index] = static_cast<double>(ms); }
            ++s.ticks[index];
            continue;
        }
        s.gap_ms += static_cast<double>(ms);
        ++s.gap_intervals;
        if (!(current.kind == SlotKind::kBegin && previous.kind == SlotKind::kEnd)) {
            // A begin without its end (or an end with a different/no begin): the pairing is broken.
            ++s.unpaired_entries;
        }
    }
    std::swap(s.events[0], s.events[s.pending - 1]);
    s.slots[0] = Slot{s.slots[s.pending - 1].phase, s.slots[s.pending - 1].kind};
    s.pending  = 1;
}

void record(Phase phase, void* stream_handle, SlotKind kind) {
    // The call sites only ever call these; probe here so the environment is read even when nobody
    // asks phase_timing_enabled(). Magic statics make the probe run exactly once.
    static const bool probed_once = [] {
        std::lock_guard<std::mutex> lock(mutex());
        probe_locked();
        return true;
    }();
    (void)probed_once;
    if (!fast_enabled().load(std::memory_order_relaxed)) {
        // The graph marker is independent of the eager timer: a capture is not bracketed by this
        // ring, but it may still be marked into the graph (and only an open capture on this thread
        // reacts). Outside one this is a thread-local null check.
        graph_timing_mark_phase(phase, kind == SlotKind::kBegin, stream_handle);
        return;
    }

    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    std::lock_guard<std::mutex> lock(mutex());
    State& s = state();
    if (!s.enabled) { return; }
    if (!s.recording) {
        ++s.skipped_before_begin;
        // Load/warmup eager calls are not part of a window, but a capture opened during load (the
        // Program's graph preparation) still needs its markers.
        graph_timing_mark_phase(phase, kind == SlotKind::kBegin, stream_handle);
        return;
    }
    if (static_cast<int>(phase) < 0 || static_cast<int>(phase) >= kPhaseCount) { return; }

    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) {
        ++s.skipped_in_capture;
        graph_timing_mark_phase(phase, kind == SlotKind::kBegin, stream_handle);
        return;
    }
    if (!s.bound) {
        s.bound  = true;
        s.stream = stream;
    } else if (s.stream != stream) {
        ++s.skipped_other_stream;
        return;
    }
    if (kind == SlotKind::kEnd) {
        // An exit without its entry (for example a layer whose block was skipped) has no span; drop
        // it and record the broken bracket rather than inventing a gap interval for it.
        const bool open = s.pending > 0 && s.slots[s.pending - 1].kind == SlotKind::kBegin &&
                          s.slots[s.pending - 1].phase == phase;
        if (!open) {
            ++s.unpaired_entries;
            return;
        }
    }

    if (s.pending + 1 > kRing) { drain_locked(s); }
    if (!ensure_event(s, s.pending)) {
        s.pending = 0;
        s.enabled = false;
        fast_enabled().store(false, std::memory_order_relaxed);
        return;
    }
    if (cudaEventRecord(s.events[s.pending], stream) != cudaSuccess) {
        s.pending   = 0;
        s.recording = false;
        return;
    }
    s.slots[s.pending] = Slot{phase, kind};
    ++s.pending;
}

} // namespace

bool phase_timing_enabled() {
    std::lock_guard<std::mutex> lock(mutex());
    if (!state().probed) { probe_locked(); }
    return state().enabled;
}

void phase_timing_begin(const char* scope) {
    graph_timing_begin_request(scope);
    std::lock_guard<std::mutex> lock(mutex());
    probe_locked();
    State& s    = state();
    s.recording = s.enabled;
    s.scope     = scope != nullptr ? scope : "";
    s.pending   = 0;
    s.bound     = false;
    s.stream    = nullptr;
    for (int i = 0; i < kPhaseCount; ++i) {
        s.phase_ms[i] = 0.0;
        s.ticks[i]    = 0;
    }
    s.gap_ms               = 0.0;
    s.gap_intervals        = 0;
    s.skipped_before_begin = 0;
    s.skipped_in_capture   = 0;
    s.skipped_other_stream = 0;
    s.unpaired_entries     = 0;
}

void phase_enter(Phase phase, void* stream) { record(phase, stream, SlotKind::kBegin); }

void phase_tick(Phase phase, void* stream) { record(phase, stream, SlotKind::kEnd); }

PhaseTimingStats phase_timing_stats() {
    std::lock_guard<std::mutex> lock(mutex());
    if (!state().probed) { probe_locked(); }
    State& s = state();
    if (s.enabled) { drain_locked(s); }
    PhaseTimingStats out;
    out.enabled   = s.enabled;
    out.recording = s.recording;
    for (int i = 0; i < kPhaseCount; ++i) {
        out.ticks[i]        = s.ticks[i];
        out.phase_ms[i]     = s.phase_ms[i];
        out.phase_max_ms[i] = s.phase_max_ms[i];
    }
    out.gap_ms               = s.gap_ms;
    out.gap_intervals        = s.gap_intervals;
    out.skipped_before_begin = s.skipped_before_begin;
    out.skipped_in_capture   = s.skipped_in_capture;
    out.skipped_other_stream = s.skipped_other_stream;
    out.unpaired_entries     = s.unpaired_entries;
    return out;
}

bool phase_timing_report(std::FILE* out) {
    std::lock_guard<std::mutex> lock(mutex());
    if (!state().probed) { probe_locked(); }
    State& s = state();
    if (!s.enabled || out == nullptr) { return false; }
    drain_locked(s);

    double total = 0.0;
    for (int i = 0; i < kPhaseCount; ++i) { total += s.phase_ms[i]; }
    std::fprintf(out, "[phase timing] request scope \"%s\", CUDA events, eager phase brackets\n",
                 s.scope);
    std::fprintf(out, "  %-16s %12s %10s %10s %10s %8s\n", "phase", "total ms", "spans", "ms/span",
                 "max ms", "share");
    for (int i = 0; i < kPhaseCount; ++i) {
        if (s.ticks[i] == 0 && s.phase_ms[i] == 0.0) { continue; }
        const double per =
            s.ticks[i] != 0 ? s.phase_ms[i] / static_cast<double>(s.ticks[i]) : 0.0;
        const double share = total > 0.0 ? 100.0 * s.phase_ms[i] / total : 0.0;
        std::fprintf(out, "  %-16s %12.3f %10lld %10.3f %10.3f %7.1f%%\n",
                     phase_name(static_cast<Phase>(i)), s.phase_ms[i], s.ticks[i], per,
                     s.phase_max_ms[i], share);
    }
    std::fprintf(out, "  %-16s %12.3f\n", "phase spans", total);
    std::fprintf(out, "  %-16s %12.3f %10lld\n", "device gaps", s.gap_ms, s.gap_intervals);
    std::fprintf(out, "  %-16s %12.3f\n", "spans+gaps", total + s.gap_ms);
    std::fprintf(out,
                 "  note: a span runs entry-to-exit, so a host stall before a phase is a gap, not a\n"
                 "        row; a stall between a phase's own enqueues stays inside its span and shows\n"
                 "        up as a max ms outlier (a first-touch allocation is one such stall).\n"
                 "        %lld calls skipped inside graph capture, %lld before the request boundary,\n"
                 "        %lld on another stream, %lld broken brackets. Captured rounds are not\n"
                 "        bracketed at all: when prefill chunks or decode rounds run as graphs their\n"
                 "        work is absent here, so these rows are eager spans only -- compare totals\n"
                 "        with the engine's graph-enabled aggregate and microbenchmarks.\n",
                 s.skipped_in_capture, s.skipped_before_begin, s.skipped_other_stream,
                 s.unpaired_entries);
    std::fflush(out);
    return true;
}

} // namespace infernix::core
