// The development phase timer's initialization, boundary and capture behaviour
// (core/phase_timing.{h,cu}). The cases are the ones that were wrong or untested in the 2026-12-12
// campaign: a tick before any phase_timing_enabled() must still read the environment (the defect
// was that every entry point read the false default, so the timer never fired); a request boundary
// must discard load/warmup ticks; a phase span must not absorb the host stall before its entry; a
// stream capture must leave the graph nodes untouched and the skipped calls counted; and a ring
// drain must neither lose nor duplicate a span.
#include "core/phase_timing.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace {

namespace core = infernix::core;

int g_failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "phase timing: %s\n", what);
    ++g_failures;
}

void set_environment(const char* value) {
#ifdef _WIN32
    _putenv_s("INFERNIX_PHASE_TIMING", value);
#else
    setenv("INFERNIX_PHASE_TIMING", value, 1);
#endif
}

__global__ void spin_kernel(long long cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {}
}

bool run_case(const cudaStream_t stream, long long cycles, double cycle_ms) {
    // 1. Initialization: the very first call is a phase_tick, with nobody having asked
    // phase_timing_enabled() first. It must read the environment (enabled) and must not invent a
    // span; with no request boundary open the call is counted as skipped, not timed.
    set_environment("1");
    core::phase_tick(core::Phase::kHead, stream);
    auto stats = core::phase_timing_stats();
    check(stats.enabled, "a tick before any explicit probe did not enable the timer");
    check(stats.skipped_before_begin == 1,
          "a tick before the request boundary was not counted as skipped");

    // 2. The request boundary resets everything the load or warmup produced.
    core::phase_timing_begin("test");
    stats = core::phase_timing_stats();
    check(stats.enabled && stats.recording, "the request boundary did not open a window");
    check(stats.skipped_before_begin == 0, "the request boundary did not reset the skip counters");

    // 3. A bracketed phase measures its own device work.
    core::phase_enter(core::Phase::kMoeDense, stream);
    spin_kernel<<<1, 32, 0, stream>>>(cycles);
    core::phase_tick(core::Phase::kMoeDense, stream);
    stats = core::phase_timing_stats();
    const double dense_ms = stats.phase_ms[static_cast<int>(core::Phase::kMoeDense)];
    check(stats.ticks[static_cast<int>(core::Phase::kMoeDense)] == 1,
          "a bracketed phase did not record exactly one span");
    check(dense_ms >= cycle_ms * 0.5, "the phase span is shorter than the kernel it brackets");
    check(dense_ms < cycle_ms * 20.0, "the phase span is implausible for the kernel it brackets");

    // 4. A host stall between phases is a gap, not part of either phase.
    core::phase_enter(core::Phase::kAttention, stream);
    core::phase_tick(core::Phase::kAttention, stream);
    stats                     = core::phase_timing_stats();
    const double gap_before  = stats.gap_ms;
    const double attention_ms = stats.phase_ms[static_cast<int>(core::Phase::kAttention)];
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    core::phase_enter(core::Phase::kSample, stream);
    spin_kernel<<<1, 32, 0, stream>>>(cycles / 4);
    core::phase_tick(core::Phase::kSample, stream);
    stats = core::phase_timing_stats();
    check(stats.gap_ms - gap_before >= 5.0, "the host stall between phases did not land in the gap");
    check(stats.phase_ms[static_cast<int>(core::Phase::kAttention)] < attention_ms + 2.0,
          "the host stall was folded into the preceding phase");

    // 4b. An exit without its entry is a broken bracket, not a gap: a layer whose block was skipped
    // must not fabricate a span or an interval.
    const double gap_before_stray = stats.gap_ms;
    core::phase_tick(core::Phase::kTail, stream);
    stats = core::phase_timing_stats();
    check(stats.unpaired_entries == 1, "an exit without its entry was not counted as unpaired");
    check(stats.ticks[static_cast<int>(core::Phase::kTail)] == 0,
          "an exit without its entry produced a span");
    check(stats.gap_ms == gap_before_stray, "an exit without its entry fabricated a gap interval");

    // 5. A stream capture: the calls are skipped, counted, and no event record joins the graph.
    cudaGraph_t graph = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
          "starting the capture failed");
    core::phase_enter(core::Phase::kOProj, stream);
    core::phase_tick(core::Phase::kOProj, stream);
    check(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "ending the capture failed");
    check(graph != nullptr, "the capture produced no graph");
    if (graph != nullptr) { cudaGraphDestroy(graph); }
    stats = core::phase_timing_stats();
    check(stats.skipped_in_capture == 2, "captured calls were not counted as skipped");
    check(stats.ticks[static_cast<int>(core::Phase::kOProj)] == 0,
          "a captured call produced a phase span");

    // 6. The ring drains mid-window without losing or duplicating a span.
    constexpr int kSpans = 2500;
    for (int iteration = 0; iteration < kSpans; ++iteration) {
        core::phase_enter(core::Phase::kMoeExperts, stream);
        core::phase_tick(core::Phase::kMoeExperts, stream);
    }
    stats = core::phase_timing_stats();
    check(stats.ticks[static_cast<int>(core::Phase::kMoeExperts)] == kSpans,
          "a ring drain lost or duplicated a span");
    check(stats.unpaired_entries == 1, "a well-formed bracket was reported as unpaired");

    // 7. Disabling re-probes at the next boundary; a disabled window records nothing.
    set_environment("0");
    core::phase_timing_begin("off");
    core::phase_enter(core::Phase::kMoeDense, stream);
    core::phase_tick(core::Phase::kMoeDense, stream);
    stats = core::phase_timing_stats();
    check(!stats.enabled && !stats.recording, "the disabled boundary kept the timer enabled");
    check(stats.ticks[static_cast<int>(core::Phase::kMoeDense)] == 0,
          "a disabled window recorded a span");
    check(!core::phase_timing_report(stdout), "the disabled timer printed a report");
    return g_failures == 0;
}

} // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::fprintf(stderr, "phase timing: no CUDA device\n");
        return 77;
    }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess) { return 77; }
    int clock_khz = 0;
    if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0) != cudaSuccess) { return 77; }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { return 77; }
    const double cycle_ms = 2.0;
    // clockRate is kHz: cycles = milliseconds / 1000 * clockRate * 1000.
    const long long cycles = static_cast<long long>(cycle_ms * static_cast<double>(clock_khz));
    const bool passed = run_case(stream, cycles, cycle_ms);
    cudaStreamDestroy(stream);
    if (g_failures == 0) { std::printf("phase timing: all cases passed\n"); }
    return passed ? 0 : 1;
}
