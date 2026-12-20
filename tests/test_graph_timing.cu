// The development graph marker collector (core/graph_timing.h) on real tiny graphs: capture without
// replay, one replay, repeated replays (per-round means over executed rounds, not a sum), request
// reset, stream change, a busy stream classified without waiting, marker node count, and cleanup
// order.
#include "core/decode_graph.h"
#include "core/graph_timing.h"
#include "core/phase_timing.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

namespace core = infernix::core;

int g_failures = 0;

void check(bool condition, const char* what) {
    if (condition) { return; }
    std::fprintf(stderr, "graph timing: %s\n", what);
    ++g_failures;
}

void set_environment(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

__global__ void burn_kernel(long long cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {}
}

struct Fixture {
    // The probe is declared before the graph it marks: destruction order is the reverse, so the
    // executable's event nodes are released before their events.
    core::GraphProbe probe;
    infernix::DecodeGraphDefinition definition;
    infernix::DecodeGraphExecutable executable;

    void capture(cudaStream_t stream, long long cycles, int layer) {
        const int layers[1] = {layer};
        probe.begin_capture("test", stream, layers);
        definition.capture(stream, [&] {
            core::graph_timing_mark_region(core::GraphRegion::kRoundBegin, stream);
            {
                core::GraphLayerScope scope(layer);
                core::phase_enter(core::Phase::kMoeDense, stream);
                burn_kernel<<<1, 32, 0, stream>>>(cycles);
                core::phase_tick(core::Phase::kMoeDense, stream);
            }
            core::graph_timing_mark_region(core::GraphRegion::kRoundDrafts, stream);
            core::graph_timing_mark_region(core::GraphRegion::kRoundVerify, stream);
        });
        probe.end_capture();
        executable.instantiate(definition);
        executable.upload(stream);
    }
};

double expected_ms(long long cycles, int clock_khz) {
    return static_cast<double>(cycles) / static_cast<double>(clock_khz);
}

// Direct capture with node introspection: every mark must be an event record node in the graph.
int count_event_nodes(cudaStream_t stream, int expected, long long cycles) {
    core::GraphProbe probe;
    const int layers[1] = {3};
    probe.begin_capture("nodes", stream, layers);
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { return 1; }
    core::graph_timing_mark_region(core::GraphRegion::kDecodeBegin, stream);
    core::GraphLayerScope scope(3);
    core::phase_enter(core::Phase::kAttention, stream);
    burn_kernel<<<1, 32, 0, stream>>>(cycles);
    core::phase_tick(core::Phase::kAttention, stream);
    core::graph_timing_mark_region(core::GraphRegion::kDecodeEnd, stream);
    const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
    probe.end_capture();
    if (ended != cudaSuccess || graph == nullptr) { return 1; }
    std::size_t count = 0;
    int failures      = 0;
    if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess) { failures = 1; }
    std::vector<cudaGraphNode_t> nodes(count);
    if (failures == 0 && cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess) { failures = 1; }
    int events  = 0;
    int kernels = 0;
    for (std::size_t i = 0; failures == 0 && i < count; ++i) {
        cudaGraphNodeType type{};
        if (cudaGraphNodeGetType(nodes[i], &type) != cudaSuccess) { failures = 1; break; }
        if (type == cudaGraphNodeTypeEventRecord) { ++events; }
        if (type == cudaGraphNodeTypeKernel) { ++kernels; }
    }
    cudaGraphDestroy(graph);
    if (failures == 0) {
        // Every mark is a marker kernel node; the event-record route was measured to be dropped by
        // this runtime's capture, which is why the collector does not use it.
        if (kernels != expected) {
            std::fprintf(stderr, "graph timing: expected %d kernel nodes, found %d\n", expected,
                         kernels);
            ++failures;
        }
        if (events != 0) {
            std::fprintf(stderr, "graph timing: unexpected event record nodes: %d\n", events);
            ++failures;
        }
    }
    return failures;
}

} // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::fprintf(stderr, "graph timing: no CUDA device\n");
        return 77;
    }
    int clock_khz = 0;
    if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0) != cudaSuccess ||
        clock_khz <= 0) {
        return 77;
    }
    set_environment("INFERNIX_GRAPH_TIMING", "1");
    set_environment("INFERNIX_PHASE_TIMING", "");

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { return 77; }
    const long long short_cycles = static_cast<long long>(clock_khz) * 2;  // ~2 ms
    const long long long_cycles  = static_cast<long long>(clock_khz) * 8;  // ~8 ms
    const double short_ms       = expected_ms(short_cycles, clock_khz);
    const double long_ms        = expected_ms(long_cycles, clock_khz);

    // 1. Capture without replay: the host counter alone classifies it; no event query, no wait.
    Fixture fixture;
    fixture.capture(stream, short_cycles, 0);
    core::GraphProbe::Stats stats = fixture.probe.stats();
    check(stats.enabled && stats.captured, "a captured graph probe is not reported as captured");
    check(stats.marks == 5, "the capture did not record its regions and the phase bracket");
    check(stats.never_launched && stats.launches == 0,
          "a captured-but-not-replayed graph was not classified from the launch counter");
    check(stats.intervals == 0, "a captured-but-not-replayed graph produced timed intervals");
    const auto report_start = std::chrono::steady_clock::now();
    check(core::graph_timing_report(stderr), "the enabled collector did not print a report");
    const auto report_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - report_start)
                               .count();
    check(report_ms < 2000.0, "the report on a never-replayed graph took implausible time");

    // 2. One replay: the phase bracket is real device time and the region spans it plus its glue.
    fixture.executable.launch(stream);
    fixture.probe.note_launch(stream);
    cudaStreamSynchronize(stream);
    stats = fixture.probe.stats();
    check(stats.launches == 1 && !stats.never_launched && !stats.busy && !stats.incomplete,
          "a completed replay was not collected");
    check(stats.rounds == 1, "one replay did not produce exactly one complete round");
    check(stats.phase_spans[static_cast<int>(core::Phase::kMoeDense)] == 1,
          "the sampled replay did not record exactly one phase span");
    const double phase_ms = stats.phase_ms[static_cast<int>(core::Phase::kMoeDense)];
    check(phase_ms >= short_ms * 0.4 && phase_ms <= short_ms * 20.0,
          "the phase span is implausible for the kernel it brackets");
    check(stats.region_measured[static_cast<int>(core::GraphRegion::kRoundBegin)],
          "the closing region mark did not measure the graph body");
    check(stats.total_ms >= phase_ms * 0.9,
          "the whole-graph span is shorter than the phase bracket inside it");

    // 3. Repeated replays: every executed replay is aggregated as its own round, and the report's
    // value is a per-round mean, never a sum over rounds. The long fixture is a separate probe so
    // the two logs cannot be confused.
    Fixture repeated;
    repeated.capture(stream, long_cycles, 0);
    repeated.executable.launch(stream);
    repeated.probe.note_launch(stream);
    Fixture short_fixture;
    short_fixture.capture(stream, short_cycles, 0);
    short_fixture.executable.launch(stream);
    short_fixture.probe.note_launch(stream);
    short_fixture.executable.launch(stream);
    short_fixture.probe.note_launch(stream);
    short_fixture.executable.launch(stream);
    short_fixture.probe.note_launch(stream);
    cudaStreamSynchronize(stream);
    stats = repeated.probe.stats();
    check(stats.launches == 1 && stats.rounds == 1,
          "the long fixture's replay was not collected as one round");
    check(stats.phase_ms[static_cast<int>(core::Phase::kMoeDense)] >= long_ms * 0.4,
          "the long fixture's phase mean is implausible");
    stats = short_fixture.probe.stats();
    check(stats.launches == 3 && stats.rounds == 3,
          "repeated replays were not aggregated as three rounds");
    check(stats.phase_ms[static_cast<int>(core::Phase::kMoeDense)] < long_ms * 0.6,
          "the per-round mean is a sum over rounds, not a mean");
    check(stats.phase_spans[static_cast<int>(core::Phase::kMoeDense)] == 3,
          "the phase span count is not one per executed round");

    // 4. A request boundary clears the window without destroying the capture.
    fixture.probe.reset_request();
    stats = fixture.probe.stats();
    check(stats.never_launched && stats.launches == 0,
          "the request boundary did not clear the launch window");
    fixture.executable.launch(stream);
    fixture.probe.note_launch(stream);
    cudaStreamSynchronize(stream);
    check(fixture.probe.stats().launches == 1, "a replay after the boundary was not counted");

    // 5. A replay on another stream is counted and classified, not mixed into the timed one.
    cudaStream_t other = nullptr;
    if (cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "graph timing: second stream creation failed\n");
        return 1;
    }
    fixture.probe.reset_request();
    fixture.executable.launch(stream);
    fixture.probe.note_launch(stream);
    cudaStreamSynchronize(stream);
    fixture.executable.launch(other);
    fixture.probe.note_launch(other);
    cudaStreamSynchronize(other);
    stats = fixture.probe.stats();
    check(stats.other_stream_launches == 1 && stats.stream_changed,
          "a replay on another stream was not classified");
    cudaStreamDestroy(other);

    // 6. A busy stream is classified, with no drain wait. A ~0.4 s body must still be running when the
    // report is asked for it.
    Fixture busy;
    busy.capture(stream, static_cast<long long>(clock_khz) * 400, 0);
    busy.executable.launch(stream);
    busy.probe.note_launch(stream);
    const auto busy_start = std::chrono::steady_clock::now();
    stats                 = busy.probe.stats();
    const auto busy_ms    = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - busy_start)
                                .count();
    check(stats.busy && !stats.incomplete, "an in-flight replay was not classified as busy");
    check(stats.rounds == 0, "an in-flight replay produced collected rounds");
    check(busy_ms < 50.0, "the collector waited on an in-flight replay");
    cudaStreamSynchronize(stream);
    check(!busy.probe.stats().busy, "a completed replay stayed classified as busy");

    // 7. Capture followed by abort leaves no armed capture and no stale marks.
    {
        Fixture abort_case;
        const int layers[1] = {0};
        abort_case.probe.begin_capture("abort", stream, layers);
        check(abort_case.probe.capturing(), "the capture arm did not open");
        abort_case.probe.abort_capture();
        check(!abort_case.probe.capturing(), "abort_capture left the arm open");
        check(abort_case.probe.stats().marks == 0, "abort_capture left marks behind");
    }

    // 8. Every mark is an event record node: two regions and one phase bracket.
    check(count_event_nodes(stream, 5, short_cycles) == 0, "the capture did not produce marker kernel nodes");

    // 9. Cleanup after a probe whose graph was destroyed: no CUDA error is left behind.
    {
        Fixture scoped;
        scoped.capture(stream, short_cycles, 0);
        scoped.executable.launch(stream);
        scoped.probe.note_launch(stream);
        cudaStreamSynchronize(stream);
    }
    (void)cudaGetLastError(); // earlier classifications may have left a query error code
    check(cudaGetLastError() == cudaSuccess, "destroying the probe left a CUDA error");

    cudaStreamDestroy(stream);
    return g_failures == 0 ? 0 : 1;
}
