#include "core/graph_timing.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace infernix::core {
namespace {

constexpr int kMaxSampledLayers = 32;
constexpr int kPhaseIndices     = static_cast<int>(Phase::kCount) + kGraphPhaseCount;
constexpr int kPhaseSlots       = kPhaseIndices * 2;
constexpr int kMaxSlots         = kGraphRegionCount + kMaxSampledLayers * kPhaseSlots;
constexpr int kNameCap          = 48;
constexpr std::uint32_t kLogCapacity = 32768;

// One marker record. The marker kernel appends; the host parses groups of records into per-round
// intervals. `slot` is a region index or a (sampled layer, phase, begin/end) slot.
struct Record {
    unsigned long long ns;
    int slot;
    int pad;
};
static_assert(sizeof(Record) == 16, "the marker log record layout is 16 bytes");

// One thread: read the device clock and append. Runs inside the captured graph, so it must not
// allocate, synchronize, or touch host memory.
__global__ void graph_mark_kernel(Record* log, unsigned int* count, unsigned int capacity, int slot) {
    unsigned long long now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    const unsigned int index = atomicAdd(count, 1U);
    if (index < capacity) {
        log[index].ns   = now;
        log[index].slot = slot;
        log[index].pad  = 0;
    }
}

struct Registry {
    std::mutex mutex;
    std::vector<GraphProbe*> probes;
    bool probed  = false;
    bool enabled = false;
    char scope[kNameCap] = "request";
};

Registry& registry() {
    static Registry value;
    return value;
}

std::atomic<bool>& fast_enabled() {
    static std::atomic<bool> value{false};
    return value;
}

void probe_environment_locked() {
    Registry& r      = registry();
    const char* text = std::getenv("INFERNIX_GRAPH_TIMING");
    r.enabled        = text != nullptr && *text != '\0' && std::strcmp(text, "0") != 0;
    r.probed         = true;
    fast_enabled().store(r.enabled, std::memory_order_relaxed);
}

// The capture being built on this thread. Phase marks outside it are a no-op (the eager warm calls
// of a body run before the capture opens).
thread_local void* t_active = nullptr;
thread_local int t_layer    = -1;

int layer_slot(const std::vector<int>& sampled, int layer) {
    for (std::size_t i = 0; i < sampled.size(); ++i) {
        if (sampled[i] == layer) { return static_cast<int>(i); }
    }
    return -1;
}

int phase_slot(int sample, int phase, bool begin) {
    return kGraphRegionCount + sample * kPhaseSlots + phase * 2 + (begin ? 0 : 1);
}

// Decode a slot for the report: -1 when it is a region, else the phase index and whether it is a
// begin mark (1) or an end mark (0).
int slot_phase(int slot, int* begin) {
    if (slot < kGraphRegionCount) { return -1; }
    const int rest = slot - kGraphRegionCount;
    *begin         = (rest % 2) == 0 ? 1 : 0;
    return (rest % kPhaseSlots) / 2;
}

// 0-based index of the sampled layer in the probe's list.
int slot_layer(int slot) {
    if (slot < kGraphRegionCount) { return -1; }
    return (slot - kGraphRegionCount) / kPhaseSlots;
}

} // namespace

namespace detail {

struct GraphProbeImpl {
    bool probed    = false;
    bool enabled   = false;
    bool capturing = false;
    bool captured  = false;
    bool mark_failed = false;
    char name[kNameCap] = "";
    cudaStream_t captured_on = nullptr;
    cudaStream_t timed_on    = nullptr;
    Record* log              = nullptr;
    unsigned int* count      = nullptr;
    std::uint32_t capacity   = 0;
    std::vector<int> order;
    std::vector<int> sampled;
    int layer_count = 0;
    std::uint64_t launches = 0, other_stream_launches = 0, marks = 0, mark_failures = 0,
                  unmapped_marks = 0;

    ~GraphProbeImpl() { release(); }

    void release() noexcept {
        if (log != nullptr) {
            (void)cudaFree(log);
            log = nullptr;
        }
        if (count != nullptr) {
            (void)cudaFree(count);
            count = nullptr;
        }
        capacity = 0;
        order.clear();
    }

    void clear_marks() {
        order.clear();
        marks = mark_failures = unmapped_marks = 0;
        mark_failed = false;
    }

    bool ensure_buffer(cudaStream_t stream) {
        if (log != nullptr && count != nullptr) { return true; }
        if (cudaMalloc(reinterpret_cast<void**>(&log),
                       static_cast<std::size_t>(kLogCapacity) * sizeof(Record)) != cudaSuccess) {
            log = nullptr;
            return false;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&count), sizeof(unsigned int)) != cudaSuccess) {
            (void)cudaFree(log);
            log = nullptr;
            return false;
        }
        capacity = kLogCapacity;
        // Both buffers start empty; the request boundary and a recapture zero them again.
        (void)cudaMemsetAsync(log, 0, static_cast<std::size_t>(capacity) * sizeof(Record), stream);
        (void)cudaMemsetAsync(count, 0, sizeof(unsigned int), stream);
        return true;
    }

    void zero_log() {
        if (log == nullptr || count == nullptr) { return; }
        (void)cudaMemsetAsync(log, 0, static_cast<std::size_t>(capacity) * sizeof(Record),
                              captured_on);
        (void)cudaMemsetAsync(count, 0, sizeof(unsigned int), captured_on);
    }

    void register_self(GraphProbe* self) {
        Registry& r = registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        for (GraphProbe* probe : r.probes) {
            if (probe == self) { return; }
        }
        r.probes.push_back(self);
    }

    void unregister_self(GraphProbe* self) noexcept {
        Registry& r = registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        for (auto it = r.probes.begin(); it != r.probes.end(); ++it) {
            if (*it == self) {
                r.probes.erase(it);
                return;
            }
        }
    }

    void mark(int slot, cudaStream_t stream) {
        if (!capturing || slot < 0 || slot >= kMaxSlots) { return; }
        if (log == nullptr || count == nullptr) {
            ++mark_failures;
            mark_failed = true;
            return;
        }
        graph_mark_kernel<<<1, 1, 0, stream != nullptr ? stream : captured_on>>>(log, count,
                                                                              capacity, slot);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            ++mark_failures;
            mark_failed = true;
            return;
        }
        order.push_back(slot);
        ++marks;
    }
};

} // namespace detail

using detail::GraphProbeImpl;

GraphProbe::GraphProbe() : impl_(std::make_unique<GraphProbeImpl>()) {}

GraphProbe::~GraphProbe() {
    if (t_active == impl_.get()) { t_active = nullptr; }
    impl_->unregister_self(this);
}

const char* GraphProbe::name() const noexcept { return impl_->name; }

bool GraphProbe::capturing() const noexcept { return impl_->capturing; }

void GraphProbe::begin_capture(const char* name, void* stream, std::span<const int> sampled_layers,
                               int layer_count) {
    if (!impl_->probed) {
        Registry& r = registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        if (!r.probed) { probe_environment_locked(); }
        impl_->enabled = r.enabled;
        impl_->probed  = true;
    }
    impl_->sampled.assign(sampled_layers.begin(), sampled_layers.end());
    if (impl_->sampled.size() > kMaxSampledLayers) { impl_->sampled.resize(kMaxSampledLayers); }
    impl_->layer_count = layer_count;
    impl_->captured_on           = reinterpret_cast<cudaStream_t>(stream);
    impl_->timed_on              = nullptr;
    impl_->launches              = 0;
    impl_->other_stream_launches = 0;
    impl_->clear_marks();
    if (!impl_->enabled) {
        impl_->capturing = false;
        impl_->captured  = false;
        return;
    }
    impl_->register_self(this);
    std::snprintf(impl_->name, sizeof(impl_->name), "%s", name != nullptr ? name : "graph");
    if (!impl_->ensure_buffer(impl_->captured_on)) { impl_->mark_failed = true; }
    impl_->capturing = true;
    impl_->captured  = false;
    t_active         = impl_.get();
}

void GraphProbe::end_capture() {
    impl_->capturing = false;
    impl_->captured  = true;
    if (t_active == impl_.get()) { t_active = nullptr; }
}

void GraphProbe::abort_capture() {
    impl_->capturing = false;
    impl_->captured  = false;
    impl_->clear_marks();
    if (t_active == impl_.get()) { t_active = nullptr; }
}

void GraphProbe::note_launch(void* stream) {
    if (!impl_->enabled || !impl_->captured) { return; }
    if (impl_->timed_on == nullptr) {
        impl_->timed_on = reinterpret_cast<cudaStream_t>(stream);
        ++impl_->launches;
        return;
    }
    if (impl_->timed_on != reinterpret_cast<cudaStream_t>(stream)) {
        ++impl_->other_stream_launches;
        return;
    }
    ++impl_->launches;
}

void GraphProbe::reset_request() {
    impl_->launches              = 0;
    impl_->other_stream_launches = 0;
    impl_->timed_on              = nullptr;
    impl_->zero_log();
}

GraphProbe::Stats GraphProbe::stats() const {
    Stats s;
    const GraphProbeImpl& p = *impl_;
    s.enabled               = p.enabled;
    s.capturing             = p.capturing;
    s.captured              = p.captured;
    s.launches              = p.launches;
    s.other_stream_launches = p.other_stream_launches;
    s.marks                 = p.marks;
    s.mark_failures         = p.mark_failures;
    s.unmapped_marks        = p.unmapped_marks;
    s.mark_failed           = p.mark_failed;
    s.sampled_layers        = static_cast<int>(p.sampled.size());
    s.layer_count           = p.layer_count;
    s.stream_changed        = p.other_stream_launches != 0;
    if (!p.enabled || !p.captured) { return s; }
    if (p.launches == 0) {
        s.never_launched = true;
        return s;
    }
    if (p.timed_on == nullptr || p.order.size() < 2 || p.log == nullptr || p.count == nullptr) {
        return s;
    }
    // Bounded collection: only a quiescent stream is read. Nothing below waits on graph execution.
    if (cudaStreamQuery(p.timed_on) != cudaSuccess) {
        s.busy = true;
        return s;
    }
    unsigned int total_records = 0;
    if (cudaMemcpy(&total_records, p.count, sizeof(total_records), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        s.incomplete = true;
        return s;
    }
    const std::uint32_t available = total_records < p.capacity ? total_records : p.capacity;
    if (total_records > p.capacity) { s.dropped_records += total_records - p.capacity; }
    std::vector<Record> records(available);
    if (available != 0 &&
        cudaMemcpy(records.data(), p.log, static_cast<std::size_t>(available) * sizeof(Record),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        s.incomplete = true;
        return s;
    }
    // Groups start at the graph's first region mark (the first call in the captured body). A group
    // without the graph's final mark is a truncated tail and contributes nothing.
    const int epoch = p.order.front();
    const int final_mark = p.order.back();
    std::size_t begin = 0;
    while (begin < records.size() && records[begin].slot != epoch) { ++begin; }
    double total_sum = 0.0, glue_sum = 0.0, leaf_sum = 0.0;
    double region_sum[kGraphRegionCount] = {};
    std::uint64_t region_count[kGraphRegionCount] = {};
    double phase_sum[static_cast<int>(Phase::kCount)] = {};
    std::uint64_t phase_count[static_cast<int>(Phase::kCount)] = {};
    double phase_peak[static_cast<int>(Phase::kCount)] = {};
    double custom_sum[kGraphPhaseCount] = {};
    std::uint64_t custom_count[kGraphPhaseCount] = {};
    double custom_peak[kGraphPhaseCount] = {};
    std::uint64_t rounds = 0;
    std::size_t cursor = begin;
    while (cursor < records.size()) {
        std::size_t next = cursor + 1;
        while (next < records.size() && records[next].slot != epoch) { ++next; }
        const std::size_t count = next - cursor;
        bool complete = false;
        for (std::size_t i = cursor; i < next; ++i) {
            if (records[i].slot == final_mark) { complete = true; break; }
        }
        if (!complete) {
            s.dropped_records += count;
            break;
        }
        // This group's mark positions and intervals.
        int position[kMaxSlots];
        for (int i = 0; i < kMaxSlots; ++i) { position[i] = -1; }
        for (std::size_t i = cursor; i < next; ++i) { position[records[i].slot] = static_cast<int>(i); }
        const double group_total = records[next - 1].ns > records[cursor].ns
                                       ? static_cast<double>(records[next - 1].ns - records[cursor].ns) * 1e-6
                                       : 0.0;
        total_sum += group_total;
        // Every phase pair whose begin and end marks both executed. The coarse eager phase (for
        // example moe_dense) contains the graph sub-phases, so the pair is found by slot, not by
        // adjacency.
        struct Span {
            int index;
            double ms;
            int begin_pos;
            int end_pos;
        };
        std::vector<Span> spans;
        for (int sample = 0; sample < static_cast<int>(p.sampled.size()); ++sample) {
            for (int index = 0; index < kPhaseIndices; ++index) {
                const int begin_slot = phase_slot(sample, index, true);
                const int end_slot   = begin_slot + 1;
                if (position[begin_slot] < 0 || position[end_slot] < 0) { continue; }
                const auto a = static_cast<std::size_t>(position[begin_slot]);
                const auto b = static_cast<std::size_t>(position[end_slot]);
                if (b <= a) { continue; }
                const double ms = records[b].ns > records[a].ns
                                      ? static_cast<double>(records[b].ns - records[a].ns) * 1e-6
                                      : 0.0;
                spans.push_back(Span{index, ms, position[begin_slot], position[end_slot]});
                if (index < static_cast<int>(Phase::kCount)) {
                    phase_sum[index] += ms;
                    ++phase_count[index];
                    if (ms > phase_peak[index]) { phase_peak[index] = ms; }
                } else {
                    const int custom = index - static_cast<int>(Phase::kCount);
                    if (custom >= 0 && custom < kGraphPhaseCount) {
                        custom_sum[custom] += ms;
                        ++custom_count[custom];
                        if (ms > custom_peak[custom]) { custom_peak[custom] = ms; }
                    }
                }
            }
        }
        auto is_leaf = [&](const Span& candidate) {
            for (const Span& other : spans) {
                if (&other == &candidate) { continue; }
                if (other.begin_pos > candidate.begin_pos && other.end_pos < candidate.end_pos) {
                    return false;
                }
            }
            return true;
        };
        for (int r = 0; r + 1 < kGraphRegionCount; ++r) {
            if (position[r] < 0 || position[r + 1] < 0) { continue; }
            const auto a = static_cast<std::size_t>(position[r]);
            const auto b = static_cast<std::size_t>(position[r + 1]);
            const double ms = records[b].ns > records[a].ns
                                  ? static_cast<double>(records[b].ns - records[a].ns) * 1e-6
                                  : 0.0;
            region_sum[r] += ms;
            ++region_count[r];
            double leaves = 0.0;
            for (const Span& span : spans) {
                if (!is_leaf(span)) { continue; }
                if (span.begin_pos > position[r] && span.end_pos <= position[r + 1]) { leaves += span.ms; }
            }
            leaf_sum += leaves;
            if (leaves > 0.0) { glue_sum += ms > leaves ? ms - leaves : 0.0; }
        }
        ++rounds;
        cursor = next;
    }
    s.rounds = rounds;
    if (rounds == 0) { return s; }
    const double divisor = static_cast<double>(rounds);
    s.total_ms           = total_sum / divisor;
    s.glue_ms            = glue_sum / divisor;
    s.leaf_ms            = leaf_sum / divisor;
    for (int r = 0; r + 1 < kGraphRegionCount; ++r) {
        if (region_count[r] == 0) { continue; }
        s.region_measured[r] = true;
        s.region_ms[r]       = region_sum[r] / static_cast<double>(region_count[r]);
    }
    for (int i = 0; i < static_cast<int>(Phase::kCount); ++i) {
        if (phase_count[i] == 0) { continue; }
        s.phase_ms[i]     = phase_sum[i] / divisor;
        s.phase_spans[i]  = phase_count[i];
        s.phase_max_ms[i] = phase_peak[i];
    }
    for (int i = 0; i < kGraphPhaseCount; ++i) {
        if (custom_count[i] == 0) { continue; }
        s.custom_ms[i]     = custom_sum[i] / divisor;
        s.custom_spans[i]  = custom_count[i];
        s.custom_max_ms[i] = custom_peak[i];
    }
    s.intervals = s.marks * rounds;
    return s;
}

bool graph_timing_enabled() {
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.probed) { probe_environment_locked(); }
    return r.enabled;
}

void graph_timing_begin_request(const char* scope) {
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.probed) { probe_environment_locked(); }
    std::snprintf(r.scope, sizeof(r.scope), "%s", scope != nullptr ? scope : "request");
    for (GraphProbe* probe : r.probes) { probe->reset_request(); }
}

void graph_timing_mark_phase(Phase phase, bool begin, void* stream) {
    auto* impl = static_cast<GraphProbeImpl*>(t_active);
    if (impl == nullptr || !impl->enabled || !impl->capturing) { return; }
    const int layer = t_layer;
    if (layer < 0) { return; }
    const int sample = layer_slot(impl->sampled, layer);
    if (sample < 0) {
        ++impl->unmapped_marks;
        return;
    }
    const int phase_index = static_cast<int>(phase);
    if (phase_index < 0 || phase_index >= static_cast<int>(Phase::kCount)) { return; }
    impl->mark(phase_slot(sample, phase_index, begin), reinterpret_cast<cudaStream_t>(stream));
}

void graph_timing_mark_custom(GraphPhase phase, bool begin, void* stream) {
    auto* impl = static_cast<GraphProbeImpl*>(t_active);
    if (impl == nullptr || !impl->enabled || !impl->capturing) { return; }
    const int layer = t_layer;
    if (layer < 0) { return; }
    const int sample = layer_slot(impl->sampled, layer);
    if (sample < 0) {
        ++impl->unmapped_marks;
        return;
    }
    const int index = static_cast<int>(Phase::kCount) + static_cast<int>(phase);
    if (phase < GraphPhase::kCount && index < kPhaseIndices) {
        impl->mark(phase_slot(sample, index, begin), reinterpret_cast<cudaStream_t>(stream));
    }
}

void graph_timing_mark_region(GraphRegion region, void* stream) {
    auto* impl = static_cast<GraphProbeImpl*>(t_active);
    if (impl == nullptr || !impl->enabled || !impl->capturing) { return; }
    const int index = static_cast<int>(region);
    if (index < 0 || index >= kGraphRegionCount) { return; }
    impl->mark(index, reinterpret_cast<cudaStream_t>(stream));
}

bool graph_timing_report(std::FILE* out) {
    if (out == nullptr) { return false; }
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.probed) { probe_environment_locked(); }
    if (!r.enabled) { return false; }
    std::fprintf(out,
                 "[graph timing] dev device-clock kernel nodes inside executed graphs; per-round means\n"
                 "               over the executed replays of this request; never synchronized\n");
    std::fprintf(out, "  request scope \"%s\", %zu registered graph probes\n", r.scope,
                 r.probes.size());
    for (GraphProbe* probe : r.probes) {
        const GraphProbe::Stats s = probe->stats();
        if (!s.captured) { continue; }
        const char* status = "ok";
        if (s.mark_failed) { status = "marker creation/launch failed"; }
        else if (s.never_launched) { status = "captured, never launched in this request"; }
        else if (s.stream_changed) { status = "launched on another stream"; }
        else if (s.busy) { status = "busy at report (not sampled)"; }
        else if (s.incomplete) { status = "log unreadable (not sampled)"; }
        else if (s.rounds == 0) { status = "no complete round in the log"; }
        std::fprintf(out,
                     "  graph \"%s\" launches %llu rounds %llu dropped %llu marks %llu status: %s\n",
                     probe->name(), static_cast<unsigned long long>(s.launches),
                     static_cast<unsigned long long>(s.rounds),
                     static_cast<unsigned long long>(s.dropped_records),
                     static_cast<unsigned long long>(s.marks), status);
        if (s.busy || s.incomplete || s.never_launched || s.mark_failed || s.stream_changed ||
            s.rounds == 0 || s.total_ms <= 0.0) {
            continue;
        }
        double regions = 0.0;
        for (int i = 0; i + 1 < kGraphRegionCount; ++i) {
            if (!s.region_measured[i]) { continue; }
            regions += s.region_ms[i];
            std::fprintf(out, "    region %-22s -> %-22s %9.3f ms/round\n",
                         graph_region_name(static_cast<GraphRegion>(i)),
                         graph_region_name(static_cast<GraphRegion>(i + 1)), s.region_ms[i]);
        }
        for (int i = 0; i < static_cast<int>(Phase::kCount); ++i) {
            if (s.phase_spans[i] == 0) { continue; }
            const double per_layer = s.sampled_layers != 0
                                         ? s.phase_ms[i] / static_cast<double>(s.sampled_layers)
                                         : 0.0;
            const double estimate = s.layer_count != 0 ? per_layer * static_cast<double>(s.layer_count) : 0.0;
            std::fprintf(out,
                         "    phase  %-20s spans %5llu  per-layer %8.3f  est/round %8.3f  max %8.3f ms\n",
                         phase_name(static_cast<Phase>(i)),
                         static_cast<unsigned long long>(s.phase_spans[i]), per_layer, estimate,
                         s.phase_max_ms[i]);
        }
        for (int i = 0; i < kGraphPhaseCount; ++i) {
            if (s.custom_spans[i] == 0) { continue; }
            const double per_layer = s.sampled_layers != 0
                                         ? s.custom_ms[i] / static_cast<double>(s.sampled_layers)
                                         : 0.0;
            const double estimate = s.layer_count != 0 ? per_layer * static_cast<double>(s.layer_count) : 0.0;
            std::fprintf(out,
                         "    sub    %-20s spans %5llu  per-layer %8.3f  est/round %8.3f  max %8.3f ms\n",
                         graph_phase_name(static_cast<GraphPhase>(i)),
                         static_cast<unsigned long long>(s.custom_spans[i]), per_layer, estimate,
                         s.custom_max_ms[i]);
        }
        std::fprintf(out, "    glue inside regions (not bracketed) %9.3f ms/round\n", s.glue_ms);
        std::fprintf(out,
                     "    measured span %9.3f ms/round (regions %.3f, leaf phase brackets %.3f, "
                     "glue %.3f)\n",
                     s.total_ms, regions, s.leaf_ms, s.glue_ms);
        std::fprintf(out,
                     "    note: %d layer(s) sampled; phase means are per round over those layers, not\n"
                     "          a sum over rounds. Marker kernel nodes are overhead.\n",
                     s.sampled_layers);
    }
    return true;
}

const char* graph_region_name(GraphRegion region) {
    switch (region) {
    case GraphRegion::kRoundBegin: return "round_begin";
    case GraphRegion::kRoundDrafts: return "round_drafts";
    case GraphRegion::kRoundVerify: return "round_verify";
    case GraphRegion::kRoundHead: return "round_head";
    case GraphRegion::kRoundEnd: return "round_end";
    case GraphRegion::kDecodeBegin: return "decode_begin";
    case GraphRegion::kDecodeLayers: return "decode_layers";
    case GraphRegion::kDecodeHead: return "decode_head";
    case GraphRegion::kDecodeEnd: return "decode_end";
    case GraphRegion::kPrefillBegin: return "prefill_begin";
    case GraphRegion::kPrefillLayers: return "prefill_layers";
    default: return "?";
    }
}

const char* graph_phase_name(GraphPhase phase) {
    switch (phase) {
    case GraphPhase::kRouter: return "moe_router_proj";
    case GraphPhase::kRouterSelect: return "moe_router_select";
    case GraphPhase::kDensePreNorm: return "dense_pre_norm";
    case GraphPhase::kDenseGateUp: return "dense_gate_up";
    case GraphPhase::kDenseActivation: return "dense_activation";
    case GraphPhase::kDenseDown: return "dense_down";
    case GraphPhase::kDensePostNorm: return "dense_post_norm";
    case GraphPhase::kExpertInputNorm: return "expert_input_norm";
    case GraphPhase::kExpertGateUp: return "expert_gate_up";
    case GraphPhase::kExpertMiddleEncode: return "expert_mid_encode";
    case GraphPhase::kExpertDown: return "expert_down";
    case GraphPhase::kExpertCombine: return "expert_combine";
    case GraphPhase::kExpertActivationQuantize: return "expert_act_quantize";
    case GraphPhase::kExpertRoute: return "expert_route_prefix";
    case GraphPhase::kAttnProjection: return "attn_qkv_proj";
    case GraphPhase::kAttnPrep: return "attn_kv_prep";
    case GraphPhase::kAttnGlobal: return "attn_global_d512";
    case GraphPhase::kAttnSliding: return "attn_slide_d256";
    case GraphPhase::kDraftQkv: return "assist_qkv_proj";
    case GraphPhase::kDraftAttention: return "assist_attention";
    case GraphPhase::kAttnD512Split: return "attn_d512_split";
    case GraphPhase::kAttnD512Combine: return "attn_d512_combine";
    case GraphPhase::kAttnSimtSplit: return "attn_simt_split";
    case GraphPhase::kAttnSimtCombine: return "attn_simt_combine";
    default: return "?";
    }
}

GraphLayerScope::GraphLayerScope(int layer) noexcept : previous_(t_layer) {
    if (fast_enabled().load(std::memory_order_relaxed)) { t_layer = layer; }
}

GraphLayerScope::~GraphLayerScope() noexcept { t_layer = previous_; }

} // namespace infernix::core
