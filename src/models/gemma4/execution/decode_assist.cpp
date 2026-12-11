#include "models/gemma4/execution/gpu_moe_block.h"

#include "core/cpu_topology.h"
#include "core/device.h"
#include "models/gemma4/execution/gpu_expert.h"
#include "models/gemma4/execution/host_expert.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace infernix::models::gemma4::gpu {
namespace gpuops = ops::gemma4_moe;
namespace {

constexpr std::uint32_t kDefaultStageSlots = 16;
constexpr std::uint32_t kMaxWorkerThreads  = 16;
constexpr std::uint32_t kMaxPendingTimings = 128;
constexpr std::size_t   kProbeRecords      = 8;

[[nodiscard]] long long micros(std::chrono::steady_clock::duration span) noexcept {
    return std::chrono::duration_cast<std::chrono::microseconds>(span).count();
}

[[nodiscard]] std::uint32_t default_threads() noexcept {
    std::uint32_t physical = 0;
    const auto cores = physical_cores();
    if (!cores.empty()) {
        physical = static_cast<std::uint32_t>(cores.size());
    } else if (const auto logical = process_logical_cpus(); logical != 0) {
        physical = std::max(1U, logical / 2U);
    }
    if (physical == 0) { physical = 4; }
    const std::uint32_t workers = physical > 1 ? physical - 1 : 1;
    return std::min(workers, kMaxWorkerThreads);
}

} // namespace

struct DecodeMissAssist::Impl {
    struct Task {
        std::int32_t column = 0;
        std::int32_t slot   = 0;
        std::uint32_t id    = 0;
    };
    struct Counted {
        std::uint32_t id    = 0;
        std::uint32_t pairs = 0;
    };
    struct Job {
        const Task* tasks = nullptr;
        std::int32_t count = 0;
        const std::uint16_t* input = nullptr;
        std::uint16_t* outputs = nullptr;
        std::uint64_t hidden = 0;
        std::int32_t slots = 0;
        const artifact::Gemma4ExpertBinding* const* bindings = nullptr;
        std::uint32_t layer = 0;
        ops::gemma4_moe::GateFunction gate = ops::gemma4_moe::GateFunction::kGegluTanh;
    };
    struct Timing {
        cudaEvent_t begin = nullptr, end = nullptr;
        std::uint64_t bytes = 0;
        bool used = false;
    };

    Config config;
    Stats stats;
    std::uint32_t stage_slots = 0;
    std::uint32_t workers = 0;
    std::uint32_t effective_threads = 1;
    double cpu_task_us = 0.0;
    double dma_bps = 0.0;

    DeviceBuffer staging;
    DeviceBuffer slot_device;
    std::vector<std::int32_t> slot_host;   // [layers][experts]
    std::vector<std::vector<std::uint32_t>> last_ids; // per layer, ids set by the previous call
    std::vector<std::uint8_t> slot_scratch; // host image of one layer's table

    // One host workspace per (layer, worker): a per-layer format mix changes each layer's geometry,
    // so a worker cannot reuse layer 0's buffers for another layer's experts.
    std::vector<std::vector<std::unique_ptr<host::Workspace>>> workspaces; // [layer][worker]
    std::vector<std::unique_ptr<host::Workspace>> main_workspaces;        // [layer]
    std::vector<std::int32_t> last_column; // per worker; main uses index workers
    std::uint64_t max_stride = 0;

    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable done;
    std::uint64_t generation = 0;
    bool stop = false;
    std::uint32_t active = 0;
    const Job* job = nullptr;
    std::vector<Task> cpu_tasks;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> slices; // [worker] half-open task range
    std::vector<long long> busy_us; // per worker

    std::vector<Timing> timings;
    std::uint32_t next_timing = 0;

    explicit Impl(Config cfg) : config(std::move(cfg)) {
        if (config.layers == 0 || config.experts == 0 || config.record_stride == 0) {
            throw std::invalid_argument("gemma4 decode assist: a zero layer, expert or record-stride axis");
        }
        if (config.record_strides.empty()) {
            config.record_strides.assign(config.layers, config.record_stride);
        }
        if (config.record_strides.size() != config.layers ||
            std::any_of(config.record_strides.begin(), config.record_strides.end(),
                        [&](std::uint64_t stride) {
                            return stride == 0 || stride > config.record_stride;
                        })) {
            throw std::invalid_argument(
                "gemma4 decode assist: the record-stride table does not name one valid pitch per layer");
        }
        max_stride = *std::max_element(config.record_strides.begin(), config.record_strides.end());
        if (config.bindings.size() != static_cast<std::size_t>(config.layers) * config.experts ||
            config.artifact_banks.size() != config.layers) {
            throw std::invalid_argument("gemma4 decode assist: the bindings or banks do not cover every layer");
        }
        for (const auto* binding : config.bindings) {
            if (binding == nullptr) {
                throw std::invalid_argument("gemma4 decode assist: an expert has no binding");
            }
        }
        stage_slots = config.stage_slots != 0 ? config.stage_slots : kDefaultStageSlots;
        stage_slots = std::min(stage_slots, config.experts);
        staging = DeviceBuffer(static_cast<std::size_t>(stage_slots) * max_stride);
        slot_device = DeviceBuffer(static_cast<std::size_t>(config.layers) * config.experts * sizeof(std::int32_t));
        slot_host.assign(static_cast<std::size_t>(config.layers) * config.experts, -1);
        last_ids.assign(config.layers, {});
        CUDA_CHECK(cudaMemset(slot_device.p, 0xFF,
                              static_cast<std::size_t>(config.layers) * config.experts * sizeof(std::int32_t)));

        workers = config.threads != 0 ? std::min(config.threads, kMaxWorkerThreads) : default_threads();
        workers = std::max(1U, std::min(workers, config.experts));
        effective_threads = workers + 1; // the calling (engine) thread takes a share too
        stats.threads = effective_threads;

        // One prepared host workspace per (layer, worker) plus the caller's, each on its layer's
        // geometry.
        workspaces.resize(config.layers);
        main_workspaces.resize(config.layers);
        for (std::uint32_t layer = 0; layer < config.layers; ++layer) {
            const auto* binding =
                config.bindings[static_cast<std::size_t>(layer) * config.experts];
            workspaces[layer].reserve(workers);
            for (std::uint32_t i = 0; i < workers; ++i) {
                auto space = std::make_unique<host::Workspace>();
                space->prepare(*binding);
                workspaces[layer].push_back(std::move(space));
            }
            main_workspaces[layer] = std::make_unique<host::Workspace>();
            main_workspaces[layer]->prepare(*binding);
        }
        last_column.assign(workers + 1, -1);

        calibrate_cpu();
        probe_link();

        timings.resize(kMaxPendingTimings);
        for (auto& timing : timings) {
            CUDA_CHECK(cudaEventCreate(&timing.begin));
            CUDA_CHECK(cudaEventCreate(&timing.end));
        }

        threads.reserve(workers);
        for (std::uint32_t index = 0; index < workers; ++index) {
            threads.emplace_back([this, index] { worker_loop(index); });
        }
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
            ++generation;
        }
        wake.notify_all();
        for (auto& thread : threads) {
            if (thread.joinable()) { thread.join(); }
        }
        for (auto& timing : timings) {
            if (timing.begin != nullptr) { (void)cudaEventDestroy(timing.begin); }
            if (timing.end != nullptr) { (void)cudaEventDestroy(timing.end); }
        }
    }

    [[nodiscard]] const std::uint8_t* source(std::uint32_t layer, std::uint32_t expert) const noexcept {
        if (config.pinned_bank != nullptr) {
            if (const auto* pinned = config.pinned_bank->pinned_record(layer, expert); pinned != nullptr) {
                return pinned;
            }
        }
        if (layer < config.artifact_banks.size() && config.artifact_banks[layer] != nullptr) {
            return config.artifact_banks[layer] +
                   static_cast<std::size_t>(expert) * config.record_strides[layer];
        }
        return nullptr;
    }

    void calibrate_cpu() {
        // Four experts on one thread, over the same record bytes the misses use. The service time is
        // what the split rule scales by the team size; one measurement at startup, then EWMA per call.
        std::vector<std::uint16_t> x(static_cast<std::size_t>(main_workspaces[0]->hidden()), 0);
        std::vector<std::uint16_t> y(x.size(), 0);
        std::uint32_t sample = 0;
        while (sample < config.experts && source(0, sample) == nullptr) { ++sample; }
        if (sample == config.experts) { cpu_task_us = 800.0; return; }
        host::encode_activation(std::span<const std::uint16_t>(x), *main_workspaces[0]);
        const auto begin = std::chrono::steady_clock::now();
        for (std::uint32_t i = 0; i < 4; ++i) {
            host::expert_forward_encoded(*config.bindings[sample], ops::gemma4_moe::GateFunction::kGegluTanh,
                                         std::span<std::uint16_t>(y), *main_workspaces[0]);
        }
        const auto span = std::chrono::steady_clock::now() - begin;
        cpu_task_us = std::max(1.0, static_cast<double>(micros(span)) / 4.0);
    }

    void probe_link() {
        if (config.dma_bytes_per_second > 0.0) {
            dma_bps = config.dma_bytes_per_second;
        } else {
            cudaStream_t stream = nullptr;
            std::uint32_t found = 0;
            std::vector<std::uint32_t> picks;
            for (std::uint32_t expert = 0; expert < config.experts && picks.size() < kProbeRecords; ++expert) {
                if (source(0, expert) != nullptr) { picks.push_back(expert); }
            }
            if (!picks.empty()) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
                cudaEvent_t begin = nullptr, end = nullptr;
                CUDA_CHECK(cudaEventCreate(&begin));
                CUDA_CHECK(cudaEventCreate(&end));
                CUDA_CHECK(cudaEventRecord(begin, stream));
                for (std::size_t i = 0; i < picks.size() && i < stage_slots; ++i) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::uint8_t*>(staging.p) + i * config.record_strides[0],
                        source(0, picks[i]), static_cast<std::size_t>(config.record_strides[0]),
                        cudaMemcpyHostToDevice, stream));
                    ++found;
                }
                CUDA_CHECK(cudaEventRecord(end, stream));
                CUDA_CHECK(cudaEventSynchronize(end));
                float ms = 0.0F;
                if (found != 0 && cudaEventElapsedTime(&ms, begin, end) == cudaSuccess && ms > 0.0F) {
                    dma_bps = static_cast<double>(found) * static_cast<double>(config.record_strides[0]) /
                              (static_cast<double>(ms) * 1e-3);
                }
                (void)cudaEventDestroy(begin);
                (void)cudaEventDestroy(end);
                (void)cudaStreamDestroy(stream);
            }
            if (!(dma_bps > 0.0)) { dma_bps = 28.0e9; }
        }
        stats.dma_bytes_per_second = dma_bps;
    }

    void worker_loop(std::uint32_t index) {
        if (const auto cores = physical_cores(); cores.size() > 1) {
            const std::uint32_t pick = 1 + index % static_cast<std::uint32_t>(cores.size() - 1);
            (void)set_current_thread_cpus(cores[pick].cpus);
        }
        std::uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            wake.wait(lock, [&] { return stop || generation != seen; });
            if (stop) { return; }
            seen = generation;
            const Job* current = job;
            const auto [first, last] = slices[index];
            lock.unlock();
            run_slice(*current, index, first, last);
            lock.lock();
            if (--active == 0) { done.notify_one(); }
        }
    }

    void run_slice(const Job& current, std::uint32_t worker, std::uint32_t first, std::uint32_t last) {
        const auto& layer_spaces = workspaces[current.layer];
        host::Workspace& space = worker < layer_spaces.size() ? *layer_spaces[worker]
                                                              : *main_workspaces[current.layer];
        std::int32_t& column_state = last_column[worker];
        long long busy = 0;
        for (std::uint32_t index = first; index < last; ++index) {
            const Task& task = current.tasks[index];
            const auto begin = std::chrono::steady_clock::now();
            if (task.column != column_state) {
                host::encode_activation(
                    std::span<const std::uint16_t>(
                        current.input + static_cast<std::size_t>(task.column) * current.hidden,
                        static_cast<std::size_t>(current.hidden)),
                    space);
                column_state = task.column;
            }
            const std::size_t pair = static_cast<std::size_t>(task.column) * current.slots +
                                     static_cast<std::size_t>(task.slot);
            host::expert_forward_encoded(
                *current.bindings[task.id], current.gate,
                std::span<std::uint16_t>(
                    current.outputs + pair * current.hidden, static_cast<std::size_t>(current.hidden)),
                space);
            busy += micros(std::chrono::steady_clock::now() - begin);
        }
        busy_us[worker] += busy;
    }

    void finish_round_impl() {
        for (auto& timing : timings) {
            if (!timing.used) { continue; }
            timing.used = false;
            float ms = 0.0F;
            if (timing.bytes != 0 && cudaEventElapsedTime(&ms, timing.begin, timing.end) == cudaSuccess &&
                ms > 0.0F) {
                stats.copy_us += static_cast<std::uint64_t>(static_cast<double>(ms) * 1000.0);
                const double rate = static_cast<double>(timing.bytes) / (static_cast<double>(ms) * 1e-3);
                if (rate > 0.0) { dma_bps = 0.75 * dma_bps + 0.25 * rate; }
            }
        }
        (void)cudaGetLastError(); // the queries above are diagnostic; never leave an error behind
        stats.dma_bytes_per_second = dma_bps;
        stats.cpu_task_us = cpu_task_us;
    }

    void execute_impl(const Call& call) {
        if (call.geometry == nullptr || call.layer >= config.layers ||
            call.geometry->experts != config.experts ||
            call.geometry->record_stride != config.record_strides[call.layer]) {
            throw std::invalid_argument("gemma4 decode assist: the call disagrees with the prepared geometry");
        }
        const std::uint64_t layer_stride = config.record_strides[call.layer];
        if (call.columns <= 0 || call.slots <= 0 || call.hidden != call.geometry->hidden ||
            call.input_host == nullptr || call.outputs_host == nullptr || call.ids_host == nullptr ||
            call.errors_host == nullptr || call.host_frame_table == nullptr || call.input_device == nullptr ||
            call.ids_device == nullptr || call.errors_device == nullptr || call.frame_table_device == nullptr ||
            call.frame_base == nullptr || call.outputs_device == nullptr || call.scratch == nullptr ||
            call.stream == nullptr || call.frame_pitch != layer_stride) {
            throw std::invalid_argument("gemma4 decode assist: an incomplete call");
        }

        // Count the host misses by expert id: pairs decide the CPU cost, uniqueness the copies.
        std::vector<Counted> counted;
        counted.reserve(static_cast<std::size_t>(call.columns) * static_cast<std::size_t>(call.slots));
        std::uint64_t resident_pairs = 0;
        for (std::int32_t column = 0; column < call.columns; ++column) {
            if (call.errors_host[column] != 0) { continue; }
            for (std::int32_t slot = 0; slot < call.slots; ++slot) {
                const std::size_t pair = static_cast<std::size_t>(column) * call.slots + slot;
                const std::uint32_t id = call.ids_host[pair];
                if (id >= config.experts) { continue; }
                if (call.host_frame_table[id] >= 0) { ++resident_pairs; continue; }
                auto found = std::find_if(counted.begin(), counted.end(),
                                          [id](const Counted& entry) { return entry.id == id; });
                if (found == counted.end()) {
                    counted.push_back({id, 1});
                } else {
                    ++found->pairs;
                }
            }
        }
        std::uint64_t pairs = 0;
        for (const auto& entry : counted) { pairs += entry.pairs; }
        stats.pairs += pairs;
        stats.calls += 1;
        std::sort(counted.begin(), counted.end(), [](const Counted& a, const Counted& b) {
            if (a.pairs != b.pairs) { return a.pairs > b.pairs; }
            return a.id < b.id;
        });

        const std::uint32_t limit = static_cast<std::uint32_t>(std::min<std::size_t>(counted.size(), stage_slots));
        std::uint32_t staged = 0;
        switch (config.share) {
            case Share::kCpu: staged = 0; break;
            case Share::kDevice: staged = limit; break;
            case Share::kFraction: {
                const double clamped = std::clamp(config.fraction, 0.0, 1.0);
                staged = static_cast<std::uint32_t>(std::llround(clamped * static_cast<double>(limit)));
                break;
            }
            case Share::kAuto:
            default: {
                // Keep whatever the longest side would be; ties go to fewer PCIe bytes.
                double best = std::numeric_limits<double>::infinity();
                std::uint64_t remaining = pairs;
                for (std::uint32_t k = 0; k <= limit; ++k) {
                    const double t_cpu = static_cast<double>(remaining) * cpu_task_us / 1e6 /
                                         static_cast<double>(effective_threads);
                    const double t_dev = static_cast<double>(k) * static_cast<double>(layer_stride) /
                                         dma_bps + 20e-6;
                    const double worst = std::max(t_cpu, t_dev);
                    if (worst < best - 1e-9) { best = worst; staged = k; }
                    if (k < limit) { remaining -= counted[k].pairs; }
                }
                break;
            }
        }

        // Resolve the staged records; one whose source is missing stays on the CPU.
        std::vector<const std::uint8_t*> copies;
        copies.reserve(staged);
        std::vector<std::uint32_t> staged_ids;
        staged_ids.reserve(staged);
        for (std::uint32_t index = 0; index < staged; ++index) {
            const auto* bytes = source(call.layer, counted[index].id);
            if (bytes == nullptr) { continue; }
            copies.push_back(bytes);
            staged_ids.push_back(counted[index].id);
        }
        staged = static_cast<std::uint32_t>(copies.size());

        // Publish this layer's table: the previous call's ids go back to -1, the staged ids take slots.
        auto& host_table = slot_host;
        const std::size_t base = static_cast<std::size_t>(call.layer) * config.experts;
        for (const std::uint32_t id : last_ids[call.layer]) { host_table[base + id] = -1; }
        for (std::uint32_t index = 0; index < staged; ++index) {
            host_table[base + staged_ids[index]] = static_cast<std::int32_t>(index);
        }
        last_ids[call.layer] = staged_ids;

        Timing* timing = nullptr;
        for (auto& candidate : timings) {
            if (!candidate.used) { timing = &candidate; break; }
        }
        if (timing != nullptr) {
            CUDA_CHECK(cudaEventRecord(timing->begin, call.stream));
        }
        for (std::uint32_t index = 0; index < staged; ++index) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(staging.p) +
                                           static_cast<std::size_t>(index) * layer_stride,
                                       copies[index], static_cast<std::size_t>(layer_stride),
                                       cudaMemcpyHostToDevice, call.stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::int32_t*>(slot_device.p) + base,
                                   host_table.data() + base, config.experts * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, call.stream));
        if (timing != nullptr) {
            CUDA_CHECK(cudaEventRecord(timing->end, call.stream));
            timing->bytes = static_cast<std::uint64_t>(staged) * layer_stride;
            timing->used = true;
        }

        // The resident dispatch runs on the frames and, for staged ids, reads the staging record. It
        // is enqueued before the host work so copies, SMs and CPU threads overlap.
        const gpuops::Expert expert0 = device_expert(
            *call.geometry, reinterpret_cast<const std::byte*>(call.frame_base), 0);
        gpuops::StreamedBank bank;
        gpuops::Expert bank0{}; // outlives the branch: StreamedBank holds its address
        if (staged != 0) {
            bank0 = device_expert(*call.geometry, static_cast<const std::byte*>(staging.p), 0);
            bank.expert0 = &bank0;
            bank.slots = static_cast<const std::int32_t*>(slot_device.p) + base;
        }
        try {
            gpuops::dispatch_launch(expert0, call.frame_pitch, config.experts, call.ids_device,
                                    call.errors_device, call.input_device, call.columns, call.slots,
                                    *call.scratch, call.gate, call.traversal, call.stream, 0,
                                    call.frame_table_device, staged != 0 ? &bank : nullptr,
                                    call.decode_mma);
        } catch (const std::exception& error) {
            const auto& gate = call.geometry->gate;
            throw std::invalid_argument(
                "gemma4 decode assist layer " + std::to_string(call.layer) + ", columns " +
                std::to_string(call.columns) + ", staged " + std::to_string(staged) +
                ", geometry gate " + std::to_string(gate.n) + "x" + std::to_string(gate.k) +
                ", frame pitch " + std::to_string(call.frame_pitch) + ": " + error.what());
        }

        // The CPU share: every host-miss pair not staged. Sorted by column so each worker encodes a
        // column once per slice.
        cpu_tasks.clear();
        for (std::int32_t column = 0; column < call.columns; ++column) {
            if (call.errors_host[column] != 0) { continue; }
            for (std::int32_t slot = 0; slot < call.slots; ++slot) {
                const std::size_t pair = static_cast<std::size_t>(column) * call.slots + slot;
                const std::uint32_t id = call.ids_host[pair];
                if (id >= config.experts || call.host_frame_table[id] >= 0) { continue; }
                if (std::find(staged_ids.begin(), staged_ids.end(), id) != staged_ids.end()) { continue; }
                cpu_tasks.push_back({column, slot, id});
            }
        }
        std::stable_sort(cpu_tasks.begin(), cpu_tasks.end(),
                         [](const Task& a, const Task& b) { return a.column < b.column; });

        Job current;
        current.count = static_cast<std::int32_t>(cpu_tasks.size());
        current.layer = call.layer;
        current.tasks = cpu_tasks.data();
        current.input = call.input_host;
        current.outputs = call.outputs_host;
        current.hidden = call.hidden;
        current.slots = call.slots;
        current.bindings = config.bindings.data() + static_cast<std::size_t>(call.layer) * config.experts;
        current.gate = call.gate;
        slices.assign(workers + 1, {0, 0});
        const std::uint32_t total = workers + 1;
        for (std::uint32_t index = 0; index < total; ++index) {
            const std::uint32_t first = static_cast<std::uint32_t>(
                static_cast<std::uint64_t>(cpu_tasks.size()) * index / total);
            const std::uint32_t last = static_cast<std::uint32_t>(
                static_cast<std::uint64_t>(cpu_tasks.size()) * (index + 1) / total);
            slices[index] = {first, last};
        }
        busy_us.assign(workers + 1, 0);
        for (std::uint32_t index = 0; index < total; ++index) {
            last_column[index] = -1; // this call's columns start fresh
        }
        const auto cpu_begin = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(mutex);
            job = &current;
            active = workers;
            ++generation;
        }
        wake.notify_all();
        run_slice(current, workers, slices[workers].first, slices[workers].second);
        {
            std::unique_lock<std::mutex> lock(mutex);
            done.wait(lock, [&] { return active == 0; });
            job = nullptr;
        }
        const auto cpu_wall = micros(std::chrono::steady_clock::now() - cpu_begin);
        long long busy = busy_us[workers];
        for (std::uint32_t index = 0; index < workers; ++index) { busy += busy_us[index]; }
        stats.resident_pairs += resident_pairs;
        stats.cpu_pairs += cpu_tasks.size();
        stats.device_pairs += pairs - cpu_tasks.size();
        stats.device_experts += staged;
        stats.copy_bytes += static_cast<std::uint64_t>(staged) * layer_stride;
        stats.cpu_us += static_cast<std::uint64_t>(std::max<long long>(0, busy));
        stats.cpu_wall_us += static_cast<std::uint64_t>(std::max<long long>(0, cpu_wall));
        if (staged == 0) {
            ++stats.calls_cpu_only;
        } else if (cpu_tasks.empty()) {
            ++stats.calls_device_all;
        } else {
            ++stats.calls_partial;
        }
        if (!cpu_tasks.empty()) {
            const double sample = static_cast<double>(std::max<long long>(1, busy)) /
                                  static_cast<double>(cpu_tasks.size());
            cpu_task_us = 0.75 * cpu_task_us + 0.25 * sample;
        }

        // The CPU outputs land after the dispatch (which wrote NaN into their slots), before combine.
        for (const Task& task : cpu_tasks) {
            const std::size_t pair = static_cast<std::size_t>(task.column) * call.slots + task.slot;
            CUDA_CHECK(cudaMemcpyAsync(
                call.outputs_device + pair * call.hidden, call.outputs_host + pair * call.hidden,
                static_cast<std::size_t>(call.hidden) * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                call.stream));
        }
    }
};

DecodeMissAssist::DecodeMissAssist(Config config) : impl_(std::make_unique<Impl>(std::move(config))) {}
DecodeMissAssist::~DecodeMissAssist() = default;
void DecodeMissAssist::execute(const Call& call) { impl_->execute_impl(call); }
void DecodeMissAssist::finish_round() { impl_->finish_round_impl(); }
const DecodeMissAssist::Stats& DecodeMissAssist::stats() const noexcept { return impl_->stats; }
std::uint32_t DecodeMissAssist::stage_slots() const noexcept { return impl_->stage_slots; }
std::uint64_t DecodeMissAssist::stage_bytes() const noexcept {
    return static_cast<std::uint64_t>(impl_->stage_slots) * impl_->max_stride;
}
std::uint64_t DecodeMissAssist::table_bytes() const noexcept {
    return static_cast<std::uint64_t>(impl_->config.layers) * impl_->config.experts * sizeof(std::int32_t);
}

} // namespace infernix::models::gemma4::gpu
