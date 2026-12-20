// Test-only router latency probe for the 26B narrow (resident) router.
//
// Two questions, neither of which edits the production route:
//   1. Split the production router's device time into projection and selection, and time them
//      together, on the real 30-layer banks at resident widths 1 and 3. The split uses a captured
//      graph of 30 production router_launch calls and cudaGraphNodeSetEnabled: disabling every
//      selection node leaves the projection, disabling every projection node leaves the selection.
//      Warmed CUDA events around whole-graph replays are the instrument; no profiler, no counters.
//   2. Probe a bit-exact warp top-8 that reduces the *final divided probabilities* (never logits),
//      ordered by greater probability and then lower expert id, keeping the production ascending
//      selected-total fold, the production slot order and the production fail-closed words. The
//      candidate is installed only into a cloned captured graph by replacing the selection node's
//      function pointer; the production source is untouched. Every output word is compared with
//      the production kernel on the real banks and with an independent host evaluation of the
//      pinned contract on crafted logits (ties, signed zeros, underflow, non-finite, overflow,
//      partial warp tiles and the minimum eight experts).
//
// Usage (no arguments = skip, exit 77):
//   test_router_latency_probe probe --capture DIR --cell NAME --columns N --out FILE
//                                  [--reps 5] [--sequences 10] [--tag LABEL]
//
// The capture layout is the existing router candidate A capture (params.txt, weights/layer-N.*,
// inputs/<cell>/layer-N.residual.u16), so this reuses the archived real-bank bench inputs.

#include "ops/common/canonical_math.h"
#include "ops/gemma4_moe/moe_block.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace gpuops = infernix::ops::gemma4_moe;
namespace canon = infernix::ops::canon;

namespace {

constexpr int kTopK = gpuops::kRouterTopK;
constexpr int kSelectThreads = 32;
constexpr int kProbeSlotsPerLane = 4; // supports experts <= 128 (= 32 lanes x 4)
constexpr std::uint32_t kDefaultPerExpert = 0x3F80U; // BF16 +1.0

[[noreturn]] void fail(const std::string& detail) {
    std::cerr << "router_latency_probe: " << detail << "\n";
    std::exit(2);
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        fail(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

// ---------------------------------------------------------------------------------------------
// File helpers.

std::vector<std::byte> read_bytes(const fs::path& path) {
    std::error_code error;
    const auto size = fs::file_size(path, error);
    if (error) { fail("cannot stat " + path.string()); }
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { fail("cannot open " + path.string()); }
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    if (!bytes.empty()) {
        stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    if (!stream || static_cast<std::uint64_t>(stream.gcount()) != size) {
        fail("short read of " + path.string());
    }
    return bytes;
}

template <class T>
std::vector<T> read_array(const fs::path& path) {
    const auto bytes = read_bytes(path);
    if (bytes.size() % sizeof(T) != 0) { fail("element size mismatch: " + path.string()); }
    std::vector<T> values(bytes.size() / sizeof(T));
    if (!values.empty()) { std::memcpy(values.data(), bytes.data(), bytes.size()); }
    return values;
}

void write_text(const fs::path& path, const std::string& text) {
    if (!path.parent_path().empty()) { fs::create_directories(path.parent_path()); }
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) { fail("cannot write " + path.string()); }
    stream << text;
    if (!stream) { fail("short write of " + path.string()); }
}

struct Params {
    std::uint64_t hidden = 0;
    std::uint64_t experts = 0;
    float eps = 0.0F;
};

Params read_params(const fs::path& root) {
    std::ifstream stream(root / "params.txt");
    if (!stream) { fail("missing " + (root / "params.txt").string()); }
    Params out;
    std::string key;
    while (stream >> key) {
        if (key == "hidden") {
            stream >> out.hidden;
        } else if (key == "experts") {
            stream >> out.experts;
        } else if (key == "eps_bits") {
            std::string value;
            stream >> value;
            out.eps = std::bit_cast<float>(static_cast<std::uint32_t>(std::stoull(value, nullptr, 0)));
        } else {
            std::string ignored;
            stream >> ignored;
        }
    }
    if (out.hidden == 0 || out.experts < static_cast<std::uint64_t>(kTopK)) {
        fail("incomplete params.txt");
    }
    return out;
}

struct Tensors {
    std::uint64_t hidden = 0;
    std::uint64_t experts = 0;
    std::vector<std::uint16_t> projection;
    std::vector<std::uint16_t> scale;
    std::vector<std::uint16_t> per_expert;
};

Tensors read_weights(const fs::path& root, std::uint32_t layer, std::uint64_t hidden,
                     std::uint64_t experts) {
    const auto directory = root / "weights";
    const auto prefix = "layer-" + std::to_string(layer);
    Tensors out;
    out.hidden = hidden;
    out.experts = experts;
    out.projection = read_array<std::uint16_t>(directory / (prefix + ".proj.u16"));
    out.scale = read_array<std::uint16_t>(directory / (prefix + ".scale.u16"));
    out.per_expert = read_array<std::uint16_t>(directory / (prefix + ".perexpert.u16"));
    if (out.projection.size() != hidden * experts || out.scale.size() != hidden ||
        out.per_expert.size() != experts) {
        fail("captured weight sizes disagree with params at layer " + std::to_string(layer));
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Device buffers.

struct DeviceBuffer {
    void* p = nullptr;
    std::size_t bytes = 0;

    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t size) : bytes(size) {
        check(cudaMalloc(&p, size == 0 ? 1 : size), "cudaMalloc");
    }
    ~DeviceBuffer() {
        if (p != nullptr) { (void)cudaFree(p); }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : p(other.p), bytes(other.bytes) {
        other.p = nullptr;
        other.bytes = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (p != nullptr) { (void)cudaFree(p); }
            p = other.p;
            bytes = other.bytes;
            other.p = nullptr;
            other.bytes = 0;
        }
        return *this;
    }
    void copy_from_host(const void* source, std::size_t size, std::size_t offset = 0) {
        if (size == 0) { return; }
        check(cudaMemcpy(static_cast<unsigned char*>(p) + offset, source, size,
                         cudaMemcpyHostToDevice),
              "copy_from_host");
    }
    void copy_to_host(void* destination, std::size_t size, std::size_t offset = 0) const {
        if (size == 0) { return; }
        check(cudaMemcpy(destination, static_cast<const unsigned char*>(p) + offset, size,
                         cudaMemcpyDeviceToHost),
              "copy_to_host");
    }
};

// ---------------------------------------------------------------------------------------------
// Test-only warp top-8 over the final divided probabilities.

__device__ __forceinline__ bool probe_f32_finite(float value) {
    return (canon::f32_bits(value) & 0x7F800000U) != 0x7F800000U;
}

__device__ __forceinline__ void probe_zero_selection(std::uint32_t* selected,
                                                     float* selected_weights) {
    for (int slot = 0; slot < kTopK; ++slot) {
        selected[slot] = 0;
        selected_weights[slot] = 0.0F;
    }
}

__device__ __forceinline__ std::uint64_t probe_warp_max(std::uint64_t value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const std::uint64_t other = __shfl_xor_sync(0xFFFFFFFFU, value, offset);
        value = value > other ? value : other;
    }
    return value;
}

// The prologue (finite predicates, ascending maximum, exp_c terms, ascending total, division) is
// the production selection prologue verbatim. Only the eight serial 128-expert max scans are
// replaced: the final divided probabilities are packed as (ordered float bits, complement id) and
// the top eight are taken by warp max with retirement. Float comparison and the lower-id tie rule
// are preserved because probabilities are non-negative and a -0 is folded onto +0 (the production
// strict '>' sees them equal and keeps the lower id). A retired element's key is 0, below every
// live key (the smallest live key is 0xFFFFFFFF for expert 0 at +0), matching production's
// -INFINITY retirement.
__global__ __launch_bounds__(kSelectThreads) void warp_select_probe(
    const std::uint16_t* __restrict__ per_expert_scale, std::int32_t experts,
    const float* __restrict__ logits, std::uint32_t* __restrict__ ids,
    float* __restrict__ weights, std::int32_t* __restrict__ error) {
    const int column = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* l = logits + static_cast<std::size_t>(column) * experts;
    std::uint32_t* selected = ids + static_cast<std::size_t>(column) * kTopK;
    float* selected_weights = weights + static_cast<std::size_t>(column) * kTopK;

    extern __shared__ __align__(16) unsigned char probe_select_shared[];
    float* probabilities = reinterpret_cast<float*>(probe_select_shared);
    __shared__ float column_maximum;
    __shared__ float column_total;

    if (error[column] != 0) {
        if (tid == 0) { probe_zero_selection(selected, selected_weights); }
        return;
    }
    int local_bad = 0;
    for (std::int32_t e = tid; e < experts; e += kSelectThreads) {
        if (!probe_f32_finite(l[e])) { local_bad = 1; }
    }
    if (__syncthreads_or(local_bad) != 0) {
        if (tid == 0) {
            error[column] = 1;
            probe_zero_selection(selected, selected_weights);
        }
        return;
    }
    if (tid == 0) {
        float maximum = -INFINITY;
        for (std::int32_t e = 0; e < experts; ++e) {
            maximum = l[e] > maximum ? l[e] : maximum;
        }
        column_maximum = maximum;
    }
    __syncthreads();
    const float maximum = column_maximum;
    for (std::int32_t e = tid; e < experts; e += kSelectThreads) {
        probabilities[e] = canon::exp_c(canon::add_rn(l[e], -maximum));
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
        for (std::int32_t e = 0; e < experts; ++e) {
            total = canon::add_rn(total, probabilities[e]);
        }
        column_total = total;
    }
    __syncthreads();
    const float total = column_total;
    if (!probe_f32_finite(total) || !(total > 0.0F)) {
        if (tid == 0) {
            error[column] = 1;
            probe_zero_selection(selected, selected_weights);
        }
        return;
    }
    for (std::int32_t e = tid; e < experts; e += kSelectThreads) {
        probabilities[e] = canon::div_rn(probabilities[e], total);
    }
    __syncthreads();

    std::uint64_t keys[kProbeSlotsPerLane] = {0, 0, 0, 0};
    for (int slot = 0; slot < kProbeSlotsPerLane; ++slot) {
        const int e = tid + slot * kSelectThreads;
        if (e < experts) {
            std::uint32_t bits = canon::f32_bits(probabilities[e]);
            if (bits == 0x80000000U) { bits = 0U; }
            keys[slot] = (static_cast<std::uint64_t>(bits) << 32) |
                         static_cast<std::uint64_t>(0xFFFFFFFFU - static_cast<std::uint32_t>(e));
        }
    }

    std::uint32_t chosen[kTopK];
    float chosen_probability[kTopK];
    for (int slot = 0; slot < kTopK; ++slot) {
        std::uint64_t best = keys[0];
        for (int i = 1; i < kProbeSlotsPerLane; ++i) {
            best = keys[i] > best ? keys[i] : best;
        }
        best = probe_warp_max(best);
        for (int i = 0; i < kProbeSlotsPerLane; ++i) {
            if (keys[i] == best) { keys[i] = 0; }
        }
        if (tid == 0) {
            const std::uint32_t id =
                0xFFFFFFFFU - static_cast<std::uint32_t>(best & 0xFFFFFFFFU);
            chosen[slot] = id;
            chosen_probability[slot] = probabilities[id];
        }
    }
    if (tid != 0) { return; }

    float selected_total = 0.0F;
    for (int slot = 0; slot < kTopK; ++slot) {
        selected_total = canon::add_rn(selected_total, chosen_probability[slot]);
    }
    if (!probe_f32_finite(selected_total) || !(selected_total > 0.0F)) {
        error[column] = 1;
        probe_zero_selection(selected, selected_weights);
        return;
    }
    float combined_weights[kTopK];
    for (int slot = 0; slot < kTopK; ++slot) {
        const float normalized_weight =
            canon::div_rn(chosen_probability[slot], selected_total);
        const float combined = canon::mul_rn(
            normalized_weight, canon::bf16_to_f32(per_expert_scale[chosen[slot]]));
        if (!probe_f32_finite(combined)) {
            error[column] = 1;
            probe_zero_selection(selected, selected_weights);
            return;
        }
        combined_weights[slot] = combined;
    }
    for (int slot = 0; slot < kTopK; ++slot) { selected[slot] = chosen[slot]; }
    for (int slot = 0; slot < kTopK; ++slot) { selected_weights[slot] = combined_weights[slot]; }
}

// A verbatim test-only copy of the production selection kernel. Swapping it into the captured
// graph and comparing every output word against the production kernel proves that the node
// function replacement mechanism is real; its eager repeated-launch time is the selection kernel's
// own cost without graph-node scheduling.
__global__ __launch_bounds__(kSelectThreads) void production_select_copy(
    const std::uint16_t* __restrict__ per_expert_scale, std::int32_t experts,
    const float* __restrict__ logits, std::uint32_t* __restrict__ ids,
    float* __restrict__ weights, std::int32_t* __restrict__ error) {
    const int column = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* l = logits + static_cast<std::size_t>(column) * experts;
    std::uint32_t* selected = ids + static_cast<std::size_t>(column) * kTopK;
    float* selected_weights = weights + static_cast<std::size_t>(column) * kTopK;

    extern __shared__ __align__(16) unsigned char copy_select_shared[];
    float* probabilities = reinterpret_cast<float*>(copy_select_shared);
    __shared__ float column_maximum;
    __shared__ float column_total;

    if (error[column] != 0) {
        if (tid == 0) { probe_zero_selection(selected, selected_weights); }
        return;
    }
    int local_bad = 0;
    for (std::int32_t e = tid; e < experts; e += kSelectThreads) {
        if (!probe_f32_finite(l[e])) { local_bad = 1; }
    }
    if (__syncthreads_or(local_bad) != 0) {
        if (tid == 0) {
            error[column] = 1;
            probe_zero_selection(selected, selected_weights);
        }
        return;
    }
    if (tid == 0) {
        float maximum = -INFINITY;
        for (std::int32_t e = 0; e < experts; ++e) { maximum = l[e] > maximum ? l[e] : maximum; }
        column_maximum = maximum;
    }
    __syncthreads();
    const float maximum = column_maximum;
    for (std::int32_t e = tid; e < experts; e += kSelectThreads) {
        probabilities[e] = canon::exp_c(canon::add_rn(l[e], -maximum));
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
        for (std::int32_t e = 0; e < experts; ++e) {
            total = canon::add_rn(total, probabilities[e]);
        }
        column_total = total;
    }
    __syncthreads();
    const float total = column_total;
    if (!probe_f32_finite(total) || !(total > 0.0F)) {
        if (tid == 0) {
            error[column] = 1;
            probe_zero_selection(selected, selected_weights);
        }
        return;
    }
    for (std::int32_t e = tid; e < experts; e += kSelectThreads) {
        probabilities[e] = canon::div_rn(probabilities[e], total);
    }
    __syncthreads();
    if (tid != 0) { return; }

    std::uint32_t chosen[kTopK];
    float chosen_probability[kTopK];
    for (int slot = 0; slot < kTopK; ++slot) {
        std::int32_t best = -1;
        float best_probability = -INFINITY;
        for (std::int32_t e = 0; e < experts; ++e) {
            if (probabilities[e] > best_probability) {
                best_probability = probabilities[e];
                best = e;
            }
        }
        if (best < 0) {
            error[column] = 1;
            probe_zero_selection(selected, selected_weights);
            return;
        }
        chosen[slot] = static_cast<std::uint32_t>(best);
        chosen_probability[slot] = best_probability;
        probabilities[best] = -INFINITY;
    }
    float selected_total = 0.0F;
    for (int slot = 0; slot < kTopK; ++slot) {
        selected_total = canon::add_rn(selected_total, chosen_probability[slot]);
    }
    if (!probe_f32_finite(selected_total) || !(selected_total > 0.0F)) {
        error[column] = 1;
        probe_zero_selection(selected, selected_weights);
        return;
    }
    for (int slot = 0; slot < kTopK; ++slot) {
        const float normalized_weight = canon::div_rn(chosen_probability[slot], selected_total);
        const float combined = canon::mul_rn(
            normalized_weight, canon::bf16_to_f32(per_expert_scale[chosen[slot]]));
        if (!probe_f32_finite(combined)) {
            error[column] = 1;
            probe_zero_selection(selected, selected_weights);
            return;
        }
        selected_weights[slot] = combined;
    }
    for (int slot = 0; slot < kTopK; ++slot) { selected[slot] = chosen[slot]; }
}

// The production selection prologue with the selection loop removed: a timing-only decomposition
// probe that shows how much of the selection is the prologue and how much is the eight scans.
__global__ __launch_bounds__(kSelectThreads) void prologue_select_probe(
    const std::uint16_t* __restrict__ per_expert_scale, std::int32_t experts,
    const float* __restrict__ logits, std::uint32_t* __restrict__ ids,
    float* __restrict__ weights, std::int32_t* __restrict__ error) {
    const int column = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* l = logits + static_cast<std::size_t>(column) * experts;
    std::uint32_t* selected = ids + static_cast<std::size_t>(column) * kTopK;
    float* selected_weights = weights + static_cast<std::size_t>(column) * kTopK;
    extern __shared__ __align__(16) unsigned char prologue_select_shared[];
    float* probabilities = reinterpret_cast<float*>(prologue_select_shared);
    __shared__ float column_maximum;
    __shared__ float column_total;
    (void)per_expert_scale;

    if (error[column] != 0) {
        if (tid == 0) { probe_zero_selection(selected, selected_weights); }
        return;
    }
    int local_bad = 0;
    for (std::int32_t e = tid; e < experts; e += kSelectThreads) {
        if (!probe_f32_finite(l[e])) { local_bad = 1; }
    }
    if (__syncthreads_or(local_bad) != 0) {
        if (tid == 0) {
            error[column] = 1;
            probe_zero_selection(selected, selected_weights);
        }
        return;
    }
    if (tid == 0) {
        float maximum = -INFINITY;
        for (std::int32_t e = 0; e < experts; ++e) { maximum = l[e] > maximum ? l[e] : maximum; }
        column_maximum = maximum;
    }
    __syncthreads();
    const float maximum = column_maximum;
    for (std::int32_t e = tid; e < experts; e += kSelectThreads) {
        probabilities[e] = canon::exp_c(canon::add_rn(l[e], -maximum));
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
        for (std::int32_t e = 0; e < experts; ++e) {
            total = canon::add_rn(total, probabilities[e]);
        }
        column_total = total;
    }
    __syncthreads();
    const float total = column_total;
    if (!probe_f32_finite(total) || !(total > 0.0F)) {
        if (tid == 0) {
            error[column] = 1;
            probe_zero_selection(selected, selected_weights);
        }
        return;
    }
    for (std::int32_t e = tid; e < experts; e += kSelectThreads) {
        probabilities[e] = canon::div_rn(probabilities[e], total);
    }
    if (tid == 0) {
        // A timing-only sink: consume the divided probabilities without the scans.
        float sink = probabilities[0];
        for (std::int32_t e = 1; e < experts; ++e) { sink = sink > probabilities[e] ? sink : probabilities[e]; }
        selected[0] = static_cast<std::uint32_t>(canon::f32_bits(sink));
        selected_weights[0] = sink;
    }
}

// Pure kernel-launch overhead arm: same signature, no work.
__global__ __launch_bounds__(kSelectThreads) void empty_select_probe(
    const std::uint16_t* __restrict__ per_expert_scale, std::int32_t experts,
    const float* __restrict__ logits, std::uint32_t* __restrict__ ids,
    float* __restrict__ weights, std::int32_t* __restrict__ error) {
    (void)per_expert_scale;
    (void)experts;
    (void)logits;
    (void)ids;
    (void)weights;
    (void)error;
}

// Output-poison arm: proves that replacing the captured selection node's function pointer really
// changes what the graph executes.
__global__ __launch_bounds__(kSelectThreads) void zero_select_probe(
    const std::uint16_t* __restrict__ per_expert_scale, std::int32_t experts,
    const float* __restrict__ logits, std::uint32_t* __restrict__ ids,
    float* __restrict__ weights, std::int32_t* __restrict__ error) {
    (void)per_expert_scale;
    (void)experts;
    (void)logits;
    (void)error;
    if (threadIdx.x == 0) {
        const int column = static_cast<int>(blockIdx.x);
        probe_zero_selection(ids + static_cast<std::size_t>(column) * kTopK,
                             weights + static_cast<std::size_t>(column) * kTopK);
    }
}

// ---------------------------------------------------------------------------------------------
// Independent host evaluation of the pinned selection contract (same expressions, same order).

struct HostSelection {
    std::array<std::uint32_t, kTopK> ids{};
    std::array<float, kTopK> weights{};
    std::int32_t error = 0;
};

HostSelection host_select(const std::vector<float>& logits,
                          const std::vector<std::uint16_t>& per_expert_scale,
                          std::int32_t preset_error) {
    HostSelection out;
    const auto failed = [&out]() {
        out.error = 1;
        out.ids = {};
        out.weights = {};
        return out;
    };
    if (logits.size() != per_expert_scale.size() || logits.size() < static_cast<std::size_t>(kTopK)) {
        fail("host_select shape mismatch");
    }
    if (preset_error != 0) { return failed(); }
    for (const float logit : logits) {
        if (!std::isfinite(logit)) { return failed(); }
    }
    const std::int32_t experts = static_cast<std::int32_t>(logits.size());
    float maximum = -std::numeric_limits<float>::infinity();
    for (const float logit : logits) { maximum = logit > maximum ? logit : maximum; }
    std::vector<float> probabilities(logits.size());
    for (std::int32_t e = 0; e < experts; ++e) {
        probabilities[e] = canon::exp_c(canon::add_rn(logits[e], -maximum));
    }
    float total = 0.0F;
    for (std::int32_t e = 0; e < experts; ++e) { total = canon::add_rn(total, probabilities[e]); }
    if (!std::isfinite(total) || !(total > 0.0F)) { return failed(); }
    for (float& probability : probabilities) { probability = canon::div_rn(probability, total); }
    std::uint32_t chosen[kTopK];
    float chosen_probability[kTopK];
    for (int slot = 0; slot < kTopK; ++slot) {
        std::int32_t best = -1;
        float best_probability = -std::numeric_limits<float>::infinity();
        for (std::int32_t e = 0; e < experts; ++e) {
            if (probabilities[e] > best_probability) {
                best_probability = probabilities[e];
                best = e;
            }
        }
        if (best < 0) { return failed(); }
        chosen[slot] = static_cast<std::uint32_t>(best);
        chosen_probability[slot] = best_probability;
        probabilities[best] = -std::numeric_limits<float>::infinity();
    }
    float selected_total = 0.0F;
    for (int slot = 0; slot < kTopK; ++slot) {
        selected_total = canon::add_rn(selected_total, chosen_probability[slot]);
    }
    if (!std::isfinite(selected_total) || !(selected_total > 0.0F)) { return failed(); }
    for (int slot = 0; slot < kTopK; ++slot) {
        const float normalized = canon::div_rn(chosen_probability[slot], selected_total);
        const float combined = canon::mul_rn(
            normalized, canon::bf16_to_f32(per_expert_scale[chosen[slot]]));
        if (!std::isfinite(combined)) { return failed(); }
        out.weights[slot] = combined;
    }
    for (int slot = 0; slot < kTopK; ++slot) { out.ids[slot] = chosen[slot]; }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Comparison helpers.

struct Difference {
    std::size_t count = 0;
    std::size_t first = 0;
};

Difference compare_words(const void* a, const void* b, std::size_t bytes) {
    Difference out;
    const auto* left = static_cast<const unsigned char*>(a);
    const auto* right = static_cast<const unsigned char*>(b);
    for (std::size_t index = 0; index < bytes; ++index) {
        if (left[index] != right[index]) {
            if (out.count == 0) { out.first = index; }
            ++out.count;
        }
    }
    return out;
}

template <class T>
Difference compare_vectors(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) {
        Difference out;
        out.count = std::max(a.size(), b.size());
        return out;
    }
    return compare_words(a.data(), b.data(), a.size() * sizeof(T));
}

// ---------------------------------------------------------------------------------------------
// Real-bank geometry.

struct Layer {
    int columns = 0;
    DeviceBuffer residual;
    DeviceBuffer projection;
    DeviceBuffer scale;
    DeviceBuffer per_expert;
    DeviceBuffer normalized;
    DeviceBuffer logits;
    DeviceBuffer ids;
    DeviceBuffer weights;
    DeviceBuffer error;
    gpuops::RouterWeights weights_view;
    gpuops::RouterScratch scratch;

    Layer(int column_count, const Tensors& tensors, const std::vector<std::uint16_t>& residual_host)
        : columns(column_count),
          residual(residual_host.size() * sizeof(std::uint16_t)),
          projection(tensors.projection.size() * sizeof(std::uint16_t)),
          scale(tensors.scale.size() * sizeof(std::uint16_t)),
          per_expert(tensors.per_expert.size() * sizeof(std::uint16_t)),
          normalized(static_cast<std::size_t>(column_count) * tensors.hidden * sizeof(float)),
          logits(static_cast<std::size_t>(column_count) * tensors.experts * sizeof(float)),
          ids(static_cast<std::size_t>(column_count) * kTopK * sizeof(std::uint32_t)),
          weights(static_cast<std::size_t>(column_count) * kTopK * sizeof(float)),
          error(static_cast<std::size_t>(column_count) * sizeof(std::int32_t)) {
        residual.copy_from_host(residual_host.data(), residual_host.size() * sizeof(std::uint16_t));
        projection.copy_from_host(tensors.projection.data(),
                                  tensors.projection.size() * sizeof(std::uint16_t));
        scale.copy_from_host(tensors.scale.data(), tensors.scale.size() * sizeof(std::uint16_t));
        per_expert.copy_from_host(tensors.per_expert.data(),
                                  tensors.per_expert.size() * sizeof(std::uint16_t));
        const std::int32_t zero = 0;
        for (int column = 0; column < column_count; ++column) {
            error.copy_from_host(&zero, sizeof(zero), static_cast<std::size_t>(column) * sizeof(zero));
        }
        weights_view.projection = static_cast<const std::uint16_t*>(projection.p);
        weights_view.scale = static_cast<const std::uint16_t*>(scale.p);
        weights_view.per_expert_scale = static_cast<const std::uint16_t*>(per_expert.p);
        weights_view.experts = static_cast<std::int32_t>(tensors.experts);
        weights_view.hidden = static_cast<std::int32_t>(tensors.hidden);
        scratch.normalized = static_cast<float*>(normalized.p);
        scratch.logits = static_cast<float*>(logits.p);
        scratch.ids = static_cast<uint32_t*>(ids.p);
        scratch.weights = static_cast<float*>(weights.p);
        scratch.error = static_cast<std::int32_t*>(error.p);
    }

    void launch(float eps, cudaStream_t stream) {
        gpuops::router_launch(weights_view, static_cast<const std::uint16_t*>(residual.p), columns,
                              eps, scratch, stream);
    }
};

struct LayerRun {
    std::vector<float> normalized;
    std::vector<float> logits;
    std::vector<std::uint32_t> ids;
    std::vector<float> weights;
    std::vector<std::int32_t> error;
};

LayerRun read_layer(const Layer& layer, std::size_t hidden, std::size_t experts) {
    LayerRun out;
    out.normalized.resize(static_cast<std::size_t>(layer.columns) * hidden);
    out.logits.resize(static_cast<std::size_t>(layer.columns) * experts);
    out.ids.resize(static_cast<std::size_t>(layer.columns) * kTopK);
    out.weights.resize(static_cast<std::size_t>(layer.columns) * kTopK);
    out.error.resize(static_cast<std::size_t>(layer.columns));
    layer.normalized.copy_to_host(out.normalized.data(), out.normalized.size() * sizeof(float));
    layer.logits.copy_to_host(out.logits.data(), out.logits.size() * sizeof(float));
    layer.ids.copy_to_host(out.ids.data(), out.ids.size() * sizeof(std::uint32_t));
    layer.weights.copy_to_host(out.weights.data(), out.weights.size() * sizeof(float));
    layer.error.copy_to_host(out.error.data(), out.error.size() * sizeof(std::int32_t));
    return out;
}

// Per-layer totals of the eager production router_launch, exactly like the archived bench: one
// event pair per layer, warmed, sequences x reps; the reported value is the median of the per-rep
// mean of the 30-layer sums.
struct EagerTiming {
    double median = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
    int reps = 0;
    int sequences = 0;
};

EagerTiming time_eager(std::vector<Layer>& layers, float eps, cudaStream_t stream, int reps,
                       int sequences) {
    for (int warmup = 0; warmup < 5; ++warmup) {
        for (auto& layer : layers) { layer.launch(eps, stream); }
    }
    check(cudaStreamSynchronize(stream), "eager warmup sync");
    std::vector<cudaEvent_t> starts(layers.size());
    std::vector<cudaEvent_t> stops(layers.size());
    for (std::size_t index = 0; index < layers.size(); ++index) {
        check(cudaEventCreate(&starts[index]), "eager event");
        check(cudaEventCreate(&stops[index]), "eager event");
    }
    cudaEvent_t sequence_stop = nullptr;
    check(cudaEventCreate(&sequence_stop), "eager event");
    std::vector<double> rep_totals;
    std::vector<double> all;
    for (int rep = 0; rep < reps; ++rep) {
        double total = 0.0;
        for (int sequence = 0; sequence < sequences; ++sequence) {
            double sum = 0.0;
            for (std::size_t index = 0; index < layers.size(); ++index) {
                check(cudaEventRecord(starts[index], stream), "eager record");
                layers[index].launch(eps, stream);
                check(cudaEventRecord(stops[index], stream), "eager record");
            }
            check(cudaEventRecord(sequence_stop, stream), "eager record");
            check(cudaStreamSynchronize(stream), "eager sync");
            for (std::size_t index = 0; index < layers.size(); ++index) {
                float elapsed = 0.0F;
                check(cudaEventElapsedTime(&elapsed, starts[index], stops[index]), "eager elapsed");
                sum += elapsed;
                all.push_back(elapsed);
            }
            total += sum;
        }
        rep_totals.push_back(total / sequences);
    }
    for (std::size_t index = 0; index < layers.size(); ++index) {
        (void)cudaEventDestroy(starts[index]);
        (void)cudaEventDestroy(stops[index]);
    }
    (void)cudaEventDestroy(sequence_stop);
    std::sort(rep_totals.begin(), rep_totals.end());
    std::sort(all.begin(), all.end());
    EagerTiming out;
    out.reps = reps;
    out.sequences = sequences;
    const std::size_t middle = rep_totals.size() / 2;
    out.median = rep_totals.size() % 2 == 0
                     ? 0.5 * (rep_totals[middle - 1] + rep_totals[middle])
                     : rep_totals[middle];
    out.minimum = all.front();
    out.maximum = all.back();
    return out;
}

// ---------------------------------------------------------------------------------------------
// Crafted selection fixtures (production select-only graph + probe + host contract).

float bf16_round(float value) {
    return canon::bf16_to_f32(canon::f32_to_bf16_rn(value));
}

struct Fixture {
    std::string name;
    std::vector<float> logits;
    std::vector<std::uint16_t> per_expert;
    std::int32_t preset_error = 0;
};

std::vector<Fixture> make_fixtures(std::int32_t experts) {
    const auto count = static_cast<std::size_t>(experts);
    std::vector<Fixture> out;
    auto base = [&](const std::string& name) {
        Fixture fixture;
        fixture.name = name;
        fixture.logits.assign(count, 0.0F);
        fixture.per_expert.assign(count, static_cast<std::uint16_t>(kDefaultPerExpert));
        return fixture;
    };
    {
        auto fixture = base("uniform-zero");
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("uniform-negzero");
        std::fill(fixture.logits.begin(), fixture.logits.end(), -0.0F);
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("signed-zero-mix");
        for (std::size_t e = 0; e < count; ++e) {
            fixture.logits[e] = (e % 2 == 0) ? -0.0F : 0.0F;
        }
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("uniform-half");
        std::fill(fixture.logits.begin(), fixture.logits.end(), bf16_round(0.5F));
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("descending-near-tie");
        for (std::size_t e = 0; e < count; ++e) {
            fixture.logits[e] = bf16_round(-static_cast<float>(e) * 1.0e-7F);
        }
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("pair-ties");
        for (std::size_t e = 0; e < count; ++e) {
            fixture.logits[e] = bf16_round(-static_cast<float>(e / 2) * 0.0078125F);
        }
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("underflow-tail");
        fixture.logits[0] = 0.0F;
        for (std::size_t e = 1; e < count; ++e) { fixture.logits[e] = -200.0F; }
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("underflow-mixed");
        for (std::size_t e = 0; e < count; ++e) {
            fixture.logits[e] = e < 12 ? 0.0F : -200.0F;
        }
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("nonfinite-nan");
        fixture.logits[3] = std::numeric_limits<float>::quiet_NaN();
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("nonfinite-inf");
        fixture.logits[7 % count] = std::numeric_limits<float>::infinity();
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("nonfinite-neginf");
        fixture.logits[0] = -std::numeric_limits<float>::infinity();
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("preset-error");
        fixture.preset_error = 1;
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("scale-inf");
        fixture.per_expert[1 % count] = 0x7F80U;
        fixture.logits[0] = 0.0F;
        for (std::size_t e = 1; e < count; ++e) { fixture.logits[e] = -20.0F; }
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("scale-max");
        std::fill(fixture.per_expert.begin(), fixture.per_expert.end(),
                  static_cast<std::uint16_t>(0x7F7FU));
        out.push_back(std::move(fixture));
    }
    {
        auto fixture = base("selected-order");
        // Strictly decreasing probabilities with a repeated step, so the slot order and selected
        // total fold are exercised with positive distinct terms.
        for (std::size_t e = 0; e < count; ++e) {
            fixture.logits[e] = bf16_round(-static_cast<float>(e) * 0.25F);
        }
        out.push_back(std::move(fixture));
    }
    return out;
}

struct SelectHarness {
    std::int32_t experts = 0;
    DeviceBuffer residual;
    DeviceBuffer projection;
    DeviceBuffer scale;
    DeviceBuffer per_expert;
    DeviceBuffer normalized;
    DeviceBuffer logits;
    DeviceBuffer ids;
    DeviceBuffer weights;
    DeviceBuffer error;
    gpuops::RouterWeights weights_view;
    gpuops::RouterScratch scratch;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    std::vector<cudaGraphNode_t> projection_nodes;
    std::vector<cudaGraphNode_t> select_nodes;
};

SelectHarness make_select_harness(std::int32_t experts, cudaStream_t stream) {
    if (experts < kTopK || experts > kSelectThreads * kProbeSlotsPerLane) {
        fail("select harness needs 8..128 experts");
    }
    constexpr std::uint64_t kHidden = 8;
    SelectHarness out;
    out.experts = experts;
    out.residual = DeviceBuffer(kHidden * sizeof(std::uint16_t));
    out.projection = DeviceBuffer(static_cast<std::size_t>(experts) * kHidden * sizeof(std::uint16_t));
    out.scale = DeviceBuffer(kHidden * sizeof(std::uint16_t));
    out.per_expert = DeviceBuffer(static_cast<std::size_t>(experts) * sizeof(std::uint16_t));
    out.normalized = DeviceBuffer(kHidden * sizeof(float));
    out.logits = DeviceBuffer(static_cast<std::size_t>(experts) * sizeof(float));
    out.ids = DeviceBuffer(kTopK * sizeof(std::uint32_t));
    out.weights = DeviceBuffer(kTopK * sizeof(float));
    out.error = DeviceBuffer(sizeof(std::int32_t));
    std::vector<std::uint16_t> zeros(kHidden, 0);
    std::vector<std::uint16_t> projection(static_cast<std::size_t>(experts) * kHidden, 0);
    std::vector<std::uint16_t> ones(kHidden, static_cast<std::uint16_t>(kDefaultPerExpert));
    std::vector<std::uint16_t> per(static_cast<std::size_t>(experts),
                                   static_cast<std::uint16_t>(kDefaultPerExpert));
    const std::int32_t zero = 0;
    out.residual.copy_from_host(zeros.data(), zeros.size() * sizeof(std::uint16_t));
    out.projection.copy_from_host(projection.data(), projection.size() * sizeof(std::uint16_t));
    out.scale.copy_from_host(ones.data(), ones.size() * sizeof(std::uint16_t));
    out.per_expert.copy_from_host(per.data(), per.size() * sizeof(std::uint16_t));
    out.error.copy_from_host(&zero, sizeof(zero));
    out.weights_view.projection = static_cast<const std::uint16_t*>(out.projection.p);
    out.weights_view.scale = static_cast<const std::uint16_t*>(out.scale.p);
    out.weights_view.per_expert_scale = static_cast<const std::uint16_t*>(out.per_expert.p);
    out.weights_view.experts = experts;
    out.weights_view.hidden = static_cast<std::int32_t>(kHidden);
    out.scratch.normalized = static_cast<float*>(out.normalized.p);
    out.scratch.logits = static_cast<float*>(out.logits.p);
    out.scratch.ids = static_cast<std::uint32_t*>(out.ids.p);
    out.scratch.weights = static_cast<float*>(out.weights.p);
    out.scratch.error = static_cast<std::int32_t*>(out.error.p);

    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          "fixture capture begin");
    gpuops::router_launch(out.weights_view, static_cast<const std::uint16_t*>(out.residual.p), 1,
                          1.0e-6F, out.scratch, stream);
    check(cudaStreamEndCapture(stream, &out.graph), "fixture capture end");
    std::size_t node_count = 0;
    check(cudaGraphGetNodes(out.graph, nullptr, &node_count), "fixture nodes");
    std::vector<cudaGraphNode_t> nodes(node_count);
    check(cudaGraphGetNodes(out.graph, nodes.data(), &node_count), "fixture nodes");
    for (const auto node : nodes) {
        cudaGraphNodeType type{};
        check(cudaGraphNodeGetType(node, &type), "fixture node type");
        if (type != cudaGraphNodeTypeKernel) { continue; }
        cudaKernelNodeParams params{};
        check(cudaGraphKernelNodeGetParams(node, &params), "fixture node params");
        if (params.blockDim.x == kSelectThreads) {
            out.select_nodes.push_back(node);
        } else {
            out.projection_nodes.push_back(node);
        }
    }
    if (out.select_nodes.size() != 1 || out.projection_nodes.size() != 1) {
        fail("fixture graph is not one projection + one selection");
    }
    check(cudaGraphInstantiate(&out.exec, out.graph, 0), "fixture instantiate");
    check(cudaGraphNodeSetEnabled(out.exec, out.projection_nodes.front(), 0), "fixture disable");
    return out;
}

struct FixtureRun {
    std::vector<std::uint32_t> ids;
    std::vector<float> weights;
    std::int32_t error = 0;
};

FixtureRun run_production_select(SelectHarness& harness, const Fixture& fixture,
                                 cudaStream_t stream) {
    harness.logits.copy_from_host(fixture.logits.data(), fixture.logits.size() * sizeof(float));
    harness.per_expert.copy_from_host(fixture.per_expert.data(),
                                      fixture.per_expert.size() * sizeof(std::uint16_t));
    harness.error.copy_from_host(&fixture.preset_error, sizeof(std::int32_t));
    check(cudaGraphLaunch(harness.exec, stream), "fixture launch");
    check(cudaStreamSynchronize(stream), "fixture sync");
    FixtureRun out;
    out.ids.resize(kTopK);
    out.weights.resize(kTopK);
    harness.ids.copy_to_host(out.ids.data(), out.ids.size() * sizeof(std::uint32_t));
    harness.weights.copy_to_host(out.weights.data(), out.weights.size() * sizeof(float));
    harness.error.copy_to_host(&out.error, sizeof(std::int32_t));
    return out;
}

// ---------------------------------------------------------------------------------------------
// Repeated eager launches of the selection kernels: the launch overhead is common to every arm,
// so differences are the kernels' own execution-time differences. This is the instrument that
// distinguishes a selection that is scan-bound (the warp top-8 should help) from one that is
// prologue-bound (it cannot).

struct Stats {
    std::size_t n = 0;
    double median = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
    double mean = 0.0;
};

Stats stats(std::vector<double> values) {
    Stats out;
    if (values.empty()) { return out; }
    out.n = values.size();
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    out.median = values.size() % 2 == 0 ? 0.5 * (values[middle - 1] + values[middle])
                                        : values[middle];
    out.minimum = values.front();
    out.maximum = values.back();
    long double sum = 0.0L;
    for (const double value : values) { sum += value; }
    out.mean = static_cast<double>(sum / static_cast<long double>(values.size()));
    return out;
}

enum class MicroArm { kEmpty, kProductionCopy, kProductionTwice, kPrologue, kProbe };

const char* micro_name(MicroArm arm) {
    switch (arm) {
    case MicroArm::kEmpty: return "empty";
    case MicroArm::kProductionCopy: return "production_copy";
    case MicroArm::kProductionTwice: return "production_twice";
    case MicroArm::kPrologue: return "prologue_only";
    case MicroArm::kProbe: return "warp_top8";
    }
    return "?";
}

void launch_micro(MicroArm arm, const SelectHarness& harness, std::int32_t experts,
                  cudaStream_t stream, std::size_t shared_bytes) {
    const auto* per = static_cast<const std::uint16_t*>(harness.per_expert.p);
    const auto* logits = static_cast<const float*>(harness.logits.p);
    auto* ids = static_cast<std::uint32_t*>(harness.ids.p);
    auto* weights = static_cast<float*>(harness.weights.p);
    auto* error = static_cast<std::int32_t*>(harness.error.p);
    switch (arm) {
    case MicroArm::kEmpty:
        empty_select_probe<<<1, kSelectThreads, shared_bytes, stream>>>(per, experts, logits, ids,
                                                                       weights, error);
        break;
    case MicroArm::kProductionCopy:
        production_select_copy<<<1, kSelectThreads, shared_bytes, stream>>>(per, experts, logits,
                                                                            ids, weights, error);
        break;
    case MicroArm::kProductionTwice:
        production_select_copy<<<1, kSelectThreads, shared_bytes, stream>>>(per, experts, logits,
                                                                            ids, weights, error);
        production_select_copy<<<1, kSelectThreads, shared_bytes, stream>>>(per, experts, logits,
                                                                            ids, weights, error);
        break;
    case MicroArm::kPrologue:
        prologue_select_probe<<<1, kSelectThreads, shared_bytes, stream>>>(per, experts, logits, ids,
                                                                           weights, error);
        break;
    case MicroArm::kProbe:
        warp_select_probe<<<1, kSelectThreads, shared_bytes, stream>>>(per, experts, logits, ids,
                                                                       weights, error);
        break;
    }
    check(cudaGetLastError(), "micro launch");
}

std::map<std::string, Stats> time_kernels(SelectHarness& harness, std::int32_t experts,
                                          cudaStream_t stream, int reps, int iterations) {
    const std::size_t shared_bytes = static_cast<std::size_t>(experts) * sizeof(float);
    check(cudaFuncSetAttribute(warp_select_probe, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(shared_bytes)),
          "micro probe shared attribute");
    const std::array<MicroArm, 5> arms{MicroArm::kEmpty, MicroArm::kProductionCopy,
                                       MicroArm::kProductionTwice, MicroArm::kPrologue,
                                       MicroArm::kProbe};
    for (int warmup = 0; warmup < 100; ++warmup) {
        for (const auto arm : arms) { launch_micro(arm, harness, experts, stream, shared_bytes); }
    }
    check(cudaStreamSynchronize(stream), "micro warmup sync");
    std::map<std::string, std::vector<double>> samples;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "micro event");
    check(cudaEventCreate(&stop), "micro event");
    std::vector<std::size_t> order(arms.size());
    for (std::size_t index = 0; index < order.size(); ++index) { order[index] = index; }
    for (int rep = 0; rep < reps; ++rep) {
        if (rep % 2 == 1) { std::reverse(order.begin(), order.end()); }
        for (const auto index : order) {
            check(cudaEventRecord(start, stream), "micro record");
            for (int iteration = 0; iteration < iterations; ++iteration) {
                launch_micro(arms[index], harness, experts, stream, shared_bytes);
            }
            check(cudaEventRecord(stop, stream), "micro record");
            check(cudaStreamSynchronize(stream), "micro sync");
            float elapsed = 0.0F;
            check(cudaEventElapsedTime(&elapsed, start, stop), "micro elapsed");
            samples[micro_name(arms[index])].push_back(elapsed * 1000.0 / iterations);
        }
    }
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(stop);
    std::map<std::string, Stats> out;
    for (const auto& entry : samples) { out[entry.first] = stats(entry.second); }
    return out;
}

// A batch of complete production router_launch calls on one real layer: the projection and the
// selection are enqueued back-to-back, exactly as the block calls them. Comparing this batch with
// the two-launch selection batch isolates the projection kernel's own cost.
Stats time_router_pair(Layer& layer, float eps, cudaStream_t stream, int reps, int iterations) {
    for (int warmup = 0; warmup < 100; ++warmup) { layer.launch(eps, stream); }
    check(cudaStreamSynchronize(stream), "pair warmup sync");
    std::vector<double> samples;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "pair event");
    check(cudaEventCreate(&stop), "pair event");
    for (int rep = 0; rep < reps; ++rep) {
        check(cudaEventRecord(start, stream), "pair record");
        for (int iteration = 0; iteration < iterations; ++iteration) {
            layer.launch(eps, stream);
        }
        check(cudaEventRecord(stop, stream), "pair record");
        check(cudaStreamSynchronize(stream), "pair sync");
        float elapsed = 0.0F;
        check(cudaEventElapsedTime(&elapsed, start, stop), "pair elapsed");
        samples.push_back(elapsed * 1000.0 / iterations);
    }
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(stop);
    return stats(samples);
}

struct Arguments {
    std::string capture;
    std::string cell;
    std::string out;
    std::string tag;
    int columns = 1;
    int reps = 5;
    int sequences = 10;
};

int usage() {
    std::cerr
        << "usage: test_router_latency_probe probe --capture DIR --cell NAME --out FILE\n"
        << "       [--columns N] [--reps N] [--sequences N] [--tag LABEL]\n";
    return 77;
}

std::map<std::string, std::string> parse_arguments(int argc, char** argv, int begin) {
    std::map<std::string, std::string> out;
    for (int index = begin; index < argc; ++index) {
        std::string key = argv[index];
        if (key.rfind("--", 0) != 0) { fail("expected --option, saw " + key); }
        key.erase(0, 2);
        if (index + 1 >= argc || std::string(argv[index + 1]).rfind("--", 0) == 0) {
            out[key] = "";
            continue;
        }
        out[key] = argv[++index];
    }
    return out;
}

std::string required(const std::map<std::string, std::string>& args, const std::string& key) {
    const auto found = args.find(key);
    if (found == args.end()) { fail("missing --" + key); }
    return found->second;
}

std::string json_escape(const std::string& text) {
    std::string out;
    for (const char value : text) {
        if (value == '\\' || value == '"') { out.push_back('\\'); }
        out.push_back(value);
    }
    return out;
}

struct GraphArm {
    std::string name;
    cudaGraphExec_t exec = nullptr;
    bool disable_projection = false;
    bool disable_select = false;
};

void apply_arm(const GraphArm& arm, const std::vector<cudaGraphNode_t>& projection_nodes,
               const std::vector<cudaGraphNode_t>& select_nodes) {
    for (const auto node : projection_nodes) {
        check(cudaGraphNodeSetEnabled(arm.exec, node, arm.disable_projection ? 0U : 1U),
              "enable projection node");
    }
    for (const auto node : select_nodes) {
        check(cudaGraphNodeSetEnabled(arm.exec, node, arm.disable_select ? 0U : 1U),
              "enable select node");
    }
}

struct GraphTiming {
    std::map<std::string, Stats> arms;
    double instantiate_ms = 0.0;
    double candidate_instantiate_ms = 0.0;
};

GraphTiming time_graph(const std::vector<GraphArm>& arms,
                       const std::vector<cudaGraphNode_t>& projection_nodes,
                       const std::vector<cudaGraphNode_t>& select_nodes, cudaStream_t stream,
                       int reps, int sequences) {
    GraphTiming out;
    for (int warmup = 0; warmup < 5; ++warmup) {
        for (const auto& arm : arms) {
            apply_arm(arm, projection_nodes, select_nodes);
            check(cudaGraphLaunch(arm.exec, stream), "graph warmup launch");
        }
    }
    check(cudaStreamSynchronize(stream), "graph warmup sync");
    std::map<std::string, std::vector<double>> samples;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "graph event");
    check(cudaEventCreate(&stop), "graph event");
    for (int rep = 0; rep < reps; ++rep) {
        std::vector<std::size_t> order(arms.size());
        for (std::size_t index = 0; index < order.size(); ++index) { order[index] = index; }
        if (rep % 2 == 1) { std::reverse(order.begin(), order.end()); }
        std::rotate(order.begin(), order.begin() + (rep % static_cast<int>(order.size())),
                    order.end());
        for (int sequence = 0; sequence < sequences; ++sequence) {
            std::rotate(order.begin(), order.begin() + 1, order.end());
            for (const auto index : order) {
                const auto& arm = arms[index];
                apply_arm(arm, projection_nodes, select_nodes);
                check(cudaEventRecord(start, stream), "graph record");
                check(cudaGraphLaunch(arm.exec, stream), "graph launch");
                check(cudaEventRecord(stop, stream), "graph record");
                check(cudaStreamSynchronize(stream), "graph sync");
                float elapsed = 0.0F;
                check(cudaEventElapsedTime(&elapsed, start, stop), "graph elapsed");
                samples[arm.name].push_back(elapsed);
            }
        }
    }
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(stop);
    for (const auto& entry : samples) { out.arms[entry.first] = stats(entry.second); }
    return out;
}

// Dedicated execs whose node enable states are never touched: the clean full-graph comparison.
std::map<std::string, Stats> time_fixed(
    const std::vector<std::pair<std::string, cudaGraphExec_t>>& execs, cudaStream_t stream,
    int reps, int sequences) {
    for (int warmup = 0; warmup < 5; ++warmup) {
        for (const auto& entry : execs) {
            check(cudaGraphLaunch(entry.second, stream), "fixed warmup launch");
        }
    }
    check(cudaStreamSynchronize(stream), "fixed warmup sync");
    std::map<std::string, std::vector<double>> samples;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "fixed event");
    check(cudaEventCreate(&stop), "fixed event");
    for (int rep = 0; rep < reps; ++rep) {
        std::vector<std::size_t> order(execs.size());
        for (std::size_t index = 0; index < order.size(); ++index) { order[index] = index; }
        if (rep % 2 == 1) { std::reverse(order.begin(), order.end()); }
        for (int sequence = 0; sequence < sequences; ++sequence) {
            std::rotate(order.begin(), order.begin() + 1, order.end());
            for (const auto index : order) {
                check(cudaEventRecord(start, stream), "fixed record");
                check(cudaGraphLaunch(execs[index].second, stream), "fixed launch");
                check(cudaEventRecord(stop, stream), "fixed record");
                check(cudaStreamSynchronize(stream), "fixed sync");
                float elapsed = 0.0F;
                check(cudaEventElapsedTime(&elapsed, start, stop), "fixed elapsed");
                samples[execs[index].first].push_back(elapsed);
            }
        }
    }
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(stop);
    std::map<std::string, Stats> out;
    for (const auto& entry : samples) { out[entry.first] = stats(entry.second); }
    return out;
}

void run_probe(const Arguments& arguments) {
    const fs::path capture(arguments.capture);
    const auto params = read_params(capture);
    const auto hidden = static_cast<std::size_t>(params.hidden);
    const auto experts = static_cast<std::size_t>(params.experts);
    if (experts > static_cast<std::size_t>(kSelectThreads * kProbeSlotsPerLane)) {
        fail("the test-only warp top-8 is defined for experts <= 128");
    }
    const auto input_directory = capture / "inputs" / arguments.cell;
    if (!fs::exists(input_directory)) { fail("missing capture cell " + input_directory.string()); }

    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
    int clock_khz = 0;
    check(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0), "device clock");

    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");

    // Load the real 30-layer banks and tile the captured column deterministically to the requested
    // width (a timing shape, not a captured batch of that width).
    std::vector<Layer> layers;
    layers.reserve(30);
    for (std::uint32_t layer = 0; layer < 30; ++layer) {
        const auto captured = read_array<std::uint16_t>(
            input_directory / ("layer-" + std::to_string(layer) + ".residual.u16"));
        if (captured.size() % hidden != 0) { fail("captured residual is not whole columns"); }
        const auto captured_columns = captured.size() / hidden;
        if (captured_columns == 0) { fail("captured residual has no columns"); }
        std::vector<std::uint16_t> residual(static_cast<std::size_t>(arguments.columns) * hidden);
        for (int column = 0; column < arguments.columns; ++column) {
            const auto source = static_cast<std::size_t>(column) % captured_columns * hidden;
            std::copy_n(captured.begin() + static_cast<std::ptrdiff_t>(source), hidden,
                        residual.begin() + static_cast<std::ptrdiff_t>(column) * hidden);
        }
        const auto tensors = read_weights(capture, layer, params.hidden, params.experts);
        layers.emplace_back(arguments.columns, tensors, residual);
    }

    // 1. Eager production baseline: outputs and timing.
    for (auto& layer : layers) { layer.launch(params.eps, stream); }
    check(cudaStreamSynchronize(stream), "eager baseline sync");
    std::vector<LayerRun> eager;
    eager.reserve(layers.size());
    for (const auto& layer : layers) { eager.push_back(read_layer(layer, hidden, experts)); }
    const EagerTiming eager_timing =
        time_eager(layers, params.eps, stream, arguments.reps, arguments.sequences);

    // 2. Probe the warp top-8 on the exact production logits of every layer and column.
    std::size_t probe_ids_mismatch = 0;
    std::size_t probe_weights_mismatch = 0;
    std::size_t probe_error_mismatch = 0;
    DeviceBuffer probe_ids(static_cast<std::size_t>(arguments.columns) * kTopK * sizeof(std::uint32_t));
    DeviceBuffer probe_weights(static_cast<std::size_t>(arguments.columns) * kTopK * sizeof(float));
    DeviceBuffer probe_error(static_cast<std::size_t>(arguments.columns) * sizeof(std::int32_t));
    for (std::size_t index = 0; index < layers.size(); ++index) {
        probe_error.copy_from_host(eager[index].error.data(),
                                   eager[index].error.size() * sizeof(std::int32_t));
        const std::size_t shared_bytes = experts * sizeof(float);
        check(cudaFuncSetAttribute(warp_select_probe,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(shared_bytes)),
              "probe shared attribute");
        warp_select_probe<<<static_cast<unsigned>(arguments.columns), kSelectThreads, shared_bytes,
                            stream>>>(
            static_cast<const std::uint16_t*>(layers[index].per_expert.p),
            static_cast<std::int32_t>(experts),
            static_cast<const float*>(layers[index].logits.p),
            static_cast<std::uint32_t*>(probe_ids.p), static_cast<float*>(probe_weights.p),
            static_cast<std::int32_t*>(probe_error.p));
        check(cudaGetLastError(), "probe launch");
        check(cudaStreamSynchronize(stream), "probe sync");
        std::vector<std::uint32_t> ids(eager[index].ids.size());
        std::vector<float> weights(eager[index].weights.size());
        std::vector<std::int32_t> errors(eager[index].error.size());
        probe_ids.copy_to_host(ids.data(), ids.size() * sizeof(std::uint32_t));
        probe_weights.copy_to_host(weights.data(), weights.size() * sizeof(float));
        probe_error.copy_to_host(errors.data(), errors.size() * sizeof(std::int32_t));
        probe_ids_mismatch += compare_vectors(ids, eager[index].ids).count;
        probe_weights_mismatch += compare_vectors(weights, eager[index].weights).count;
        probe_error_mismatch += compare_vectors(errors, eager[index].error).count;
    }

    // The verbatim test-only selection copy must also reproduce the production outputs on the
    // exact captured logits; it is the reference arm the eager microbench compares against.
    std::size_t copy_ids_mismatch = 0;
    std::size_t copy_weights_mismatch = 0;
    std::size_t copy_error_mismatch = 0;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        probe_error.copy_from_host(eager[index].error.data(),
                                   eager[index].error.size() * sizeof(std::int32_t));
        production_select_copy<<<static_cast<unsigned>(arguments.columns), kSelectThreads,
                                 experts * sizeof(float), stream>>>(
            static_cast<const std::uint16_t*>(layers[index].per_expert.p),
            static_cast<std::int32_t>(experts),
            static_cast<const float*>(layers[index].logits.p),
            static_cast<std::uint32_t*>(probe_ids.p), static_cast<float*>(probe_weights.p),
            static_cast<std::int32_t*>(probe_error.p));
        check(cudaGetLastError(), "copy launch");
        check(cudaStreamSynchronize(stream), "copy sync");
        std::vector<std::uint32_t> ids(eager[index].ids.size());
        std::vector<float> weights(eager[index].weights.size());
        std::vector<std::int32_t> errors(eager[index].error.size());
        probe_ids.copy_to_host(ids.data(), ids.size() * sizeof(std::uint32_t));
        probe_weights.copy_to_host(weights.data(), weights.size() * sizeof(float));
        probe_error.copy_to_host(errors.data(), errors.size() * sizeof(std::int32_t));
        copy_ids_mismatch += compare_vectors(ids, eager[index].ids).count;
        copy_weights_mismatch += compare_vectors(weights, eager[index].weights).count;
        copy_error_mismatch += compare_vectors(errors, eager[index].error).count;
    }

    // 3. Capture the same 30 production launches into one graph and split it by node enablement.
    check(cudaStreamSynchronize(stream), "pre-capture sync");
    const double capture_begin = static_cast<double>(clock());
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture begin");
    for (auto& layer : layers) { layer.launch(params.eps, stream); }
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream, &graph), "capture end");
    std::size_t node_count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &node_count), "graph nodes");
    std::vector<cudaGraphNode_t> nodes(node_count);
    check(cudaGraphGetNodes(graph, nodes.data(), &node_count), "graph nodes");
    std::vector<cudaGraphNode_t> projection_nodes;
    std::vector<cudaGraphNode_t> select_nodes;
    for (const auto node : nodes) {
        cudaGraphNodeType type{};
        check(cudaGraphNodeGetType(node, &type), "node type");
        if (type != cudaGraphNodeTypeKernel) { continue; }
        cudaKernelNodeParams node_params{};
        check(cudaGraphKernelNodeGetParams(node, &node_params), "node params");
        if (node_params.blockDim.x == kSelectThreads) {
            select_nodes.push_back(node);
        } else {
            projection_nodes.push_back(node);
        }
    }
    if (projection_nodes.size() != 30 || select_nodes.size() != 30) {
        fail("captured router graph does not have 30 projection + 30 selection nodes");
    }
    cudaGraphExec_t baseline_exec = nullptr;
    check(cudaGraphInstantiate(&baseline_exec, graph, 0), "baseline instantiate");
    cudaGraphExec_t baseline_fixed = nullptr;
    check(cudaGraphInstantiate(&baseline_fixed, graph, 0), "baseline fixed instantiate");
    const double baseline_instantiate_ms =
        (static_cast<double>(clock()) - capture_begin) * 1000.0 / CLOCKS_PER_SEC;

    // A second exec with the verbatim selection copy proves that replacing the node's function
    // pointer is a real change of the executed kernel, and gives a same-mechanism control arm.
    const double copy_begin = static_cast<double>(clock());
    for (const auto node : select_nodes) {
        cudaKernelNodeParams node_params{};
        check(cudaGraphKernelNodeGetParams(node, &node_params), "select node params");
        node_params.func = reinterpret_cast<void*>(&production_select_copy);
        check(cudaGraphKernelNodeSetParams(node, &node_params), "copy node replace");
    }
    cudaGraphExec_t copy_exec = nullptr;
    check(cudaGraphInstantiate(&copy_exec, graph, 0), "copy instantiate");
    cudaGraphExec_t copy_fixed = nullptr;
    check(cudaGraphInstantiate(&copy_fixed, graph, 0), "copy fixed instantiate");
    const double copy_instantiate_ms =
        (static_cast<double>(clock()) - copy_begin) * 1000.0 / CLOCKS_PER_SEC;

    // Poison arm: replace the selection with a kernel that writes zero ids/weights. If the graph
    // still produces the baseline selection, the replacement did not take effect and every timing
    // comparison below is meaningless.
    for (const auto node : select_nodes) {
        cudaKernelNodeParams node_params{};
        check(cudaGraphKernelNodeGetParams(node, &node_params), "zero node params");
        node_params.func = reinterpret_cast<void*>(&zero_select_probe);
        check(cudaGraphKernelNodeSetParams(node, &node_params), "zero node replace");
    }
    cudaGraphExec_t zero_exec = nullptr;
    check(cudaGraphInstantiate(&zero_exec, graph, 0), "zero instantiate");
    check(cudaGraphLaunch(zero_exec, stream), "zero launch");
    check(cudaStreamSynchronize(stream), "zero sync");
    std::vector<std::uint32_t> poison_ids(static_cast<std::size_t>(arguments.columns) * kTopK);
    layers.front().ids.copy_to_host(poison_ids.data(), poison_ids.size() * sizeof(std::uint32_t));
    bool poison_all_zero = true;
    for (const auto value : poison_ids) { poison_all_zero = poison_all_zero && value == 0; }
    bool baseline_has_selection = false;
    for (const auto value : eager.front().ids) { baseline_has_selection = baseline_has_selection || value != 0; }
    const bool swap_verified = poison_all_zero && baseline_has_selection;
    check(cudaGraphExecDestroy(zero_exec), "zero exec destroy");

    // Install the test-only warp top-8 into the same graph's selection nodes (the already
    // instantiated baseline and copy execs are snapshots and keep their kernels).
    const double candidate_begin = static_cast<double>(clock());
    for (const auto node : select_nodes) {
        cudaKernelNodeParams node_params{};
        check(cudaGraphKernelNodeGetParams(node, &node_params), "select node params");
        node_params.func = reinterpret_cast<void*>(&warp_select_probe);
        check(cudaGraphKernelNodeSetParams(node, &node_params), "select node replace");
    }
    cudaGraphExec_t candidate_exec = nullptr;
    check(cudaGraphInstantiate(&candidate_exec, graph, 0), "candidate instantiate");
    cudaGraphExec_t candidate_fixed = nullptr;
    check(cudaGraphInstantiate(&candidate_fixed, graph, 0), "candidate fixed instantiate");
    const double candidate_instantiate_ms =
        (static_cast<double>(clock()) - candidate_begin) * 1000.0 / CLOCKS_PER_SEC;

    std::vector<GraphArm> arms{
        {"baseline_full", baseline_exec, false, false},
        {"baseline_projection", baseline_exec, true, false},
        {"baseline_select", baseline_exec, false, true},
        {"all_disabled", baseline_exec, true, true},
        {"copy_full", copy_exec, false, false},
        {"candidate_full", candidate_exec, false, false},
        {"candidate_select", candidate_exec, false, true},
    };
    const GraphTiming graph_timing = time_graph(arms, projection_nodes, select_nodes, stream,
                                                arguments.reps, arguments.sequences);
    const auto fixed_timing = time_fixed(
        {{"baseline_fixed", baseline_fixed},
         {"copy_fixed", copy_fixed},
         {"candidate_fixed", candidate_fixed}},
        stream, arguments.reps, arguments.sequences);

    // 4. Graph replay exactness: baseline graph vs eager, copy graph vs eager, candidate graph vs
    // eager. These dedicated execs were never node-toggled. The copy arm shares the replacement
    // mechanism with the candidate, so it also proves that a swapped exec reproduces the
    // production words.
    std::vector<LayerRun> baseline_graph;
    std::vector<LayerRun> copy_graph;
    std::vector<LayerRun> candidate_graph;
    check(cudaGraphLaunch(baseline_fixed, stream), "baseline graph verify launch");
    check(cudaStreamSynchronize(stream), "baseline graph verify sync");
    for (const auto& layer : layers) { baseline_graph.push_back(read_layer(layer, hidden, experts)); }
    check(cudaGraphLaunch(copy_fixed, stream), "copy graph verify launch");
    check(cudaStreamSynchronize(stream), "copy graph verify sync");
    for (const auto& layer : layers) { copy_graph.push_back(read_layer(layer, hidden, experts)); }
    check(cudaGraphLaunch(candidate_fixed, stream), "candidate graph verify launch");
    check(cudaStreamSynchronize(stream), "candidate graph verify sync");
    for (const auto& layer : layers) { candidate_graph.push_back(read_layer(layer, hidden, experts)); }

    std::size_t baseline_graph_mismatch = 0;
    std::size_t copy_graph_normalized_mismatch = 0;
    std::size_t copy_graph_logits_mismatch = 0;
    std::size_t copy_graph_ids_mismatch = 0;
    std::size_t copy_graph_weights_mismatch = 0;
    std::size_t copy_graph_error_mismatch = 0;
    std::size_t candidate_normalized_mismatch = 0;
    std::size_t candidate_logits_mismatch = 0;
    std::size_t candidate_ids_mismatch = 0;
    std::size_t candidate_weights_mismatch = 0;
    std::size_t candidate_error_mismatch = 0;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        baseline_graph_mismatch += compare_vectors(baseline_graph[index].normalized, eager[index].normalized).count;
        baseline_graph_mismatch += compare_vectors(baseline_graph[index].logits, eager[index].logits).count;
        baseline_graph_mismatch += compare_vectors(baseline_graph[index].ids, eager[index].ids).count;
        baseline_graph_mismatch += compare_vectors(baseline_graph[index].weights, eager[index].weights).count;
        baseline_graph_mismatch += compare_vectors(baseline_graph[index].error, eager[index].error).count;
        copy_graph_normalized_mismatch +=
            compare_vectors(copy_graph[index].normalized, eager[index].normalized).count;
        copy_graph_logits_mismatch += compare_vectors(copy_graph[index].logits, eager[index].logits).count;
        copy_graph_ids_mismatch += compare_vectors(copy_graph[index].ids, eager[index].ids).count;
        copy_graph_weights_mismatch +=
            compare_vectors(copy_graph[index].weights, eager[index].weights).count;
        copy_graph_error_mismatch += compare_vectors(copy_graph[index].error, eager[index].error).count;
        candidate_normalized_mismatch +=
            compare_vectors(candidate_graph[index].normalized, eager[index].normalized).count;
        candidate_logits_mismatch +=
            compare_vectors(candidate_graph[index].logits, eager[index].logits).count;
        candidate_ids_mismatch += compare_vectors(candidate_graph[index].ids, eager[index].ids).count;
        candidate_weights_mismatch +=
            compare_vectors(candidate_graph[index].weights, eager[index].weights).count;
        candidate_error_mismatch +=
            compare_vectors(candidate_graph[index].error, eager[index].error).count;
    }

    // 5. Crafted-logit fixtures: production select-only graph, probe, and the host contract.
    std::vector<std::string> fixture_failures;
    std::size_t fixture_cases = 0;
    for (const std::int32_t fixture_experts : {8, 64, 100, 128}) {
        SelectHarness harness = make_select_harness(fixture_experts, stream);
        const std::size_t shared_bytes = static_cast<std::size_t>(fixture_experts) * sizeof(float);
        check(cudaFuncSetAttribute(warp_select_probe,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(shared_bytes)),
              "fixture probe shared attribute");
        DeviceBuffer probe_ids(kTopK * sizeof(std::uint32_t));
        DeviceBuffer probe_weights(kTopK * sizeof(float));
        DeviceBuffer probe_error_buf(sizeof(std::int32_t));
        for (const auto& fixture : make_fixtures(fixture_experts)) {
            ++fixture_cases;
            const auto production = run_production_select(harness, fixture, stream);
            probe_error_buf.copy_from_host(&fixture.preset_error, sizeof(std::int32_t));
            warp_select_probe<<<1, kSelectThreads, shared_bytes, stream>>>(
                static_cast<const std::uint16_t*>(harness.per_expert.p), fixture_experts,
                static_cast<const float*>(harness.logits.p),
                static_cast<std::uint32_t*>(probe_ids.p), static_cast<float*>(probe_weights.p),
                static_cast<std::int32_t*>(probe_error_buf.p));
            check(cudaGetLastError(), "fixture probe launch");
            check(cudaStreamSynchronize(stream), "fixture probe sync");
            FixtureRun probe;
            probe.ids.resize(kTopK);
            probe.weights.resize(kTopK);
            probe_ids.copy_to_host(probe.ids.data(), probe.ids.size() * sizeof(std::uint32_t));
            probe_weights.copy_to_host(probe.weights.data(), probe.weights.size() * sizeof(float));
            probe_error_buf.copy_to_host(&probe.error, sizeof(std::int32_t));
            const auto host = host_select(fixture.logits, fixture.per_expert, fixture.preset_error);

            const auto probe_id_diff = compare_vectors(probe.ids, production.ids);
            const auto probe_weight_diff = compare_vectors(probe.weights, production.weights);
            std::int32_t probe_error_diff = probe.error != production.error ? 1 : 0;
            const bool host_ok =
                host.error == production.error &&
                std::equal(host.ids.begin(), host.ids.end(), production.ids.begin()) &&
                std::equal(host.weights.begin(), host.weights.end(), production.weights.begin(),
                           [](float a, float b) { return canon::f32_bits(a) == canon::f32_bits(b); });
            if (probe_id_diff.count != 0 || probe_weight_diff.count != 0 || probe_error_diff != 0 ||
                !host_ok) {
                std::string detail = "experts=" + std::to_string(fixture_experts) +
                                     " fixture=" + fixture.name +
                                     " probe_ids=" + std::to_string(probe_id_diff.count) +
                                     " probe_weights=" + std::to_string(probe_weight_diff.count) +
                                     " probe_error=" + std::to_string(probe_error_diff) +
                                     " err(prod/host/probe)=" + std::to_string(production.error) +
                                     "/" + std::to_string(host.error) + "/" +
                                     std::to_string(probe.error) +
                                     " id0(prod/host/probe)=" + std::to_string(production.ids[0]) +
                                     "/" + std::to_string(host.ids[0]) + "/" +
                                     std::to_string(probe.ids[0]) +
                                     " w0_bits(prod/host)=" +
                                     std::to_string(canon::f32_bits(production.weights[0]) & 0xFFFFU) +
                                     "/" + std::to_string(canon::f32_bits(host.weights[0]) & 0xFFFFU) +
                                     " host_match=" + (host_ok ? "1" : "0");
                fixture_failures.push_back(detail);
            }
        }
        check(cudaGraphExecDestroy(harness.exec), "fixture exec destroy");
        check(cudaGraphDestroy(harness.graph), "fixture graph destroy");
    }

    // 6. Eager repeated-launch microbench of the selection kernels on the real layer-0 logits: the
    // launch overhead is common to every arm, so the differences are the kernels' own execution.
    std::map<std::string, Stats> micro;
    {
        SelectHarness micro_harness = make_select_harness(static_cast<std::int32_t>(experts), stream);
        micro_harness.logits.copy_from_host(eager.front().logits.data(), experts * sizeof(float));
        std::vector<std::uint16_t> per_host(experts);
        layers.front().per_expert.copy_to_host(per_host.data(), per_host.size() * sizeof(std::uint16_t));
        micro_harness.per_expert.copy_from_host(per_host.data(), per_host.size() * sizeof(std::uint16_t));
        const std::int32_t zero_error = 0;
        micro_harness.error.copy_from_host(&zero_error, sizeof(zero_error));
        micro = time_kernels(micro_harness, static_cast<std::int32_t>(experts), stream, arguments.reps,
                             2000);
        micro["router_pair"] = time_router_pair(layers.front(), params.eps, stream, arguments.reps,
                                                2000);
        check(cudaGraphExecDestroy(micro_harness.exec), "micro exec destroy");
        check(cudaGraphDestroy(micro_harness.graph), "micro graph destroy");
    }

    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes, warp_select_probe), "probe attributes");

    // 6. Report.
    std::string report;
    report += "{\n";
    report += "  \"tag\": \"" + json_escape(arguments.tag) + "\",\n";
    report += "  \"cell\": \"" + json_escape(arguments.cell) + "\",\n";
    report += "  \"columns\": " + std::to_string(arguments.columns) + ",\n";
    report += "  \"hidden\": " + std::to_string(params.hidden) + ",\n";
    report += "  \"experts\": " + std::to_string(params.experts) + ",\n";
    report += "  \"device\": {\"name\": \"" + json_escape(properties.name) + "\", \"sms\": " +
              std::to_string(properties.multiProcessorCount) + ", \"clock_khz\": " +
              std::to_string(clock_khz) + "},\n";
    report += "  \"probe_kernel\": {\"regs\": " + std::to_string(attributes.numRegs) +
              ", \"local_bytes\": " + std::to_string(attributes.localSizeBytes) +
              ", \"shared_bytes\": " + std::to_string(attributes.sharedSizeBytes) + "},\n";
    report += "  \"exactness\": {\n";
    report += "    \"node_swap_verified\": " + std::string(swap_verified ? "1" : "0") + ",\n";
    report += "    \"probe_on_production_logits\": {\"ids_mismatch\": " +
              std::to_string(probe_ids_mismatch) + ", \"weights_mismatch\": " +
              std::to_string(probe_weights_mismatch) + ", \"error_mismatch\": " +
              std::to_string(probe_error_mismatch) + "},\n";
    report += "    \"copy_on_production_logits\": {\"ids_mismatch\": " +
              std::to_string(copy_ids_mismatch) + ", \"weights_mismatch\": " +
              std::to_string(copy_weights_mismatch) + ", \"error_mismatch\": " +
              std::to_string(copy_error_mismatch) + "},\n";
    report += "    \"baseline_graph_vs_eager_word_mismatch\": " +
              std::to_string(baseline_graph_mismatch) + ",\n";
    report += "    \"copy_graph_vs_eager\": {\"normalized\": " +
              std::to_string(copy_graph_normalized_mismatch) + ", \"logits\": " +
              std::to_string(copy_graph_logits_mismatch) + ", \"ids\": " +
              std::to_string(copy_graph_ids_mismatch) + ", \"weights\": " +
              std::to_string(copy_graph_weights_mismatch) + ", \"error\": " +
              std::to_string(copy_graph_error_mismatch) + "},\n";
    report += "    \"candidate_graph_vs_eager\": {\"normalized\": " +
              std::to_string(candidate_normalized_mismatch) + ", \"logits\": " +
              std::to_string(candidate_logits_mismatch) + ", \"ids\": " +
              std::to_string(candidate_ids_mismatch) + ", \"weights\": " +
              std::to_string(candidate_weights_mismatch) + ", \"error\": " +
              std::to_string(candidate_error_mismatch) + "},\n";
    report += "    \"fixture_cases\": " + std::to_string(fixture_cases) + ",\n";
    report += "    \"fixture_failures\": [";
    for (std::size_t index = 0; index < fixture_failures.size(); ++index) {
        report += "\"" + json_escape(fixture_failures[index]) + "\"";
        if (index + 1 != fixture_failures.size()) { report += ", "; }
    }
    report += "]\n";
    report += "  },\n";
    report += "  \"eager\": {\"reps\": " + std::to_string(eager_timing.reps) + ", \"sequences\": " +
              std::to_string(eager_timing.sequences) + ", \"total_30_layer_ms\": " +
              std::to_string(eager_timing.median) + ", \"min_layer_ms\": " +
              std::to_string(eager_timing.minimum) + ", \"max_layer_ms\": " +
              std::to_string(eager_timing.maximum) + "},\n";
    report += "  \"micro_us\": {\n";
    std::size_t micro_index = 0;
    for (const auto& entry : micro) {
        const auto& value = entry.second;
        report += "    \"" + json_escape(entry.first) + "\": {\"n\": " +
                  std::to_string(value.n) + ", \"median_us\": " + std::to_string(value.median) +
                  ", \"mean_us\": " + std::to_string(value.mean) + ", \"min_us\": " +
                  std::to_string(value.minimum) + ", \"max_us\": " + std::to_string(value.maximum) +
                  "}";
        report += (++micro_index == micro.size()) ? "\n" : ",\n";
    }
    report += "  },\n";
    report += "  \"graph\": {\n";
    report += "    \"instantiate_ms\": " + std::to_string(baseline_instantiate_ms) + ",\n";
    report += "    \"copy_instantiate_ms\": " + std::to_string(copy_instantiate_ms) + ",\n";
    report += "    \"candidate_instantiate_ms\": " + std::to_string(candidate_instantiate_ms) + ",\n";
    report += "    \"arms\": {\n";
    std::size_t arm_index = 0;
    for (const auto& entry : graph_timing.arms) {
        const auto& value = entry.second;
        report += "      \"" + json_escape(entry.first) + "\": {\"n\": " +
                  std::to_string(value.n) + ", \"median_ms\": " + std::to_string(value.median) +
                  ", \"mean_ms\": " + std::to_string(value.mean) + ", \"min_ms\": " +
                  std::to_string(value.minimum) + ", \"max_ms\": " + std::to_string(value.maximum) +
                  "}";
        report += (++arm_index == graph_timing.arms.size()) ? "\n" : ",\n";
    }
    report += "    }\n";
    report += "    ,\"fixed_arms\": {\n";
    std::size_t fixed_index = 0;
    for (const auto& entry : fixed_timing) {
        const auto& value = entry.second;
        report += "      \"" + json_escape(entry.first) + "\": {\"n\": " +
                  std::to_string(value.n) + ", \"median_ms\": " + std::to_string(value.median) +
                  ", \"mean_ms\": " + std::to_string(value.mean) + ", \"min_ms\": " +
                  std::to_string(value.minimum) + ", \"max_ms\": " + std::to_string(value.maximum) +
                  "}";
        report += (++fixed_index == fixed_timing.size()) ? "\n" : ",\n";
    }
    report += "    }\n";
    report += "  }\n";
    report += "}\n";
    write_text(arguments.out, report);

    std::cout << "probe " << arguments.tag << " cell=" << arguments.cell
              << " columns=" << arguments.columns << " eager_30_layer_ms=" << eager_timing.median;
    for (const auto& entry : graph_timing.arms) {
        std::cout << " " << entry.first << "=" << entry.second.median;
    }
    for (const auto& entry : fixed_timing) {
        std::cout << " " << entry.first << "=" << entry.second.median;
    }
    std::cout << " swap=" << (swap_verified ? 1 : 0);
    for (const auto& entry : micro) {
        std::cout << " " << entry.first << "_us=" << entry.second.median;
    }
    std::cout << " probe_mismatch="
              << (probe_ids_mismatch + probe_weights_mismatch + probe_error_mismatch +
                  copy_ids_mismatch + copy_weights_mismatch + copy_error_mismatch +
                  baseline_graph_mismatch + copy_graph_normalized_mismatch +
                  copy_graph_logits_mismatch + copy_graph_ids_mismatch +
                  copy_graph_weights_mismatch + copy_graph_error_mismatch +
                  candidate_normalized_mismatch + candidate_logits_mismatch +
                  candidate_ids_mismatch + candidate_weights_mismatch + candidate_error_mismatch)
              << " fixtures_failed=" << fixture_failures.size() << "\n";

    (void)cudaGraphExecDestroy(baseline_exec);
    (void)cudaGraphExecDestroy(copy_exec);
    (void)cudaGraphExecDestroy(candidate_exec);
    (void)cudaGraphExecDestroy(baseline_fixed);
    (void)cudaGraphExecDestroy(copy_fixed);
    (void)cudaGraphExecDestroy(candidate_fixed);
    (void)cudaGraphDestroy(graph);
    (void)cudaStreamDestroy(stream);

    const std::size_t mismatches =
        probe_ids_mismatch + probe_weights_mismatch + probe_error_mismatch + copy_ids_mismatch +
        copy_weights_mismatch + copy_error_mismatch + baseline_graph_mismatch +
        copy_graph_normalized_mismatch + copy_graph_logits_mismatch + copy_graph_ids_mismatch +
        copy_graph_weights_mismatch + copy_graph_error_mismatch + candidate_normalized_mismatch +
        candidate_logits_mismatch + candidate_ids_mismatch + candidate_weights_mismatch +
        candidate_error_mismatch;
    if (mismatches != 0 || !fixture_failures.empty() || !swap_verified) {
        fail("bit-exactness gate failed");
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { return usage(); }
    try {
        const std::string mode = argv[1];
        if (mode != "probe") { return usage(); }
        const auto args = parse_arguments(argc, argv, 2);
        Arguments arguments;
        arguments.capture = required(args, "capture");
        arguments.cell = required(args, "cell");
        arguments.out = required(args, "out");
        if (args.count("columns") != 0) { arguments.columns = std::stoi(args.at("columns")); }
        if (args.count("reps") != 0) { arguments.reps = std::stoi(args.at("reps")); }
        if (args.count("sequences") != 0) {
            arguments.sequences = std::stoi(args.at("sequences"));
        }
        if (args.count("tag") != 0) { arguments.tag = args.at("tag"); }
        if (arguments.columns <= 0 || arguments.reps <= 0 || arguments.sequences <= 0) {
            fail("columns/reps/sequences must be positive");
        }
        run_probe(arguments);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "router_latency_probe: " << error.what() << "\n";
        return 2;
    }
}
