// Candidate B dev harness for the Gemma 4 26B-A4B routed expert prefill: real expert-dispatch
// capture through the scoring stage/route observers, old/new byte replay of the stock per-column
// dispatch against the route-grouped exact-integer dispatch, and CUDA-event kernel spans on the
// captured routes. This is a TEST/DIAGNOSTIC binary, not a production route.
//
// Modes:
//   capture  Scores pinned tokens and captures every layer's real `expert_input`, routing ids and
//            (for reference) expert_outputs of the first prefill chunk.
//   replay   Runs the stock and route-grouped dispatches on the captured expert_input/ids over a
//            synthetic bank of the captured geometry and compares every expert output byte.
//   bench    Times the stock and route-grouped dispatches on the captured inputs with CUDA events
//            (evidence of cost; not a counter measurement of occupancy or bandwidth).
//
// No argument: skip (77), so the CTest entry is a no-op unless driven explicitly.
//
// Usage examples (paths are evidence-root relative):
//   test_expert_candidate_b.exe capture --artifact A --out D --name general --tokens ids.txt
//       --prefill-chunk 128
//   test_expert_candidate_b.exe replay --capture D --out O
//   test_expert_candidate_b.exe bench --capture D --cell general-w128 --out B.json --reps 3
//       --sequences 10 --route both

#include "core/device.h"
#include "core/weight_view.h"
#include "infernix/engine.h"
#include "models/gemma4/execution/gpu_expert.h"
#include "ops/common/canonical_math.h"
#include "ops/gemma4_moe/moe_block.h"
#include "ops/gemma4_moe/rowsplit_a16_expert.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
namespace gpuops = infernix::ops::gemma4_moe;
namespace canon = infernix::ops::canon;
namespace gpu = infernix::models::gemma4::gpu;
namespace fs = std::filesystem;

using Shape = std::array<std::uint64_t, 3>;

constexpr std::int32_t kSlots = gpuops::kRouterTopK;

[[noreturn]] void fail(const std::string& detail) {
    throw std::runtime_error("expert candidate B: " + detail);
}

void require(bool condition, const std::string& detail) {
    if (!condition) { fail(detail); }
}

void check(cudaError_t status, const std::string& detail) {
    if (status != cudaSuccess) {
        fail(detail + ": " + cudaGetErrorString(status));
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
    stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!stream || static_cast<std::uint64_t>(stream.gcount()) != size) {
        fail("short read of " + path.string());
    }
    return bytes;
}

template <class T>
std::vector<T> read_array(const fs::path& path) {
    const auto bytes = read_bytes(path);
    if (bytes.size() % sizeof(T) != 0) { fail("not a multiple of element size: " + path.string()); }
    std::vector<T> values(bytes.size() / sizeof(T));
    if (!values.empty()) { std::memcpy(values.data(), bytes.data(), bytes.size()); }
    return values;
}

void write_file(const fs::path& path, const void* data, std::size_t bytes) {
    fs::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) { fail("cannot open for write: " + path.string()); }
    if (bytes != 0) {
        stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    }
    if (!stream) { fail("cannot write: " + path.string()); }
}

template <class T>
void write_array(const fs::path& path, const std::vector<T>& values) {
    write_file(path, values.data(), values.size() * sizeof(T));
}

std::vector<TokenId> read_tokens(const fs::path& path) {
    std::ifstream stream(path);
    if (!stream) { fail("cannot open token list " + path.string()); }
    std::vector<TokenId> tokens;
    std::string text;
    while (stream >> text) {
        if (text == "," || text.empty()) { continue; }
        std::size_t used = 0;
        const auto value = std::stoull(text, &used, 10);
        if (used != text.size()) { fail("token list has a non-integer entry: " + text); }
        tokens.push_back(static_cast<TokenId>(value));
    }
    if (tokens.empty()) { fail("token list is empty: " + path.string()); }
    return tokens;
}

std::uint64_t fnv64(std::span<const std::byte> bytes, std::uint64_t seed = 1469598103934665603ULL) {
    for (const auto value : bytes) {
        seed ^= static_cast<std::uint64_t>(value);
        seed *= 1099511628211ULL;
        seed ^= seed >> 29;
    }
    return seed;
}

template <class T>
std::uint64_t hash_array(const std::vector<T>& values) {
    return fnv64(std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(values.data()), values.size() * sizeof(T)));
}

std::string hex64(std::uint64_t value) {
    char text[19];
    std::snprintf(text, sizeof(text), "0x%016llx", static_cast<unsigned long long>(value));
    return text;
}

// ---------------------------------------------------------------------------------------------
// Synthetic bank of the captured geometry (the capture does not need the artifact's bank bytes; the
// replay compares two kernels over the same bytes, and the full-model gate covers the real bank).

void store_u16_le(std::byte* data, std::uint16_t word) {
    data[0] = std::byte(word & 0xFFU);
    data[1] = std::byte((word >> 8) & 0xFFU);
}

constexpr std::array<std::uint16_t, 12> kScaleWords{
    0x0001U, 0x0200U, 0x03FFU, 0x0400U, 0x0801U, 0x0C00U,
    0x1000U, 0x1401U, 0x1800U, 0x1C00U, 0x2000U, 0x2800U,
};

std::vector<std::byte> build_bank(const Gemma4ExpertBankGeometry& geometry, std::uint32_t seed) {
    std::vector<std::byte> bank(geometry.payload_bytes(), std::byte{0});
    const auto fill = [&](std::uint64_t expert, const RowSplitMatrixPlan& plan,
                          std::uint64_t offset, std::uint32_t kind) {
        const std::uint64_t logical = plan.k / geometry.group_size;
        std::byte* matrix = bank.data() + geometry.record_offset(expert) + offset;
        for (std::uint64_t row = 0; row < plan.n; ++row) {
            for (std::uint64_t group = 0; group < logical; ++group) {
                std::byte* base =
                    matrix + row * plan.base_row_bytes + group * plan.base_bytes_per_group;
                for (std::uint64_t i = 0; i < plan.base_bytes_per_group; ++i) {
                    const std::uint32_t mixed = static_cast<std::uint32_t>(
                        seed * 2654435761U + static_cast<std::uint32_t>(expert) * 40503U +
                        static_cast<std::uint32_t>(row) * 2246822519U +
                        static_cast<std::uint32_t>(group) * 3266489917U + kind * 668265263U +
                        static_cast<std::uint32_t>(i) * 374761393U);
                    base[i] = std::byte((mixed >> 13) ^ (mixed * 31U));
                }
                if (plan.high_bytes_per_group != 0) {
                    std::byte* high_base = matrix + plan.high_offset + row * plan.high_row_bytes +
                                           group * plan.high_bytes_per_group;
                    for (std::uint64_t i = 0; i < plan.high_bytes_per_group; ++i) {
                        const std::uint32_t mixed = static_cast<std::uint32_t>(
                            seed * 7919U + static_cast<std::uint32_t>(expert) * 104729U +
                            static_cast<std::uint32_t>(row) * 1299709U +
                            static_cast<std::uint32_t>(group) * 15485863U + kind * 32452843U +
                            static_cast<std::uint32_t>(i) * 49979687U);
                        high_base[i] = std::byte((mixed >> 11) ^ (mixed * 17U));
                    }
                }
                const std::uint16_t scale =
                    kScaleWords[(seed + expert * 9U + row * 7U + group * 5U + kind * 3U) %
                                kScaleWords.size()];
                store_u16_le(matrix + plan.scale_offset + row * plan.scale_row_bytes + group * 2,
                             scale);
            }
        }
    };
    for (std::uint64_t expert = 0; expert < geometry.experts; ++expert) {
        fill(expert, geometry.gate, 0, 1);
        fill(expert, geometry.up, geometry.gate.payload_bytes, 2);
        fill(expert, geometry.down, geometry.down_offset(), 3);
    }
    return bank;
}

QType parse_format(const std::string& text) {
    if (text == "q4_g64") { return QType::Q4_G64_FP16; }
    if (text == "q4_g32") { return QType::Q4_G32_FP16; }
    if (text == "q5_g64") { return QType::Q5_G64_FP16; }
    fail("unknown bank format " + text);
}

// ---------------------------------------------------------------------------------------------
// Capture mode.

struct CaptureManifest {
    std::string name;
    std::int32_t columns = 0;
    std::uint64_t hidden = 0;
    std::int32_t experts = 0;
    std::int32_t layers = 0;
};

CaptureManifest read_manifest(const fs::path& root) {
    std::ifstream stream(root / "manifest.txt");
    if (!stream) { fail("missing " + (root / "manifest.txt").string()); }
    CaptureManifest manifest;
    std::string key;
    while (stream >> key) {
        if (key == "name") { stream >> manifest.name; }
        else if (key == "columns") { stream >> manifest.columns; }
        else if (key == "hidden") { stream >> manifest.hidden; }
        else if (key == "experts") { stream >> manifest.experts; }
        else if (key == "layers") { stream >> manifest.layers; }
        else { std::string ignored; stream >> ignored; }
    }
    if (manifest.columns <= 0 || manifest.hidden == 0 || manifest.experts <= 0 ||
        manifest.layers <= 0) {
        fail("incomplete capture manifest");
    }
    return manifest;
}

void capture(const fs::path& artifact_path, const fs::path& out, const std::string& name,
             const fs::path& tokens_path, std::int32_t prefill_chunk) {
    const auto tokens = read_tokens(tokens_path);
    if (tokens.size() < 3) { fail("capture needs at least three tokens"); }
    const auto first_target =
        static_cast<std::uint32_t>(std::min<std::size_t>(static_cast<std::size_t>(prefill_chunk),
                                                         tokens.size() - 1));

    EngineOptions options;
    options.artifact_path = artifact_path;
    options.purpose = EnginePurpose::CausalScoring;
    options.max_context = 2048;
    options.prefill_chunk = prefill_chunk;
    options.kv_capacity = KvCapacityPolicy::explicit_capacity(2048);
    options.context_cache.enabled = false;
    options.kv_cache = KvCacheStorage::BFloat16;
    options.gemma4_qk = ops::Gemma4QkMode::BFloat16;
    options.gemma4_sliding_kv = KvCacheStorage::BFloat16;
    options.logits_dtype = LogitsDtype::BF16;
    options.speculative.backend_auto = false;
    options.speculative.backend = SpeculativeBackend::None;
    options.use_cuda_graph = false;

    Engine engine(options);
    std::vector<std::vector<std::uint16_t>> expert_input;
    std::vector<std::vector<std::uint16_t>> expert_outputs;
    std::vector<std::vector<std::uint32_t>> ids;
    std::vector<bool> seen;
    std::int32_t columns = 0;
    std::uint64_t hidden = 0;
    std::int32_t experts = 0;

    ScoreOptions selection;
    selection.stage_full_columns = true;
    selection.stage_capture_position = 0;
    selection.route_observer = [&](std::uint32_t layer, std::uint32_t observed_experts,
                                   std::span<const std::uint32_t> observed_ids,
                                   std::uint32_t observed_columns) {
        if (observed_columns == 0 || observed_ids.size() != observed_columns * kSlots) {
            fail("route observer returned an inconsistent id array");
        }
        if (layer >= 64) { fail("route observer layer is out of range"); }
        if (ids.size() <= layer) { ids.resize(layer + 1); }
        if (ids[layer].empty()) { // the first call is the captured prefill chunk
            ids[layer].assign(observed_ids.begin(), observed_ids.end());
            columns = static_cast<std::int32_t>(observed_columns);
            experts = static_cast<std::int32_t>(observed_experts);
        }
    };
    selection.stage_observer = [&](std::uint32_t layer, std::string_view stage,
                                   std::span<const float> values) {
        if (stage != "expert_input" && stage != "expert_outputs") { return; }
        if (layer >= 64) { fail("stage observer layer is out of range"); }
        if (expert_input.size() <= layer) {
            expert_input.resize(layer + 1);
            expert_outputs.resize(layer + 1);
            seen.resize(layer + 1, false);
        }
        std::vector<std::uint16_t> words(values.size());
        for (std::size_t index = 0; index < values.size(); ++index) {
            const auto bits = canon::f32_bits(values[index]);
            if ((bits & 0xFFFFU) != 0) { fail("stage value is not an exact BF16 widening"); }
            words[index] = static_cast<std::uint16_t>(bits >> 16);
        }
        if (stage == "expert_input") {
            expert_input[layer] = std::move(words);
            seen[layer] = true;
        } else {
            expert_outputs[layer] = std::move(words);
        }
    };
    (void)engine.score_tokens(tokens, first_target, std::move(selection));

    std::int32_t layers = 0;
    for (std::size_t layer = 0; layer < expert_input.size(); ++layer) {
        if (!seen[layer] || expert_input[layer].empty() || expert_outputs[layer].empty() ||
            ids[layer].empty()) {
            fail("a layer was not captured");
        }
        ++layers;
    }
    if (layers == 0 || columns == 0) { fail("capture produced no MoE layer"); }
    hidden = expert_input[0].size() / static_cast<std::size_t>(columns);
    if (hidden * static_cast<std::size_t>(columns) != expert_input[0].size() ||
        expert_outputs[0].size() != hidden * kSlots * static_cast<std::size_t>(columns)) {
        fail("captured tensor sizes disagree with the hidden width");
    }
    fs::create_directories(out);
    CaptureManifest manifest;
    manifest.name = name;
    manifest.columns = columns;
    manifest.hidden = hidden;
    manifest.experts = experts;
    manifest.layers = layers;
    for (std::int32_t layer = 0; layer < layers; ++layer) {
        const auto prefix = "layer-" + std::to_string(layer);
        write_array(out / (prefix + ".expert_input.u16"), expert_input[layer]);
        write_array(out / (prefix + ".ids.u32"), ids[layer]);
        write_array(out / (prefix + ".expert_outputs.u16"), expert_outputs[layer]);
    }
    std::string text;
    text += "name " + name + "\n";
    text += "columns " + std::to_string(columns) + "\n";
    text += "hidden " + std::to_string(hidden) + "\n";
    text += "experts " + std::to_string(experts) + "\n";
    text += "slots " + std::to_string(kSlots) + "\n";
    text += "layers " + std::to_string(layers) + "\n";
    text += "prefill_chunk " + std::to_string(prefill_chunk) + "\n";
    text += "first_target " + std::to_string(first_target) + "\n";
    text += "tokens " + std::to_string(tokens.size()) + "\n";
    text += "expert_input_hash " + hex64(hash_array(expert_input[0])) + "\n";
    text += "expert_outputs_hash " + hex64(hash_array(expert_outputs[0])) + "\n";
    write_file(out / "manifest.txt", text.data(), text.size());
    std::cout << "captured " << name << " width " << columns << " hidden " << hidden << " layers "
              << layers << "\n";
}

// ---------------------------------------------------------------------------------------------
// Device execution of one dispatch.

struct LayerInputs {
    std::vector<std::uint16_t> input;
    std::vector<std::uint32_t> ids;
};

std::vector<LayerInputs> read_layer_inputs(const fs::path& root, const CaptureManifest& manifest) {
    std::vector<LayerInputs> layers;
    const auto directory = root;
    for (std::int32_t layer = 0; layer < manifest.layers; ++layer) {
        const auto prefix = "layer-" + std::to_string(layer);
        LayerInputs entry;
        entry.input = read_array<std::uint16_t>(directory / (prefix + ".expert_input.u16"));
        entry.ids = read_array<std::uint32_t>(directory / (prefix + ".ids.u32"));
        if (entry.input.size() != manifest.hidden * static_cast<std::size_t>(manifest.columns) ||
            entry.ids.size() != static_cast<std::size_t>(manifest.columns) * kSlots) {
            fail("captured layer sizes disagree with the manifest");
        }
        layers.push_back(std::move(entry));
    }
    return layers;
}

struct GeometryOptions {
    QType format = QType::Q4_G64_FP16;
    std::uint64_t intermediate = 704;
    std::uint32_t seed = 701U;
};

struct Scratch {
    DeviceBuffer x_encoded;
    DeviceBuffer x_exponent;
    DeviceBuffer middle_encoded;
    DeviceBuffer middle_exponent;
    DeviceBuffer middle;
    DeviceBuffer expert_outputs;
    DeviceBuffer offsets;
    DeviceBuffer pairs;
};

class Runner {
public:
    Runner(const CaptureManifest& manifest, const GeometryOptions& options)
        : manifest_(manifest) {
        geometry_ = gemma4_expert_bank_geometry(
            options.format, Shape{static_cast<std::uint64_t>(manifest.experts), manifest.hidden,
                                  options.intermediate});
        bank_host_ = build_bank(geometry_, options.seed);
        bank_ = DeviceBuffer(bank_host_.size());
        bank_.copy_from_host(bank_host_.data(), bank_host_.size());
        const std::size_t columns = static_cast<std::size_t>(manifest.columns);
        scratch_.x_encoded = DeviceBuffer(columns * geometry_.hidden * sizeof(std::int32_t));
        scratch_.x_exponent = DeviceBuffer(columns * sizeof(std::int32_t));
        scratch_.middle_encoded = DeviceBuffer(columns * kSlots * geometry_.intermediate *
                                               sizeof(std::int32_t));
        scratch_.middle_exponent = DeviceBuffer(columns * kSlots * sizeof(std::int32_t));
        scratch_.middle = DeviceBuffer(columns * kSlots * geometry_.intermediate * sizeof(std::uint16_t));
        scratch_.expert_outputs = DeviceBuffer(columns * kSlots * geometry_.hidden * sizeof(std::uint16_t));
        scratch_.offsets = DeviceBuffer((geometry_.experts + 1) * sizeof(std::int32_t));
        scratch_.pairs = DeviceBuffer(columns * kSlots * sizeof(std::int32_t));
        error_ = DeviceBuffer(columns * sizeof(std::int32_t));
        for (std::int32_t layer = 0; layer < manifest.layers; ++layer) {
            inputs_.push_back(DeviceBuffer(columns * geometry_.hidden * sizeof(std::uint16_t)));
            ids_.push_back(DeviceBuffer(columns * kSlots * sizeof(std::uint32_t)));
        }
    }

    void upload(const std::vector<LayerInputs>& layers) {
        require(layers.size() == inputs_.size(), "captured layer count disagrees");
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            inputs_[layer].copy_from_host(layers[layer].input.data(),
                                          layers[layer].input.size() * sizeof(std::uint16_t));
            ids_[layer].copy_from_host(layers[layer].ids.data(),
                                       layers[layer].ids.size() * sizeof(std::uint32_t));
        }
    }

    void launch(std::size_t layer, bool grouped, cudaStream_t stream) {
        auto scratch = dispatch_scratch();
        const auto expert0 = gpu::device_expert(geometry_, bank_ptr(), 0);
        if (grouped) {
            gpuops::dispatch_grouped_launch(
                expert0, geometry_.record_stride, static_cast<std::uint32_t>(geometry_.experts),
                static_cast<const std::uint32_t*>(ids_[layer].p),
                static_cast<std::int32_t*>(error_.p),
                static_cast<const std::uint16_t*>(inputs_[layer].p), manifest_.columns, kSlots,
                scratch, group_scratch(), canon::GateFunction::kGegluTanh,
                gpuops::Traversal::k64, stream);
        } else {
            gpuops::dispatch_launch(
                expert0, geometry_.record_stride, static_cast<std::uint32_t>(geometry_.experts),
                static_cast<const std::uint32_t*>(ids_[layer].p),
                static_cast<std::int32_t*>(error_.p),
                static_cast<const std::uint16_t*>(inputs_[layer].p), manifest_.columns, kSlots,
                scratch, canon::GateFunction::kGegluTanh, gpuops::Traversal::k64, stream);
        }
    }

    [[nodiscard]] std::vector<std::uint16_t> outputs() const {
        return read<std::uint16_t>(scratch_.expert_outputs.p,
                                   static_cast<std::size_t>(manifest_.columns) * kSlots *
                                       geometry_.hidden);
    }
    [[nodiscard]] std::vector<std::uint16_t> middle() const {
        return read<std::uint16_t>(scratch_.middle.p,
                                   static_cast<std::size_t>(manifest_.columns) * kSlots *
                                       geometry_.intermediate);
    }
    [[nodiscard]] std::vector<std::int32_t> errors() const {
        return read<std::int32_t>(error_.p, static_cast<std::size_t>(manifest_.columns));
    }
    [[nodiscard]] const Gemma4ExpertBankGeometry& geometry() const noexcept { return geometry_; }

private:
    template <class T>
    static std::vector<T> read(const void* pointer, std::size_t count) {
        std::vector<T> values(count);
        if (count != 0) {
            check(cudaMemcpy(values.data(), pointer, count * sizeof(T), cudaMemcpyDeviceToHost),
                  "read back");
        }
        return values;
    }
    [[nodiscard]] const std::byte* bank_ptr() const {
        return static_cast<const std::byte*>(bank_.p);
    }
    [[nodiscard]] gpuops::DispatchScratch dispatch_scratch() const {
        gpuops::DispatchScratch scratch;
        scratch.x_encoded = static_cast<std::int32_t*>(scratch_.x_encoded.p);
        scratch.x_exponent = static_cast<std::int32_t*>(scratch_.x_exponent.p);
        scratch.middle_encoded = static_cast<std::int32_t*>(scratch_.middle_encoded.p);
        scratch.middle_exponent = static_cast<std::int32_t*>(scratch_.middle_exponent.p);
        scratch.middle = static_cast<std::uint16_t*>(scratch_.middle.p);
        scratch.expert_outputs = static_cast<std::uint16_t*>(scratch_.expert_outputs.p);
        return scratch;
    }
    [[nodiscard]] gpuops::GroupScratch group_scratch() const {
        gpuops::GroupScratch group;
        group.offsets = static_cast<std::int32_t*>(scratch_.offsets.p);
        group.pairs = static_cast<std::int32_t*>(scratch_.pairs.p);
        return group;
    }

    CaptureManifest manifest_;
    Gemma4ExpertBankGeometry geometry_;
    std::vector<std::byte> bank_host_;
    DeviceBuffer bank_;
    Scratch scratch_;
    DeviceBuffer error_;
    std::vector<DeviceBuffer> inputs_;
    std::vector<DeviceBuffer> ids_;
};

// ---------------------------------------------------------------------------------------------
// Replay mode.

void replay(const fs::path& capture_root, const fs::path& out) {
    const auto manifest = read_manifest(capture_root);
    const auto layers = read_layer_inputs(capture_root, manifest);
    GeometryOptions options;
    Runner runner(manifest, options);
    runner.upload(layers);
    cudaStream_t stream = nullptr;
    if (manifest.hidden == 0) { fail("empty capture"); }
    std::size_t checked = 0;
    for (std::int32_t layer = 0; layer < manifest.layers; ++layer) {
        runner.launch(static_cast<std::size_t>(layer), false, stream);
        check(cudaStreamSynchronize(stream), "stock dispatch synchronize");
        const auto stock_outputs = runner.outputs();
        const auto stock_middle = runner.middle();
        const auto stock_errors = runner.errors();
        runner.launch(static_cast<std::size_t>(layer), true, stream);
        check(cudaStreamSynchronize(stream), "grouped dispatch synchronize");
        const auto grouped_outputs = runner.outputs();
        const auto grouped_middle = runner.middle();
        const auto grouped_errors = runner.errors();
        runner.launch(static_cast<std::size_t>(layer), true, stream);
        check(cudaStreamSynchronize(stream), "grouped dispatch synchronize (repeat)");
        const auto repeat_outputs = runner.outputs();
        require(stock_errors == grouped_errors, "layer " + std::to_string(layer) +
                                                    ": the error word differs");
        require(stock_errors == runner.errors(), "layer " + std::to_string(layer) +
                                                     ": a repeated error word differs");
        for (std::size_t i = 0; i < stock_outputs.size(); ++i) {
            if (stock_outputs[i] != grouped_outputs[i] || stock_outputs[i] != repeat_outputs[i]) {
                fail("layer " + std::to_string(layer) + ": expert output " + std::to_string(i) +
                     " differs (stock 0x" + hex64(stock_outputs[i]) + ")");
            }
        }
        for (std::size_t i = 0; i < stock_middle.size(); ++i) {
            if (stock_middle[i] != grouped_middle[i]) {
                fail("layer " + std::to_string(layer) + ": GeGLU middle " + std::to_string(i) +
                     " differs");
            }
        }
        checked += stock_outputs.size() + stock_middle.size();
        std::cout << "replay layer " << layer << ": " << stock_outputs.size() << " outputs and "
                  << stock_middle.size() << " middle bytes equal; outputs "
                  << hex64(hash_array(stock_outputs)) << ", middle "
                  << hex64(hash_array(stock_middle)) << "\n";
    }
    std::string text;
    text += "capture " + capture_root.string() + "\n";
    text += "layers " + std::to_string(manifest.layers) + "\n";
    text += "columns " + std::to_string(manifest.columns) + "\n";
    text += "checked_values " + std::to_string(checked) + "\n";
    text += "mismatches 0\n";
    write_file(out / "replay.json", text.data(), text.size());
    std::cout << "replay: " << checked << " values equal, 0 mismatches\n";
}

// ---------------------------------------------------------------------------------------------
// Bench mode.

struct Timing {
    std::vector<double> per_layer_ms;
    double sequence_ms = 0.0;
};

Timing time_route(Runner& runner, const std::vector<LayerInputs>& layers, bool grouped,
                  int warmup, int reps, int sequences) {
    cudaStream_t stream = nullptr;
    runner.upload(layers);
    for (int i = 0; i < warmup; ++i) {
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            runner.launch(layer, grouped, stream);
        }
        check(cudaStreamSynchronize(stream), "warmup synchronize");
    }
    std::vector<cudaEvent_t> starts(layers.size()), stops(layers.size());
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        check(cudaEventCreate(&starts[layer]), "event create");
        check(cudaEventCreate(&stops[layer]), "event create");
    }
    Timing timing;
    timing.per_layer_ms.assign(layers.size(), 0.0);
    for (int rep = 0; rep < reps; ++rep) {
        for (int sequence = 0; sequence < sequences; ++sequence) {
            double total = 0.0;
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                check(cudaEventRecord(starts[layer], stream), "event record");
                runner.launch(layer, grouped, stream);
                check(cudaEventRecord(stops[layer], stream), "event record");
            }
            check(cudaStreamSynchronize(stream), "bench synchronize");
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                float elapsed = 0.0F;
                check(cudaEventElapsedTime(&elapsed, starts[layer], stops[layer]),
                      "event elapsed");
                timing.per_layer_ms[layer] += elapsed;
                total += elapsed;
            }
            timing.sequence_ms += total;
        }
    }
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        timing.per_layer_ms[layer] /= static_cast<double>(reps * sequences);
        check(cudaEventDestroy(starts[layer]), "event destroy");
        check(cudaEventDestroy(stops[layer]), "event destroy");
    }
    timing.sequence_ms /= static_cast<double>(reps * sequences);
    return timing;
}

void bench(const fs::path& capture_root, const std::string& cell, const fs::path& out, int reps,
           int sequences, const std::string& route) {
    const auto manifest = read_manifest(capture_root);
    const auto layers = read_layer_inputs(capture_root, manifest);
    GeometryOptions options;
    Runner runner(manifest, options);
    require(route == "stock" || route == "grouped" || route == "both",
            "bench --route must be stock, grouped or both");
    const bool do_stock = route == "stock" || route == "both";
    const bool do_grouped = route == "grouped" || route == "both";
    std::string text;
    text += "{\n";
    text += "  \"schema\": \"infernix-gemma4-expert-candidate-b-bench/1\",\n";
    text += "  \"cell\": \"" + cell + "\",\n";
    text += "  \"columns\": " + std::to_string(manifest.columns) + ",\n";
    text += "  \"hidden\": " + std::to_string(manifest.hidden) + ",\n";
    text += "  \"experts\": " + std::to_string(manifest.experts) + ",\n";
    text += "  \"layers\": " + std::to_string(manifest.layers) + ",\n";
    text += "  \"format\": \"q4_g64\",\n";
    text += "  \"intermediate\": " + std::to_string(options.intermediate) + ",\n";
    text += "  \"reps\": " + std::to_string(reps) + ",\n";
    text += "  \"sequences\": " + std::to_string(sequences) + ",\n";
    std::vector<std::string> routes;
    if (do_stock) {
        const auto timing = time_route(runner, layers, false, 3, reps, sequences);
        std::string section = "  \"stock\": {\"sequence_ms\": " + std::to_string(timing.sequence_ms) +
                              ", \"per_layer_ms\": [";
        for (std::size_t i = 0; i < timing.per_layer_ms.size(); ++i) {
            section += (i == 0 ? "" : ", ") + std::to_string(timing.per_layer_ms[i]);
        }
        section += "]}";
        routes.push_back(std::move(section));
        std::cout << "bench " << cell << " stock: " << timing.sequence_ms << " ms / "
                  << layers.size() << " layers\n";
    }
    if (do_grouped) {
        const auto timing = time_route(runner, layers, true, 3, reps, sequences);
        std::string section =
            "  \"grouped\": {\"sequence_ms\": " + std::to_string(timing.sequence_ms) +
            ", \"per_layer_ms\": [";
        for (std::size_t i = 0; i < timing.per_layer_ms.size(); ++i) {
            section += (i == 0 ? "" : ", ") + std::to_string(timing.per_layer_ms[i]);
        }
        section += "]}";
        routes.push_back(std::move(section));
        std::cout << "bench " << cell << " grouped: " << timing.sequence_ms << " ms / "
                  << layers.size() << " layers\n";
    }
    for (std::size_t i = 0; i < routes.size(); ++i) {
        text += routes[i];
        text += i + 1 == routes.size() ? "\n" : ",\n";
    }
    text += "}\n";
    write_file(out, text.data(), text.size());
}

// ---------------------------------------------------------------------------------------------
// Argument parsing.

struct Args {
    std::string mode;
    fs::path artifact;
    fs::path capture;
    fs::path out;
    fs::path tokens;
    std::string name;
    std::string cell;
    std::string route = "both";
    std::int32_t prefill_chunk = 128;
    int reps = 3;
    int sequences = 10;
};

Args parse(int argc, char** argv) {
    Args args;
    if (argc < 2) { return args; }
    args.mode = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string option = argv[i];
        const auto value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { fail(std::string("missing value for ") + name); }
            return argv[++i];
        };
        if (option == "--artifact") { args.artifact = value("--artifact"); }
        else if (option == "--capture") { args.capture = value("--capture"); }
        else if (option == "--out") { args.out = value("--out"); }
        else if (option == "--tokens") { args.tokens = value("--tokens"); }
        else if (option == "--name") { args.name = value("--name"); }
        else if (option == "--cell") { args.cell = value("--cell"); }
        else if (option == "--route") { args.route = value("--route"); }
        else if (option == "--prefill-chunk") { args.prefill_chunk = std::stoi(value("--prefill-chunk")); }
        else if (option == "--reps") { args.reps = std::stoi(value("--reps")); }
        else if (option == "--sequences") { args.sequences = std::stoi(value("--sequences")); }
        else { fail("unknown argument " + option); }
    }
    return args;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto args = parse(argc, argv);
        if (args.mode.empty()) { return 77; } // registered CTest entry: no-op without arguments
        if (args.mode == "capture") {
            require(!args.artifact.empty() && !args.out.empty() && !args.tokens.empty() &&
                        !args.name.empty(),
                    "capture needs --artifact, --out, --name and --tokens");
            capture(args.artifact, args.out, args.name, args.tokens, args.prefill_chunk);
        } else if (args.mode == "replay") {
            require(!args.capture.empty() && !args.out.empty(), "replay needs --capture and --out");
            fs::create_directories(args.out);
            replay(args.capture, args.out);
        } else if (args.mode == "bench") {
            require(!args.capture.empty() && !args.out.empty() && !args.cell.empty(),
                    "bench needs --capture, --cell and --out");
            bench(args.capture, args.cell, args.out, args.reps, args.sequences, args.route);
        } else {
            fail("unknown mode " + args.mode);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "expert candidate B: " << error.what() << "\n";
        return 1;
    }
}
