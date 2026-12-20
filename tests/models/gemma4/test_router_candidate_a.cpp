// Candidate A dev harness for the Gemma 4 26B-A4B routed router.
//
// This is a TEST/DIAGNOSTIC binary, not a production route. It has four modes:
//
//   capture  Engine scoring with ScoreOptions::stage_observer captures the real
//            "post_attention_residual" (the router input) of every MoE layer for one width,
//            and extracts the real per-layer router tensors from the artifact.
//   model    Scores the pinned 512-token window and writes per-position full-precision hashes
//            (BF16 logit words and exact FP32 log-probability bits), so a model gate is not only
//            a rounded NLL.
//   replay   Runs the production router_launch on the captured real inputs and on deterministic
//            boundary/non-finite/tie fixtures, writing every output buffer for an old/new byte
//            diff. Built once from the pre-change kernel and once from the candidate kernel.
//   bench    Times the production router kernel on the captured real inputs with CUDA events
//            (evidence of cost; not a counter measurement of occupancy or bandwidth).
//
// No argument: skip (77), so the CTest entry is a no-op unless driven explicitly.
//
// Usage examples (paths are evidence-root relative):
//   test_router_candidate_a.exe capture --artifact A --out D --name general --tokens ids.txt
//       --mode prefill --first-target 128 --capture-position 0
//   test_router_candidate_a.exe capture --artifact A --out D --name general --tokens ids.txt
//       --mode decode
//   test_router_candidate_a.exe model --artifact A --out D --name general --tokens ids.txt
//   test_router_candidate_a.exe replay --capture D --out O
//   test_router_candidate_a.exe bench --capture D --cell general-w128 --out B.json --reps 3

#include "artifact/reader.h"
#include "artifact/schema.h"
#include "core/arena.h"
#include "infernix/engine.h"
#include "infernix/types.h"
#include "models/gemma4/reference/moe_reference.h"
#include "ops/common/canonical_math.h"
#include "ops/gemma4_moe/moe_block.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace infernix;
namespace gpuops = infernix::ops::gemma4_moe;
namespace canon = infernix::ops::canon;
namespace ref = infernix::models::gemma4::reference;
namespace fs = std::filesystem;

constexpr std::int32_t kTopK = gpuops::kRouterTopK;
constexpr std::uint64_t kDefaultHidden = 2816;
constexpr std::uint64_t kDefaultExperts = 128;
constexpr float kDefaultEps = 1e-6F;

[[noreturn]] void fail(const std::string& detail) {
    throw std::runtime_error("router candidate A: " + detail);
}

void require(bool condition, const std::string& detail) {
    if (!condition) { fail(detail); }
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

std::uint64_t fnv64_u16(const std::vector<std::uint16_t>& words) {
    return fnv64(std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(words.data()), words.size() * sizeof(std::uint16_t)));
}

std::string hex64(std::uint64_t value) {
    char text[19];
    std::snprintf(text, sizeof(text), "0x%016llx", static_cast<unsigned long long>(value));
    return text;
}

// ---------------------------------------------------------------------------------------------
// Artifact tensor extraction and manifest.

struct RouterTensors {
    std::uint64_t hidden = 0;
    std::uint64_t experts = 0;
    std::vector<std::uint16_t> projection;      // [experts, hidden]
    std::vector<std::uint16_t> scale;           // [hidden]
    std::vector<std::uint16_t> per_expert;      // [experts]
};

std::uint64_t shape_product(const artifact::Shape& shape) {
    std::uint64_t value = 1;
    for (const auto dimension : shape) { value *= dimension; }
    return value;
}

RouterTensors read_router_tensors(const artifact::Reader& reader, std::uint32_t layer) {
    const auto read_tensor = [&](const std::string& name) {
        const auto found = reader.directory().bindings.find(name);
        if (found == reader.directory().bindings.end()) { fail("missing artifact binding " + name); }
        if (found->second.parts.size() != 1) { fail(name + " is not one object"); }
        const auto handle = found->second.parts.front().object;
        const auto& object = reader.directory().tensor(handle);
        if (object.format != "bf16") { fail(name + " is not BF16"); }
        const auto bytes = reader.read_object(handle);
        if (bytes.size() != object.bytes || bytes.size() % 2 != 0) {
            fail(name + " has an inconsistent byte count");
        }
        std::vector<std::uint16_t> words(bytes.size() / 2);
        if (!words.empty()) { std::memcpy(words.data(), bytes.data(), bytes.size()); }
        return std::make_pair(object.shape, std::move(words));
    };
    const auto prefix = "text/layers/" + std::to_string(layer) + "/router/";
    auto [projection_shape, projection] = read_tensor(prefix + "proj");
    auto [scale_shape, scale] = read_tensor(prefix + "scale");
    auto [per_shape, per] = read_tensor(prefix + "per_expert_scale");
    if (projection_shape.size() != 2 || scale_shape.size() != 1 || per_shape.size() != 1) {
        fail("router tensor ranks are unexpected at layer " + std::to_string(layer));
    }
    RouterTensors out;
    out.hidden = scale_shape[0];
    out.experts = per_shape[0];
    if (projection_shape[0] != out.experts || projection_shape[1] != out.hidden ||
        projection.size() != out.experts * out.hidden || scale.size() != out.hidden ||
        per.size() != out.experts) {
        fail("router tensor shapes disagree at layer " + std::to_string(layer));
    }
    out.projection = std::move(projection);
    out.scale = std::move(scale);
    out.per_expert = std::move(per);
    return out;
}

void write_params(const fs::path& out, const RouterTensors& tensors) {
    std::string text;
    text += "hidden " + std::to_string(tensors.hidden) + "\n";
    text += "experts " + std::to_string(tensors.experts) + "\n";
    text += "eps_bits " + hex64(static_cast<std::uint64_t>(canon::f32_bits(kDefaultEps))) + "\n";
    write_file(out / "params.txt", text.data(), text.size());
}

void read_params(const fs::path& root, RouterTensors& tensors, float& eps) {
    std::ifstream stream(root / "params.txt");
    if (!stream) { fail("missing " + (root / "params.txt").string()); }
    std::string key;
    while (stream >> key) {
        if (key == "hidden") {
            stream >> tensors.hidden;
        } else if (key == "experts") {
            stream >> tensors.experts;
        } else if (key == "eps_bits") {
            std::string value;
            stream >> value;
            eps = std::bit_cast<float>(static_cast<std::uint32_t>(std::stoull(value, nullptr, 0)));
        } else {
            std::string ignored;
            stream >> ignored;
        }
    }
    if (tensors.hidden == 0 || tensors.experts == 0) { fail("incomplete params.txt"); }
}

void write_weights(const fs::path& out, std::uint32_t layer, const RouterTensors& tensors) {
    const auto directory = out / "weights";
    const auto prefix = "layer-" + std::to_string(layer);
    write_array(directory / (prefix + ".proj.u16"), tensors.projection);
    write_array(directory / (prefix + ".scale.u16"), tensors.scale);
    write_array(directory / (prefix + ".perexpert.u16"), tensors.per_expert);
}

RouterTensors read_weights(const fs::path& root, std::uint32_t layer, std::uint64_t hidden,
                           std::uint64_t experts) {
    const auto directory = root / "weights";
    const auto prefix = "layer-" + std::to_string(layer);
    RouterTensors out;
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
// GPU execution and buffer dump.

struct Fixture {
    std::string name;
    std::uint64_t hidden = kDefaultHidden;
    std::uint64_t experts = kDefaultExperts;
    std::vector<std::uint16_t> residual;  // columns*hidden
    std::vector<std::uint16_t> projection;
    std::vector<std::uint16_t> scale;
    std::vector<std::uint16_t> per_expert;
    float eps = kDefaultEps;
    std::int32_t columns = 1;
    // Device-side projection base offset in BF16 words; 1 makes the source 2-byte aligned only.
    std::uint64_t projection_offset_words = 0;
};


struct RouterRun {
    std::vector<float> normalized;
    std::vector<float> logits;
    std::vector<std::uint32_t> ids;
    std::vector<float> weights;
    std::vector<std::int32_t> error;
};

RouterRun run_router(const RouterTensors& tensors, const std::vector<std::uint16_t>& residual,
                     std::int32_t columns, float eps, cudaStream_t stream,
                     std::uint64_t projection_offset_words = 0) {
    require(columns > 0, "zero columns");
    require(residual.size() == tensors.hidden * static_cast<std::uint64_t>(columns),
            "residual size disagrees with hidden x columns");
    DeviceBuffer device_residual(residual.size() * sizeof(std::uint16_t));
    DeviceBuffer device_projection((tensors.projection.size() + projection_offset_words) *
                                   sizeof(std::uint16_t));
    DeviceBuffer device_scale(tensors.scale.size() * sizeof(std::uint16_t));
    DeviceBuffer device_per(tensors.per_expert.size() * sizeof(std::uint16_t));
    DeviceBuffer device_normalized(static_cast<std::size_t>(columns) * tensors.hidden * sizeof(float));
    DeviceBuffer device_logits(static_cast<std::size_t>(columns) * tensors.experts * sizeof(float));
    DeviceBuffer device_ids(static_cast<std::size_t>(columns) * kTopK * sizeof(std::uint32_t));
    DeviceBuffer device_weights(static_cast<std::size_t>(columns) * kTopK * sizeof(float));
    DeviceBuffer device_error(static_cast<std::size_t>(columns) * sizeof(std::int32_t));

    device_residual.copy_from_host(residual.data(), residual.size() * sizeof(std::uint16_t));
    device_projection.copy_from_host(tensors.projection.data(),
                                     tensors.projection.size() * sizeof(std::uint16_t),
                                     projection_offset_words * sizeof(std::uint16_t));
    device_scale.copy_from_host(tensors.scale.data(), tensors.scale.size() * sizeof(std::uint16_t));
    device_per.copy_from_host(tensors.per_expert.data(),
                              tensors.per_expert.size() * sizeof(std::uint16_t));
    device_error.fill(0);

    gpuops::RouterWeights weights;
    weights.projection = reinterpret_cast<const std::uint16_t*>(
        static_cast<const unsigned char*>(device_projection.p) +
        projection_offset_words * sizeof(std::uint16_t));
    weights.scale = static_cast<const std::uint16_t*>(device_scale.p);
    weights.per_expert_scale = static_cast<const std::uint16_t*>(device_per.p);
    weights.experts = static_cast<std::int32_t>(tensors.experts);
    weights.hidden = static_cast<std::int32_t>(tensors.hidden);
    gpuops::RouterScratch scratch;
    scratch.normalized = static_cast<float*>(device_normalized.p);
    scratch.logits = static_cast<float*>(device_logits.p);
    scratch.ids = static_cast<std::uint32_t*>(device_ids.p);
    scratch.weights = static_cast<float*>(device_weights.p);
    scratch.error = static_cast<std::int32_t*>(device_error.p);

    gpuops::router_launch(weights, static_cast<const std::uint16_t*>(device_residual.p), columns,
                          eps, scratch, stream);
    cudaStreamSynchronize(stream);

    RouterRun out;
    out.normalized.resize(static_cast<std::size_t>(columns) * tensors.hidden);
    out.logits.resize(static_cast<std::size_t>(columns) * tensors.experts);
    out.ids.resize(static_cast<std::size_t>(columns) * kTopK);
    out.weights.resize(static_cast<std::size_t>(columns) * kTopK);
    out.error.resize(static_cast<std::size_t>(columns));
    device_normalized.copy_to_host(out.normalized.data(), out.normalized.size() * sizeof(float));
    device_logits.copy_to_host(out.logits.data(), out.logits.size() * sizeof(float));
    device_ids.copy_to_host(out.ids.data(), out.ids.size() * sizeof(std::uint32_t));
    device_weights.copy_to_host(out.weights.data(), out.weights.size() * sizeof(float));
    device_error.copy_to_host(out.error.data(), out.error.size() * sizeof(std::int32_t));
    return out;
}

RouterRun run_router(const Fixture& fixture, cudaStream_t stream) {
    RouterTensors tensors;
    tensors.hidden = fixture.hidden;
    tensors.experts = fixture.experts;
    tensors.projection = fixture.projection;
    tensors.scale = fixture.scale;
    tensors.per_expert = fixture.per_expert;
    return run_router(tensors, fixture.residual, fixture.columns, fixture.eps, stream,
                      fixture.projection_offset_words);
}

void dump_run(const fs::path& directory, const RouterRun& run) {
    write_array(directory / "normalized.f32", run.normalized);
    write_array(directory / "logits.f32", run.logits);
    write_array(directory / "ids.u32", run.ids);
    write_array(directory / "weights.f32", run.weights);
    write_array(directory / "error.i32", run.error);
}

std::string run_summary(const RouterRun& run) {
    std::size_t errors = 0;
    for (const auto value : run.error) { errors += value != 0 ? 1 : 0; }
    return "normalized_fnv64=" + hex64(fnv64(std::span<const std::byte>(
               reinterpret_cast<const std::byte*>(run.normalized.data()),
               run.normalized.size() * sizeof(float)))) +
           " logits_fnv64=" + hex64(fnv64(std::span<const std::byte>(
               reinterpret_cast<const std::byte*>(run.logits.data()),
               run.logits.size() * sizeof(float)))) +
           " ids_fnv64=" + hex64(fnv64(std::span<const std::byte>(
               reinterpret_cast<const std::byte*>(run.ids.data()),
               run.ids.size() * sizeof(std::uint32_t)))) +
           " weights_fnv64=" + hex64(fnv64(std::span<const std::byte>(
               reinterpret_cast<const std::byte*>(run.weights.data()),
               run.weights.size() * sizeof(float)))) +
           " error_columns=" + std::to_string(errors);
}

// ---------------------------------------------------------------------------------------------
// Deterministic synthetic fixtures.

struct Lcg {
    std::uint64_t state = 0x243F6A8885A308D3ULL;
    std::uint64_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state >> 11;
    }
    float uniform(float low, float high) {
        return low + (high - low) * static_cast<float>(
                   static_cast<double>(next()) / static_cast<double>(1ULL << 53));
    }
    std::uint16_t bf16(float low, float high) {
        return canon::f32_to_bf16_rn(uniform(low, high));
    }
};

std::vector<std::uint16_t> random_bf16(std::size_t count, std::uint32_t seed, float low, float high) {
    Lcg lcg;
    lcg.state ^= static_cast<std::uint64_t>(seed) * 0x9E3779B97F4A7C15ULL;
    std::vector<std::uint16_t> out(count);
    for (auto& value : out) { value = lcg.bf16(low, high); }
    return out;
}

Fixture make_fixture(std::string name, std::uint64_t hidden, std::uint64_t experts,
                     std::int32_t columns, std::uint32_t seed) {
    Fixture fixture;
    fixture.name = std::move(name);
    fixture.hidden = hidden;
    fixture.experts = experts;
    fixture.columns = columns;
    fixture.projection = random_bf16(static_cast<std::size_t>(hidden * experts), seed + 1, -0.09F, 0.09F);
    fixture.scale = random_bf16(static_cast<std::size_t>(hidden), seed + 2, 0.5F, 1.5F);
    fixture.per_expert = random_bf16(static_cast<std::size_t>(experts), seed + 3, 0.5F, 1.5F);
    fixture.residual = random_bf16(static_cast<std::size_t>(hidden * columns), seed + 4, -1.0F, 1.0F);
    return fixture;
}

std::vector<Fixture> make_fixtures() {
    std::vector<Fixture> out;
    out.push_back(make_fixture("random-w1", kDefaultHidden, kDefaultExperts, 1, 11));
    out.push_back(make_fixture("random-w2", kDefaultHidden, kDefaultExperts, 2, 11));
    out.push_back(make_fixture("random-w3", kDefaultHidden, kDefaultExperts, 3, 11));
    out.push_back(make_fixture("random-w7", kDefaultHidden, kDefaultExperts, 7, 11));
    out.push_back(make_fixture("random-w8", kDefaultHidden, kDefaultExperts, 8, 11));
    out.push_back(make_fixture("random-w16", kDefaultHidden, kDefaultExperts, 16, 11));

    // Launch-geometry boundaries: 9 and 64 columns are the wide (single-group) route.
    out.push_back(make_fixture("random-w9", kDefaultHidden, kDefaultExperts, 9, 11));
    out.push_back(make_fixture("random-w64", kDefaultHidden, kDefaultExperts, 64, 11));

    // A hidden that is a multiple of eight but not of the 512-element tile: one full tile + 8 tail.
    out.push_back(make_fixture("tail-8", 520, kDefaultExperts, 1, 12));

    // Hidden not a multiple of eight: the scalar fallback on both sides.
    out.push_back(make_fixture("odd-hidden", 283, kDefaultExperts, 1, 13));

    // A partial last expert group (100 experts: groups 0..5 full, group 6 owns 4).
    out.push_back(make_fixture("partial-group-w1", kDefaultHidden, 100, 1, 14));
    out.push_back(make_fixture("partial-group-w3", kDefaultHidden, 100, 3, 14));

    // A projection base that is 2-byte aligned only: the scalar fallback, not the vector route.
    auto misaligned_w1 = make_fixture("misaligned-w1", kDefaultHidden, kDefaultExperts, 1, 15);
    misaligned_w1.projection_offset_words = 1;
    out.push_back(std::move(misaligned_w1));
    auto misaligned_w3 = make_fixture("misaligned-w3", kDefaultHidden, kDefaultExperts, 3, 15);
    misaligned_w3.projection_offset_words = 1;
    out.push_back(std::move(misaligned_w3));

    // Exact tie from a zero residual: every logit is +0, so ids are 0..7 by the lower-id rule.
    auto zero = make_fixture("tie-zero", kDefaultHidden, kDefaultExperts, 1, 21);
    std::fill(zero.residual.begin(), zero.residual.end(), 0);
    out.push_back(std::move(zero));
    auto zero_w3 = make_fixture("tie-zero-w3", kDefaultHidden, kDefaultExperts, 3, 21);
    std::fill(zero_w3.residual.begin(), zero_w3.residual.end(), 0);
    out.push_back(std::move(zero_w3));

    // Exact tie with NONZERO equal logits: every projection row is the same row.
    auto equal_rows = make_fixture("tie-equal-rows", kDefaultHidden, kDefaultExperts, 1, 22);
    for (std::uint64_t expert = 1; expert < equal_rows.experts; ++expert) {
        std::copy_n(equal_rows.projection.begin(), equal_rows.hidden,
                    equal_rows.projection.begin() + expert * equal_rows.hidden);
    }
    out.push_back(std::move(equal_rows));
    auto equal_rows_w8 = make_fixture("tie-equal-rows-w8", kDefaultHidden, kDefaultExperts, 8, 22);
    for (std::uint64_t expert = 1; expert < equal_rows_w8.experts; ++expert) {
        std::copy_n(equal_rows_w8.projection.begin(), equal_rows_w8.hidden,
                    equal_rows_w8.projection.begin() + expert * equal_rows_w8.hidden);
    }
    out.push_back(std::move(equal_rows_w8));

    // Negated residual: the selected set changes.
    auto negated = make_fixture("negated", kDefaultHidden, kDefaultExperts, 1, 23);
    for (auto& word : negated.residual) { word ^= 0x8000U; }
    out.push_back(std::move(negated));

    // Non-finite inputs: each takes the early fail-closed path (q and logits zeroed).
    auto bad_residual = make_fixture("bad-residual", kDefaultHidden, kDefaultExperts, 1, 24);
    bad_residual.residual[3] = 0x7FC0U;
    out.push_back(std::move(bad_residual));
    auto bad_residual_w3 = make_fixture("bad-residual-w3", kDefaultHidden, kDefaultExperts, 3, 24);
    bad_residual_w3.residual[3] = 0x7FC0U;
    out.push_back(std::move(bad_residual_w3));
    auto bad_residual_w8 = make_fixture("bad-residual-w8", kDefaultHidden, kDefaultExperts, 8, 24);
    bad_residual_w8.residual[3] = 0x7FC0U;
    out.push_back(std::move(bad_residual_w8));
    auto bad_scale = make_fixture("bad-scale", kDefaultHidden, kDefaultExperts, 1, 25);
    bad_scale.scale[7] = 0x7FC0U;
    out.push_back(std::move(bad_scale));
    auto bad_scale_w8 = make_fixture("bad-scale-w8", kDefaultHidden, kDefaultExperts, 8, 25);
    bad_scale_w8.scale[7] = 0x7FC0U;
    out.push_back(std::move(bad_scale_w8));
    auto bad_per = make_fixture("bad-per-expert", kDefaultHidden, kDefaultExperts, 1, 26);
    bad_per.per_expert[5] = 0x7FC0U;
    out.push_back(std::move(bad_per));
    auto bad_per_w3 = make_fixture("bad-per-expert-w3", kDefaultHidden, kDefaultExperts, 3, 26);
    bad_per_w3.per_expert[5] = 0x7FC0U;
    out.push_back(std::move(bad_per_w3));

    // Finite wide-exponent residual: the binary32 sum of squares overflows; fail closed.
    auto overflow = make_fixture("overflow-sum-squares", kDefaultHidden, kDefaultExperts, 1, 27);
    std::fill(overflow.residual.begin(), overflow.residual.end(), 0x7F7FU);
    out.push_back(std::move(overflow));

    // Finite q and projection whose product overflows binary32 at the real 2816/128 geometry:
    // scale is 256.0 (normalized*scale stays finite; q ~ 8 max) and every projection weight is
    // BF16 max, so the 2816-term dot product overflows. The logits-non-finite path zeroes
    // ids/weights and sets error 1 at widths 1/3/8.
    for (const std::int32_t width : {1, 3, 8}) {
        auto logit_overflow = make_fixture("logits-overflow-2816-w" + std::to_string(width),
                                           kDefaultHidden, kDefaultExperts, width, 30 + width);
        std::fill(logit_overflow.scale.begin(), logit_overflow.scale.end(), 0x4380U); // 256.0
        std::fill(logit_overflow.projection.begin(), logit_overflow.projection.end(), 0x7F7FU);
        std::fill(logit_overflow.per_expert.begin(), logit_overflow.per_expert.end(), 0x3F80U);
        out.push_back(std::move(logit_overflow));
    }

    // Finite q and projection whose product overflows binary32: the logits-non-finite path
    // (q and logits keep their computed values, ids/weights are zeroed, error is 1).
    Fixture logit_inf;
    logit_inf.name = "logits-non-finite";
    logit_inf.hidden = 1;
    logit_inf.experts = kDefaultExperts;
    logit_inf.columns = 1;
    logit_inf.residual = {0x3F80U};                       // 1.0
    logit_inf.scale = {0x7F7FU};                          // BF16 max
    logit_inf.per_expert.assign(kDefaultExperts, 0x3F80U); // 1.0
    logit_inf.projection.assign(kDefaultExperts, 0x7F7FU); // BF16 max: q*row overflows
    out.push_back(std::move(logit_inf));

    // Near-tie family at a small hidden: search deterministic draws for an 8th/9th probability
    // margin below 1e-5. The fixture is a diagnostic of route stability, not a relaxed gate.
    {
        constexpr std::uint64_t hidden = 256;
        constexpr std::uint64_t experts = 128;
        bool found = false;
        for (std::uint32_t attempt = 0; attempt < 4000 && !found; ++attempt) {
            auto candidate = make_fixture("near-tie", hidden, experts, 1, 1000 + attempt);
            const auto result = ref::router(
                ref::RouterWeights{candidate.projection, candidate.scale, candidate.per_expert},
                candidate.residual, candidate.eps);
            float maximum = -INFINITY;
            for (const auto value : result.logits) { maximum = value > maximum ? value : maximum; }
            float total = 0.0F;
            for (const auto value : result.logits) {
                total = canon::add_rn(total, canon::exp_c(canon::add_rn(value, -maximum)));
            }
            std::vector<float> probabilities(result.logits.size());
            for (std::size_t expert = 0; expert < result.logits.size(); ++expert) {
                probabilities[expert] = canon::div_rn(
                    canon::exp_c(canon::add_rn(result.logits[expert], -maximum)), total);
            }
            std::vector<float> sorted = probabilities;
            std::sort(sorted.begin(), sorted.end(), std::greater<float>());
            const float margin = sorted[7] - sorted[8];
            if (margin > 0.0F && margin < 1e-5F) {
                out.push_back(std::move(candidate));
                found = true;
            }
        }
        if (!found) {
            std::cerr << "note: no near-tie draw met the 1e-5 margin in 4000 attempts\n";
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Capture mode.

struct CaptureArgs {
    fs::path artifact;
    fs::path out;
    std::string name;
    fs::path tokens;
    std::string mode;
    std::uint32_t first_target = 0;
    std::uint32_t capture_position = 0;
};

void capture(const CaptureArgs& args) {
    const auto tokens = read_tokens(args.tokens);
    artifact::Reader reader(args.artifact);
    std::vector<RouterTensors> layers;
    for (std::uint32_t layer = 0; layer < 30; ++layer) {
        layers.push_back(read_router_tensors(reader, layer));
        if (layers.back().hidden != layers.front().hidden ||
            layers.back().experts != layers.front().experts) {
            fail("router geometry differs between layers");
        }
    }
    fs::create_directories(args.out);
    write_params(args.out, layers.front());
    for (std::uint32_t layer = 0; layer < layers.size(); ++layer) {
        write_weights(args.out, layer, layers[layer]);
    }

    std::uint32_t first_target = args.first_target;
    std::uint32_t capture_position = args.capture_position;
    if (args.mode == "prefill") {
        if (first_target == 0) { first_target = 128; }
        capture_position = 0;
        if (tokens.size() < static_cast<std::size_t>(first_target) + 1) {
            fail("prefill capture needs at least first_target+1 tokens");
        }
    } else if (args.mode == "decode") {
        if (tokens.size() < 3) { fail("decode capture needs a prompt plus two tokens"); }
        if (first_target == 0) { first_target = static_cast<std::uint32_t>(tokens.size() - 2); }
        capture_position = first_target; // the first single-column call after the prompt
        if (capture_position + 1 >= tokens.size()) {
            fail("decode capture position is not an input position");
        }
    } else {
        fail("capture mode must be prefill or decode");
    }

    EngineOptions options;
    options.artifact_path = args.artifact;
    options.purpose = EnginePurpose::CausalScoring;
    options.max_context = 2048;
    options.prefill_chunk = 128;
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
    const auto width = args.mode == "prefill" ? static_cast<std::int32_t>(first_target) : 1;
    const auto hidden = layers.front().hidden;
    const auto expected_bytes = static_cast<std::size_t>(width) * hidden * sizeof(std::uint16_t);

    std::vector<bool> seen(30, false);
    std::size_t captures = 0;
    ScoreOptions selection;
    selection.stage_full_columns = true;
    selection.stage_capture_position = capture_position;
    selection.stage_observer = [&](std::uint32_t layer, std::string_view stage,
                                   std::span<const float> values) {
        if (layer >= seen.size()) { fail("stage observer saw an unexpected layer"); }
        const auto cell = args.name + "-w" + std::to_string(width);
        const auto layer_name = "layer-" + std::to_string(layer);
        const auto engine_directory = args.out / "engine" / cell;
        const auto expected_columns = static_cast<std::size_t>(width);
        const auto hidden_words = static_cast<std::size_t>(hidden) * expected_columns;
        const auto expert_words = static_cast<std::size_t>(layers.front().experts) * expected_columns;
        const auto slot_words = static_cast<std::size_t>(kTopK) * expected_columns;
        if (stage == "router_normalized") {
            if (values.size() != hidden_words) { fail("router_normalized has an unexpected size"); }
            std::vector<float> floats(values.begin(), values.end());
            write_array(engine_directory / (layer_name + ".normalized.f32"), floats);
            return;
        }
        if (stage == "router_logits") {
            if (values.size() != expert_words) { fail("router_logits has an unexpected size"); }
            std::vector<float> floats(values.begin(), values.end());
            write_array(engine_directory / (layer_name + ".logits.f32"), floats);
            return;
        }
        if (stage == "router_weights") {
            if (values.size() != slot_words) { fail("router_weights has an unexpected size"); }
            std::vector<float> floats(values.begin(), values.end());
            write_array(engine_directory / (layer_name + ".weights.f32"), floats);
            return;
        }
        if (stage == "router_ids") {
            if (values.size() != slot_words) { fail("router_ids has an unexpected size"); }
            std::vector<std::uint32_t> ids(values.size());
            for (std::size_t index = 0; index < values.size(); ++index) {
                if (!(values[index] >= 0.0F) || values[index] != std::floor(values[index]) ||
                    values[index] > 4294967295.0F) {
                    fail("router id is not an exact non-negative integer");
                }
                ids[index] = static_cast<std::uint32_t>(values[index]);
            }
            write_array(engine_directory / (layer_name + ".ids.u32"), ids);
            return;
        }
        if (stage != "post_attention_residual") { return; }
        if (values.size() * sizeof(std::uint16_t) != expected_bytes) {
            fail("captured residual size is " + std::to_string(values.size()) +
                 ", expected " + std::to_string(expected_bytes / sizeof(std::uint16_t)));
        }
        std::vector<std::uint16_t> words(values.size());
        for (std::size_t index = 0; index < values.size(); ++index) {
            const auto bits = canon::f32_bits(values[index]);
            if ((bits & 0xFFFFU) != 0) { fail("stage value is not an exact BF16 widening"); }
            words[index] = static_cast<std::uint16_t>(bits >> 16);
        }
        const auto directory = args.out / "inputs" / cell;
        write_array(directory / (layer_name + ".residual.u16"), words);
        seen[layer] = true;
        ++captures;
    };
    auto result = engine.score_tokens(tokens, first_target, std::move(selection));
    if (captures != 30) { fail("expected 30 layer captures, saw " + std::to_string(captures)); }
    for (std::size_t layer = 0; layer < seen.size(); ++layer) {
        if (!seen[layer]) { fail("layer " + std::to_string(layer) + " was not captured"); }
    }
    std::string manifest;
    manifest += "prompt " + args.name + "\n";
    manifest += "mode " + args.mode + "\n";
    manifest += "width " + std::to_string(width) + "\n";
    manifest += "first_target " + std::to_string(first_target) + "\n";
    manifest += "capture_position " + std::to_string(capture_position) + "\n";
    manifest += "tokens " + std::to_string(tokens.size()) + "\n";
    manifest += "logprobs " + std::to_string(result.logprobs.size()) + "\n";
    write_file(args.out / ("manifest-" + args.name + "-w" + std::to_string(width) + ".txt"),
               manifest.data(), manifest.size());
    std::cout << "captured " << args.name << " width " << width << " layers " << captures << "\n";
}

// ---------------------------------------------------------------------------------------------
// Model mode: exact per-position hashes.

void model(const fs::path& artifact_path, const fs::path& out, const std::string& name,
           const fs::path& tokens_path) {
    const auto tokens = read_tokens(tokens_path);
    if (tokens.size() < 2) { fail("model gate needs at least two tokens"); }
    EngineOptions options;
    options.artifact_path = artifact_path;
    options.purpose = EnginePurpose::CausalScoring;
    options.max_context = 512;
    options.prefill_chunk = 128;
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

    const auto scored = static_cast<std::uint32_t>(tokens.size() - 1);
    std::vector<float> logprobs;
    std::vector<std::uint64_t> row_hashes;
    std::uint64_t all_rows = 1469598103934665603ULL;
    std::uint32_t vocab = 0;
    for (std::uint32_t begin = 0; begin < scored; begin += 256) {
        const auto count = std::min<std::uint32_t>(256, scored - begin);
        ScoreOptions selection;
        selection.logits_positions.resize(count);
        std::iota(selection.logits_positions.begin(), selection.logits_positions.end(), begin);
        auto result = engine.score_tokens(tokens, 1, std::move(selection));
        if (result.logprobs.size() != scored) { fail("scoring returned the wrong logprob count"); }
        if (begin == 0) {
            logprobs = result.logprobs;
        } else if (std::memcmp(logprobs.data(), result.logprobs.data(),
                               logprobs.size() * sizeof(float)) != 0) {
            fail("independent scoring tiles changed target log-probability bits");
        }
        if (result.logits.size() % count != 0) { fail("logits tensor is not row-major"); }
        const auto row_size = result.logits.size() / count;
        if (vocab == 0) { vocab = static_cast<std::uint32_t>(row_size); }
        if (vocab != row_size) { fail("logit row size changed between tiles"); }
        std::vector<std::uint16_t> words(row_size);
        for (std::uint32_t position = 0; position < count; ++position) {
            for (std::uint32_t index = 0; index < row_size; ++index) {
                const auto value = result.logits[static_cast<std::size_t>(position) * row_size + index];
                const auto bits = canon::f32_bits(value);
                if ((bits & 0xFFFFU) != 0) { fail("logit is not an exact BF16 widening"); }
                words[index] = static_cast<std::uint16_t>(bits >> 16);
            }
            const auto hash = fnv64_u16(words);
            row_hashes.push_back(hash);
            all_rows = fnv64(std::span<const std::byte>(
                                 reinterpret_cast<const std::byte*>(words.data()),
                                 words.size() * sizeof(std::uint16_t)),
                             all_rows);
        }
    }
    if (row_hashes.size() != scored) { fail("row hash count disagrees with the scored range"); }
    double total_nll = 0.0;
    for (const auto value : logprobs) { total_nll -= static_cast<double>(value); }
    const double mean_nll = total_nll / static_cast<double>(scored);
    const std::uint64_t logprobs_hash = fnv64(std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(logprobs.data()), logprobs.size() * sizeof(float)));

    fs::create_directories(out);
    std::string text;
    text += "{\n";
    text += "  \"name\": \"" + name + "\",\n";
    text += "  \"scored_positions\": " + std::to_string(scored) + ",\n";
    text += "  \"vocab\": " + std::to_string(vocab) + ",\n";
    text += "  \"mean_nll\": " + std::to_string(mean_nll) + ",\n";
    text += "  \"mean_nll_bits\": \"" +
            hex64(static_cast<std::uint64_t>(canon::f32_bits(static_cast<float>(mean_nll)))) + "\",\n";
    text += "  \"logprobs_fnv64\": \"" + hex64(logprobs_hash) + "\",\n";
    text += "  \"all_logit_rows_fnv64\": \"" + hex64(all_rows) + "\",\n";
    text += "  \"positions\": [\n";
    for (std::uint32_t position = 0; position < scored; ++position) {
        text += "    {\"position\": " + std::to_string(position) +
                ", \"target\": " + std::to_string(tokens[position + 1]) +
                ", \"logprob_bits\": \"" +
                hex64(static_cast<std::uint64_t>(canon::f32_bits(logprobs[position]))) +
                "\", \"logit_row_fnv64\": \"" + hex64(row_hashes[position]) + "\"}" +
                (position + 1 == scored ? "\n" : ",\n");
    }
    text += "  ]\n}\n";
    write_file(out / ("model-" + name + ".json"), text.data(), text.size());
    std::cout << "model " << name << " scored " << scored << " mean_nll " << std::setprecision(17)
              << mean_nll << " all_rows " << hex64(all_rows) << " logprobs " << hex64(logprobs_hash)
              << "\n";
}

// ---------------------------------------------------------------------------------------------
// Replay mode.

void replay(const fs::path& capture_root, const fs::path& out, bool synthetic) {
    RouterTensors params;
    float eps = kDefaultEps;
    read_params(capture_root, params, eps);
    cudaStream_t stream = nullptr;

    const auto inputs = capture_root / "inputs";
    if (fs::exists(inputs)) {
        for (const auto& entry : fs::directory_iterator(inputs)) {
            if (!entry.is_directory()) { continue; }
            const auto cell = entry.path().filename().string();
            for (std::uint32_t layer = 0; layer < 30; ++layer) {
                const auto residual_path =
                    entry.path() / ("layer-" + std::to_string(layer) + ".residual.u16");
                if (!fs::exists(residual_path)) { fail("missing " + residual_path.string()); }
                const auto residual = read_array<std::uint16_t>(residual_path);
                if (residual.size() % params.hidden != 0) { fail("residual is not whole columns"); }
                const auto columns = static_cast<std::int32_t>(residual.size() / params.hidden);
                const auto tensors = read_weights(capture_root, layer, params.hidden, params.experts);
                const auto run = run_router(tensors, residual, columns, eps, stream);
                const auto directory = out / "real" / cell / ("layer-" + std::to_string(layer));
                dump_run(directory, run);
                const auto summary = run_summary(run) + "\n";
                write_file(directory / "summary.txt", summary.data(), summary.size());
            }
        }
    }
    // Real layer weights with a captured column tiled to the narrow widths, on a fixed layer set:
    // the exactness comparison on actual banks does not depend on the synthetic fixtures.
    if (fs::exists(inputs)) {
        const std::array<std::uint32_t, 4> tiled_layers{0, 10, 20, 29};
        const std::array<std::int32_t, 3> tiled_columns{1, 3, 8};
        for (const auto& entry : fs::directory_iterator(inputs)) {
            if (!entry.is_directory()) { continue; }
            const auto cell = entry.path().filename().string();
            for (const auto layer : tiled_layers) {
                const auto residual_path =
                    entry.path() / ("layer-" + std::to_string(layer) + ".residual.u16");
                if (!fs::exists(residual_path)) { fail("missing " + residual_path.string()); }
                const auto captured = read_array<std::uint16_t>(residual_path);
                if (captured.size() % params.hidden != 0) { fail("residual is not whole columns"); }
                const auto captured_columns = captured.size() / params.hidden;
                if (captured_columns == 0) { fail("captured residual has no columns"); }
                const auto tensors = read_weights(capture_root, layer, params.hidden, params.experts);
                for (const auto columns : tiled_columns) {
                    std::vector<std::uint16_t> residual(
                        static_cast<std::size_t>(columns) * params.hidden);
                    for (std::int32_t column = 0; column < columns; ++column) {
                        const auto source =
                            static_cast<std::size_t>(column) % captured_columns * params.hidden;
                        std::copy_n(captured.begin() + static_cast<std::ptrdiff_t>(source),
                                    params.hidden,
                                    residual.begin() +
                                        static_cast<std::ptrdiff_t>(column) * params.hidden);
                    }
                    const auto run = run_router(tensors, residual, columns, eps, stream);
                    const auto directory =
                        out / "real-tiled" / cell / ("c" + std::to_string(columns)) /
                        ("layer-" + std::to_string(layer));
                    dump_run(directory, run);
                    const auto summary = run_summary(run) + "\n";
                    write_file(directory / "summary.txt", summary.data(), summary.size());
                }
            }
        }
    }
    if (!synthetic) { return; }

    const auto fixtures = make_fixtures();
    for (const auto& fixture : fixtures) {
        const auto run = run_router(fixture, stream);
        const auto directory = out / "synthetic" / fixture.name;
        dump_run(directory, run);
        const auto summary = run_summary(run);
        const auto summary_line = summary + "\n";
        write_file(directory / "summary.txt", summary_line.data(), summary_line.size());
        std::cout << "synthetic " << fixture.name << ": " << summary << "\n";
        // Independent CPU reference on the success path (the old/new byte diff is the gate).
        bool reference_ok = false;
        try {
            bool all_ok = true;
            for (std::int32_t column = 0; column < fixture.columns; ++column) {
                std::vector<std::uint16_t> residual(
                    fixture.residual.begin() + static_cast<std::ptrdiff_t>(column) * fixture.hidden,
                    fixture.residual.begin() + static_cast<std::ptrdiff_t>(column + 1) * fixture.hidden);
                const auto expected = ref::router(
                    ref::RouterWeights{fixture.projection, fixture.scale, fixture.per_expert},
                    residual, fixture.eps);
                for (std::int32_t slot = 0; slot < kTopK; ++slot) {
                    const auto index = static_cast<std::size_t>(column) * kTopK + slot;
                    if (run.ids[index] != expected.ids[slot]) { all_ok = false; }
                    if (canon::f32_bits(run.weights[index]) !=
                        canon::f32_bits(expected.weights[slot])) { all_ok = false; }
                }
                for (std::uint64_t h = 0; h < fixture.hidden; ++h) {
                    if (canon::f32_bits(run.normalized[static_cast<std::size_t>(column) * fixture.hidden + h]) !=
                        canon::f32_bits(expected.query[h])) { all_ok = false; }
                }
                for (std::uint64_t e = 0; e < fixture.experts; ++e) {
                    if (canon::f32_bits(run.logits[static_cast<std::size_t>(column) * fixture.experts + e]) !=
                        canon::f32_bits(expected.logits[e])) { all_ok = false; }
                }
            }
            reference_ok = all_ok;
        } catch (const std::exception&) {
            reference_ok = false; // the reference rejects non-finite inputs; those paths have no reference
        }
        const auto ref_text = std::string("reference_match ") + (reference_ok ? "1" : "0") + "\n";
        write_file(directory / "reference.txt", ref_text.data(), ref_text.size());
    }
}

// ---------------------------------------------------------------------------------------------
// Bench mode: CUDA-event spans around the production kernel on real captured inputs.

struct BenchLayer {
    DeviceBuffer residual;
    DeviceBuffer projection;
    DeviceBuffer scale;
    DeviceBuffer per_expert;
    DeviceBuffer normalized;
    DeviceBuffer logits;
    DeviceBuffer ids;
    DeviceBuffer weights;
    DeviceBuffer error;
    std::int32_t columns = 1;
};

void bench(const fs::path& capture_root, const std::string& cell, const fs::path& out,
           int reps, int sequences, int requested_columns) {
    RouterTensors params;
    float eps = kDefaultEps;
    read_params(capture_root, params, eps);
    const auto directory = capture_root / "inputs" / cell;
    if (!fs::exists(directory)) { fail("missing capture cell " + directory.string()); }
    std::vector<BenchLayer> layers;
    for (std::uint32_t layer = 0; layer < 30; ++layer) {
        const auto residual = read_array<std::uint16_t>(
            directory / ("layer-" + std::to_string(layer) + ".residual.u16"));
        if (residual.size() % params.hidden != 0) { fail("bench residual is not whole columns"); }
        const auto captured_columns = static_cast<std::int32_t>(residual.size() / params.hidden);
        if (captured_columns <= 0) { fail("bench residual has no columns"); }
        std::vector<std::uint16_t> used = residual;
        std::int32_t columns = captured_columns;
        if (requested_columns > 0 && requested_columns != captured_columns) {
            // Deterministic column tiling of the captured real residual: a timing shape, not a
            // captured batch of that width.
            used.assign(static_cast<std::size_t>(requested_columns) * params.hidden, 0);
            for (std::int32_t column = 0; column < requested_columns; ++column) {
                const auto source =
                    static_cast<std::size_t>(column) % captured_columns * params.hidden;
                std::copy_n(residual.begin() + static_cast<std::ptrdiff_t>(source), params.hidden,
                            used.begin() + static_cast<std::ptrdiff_t>(column) * params.hidden);
            }
            columns = requested_columns;
        }
        const auto tensors = read_weights(capture_root, layer, params.hidden, params.experts);
        BenchLayer entry;
        entry.columns = columns;
        entry.residual = DeviceBuffer(used.size() * sizeof(std::uint16_t));
        entry.projection = DeviceBuffer(tensors.projection.size() * sizeof(std::uint16_t));
        entry.scale = DeviceBuffer(tensors.scale.size() * sizeof(std::uint16_t));
        entry.per_expert = DeviceBuffer(tensors.per_expert.size() * sizeof(std::uint16_t));
        entry.normalized = DeviceBuffer(static_cast<std::size_t>(columns) * params.hidden * sizeof(float));
        entry.logits = DeviceBuffer(static_cast<std::size_t>(columns) * params.experts * sizeof(float));
        entry.ids = DeviceBuffer(static_cast<std::size_t>(columns) * kTopK * sizeof(std::uint32_t));
        entry.weights = DeviceBuffer(static_cast<std::size_t>(columns) * kTopK * sizeof(float));
        entry.error = DeviceBuffer(static_cast<std::size_t>(columns) * sizeof(std::int32_t));
        entry.residual.copy_from_host(used.data(), used.size() * sizeof(std::uint16_t));
        entry.projection.copy_from_host(tensors.projection.data(),
                                        tensors.projection.size() * sizeof(std::uint16_t));
        entry.scale.copy_from_host(tensors.scale.data(), tensors.scale.size() * sizeof(std::uint16_t));
        entry.per_expert.copy_from_host(tensors.per_expert.data(),
                                        tensors.per_expert.size() * sizeof(std::uint16_t));
        entry.error.fill(0);
        layers.push_back(std::move(entry));
    }

    cudaStream_t stream = nullptr;
    const auto launch = [&](BenchLayer& layer) {
        gpuops::RouterWeights weights;
        weights.projection = static_cast<const std::uint16_t*>(layer.projection.p);
        weights.scale = static_cast<const std::uint16_t*>(layer.scale.p);
        weights.per_expert_scale = static_cast<const std::uint16_t*>(layer.per_expert.p);
        weights.experts = static_cast<std::int32_t>(params.experts);
        weights.hidden = static_cast<std::int32_t>(params.hidden);
        gpuops::RouterScratch scratch;
        scratch.normalized = static_cast<float*>(layer.normalized.p);
        scratch.logits = static_cast<float*>(layer.logits.p);
        scratch.ids = static_cast<std::uint32_t*>(layer.ids.p);
        scratch.weights = static_cast<float*>(layer.weights.p);
        scratch.error = static_cast<std::int32_t*>(layer.error.p);
        gpuops::router_launch(weights, static_cast<const std::uint16_t*>(layer.residual.p),
                              layer.columns, eps, scratch, stream);
    };

    for (int warmup = 0; warmup < 5; ++warmup) {
        for (auto& layer : layers) { launch(layer); }
    }
    cudaStreamSynchronize(stream);

    struct Timing {
        std::vector<double> per_layer_ms;
        double total_ms = 0.0;
    };
    std::vector<Timing> timings;
    std::vector<cudaEvent_t> starts(layers.size());
    std::vector<cudaEvent_t> stops(layers.size());
    for (std::size_t index = 0; index < layers.size(); ++index) {
        cudaEventCreate(&starts[index]);
        cudaEventCreate(&stops[index]);
    }
    cudaEvent_t sequence_stop = nullptr;
    cudaEventCreate(&sequence_stop);

    for (int rep = 0; rep < reps; ++rep) {
        Timing timing;
        timing.per_layer_ms.resize(layers.size());
        for (int sequence = 0; sequence < sequences; ++sequence) {
            for (std::size_t index = 0; index < layers.size(); ++index) {
                cudaEventRecord(starts[index], stream);
                launch(layers[index]);
                cudaEventRecord(stops[index], stream);
            }
            cudaEventRecord(sequence_stop, stream);
            cudaStreamSynchronize(stream);
            double sum = 0.0;
            for (std::size_t index = 0; index < layers.size(); ++index) {
                float elapsed = 0.0F;
                cudaEventElapsedTime(&elapsed, starts[index], stops[index]);
                timing.per_layer_ms[index] += elapsed;
                sum += elapsed;
            }
            timing.total_ms += sum;
        }
        for (auto& value : timing.per_layer_ms) { value /= sequences; }
        timing.total_ms /= sequences;
        timings.push_back(std::move(timing));
    }
    for (std::size_t index = 0; index < layers.size(); ++index) {
        cudaEventDestroy(starts[index]);
        cudaEventDestroy(stops[index]);
    }
    cudaEventDestroy(sequence_stop);

    auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        const auto middle = values.size() / 2;
        return values.size() % 2 == 0 ? 0.5 * (values[middle - 1] + values[middle])
                                      : values[middle];
    };
    std::vector<double> totals;
    std::vector<double> layer_medians;
    for (const auto& timing : timings) { totals.push_back(timing.total_ms); }
    for (std::size_t index = 0; index < layers.size(); ++index) {
        std::vector<double> values;
        for (const auto& timing : timings) { values.push_back(timing.per_layer_ms[index]); }
        layer_medians.push_back(median(values));
    }
    std::string text;
    text += "{\n";
    text += "  \"cell\": \"" + cell + "\",\n";
    text += "  \"columns\": " + std::to_string(layers.front().columns) + ",\n";
    text += "  \"captured_columns\": " +
            std::to_string(static_cast<std::int32_t>(read_array<std::uint16_t>(
                               directory / "layer-0.residual.u16")
                               .size() /
                           params.hidden)) +
            ",\n";
    text += "  \"reps\": " + std::to_string(reps) + ",\n";
    text += "  \"sequences_per_rep\": " + std::to_string(sequences) + ",\n";
    text += "  \"total_30_layer_ms\": " + std::to_string(median(totals)) + ",\n";
    text += "  \"total_30_layer_min_ms\": " + std::to_string(*std::min_element(totals.begin(), totals.end())) + ",\n";
    text += "  \"total_30_layer_max_ms\": " + std::to_string(*std::max_element(totals.begin(), totals.end())) + ",\n";
    text += "  \"per_layer_median_ms\": [";
    for (std::size_t index = 0; index < layer_medians.size(); ++index) {
        text += std::to_string(layer_medians[index]);
        if (index + 1 != layer_medians.size()) { text += ", "; }
    }
    text += "]\n}\n";
    fs::create_directories(out.parent_path());
    write_file(out, text.data(), text.size());
    std::cout << "bench " << cell << " median_30_layers_ms " << median(totals)
              << " min " << *std::min_element(totals.begin(), totals.end())
              << " max " << *std::max_element(totals.begin(), totals.end()) << "\n";
}

// ---------------------------------------------------------------------------------------------
// CLI.

struct Argument {
    std::string name;
    std::string value;
};

std::map<std::string, std::string> parse_arguments(int argc, char** argv, int begin) {
    std::map<std::string, std::string> out;
    for (int index = begin; index < argc; ++index) {
        std::string key = argv[index];
        if (key.rfind("--", 0) != 0) { fail("expected --option, saw " + key); }
        key.erase(0, 2);
        if (index + 1 >= argc || std::string(argv[index + 1]).rfind("--", 0) == 0) {
            out[key] = ""; // a flag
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

int usage() {
    std::cerr <<
        "usage: test_router_candidate_a <mode> [options]\n"
        "  capture --artifact A --out D --name N --tokens F (--mode prefill|decode)\n"
        "          [--first-target N] [--capture-position N]\n"
        "  model   --artifact A --out D --name N --tokens F\n"
        "  replay  --capture D --out O [--no-synthetic]\n"
        "  bench   --capture D --cell C --out F [--reps N] [--sequences N] [--columns N]\n";
    return 77;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { return usage(); }
    try {
        const std::string mode = argv[1];
        const auto args = parse_arguments(argc, argv, 2);
        if (mode == "capture") {
            CaptureArgs capture_args;
            capture_args.artifact = required(args, "artifact");
            capture_args.out = required(args, "out");
            capture_args.name = required(args, "name");
            capture_args.tokens = required(args, "tokens");
            capture_args.mode = required(args, "mode");
            if (args.contains("first-target")) {
                capture_args.first_target = static_cast<std::uint32_t>(std::stoul(args.at("first-target")));
            }
            if (args.contains("capture-position")) {
                capture_args.capture_position = static_cast<std::uint32_t>(std::stoul(args.at("capture-position")));
            }
            capture(capture_args);
        } else if (mode == "model") {
            model(required(args, "artifact"), required(args, "out"), required(args, "name"),
                  required(args, "tokens"));
        } else if (mode == "replay") {
            replay(required(args, "capture"), required(args, "out"), !args.contains("no-synthetic"));
        } else if (mode == "bench") {
            bench(required(args, "capture"), required(args, "cell"), required(args, "out"),
                  args.contains("reps") ? std::stoi(args.at("reps")) : 3,
                  args.contains("sequences") ? std::stoi(args.at("sequences")) : 10,
                  args.contains("columns") ? std::stoi(args.at("columns")) : 0);
        } else {
            return usage();
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
