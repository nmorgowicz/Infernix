// The Gemma 4 vision tower on a real artifact that carries the `vision` component (design §7 V2).
// INFERNIX_GEMMA4_VISION_ARTIFACT (or --artifact) selects it; absent means skip (77).
//
// Each --case file is written by tools/eval/gemma4_vision_reference.py: the HF transformers BF16
// tower's patch payload, its projected rows and a few per-layer taps. Checked: the tower loads the
// component only under --vision, an encode reproduces HF's rows and layer taps within a bf16
// tolerance, and a second artifact (INFERNIX_GEMMA4_VISION_BF16 / --bf16-artifact) reproduces them
// within the §4.4 quantized-tower gate. Without a case, one synthetic image checks finiteness and
// bit-identical repetition.
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/fp8_row_cublas.h"
#include "models/gemma4/execution/vision_offload.h"
#include "models/gemma4/execution/vision_tower.h"
#include "models/gemma4/execution/vision_weights.h"
#include "models/gemma4/load.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
namespace g4  = models::gemma4;
namespace ex  = models::gemma4::execution;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

constexpr std::int32_t kPatchPixels = 768;

struct Case {
    std::int32_t cols = 0, rows = 0;
    std::vector<std::uint16_t> patches;
    std::vector<std::int32_t> positions;
    std::int32_t expected_rows = 0, expected_hidden = 0;
    std::vector<float> expected;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint16_t>>> taps;
};

std::size_t patches_of(const Case& item) {
    return static_cast<std::size_t>(item.cols) * static_cast<std::size_t>(item.rows);
}

std::int32_t read_i32(std::ifstream& in) {
    std::int32_t value = 0;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    require(in.good(), "case file is truncated");
    return value;
}

std::uint32_t read_u32(std::ifstream& in) {
    std::uint32_t value = 0;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    require(in.good(), "case file is truncated");
    return value;
}

template <class T>
std::vector<T> read_array(std::ifstream& in, std::size_t count) {
    std::vector<T> values(count);
    if (count != 0) {
        in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(T)));
        require(in.good(), "case file is truncated");
    }
    return values;
}

Case read_case(const std::string& path, const g4::VisionConfig& config) {
    std::ifstream in(path, std::ios::binary);
    require(in.good(), "cannot open " + path);
    char magic[4] = {};
    in.read(magic, 4);
    require(std::memcmp(magic, "G4VC", 4) == 0, path + ": not a G4VC case");
    const std::uint32_t version = read_u32(in);
    require(version == 1, path + ": unknown version");
    Case out;
    out.cols = read_i32(in);
    out.rows = read_i32(in);
    const std::uint32_t patches = read_u32(in);
    require(out.cols > 0 && out.rows > 0 && patches == static_cast<std::uint32_t>(out.cols) * out.rows,
            path + ": patch grid disagrees");
    require(static_cast<std::uint32_t>(config.patch_pixels) == kPatchPixels, "patch width differs");
    out.patches   = read_array<std::uint16_t>(in, static_cast<std::size_t>(patches) * kPatchPixels);
    out.positions = read_array<std::int32_t>(in, static_cast<std::size_t>(patches) * 2);
    out.expected_rows   = read_i32(in);
    out.expected_hidden = read_i32(in);
    require(out.expected_rows >= 0 && out.expected_hidden >= 0, path + ": bad expected shape");
    out.expected = read_array<float>(
        in, static_cast<std::size_t>(out.expected_rows) * static_cast<std::size_t>(out.expected_hidden));
    const std::uint32_t tap_count = read_u32(in);
    for (std::uint32_t i = 0; i < tap_count; ++i) {
        const std::uint32_t layer = read_u32(in);
        out.taps.emplace_back(layer,
                              read_array<std::uint16_t>(in, static_cast<std::size_t>(patches) * config.hidden_size));
    }
    return out;
}

Case synthetic_case(const g4::VisionConfig& config, std::int32_t cols, std::int32_t rows) {
    Case out;
    out.cols = cols;
    out.rows = rows;
    const std::size_t patches = static_cast<std::size_t>(cols) * rows;
    out.patches.resize(patches * kPatchPixels);
    out.positions.resize(patches * 2);
    for (std::int32_t py = 0; py < rows; ++py) {
        for (std::int32_t px = 0; px < cols; ++px) {
            const std::size_t index = static_cast<std::size_t>(py) * cols + px;
            out.positions[2 * index]     = px;
            out.positions[2 * index + 1] = py;
            for (std::int32_t d = 0; d < kPatchPixels; ++d) {
                // A deterministic smooth field in [0.05, 0.95], quantized to the BF16 grid the
                // processor's 1/255 rescale would land on (the tower scales it itself).
                const float value = 0.5F + 0.45F * std::sin(0.013F * static_cast<float>(px * 16 + d % 16) +
                                                            0.017F * static_cast<float>(py * 16 + d / 48));
                const std::uint32_t bits = std::bit_cast<std::uint32_t>(value) >> 16;
                out.patches[static_cast<std::size_t>(index) * kPatchPixels + d] =
                    static_cast<std::uint16_t>(bits);
            }
        }
    }
    (void)config;
    return out;
}

float bf16_to_float(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

struct RowMetrics {
    double cosine = 0;
    double nrmse  = 0;
    double max_abs = 0;
};

RowMetrics compare_rows(const std::vector<float>& actual, const std::vector<float>& expected,
                        std::int32_t rows, std::int32_t width) {
    RowMetrics out;
    double worst_cosine = 1.0, worst_nrmse = 0.0;
    for (std::int32_t row = 0; row < rows; ++row) {
        double dot = 0, sa = 0, sb = 0, se = 0;
        for (std::int32_t d = 0; d < width; ++d) {
            const std::size_t index = static_cast<std::size_t>(row) * width + d;
            const double a = actual[index], b = expected[index];
            dot += a * b;
            sa += a * a;
            sb += b * b;
            se += (a - b) * (a - b);
            out.max_abs = std::max(out.max_abs, std::abs(a - b));
        }
        const double cosine = (sa > 0 && sb > 0) ? dot / std::sqrt(sa * sb) : 0.0;
        const double nrmse  = sb > 0 ? std::sqrt(se / sb) : (se > 0 ? 1.0 : 0.0);
        worst_cosine = std::min(worst_cosine, cosine);
        worst_nrmse  = std::max(worst_nrmse, nrmse);
    }
    out.cosine = worst_cosine;
    out.nrmse  = worst_nrmse;
    return out;
}

struct Loaded {
    std::unique_ptr<g4::Model> model;
    ex::VisionParameters parameters;
    ex::VisionTowerGeometry geometry;
};

// `offload`: the tower is bound HostPinned (--vision-offload on): there are no device tower weights, so the parameters
// address the pinned block and only a VisionOffloadedTower may encode with them.
Loaded load(const std::string& path, DeviceContext& device, bool offload = false) {
    models::LoadOptions options;
    options.vision         = true;
    options.vision_offload = offload;
    Loaded out;
    out.model = g4::load_model(path, options, device);
    require(out.model->config().vision.has_value(), path + ": vision config missing");
    out.parameters = ex::vision_parameters(*out.model);
    out.geometry   = ex::vision_tower_geometry(*out.model);
    return out;
}

// Encodes one case and returns host rows [rows][text_hidden] plus the requested taps as host BF16.
// With `offload`, the tower streams from its pinned block; `ms` receives the encode's wall time.
std::vector<float> encode(DeviceContext& device, const Loaded& loaded, const Case& item,
                          const std::vector<std::uint32_t>& tap_layers,
                          std::vector<std::vector<std::uint16_t>>* taps,
                          ex::VisionOffloadedTower* offload = nullptr, double* ms = nullptr) {
    const g4::VisionConfig& config = *loaded.model->config().vision;
    const ex::VisionInput input{item.patches, item.positions, item.cols, item.rows};
    const ex::VisionWorkspace plan =
        ex::plan_vision_workspace(config, loaded.geometry, std::span<const ex::VisionInput>(&input, 1));
    require(plan.max_patches == static_cast<std::int32_t>(input.patch_count()),
            "the plan's patch count differs");
    DeviceBuffer arena(plan.bytes);
    DeviceBuffer output(static_cast<std::size_t>(config.text_hidden_size) * plan.total_soft_tokens * 2);
    Tensor rows(output.p, DType::BF16, {static_cast<std::int32_t>(config.text_hidden_size),
                                       plan.total_soft_tokens});
    std::vector<DeviceBuffer> tap_buffers;
    std::vector<Tensor> layer_taps(loaded.parameters.layers.size());
    tap_buffers.reserve(tap_layers.size());
    for (const std::uint32_t layer : tap_layers) {
        require(layer < layer_taps.size(), "a tap names a layer outside the tower");
        tap_buffers.emplace_back(static_cast<std::size_t>(config.hidden_size) * plan.max_patches * 2);
        layer_taps[layer] = Tensor(tap_buffers.back().p, DType::BF16,
                                   {static_cast<std::int32_t>(config.hidden_size), plan.max_patches});
    }
    ops::Fp8RowCublasContext gemm(device.stream);
    const auto started = std::chrono::steady_clock::now();
    ex::vision_encode(device.execution_view(), config, loaded.parameters,
                      std::span<const ex::VisionInput>(&input, 1), rows, plan,
                      DeviceSpan{arena.p, arena.bytes}, gemm, device.stream, layer_taps, offload);
    device.synchronize();
    if (ms != nullptr) {
        *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    }
    std::vector<std::uint16_t> raw(static_cast<std::size_t>(rows.numel()));
    require(cudaMemcpy(raw.data(), rows.data, rows.bytes(), cudaMemcpyDeviceToHost) == cudaSuccess,
            "reading the rows failed");
    std::vector<float> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) { out[i] = bf16_to_float(raw[i]); }
    if (taps != nullptr) {
        taps->assign(tap_layers.size(), {});
        for (std::size_t i = 0; i < tap_layers.size(); ++i) {
            const Tensor& tap = layer_taps[tap_layers[i]];
            (*taps)[i].resize(static_cast<std::size_t>(config.hidden_size) * plan.max_patches);
            require(cudaMemcpy((*taps)[i].data(), tap.data, tap.bytes(), cudaMemcpyDeviceToHost) == cudaSuccess,
                    "reading a tap failed");
        }
    }
    return out;
}

std::vector<std::uint32_t> tap_list(const Case& item, const g4::VisionConfig& config) {
    std::vector<std::uint32_t> layers;
    for (const auto& tap : item.taps) {
        require(tap.first < config.num_hidden_layers, "a tap names a layer outside the tower");
        layers.push_back(tap.first);
    }
    return layers;
}

struct Result {
    std::vector<float> rows;                       // [soft_tokens][text_hidden]
    std::vector<std::uint32_t> layers;             // the tapped layers, in tap order
    std::vector<std::vector<std::uint16_t>> taps;  // per tapped layer, [patches][hidden]
    std::size_t patches = 0;
};

// Loads `artifact`, encodes every case once (taps included) and once more for determinism, then
// releases the model. The two engines run one artifact at a time: the 26B file is 21 GB. With offload the tower is then
// reloaded HostPinned (no device tower weights at all) and every case is encoded through the streamed window: the rows
// must be bit-identical to the resident ones.
std::vector<Result> encode_all(DeviceContext& device, const std::string& artifact,
                               const std::vector<Case>& items,
                               VisionOffload offload_mode = VisionOffload::Off) {
    std::vector<Result> out;
    out.reserve(items.size());
    std::vector<double> resident_ms(items.size(), 0.0);
    {
        const Loaded loaded = load(artifact, device);
        const g4::VisionConfig& config = *loaded.model->config().vision;
        require(config.num_hidden_layers == loaded.parameters.layers.size(), "layer count differs");
        for (std::size_t index = 0; index < items.size(); ++index) {
            const Case& item = items[index];
            const std::vector<std::uint32_t> layers = tap_list(item, config);
            Result result;
            result.layers = layers;
            result.patches = patches_of(item);
            const std::vector<float> rows = encode(device, loaded, item, layers, &result.taps);
            // The timed encode is the second: the first pays the one-time context and plan costs.
            const std::vector<float> repeat = encode(device, loaded, item, layers, nullptr, nullptr,
                                                     &resident_ms[index]);
            require(std::memcmp(rows.data(), repeat.data(), rows.size() * sizeof(float)) == 0,
                    "the tower is not deterministic");
            result.rows = rows;
            out.push_back(std::move(result));
        }
    }
    if (offload_mode == VisionOffload::On) {
        const Loaded loaded = load(artifact, device, true);
        const g4::VisionConfig& config = *loaded.model->config().vision;
        ex::VisionOffloadedTower streamed(device, loaded.parameters, loaded.model->pinned_bytes_range());
        std::printf("OFFLOAD on: tower_bytes=%.1f MiB staging_bytes=%.1f MiB\n",
                    static_cast<double>(streamed.tower_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(streamed.staging_bytes()) / (1024.0 * 1024.0));
        for (std::size_t index = 0; index < items.size(); ++index) {
            const Case& item = items[index];
            double streamed_ms = 0;
            (void)encode(device, loaded, item, tap_list(item, config), nullptr, &streamed);
            const std::vector<float> streamed_rows = encode(device, loaded, item, tap_list(item, config), nullptr,
                                                            &streamed, &streamed_ms);
            require(std::memcmp(out[index].rows.data(), streamed_rows.data(),
                                streamed_rows.size() * sizeof(float)) == 0,
                    "the offloaded tower is not bit-identical to the resident one");
            std::printf("METRIC offload patches=%zu resident_ms=%.2f offload_ms=%.2f\n", out[index].patches,
                        resident_ms[index], streamed_ms);
        }
    }
    return out;
}

// --dump-stages DIR: write layer-0 stage taps of the first case as raw BF16 files (one per stage,
// HF-comparable layouts) and exit. Diagnostics only; the parity gates do not run.
void dump_stages(DeviceContext& device, const Loaded& loaded, const Case& item,
                 const std::string& dir) {
    const g4::VisionConfig& config = *loaded.model->config().vision;
    const ex::VisionInput input{item.patches, item.positions, item.cols, item.rows};
    const ex::VisionWorkspace plan =
        ex::plan_vision_workspace(config, loaded.geometry, std::span<const ex::VisionInput>(&input, 1));
    const std::size_t plane = static_cast<std::size_t>(config.head_dim) * 16 * plan.max_patches;
    DeviceBuffer arena(plan.bytes);
    DeviceBuffer output(static_cast<std::size_t>(config.text_hidden_size) * plan.total_soft_tokens * 2);
    Tensor rows(output.p, DType::BF16, {static_cast<std::int32_t>(config.text_hidden_size),
                                       plan.total_soft_tokens});
    std::vector<DeviceBuffer> buffers;
    buffers.reserve(18);
    ex::VisionDebugTaps taps;
    Tensor** slots[] = {&taps.patch_scaled, &taps.patch_proj, &taps.pos_added, &taps.input_norm,
                       &taps.q, &taps.k, &taps.v, &taps.q_normed, &taps.k_normed, &taps.v_normed,
                       &taps.q_rotated, &taps.k_rotated, &taps.attended, &taps.o_projected,
                       &taps.post_attn_normed, &taps.attn_residual, &taps.mlp_out, &taps.layer_out};
    const char* names[] = {"patch_scaled", "patch_proj", "pos_added", "input_norm", "q", "k", "v",
                           "q_normed", "k_normed", "v_normed", "q_rotated", "k_rotated", "attended",
                           "o_projected", "post_attn_normed", "attn_residual", "mlp_out", "layer_out"};
    const std::size_t hidden_span = static_cast<std::size_t>(config.hidden_size) * plan.max_patches;
    for (std::size_t i = 0; i < 18; ++i) {
        const std::size_t elems =
            i == 0 ? static_cast<std::size_t>(kPatchPixels) * plan.max_patches
                   : (i >= 4 && i <= 12 ? plane : hidden_span);
        buffers.emplace_back(elems * 2);
        *slots[i] = new Tensor(buffers.back().p, DType::BF16,
                               {static_cast<std::int32_t>(elems), 1});
    }
    ops::Fp8RowCublasContext gemm(device.stream);
    ex::vision_encode(device.execution_view(), config, loaded.parameters,
                      std::span<const ex::VisionInput>(&input, 1), rows, plan,
                      DeviceSpan{arena.p, arena.bytes}, gemm, device.stream, {}, nullptr, &taps);
    device.synchronize();
    for (std::size_t i = 0; i < 18; ++i) {
        const std::string path = dir + "/" + names[i] + ".bin";
        std::ofstream out(path, std::ios::binary);
        require(out.good(), "cannot open " + path);
        std::vector<std::uint16_t> raw( buffers[i].bytes / 2);
        require(cudaMemcpy(raw.data(), buffers[i].p, buffers[i].bytes,
                           cudaMemcpyDeviceToHost) == cudaSuccess,
                "reading a stage tap failed");
        out.write(reinterpret_cast<const char*>(raw.data()),
                  static_cast<std::streamsize>(raw.size() * 2));
        std::printf("STAGE %s elems=%zu\n", names[i], raw.size());
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string artifact, bf16_artifact;
        std::vector<std::string> cases;
        double min_cosine = 0.9995, max_nrmse = 0.02, tap_cosine = 0.999;
        VisionOffload offload_mode = VisionOffload::Off;
        std::int32_t synthetic_cols = 84, synthetic_rows = 30;
        std::string dump_dir, taps_dir;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            const auto value = [&]() -> std::string {
                if (++i >= argc) { throw std::invalid_argument("missing value for " + arg); }
                return argv[i];
            };
            if (arg == "--artifact") {
                artifact = value();
            } else if (arg == "--bf16-artifact") {
                bf16_artifact = value();
            } else if (arg == "--case") {
                cases.push_back(value());
            } else if (arg == "--min-cosine") {
                min_cosine = std::stod(value());
            } else if (arg == "--max-nrmse") {
                max_nrmse = std::stod(value());
            } else if (arg == "--tap-cosine") {
                tap_cosine = std::stod(value());
            } else if (arg == "--offload") {
                const std::string mode = value();
                if (mode == "on") {
                    offload_mode = VisionOffload::On;
                } else if (mode == "off") {
                    offload_mode = VisionOffload::Off;
                } else {
                    throw std::invalid_argument("--offload accepts on or off");
                }
            } else if (arg == "--dump-stages") {
                dump_dir = value();
            } else if (arg == "--dump-taps") {
                taps_dir = value();
            } else if (arg == "--synthetic") {
                const std::string grid = value();
                const auto x = grid.find('x');
                require(x != std::string::npos, "--synthetic takes COLSxROWS");
                synthetic_cols = std::stoi(grid.substr(0, x));
                synthetic_rows = std::stoi(grid.substr(x + 1));
            } else {
                throw std::invalid_argument(
                    "usage: [--artifact PATH] [--bf16-artifact PATH] [--case PATH]... "
                    "[--min-cosine F] [--max-nrmse F] [--tap-cosine F] [--synthetic COLSxROWS] "
                    "[--offload on|off]");
            }
        }
        if (artifact.empty() && std::getenv("INFERNIX_GEMMA4_VISION_ARTIFACT") != nullptr) {
            artifact = std::getenv("INFERNIX_GEMMA4_VISION_ARTIFACT");
        }
        if (bf16_artifact.empty() && std::getenv("INFERNIX_GEMMA4_VISION_BF16") != nullptr) {
            bf16_artifact = std::getenv("INFERNIX_GEMMA4_VISION_BF16");
        }
        if (cases.empty() && std::getenv("INFERNIX_GEMMA4_VISION_CASES") != nullptr) {
            const std::string all = std::getenv("INFERNIX_GEMMA4_VISION_CASES");
            for (std::size_t start = 0; start < all.size();) {
                const std::size_t end = all.find(';', start);
                cases.push_back(all.substr(start, end == std::string::npos ? std::string::npos : end - start));
                if (end == std::string::npos) { break; }
                start = end + 1;
            }
        }
        if (artifact.empty()) {
            std::cout << "SKIP: supply INFERNIX_GEMMA4_VISION_ARTIFACT or --artifact\n";
            return 77;
        }

        // The cases' config is the artifact's; read it once from a cheap host-only plan.
        std::vector<Case> items;
        {
            artifact::Reader reader(artifact);
            models::LoadOptions options;
            options.vision = true;
            auto plan = g4::plan_load(reader, options);
            require(plan.config().vision.has_value(), artifact + ": the artifact has no vision component");
            const g4::VisionConfig& config = *plan.config().vision;
            for (const std::string& path : cases) {
                Case item = read_case(path, config);
                require(item.expected_rows == 0 ||
                            item.expected_hidden == static_cast<std::int32_t>(config.text_hidden_size),
                        path + ": the expected hidden size is another checkpoint's");
                items.push_back(std::move(item));
            }
            if (items.empty()) { items.push_back(synthetic_case(config, synthetic_cols, synthetic_rows)); }
        }

        DeviceContext device(0);
        if (!dump_dir.empty()) {
            const Loaded loaded = load(artifact, device);
            dump_stages(device, loaded, items.front(), dump_dir);
            std::cout << "OK dump-stages\n";
            return 0;
        }
        const std::vector<Result> results = encode_all(device, artifact, items, offload_mode);
        for (std::size_t i = 0; i < items.size(); ++i) {
            const Case& item = items[i];
            const Result& result = results[i];
            if (!taps_dir.empty()) {
                const std::string stem = taps_dir + "/case" + std::to_string(i);
                std::ofstream rows_out(stem + "_rows.f32", std::ios::binary);
                rows_out.write(reinterpret_cast<const char*>(result.rows.data()),
                               static_cast<std::streamsize>(result.rows.size() * sizeof(float)));
                for (std::size_t t = 0; t < result.taps.size(); ++t) {
                    std::ofstream tap_out(stem + "_layer" + std::to_string(result.layers[t]) + ".bf16",
                                          std::ios::binary);
                    tap_out.write(reinterpret_cast<const char*>(result.taps[t].data()),
                                  static_cast<std::streamsize>(result.taps[t].size() * 2));
                }
            }
            std::uint64_t nonfinite = 0;
            for (const float value : result.rows) { nonfinite += std::isfinite(value) ? 0 : 1; }
            require(nonfinite == 0, "the tower produced a non-finite row value");
            std::printf("CASE %zu grid=%dx%d patches=%zu rows=%d\n", i, item.cols, item.rows,
                        patches_of(item), item.expected_rows);
            const std::int32_t rows_n = static_cast<std::int32_t>(patches_of(item) / 9);
            bool rows_in_tolerance = true;
            if (item.expected_rows != 0) {
                require(item.expected_rows == rows_n, "the expected row count differs from the grid");
                const RowMetrics metrics = compare_rows(result.rows, item.expected, item.expected_rows,
                                                        item.expected_hidden);
                std::printf("METRIC hf-rows cosine=%.7f nrmse=%.5f max_abs=%.6f\n", metrics.cosine,
                            metrics.nrmse, metrics.max_abs);
                rows_in_tolerance = metrics.cosine >= min_cosine && metrics.nrmse <= max_nrmse;
            }
            require(result.layers.size() == item.taps.size(), "the tap count differs");
            for (std::size_t t = 0; t < result.taps.size(); ++t) {
                require(result.taps[t].size() == item.taps[t].second.size(), "a tap's size differs");
                // Both are [patch, hidden] row-major over the same bytes.
                const std::int32_t width =
                    static_cast<std::int32_t>(result.taps[t].size() / result.patches);
                std::vector<float> actual(result.taps[t].size()), expected(result.taps[t].size());
                for (std::size_t k = 0; k < actual.size(); ++k) {
                    actual[k]   = bf16_to_float(result.taps[t][k]);
                    expected[k] = bf16_to_float(item.taps[t].second[k]);
                }
                const RowMetrics metrics =
                    compare_rows(actual, expected, static_cast<std::int32_t>(result.patches), width);
                std::printf("METRIC layer=%u cosine=%.7f nrmse=%.5f\n", result.layers[t],
                            metrics.cosine, metrics.nrmse);
                require(metrics.cosine >= tap_cosine, "a layer tap misses the HF tower's tolerance");
            }
            require(rows_in_tolerance, "the rows miss the HF tower's tolerance");
        }
        std::cout << "OK\n";
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
