// The vision component's binding and sizing on a synthetic artifact (design §7 V2, host only): the
// converter's tensor ids and groups bind only under LoadOptions::vision, the config's arithmetic is
// enforced, and the workspace plan covers an 1120-token image without a device.
#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/reader.h"
#include "models/gemma4/execution/vision_tower.h"
#include "models/gemma4/execution/vision_weights.h"
#include "models/gemma4/load.h"
#include "models/gemma4/program/program.h"
#include "models/gemma4/execution/vision_offload.h"
#include "tiny_model_fixture.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test::artifact_fixture;
using artifact::Json;
namespace g4 = infernix::models::gemma4;
namespace ex = infernix::models::gemma4::execution;

constexpr std::uint64_t kHidden    = 1152;
constexpr std::uint64_t kHeads     = 16;
constexpr std::uint64_t kHeadDim   = 72;
constexpr std::uint64_t kPatch     = 768;
constexpr std::uint64_t kPositions = 10240;
constexpr std::uint64_t kText      = 128; // the tiny fixture's text hidden size

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

Json vision_config(std::uint64_t intermediate = 24) {
    return Json{{"model_type", "gemma4_vision"},
                {"hidden_size", kHidden},
                {"text_hidden_size", kText},
                {"intermediate_size", intermediate},
                {"num_hidden_layers", 1},
                {"num_attention_heads", kHeads},
                {"num_key_value_heads", kHeads},
                {"head_dim", kHeadDim},
                {"patch_size", 16},
                {"patch_pixels", kPatch},
                {"pooling_kernel_size", 3},
                {"position_embedding_size", kPositions},
                {"default_output_length", 280},
                {"rope_theta", 100.0},
                {"rms_norm_eps", 1e-6},
                {"hidden_activation", "gelu_pytorch_tanh"},
                {"standardize", true},
                {"attention_scale", 1.0}};
}

// One Q8 RowSplit parent whose rows are the named parameters, as tools/convert/gemma4.py writes them.
void q8_group(test::gemma4_fixture::ModelFixture& fixture, const std::string& parent, std::uint64_t k,
              const std::vector<std::tuple<std::string, std::uint64_t, std::string>>& rows) {
    std::uint64_t total = 0;
    for (const auto& row : rows) { total += std::get<1>(row); }
    fixture.tensor(parent, {total, k}, QType::Q8_G32_FP16, QuantLayout::RowSplit);
    std::uint64_t begin = 0;
    for (const auto& [name, count, input] : rows) {
        fixture.file.root["bindings"][name] = {
            {"parts", Json::array({{{"object", parent},
                                    {"range", {begin * k, (begin + count) * k}}}})}};
        fixture.use(name, input);
        begin += count;
    }
}

void add_vision(test::gemma4_fixture::ModelFixture& fixture, bool q8 = true,
                QType patch_format = QType::BF16,
                QuantLayout patch_layout = QuantLayout::Contiguous) {
    fixture.file.root["components"]["vision"] = {{"config", vision_config()}};
    fixture.parameter("vision/patch_projection", {kHidden, kPatch}, "vision/patch_input", patch_format,
                      patch_layout);
    fixture.parameter("vision/position_table", {2, kPositions, kHidden});
    fixture.parameter("vision/std_bias", {kHidden});
    fixture.parameter("vision/std_scale", {kHidden});
    fixture.parameter("vision/embedding_projection", {kText, kHidden}, "vision/pooled_norm");
    const std::string p = "vision/layers/0/";
    if (q8) {
        q8_group(fixture, p + "qkv", kHidden,
                 {{p + "attention/query", kHidden, p + "mixer_input"},
                  {p + "attention/key", kHidden, p + "mixer_input"},
                  {p + "attention/value", kHidden, p + "mixer_input"}});
        fixture.parameter(p + "attention/output", {kHidden, kHidden}, p + "attention_output");
        q8_group(fixture, p + "gateup", kHidden,
                 {{p + "mlp/gate", 24, p + "ffn_input"}, {p + "mlp/up", 24, p + "ffn_input"}});
        fixture.parameter(p + "mlp/down", {kHidden, 24}, p + "mlp/product", QType::FP8_E4M3FN_ROW_BF16,
                          QuantLayout::RowScale);
    } else {
        fixture.group(p + "qkv", kHidden,
                      {{p + "attention/query", kHidden, p + "mixer_input"},
                       {p + "attention/key", kHidden, p + "mixer_input"},
                       {p + "attention/value", kHidden, p + "mixer_input"}});
        fixture.parameter(p + "attention/output", {kHidden, kHidden}, p + "attention_output");
        fixture.group(p + "gateup", kHidden,
                      {{p + "mlp/gate", 24, p + "ffn_input"}, {p + "mlp/up", 24, p + "ffn_input"}});
        fixture.parameter(p + "mlp/down", {kHidden, 24}, p + "mlp/product");
    }
    fixture.parameter(p + "attention/query_norm", {kHeadDim});
    fixture.parameter(p + "attention/key_norm", {kHeadDim});
    for (const char* norm : {"input_norm", "post_attention_norm", "pre_feedforward_norm",
                             "post_feedforward_norm"}) {
        fixture.parameter(p + norm, {kHidden});
    }
    fixture.scalar(p + "layer_scalar");
    // The fixture's file record was sized before the vision tensors existed.
    fixture.file.root["files"][0]["payload_bytes"] = fixture.file.payload.size();
}

void rejects(const std::function<void()>& operation, const std::string& message) {
    try {
        operation();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

models::LoadOptions vision_options() {
    models::LoadOptions options;
    options.vision = true;
    return options;
}

void binds(const bool q8) {
    test::gemma4_fixture::ModelFixture fixture(false);
    add_vision(fixture, q8);
    fixture.file.write();
    artifact::Reader reader(fixture.file.entry);
    {
        auto plan = g4::plan_load(reader);
        require(!plan.weights().vision, "vision was bound without being requested");
    }
    auto plan = g4::plan_load(reader, vision_options());
    require(plan.config().vision.has_value() && plan.weights().vision.has_value(),
            "requested vision was not bound");
    const auto& weights = *plan.weights().vision;
    require(weights.layers.size() == 1, "vision layer count differs");
    const auto rows = [&](g4::WeightId id) {
        const auto& parts = plan.parameter(id).binding.parts;
        return std::pair{parts.at(0).begin, parts.back().end};
    };
    require(rows(weights.layers[0].query) == std::pair<std::uint64_t, std::uint64_t>{0, kHidden * kHidden} &&
                rows(weights.layers[0].key) ==
                    std::pair<std::uint64_t, std::uint64_t>{kHidden * kHidden, 2 * kHidden * kHidden} &&
                rows(weights.layers[0].value) ==
                    std::pair<std::uint64_t, std::uint64_t>{2 * kHidden * kHidden, 3 * kHidden * kHidden},
            "q/k/v rows do not follow the stored parent");
    require(plan.uses(weights.layers[0].query).size() == 1 &&
                plan.uses(weights.layers[0].query)[0].policy == ops::LinearPolicy::A16Only,
            "a vision projection Use is not A16Only");
    auto model = g4::plan_model(std::move(plan));
    require(!model->weights_resident(), "plan_model produced a resident model");
    const auto geometry = ex::vision_tower_geometry(*model);
    require(geometry.layers.size() == 1 && geometry.patch_projection.k == static_cast<int>(kPatch) &&
                geometry.layers[0].qkv.n == 3 * static_cast<int>(kHidden),
            "the tower geometry differs from the artifact");

    const g4::VisionConfig& config = *model->config().vision;
    require(ex::vision_patches_for_soft_tokens(config, 1120) == 10080, "1120 patches differ");
    require(ex::vision_patches_for_soft_tokens(config, 280) == 2520, "280 patches differ");
    // Two images, one at the 1120 cap: the plan sizes the largest image and sums the rows.
    struct Owned {
        std::vector<std::uint16_t> patches;
        std::vector<std::int32_t> positions;
        std::int32_t cols = 0, rows = 0;
        [[nodiscard]] ex::VisionInput input() const { return {patches, positions, cols, rows}; }
    };
    const auto make = [&](std::int32_t cols, std::int32_t rows_) {
        Owned owned;
        owned.cols = cols;
        owned.rows = rows_;
        owned.patches.assign(static_cast<std::size_t>(cols) * rows_ * kPatch, 0);
        owned.positions.resize(static_cast<std::size_t>(cols) * rows_ * 2);
        for (std::int32_t py = 0; py < rows_; ++py) {
            for (std::int32_t px = 0; px < cols; ++px) {
                const std::size_t index = static_cast<std::size_t>(py) * cols + px;
                owned.positions[2 * index]     = px;
                owned.positions[2 * index + 1] = py;
            }
        }
        return owned;
    };
    const Owned first = make(336, 30), second = make(84, 30);
    const std::vector<ex::VisionInput> items{first.input(), second.input()};
    const ex::VisionWorkspace workspace = ex::plan_vision_workspace(config, geometry, items);
    require(workspace.max_patches == 10080 && workspace.total_soft_tokens == 1120 + 280,
            "the workspace plan's patch or row counts differ");
    require(workspace.max_soft_tokens == 1120, "the workspace plan's soft-token cap differs");
    require(workspace.bytes > workspace.linear_scratch &&
                workspace.linear_scratch >= workspace.pooled_norm,
            "the workspace plan's offsets are not ordered");
    require(workspace.gate_up > workspace.heads && workspace.attended > workspace.product,
            "the workspace plan's buffers overlap");
    // Every candidate owns exactly one vision charge, at its own chunk and tower placement.
    const auto encoder = ex::plan_vision_workspace(config, geometry, std::span<const ex::VisionInput>(items.data(), 1));
    for (const bool offloaded : {false, true}) {
        std::uint64_t previous = 0;
        for (const std::uint32_t chunk : {128U, 2048U}) {
            g4::ProgramOptions options;
            options.max_context = 64;
            options.prefill_chunk = chunk;
            options.use_cuda_graph = false;
            const auto text = g4::Program::plan_device(*model, options, model->config().text.vocab_size);
            options.vision_soft_tokens = 1120;
            options.vision_offload = offloaded;
            const auto vision = g4::Program::plan_device(*model, options, model->config().text.vocab_size);
            const auto staging = offloaded ? ex::vision_staging_bytes(ex::vision_stage_extents(*model)) : 0ULL;
            const std::uint64_t expected = encoder.bytes + 2ULL * kText * chunk + staging;
            require(vision.vision == expected && vision.fixed_bytes() == text.fixed_bytes() + expected,
                    "vision arena, candidate rows or device staging was omitted or charged twice");
            require(vision.curve.minimum_device_reservation_bytes ==
                        text.curve.minimum_device_reservation_bytes + expected &&
                        vision.curve.bytes_per_additional_main_page_group ==
                            text.curve.bytes_per_additional_main_page_group,
                    "vision was not included once in the capacity curve");
            if (previous != 0) {
                require(vision.vision - previous == 2ULL * kText * (2048 - 128),
                        "vision row reservation did not follow the candidate chunk");
            }
            previous = vision.vision;
        }
    }
}

} // namespace

int main() {
    try {
        binds(true);
        binds(false);
        {
            test::gemma4_fixture::ModelFixture fixture(false);
            add_vision(fixture);
            fixture.file.write();
            artifact::Reader reader(fixture.file.entry);
            {
                auto plain = g4::plan_load(reader, models::LoadOptions{});
                require(!plain.weights().vision, "vision bound unrequested");
            }
            auto offload = vision_options();
            offload.vision_offload = true;
            // The tower streams from pinned RAM (§5): accepted with vision, refused without it.
            auto resident_plan = g4::plan_load(reader, vision_options());
            auto offload_plan  = g4::plan_load(reader, offload);
            require(offload_plan.materialization().pinned_capacity_bytes > 0,
                    "the offloaded tower has no pinned block");
            require(resident_plan.materialization().pinned_capacity_bytes == 0, "a resident tower was pinned");
            require(offload_plan.device_bytes() < resident_plan.device_bytes(),
                    "the offloaded tower is still charged to the device");
            auto offload_plain = offload;
            offload_plain.vision = false;
            rejects([&] { (void)g4::plan_load(reader, offload_plain); },
                    "--vision-offload was accepted without --vision");
        }
        {
            // A component the artifact does not carry.
            test::gemma4_fixture::ModelFixture fixture(false);
            fixture.file.write();
            artifact::Reader reader(fixture.file.entry);
            rejects([&] { (void)g4::plan_load(reader, vision_options()); },
                    "vision was accepted without the component");
        }
        {
            // Q4 is not a tower encoding.
            test::gemma4_fixture::ModelFixture fixture(false);
            add_vision(fixture, false, QType::Q4_G64_FP16, QuantLayout::RowSplit);
            fixture.file.write();
            artifact::Reader reader(fixture.file.entry);
            rejects([&] { (void)g4::plan_load(reader, vision_options()); },
                    "a Q4 vision projection was accepted");
        }
        {
            // The text hidden size must be the config's.
            test::gemma4_fixture::ModelFixture fixture(false);
            add_vision(fixture);
            fixture.file.root["components"]["vision"]["config"]["text_hidden_size"] = 64;
            fixture.file.write();
            artifact::Reader reader(fixture.file.entry);
            rejects([&] { (void)g4::plan_load(reader, vision_options()); },
                    "a vision text_hidden_size mismatch was accepted");
        }
        {
            // A missing Use on a vision projection.
            test::gemma4_fixture::ModelFixture fixture(false);
            add_vision(fixture);
            auto& uses = fixture.file.root["uses"];
            for (std::size_t i = 0; i < uses.size(); ++i) {
                if (uses[i]["parameter"].get<std::string>().starts_with("vision/")) {
                    uses.erase(uses.begin() + static_cast<std::ptrdiff_t>(i));
                    break;
                }
            }
            fixture.file.write();
            artifact::Reader reader(fixture.file.entry);
            rejects([&] { (void)g4::plan_load(reader, vision_options()); },
                    "a vision projection without its Use was accepted");
        }
        std::cout << "OK\n";
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
