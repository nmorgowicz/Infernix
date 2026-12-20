// gemma4_expert_rs_k64_v1 open/binder: the native experiment-grade path that a future loader will
// call. It is not wired into production loading and 26B config/load refuses enable_moe_block first.
//
// Without arguments the suite pins the contract arithmetic and the pure refusals (geometry,
// offsets, group size, padding, truncation, coarse groups, A4 residual at I=704). With
// --interop <artifact> <contract.json> <expected-dir> it opens the Python packer's tiny two-layer
// artifact, binds each layer, and compares every expert payload/scale plane, every expert's named
// matrix bytes and every router/norm object with the Python contract and dumps, plus the
// artifact-level refusal matrix.

#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "artifact/gemma4_moe_binding.h"
#include "artifact/reader.h"
#include "models/gemma4/config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::artifact;
using namespace infernix::test::artifact_fixture;
using Shape = std::array<std::uint64_t, 3>;

constexpr std::uint64_t kExperts      = 4;
constexpr std::uint64_t kHidden       = 128;
constexpr std::uint64_t kIntermediate = 192;

std::vector<std::byte> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    std::vector<std::byte> bytes(std::filesystem::file_size(path));
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!file) { throw std::runtime_error("cannot read " + path.string()); }
    return bytes;
}

void put_word(std::vector<std::byte>& bytes, std::uint64_t offset, std::uint16_t word) {
    bytes[offset]     = std::byte(word & 0xFFU);
    bytes[offset + 1] = std::byte(word >> 8);
}

Gemma4ExpertBankContract contract_for(const Gemma4ExpertBankGeometry& geometry,
                                      const std::string& object) {
    Gemma4ExpertBankContract contract;
    contract.object.object     = object;
    contract.format            = geometry.format;
    contract.down_format       = geometry.down_format;
    contract.experts           = geometry.experts;
    contract.hidden            = geometry.hidden;
    contract.intermediate      = geometry.intermediate;
    contract.group_size        = geometry.group_size;
    contract.bits              = geometry.bits;
    contract.down_group_size   = geometry.down_group_size;
    contract.down_bits         = geometry.down_bits;
    contract.record_bytes      = geometry.record_bytes;
    contract.record_stride     = geometry.record_stride;
    contract.layer_bytes       = geometry.payload_bytes();
    contract.gate_offset       = 0;
    contract.up_offset         = geometry.gate.payload_bytes;
    contract.down_offset       = geometry.down_offset();
    contract.down_k            = geometry.down.k;
    contract.down_k_pad        = geometry.down.padded_columns;
    contract.down_logical_groups = geometry.down.k / geometry.down_group_size;
    contract.down_padding_groups = geometry.down.groups_per_row - contract.down_logical_groups;
    contract.padding_groups =
        contract.down_padding_groups * geometry.down.n * geometry.experts;
    contract.padding_bytes =
        contract.padding_groups * (geometry.down_group_size * geometry.down_bits / 8 + 2);
    return contract;
}

void contract_arithmetic() {
    const auto plan = gemma4_expert_bank_geometry(
        QType::Q4_G64_FP16, std::array<std::uint64_t, 3>{kExperts, kHidden, kIntermediate});
    require(plan.group_size == 64 && plan.bits == 4, "the tiny bank is not q4 g64");
    require(plan.gate.n == kIntermediate && plan.gate.k == kHidden &&
                plan.gate.padded_columns == kHidden,
            "gate/up geometry differs from [I,H]");
    require(plan.down.n == kHidden && plan.down.k == kIntermediate &&
                plan.down.padded_columns == 256 && plan.down.groups_per_row == 4,
            "down geometry does not exercise the 192 -> 256 padding");
    require(plan.down.k % 128 != 0, "the tiny down logical K is accidentally 128-aligned");

    const auto contract = contract_for(plan, "bank");
    const auto derived  = gemma4_bank_contract_geometry(contract);
    require(derived.record_bytes == plan.record_bytes &&
                derived.record_stride == plan.record_stride &&
                derived.down_offset() == plan.down_offset() && derived.payload_bytes() ==
                    plan.payload_bytes(),
            "the binder derived different record arithmetic");

    // The real 26B geometry is structurally admissible on the A16 K64 limb path only.
    const auto real = gemma4_expert_bank_geometry(
        QType::Q4_G64_FP16, std::array<std::uint64_t, 3>{128, 2816, 704});
    require(real.record_bytes == 3'255'296 && real.record_stride == 3'256'320 &&
                real.payload_bytes() == 416'808'960,
            "the real bank arithmetic differs from the registered contract");
    require_gemma4_expert_plane_path(ExpertPlanePath::kA16K64, real);
    try {
        require_gemma4_expert_plane_path(ExpertPlanePath::kA4Residual, real);
        throw std::runtime_error("the A4 residual plane path admitted I=704");
    } catch (const ArtifactError& error) {
        const std::string text = error.what();
        require(text.find("128") != std::string::npos &&
                    text.find("A4Planes") != std::string::npos &&
                    text.find("A16") != std::string::npos,
                "the A4 residual refusal does not name its 128-element tile rule");
    }
    require_gemma4_expert_plane_path(
        ExpertPlanePath::kA16K64,
        gemma4_expert_bank_geometry(QType::Q5_G64_FP16,
                                    std::array<std::uint64_t, 3>{kExperts, kHidden, kIntermediate}));
}

void contract_refusals() {
    const auto plan = gemma4_expert_bank_geometry(
        QType::Q4_G64_FP16, std::array<std::uint64_t, 3>{kExperts, kHidden, kIntermediate});
    const auto refused = [](const Gemma4ExpertBankContract& contract, const char* message) {
        rejects<ArtifactError>([&] { (void)gemma4_bank_contract_geometry(contract); }, message);
    };
    {
        // A coarse gate/up with a fine down is admitted; the refusal belongs to the down role.
        const auto coarse_plan = gemma4_expert_bank_geometry(
            QType::Q4_G128_FP16, QType::Q4_G64_FP16,
            std::array<std::uint64_t, 3>{kExperts, kHidden, kIntermediate});
        auto coarse_gate = contract_for(coarse_plan, "bank");
        const auto admitted = gemma4_bank_contract_geometry(coarse_gate);
        require(admitted.format == QType::Q4_G128_FP16 &&
                    admitted.group_size == 128 && admitted.down_group_size == 64,
                "the binder refused a coarse gate/up with a fine down");
        auto contract = contract_for(coarse_plan, "bank");
        contract.down_format = QType::Q4_G128_FP16;
        rejects<ArtifactError>(
            [&] { (void)gemma4_bank_contract_geometry(contract); },
            "the binder accepted a coarse down contract");
        try {
            (void)gemma4_bank_contract_geometry(contract);
        } catch (const ArtifactError& error) {
            const std::string text = error.what();
            require(text.find("down_proj") != std::string::npos &&
                        text.find("multiple") != std::string::npos,
                    "the coarse-group refusal does not name down_proj's K");
        }
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.format = QType::Q4_G256_FP16;
        contract.down_format = QType::Q4_G256_FP16;
        refused(contract, "the binder accepted a coarse down q4_g256");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.format = QType::BF16;
        refused(contract, "the binder accepted a direct format");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.experts = 0;
        refused(contract, "the binder accepted zero experts");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.hidden = 100;
        refused(contract, "the binder accepted a non-64 hidden width");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.intermediate = 96;
        refused(contract, "the binder accepted an intermediate that is not a 64 multiple");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.group_size = 32;
        refused(contract, "the binder accepted a mismatched group size");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.bits = 5;
        refused(contract, "the binder accepted a mismatched word size");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.record_bytes += 1;
        refused(contract, "the binder accepted a mismatched record size");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.record_stride += 4096;
        refused(contract, "the binder accepted a mismatched record stride");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.up_offset += 1;
        refused(contract, "the binder accepted a mismatched up offset");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.down_offset -= 1;
        refused(contract, "the binder accepted a mismatched down offset");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.down_k -= 1;
        refused(contract, "the binder accepted a mismatched down K");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.down_k_pad -= 64;
        refused(contract, "the binder accepted mismatched K padding");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.down_logical_groups -= 1;
        refused(contract, "the binder accepted a mismatched logical group count");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.down_padding_groups += 1;
        refused(contract, "the binder accepted a mismatched padding group count");
    }
    {
        auto contract = contract_for(plan, "bank");
        contract.layer_bytes -= 1;
        refused(contract, "the binder accepted a mismatched layer size");
    }
}

void payload_refusals() {
    const auto plan = gemma4_expert_bank_geometry(
        QType::Q4_G64_FP16, std::array<std::uint64_t, 3>{kExperts, kHidden, kIntermediate});
    const auto contract = contract_for(plan, "bank");
    std::vector<std::byte> clean(static_cast<std::size_t>(plan.payload_bytes()));
    const auto receipt = validate_gemma4_expert_bank_payload(plan, clean, contract);
    require(receipt.experts == kExperts && receipt.matrices == kExperts * 3,
            "the zero bank did not verify");
    require(receipt.padding_groups == contract.padding_groups &&
                receipt.padding_bytes == contract.padding_bytes,
            "the padding receipt differs from the contract arithmetic");

    // A digest on the same bytes must be refused; the zero hash is never a valid SHA-256 for a
    // nonempty bank, and an empty contract digest means "not supplied".
    {
        auto hashed = contract;
        hashed.object.sha256 = std::string(64, '0');
        rejects<ArtifactError>(
            [&] { (void)validate_gemma4_expert_bank_payload(plan, clean, hashed); },
            "the binder accepted a wrong bank digest");
        auto malformed = contract;
        malformed.object.sha256 = "ABCDEF";
        rejects<ArtifactError>(
            [&] { (void)validate_gemma4_expert_bank_payload(plan, clean, malformed); },
            "the binder accepted a malformed digest");
    }

    const auto refused_bytes = [&](std::span<const std::byte> bytes, const char* message) {
        rejects<ArtifactError>(
            [&] { (void)validate_gemma4_expert_bank_payload(plan, bytes, contract); }, message);
    };
    {
        auto bytes = clean;
        bytes.pop_back();
        refused_bytes(bytes, "a truncated bank was accepted");
    }
    {
        auto bytes = clean;
        bytes.push_back(std::byte{0});
        refused_bytes(bytes, "an overlong bank was accepted");
    }
    {
        auto bytes = clean;
        // Row 0's complete padding group is physical group 3 (three logical g64 groups).
        put_word(bytes, plan.down.scale_offset + 2 * 3, 0x3C00);
        refused_bytes(bytes, "a nonzero padding scale was accepted");
    }
    {
        auto bytes = clean;
        bytes[plan.down_offset()] = std::byte{1};
        refused_bytes(bytes, "a zero scale hiding a nonzero code was accepted");
    }
    {
        auto bytes = clean;
        bytes[plan.record_stride - 1] = std::byte{1};
        refused_bytes(bytes, "a nonzero record tail was accepted");
    }
    {
        auto bytes = clean;
        put_word(bytes, plan.down.scale_offset, 0xBC00); // -1.0
        refused_bytes(bytes, "a negative logical scale was accepted");
    }
    {
        auto bytes = clean;
        auto wrong = contract;
        wrong.layer_bytes -= 1;
        rejects<ArtifactError>(
            [&] { (void)validate_gemma4_expert_bank_payload(plan, bytes, wrong); },
            "the binder accepted a contract layer size disagreement");
    }
}

void artifact_config_refusal() {
    // plan_load parses the text config before it constructs Bindings. The former blanket MoE refusal
    // is gone; the implemented route has a capability admission instead. A full tiny MoE config is
    // admitted, and the unsupported combinations below are refused by name before allocation.
    Directory directory;
    auto& text = directory.components["text"];
    Json base = {
        {"architectures", {"Gemma4ForCausalLM"}},
        {"model_type", "gemma4_text"},
        {"hidden_size", 128},
        {"vocab_size", 256},
        {"num_hidden_layers", 2},
        {"max_position_embeddings", 1024},
        {"intermediate_size", 192},
        {"num_attention_heads", 4},
        {"head_dim", 64},
        {"global_head_dim", 128},
        {"num_key_value_heads", 2},
        {"num_global_key_value_heads", 1},
        {"layer_types", {"sliding_attention", "full_attention"}},
        {"sliding_window", 64},
        {"rms_norm_eps", 1e-6},
        {"final_logit_softcapping", 30.0},
        {"tie_word_embeddings", true},
        {"hidden_activation", "gelu_pytorch_tanh"},
        {"attention_scale", 1.0},
        {"embed_normalizer", 11.3137085},
        {"rope_sliding_theta", 10000.0},
        {"rope_global_theta", 1000000.0},
        {"partial_rotary_factor", 0.25},
        {"prope_pairs", 16},
        {"prope_rotary_dim", 32},
        {"prope_theta_eff", 31.6227766},
        {"enable_moe_block", true},
        {"attention_k_eq_v", true},
        {"num_experts", 8},
        {"moe_intermediate_size", 64},
        {"top_k_experts", 8},
    };
    text.config = base;
    const auto admitted = models::gemma4::parse_config(directory, models::LoadOptions{});
    require(admitted.text.enable_moe_block && admitted.text.attention_k_eq_v &&
                admitted.text.num_experts == 8 && admitted.text.top_k_experts == 8,
            "the implemented 26B text config was not admitted");

    auto expect_refusal = [&](Json config, const char* needle) {
        text.config = std::move(config);
        try {
            (void)models::gemma4::parse_config(directory, models::LoadOptions{});
            throw std::runtime_error(std::string("the config accepted a route without ") + needle);
        } catch (const ArtifactError& error) {
            const std::string message = std::string("the refusal does not name ") + needle + ": " + error.what();
            require(std::string(error.what()).find(needle) != std::string::npos, message.c_str());
        }
    };
    auto without = [&](const char* field) {
        auto config = base;
        config.erase(field);
        return config;
    };
    expect_refusal(without("attention_k_eq_v"), "attention_k_eq_v");
    {
        auto config = base;
        config["attention_k_eq_v"] = false;
        expect_refusal(config, "attention_k_eq_v");
    }
    {
        auto config = base;
        config["top_k_experts"] = 7;
        expect_refusal(config, "top_k_experts");
    }
    {
        auto config = base;
        config["moe_intermediate_size"] = 63;
        expect_refusal(config, "divisible by 64");
    }
}

Gemma4ObjectContract parse_object(const Json& value) {
    return {value.at("object").get<std::string>(), value.at("sha256").get<std::string>()};
}

Gemma4TensorContract parse_tensor(const Json& value) {
    Gemma4TensorContract contract;
    contract.object = parse_object(value);
    for (const auto& dim : value.at("shape")) {
        contract.shape.push_back(dim.get<std::uint64_t>());
    }
    return contract;
}

Gemma4MoeLayerContract parse_layer(const Json& value) {
    Gemma4MoeLayerContract contract;
    const auto& bank = value.at("bank");
    contract.bank.object       = parse_object(bank);
    contract.bank.format       = parse_format(bank.at("format").get<std::string>());
    contract.bank.down_format  = parse_format(bank.at("down_format").get<std::string>());
    contract.bank.experts      = bank.at("experts").get<std::uint64_t>();
    contract.bank.hidden       = bank.at("hidden").get<std::uint64_t>();
    contract.bank.intermediate = bank.at("intermediate").get<std::uint64_t>();
    contract.bank.group_size   = bank.at("group_size").get<std::uint64_t>();
    contract.bank.bits         = bank.at("bits").get<std::uint64_t>();
    contract.bank.down_group_size = bank.at("down_group_size").get<std::uint64_t>();
    contract.bank.down_bits       = bank.at("down_bits").get<std::uint64_t>();
    contract.bank.record_bytes = bank.at("record_bytes").get<std::uint64_t>();
    contract.bank.record_stride = bank.at("record_stride").get<std::uint64_t>();
    contract.bank.layer_bytes  = bank.at("layer_bytes").get<std::uint64_t>();
    contract.bank.gate_offset  = bank.at("gate_offset").get<std::uint64_t>();
    contract.bank.up_offset    = bank.at("up_offset").get<std::uint64_t>();
    contract.bank.down_offset  = bank.at("down_offset").get<std::uint64_t>();
    contract.bank.down_k       = bank.at("down_k").get<std::uint64_t>();
    contract.bank.down_k_pad   = bank.at("down_k_pad").get<std::uint64_t>();
    contract.bank.down_logical_groups = bank.at("down_logical_groups").get<std::uint64_t>();
    contract.bank.down_padding_groups = bank.at("down_padding_groups").get<std::uint64_t>();
    contract.bank.padding_groups = bank.at("padding_groups").get<std::uint64_t>();
    contract.bank.padding_bytes  = bank.at("padding_bytes").get<std::uint64_t>();
    contract.router_projection   = parse_tensor(value.at("router_projection"));
    contract.router_scale        = parse_tensor(value.at("router_scale"));
    contract.per_expert_scale    = parse_tensor(value.at("per_expert_scale"));
    contract.pre_feedforward_norm_2 = parse_tensor(value.at("pre_feedforward_norm_2"));
    contract.post_feedforward_norm_1 = parse_tensor(value.at("post_feedforward_norm_1"));
    contract.post_feedforward_norm_2 = parse_tensor(value.at("post_feedforward_norm_2"));
    return contract;
}

std::span<const std::byte> bytes_of_words(std::span<const std::uint16_t> values) {
    return std::as_bytes(values);
}

void compare_expected(std::span<const std::byte> got, const std::filesystem::path& path,
                      const char* message) {
    const auto want = read_file(path);
    if (want.size() != got.size() || !std::equal(want.begin(), want.end(), got.begin())) {
        throw std::runtime_error(message);
    }
}

void interop(const std::filesystem::path& artifact_path,
             const std::filesystem::path& contract_path,
             const std::filesystem::path& expected) {
    std::ifstream contract_file(contract_path);
    if (!contract_file) { throw std::runtime_error("cannot open the contract"); }
    Json root;
    contract_file >> root;
    require(root.at("layout").get<std::string>() == "gemma4_expert_rs_k64_v1",
            "the contract is not the registered layout");
    require(root.at("experts").get<std::uint64_t>() == kExperts &&
                root.at("hidden").get<std::uint64_t>() == kHidden &&
                root.at("intermediate").get<std::uint64_t>() == kIntermediate,
            "the contract shape is not the tiny fixture");

    Reader reader(artifact_path);
    const auto& layers = root.at("layers");
    require(layers.size() == 2, "the fixture must have two layers");
    std::vector<Gemma4MoeLayerContract> contracts;
    for (const auto& layer : layers) { contracts.push_back(parse_layer(layer)); }

    for (std::size_t index = 0; index < contracts.size(); ++index) {
        const auto layer = static_cast<int>(index);
        const auto& contract = contracts[index];
        const Gemma4MoeLayerBinding binding(reader, contract);
        const auto& geometry = binding.geometry();
        require(geometry.experts == kExperts && geometry.hidden == kHidden &&
                    geometry.intermediate == kIntermediate,
                "the bound geometry differs from the contract");
        require(binding.receipt().padding_groups == contract.bank.padding_groups &&
                    binding.receipt().padding_bytes == contract.bank.padding_bytes,
                "the native padding receipt differs from the Python contract");
        require(binding.bank().size() == contract.bank.layer_bytes,
                "the bound bank size differs from the contract");
        require(binding.router_projection().size() == kExperts * kHidden &&
                    binding.router_scale().size() == kHidden &&
                    binding.per_expert_scale().size() == kExperts &&
                    binding.pre_feedforward_norm_2().size() == kHidden &&
                    binding.post_feedforward_norm_1().size() == kHidden &&
                    binding.post_feedforward_norm_2().size() == kHidden,
                "a router/norm tensor has the wrong element count");

        // Every expert's gate/up/down payload and the named expert's full scale plane.
        for (std::uint64_t expert = 0; expert < kExperts; ++expert) {
            const auto bound = binding.expert(expert);
            const std::array<std::pair<const Gemma4MatrixBinding*, const char*>, 3> matrices{{
                {&bound.gate, "gate"},
                {&bound.up, "up"},
                {&bound.down, "down"},
            }};
            for (const auto& [matrix, name] : matrices) {
                compare_expected(matrix->payload,
                                 expected / ("layer" + std::to_string(layer) + "_e" +
                                             std::to_string(expert) + "_" + name + ".bin"),
                                 "a native expert payload differs from the Python packer");
                require(matrix->codes == matrix->payload.data(), "codes does not start the payload");
                require(matrix->scales == matrix->payload.data() + matrix->plan.scale_offset,
                        "scales pointer differs from the plan offset");
                require((matrix->plan.high_bytes == 0) == (matrix->high == nullptr),
                        "the high-plane pointer disagrees with the format");
            }
        }
        const auto named = binding.expert(3);
        for (const auto& [matrix, name] : std::array<std::pair<const Gemma4MatrixBinding*, const char*>, 3>{
                 {{&named.gate, "gate"}, {&named.up, "up"}, {&named.down, "down"}}}) {
            compare_expected(std::span<const std::byte>(matrix->scales, matrix->plan.scale_bytes),
                             expected / ("layer" + std::to_string(layer) + "_e3_" + name +
                                         ".scales.bin"),
                             "a named expert's scale plane differs from the Python packer");
            // The Q5 high plane is inside the payload compared above; the separate dump is the
            // logical scale plane, which the native plan addresses explicitly.
        }
        compare_expected(bytes_of_words(binding.router_projection()),
                         expected / ("layer" + std::to_string(layer) + "_router_projection.bin"),
                         "router.proj.weight differs from the Python packer");
        compare_expected(bytes_of_words(binding.router_scale()),
                         expected / ("layer" + std::to_string(layer) + "_router_scale.bin"),
                         "router.scale differs from the Python packer");
        compare_expected(bytes_of_words(binding.per_expert_scale()),
                         expected / ("layer" + std::to_string(layer) + "_per_expert_scale.bin"),
                         "router.per_expert_scale differs from the Python packer");
        compare_expected(bytes_of_words(binding.pre_feedforward_norm_2()),
                         expected / ("layer" + std::to_string(layer) + "_pre_feedforward_norm_2.bin"),
                         "pre_feedforward_layernorm_2 differs from the Python packer");
        compare_expected(bytes_of_words(binding.post_feedforward_norm_1()),
                         expected / ("layer" + std::to_string(layer) + "_post_feedforward_norm_1.bin"),
                         "post_feedforward_layernorm_1 differs from the Python packer");
        compare_expected(bytes_of_words(binding.post_feedforward_norm_2()),
                         expected / ("layer" + std::to_string(layer) + "_post_feedforward_norm_2.bin"),
                         "post_feedforward_layernorm_2 differs from the Python packer");
    }

    // ---- Artifact-level refusal matrix -------------------------------------------------------
    const auto refuse_binding = [&](const Gemma4MoeLayerContract& contract,
                                    ExpertPlanePath path, const char* message) {
        rejects<ArtifactError>(
            [&] { (void)Gemma4MoeLayerBinding(reader, contract, path); }, message);
    };
    {
        auto bad = contracts[0];
        bad.bank.object.sha256[0] = bad.bank.object.sha256[0] == '0' ? '1' : '0';
        refuse_binding(bad, ExpertPlanePath::kA16K64, "the binder accepted a wrong bank hash");
    }
    {
        auto bad = contracts[0];
        bad.bank.format = QType::Q5_G64_FP16;
        refuse_binding(bad, ExpertPlanePath::kA16K64,
                       "the binder accepted a contract/artifact format disagreement");
    }
    {
        auto bad = contracts[0];
        bad.bank.group_size = 32;
        refuse_binding(bad, ExpertPlanePath::kA16K64, "the binder accepted a wrong group size");
    }
    {
        auto bad = contracts[0];
        bad.bank.down_offset += 1;
        refuse_binding(bad, ExpertPlanePath::kA16K64, "the binder accepted a wrong down offset");
    }
    {
        auto bad = contracts[0];
        bad.bank.experts += 1;
        refuse_binding(bad, ExpertPlanePath::kA16K64, "the binder accepted a wrong expert count");
    }
    {
        auto bad = contracts[0];
        bad.bank.layer_bytes -= 1;
        refuse_binding(bad, ExpertPlanePath::kA16K64, "the binder accepted a truncated layer size");
    }
    {
        auto bad = contracts[0];
        bad.bank.padding_groups += 1;
        refuse_binding(bad, ExpertPlanePath::kA16K64, "the binder accepted a wrong padding receipt");
    }
    {
        auto bad = contracts[0];
        bad.bank.object.object = contracts[0].router_projection.object.object;
        refuse_binding(bad, ExpertPlanePath::kA16K64, "the binder accepted a non-bank object");
    }
    {
        auto bad = contracts[0];
        bad.router_projection.shape = {kExperts, kHidden / 2};
        refuse_binding(bad, ExpertPlanePath::kA16K64,
                       "the binder accepted a wrong router shape");
    }
    {
        auto bad = contracts[0];
        bad.router_projection.object.sha256[0] =
            bad.router_projection.object.sha256[0] == '0' ? '1' : '0';
        refuse_binding(bad, ExpertPlanePath::kA16K64,
                       "the binder accepted a wrong router hash");
    }
    {
        auto bad = contracts[0];
        bad.bank.object.object = "missing.bank";
        refuse_binding(bad, ExpertPlanePath::kA16K64, "the binder accepted a missing bank object");
    }
    {
        auto bad = contracts[0];
        bad.bank.format = QType::Q4_G128_FP16;
        refuse_binding(bad, ExpertPlanePath::kA16K64, "the binder accepted a coarse q4_g128 bank");
    }
    {
        // A4Planes<G>'s whole-128 K tile refuses the real I=704 before any object is read, even
        // though the tiny artifact itself is well formed.
        Gemma4MoeLayerContract layer;
        layer.bank = contract_for(gemma4_expert_bank_geometry(
                                      QType::Q4_G64_FP16,
                                      std::array<std::uint64_t, 3>{128, 2816, 704}),
                                  "missing.real.bank");
        try {
            (void)Gemma4MoeLayerBinding(reader, layer, ExpertPlanePath::kA4Residual);
            throw std::runtime_error("the binder admitted A4 residual planes at I=704");
        } catch (const ArtifactError& error) {
            const std::string text = error.what();
            require(text.find("A4Planes") != std::string::npos &&
                        text.find("128") != std::string::npos,
                    "the A4 residual binder refusal does not name its tile rule");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        contract_arithmetic();
        contract_refusals();
        payload_refusals();
        artifact_config_refusal();
        if (argc == 5 && std::string(argv[1]) == "--interop") {
            interop(argv[2], argv[3], argv[4]);
        } else if (argc != 1) {
            throw std::runtime_error(
                "usage: test_gemma4_moe_bind [--interop <artifact> <contract.json> <expected-dir>]");
        }
        std::cout << "gemma4 MoE binder checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
