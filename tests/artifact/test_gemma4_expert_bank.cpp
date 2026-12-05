// gemma4_expert_rs_k64_v1: the registered native bank identity, its exact record arithmetic, its
// fail-closed refusals and the Python-writer interop pack. Reader only: no router, combine, binder or
// kernel path is exercised or implied.

#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "artifact/gemma4_expert_bank.h"
#include "artifact/reader.h"
#include "core/weight_view.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::artifact;
using namespace infernix::test::artifact_fixture;
using Shape = std::array<std::uint64_t, 3>;

Shape shape_of(std::uint64_t experts, std::uint64_t hidden, std::uint64_t intermediate) {
    return {experts, hidden, intermediate};
}

void contract_arithmetic() {
    const auto shape = shape_of(128, 2816, 704);
    struct Expected {
        QType format;
        std::uint64_t gate_payload, down_payload, record, stride, layer;
    };
    const std::array expected{
        Expected{QType::Q4_G32_FP16, 1'115'136, 1'216'512, 3'446'784, 3'448'832, 441'450'496},
        Expected{QType::Q4_G64_FP16, 1'053'184, 1'148'928, 3'255'296, 3'256'320, 416'808'960},
        Expected{QType::Q5_G64_FP16, 1'300'992, 1'419'264, 4'021'248, 4'022'272, 514'850'816},
    };
    for (const auto& want : expected) {
        const auto plan = gemma4_expert_bank_geometry(want.format, shape);
        require(plan.gate.payload_bytes == want.gate_payload, "gate/up payload differs from the contract");
        require(plan.up.payload_bytes == want.gate_payload, "up payload differs from gate");
        require(plan.down.payload_bytes == want.down_payload, "down payload differs from the contract");
        require(plan.down_offset() == 2 * want.gate_payload, "down offset differs from the contract");
        require(plan.record_bytes == want.record && plan.record_stride == want.stride &&
                    plan.payload_bytes() == want.layer,
                "record or layer arithmetic differs from the contract");
        require(plan.down.padded_columns == 768 && plan.down.groups_per_row * plan.group_size == 768 &&
                    plan.down.k == 704,
                "down K padding differs from 704 -> 768");

        const auto weight = weight_geometry(want.format, QuantLayout::Gemma4ExpertRsK64, shape);
        require(weight.record_bytes == plan.record_bytes && weight.record_stride == plan.record_stride &&
                    weight.bytes == plan.payload_bytes() && weight.alignment == 4096 &&
                    weight.group_size == plan.group_size,
                "weight_geometry differs from the bank plan");
        const auto planes = expert_bank_layout(weight, nullptr);
        require(planes.experts == 128 && planes.hidden == 2816 && planes.intermediate == 704 &&
                    planes.gate_up_bytes == plan.down_offset() && planes.multipliers == nullptr,
                "expert_bank_layout lost the bank's record arithmetic");
    }

    // The Python registry's tiny pack shape also exercises a non-128-multiple down K.
    const auto tiny = gemma4_expert_bank_geometry(QType::Q4_G64_FP16, shape_of(2, 128, 64));
    require(tiny.gate.payload_bytes == 4352 && tiny.gate.padded_columns == 128 &&
                tiny.down.payload_bytes == 8704 && tiny.down.padded_columns == 128 &&
                tiny.record_bytes == 17'408 && tiny.record_stride == 20'480 &&
                tiny.payload_bytes() == 40'960,
            "the tiny pack's arithmetic differs from the Python packer");

    require(parse_layout("gemma4_expert_rs_k64_v1") == QuantLayout::Gemma4ExpertRsK64,
            "the container parser lost the layout name");
    require(layout_name(QuantLayout::Gemma4ExpertRsK64) == "gemma4_expert_rs_k64_v1",
            "the container writer lost the layout name");
    require(is_expert_bank_layout(QuantLayout::Gemma4ExpertRsK64), "the layout is not an expert bank");
}

void geometry_refusals() {
    const auto shape = shape_of(128, 2816, 704);
    const auto refused = [&](QType format, Shape dims, const char* message) {
        rejects<std::invalid_argument>(
            [&] { (void)gemma4_expert_bank_geometry(format, dims); }, message);
    };
    refused(QType::BF16, shape, "the bank accepted a direct format");
    refused(QType::Q8_G32_FP16, shape, "the bank accepted q8_g32");
    refused(QType::Q6_G64_FP16, shape, "the bank accepted q6_g64");
    refused(QType::Q2_G64_FP16, shape, "the bank accepted q2_g64");
    refused(QType::Q4_G128_FP16, shape, "the bank accepted coarse q4_g128");
    refused(QType::Q4_G256_FP16, shape, "the bank accepted coarse q4_g256");
    refused(QType::Q4_G64_FP16, shape_of(128, 2816, 96), "the bank accepted I=96");
    refused(QType::Q4_G64_FP16, shape_of(128, 100, 704), "the bank accepted H=100");
    refused(QType::Q4_G64_FP16, shape_of(0, 128, 64), "the bank accepted zero experts");
    rejects<std::invalid_argument>(
        [&] {
            (void)gemma4_expert_bank_geometry(QType::Q4_G64_FP16,
                                              std::array<std::uint64_t, 2>{128, 2816});
        },
        "the bank accepted a rank-2 shape");

    rejects<std::invalid_argument>(
        [&] {
            (void)weight_geometry(QType::Q4_G128_FP16, QuantLayout::Gemma4ExpertRsK64, shape);
        },
        "weight_geometry accepted a coarse-group bank");
    rejects<std::invalid_argument>(
        [&] { (void)weight_geometry(QType::BF16, QuantLayout::Gemma4ExpertRsK64, shape); },
        "weight_geometry accepted a direct-format bank");
    rejects<std::invalid_argument>(
        [&] {
            (void)weight_geometry(QType::Q4_G64_FP16, QuantLayout::Gemma4ExpertRsK64,
                                  std::array<std::uint64_t, 2>{128, 2816});
        },
        "weight_geometry accepted a rank-2 bank");

    // The bank binds through its RowSplit planes, never as one dense Weight or a row view.
    const auto weight = weight_geometry(QType::Q4_G64_FP16, QuantLayout::Gemma4ExpertRsK64,
                                        shape_of(1, 128, 64));
    std::vector<std::byte> bytes(weight.bytes);
    const WeightParent parent{weight, bytes.data()};
    const WeightView view{{1, 128, 64}, {{&parent, 0, weight.elements}}};
    rejects<std::invalid_argument>([&] { (void)native_weight(view); },
                                   "a bank bound as one native Weight");
    rejects<std::invalid_argument>(
        [&] { (void)weight_row_planes({&parent, 0, weight.elements}); },
        "a bank produced a row view");

    // Coarse-group refusal names the reason, not only the format.
    try {
        (void)gemma4_expert_bank_geometry(QType::Q4_G128_FP16, shape);
        throw std::runtime_error("coarse-group refusal did not throw");
    } catch (const std::invalid_argument& error) {
        const std::string text = error.what();
        require(text.find("down_proj") != std::string::npos &&
                    text.find("multiple") != std::string::npos,
                "the coarse-group refusal does not name down_proj's K");
    }
}

void plane_admission() {
    using namespace infernix::ops::offloaded_moe;
    require(expert_plane_shape_admitted(ExpertPlanePath::kA16K64, 2816, 704),
            "the A16 K64 limb path refused I=704");
    require(expert_plane_shape_admitted(ExpertPlanePath::kA16K64, 128, 64),
            "the A16 K64 limb path refused the tiny pack");
    require(!expert_plane_shape_admitted(ExpertPlanePath::kA4Residual, 2816, 704),
            "the A4 residual path admitted I=704");
    require(!expert_plane_shape_admitted(ExpertPlanePath::kA4Residual, 128, 64),
            "the A4 residual path admitted I=64");
    require(expert_plane_shape_admitted(ExpertPlanePath::kA4Residual, 2816, 768),
            "the A4 residual path refused a 128-divisible shape");
    require(!expert_plane_shape_admitted(ExpertPlanePath::kA16K64, 2816, 96),
            "the A16 K64 limb path admitted a non-64 multiple");

    try {
        require_expert_plane_admission(ExpertPlanePath::kA4Residual, 2816, 704);
        throw std::runtime_error("A4 residual admission did not throw at I=704");
    } catch (const std::invalid_argument& error) {
        const std::string text = error.what();
        require(text.find("128") != std::string::npos && text.find("A4Planes") != std::string::npos &&
                    text.find("A16") != std::string::npos,
                "the A4 residual refusal does not name its 128-element tile rule");
    }
    require_expert_plane_admission(ExpertPlanePath::kA16K64, 2816, 704);

    // No ExpertShape is registered for 2816/704 and no gate is admitted there: the reader identity
    // does not become a compute route.
    const ExpertShape bank{2816, 704};
    require(!registered_shape(bank), "2816/704 became a registered expert shape");
    require(!gate_admitted(bank, infernix::ops::canon::GateFunction::kSwiglu), "SwiGLU was admitted at 2816/704");
    require(!gate_admitted(bank, infernix::ops::canon::GateFunction::kGegluTanh), "GeGLU was admitted at 2816/704");
}

void put_word(std::vector<std::byte>& bytes, std::uint64_t offset, std::uint16_t word) {
    bytes[offset]     = std::byte(word & 0xFFU);
    bytes[offset + 1] = std::byte(word >> 8);
}

void verifier_refusals() {
    const auto plan = gemma4_expert_bank_geometry(QType::Q4_G64_FP16, shape_of(2, 128, 64));
    const std::vector<std::byte> clean(plan.payload_bytes());
    const auto receipt = verify_gemma4_expert_bank(plan, clean);
    require(receipt.experts == 2 && receipt.matrices == 6, "the zero bank did not verify");
    require(receipt.padding_groups == 2 * 128, "the zero bank's padding group count differs");
    require(receipt.padding_bytes == 2 * 128 * 34, "the zero bank's padding byte count differs");

    // A finite nonzero logical scale over zero codes is canonical (represented weights are zero).
    {
        auto bytes = clean;
        put_word(bytes, plan.down_offset() + plan.down.scale_offset, 0x3C00);
        (void)verify_gemma4_expert_bank(plan, bytes);
    }

    const auto refused = [&](const std::vector<std::byte>& bytes, const char* message) {
        rejects<std::invalid_argument>(
            [&] { (void)verify_gemma4_expert_bank(plan, bytes); }, message);
    };
    {
        auto bytes = clean;
        bytes.pop_back();
        refused(bytes, "a truncated bank was accepted");
    }
    {
        auto bytes = clean;
        bytes.push_back(std::byte{0});
        refused(bytes, "an overlong bank was accepted");
    }
    {
        auto bytes = clean;
        bytes[plan.record_stride - 1] = std::byte{1};
        refused(bytes, "a nonzero record tail was accepted");
    }
    {
        auto bytes = clean;
        // Down row 0, physical group 1 is the whole padding group (logical K = 64, group = 64).
        put_word(bytes, plan.down_offset() + plan.down.scale_offset + 2, 0x3C00);
        refused(bytes, "a nonzero padding scale was accepted");
    }
    {
        auto bytes = clean;
        bytes[plan.down_offset() + plan.down.base_bytes_per_group] = std::byte{1};
        refused(bytes, "a nonzero padding code was accepted");
    }
    {
        auto bytes = clean;
        put_word(bytes, plan.down_offset() + plan.down.scale_offset, 0xBC00); // -1.0
        refused(bytes, "a negative logical scale was accepted");
    }
    {
        auto bytes = clean;
        put_word(bytes, plan.down_offset() + plan.down.scale_offset, 0x7C00); // +inf
        refused(bytes, "a non-finite logical scale was accepted");
    }
    {
        auto bytes = clean;
        bytes[plan.down_offset()] = std::byte{1}; // logical group 0 has scale +0.0
        refused(bytes, "a zero scale hiding a nonzero code was accepted");
    }

    // Q5: the high plane is checked in both the logical and the padding group.
    const auto q5 = gemma4_expert_bank_geometry(QType::Q5_G64_FP16, shape_of(1, 128, 64));
    const std::vector<std::byte> q5_clean(q5.payload_bytes());
    (void)verify_gemma4_expert_bank(q5, q5_clean);
    {
        auto bytes = q5_clean;
        bytes[q5.down_offset() + q5.down.high_offset] = std::byte{1};
        rejects<std::invalid_argument>(
            [&] { (void)verify_gemma4_expert_bank(q5, bytes); },
            "a Q5 high-plane code under a zero scale was accepted");
    }
    {
        auto bytes = q5_clean;
        bytes[q5.down_offset() + q5.down.high_offset + q5.down.high_bytes_per_group] = std::byte{1};
        rejects<std::invalid_argument>(
            [&] { (void)verify_gemma4_expert_bank(q5, bytes); },
            "a nonzero Q5 padding high-plane code was accepted");
    }

    // A geometry whose record arithmetic is inconsistent is refused before any byte walk.
    auto broken = plan;
    broken.record_stride = broken.record_bytes - 1;
    rejects<std::invalid_argument>(
        [&] { (void)verify_gemma4_expert_bank(broken, clean); },
        "an inconsistent record stride was accepted");
}

std::vector<std::byte> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open expected payload " + path.string()); }
    std::vector<std::byte> bytes(std::filesystem::file_size(path));
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!file) { throw std::runtime_error("cannot read expected payload " + path.string()); }
    return bytes;
}

void interop(const std::filesystem::path& artifact_path, const std::filesystem::path& expected) {
    std::ifstream manifest_file(expected / "geometry.json");
    if (!manifest_file) { throw std::runtime_error("cannot open geometry.json"); }
    Json manifest;
    manifest_file >> manifest;
    const auto number = [&](const char* key) { return manifest.at(key).get<std::uint64_t>(); };

    Reader reader(artifact_path);
    const auto handle = reader.find(manifest.at("object").get<std::string>());
    const auto& geometry = reader.geometry(handle);
    require(geometry.layout == QuantLayout::Gemma4ExpertRsK64, "the artifact lost the layout identity");
    require(geometry.format == parse_format(manifest.at("format").get<std::string>()),
            "the artifact lost the bank format");
    const auto down_format = manifest.contains("down_format")
                                 ? parse_format(manifest.at("down_format").get<std::string>())
                                 : geometry.format;
    require(geometry.down_format == down_format, "the artifact lost the down-role format");
    require(number("experts") == geometry.shape.at(0) && number("hidden") == geometry.shape.at(1) &&
                number("intermediate") == geometry.shape.at(2),
            "the artifact shape differs from the Python pack");
    require(number("record_bytes") == geometry.record_bytes &&
                number("record_stride") == geometry.record_stride &&
                number("payload_bytes") == geometry.bytes,
            "the native geometry differs from the Python pack's record arithmetic");

    const auto plan = gemma4_expert_bank_geometry(geometry.format, geometry.down_format, geometry.shape);
    require(plan.record_bytes == number("record_bytes") &&
                plan.record_stride == number("record_stride") &&
                plan.down_offset() == number("down_offset") &&
                plan.down.k == number("down_k") && plan.down.padded_columns == number("down_k_pad"),
            "the native bank plan differs from the Python contract");

    const auto bytes = reader.read_object(handle);
    require(bytes.size() == plan.payload_bytes(), "the artifact object size differs from the plan");
    const auto receipt = verify_gemma4_expert_bank(plan, bytes);
    require(receipt.padding_groups == number("padding_groups") &&
                receipt.padding_bytes == number("padding_bytes"),
            "the native padding receipt differs from the Python verifier");

    struct MatrixName {
        const char* name;
        std::uint64_t offset;
        std::uint64_t bytes;
    };
    const std::array matrices{
        MatrixName{"gate", 0, plan.gate.payload_bytes},
        MatrixName{"up", plan.gate.payload_bytes, plan.up.payload_bytes},
        MatrixName{"down", plan.down_offset(), plan.down.payload_bytes},
    };
    for (std::uint64_t expert = 0; expert < plan.experts; ++expert) {
        for (const auto& matrix : matrices) {
            const auto want = read_file(expected / ("e" + std::to_string(expert) + "_" + matrix.name + ".bin"));
            require(want.size() == matrix.bytes, "an expected matrix payload has the wrong size");
            const auto* got = bytes.data() + plan.record_offset(expert) + matrix.offset;
            require(std::equal(want.begin(), want.end(), got),
                    "a native matrix payload differs byte-for-byte from the Python packer");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        contract_arithmetic();
        geometry_refusals();
        plane_admission();
        verifier_refusals();
        if (argc == 4 && std::string(argv[1]) == "--interop") {
            interop(argv[2], argv[3]);
        } else if (argc != 1) {
            throw std::runtime_error("usage: test_gemma4_expert_bank [--interop <artifact> <expected-dir>]");
        }
        std::cout << "gemma4 expert bank reader checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
