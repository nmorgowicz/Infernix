// GPU RowSplit A16 GeGLU expert operator over a packed gemma4_expert_rs_k64_v1 bank.
//
// Implementation under test:
//   src/ops/gemma4_moe/rowsplit_a16_expert.{h,cu}   the device kernels
//   src/models/gemma4/execution/gpu_expert.{h,cpp}  the runtime adapter/workspace
// Oracles: the untouched test-only CPU reference (models/gemma4/reference/moe_reference.cpp) and
// the independent CPU host route (execution/host_expert.cpp) decode the same bank; the GPU must be
// bit-identical to both. A test-local raw-plan CPU oracle covers the matrix-level boundary fixtures
// (padding lanes, terminal pulses, explicit zero-padded K128) that have no bank geometry.
//
// Coverage:
//   * real [128, 2816, 704] q4_g32/q4_g64/q5_g64: router top-8 plus endpoints, diverse activation
//     variants (ordinary, wide dynamic range, tiny, cancellation, non-finite), GPU vs host vs
//     reference bit-identical for y/gate/up/middle, k64 and k128 traversals identical;
//   * exhaustive 128-expert tiny [128, 128, 192] coverage for all three formats;
//   * one routed selected-expert pipeline (encode once, W experts, ascending-slot combine) at
//     widths 1/2/4/8/16/32, slot-placement invariance, and combine bits against a CPU oracle;
//   * matrix-boundary fixtures: K64 vs explicitly zero-padded K128 on the same encoded weights,
//     logical terminal lanes 639/640/703, padding lanes 704..767 and 64-lane padding, guard bytes;
//   * negative/refusal cases: malformed plans, wrong geometry, out-of-range expert, null pointers.
// Guarded device buffers catch out-of-bounds writes. No model load or quality claim.

#include "artifact/gemma4_expert_bank.h"
#include "core/device.h"
#include "models/gemma4/execution/gpu_expert.h"
#include "models/gemma4/execution/host_expert.h"
#include "models/gemma4/reference/moe_reference.h"
#include "ops/common/canonical_math.h"
#include "ops/gemma4_moe/rowsplit_a16_expert.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::gemma4;
namespace canon = infernix::ops::canon;
namespace gpuops = infernix::ops::gemma4_moe;
using Shape = std::array<std::uint64_t, 3>;

constexpr std::uint64_t kRealExperts      = 128;
constexpr std::uint64_t kRealHidden       = 2816;
constexpr std::uint64_t kRealIntermediate = 704;

[[noreturn]] void fail(const std::string& detail) {
    throw std::runtime_error("gemma4 gpu expert test: " + detail);
}

void require(bool condition, const std::string& detail) {
    if (!condition) { fail(detail); }
}

template <class Error, class Fn>
std::string rejection(Fn&& fn, const std::string& message) {
    try {
        fn();
    } catch (const Error& error) { return error.what(); }
    fail(message);
}

std::uint16_t bf(float value) { return canon::f32_to_bf16_rn(value); }

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

void store_u16_le(std::byte* data, std::uint16_t word) {
    data[0] = std::byte(word & 0xFFU);
    data[1] = std::byte((word >> 8) & 0xFFU);
}

std::uint16_t load_u16_le(const std::byte* data) {
    return static_cast<std::uint16_t>(static_cast<unsigned>(data[0]) |
                                      (static_cast<unsigned>(data[1]) << 8));
}

struct Lcg {
    std::uint64_t state = 0x243F6A8885A308D3ULL;
    std::uint64_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state >> 11;
    }
    float uniform(float low, float high) {
        return low + (high - low) * static_cast<float>(static_cast<double>(next()) /
                                                       static_cast<double>(1ULL << 53));
    }
};

// Diverse finite nonnegative binary16 scales (minimum subnormal ... 2^-2), bounded so random codes
// times ~unit activations land in the O(1)..O(10) region where GeGLU and SwiGLU visibly differ.
constexpr std::array<std::uint16_t, 12> kScaleWords{
    0x0001U, 0x0200U, 0x03FFU, 0x0400U, 0x0801U, 0x0C00U,
    0x1000U, 0x1401U, 0x1800U, 0x1C00U, 0x2000U, 0x2800U,
};

RowSplitMatrixPlan make_plan(std::uint64_t n, std::uint64_t k, std::uint64_t group, unsigned bits) {
    RowSplitMatrixPlan plan;
    plan.n                   = n;
    plan.k                   = k;
    plan.padded_columns      = align_up(k, 128);
    plan.groups_per_row      = plan.padded_columns / group;
    plan.base_bytes_per_group = group * 4 / 8;
    plan.high_bytes_per_group = bits == 5 ? group / 8 : 0;
    plan.base_row_bytes      = plan.groups_per_row * plan.base_bytes_per_group;
    plan.high_row_bytes      = plan.groups_per_row * plan.high_bytes_per_group;
    plan.scale_row_bytes     = plan.groups_per_row * 2;
    plan.base_bytes          = n * plan.base_row_bytes;
    plan.high_offset         = align_up(plan.base_bytes, 256);
    plan.high_bytes          = n * plan.high_row_bytes;
    plan.scale_offset        = plan.high_offset + align_up(plan.high_bytes, 256);
    plan.scale_bytes         = n * plan.scale_row_bytes;
    plan.payload_bytes       = plan.scale_offset + plan.scale_bytes;
    return plan;
}

// A deterministic bank: every logical group has nonzero finite codes and one of the diverse scales;
// padding groups, alignment bytes and record tails stay zero (as verify_gemma4_expert_bank needs).
std::vector<std::byte> build_bank(const Gemma4ExpertBankGeometry& geometry, std::uint32_t seed) {
    std::vector<std::byte> bank(geometry.payload_bytes(), std::byte{0});
    const auto fill = [&](std::uint64_t expert, const RowSplitMatrixPlan& plan,
                          std::uint64_t offset, std::uint32_t kind, std::uint64_t group) {
        const std::uint64_t logical = plan.k / group;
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
        fill(expert, geometry.gate, 0, 1, geometry.group_size);
        fill(expert, geometry.up, geometry.gate.payload_bytes, 2, geometry.group_size);
        fill(expert, geometry.down, geometry.down_offset(), 3, geometry.down_group_size);
    }
    return bank;
}

// five activation shapes: ordinary, wide dynamic range, tiny, non-finite, cancellation.
std::vector<std::uint16_t> make_activation(std::uint64_t size, unsigned variant, std::uint32_t seed) {
    Lcg lcg{0x9E3779B97F4A7C15ULL + static_cast<std::uint64_t>(seed) * 1442695040888963407ULL +
            variant * 17U};
    std::vector<std::uint16_t> x(size);
    switch (variant % 5U) {
    case 0:
        for (auto& value : x) { value = bf(lcg.uniform(-3.0F, 3.0F)); }
        break;
    case 1:
        for (auto& value : x) {
            const unsigned exponent = 2U + static_cast<unsigned>(lcg.next() % 248U);
            const unsigned mantissa = static_cast<unsigned>(lcg.next() % 128U);
            value = static_cast<std::uint16_t>(((lcg.next() & 1U) << 15) | (exponent << 7) | mantissa);
        }
        break;
    case 2:
        for (auto& value : x) { value = bf(lcg.uniform(-0.001F, 0.001F)); }
        break;
    case 3:
        for (auto& value : x) { value = bf(lcg.uniform(-1.0F, 1.0F)); }
        x[seed % x.size()] = 0x7F80U;
        break;
    default:
        // Alternating large magnitudes: each group's integer sum is a cancellation-prone mixture.
        for (std::size_t i = 0; i < x.size(); ++i) {
            const float magnitude = (i & 1U) != 0 ? 60.0F + static_cast<float>(i % 7U)
                                                  : 61.0F - static_cast<float>(i % 5U);
            x[i] = bf((i & 2U) != 0 ? -magnitude : magnitude);
        }
        break;
    }
    return x;
}

void require_equal_bits(std::span<const std::uint16_t> actual,
                        std::span<const std::uint16_t> expected, const std::string& label) {
    require(actual.size() == expected.size(), label + ": sizes differ");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            char detail[224];
            std::snprintf(detail, sizeof detail, "%s: element %zu actual 0x%04X expected 0x%04X",
                          label.c_str(), i, actual[i], expected[i]);
            fail(detail);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Device runner over one bank geometry

struct Result {
    std::vector<std::uint16_t> y;
    std::vector<std::uint16_t> gate;
    std::vector<std::uint16_t> up;
    std::vector<std::uint16_t> middle;
};

class BankRunner {
public:
    BankRunner(const Gemma4ExpertBankGeometry& geometry, const std::vector<std::byte>& bank,
               gpu::Workspace& workspace, cudaStream_t stream)
        : geometry_(geometry), bank_device_(bank.size()), workspace_(workspace), stream_(stream),
          x_device_(geometry.hidden * 2), y_device_(geometry.hidden * 2) {
        bank_device_.copy_from_host(bank.data(), bank.size());
    }

    Result run(std::uint64_t expert, std::span<const std::uint16_t> x, canon::GateFunction gate,
               gpuops::Traversal traversal = gpuops::Traversal::k64) {
        x_device_.copy_from_host(x.data(), x.size() * 2);
        gpu::expert_forward(geometry_, static_cast<const std::byte*>(bank_device_.data()), expert,
                            static_cast<const std::uint16_t*>(x_device_.data()),
                            static_cast<std::uint16_t*>(y_device_.data()), workspace_, gate,
                            stream_, traversal);
        test::cuda_synchronize(stream_);
        Result result;
        result.y = test::from_device<std::uint16_t>(y_device_.data(), geometry_.hidden);
        if (workspace_.trace_enabled()) {
            result.gate = test::from_device<std::uint16_t>(workspace_.device().gate_values,
                                                           geometry_.intermediate);
            result.up = test::from_device<std::uint16_t>(workspace_.device().up_values,
                                                         geometry_.intermediate);
            result.middle = test::from_device<std::uint16_t>(workspace_.device().middle,
                                                             geometry_.intermediate);
        }
        return result;
    }

    void reupload(const std::vector<std::byte>& bank) {
        test::cuda_synchronize(stream_);
        bank_device_.copy_from_host(bank.data(), bank.size());
    }

    [[nodiscard]] int verify_guards(const std::string& label) const {
        return bank_device_.verify_guards(label + " bank") +
               x_device_.verify_guards(label + " x") + y_device_.verify_guards(label + " y");
    }

    [[nodiscard]] test::GuardedDeviceBuffer& bank() noexcept { return bank_device_; }

private:
    const Gemma4ExpertBankGeometry& geometry_;
    test::GuardedDeviceBuffer bank_device_;
    gpu::Workspace& workspace_;
    cudaStream_t stream_;
    test::GuardedDeviceBuffer x_device_;
    test::GuardedDeviceBuffer y_device_;
};

// GPU vs both independent CPU decoders for one expert and activation.
Result expect_expert(const Gemma4ExpertBankGeometry& geometry, const std::vector<std::byte>& bank,
                     std::uint64_t expert, std::span<const std::uint16_t> x,
                     canon::GateFunction gate, BankRunner& runner, host::Workspace& host_workspace,
                     const std::string& label) {
    const auto binding = artifact::gemma4_expert_planes(geometry, bank, expert);
    std::vector<std::uint16_t> host_y(geometry.hidden), reference_y(geometry.hidden);
    host::ExpertTrace host_trace;
    reference::ExpertTrace reference_trace;
    host::expert_forward(binding, gate, x, host_y, host_workspace, &host_trace);
    reference::expert_forward(geometry, bank, expert, x, reference_y, gate, &reference_trace,
                              reference::ExpertAccumulation::kContract);
    require_equal_bits(host_y, reference_y, label + " host-vs-reference y");
    require_equal_bits(host_trace.gate, reference_trace.gate, label + " host-vs-reference gate");

    const Result result = runner.run(expert, x, gate);
    require_equal_bits(result.y, reference_y, label + " y");
    require_equal_bits(result.y, host_y, label + " host y");
    require_equal_bits(result.gate, reference_trace.gate, label + " gate");
    require_equal_bits(result.up, reference_trace.up, label + " up");
    require_equal_bits(result.middle, reference_trace.middle, label + " middle");
    return result;
}

void mutate_padding(std::vector<std::byte>& bank, const Gemma4ExpertBankGeometry& geometry,
                    std::uint64_t expert) {
    const RowSplitMatrixPlan& plan = geometry.down;
    const std::uint64_t logical = plan.k / geometry.down_group_size;
    std::byte* down = bank.data() + geometry.record_offset(expert) + geometry.down_offset();
    for (std::uint64_t group = logical; group < plan.groups_per_row; ++group) {
        std::byte* base = down + group * plan.base_bytes_per_group;
        for (std::uint64_t i = 0; i < plan.base_bytes_per_group; ++i) { base[i] = std::byte{0xFF}; }
        if (plan.high_bytes_per_group != 0) {
            std::byte* high = down + plan.high_offset + group * plan.high_bytes_per_group;
            for (std::uint64_t i = 0; i < plan.high_bytes_per_group; ++i) {
                high[i] = std::byte{0x5A};
            }
        }
        store_u16_le(down + plan.scale_offset + group * 2, 0x7BFFU);
    }
}

struct Selection {
    std::array<std::uint32_t, 8> ids{};
    std::array<float, 8> weights{};
};

Selection router_selection(std::uint64_t experts, std::uint64_t hidden, std::uint32_t seed) {
    Lcg lcg{static_cast<std::uint64_t>(seed) * 6364136223846793005ULL +
            1442695040888963407ULL};
    std::vector<std::uint16_t> projection(experts * hidden);
    std::vector<std::uint16_t> scale(hidden);
    std::vector<std::uint16_t> per_expert(experts);
    std::vector<std::uint16_t> residual(hidden);
    for (auto& value : projection) { value = bf(lcg.uniform(-0.06F, 0.06F)); }
    for (auto& value : scale) { value = bf(lcg.uniform(0.5F, 1.5F)); }
    for (auto& value : per_expert) { value = bf(lcg.uniform(0.5F, 2.0F)); }
    for (auto& value : residual) { value = bf(lcg.uniform(-1.5F, 1.5F)); }
    const reference::RouterResult routed =
        reference::router({projection, scale, per_expert}, residual, 1e-6F);
    Selection selection;
    for (std::size_t slot = 0; slot < 8; ++slot) {
        selection.ids[slot]     = routed.ids[slot];
        selection.weights[slot] = routed.weights[slot];
    }
    return selection;
}

std::vector<std::uint16_t> cpu_combine(const std::vector<std::vector<std::uint16_t>>& outputs,
                                       std::size_t count, std::span<const float> weights,
                                       std::uint64_t hidden) {
    std::vector<std::uint16_t> out(hidden);
    for (std::uint64_t h = 0; h < hidden; ++h) {
        float acc = 0.0F;
        for (std::size_t slot = 0; slot < count; ++slot) {
            acc = canon::add_rn(
                acc, canon::mul_rn(weights[slot], canon::bf16_to_f32(outputs[slot][h])));
        }
        out[h] = canon::f32_to_bf16_rn(acc);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Bank-level qualification

void tiny_exhaustive(const QType format, const QType down_format, const char* name,
                     cudaStream_t stream) {
    const auto geometry = gemma4_expert_bank_geometry(format, down_format, Shape{128, 128, 192});
    const auto bank     = build_bank(geometry, 21U);
    const auto receipt  = artifact::verify_gemma4_expert_bank(geometry, bank);
    require(receipt.experts == 128 && receipt.matrices == 384,
            std::string(name) + ": tiny bank receipt disagrees");

    gpu::Workspace workspace;
    workspace.prepare(geometry, true);
    require(workspace.hidden() == geometry.hidden &&
                workspace.intermediate() == geometry.intermediate,
            std::string(name) + ": the GPU workspace did not prepare for the tiny geometry");
    host::Workspace host_workspace;
    host_workspace.prepare(artifact::gemma4_expert_planes(geometry, bank, 0), true);
    BankRunner runner(geometry, bank, workspace, stream);

    for (std::uint64_t expert = 0; expert < 128; ++expert) {
        for (unsigned variant = 0; variant < 5; ++variant) {
            const auto x = make_activation(geometry.hidden, variant,
                                           static_cast<std::uint32_t>(expert) + 17U * variant);
            const Result result = expect_expert(
                geometry, bank, expert, x, canon::GateFunction::kGegluTanh, runner, host_workspace,
                std::string(name) + " tiny expert " + std::to_string(expert) + " variant " +
                    std::to_string(variant));
            if (variant == 3) {
                for (const std::uint16_t word : result.y) {
                    require(word == 0x7FC0U,
                            std::string(name) + ": a non-finite column is not canonical NaN");
                }
            }
        }
    }
    require(runner.verify_guards(std::string(name) + " tiny") == 0,
            std::string(name) + ": a tiny device guard was overwritten");
    std::cout << "tiny " << name << ": 128 experts x 5 variants GPU=host=reference; guards ok\n";
}

std::vector<std::uint32_t> width_ids(const Selection& selection) {
    std::vector<std::uint32_t> ids(selection.ids.begin(), selection.ids.end());
    for (std::uint32_t expert = 0; expert < 128 && ids.size() < 32; ++expert) {
        if (std::find(ids.begin(), ids.end(), expert) == ids.end()) { ids.push_back(expert); }
    }
    return ids;
}

void real_geometry(const QType format, const QType down_format, const char* name,
                   std::uint32_t seed, cudaStream_t stream) {
    const auto geometry = gemma4_expert_bank_geometry(
        format, down_format, Shape{kRealExperts, kRealHidden, kRealIntermediate});
    auto bank = build_bank(geometry, seed);
    const auto receipt = artifact::verify_gemma4_expert_bank(geometry, bank);
    require(receipt.padding_groups > 0, std::string(name) + ": the real bank has no padding groups");

    gpu::Workspace workspace;
    workspace.prepare(geometry, true);
    host::Workspace host_workspace;
    host_workspace.prepare(artifact::gemma4_expert_planes(geometry, bank, 0), true);
    BankRunner runner(geometry, bank, workspace, stream);

    const Selection selection = router_selection(kRealExperts, kRealHidden, seed + 11U);

    // Router-selected experts, plain activation.
    for (std::uint32_t slot = 0; slot < 8; ++slot) {
        const std::uint32_t expert = selection.ids[slot];
        const auto x = make_activation(kRealHidden, 0, seed + expert);
        expect_expert(geometry, bank, expert, x, canon::GateFunction::kGegluTanh, runner,
                      host_workspace,
                      std::string(name) + " expert " + std::to_string(expert));
        // k128 traversal over the same encoded planes: no tile boundary may add a rounding.
        const Result k128 = runner.run(expert, x, canon::GateFunction::kGegluTanh,
                                       gpuops::Traversal::k128);
        const Result k64 = runner.run(expert, x, canon::GateFunction::kGegluTanh);
        require_equal_bits(k128.y, k64.y, std::string(name) + " k128 y");
        require_equal_bits(k128.middle, k64.middle, std::string(name) + " k128 middle");
    }

    // Endpoints and all five activation variants, including cancellation and non-finite.
    for (const std::uint32_t expert : {0U, 127U}) {
        for (unsigned variant = 0; variant < 5; ++variant) {
            const auto x = make_activation(kRealHidden, variant, seed + expert + 31U * variant);
            expect_expert(geometry, bank, expert, x, canon::GateFunction::kGegluTanh, runner,
                          host_workspace,
                          std::string(name) + " expert " + std::to_string(expert) + " variant " +
                              std::to_string(variant));
        }
    }

    // SwiGLU is the same contract path at another activation: bit-identical to both CPU decoders,
    // and different from GeGLU.
    const auto x0 = make_activation(kRealHidden, 0, seed + 7U);
    const Result geglu = expect_expert(geometry, bank, 0, x0, canon::GateFunction::kGegluTanh,
                                       runner, host_workspace, std::string(name) + " expert 0");
    const Result swiglu = expect_expert(geometry, bank, 0, x0, canon::GateFunction::kSwiglu, runner,
                                        host_workspace, std::string(name) + " expert 0 swiglu");
    std::size_t middle_diff = 0, output_diff = 0;
    for (std::size_t i = 0; i < geglu.middle.size(); ++i) {
        middle_diff += geglu.middle[i] != swiglu.middle[i];
    }
    for (std::size_t i = 0; i < geglu.y.size(); ++i) { output_diff += geglu.y[i] != swiglu.y[i]; }
    require(middle_diff > 0 && output_diff > 0,
            std::string(name) + ": SwiGLU and GeGLU GPU results do not differ");

    // Padding independence at bank level: mutate the down padding groups and record tail; the GPU
    // output is unchanged while the bank verifier refuses the mutation.
    const Result baseline = runner.run(0, x0, canon::GateFunction::kGegluTanh);
    auto mutated = bank;
    mutate_padding(mutated, geometry, 0);
    (void)rejection<std::invalid_argument>(
        [&] { (void)artifact::verify_gemma4_expert_bank(geometry, mutated); },
        std::string(name) + ": the bank verifier accepted mutated padding");
    runner.reupload(mutated);
    const Result mutated_output = runner.run(0, x0, canon::GateFunction::kGegluTanh);
    require_equal_bits(mutated_output.y, baseline.y, std::string(name) + " padding-mutated y");
    std::vector<std::uint16_t> reference_mutated(geometry.hidden);
    reference::expert_forward(geometry, mutated, 0, x0, reference_mutated,
                              canon::GateFunction::kGegluTanh);
    require_equal_bits(reference_mutated, baseline.y,
                       std::string(name) + " padding-mutated reference");
    runner.reupload(bank);

    // ---- selected-expert pipeline widths 1/2/4/8/16/32 --------------------------------------
    const std::vector<std::uint32_t> all_ids = width_ids(selection);
    std::vector<float> all_weights(32);
    for (std::size_t slot = 0; slot < 8; ++slot) { all_weights[slot] = selection.weights[slot]; }
    for (std::size_t slot = 8; slot < 32; ++slot) {
        all_weights[slot] = 0.07F + 0.013F * static_cast<float>(slot);
    }

    std::vector<std::vector<std::uint16_t>> reference_outputs(32);
    for (std::size_t slot = 0; slot < 32; ++slot) {
        reference_outputs[slot].resize(geometry.hidden);
        reference::expert_forward(geometry, bank, all_ids[slot], x0, reference_outputs[slot],
                                  canon::GateFunction::kGegluTanh);
    }

    test::GuardedDeviceBuffer expert_outputs(32 * geometry.hidden * 2);
    test::GuardedDeviceBuffer moe_out(geometry.hidden * 2);
    test::GuardedDeviceBuffer weights_device(32 * sizeof(float));
    test::GuardedDeviceBuffer x_device(geometry.hidden * 2);
    x_device.copy_from_host(x0.data(), x0.size() * 2);

    for (const std::size_t width : {std::size_t{1}, std::size_t{2}, std::size_t{4},
                                    std::size_t{8}, std::size_t{16}, std::size_t{32}}) {
        weights_device.copy_from_host(all_weights.data(), width * sizeof(float));
        gpu::moe_experts_forward(
            geometry, static_cast<const std::byte*>(runner.bank().data()),
            std::span<const std::uint32_t>(all_ids.data(), width),
            static_cast<const std::uint16_t*>(x_device.data()),
            static_cast<std::uint16_t*>(expert_outputs.data()),
            static_cast<const float*>(weights_device.data()),
            static_cast<std::uint16_t*>(moe_out.data()), workspace,
            canon::GateFunction::kGegluTanh, stream);
        test::cuda_synchronize(stream);
        std::vector<std::vector<std::uint16_t>> gpu_outputs(width);
        for (std::size_t slot = 0; slot < width; ++slot) {
            gpu_outputs[slot] = test::from_device<std::uint16_t>(
                static_cast<const std::uint8_t*>(expert_outputs.data()) +
                    slot * geometry.hidden * 2,
                geometry.hidden);
            require_equal_bits(gpu_outputs[slot], reference_outputs[slot],
                               std::string(name) + " width " + std::to_string(width) +
                                   " slot " + std::to_string(slot));
        }
        const auto combined = test::from_device<std::uint16_t>(moe_out.data(), geometry.hidden);
        require_equal_bits(combined,
                           cpu_combine(reference_outputs, width,
                                       std::span<const float>(all_weights.data(), width),
                                       geometry.hidden),
                           std::string(name) + " width " + std::to_string(width) + " combine");
        require_equal_bits(combined,
                           cpu_combine(gpu_outputs, width,
                                       std::span<const float>(all_weights.data(), width),
                                       geometry.hidden),
                           std::string(name) + " width " + std::to_string(width) + " combine gpu");
    }
    require(expert_outputs.verify_guards(std::string(name) + " pipeline outputs") == 0 &&
                moe_out.verify_guards(std::string(name) + " pipeline combine") == 0 &&
                weights_device.verify_guards(std::string(name) + " pipeline weights") == 0 &&
                x_device.verify_guards(std::string(name) + " pipeline x") == 0,
            std::string(name) + ": a pipeline guard was overwritten");

    // Slot-placement invariance: the same expert at slot 0 and slot 7 yields the same bits.
    {
        std::array<std::uint32_t, 8> rotated{};
        for (std::size_t slot = 0; slot < 8; ++slot) {
            rotated[slot] = selection.ids[(slot + 1) % 8];
        }
        std::array<float, 8> rotated_weights{};
        for (std::size_t slot = 0; slot < 8; ++slot) {
            rotated_weights[slot] = selection.weights[(slot + 1) % 8];
        }
        weights_device.copy_from_host(rotated_weights.data(), rotated_weights.size() * sizeof(float));
        gpu::moe_experts_forward(
            geometry, static_cast<const std::byte*>(runner.bank().data()),
            std::span<const std::uint32_t>(rotated.data(), rotated.size()),
            static_cast<const std::uint16_t*>(x_device.data()),
            static_cast<std::uint16_t*>(expert_outputs.data()),
            static_cast<const float*>(weights_device.data()),
            static_cast<std::uint16_t*>(moe_out.data()), workspace,
            canon::GateFunction::kGegluTanh, stream);
        test::cuda_synchronize(stream);
        for (std::size_t slot = 0; slot < 8; ++slot) {
            const auto placed = test::from_device<std::uint16_t>(
                static_cast<const std::uint8_t*>(expert_outputs.data()) +
                    slot * geometry.hidden * 2,
                geometry.hidden);
            const std::size_t source = (slot + 1) % 8;
            require_equal_bits(placed, reference_outputs[source],
                               std::string(name) + " rotated slot " + std::to_string(slot));
        }
    }

    // Bounded timing: one routed selected-8 expert pipeline (router excluded), best of 3. This is a
    // single fixture measurement, not a throughput, serving or real-weight claim.
    weights_device.copy_from_host(selection.weights.data(), selection.weights.size() * sizeof(float));
    cudaEvent_t begin = nullptr, end = nullptr;
    test::cuda_check(cudaEventCreate(&begin), "cudaEventCreate");
    test::cuda_check(cudaEventCreate(&end), "cudaEventCreate");
    double best_ms = std::numeric_limits<double>::infinity();
    for (int repetition = 0; repetition < 3; ++repetition) {
        test::cuda_check(cudaEventRecord(begin, stream), "event record");
        gpu::moe_experts_forward(
            geometry, static_cast<const std::byte*>(runner.bank().data()),
            std::span<const std::uint32_t>(selection.ids.data(), selection.ids.size()),
            static_cast<const std::uint16_t*>(x_device.data()),
            static_cast<std::uint16_t*>(expert_outputs.data()),
            static_cast<const float*>(weights_device.data()),
            static_cast<std::uint16_t*>(moe_out.data()), workspace,
            canon::GateFunction::kGegluTanh, stream);
        test::cuda_check(cudaEventRecord(end, stream), "event record");
        test::cuda_check(cudaEventSynchronize(end), "event sync");
        float elapsed = 0.0F;
        test::cuda_check(cudaEventElapsedTime(&elapsed, begin, end), "event elapsed");
        best_ms = std::min(best_ms, static_cast<double>(elapsed));
    }
    test::cuda_check(cudaEventDestroy(begin), "cudaEventDestroy");
    test::cuda_check(cudaEventDestroy(end), "cudaEventDestroy");

    require(runner.verify_guards(std::string(name) + " real") == 0,
            std::string(name) + ": a real-geometry guard was overwritten");
    std::cout << "real " << name << ": 10 experts x variants + k128 + SwiGLU GPU=host=reference; "
                 "padding independent\n";
    std::cout << "real " << name << ": widths 1/2/4/8/16/32 slot bit-identical, combine exact; "
                 "selected-8 pipeline GPU " << best_ms << " ms (best of 3)\n";
}

// ---------------------------------------------------------------------------------------------
// Raw matrix-boundary fixtures (test-local CPU oracle over the same payload)

float widen_fp16_host(std::uint16_t word) {
    const std::uint32_t sign     = static_cast<std::uint32_t>(word & 0x8000U) << 16;
    const std::uint32_t exponent = (static_cast<std::uint32_t>(word) >> 10) & 0x1FU;
    std::uint32_t mantissa       = static_cast<std::uint32_t>(word) & 0x3FFU;
    if (exponent == 0) {
        if (mantissa == 0) { return canon::f32_from_bits(sign); }
        int e = -14;
        while ((mantissa & 0x400U) == 0) {
            mantissa <<= 1;
            --e;
        }
        mantissa &= 0x3FFU;
        return canon::f32_from_bits(sign | (static_cast<std::uint32_t>(e + 127) << 23) |
                                    (mantissa << 13));
    }
    if (exponent == 0x1FU) {
        return canon::f32_from_bits(sign | 0x7F800000U | (mantissa << 13));
    }
    return canon::f32_from_bits(sign | ((exponent - 15 + 127) << 23) | (mantissa << 13));
}

int raw_code(const RowSplitMatrixPlan& plan, const std::vector<std::byte>& payload,
             std::uint64_t row, std::uint64_t group, std::uint64_t lane, unsigned bits) {
    const std::byte* base = payload.data() + row * plan.base_row_bytes +
                            group * plan.base_bytes_per_group;
    const std::uint8_t packed = static_cast<std::uint8_t>(base[lane / 2]);
    unsigned code = (lane & 1U) != 0 ? (packed >> 4) : (packed & 0x0FU);
    if (bits == 5) {
        const std::byte* high = payload.data() + plan.high_offset + row * plan.high_row_bytes +
                                group * plan.high_bytes_per_group;
        code |= static_cast<unsigned>(
                    (static_cast<std::uint8_t>(high[lane / 8]) >> (lane % 8)) & 1U)
                << 4;
    }
    const int sign = 1 << (bits - 1);
    const int span = 1 << bits;
    return static_cast<int>(code) >= sign ? static_cast<int>(code) - span
                                          : static_cast<int>(code);
}

float raw_contribution(std::int64_t sum, int emax, float scale) {
    const int exponent = emax - 147;
    const int high     = exponent / 2;
    const int low      = exponent - high;
    const float step_high = canon::f32_from_bits(static_cast<std::uint32_t>(high + 127) << 23);
    const float step_low  = canon::f32_from_bits(static_cast<std::uint32_t>(low + 127) << 23);
    return canon::mul_rn(
        canon::mul_rn(canon::mul_rn(canon::i64_to_f32_rn(sum), step_high), step_low), scale);
}

// Explicit group size: the raw fixtures use G = 32 or 64; the plan alone does not carry it.
std::vector<std::uint16_t> raw_project_group(const RowSplitMatrixPlan& plan,
                                             const std::vector<std::byte>& payload,
                                             std::span<const std::int32_t> encoded, int emax,
                                             unsigned group, unsigned bits) {
    std::vector<std::uint16_t> out(plan.n);
    if (emax < 0) {
        std::fill(out.begin(), out.end(), 0x7FC0U);
        return out;
    }
    const std::uint64_t groups = plan.k / group;
    for (std::uint64_t row = 0; row < plan.n; ++row) {
        float acc = 0.0F;
        for (std::uint64_t g = 0; g < groups; ++g) {
            std::int64_t sum = 0;
            for (std::uint64_t lane = 0; lane < group; ++lane) {
                sum += static_cast<std::int64_t>(raw_code(plan, payload, row, g, lane, bits)) *
                       encoded[g * group + lane];
            }
            const float scale = widen_fp16_host(load_u16_le(
                payload.data() + plan.scale_offset + row * plan.scale_row_bytes + g * 2));
            acc = canon::add_rn(acc, raw_contribution(sum, emax, scale));
        }
        out[row] = canon::f32_to_bf16_rn(acc);
    }
    return out;
}

struct EncodedColumn {
    std::vector<std::int32_t> values;
    int exponent = canon::kA16NonFinite;
};

EncodedColumn encode_host(std::span<const std::uint16_t> x) {
    EncodedColumn column;
    column.exponent = canon::a16_column_exponent(x.data(), static_cast<int>(x.size()));
    column.values.resize(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        column.values[i] =
            column.exponent == canon::kA16NonFinite ? 0 : canon::a16_value(x[i], column.exponent);
    }
    return column;
}

std::vector<std::byte> build_raw_payload(const RowSplitMatrixPlan& plan, unsigned group,
                                         unsigned bits, std::uint32_t seed,
                                         bool zero_last_logical_group) {
    std::vector<std::byte> payload(plan.payload_bytes, std::byte{0});
    const std::uint64_t groups = plan.k / group;
    for (std::uint64_t row = 0; row < plan.n; ++row) {
        for (std::uint64_t g = 0; g < groups; ++g) {
            if (zero_last_logical_group && g + 1 == groups) { continue; }
            std::byte* base = payload.data() + row * plan.base_row_bytes +
                              g * plan.base_bytes_per_group;
            for (std::uint64_t i = 0; i < plan.base_bytes_per_group; ++i) {
                const std::uint32_t mixed = static_cast<std::uint32_t>(
                    seed * 2654435761U + static_cast<std::uint32_t>(row) * 2246822519U +
                    static_cast<std::uint32_t>(g) * 3266489917U +
                    static_cast<std::uint32_t>(i) * 374761393U);
                base[i] = std::byte((mixed >> 13) ^ (mixed * 31U));
            }
            if (plan.high_bytes_per_group != 0) {
                std::byte* high = payload.data() + plan.high_offset + row * plan.high_row_bytes +
                                  g * plan.high_bytes_per_group;
                for (std::uint64_t i = 0; i < plan.high_bytes_per_group; ++i) {
                    const std::uint32_t mixed = static_cast<std::uint32_t>(
                        seed * 7919U + static_cast<std::uint32_t>(row) * 1299709U +
                        static_cast<std::uint32_t>(g) * 15485863U +
                        static_cast<std::uint32_t>(i) * 49979687U);
                    high[i] = std::byte((mixed >> 11) ^ (mixed * 17U));
                }
            }
            const std::uint16_t scale = kScaleWords[(seed + row * 7U + g * 5U) % kScaleWords.size()];
            store_u16_le(payload.data() + plan.scale_offset + row * plan.scale_row_bytes + g * 2,
                         scale);
        }
    }
    return payload;
}

struct RawMatrixDevice {
    const RowSplitMatrixPlan& plan;
    test::GuardedDeviceBuffer payload;
    test::GuardedDeviceBuffer encoded;
    test::GuardedDeviceBuffer exponent;
    test::GuardedDeviceBuffer out;
    gpuops::RowSplitMatrix matrix;
    cudaStream_t stream;

    RawMatrixDevice(const RowSplitMatrixPlan& specification, const std::vector<std::byte>& bytes,
                    unsigned group, unsigned bits, cudaStream_t target)
        : plan(specification), payload(bytes.size()),
          encoded(static_cast<std::size_t>(specification.padded_columns) * sizeof(std::int32_t) +
                  // zero padding for the K128 extension is encoded by the caller; see run().
                  0),
          exponent(sizeof(std::int32_t)), out(specification.n * 2), stream(target) {
        payload.copy_from_host(bytes.data(), bytes.size());
        matrix.codes = static_cast<const std::uint8_t*>(payload.data());
        matrix.high  = bits == 5 ? matrix.codes + plan.high_offset : nullptr;
        matrix.scales = matrix.codes + plan.scale_offset;
        matrix.rows = static_cast<std::int32_t>(plan.n);
        matrix.k = static_cast<std::int32_t>(plan.k);
        matrix.padded_columns = static_cast<std::int32_t>(plan.padded_columns);
        matrix.groups_per_row = static_cast<std::int32_t>(plan.groups_per_row);
        matrix.base_row_bytes = static_cast<std::int32_t>(plan.base_row_bytes);
        matrix.high_row_bytes = static_cast<std::int32_t>(plan.high_row_bytes);
        matrix.scale_row_bytes = static_cast<std::int32_t>(plan.scale_row_bytes);
        matrix.group_size = static_cast<std::int32_t>(group);
        matrix.bits = static_cast<std::int32_t>(bits);
    }

    std::vector<std::uint16_t> run(std::span<const std::uint16_t> x, int count,
                                   gpuops::Traversal traversal) {
        const std::size_t bytes = static_cast<std::size_t>(count) * 2;
        test::GuardedDeviceBuffer x_device(bytes);
        x_device.copy_from_host(x.data(), bytes);
        gpuops::encode_a16_launch(static_cast<const std::uint16_t*>(x_device.data()), count,
                                  static_cast<std::int32_t*>(encoded.data()),
                                  static_cast<std::int32_t*>(exponent.data()), stream);
        test::cuda_synchronize(stream);
        gpuops::project_launch(matrix, static_cast<const std::int32_t*>(encoded.data()),
                               static_cast<const std::int32_t*>(exponent.data()),
                               static_cast<std::uint16_t*>(out.data()), traversal, stream);
        test::cuda_synchronize(stream);
        if (x_device.verify_guards("raw x") != 0) { fail("raw activation guard overwritten"); }
        return test::from_device<std::uint16_t>(out.data(), plan.n);
    }

    EncodedColumn gpu_encoding(std::span<const std::uint16_t> x, int count) {
        test::GuardedDeviceBuffer x_device(x.size() * 2);
        x_device.copy_from_host(x.data(), x.size() * 2);
        gpuops::encode_a16_launch(static_cast<const std::uint16_t*>(x_device.data()), count,
                                  static_cast<std::int32_t*>(encoded.data()),
                                  static_cast<std::int32_t*>(exponent.data()), stream);
        test::cuda_synchronize(stream);
        EncodedColumn column;
        column.values = test::from_device<std::int32_t>(encoded.data(), x.size());
        const auto words = test::from_device<std::int32_t>(exponent.data(), 1);
        column.exponent = words[0];
        return column;
    }
};

void raw_matrix_edges(cudaStream_t stream) {
    for (unsigned group : {64U, 32U}) {
        constexpr unsigned bits = 4;
        const std::uint64_t rows = 8;
        const std::uint64_t k    = 704;
        const auto plan = make_plan(rows, k, group, bits);
        const auto payload = build_raw_payload(plan, group, bits, 907U, false);
        RawMatrixDevice device(plan, payload, group, bits, stream);

        // The GPU encoder and the host encoder agree exactly.
        auto probe = make_activation(k, 1, 13U);
        const EncodedColumn gpu_column = device.gpu_encoding(probe, static_cast<int>(k));
        const EncodedColumn host_column = encode_host(probe);
        require(gpu_column.exponent == host_column.exponent, "raw A16 exponent differs");
        require(gpu_column.values == host_column.values, "raw A16 integers differ");

        // Terminal logical pulses at 639/640/703 and boundary 0/63/64 move the output and match.
        for (const std::uint64_t pulse : {0ULL, 63ULL, 64ULL, 639ULL, 640ULL, 703ULL}) {
            std::vector<std::uint16_t> x(k, 0U);
            x[pulse] = bf(1.0F);
            const auto expected = raw_project_group(plan, payload, encode_host(x).values,
                                                    encode_host(x).exponent, group, bits);
            const auto actual = device.run(x, static_cast<int>(k), gpuops::Traversal::k64);
            require_equal_bits(actual, expected, "raw pulse " + std::to_string(pulse));
            const auto actual128 = device.run(x, static_cast<int>(k), gpuops::Traversal::k128);
            require_equal_bits(actual128, expected,
                               "raw pulse k128 " + std::to_string(pulse));
        }

        // Physical padding lanes 704..767 are never read: nonzero padding codes/scales change
        // nothing. (The registered bank verifier refuses such bytes; this checks the kernel.)
        auto random_x = make_activation(k, 0, 71U);
        const auto baseline = device.run(random_x, static_cast<int>(k), gpuops::Traversal::k64);
        auto padded = payload;
        for (std::uint64_t row = 0; row < plan.n; ++row) {
            for (std::uint64_t g = plan.k / group; g < plan.groups_per_row; ++g) {
                std::byte* base = padded.data() + row * plan.base_row_bytes +
                                  g * plan.base_bytes_per_group;
                for (std::uint64_t i = 0; i < plan.base_bytes_per_group; ++i) {
                    base[i] = std::byte{0xFF};
                }
                if (plan.high_bytes_per_group != 0) {
                    std::byte* high = padded.data() + plan.high_offset +
                                      row * plan.high_row_bytes + g * plan.high_bytes_per_group;
                    for (std::uint64_t i = 0; i < plan.high_bytes_per_group; ++i) {
                        high[i] = std::byte{0xA5};
                    }
                }
                store_u16_le(padded.data() + plan.scale_offset + row * plan.scale_row_bytes + g * 2,
                             0x7BFFU);
            }
        }
        RawMatrixDevice mutated(plan, padded, group, bits, stream);
        require_equal_bits(mutated.run(random_x, static_cast<int>(k), gpuops::Traversal::k64),
                           baseline, "raw padding-mutated");
        require(baseline.size() == rows, "raw baseline row count");

        // K64 vs explicitly zero-padded K128 on the SAME encoded weights: plan B's logical K is
        // 768, its last group is zero codes and zero scale, and all first 704 weights/scales are
        // byte-identical to plan A. No requantization.
        const std::uint64_t k_padded = 768;
        const auto plan_b  = make_plan(rows, k_padded, group, bits);
        auto payload_b     = build_raw_payload(plan_b, group, bits, 907U, false);
        // Copy plan A's first 704 groups' bytes/scales into plan B row by row.
        for (std::uint64_t row = 0; row < plan.n; ++row) {
            for (std::uint64_t g = 0; g < plan.k / group; ++g) {
                std::memcpy(payload_b.data() + row * plan_b.base_row_bytes +
                                g * plan_b.base_bytes_per_group,
                            payload.data() + row * plan.base_row_bytes +
                                g * plan.base_bytes_per_group,
                            plan.base_bytes_per_group);
                if (plan.high_bytes_per_group != 0) {
                    std::memcpy(payload_b.data() + plan_b.high_offset +
                                    row * plan_b.high_row_bytes + g * plan_b.high_bytes_per_group,
                                payload.data() + plan.high_offset +
                                    row * plan.high_row_bytes + g * plan.high_bytes_per_group,
                                plan.high_bytes_per_group);
                }
                std::memcpy(payload_b.data() + plan_b.scale_offset +
                                row * plan_b.scale_row_bytes + g * 2,
                            payload.data() + plan.scale_offset + row * plan.scale_row_bytes + g * 2,
                            2);
            }
            // Every group past A's logical K is explicitly zero: codes, Q5 bits and scale.
            for (std::uint64_t g = plan.k / group; g < plan_b.k / group; ++g) {
                std::memset(payload_b.data() + row * plan_b.base_row_bytes +
                                g * plan_b.base_bytes_per_group,
                            0, plan_b.base_bytes_per_group);
                if (plan_b.high_bytes_per_group != 0) {
                    std::memset(payload_b.data() + plan_b.high_offset +
                                    row * plan_b.high_row_bytes +
                                    g * plan_b.high_bytes_per_group,
                                0, plan_b.high_bytes_per_group);
                }
                store_u16_le(payload_b.data() + plan_b.scale_offset +
                                 row * plan_b.scale_row_bytes + g * 2,
                             0);
            }
        }
        RawMatrixDevice device_b(plan_b, payload_b, group, bits, stream);
        for (unsigned variant : {0U, 1U, 4U}) {
            auto x = make_activation(k, variant, 29U + variant);
            const auto a64 = device.run(x, static_cast<int>(k), gpuops::Traversal::k64);
            const auto a128 = device.run(x, static_cast<int>(k), gpuops::Traversal::k128);
            std::vector<std::uint16_t> x_padded(k_padded, 0U);
            std::copy(x.begin(), x.end(), x_padded.begin());
            const auto b64 = device_b.run(x_padded, static_cast<int>(k_padded),
                                          gpuops::Traversal::k64);
            const auto b128 = device_b.run(x_padded, static_cast<int>(k_padded),
                                           gpuops::Traversal::k128);
            const EncodedColumn encoded_a = encode_host(x);
            std::vector<std::uint16_t> x_padded_host(k_padded, 0U);
            std::copy(x.begin(), x.end(), x_padded_host.begin());
            const EncodedColumn encoded_b = encode_host(x_padded_host);
            require_equal_bits(b64, raw_project_group(plan_b, payload_b, encoded_b.values,
                                                      encoded_b.exponent, group, bits),
                               "raw k128 zero-padded oracle");
            require_equal_bits(a64, raw_project_group(plan, payload, encoded_a.values,
                                                      encoded_a.exponent, group, bits),
                               "raw k64 oracle");
            require_equal_bits(b64, a64, "raw k128 zero-padded vs k64");
            require_equal_bits(b128, a64, "raw k128 zero-padded k128 vs k64");
            require_equal_bits(a128, a64, "raw k64 traversal k128 variant");
        }
        require(device.payload.verify_guards("raw payload") == 0 &&
                    device.out.verify_guards("raw out") == 0 &&
                    device_b.payload.verify_guards("raw payload b") == 0 &&
                    device_b.out.verify_guards("raw out b") == 0,
                "a raw-plan guard was overwritten");
    }
    std::cout << "raw: K64 vs zero-padded K128, 639/640/703 pulses, 704..767 padding, guards ok\n";
}

// ---------------------------------------------------------------------------------------------
// Refusals

void refusals(cudaStream_t stream) {
    // ops plan validation (geometry only; no device reads).
    const auto gate_up_plan = make_plan(192, 128, 64, 4);
    const auto down_plan     = make_plan(128, 192, 64, 4);
    const auto expert_of  = [](const RowSplitMatrixPlan& gate, const RowSplitMatrixPlan& up,
                               const RowSplitMatrixPlan& down, std::uint64_t group,
                               std::uint64_t bits) {
        const auto describe = [&](const RowSplitMatrixPlan& plan) {
            gpuops::RowSplitMatrix matrix;
            matrix.rows = static_cast<std::int32_t>(plan.n);
            matrix.k = static_cast<std::int32_t>(plan.k);
            matrix.padded_columns = static_cast<std::int32_t>(plan.padded_columns);
            matrix.groups_per_row = static_cast<std::int32_t>(plan.groups_per_row);
            matrix.base_row_bytes = static_cast<std::int32_t>(plan.base_row_bytes);
            matrix.high_row_bytes = static_cast<std::int32_t>(plan.high_row_bytes);
            matrix.scale_row_bytes = static_cast<std::int32_t>(plan.scale_row_bytes);
            matrix.group_size = static_cast<std::int32_t>(group);
            matrix.bits = static_cast<std::int32_t>(bits);
            return matrix;
        };
        return gpuops::Expert{describe(gate), describe(up), describe(down)};
    };

    auto good = expert_of(gate_up_plan, gate_up_plan, down_plan, 64, 4);
    gpuops::require_geometry(good); // valid

    auto bad_group = good;
    bad_group.gate.group_size = 48;
    (void)rejection<std::invalid_argument>(
        [&] { gpuops::require_geometry(bad_group); }, "group 48 accepted");
    auto bad_bits = good;
    bad_bits.up.bits = 6;
    (void)rejection<std::invalid_argument>(
        [&] { gpuops::require_geometry(bad_bits); }, "6-bit codes accepted");
    auto bad_padding = good;
    bad_padding.down.padded_columns += 64;
    (void)rejection<std::invalid_argument>(
        [&] { gpuops::require_geometry(bad_padding); }, "unaligned padded K accepted");
    auto bad_groups = good;
    bad_groups.gate.groups_per_row -= 1;
    (void)rejection<std::invalid_argument>(
        [&] { gpuops::require_geometry(bad_groups); }, "wrong group count accepted");
    auto bad_relation = good;
    bad_relation.down.rows = 64; // plan arithmetic still valid; [H,I] relation is not
    (void)rejection<std::invalid_argument>(
        [&] { gpuops::require_geometry(bad_relation); }, "cross-matrix relation accepted");

    // Model workspace refusals: wrong geometry, out-of-range expert, null bank.
    const auto tiny_g32 = gemma4_expert_bank_geometry(QType::Q4_G32_FP16, Shape{4, 128, 192});
    const auto tiny_g64 = gemma4_expert_bank_geometry(QType::Q4_G64_FP16, Shape{4, 128, 192});
    const auto tiny_bank = build_bank(tiny_g32, 3U);
    (void)artifact::verify_gemma4_expert_bank(tiny_g32, tiny_bank);
    gpu::Workspace workspace;
    workspace.prepare(tiny_g32, true);
    require(workspace.matches(tiny_g32) && !workspace.matches(tiny_g64),
            "workspace geometry matching is wrong");
    test::GuardedDeviceBuffer bank_device(tiny_bank.size());
    bank_device.copy_from_host(tiny_bank.data(), tiny_bank.size());
    test::GuardedDeviceBuffer x_device(tiny_g32.hidden * 2), y_device(tiny_g32.hidden * 2);
    const auto x = make_activation(tiny_g32.hidden, 0, 5U);
    x_device.copy_from_host(x.data(), x.size() * 2);
    gpu::expert_forward(tiny_g32, static_cast<const std::byte*>(bank_device.data()), 0,
                        static_cast<const std::uint16_t*>(x_device.data()),
                        static_cast<std::uint16_t*>(y_device.data()), workspace,
                        canon::GateFunction::kGegluTanh, stream);
    test::cuda_synchronize(stream);
    (void)rejection<std::invalid_argument>(
        [&] {
            gpu::expert_forward(tiny_g32,
                                static_cast<const std::byte*>(bank_device.data()),
                                tiny_g32.experts,
                                static_cast<const std::uint16_t*>(x_device.data()),
                                static_cast<std::uint16_t*>(y_device.data()), workspace,
                                canon::GateFunction::kGegluTanh, stream);
        },
        "out-of-range expert accepted");
    (void)rejection<std::invalid_argument>(
        [&] {
            gpu::expert_forward(tiny_g32, nullptr, 0,
                                static_cast<const std::uint16_t*>(x_device.data()),
                                static_cast<std::uint16_t*>(y_device.data()), workspace,
                                canon::GateFunction::kGegluTanh, stream);
        },
        "null bank accepted");
    (void)rejection<std::invalid_argument>(
        [&] {
            gpu::expert_forward(tiny_g64,
                                static_cast<const std::byte*>(bank_device.data()), 0,
                                static_cast<const std::uint16_t*>(x_device.data()),
                                static_cast<std::uint16_t*>(y_device.data()), workspace,
                                canon::GateFunction::kGegluTanh, stream);
        },
        "wrong-geometry workspace accepted");
    std::cout << "refusals: malformed plans, out-of-range expert, null bank and wrong geometry "
                 "refused\n";
}

} // namespace

int main() {
    if (test::cuda_unavailable()) {
        std::cout << "gemma4 gpu expert: no CUDA device, skipped\n";
        return 77;
    }
    try {
        DeviceContext context;
        const cudaStream_t stream = context.stream;
        refusals(stream);
        tiny_exhaustive(QType::Q4_G32_FP16, QType::Q4_G32_FP16, "q4_g32", stream);
        tiny_exhaustive(QType::Q4_G64_FP16, QType::Q4_G64_FP16, "q4_g64", stream);
        tiny_exhaustive(QType::Q5_G64_FP16, QType::Q5_G64_FP16, "q5_g64", stream);
        tiny_exhaustive(QType::Q4_G128_FP16, QType::Q4_G64_FP16, "q4_g128/down_g64", stream);
        raw_matrix_edges(stream);
        real_geometry(QType::Q4_G32_FP16, QType::Q4_G32_FP16, "q4_g32", 101U, stream);
        real_geometry(QType::Q4_G64_FP16, QType::Q4_G64_FP16, "q4_g64", 103U, stream);
        real_geometry(QType::Q5_G64_FP16, QType::Q5_G64_FP16, "q5_g64", 107U, stream);
        real_geometry(QType::Q4_G128_FP16, QType::Q4_G64_FP16, "q4_g128/down_g64", 109U, stream);
        real_geometry(QType::Q4_G256_FP16, QType::Q4_G64_FP16, "q4_g256/down_g64", 113U, stream);
        std::cout << "gemma4 gpu expert: all checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "gemma4 gpu expert: " << error.what() << "\n";
        return 1;
    }
}
