// Host-tier CPU execution of one routed expert directly from a bound gemma4_expert_rs_k64_v1 bank.
//
// The implementation under test is src/models/gemma4/execution/host_expert.cpp: an independent
// RowSplit A16 route (K64 limb-tile traversal, GeGLU axis) that consumes Gemma4ExpertBinding planes.
// The oracle is the untouched test-only reference (src/models/gemma4/reference/moe_reference.cpp),
// which decodes the same bank through the registered geometry and walks logical groups directly.
// The two implementations share only canonical_math primitives; equality here is a real comparison.
// The NumPy FP64 oracle (moe_reference_oracle.py) remains the numeric authority and is run unchanged.
//
// Coverage:
//   * real [E=128, H=2816, I=704] q4_g32 / q4_g64 / q5_g64 banks with nontrivial dense codes and
//     diverse finite FP16 scales (subnormal to small normal, non-power-of-two) and several
//     activation patterns (plain, wide dynamic range, tiny, non-finite): the router's
//     deterministic top-8 plus experts 0 and 127, bit-identical output and gate/up/middle traces
//     vs the reference;
//   * exhaustive 128-expert coverage at tiny [128, 128, 192] geometry for all three formats;
//   * padding-group and record-tail mutation: outputs unchanged, the bank verifier still refuses;
//   * a native tiny artifact opened through Reader -> Gemma4MoeLayerBinding -> host route;
//   * negative bindings (planes, pointers, counts, K64 tiling, group/bits) and corrupt scales;
//   * one selected-8 "layer" timing per real format (bounded CPU fixture only, no GPU claim).

#include "artifact/fixture.h"
#include "artifact/gemma4_expert_bank.h"
#include "artifact/gemma4_moe_binding.h"
#include "artifact/reader.h"
#include "models/gemma4/execution/host_expert.h"
#include "models/gemma4/reference/moe_reference.h"
#include "ops/common/canonical_math.h"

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
using Shape = std::array<std::uint64_t, 3>;
using Json = test::artifact_fixture::Json;

constexpr std::uint64_t kRealExperts = 128;
constexpr std::uint64_t kRealHidden = 2816;
constexpr std::uint64_t kRealIntermediate = 704;

[[noreturn]] void fail(const std::string& detail) {
    throw std::runtime_error("gemma4 host expert test: " + detail);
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

template <class Error, class Fn>
void rejects(Fn&& fn, const std::string& message) {
    (void)rejection<Error>(std::forward<Fn>(fn), message);
}

std::uint16_t bf(float value) { return canon::f32_to_bf16_rn(value); }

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

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

void store_u16_le(std::byte* data, std::uint16_t word) {
    data[0] = std::byte(word & 0xFFU);
    data[1] = std::byte((word >> 8) & 0xFFU);
}

// Diverse finite nonnegative binary16 scales: minimum/maximum subnormal, minimum normal, and
// ordinary non-power-of-two values of increasing small magnitude. The range is deliberately
// bounded (<= 2^-5) so a random code times a ~unit activation lands in the O(1)..O(10) region where
// GeGLU and SwiGLU actually differ in BF16; extreme scales would saturate both activations to the
// same 0 or identity and make the gate comparison vacuous. The values still exercise FP16
// subnormal widening and non-power-of-two rounding.
constexpr std::array<std::uint16_t, 12> kScaleWords{
    0x0001U, 0x0200U, 0x03FFU, 0x0400U, 0x0801U, 0x0C00U,
    0x1000U, 0x1401U, 0x1800U, 0x1C00U, 0x2000U, 0x2800U,
};

// A valid deterministic bank with nontrivial represented weights: every logical group carries a
// nonzero finite FP16 scale (diverse words) and pseudo-random nibble/high code bytes. Padding
// groups, plane alignment bytes and the record tail stay zero.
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

std::vector<std::uint16_t> make_activation(std::uint64_t size, unsigned variant, std::uint32_t seed) {
    Lcg lcg{0x9E3779B97F4A7C15ULL + static_cast<std::uint64_t>(seed) * 1442695040888963407ULL +
            variant * 17U};
    std::vector<std::uint16_t> x(size);
    switch (variant % 4U) {
    case 0:
        // Dense ordinary values across several binades.
        for (auto& value : x) { value = bf(lcg.uniform(-3.0F, 3.0F)); }
        break;
    case 1:
        // Wide dynamic range: exponents 2..249 with random mantissas and signs, exercising the A16
        // column rounding and the far-below-exponent zero paths.
        for (auto& value : x) {
            const unsigned exponent = 2U + static_cast<unsigned>(lcg.next() % 248U);
            const unsigned mantissa = static_cast<unsigned>(lcg.next() % 128U);
            value = static_cast<std::uint16_t>(
                ((lcg.next() & 1U) << 15) | (exponent << 7) | mantissa);
        }
        break;
    case 2:
        // Tiny values: many elements round below the encoded resolution.
        for (auto& value : x) { value = bf(lcg.uniform(-0.001F, 0.001F)); }
        break;
    default:
        for (auto& value : x) { value = bf(lcg.uniform(-1.0F, 1.0F)); }
        x[seed % x.size()] = 0x7F80U; // one infinite element: canonical NaN outputs
        break;
    }
    return x;
}

void require_equal_bits(std::span<const std::uint16_t> host,
                        std::span<const std::uint16_t> reference, const std::string& label) {
    require(host.size() == reference.size(), label + ": sizes differ");
    for (std::size_t i = 0; i < host.size(); ++i) {
        if (host[i] != reference[i]) {
            char detail[192];
            std::snprintf(detail, sizeof detail, "%s: element %zu host 0x%04X reference 0x%04X",
                          label.c_str(), i, host[i], reference[i]);
            fail(detail);
        }
    }
}

void compare_expert(const Gemma4ExpertBankGeometry& geometry, std::span<const std::byte> bank,
                    std::uint64_t expert, std::span<const std::uint16_t> x,
                    canon::GateFunction gate, const std::string& label,
                    host::Workspace& workspace) {
    const auto binding = artifact::gemma4_expert_planes(geometry, bank, expert);
    const std::uint64_t hidden = geometry.hidden;
    std::vector<std::uint16_t> host_y(hidden);
    std::vector<std::uint16_t> reference_y(hidden);
    host::ExpertTrace host_trace;
    reference::ExpertTrace reference_trace;
    host::expert_forward(binding, gate, x, host_y, workspace, &host_trace);
    reference::expert_forward(geometry, bank, expert, x, reference_y, gate, &reference_trace,
                              reference::ExpertAccumulation::kContract);
    require_equal_bits(host_y, reference_y, label + " y");
    require_equal_bits(host_trace.gate, reference_trace.gate, label + " gate");
    require_equal_bits(host_trace.up, reference_trace.up, label + " up");
    require_equal_bits(host_trace.middle, reference_trace.middle, label + " middle");
}

void mutate_padding(std::vector<std::byte>& bank, const Gemma4ExpertBankGeometry& geometry,
                    std::uint64_t expert) {
    const RowSplitMatrixPlan& plan = geometry.down;
    const std::uint64_t logical = plan.k / geometry.group_size;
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
        store_u16_le(down + plan.scale_offset + group * 2, 0xFFFFU);
    }
    const std::uint64_t tail = geometry.down_offset() + plan.payload_bytes;
    for (std::uint64_t i = tail; i < geometry.record_bytes; ++i) {
        bank[geometry.record_offset(expert) + i] = std::byte{0xA5};
    }
}

void padding_independence(const Gemma4ExpertBankGeometry& geometry,
                          const std::vector<std::byte>& bank, std::uint64_t expert,
                          std::span<const std::uint16_t> x, const std::string& label,
                          host::Workspace& workspace) {
    const auto binding = artifact::gemma4_expert_planes(geometry, bank, expert);
    std::vector<std::uint16_t> baseline(geometry.hidden);
    host::expert_forward(binding, canon::GateFunction::kGegluTanh, x, baseline, workspace);

    auto mutated = bank;
    mutate_padding(mutated, geometry, expert);
    rejects<std::invalid_argument>(
        [&] { (void)artifact::verify_gemma4_expert_bank(geometry, mutated); },
        label + ": the bank verifier accepted mutated padding");
    const auto mutated_binding = artifact::gemma4_expert_planes(geometry, mutated, expert);
    std::vector<std::uint16_t> mutated_output(geometry.hidden);
    host::expert_forward(mutated_binding, canon::GateFunction::kGegluTanh, x, mutated_output,
                         workspace);
    require_equal_bits(mutated_output, baseline, label + " padding-mutated");
    std::vector<std::uint16_t> reference_output(geometry.hidden);
    reference::expert_forward(geometry, mutated, expert, x, reference_output,
                              canon::GateFunction::kGegluTanh);
    require_equal_bits(reference_output, baseline, label + " padding-mutated reference");
}

struct Selection {
    std::array<std::uint64_t, 8> router{};
    std::vector<std::uint64_t> all;
};

// The router's deterministic top-8 at the real geometry, plus experts 0 and 127.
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
    const reference::RouterWeights weights{projection, scale, per_expert};
    const reference::RouterResult routed = reference::router(weights, residual, 1e-6F);
    Selection selection;
    for (std::size_t slot = 0; slot < selection.router.size(); ++slot) {
        selection.router[slot] = routed.ids[slot];
        selection.all.push_back(routed.ids[slot]);
    }
    for (const std::uint64_t must : {std::uint64_t{0}, experts - 1}) {
        if (std::find(selection.all.begin(), selection.all.end(), must) == selection.all.end()) {
            selection.all.push_back(must);
        }
    }
    return selection;
}

void real_geometry(const QType format, const char* name, std::uint32_t seed) {
    const auto geometry =
        gemma4_expert_bank_geometry(format, Shape{kRealExperts, kRealHidden, kRealIntermediate});
    auto bank = build_bank(geometry, seed);
    const auto receipt = artifact::verify_gemma4_expert_bank(geometry, bank);
    require(receipt.experts == kRealExperts && receipt.matrices == 3 * kRealExperts,
            std::string(name) + ": real bank receipt disagrees");
    require(receipt.padding_groups > 0, std::string(name) + ": real bank has no padding groups");

    const Selection selection = router_selection(kRealExperts, kRealHidden, seed + 11U);
    require(selection.all.size() >= 8 && selection.all.size() <= 10,
            std::string(name) + ": router selection is not the top-8 plus 0/127");

    host::Workspace workspace;
    workspace.prepare(artifact::gemma4_expert_planes(geometry, bank, 0), true);
    require(workspace.trace_enabled() && workspace.hidden() == kRealHidden &&
                workspace.intermediate() == kRealIntermediate,
            std::string(name) + ": the workspace did not prepare for the real geometry");

    for (const std::uint64_t expert : selection.all) {
        const auto x = make_activation(kRealHidden, 0, seed + static_cast<std::uint32_t>(expert));
        compare_expert(geometry, bank, expert, x, canon::GateFunction::kGegluTanh,
                       std::string(name) + " expert " + std::to_string(expert), workspace);
    }
    // Several more activation shapes on the endpoints, still a bounded subset.
    for (unsigned variant = 1; variant < 4; ++variant) {
        compare_expert(geometry, bank, 0, make_activation(kRealHidden, variant, seed + variant),
                       canon::GateFunction::kGegluTanh,
                       std::string(name) + " expert 0 variant " + std::to_string(variant), workspace);
        compare_expert(geometry, bank, kRealExperts - 1,
                       make_activation(kRealHidden, variant, seed + 100U + variant),
                       canon::GateFunction::kGegluTanh,
                       std::string(name) + " expert 127 variant " + std::to_string(variant),
                       workspace);
    }

    // SwiGLU is the same contract path at a different activation; host and reference must still
    // agree bit for bit, and it must not be the GeGLU result.
    const auto x0 = make_activation(kRealHidden, 0, seed + 7U);
    compare_expert(geometry, bank, 0, x0, canon::GateFunction::kSwiglu,
                   std::string(name) + " expert 0 swiglu", workspace);
    const auto binding = artifact::gemma4_expert_planes(geometry, bank, 0);
    host::Workspace geglu_workspace;
    host::Workspace swiglu_workspace;
    geglu_workspace.prepare(binding, true);
    swiglu_workspace.prepare(binding, true);
    std::vector<std::uint16_t> geglu(geometry.hidden);
    std::vector<std::uint16_t> swiglu(geometry.hidden);
    host::ExpertTrace geglu_trace, swiglu_trace;
    host::expert_forward(binding, canon::GateFunction::kGegluTanh, x0, geglu, geglu_workspace,
                         &geglu_trace);
    host::expert_forward(binding, canon::GateFunction::kSwiglu, x0, swiglu, swiglu_workspace,
                         &swiglu_trace);
    std::size_t middle_diff = 0, output_diff = 0;
    for (std::size_t i = 0; i < geglu_trace.middle.size(); ++i) {
        middle_diff += geglu_trace.middle[i] != swiglu_trace.middle[i];
    }
    for (std::size_t i = 0; i < geglu.size(); ++i) { output_diff += geglu[i] != swiglu[i]; }
    require(middle_diff > 0 && output_diff > 0,
            std::string(name) + ": SwiGLU and GeGLU host traces do not differ");

    padding_independence(geometry, bank, 0, x0, std::string(name) + " expert 0", workspace);

    // Bounded timing: one selected-8 layer, host route only (no GPU, no serving claim).
    std::vector<std::uint16_t> y(geometry.hidden);
    const auto run_layer = [&](std::span<const std::uint64_t> ids) {
        for (const std::uint64_t expert : ids) {
            const auto planes = artifact::gemma4_expert_planes(geometry, bank, expert);
            host::expert_forward(planes, canon::GateFunction::kGegluTanh, x0, y, workspace);
        }
    };
    run_layer(selection.router); // warm
    double best_ms = std::numeric_limits<double>::infinity();
    for (int repetition = 0; repetition < 3; ++repetition) {
        const auto start = std::chrono::steady_clock::now();
        run_layer(selection.router);
        const auto end = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(end - start).count();
        best_ms = std::min(best_ms, ms);
    }
    std::cout << "real " << name << ": selected-8 layer host CPU " << best_ms
              << " ms (best of 3), bank " << bank.size() << " bytes\n";
    std::cout << "real " << name << ": " << selection.all.size()
              << " experts + endpoint variants + SwiGLU bit-identical; padding independent\n";
}

// ---- tiny exhaustive and forged-binding checks ------------------------------------------------

RowSplitMatrixPlan make_plan(std::uint64_t n, std::uint64_t k, std::uint64_t group, unsigned bits) {
    RowSplitMatrixPlan plan;
    plan.n = n;
    plan.k = k;
    plan.padded_columns = align_up(k, 128);
    plan.groups_per_row = plan.padded_columns / group;
    plan.base_bytes_per_group = group * 4 / 8;
    plan.high_bytes_per_group = bits == 5 ? group / 8 : 0;
    plan.base_row_bytes = plan.groups_per_row * plan.base_bytes_per_group;
    plan.high_row_bytes = plan.groups_per_row * plan.high_bytes_per_group;
    plan.scale_row_bytes = plan.groups_per_row * 2;
    plan.base_bytes = n * plan.base_row_bytes;
    plan.high_offset = align_up(plan.base_bytes, 256);
    plan.high_bytes = n * plan.high_row_bytes;
    plan.scale_offset = plan.high_offset + align_up(plan.high_bytes, 256);
    plan.scale_bytes = n * plan.scale_row_bytes;
    plan.payload_bytes = plan.scale_offset + plan.scale_bytes;
    return plan;
}

struct Forged {
    std::vector<std::byte> storage;
    artifact::Gemma4ExpertBinding binding;
};

Forged forge(const std::array<RowSplitMatrixPlan, 3>& plans, std::uint64_t group, unsigned bits) {
    Forged out;
    std::uint64_t total = 0;
    for (const auto& plan : plans) { total += plan.payload_bytes; }
    out.storage.assign(total, std::byte{0});
    std::uint64_t offset = 0;
    const auto bind = [&](const RowSplitMatrixPlan& plan) {
        artifact::Gemma4MatrixBinding matrix;
        matrix.plan = plan;
        matrix.payload = std::span<const std::byte>(out.storage.data() + offset, plan.payload_bytes);
        matrix.codes = matrix.payload.data();
        matrix.high = plan.high_bytes != 0 ? matrix.payload.data() + plan.high_offset : nullptr;
        matrix.scales = matrix.payload.data() + plan.scale_offset;
        matrix.group_size = group;
        matrix.bits = bits;
        offset += plan.payload_bytes;
        return matrix;
    };
    out.binding.expert = 0;
    out.binding.gate = bind(plans[0]);
    out.binding.up = bind(plans[1]);
    out.binding.down = bind(plans[2]);
    return out;
}

void negative_bindings() {
    // A valid forged binding is accepted (the validator is not vacuous).
    const RowSplitMatrixPlan gate = make_plan(64, 64, 32, 4);
    const RowSplitMatrixPlan down = make_plan(64, 64, 32, 4);
    const Forged valid = forge({gate, gate, down}, 32, 4);
    host::require_binding(valid.binding);

    // Pointer/plane disagreements.
    {
        auto bad = valid.binding;
        bad.gate.high = bad.gate.payload.data(); // Q4 with a high plane
        rejects<std::invalid_argument>([&] { host::require_binding(bad); },
                                       "accepted a Q4 high-plane pointer");
    }
    {
        auto bad = valid.binding;
        bad.up.scales = bad.up.payload.data();
        rejects<std::invalid_argument>([&] { host::require_binding(bad); },
                                       "accepted a scale pointer at the payload start");
    }
    {
        auto bad = valid.binding;
        bad.down.payload = bad.down.payload.first(bad.down.payload.size() - 1);
        rejects<std::invalid_argument>([&] { host::require_binding(bad); },
                                       "accepted a shortened payload");
    }
    {
        auto bad = valid.binding;
        bad.gate.codes = bad.gate.payload.data() + 1;
        rejects<std::invalid_argument>([&] { host::require_binding(bad); },
                                       "accepted a code pointer past the payload start");
    }
    {
        auto bad = valid.binding;
        bad.down.bits = 6;
        rejects<std::invalid_argument>([&] { host::require_binding(bad); },
                                       "accepted a six-bit code width");
    }
    {
        auto bad = valid.binding;
        bad.up.group_size = 48;
        rejects<std::invalid_argument>([&] { host::require_binding(bad); },
                                       "accepted a 48-element group");
    }
    {
        auto bad = valid.binding;
        bad.gate.plan.groups_per_row += 1;
        rejects<std::invalid_argument>([&] { host::require_binding(bad); },
                                       "accepted a mismatched group count");
    }

    // Count relations.
    {
        auto bad = valid.binding;
        bad.up.plan.n += 1;
        rejects<std::invalid_argument>([&] { host::require_binding(bad); },
                                       "accepted gate/up row disagreement");
    }
    {
        auto bad = valid.binding;
        bad.down.plan.n += 1;
        rejects<std::invalid_argument>([&] { host::require_binding(bad); },
                                       "accepted a down row count different from hidden");
    }

    // Q5 requires the high plane and keeps its per-group bytes.
    const RowSplitMatrixPlan gate5 = make_plan(64, 64, 64, 5);
    const Forged forged5 = forge({gate5, gate5, make_plan(64, 64, 64, 5)}, 64, 5);
    host::require_binding(forged5.binding);
    {
        auto bad = forged5.binding;
        bad.gate.high = nullptr;
        rejects<std::invalid_argument>([&] { host::require_binding(bad); },
                                       "accepted a Q5 matrix without its high plane");
    }
    {
        auto bad = forged5.binding;
        bad.down.high = bad.down.payload.data();
        rejects<std::invalid_argument>([&] { host::require_binding(bad); },
                                       "accepted a Q5 high plane at the payload start");
    }

    // A consistent row_split with K=32 is not a K64 limb plane.
    {
        const RowSplitMatrixPlan gate32 = make_plan(64, 32, 32, 4);
        const Forged narrow =
            forge({gate32, gate32, make_plan(32, 64, 32, 4)}, 32, 4);
        const std::string message = rejection<std::invalid_argument>(
            [&] { host::require_binding(narrow.binding); },
            "accepted a K=32 matrix on the K64 limb path");
        require(message.find("K64") != std::string::npos,
                "the K64 refusal does not name the limb tile");
    }

    // Execution width, workspace and out-of-range/bank-size refusals.
    {
        host::Workspace valid_workspace;
        valid_workspace.prepare(valid.binding, true);
        std::vector<std::uint16_t> x(63), y(64);
        rejects<std::invalid_argument>(
            [&] {
                host::expert_forward(valid.binding, canon::GateFunction::kGegluTanh, x, y,
                                     valid_workspace);
            },
            "accepted a short activation");

        host::Workspace unprepared;
        std::vector<std::uint16_t> full_x(64, bf(0.5F)), full_y(64);
        rejects<std::invalid_argument>(
            [&] {
                host::expert_forward(valid.binding, canon::GateFunction::kGegluTanh, full_x, full_y,
                                     unprepared);
            },
            "accepted an unprepared workspace");

        host::Workspace no_trace;
        no_trace.prepare(valid.binding, false);
        host::ExpertTrace trace;
        rejects<std::invalid_argument>(
            [&] {
                host::expert_forward(valid.binding, canon::GateFunction::kGegluTanh, full_x, full_y,
                                     no_trace, &trace);
            },
            "accepted a trace request on a workspace without trace storage");

        auto tampered_plan = valid.binding;
        tampered_plan.gate.plan.payload_bytes += 1;
        rejects<std::invalid_argument>(
            [&] {
                host::expert_forward(tampered_plan, canon::GateFunction::kGegluTanh, full_x, full_y,
                                     valid_workspace);
            },
            "accepted a plan mutated after prepare");

        auto tampered_pointer = valid.binding;
        tampered_pointer.up.codes = tampered_pointer.up.payload.data() + 1;
        rejects<std::invalid_argument>(
            [&] {
                host::expert_forward(tampered_pointer, canon::GateFunction::kGegluTanh, full_x,
                                     full_y, valid_workspace);
            },
            "accepted a pointer mutated after prepare");

        const auto q5_geometry =
            gemma4_expert_bank_geometry(QType::Q5_G64_FP16, Shape{2, 64, 64});
        const auto q5_bank = build_bank(q5_geometry, 10);
        const auto q5_binding = artifact::gemma4_expert_planes(q5_geometry, q5_bank, 0);
        rejects<std::invalid_argument>(
            [&] {
                host::expert_forward(q5_binding, canon::GateFunction::kGegluTanh, full_x, full_y,
                                     valid_workspace);
            },
            "accepted a workspace prepared for another format");
    }
    {
        const auto geometry =
            gemma4_expert_bank_geometry(QType::Q4_G32_FP16, Shape{2, 64, 64});
        const auto bank = build_bank(geometry, 5);
        rejects<artifact::ArtifactError>(
            [&] { (void)artifact::gemma4_expert_planes(geometry, bank, 2); },
            "accepted an expert index outside the bank");
        rejects<artifact::ArtifactError>(
            [&] {
                (void)artifact::gemma4_expert_planes(
                    geometry, std::span<const std::byte>(bank.data(), bank.size() - 1), 0);
            },
            "accepted a bank with a mismatched byte count");
    }

    // A corrupt logical scale fails closed in execution (not merely in the verifier).
    {
        const auto geometry =
            gemma4_expert_bank_geometry(QType::Q4_G32_FP16, Shape{2, 64, 64});
        auto bank = build_bank(geometry, 9);
        std::byte* scale = bank.data() + geometry.record_offset(0) + geometry.gate.scale_offset;
        store_u16_le(scale, 0xBC00U); // -1.0
        const auto binding = artifact::gemma4_expert_planes(geometry, bank, 0);
        host::Workspace workspace;
        workspace.prepare(binding, false);
        std::vector<std::uint16_t> x(64, bf(0.5F)), y(64);
        rejects<std::invalid_argument>(
            [&] {
                host::expert_forward(binding, canon::GateFunction::kGegluTanh, x, y, workspace);
            },
            "accepted a negative stored logical scale");
        store_u16_le(scale, 0x7C00U); // +Inf
        rejects<std::invalid_argument>(
            [&] {
                host::expert_forward(binding, canon::GateFunction::kGegluTanh, x, y, workspace);
            },
            "accepted a non-finite stored logical scale");
    }
}

void workspace_reuse() {
    const auto geometry = gemma4_expert_bank_geometry(QType::Q4_G32_FP16, Shape{4, 64, 64});
    const auto bank = build_bank(geometry, 31U);
    const auto first = artifact::gemma4_expert_planes(geometry, bank, 1);
    const auto second = artifact::gemma4_expert_planes(geometry, bank, 2);
    host::Workspace workspace;
    workspace.prepare(first, true);
    require(workspace.trace_enabled() && workspace.hidden() == 64 &&
                workspace.intermediate() == 64,
            "the reuse workspace did not prepare");

    const auto xa = make_activation(geometry.hidden, 0, 1U);
    const auto xb = make_activation(geometry.hidden, 1, 2U);
    std::vector<std::uint16_t> y_first(64), y_other(64), y_again(64);
    host::ExpertTrace first_trace, other_trace, again_trace;
    host::expert_forward(first, canon::GateFunction::kGegluTanh, xa, y_first, workspace,
                         &first_trace);
    // The trace spans are views; copy them before the intervening call overwrites the workspace.
    const std::vector<std::uint16_t> gate_first(first_trace.gate.begin(), first_trace.gate.end());
    const std::vector<std::uint16_t> up_first(first_trace.up.begin(), first_trace.up.end());
    const std::vector<std::uint16_t> middle_first(first_trace.middle.begin(),
                                                  first_trace.middle.end());
    host::expert_forward(second, canon::GateFunction::kGegluTanh, xb, y_other, workspace,
                         &other_trace);
    host::expert_forward(first, canon::GateFunction::kGegluTanh, xa, y_again, workspace,
                         &again_trace);
    require(y_other != y_first, "the intervening expert produced the same output");
    require_equal_bits(y_again, y_first, "workspace reuse y");
    require_equal_bits(again_trace.gate, gate_first, "workspace reuse gate");
    require_equal_bits(again_trace.up, up_first, "workspace reuse up");
    require_equal_bits(again_trace.middle, middle_first, "workspace reuse middle");
    compare_expert(geometry, bank, 1, xa, canon::GateFunction::kGegluTanh, "workspace reuse expert",
                   workspace);
    std::cout << "workspace: repeated/different calls reuse buffers without stale data\n";
}

void tiny_exhaustive(const QType format, const char* name) {
    const auto geometry =
        gemma4_expert_bank_geometry(format, Shape{128, 128, 192});
    const auto bank = build_bank(geometry, 21U);
    const auto receipt = artifact::verify_gemma4_expert_bank(geometry, bank);
    require(receipt.experts == 128 && receipt.matrices == 384,
            std::string(name) + ": tiny bank receipt disagrees");
    host::Workspace workspace;
    workspace.prepare(artifact::gemma4_expert_planes(geometry, bank, 0), true);
    for (std::uint64_t expert = 0; expert < 128; ++expert) {
        const auto x = make_activation(geometry.hidden, static_cast<unsigned>(expert % 4U),
                                       static_cast<std::uint32_t>(expert));
        compare_expert(geometry, bank, expert, x, canon::GateFunction::kGegluTanh,
                       std::string(name) + " tiny expert " + std::to_string(expert), workspace);
    }
    const auto x = make_activation(geometry.hidden, 0, 77U);
    padding_independence(geometry, bank, 63, x, std::string(name) + " tiny expert 63",
                         workspace);

    // A non-finite activation column yields canonical NaNs on both routes.
    auto poisoned = make_activation(geometry.hidden, 0, 3U);
    poisoned[0] = 0x7F80U;
    const auto binding = artifact::gemma4_expert_planes(geometry, bank, 5);
    std::vector<std::uint16_t> host_y(geometry.hidden);
    std::vector<std::uint16_t> reference_y(geometry.hidden);
    host::expert_forward(binding, canon::GateFunction::kGegluTanh, poisoned, host_y, workspace);
    reference::expert_forward(geometry, bank, 5, poisoned, reference_y,
                              canon::GateFunction::kGegluTanh);
    require_equal_bits(host_y, reference_y, std::string(name) + " tiny nan");
    for (const std::uint16_t word : host_y) {
        require(word == 0x7FC0U, std::string(name) + ": a non-finite column is not canonical NaN");
    }
    std::cout << "tiny " << name << ": 128 experts exhaustive bit-identical; padding and NaN ok\n";
}

// ---- native tiny artifact through the real binder ---------------------------------------------

artifact::Gemma4ExpertBankContract contract_for(const Gemma4ExpertBankGeometry& geometry,
                                               const std::string& object) {
    artifact::Gemma4ExpertBankContract contract;
    contract.object.object      = object;
    contract.format             = geometry.format;
    contract.down_format        = geometry.down_format;
    contract.experts            = geometry.experts;
    contract.hidden             = geometry.hidden;
    contract.intermediate       = geometry.intermediate;
    contract.group_size         = geometry.group_size;
    contract.bits               = geometry.bits;
    contract.down_group_size    = geometry.down_group_size;
    contract.down_bits          = geometry.down_bits;
    contract.record_bytes       = geometry.record_bytes;
    contract.record_stride      = geometry.record_stride;
    contract.layer_bytes        = geometry.payload_bytes();
    contract.gate_offset        = 0;
    contract.up_offset          = geometry.gate.payload_bytes;
    contract.down_offset        = geometry.down_offset();
    contract.down_k             = geometry.down.k;
    contract.down_k_pad         = geometry.down.padded_columns;
    contract.down_logical_groups = geometry.down.k / geometry.down_group_size;
    contract.down_padding_groups = geometry.down.groups_per_row - contract.down_logical_groups;
    contract.padding_groups =
        contract.down_padding_groups * geometry.down.n * geometry.experts;
    contract.padding_bytes =
        contract.padding_groups * (geometry.down_group_size * geometry.down_bits / 8 + 2);
    return contract;
}

artifact::Gemma4TensorContract tensor_contract(const std::string& object,
                                               std::vector<std::uint64_t> shape) {
    artifact::Gemma4TensorContract contract;
    contract.object.object = object;
    contract.shape = std::move(shape);
    return contract;
}

artifact::Gemma4MoeLayerContract layer_contract(const Gemma4ExpertBankGeometry& geometry,
                                                const std::string& bank_object,
                                                std::uint64_t experts, std::uint64_t hidden) {
    artifact::Gemma4MoeLayerContract contract;
    contract.bank = contract_for(geometry, bank_object);
    contract.router_projection = tensor_contract("router_projection", {experts, hidden});
    contract.router_scale = tensor_contract("router_scale", {hidden});
    contract.per_expert_scale = tensor_contract("per_expert_scale", {experts});
    contract.pre_feedforward_norm_2 = tensor_contract("pre_ffn_norm_2", {hidden});
    contract.post_feedforward_norm_1 = tensor_contract("post_ffn_norm_1", {hidden});
    contract.post_feedforward_norm_2 = tensor_contract("post_ffn_norm_2", {hidden});
    return contract;
}

void add_object(Json& root, const std::string& id, std::vector<std::uint64_t> shape,
                const std::string& format, const std::string& layout, std::uint64_t offset,
                std::uint64_t bytes) {
    root["objects"].push_back({{"id", id},
                               {"kind", "tensor"},
                               {"shape", shape},
                               {"format", format},
                               {"layout", layout},
                               {"offset", offset},
                               {"bytes", bytes}});
}

void tiny_artifact() {
    constexpr std::uint64_t kExperts = 2;
    constexpr std::uint64_t kHidden = 128;
    constexpr std::uint64_t kIntermediate = 192;

    const auto q4 = gemma4_expert_bank_geometry(
        QType::Q4_G64_FP16, Shape{kExperts, kHidden, kIntermediate});
    const auto q5 = gemma4_expert_bank_geometry(
        QType::Q5_G64_FP16, Shape{kExperts, kHidden, kIntermediate});
    const auto bank_q4 = build_bank(q4, 41U);
    const auto bank_q5 = build_bank(q5, 43U);

    Lcg lcg{1234567};
    std::vector<std::uint16_t> router_projection(kExperts * kHidden);
    std::vector<std::uint16_t> router_scale(kHidden);
    std::vector<std::uint16_t> per_expert_scale(kExperts);
    std::vector<std::uint16_t> norm_a(kHidden), norm_b(kHidden), norm_c(kHidden);
    for (auto& value : router_projection) { value = bf(lcg.uniform(-0.1F, 0.1F)); }
    for (auto& value : router_scale) { value = bf(lcg.uniform(0.25F, 1.75F)); }
    for (auto& value : per_expert_scale) { value = bf(lcg.uniform(0.5F, 1.5F)); }
    for (auto& value : norm_a) { value = bf(lcg.uniform(0.5F, 1.5F)); }
    for (auto& value : norm_b) { value = bf(lcg.uniform(0.5F, 1.5F)); }
    for (auto& value : norm_c) { value = bf(lcg.uniform(0.5F, 1.5F)); }

    const auto bytes_of = [](const std::vector<std::uint16_t>& words) {
        return static_cast<std::uint64_t>(words.size() * 2);
    };
    std::uint64_t offset = 0;
    const auto place = [&](std::uint64_t bytes, std::uint64_t alignment) {
        offset = align_up(offset, alignment);
        const std::uint64_t at = offset;
        offset += bytes;
        return at;
    };
    Json root;
    root["components"] = Json{
        {"text", Json{{"config", Json::object()}, {"resources", Json::object()}}}};
    root["objects"] = Json::array();
    root["bindings"] = Json::object();
    root["uses"] = Json::array();

    const std::uint64_t bank_q4_at = place(bank_q4.size(), 4096);
    const std::uint64_t bank_q5_at = place(bank_q5.size(), 4096);
    const std::uint64_t projection_at = place(bytes_of(router_projection), 256);
    const std::uint64_t scale_at = place(bytes_of(router_scale), 256);
    const std::uint64_t per_expert_at = place(bytes_of(per_expert_scale), 256);
    const std::uint64_t norm_a_at = place(bytes_of(norm_a), 256);
    const std::uint64_t norm_b_at = place(bytes_of(norm_b), 256);
    const std::uint64_t norm_c_at = place(bytes_of(norm_c), 256);
    const std::uint64_t total = offset;

    add_object(root, "bank_q4", {kExperts, kHidden, kIntermediate}, "q4_g64_fp16",
               "gemma4_expert_rs_k64_v1", bank_q4_at, bank_q4.size());
    add_object(root, "bank_q5", {kExperts, kHidden, kIntermediate}, "q5_g64_fp16",
               "gemma4_expert_rs_k64_v1", bank_q5_at, bank_q5.size());
    add_object(root, "router_projection", {kExperts, kHidden}, "bf16", "contiguous_le_v1",
               projection_at, bytes_of(router_projection));
    add_object(root, "router_scale", {kHidden}, "bf16", "contiguous_le_v1", scale_at,
               bytes_of(router_scale));
    add_object(root, "per_expert_scale", {kExperts}, "bf16", "contiguous_le_v1", per_expert_at,
               bytes_of(per_expert_scale));
    add_object(root, "pre_ffn_norm_2", {kHidden}, "bf16", "contiguous_le_v1", norm_a_at,
               bytes_of(norm_a));
    add_object(root, "post_ffn_norm_1", {kHidden}, "bf16", "contiguous_le_v1", norm_b_at,
               bytes_of(norm_b));
    add_object(root, "post_ffn_norm_2", {kHidden}, "bf16", "contiguous_le_v1", norm_c_at,
               bytes_of(norm_c));
    root["files"] = Json::array({Json{{"path", nullptr}, {"payload_bytes", total}}});
    root["metadata"] = Json{{"name", "gemma4-host-expert-fixture"}};

    test::artifact_fixture::Fixture fixture;
    fixture.root = std::move(root);
    fixture.payload.assign(static_cast<std::size_t>(total), std::byte{0});
    const auto copy = [&](std::uint64_t at, const void* data, std::uint64_t bytes) {
        std::memcpy(fixture.payload.data() + at, data, static_cast<std::size_t>(bytes));
    };
    copy(bank_q4_at, bank_q4.data(), bank_q4.size());
    copy(bank_q5_at, bank_q5.data(), bank_q5.size());
    copy(projection_at, router_projection.data(), bytes_of(router_projection));
    copy(scale_at, router_scale.data(), bytes_of(router_scale));
    copy(per_expert_at, per_expert_scale.data(), bytes_of(per_expert_scale));
    copy(norm_a_at, norm_a.data(), bytes_of(norm_a));
    copy(norm_b_at, norm_b.data(), bytes_of(norm_b));
    copy(norm_c_at, norm_c.data(), bytes_of(norm_c));
    fixture.write();

    artifact::Reader reader(fixture.entry);
    const std::array<artifact::Gemma4MoeLayerContract, 2> contracts{
        layer_contract(q4, "bank_q4", kExperts, kHidden),
        layer_contract(q5, "bank_q5", kExperts, kHidden),
    };
    for (std::size_t layer = 0; layer < contracts.size(); ++layer) {
        const artifact::Gemma4MoeLayerBinding binding(reader, contracts[layer]);
        const auto& geometry = binding.geometry();
        require(geometry.experts == kExperts && geometry.hidden == kHidden &&
                    geometry.intermediate == kIntermediate,
                "the bound tiny geometry differs from the contract");
        const auto& bank = layer == 0 ? bank_q4 : bank_q5;
        require(binding.bank().size() == bank.size(), "the bound bank size differs");
        host::Workspace workspace;
        workspace.prepare(binding.expert(0), true);
        for (std::uint64_t expert = 0; expert < kExperts; ++expert) {
            const auto bound = binding.expert(expert);
            const auto direct = artifact::gemma4_expert_planes(geometry, binding.bank(), expert);
            require(bound.gate.plan.payload_bytes == direct.gate.plan.payload_bytes &&
                        bound.gate.payload.data() == direct.gate.payload.data() &&
                        bound.up.payload.data() == direct.up.payload.data() &&
                        bound.down.payload.data() == direct.down.payload.data(),
                    "the binder's expert plane derivation differs from the free function");
            require(bound.gate.group_size == geometry.group_size &&
                        bound.gate.bits == geometry.bits,
                    "the bound matrix does not carry the registered group/bits");
            const auto x = make_activation(kHidden, static_cast<unsigned>(expert), 5U + layer);
            compare_expert(geometry, binding.bank(), expert, x,
                           canon::GateFunction::kGegluTanh,
                           "artifact layer " + std::to_string(layer) + " expert " +
                               std::to_string(expert),
                           workspace);
        }
    }
    std::cout << "artifact: two tiny layers bound and executed bit-identically\n";
}

void real_geometry_all() {
    real_geometry(QType::Q4_G32_FP16, "q4_g32", 101U);
    real_geometry(QType::Q4_G64_FP16, "q4_g64", 103U);
    real_geometry(QType::Q5_G64_FP16, "q5_g64", 107U);
}

} // namespace

int main() {
    try {
        negative_bindings();
        workspace_reuse();
        tiny_exhaustive(QType::Q4_G32_FP16, "q4_g32");
        tiny_exhaustive(QType::Q4_G64_FP16, "q4_g64");
        tiny_exhaustive(QType::Q5_G64_FP16, "q5_g64");
        tiny_artifact();
        real_geometry_all();
        std::cout << "gemma4 host expert: all checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "gemma4 host expert: " << error.what() << "\n";
        return 1;
    }
}
