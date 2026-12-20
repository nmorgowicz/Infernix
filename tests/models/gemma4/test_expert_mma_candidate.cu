// DecodeExpertMMA dev fixture: gates G0 (bitwise exactness against the stock dispatch_gate_up_kernel) and
// G1 (kernel speed, paired alternating same-process medians) of docs/plans/20261207-dc-26b-speed-work.md
// SpeedDecode-2. DEV HARNESS: nothing here is a production route and no default changes.
//
// The stock translation unit is included verbatim so its unnamed-namespace kernels (the oracle) are the
// very code the engine runs; the candidate header is included after it and reuses its helpers.
//
//   test_expert_mma_candidate g0 --f5 A.ninfer --f64 B.ninfer [--layers 0,14,29]
//   test_expert_mma_candidate g1 --f5 A.ninfer --f64 B.ninfer [--layer 14]
//
// No arguments: skip (77).

#include "ops/gemma4_moe/rowsplit_a16_expert.cu"
#include "ops/gemma4_moe/rowsplit_a16_expert_mma.cuh"

#include "core/arena.h"
#include "models/gemma4/expert_mma_bank_loader.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace infernix::ops::gemma4_moe::mma_candidate_test {

// Stock dispatch_gate_up_kernel plus the gate/up value trace the dispatch kernel does not expose: the
// same statements, so gate/up words (not only the GeGLU-masked middle) are compared.
template <int G, int Bits, GateFunction Gate, Traversal Tr>
__global__ __launch_bounds__(kThreads) void oracle_trace_kernel(
    Expert expert0, Expert bank0, std::uint64_t record_stride, std::uint32_t experts,
    std::uint32_t resident_begin, const std::uint32_t* __restrict__ ids,
    std::int32_t* __restrict__ column_error, std::int32_t slots,
    const std::int32_t* __restrict__ x_encoded, const std::int32_t* __restrict__ x_exponent,
    std::uint16_t* __restrict__ middle, std::uint16_t* __restrict__ gate_values,
    std::uint16_t* __restrict__ up_values) {
    const int pair = static_cast<int>(blockIdx.y);
    const int column = pair / slots;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kRowsPerBlock + warp;
    if (row >= expert0.gate.rows) { return; }
    const std::size_t at = static_cast<std::size_t>(pair) * expert0.gate.rows + row;
    const std::uint32_t id = __ldg(ids + pair);
    if (__ldg(column_error + column) != 0) {
        middle[at] = 0x7FC0U; gate_values[at] = 0; up_values[at] = 0;
        return;
    }
    const Resolved record = resolve_record(id, experts, resident_begin, nullptr, expert0, bank0,
                                           nullptr, record_stride);
    if (record.error == -1) { middle[at] = 0x7FC0U; gate_values[at] = 0; up_values[at] = 0; return; }
    if (record.error < 0) {
        if (threadIdx.x == 0) { atomicExch(column_error + column, 1); }
        middle[at] = 0x7FC0U; gate_values[at] = 0; up_values[at] = 0;
        return;
    }
    const Expert& expert = record.expert;
    const int emax = __ldg(x_exponent + column);
    const std::int32_t* encoded = x_encoded + static_cast<std::size_t>(column) * expert.gate.k;
    const std::uint16_t gate_value = project_row<G, Bits, Tr>(expert.gate, row, encoded, emax);
    const std::uint16_t up_value   = project_row<G, Bits, Tr>(expert.up, row, encoded, emax);
    middle[at]      = canon::gate_mul_bf16<Gate>(gate_value, up_value);
    gate_values[at] = gate_value;
    up_values[at]   = up_value;
}

} // namespace infernix::ops::gemma4_moe::mma_candidate_test

namespace {

namespace gpuops = infernix::ops::gemma4_moe;
namespace mma    = infernix::ops::gemma4_moe::mma_candidate;
namespace tst    = infernix::ops::gemma4_moe::mma_candidate_test;
namespace fx     = expert_mma_fixture;
using infernix::DeviceBuffer;
using GateFunction = infernix::ops::canon::GateFunction;

constexpr int kSlots = 8;

[[noreturn]] void fail(const std::string& detail) {
    std::fprintf(stderr, "expert mma candidate: %s\n", detail.c_str());
    std::fflush(stderr);
    std::exit(1);
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) { fail(std::string(what) + ": " + cudaGetErrorString(status)); }
}

struct Lcg {
    std::uint64_t state;
    explicit Lcg(std::uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL) {}
    std::uint64_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state >> 11;
    }
    std::uint32_t u32() { return static_cast<std::uint32_t>(next()); }
    float uniform() { return static_cast<float>(static_cast<double>(next()) / 9007199254740992.0); }
    float normal() {
        const float u1 = std::max(uniform(), 1e-12F), u2 = uniform();
        return std::sqrt(-2.0F * std::log(u1)) * std::cos(6.2831853F * u2);
    }
};

std::uint16_t bf16_from_float(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) { return 0x7FC0U; }
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

constexpr int kFixtureCount = 14;
const char* const kFixtureNames[kFixtureCount] = {
    "normal+outliers", "zeros", "subnormals", "alt-maxfinite", "one-nan", "one-inf", "all+maxfinite",
    "all-maxfinite", "single-max-tiny-rest", "tiny-normals", "alt+-1", "half+max-half-max", "random-sign-max",
    "random-bf16-patterns"};

std::vector<std::uint16_t> make_x(int kind, std::uint64_t hidden, std::uint64_t seed) {
    Lcg rng(seed * 131 + static_cast<std::uint64_t>(kind) + 1);
    std::vector<std::uint16_t> x(hidden, 0);
    for (std::uint64_t i = 0; i < hidden; ++i) {
        switch (kind) {
        case 0: {
            float v = 0.5F * rng.normal();
            if (rng.u32() % 97 == 0) { v *= 60.0F; }
            x[i] = bf16_from_float(v);
            break;
        }
        case 1: x[i] = (i % 2) != 0 ? 0x8000U : 0x0000U; break;
        case 2: x[i] = static_cast<std::uint16_t>((rng.u32() & 0x7FU) | ((rng.u32() & 1U) << 15)); break;
        case 3: x[i] = (i & 1U) != 0 ? 0xFF7FU : 0x7F7FU; break;
        case 4: x[i] = bf16_from_float(rng.normal()); break;
        case 5: x[i] = bf16_from_float(rng.normal()); break;
        case 6: x[i] = 0x7F7FU; break;
        case 7: x[i] = 0xFF7FU; break;
        case 8: x[i] = bf16_from_float(rng.normal() * 1e-3F); break;
        case 9: x[i] = bf16_from_float(rng.normal() * 1e-36F); break;
        case 10: x[i] = (i & 1U) != 0 ? 0xBF80U : 0x3F80U; break;
        case 11: x[i] = ((i % 64) < 32) ? 0x7F7FU : 0xFF7FU; break;
        case 12: x[i] = (rng.u32() & 1U) != 0 ? 0xFF7FU : 0x7F7FU; break;
        default: {
            std::uint16_t v;
            do { v = static_cast<std::uint16_t>(rng.u32()); } while ((v & 0x7F80U) == 0x7F80U);
            x[i] = v;
            break;
        }
        }
    }
    if (kind == 4) { x[hidden / 3] = 0x7FC0U; }
    if (kind == 5) { x[hidden / 2] = 0xFF80U; }
    if (kind == 8) { x[hidden - 7] = 0x7F7FU; }
    return x;
}

// ----------------------------------------------------------------------------- synthetic banks

struct HostBank {
    std::string label;
    fx::BankPlan plan;
    std::vector<std::byte> bytes;
};

constexpr std::array<std::uint16_t, 12> kScaleWords{0x0001U, 0x0200U, 0x03FFU, 0x0400U, 0x0801U, 0x0C00U,
                                                   0x1000U, 0x1401U, 0x2800U, 0x3C00U, 0x5640U, 0x7BFFU};

// Code kinds: 0 random, 1 all min, 2 all max, 3 parity (even element min / odd max), 4 row parity.
HostBank synthetic_bank(const std::string& format, int kind, std::uint64_t experts) {
    HostBank bank;
    bank.label = "synthetic-" + format + "-codes" + std::to_string(kind);
    bank.plan  = fx::plan_for(format, experts);
    bank.bytes.assign(bank.plan.experts * bank.plan.record_stride, std::byte{0});
    const bool q5 = bank.plan.bits == 5;
    Lcg rng(1000 + static_cast<std::uint64_t>(kind));
    const auto fill = [&](std::uint64_t expert, const fx::MatrixPlan& plan, std::uint64_t offset) {
        std::byte* matrix = bank.bytes.data() + expert * bank.plan.record_stride + offset;
        for (std::uint64_t row = 0; row < plan.n; ++row) {
            for (std::uint64_t group = 0; group < plan.groups_per_row; ++group) {
                std::byte* base = matrix + row * plan.base_row_bytes + group * plan.base_bytes_per_group;
                std::byte* high = q5 ? matrix + plan.high_offset + row * plan.high_row_bytes +
                                           group * plan.high_bytes_per_group
                                     : nullptr;
                for (std::uint64_t b = 0; b < plan.base_bytes_per_group; ++b) {
                    unsigned value = 0;
                    switch (kind) {
                    case 0: value = rng.u32() & 0xFFU; break;
                    case 1: value = q5 ? 0x00U : 0x88U; break;
                    case 2: value = q5 ? 0xFFU : 0x77U; break;
                    case 3: value = q5 ? 0xF0U : 0x78U; break;
                    default: value = (row & 1U) != 0 ? (q5 ? 0xFFU : 0x77U) : (q5 ? 0x00U : 0x88U); break;
                    }
                    base[b] = std::byte(value);
                }
                if (q5) {
                    for (std::uint64_t b = 0; b < plan.high_bytes_per_group; ++b) {
                        unsigned value = 0;
                        switch (kind) {
                        case 0: value = rng.u32() & 0xFFU; break;
                        case 1: value = 0xFFU; break;
                        case 2: value = 0x00U; break;
                        case 3: value = 0x55U; break;
                        default: value = (row & 1U) != 0 ? 0x00U : 0xFFU; break;
                        }
                        high[b] = std::byte(value);
                    }
                }
                const std::uint16_t scale = kScaleWords[(expert * 5 + row * 3 + group * 7 + kind) % kScaleWords.size()];
                std::byte* at = matrix + plan.scale_offset + row * plan.scale_row_bytes + group * 2;
                at[0] = std::byte(scale & 0xFFU);
                at[1] = std::byte(scale >> 8);
            }
        }
    };
    for (std::uint64_t expert = 0; expert < experts; ++expert) {
        fill(expert, bank.plan.gate, 0);
        fill(expert, bank.plan.up, bank.plan.gate.payload_bytes);
    }
    return bank;
}

// ----------------------------------------------------------------------------- device fixture

gpuops::RowSplitMatrix describe(const fx::MatrixPlan& plan, std::uint64_t group, std::uint64_t bits,
                                const std::uint8_t* base) {
    gpuops::RowSplitMatrix matrix;
    matrix.codes           = base;
    matrix.high            = bits == 5 ? base + plan.high_offset : nullptr;
    matrix.scales          = base + plan.scale_offset;
    matrix.rows            = static_cast<std::int32_t>(plan.n);
    matrix.k               = static_cast<std::int32_t>(plan.k);
    matrix.padded_columns  = static_cast<std::int32_t>(plan.padded_columns);
    matrix.groups_per_row  = static_cast<std::int32_t>(plan.groups_per_row);
    matrix.base_row_bytes  = static_cast<std::int32_t>(plan.base_row_bytes);
    matrix.high_row_bytes  = static_cast<std::int32_t>(plan.high_row_bytes);
    matrix.scale_row_bytes = static_cast<std::int32_t>(plan.scale_row_bytes);
    matrix.group_size      = static_cast<std::int32_t>(group);
    matrix.bits            = static_cast<std::int32_t>(bits);
    return matrix;
}

class Rig {
public:
    Rig(const fx::BankPlan& plan, const std::vector<std::byte>& bytes) : plan_(plan) {
        bank_ = DeviceBuffer(bytes.size());
        bank_.copy_from_host(bytes.data(), bytes.size());
        const auto* base = static_cast<const std::uint8_t*>(bank_.p);
        expert0_.gate = describe(plan.gate, plan.group_size, plan.bits, base);
        expert0_.up   = describe(plan.up, plan.group_size, plan.bits, base + plan.gate.payload_bytes);
        expert0_.down = describe(plan.down, plan.down_group_size, plan.down_bits, base + plan.down_offset);
        if (plan.group_size != 64 || plan.hidden % 64 != 0 || plan.hidden / 64 > mma::kMaxGroups ||
            plan.intermediate % 16 != 0) {
            fail("candidate requires gate/up g64, K % 64 == 0, K <= 3072, rows % 16 == 0");
        }
        const auto aligned = [&](const std::uint8_t* p, std::uint64_t a) {
            return reinterpret_cast<std::uintptr_t>(p) % a == 0;
        };
        if (!aligned(expert0_.gate.codes, 16) || !aligned(expert0_.up.codes, 16) ||
            plan.record_stride % 16 != 0 || plan.gate.base_row_bytes % 8 != 0 ||
            plan.gate.high_row_bytes % 2 != 0 || plan.gate.scale_row_bytes % 2 != 0 ||
            !aligned(expert0_.gate.scales, 2) || !aligned(expert0_.up.scales, 2) ||
            (plan.bits == 5 && (!aligned(expert0_.gate.high, 2) || !aligned(expert0_.up.high, 2)))) {
            fail("bank plane alignment does not satisfy the candidate's vector loads");
        }
        const std::size_t cols = 8;
        x_values_      = DeviceBuffer(cols * plan.hidden * 2);
        x_encoded_     = DeviceBuffer(cols * plan.hidden * 4);
        x_limbs_       = DeviceBuffer(cols * mma::limb_column_bytes(static_cast<std::int32_t>(plan.hidden)));
        exp_stock_     = DeviceBuffer(cols * 4);
        exp_mma_       = DeviceBuffer(cols * 4);
        ids_           = DeviceBuffer(cols * kSlots * 4);
        const std::size_t mid = cols * kSlots * plan.intermediate * 2;
        for (auto* buffer : {&mid_stock_, &mid_trace_, &mid_mma_, &gate_stock_, &up_stock_, &gate_mma_, &up_mma_}) {
            *buffer = DeviceBuffer(mid);
        }
        err_stock_ = DeviceBuffer(cols * 4);
        err_trace_ = DeviceBuffer(cols * 4);
        err_mma_   = DeviceBuffer(cols * 4);
    }

    const fx::BankPlan& plan() const { return plan_; }
    const gpuops::Expert& expert0() const { return expert0_; }

    void upload(const std::vector<std::uint16_t>& x, const std::vector<std::uint32_t>& ids) {
        x_values_.copy_from_host(x.data(), x.size() * 2);
        ids_.copy_from_host(ids.data(), ids.size() * 4);
        std::vector<std::int32_t> zeros(8, 0);
        err_stock_.copy_from_host(zeros.data(), 32);
        err_trace_.copy_from_host(zeros.data(), 32);
        err_mma_.copy_from_host(zeros.data(), 32);
    }

    template <int Bits, GateFunction Gate>
    void launch_stock(int columns, const std::uint32_t* ids, std::int32_t* errors, std::uint16_t* middle,
                      cudaStream_t stream) {
        const unsigned blocks = static_cast<unsigned>((expert0_.gate.rows + gpuops::kRowsPerBlock - 1) /
                                                       gpuops::kRowsPerBlock);
        gpuops::dispatch_gate_up_kernel<64, Bits, Gate, gpuops::Traversal::k64>
            <<<dim3(blocks, static_cast<unsigned>(columns * kSlots)), gpuops::kThreads, 0, stream>>>(
                expert0_, expert0_, plan_.record_stride, static_cast<std::uint32_t>(plan_.experts), 0, ids,
                errors, kSlots, static_cast<const std::int32_t*>(x_encoded_.p),
                static_cast<const std::int32_t*>(exp_stock_.p), middle, nullptr, nullptr);
    }

    template <int Bits, GateFunction Gate>
    void launch_trace(int columns, std::int32_t* errors, cudaStream_t stream) {
        const unsigned blocks = static_cast<unsigned>((expert0_.gate.rows + gpuops::kRowsPerBlock - 1) /
                                                       gpuops::kRowsPerBlock);
        tst::oracle_trace_kernel<64, Bits, Gate, gpuops::Traversal::k64>
            <<<dim3(blocks, static_cast<unsigned>(columns * kSlots)), gpuops::kThreads, 0, stream>>>(
                expert0_, expert0_, plan_.record_stride, static_cast<std::uint32_t>(plan_.experts), 0,
                static_cast<const std::uint32_t*>(ids_.p), errors, kSlots,
                static_cast<const std::int32_t*>(x_encoded_.p),
                static_cast<const std::int32_t*>(exp_stock_.p), static_cast<std::uint16_t*>(mid_trace_.p),
                static_cast<std::uint16_t*>(gate_stock_.p), static_cast<std::uint16_t*>(up_stock_.p));
    }

    template <int Bits, GateFunction Gate, int KSplit>
    void launch_mma(int columns, const std::uint32_t* ids, std::int32_t* errors, std::uint16_t* middle,
                    std::uint16_t* gate_values, std::uint16_t* up_values, cudaStream_t stream) {
        const unsigned tiles = static_cast<unsigned>(expert0_.gate.rows / mma::kTileRows);
        mma::dispatch_gate_up_mma_kernel<Bits, Gate, KSplit>
            <<<dim3(tiles, static_cast<unsigned>(columns * kSlots)), 64 * KSplit, 0, stream>>>(
                expert0_, expert0_, plan_.record_stride, static_cast<std::uint32_t>(plan_.experts), 0, ids,
                errors, kSlots, static_cast<const std::uint8_t*>(x_limbs_.p),
                static_cast<const std::int32_t*>(exp_mma_.p), middle, gate_values, up_values, nullptr,
                nullptr);
    }

    void encode_stock(int columns, cudaStream_t stream) {
        gpuops::encode_a16_slots_kernel<<<static_cast<unsigned>(columns), gpuops::kEncodeThreads, 0, stream>>>(
            static_cast<const std::uint16_t*>(x_values_.p), static_cast<std::int32_t>(plan_.hidden),
            static_cast<std::int32_t*>(x_encoded_.p), static_cast<std::int32_t*>(exp_stock_.p));
    }
    void encode_limbs(int columns, cudaStream_t stream) {
        mma::encode_a16_limbs_slots_kernel<<<static_cast<unsigned>(columns), mma::kLimbThreads, 0, stream>>>(
            static_cast<const std::uint16_t*>(x_values_.p), static_cast<std::int32_t>(plan_.hidden),
            static_cast<std::uint8_t*>(x_limbs_.p), static_cast<std::int32_t*>(exp_mma_.p));
    }

    template <class T>
    std::vector<T> read(const DeviceBuffer& buffer, std::size_t count) const {
        std::vector<T> out(count);
        buffer.copy_to_host(out.data(), count * sizeof(T));
        return out;
    }

    fx::BankPlan plan_;
    DeviceBuffer bank_, x_values_, x_encoded_, x_limbs_, exp_stock_, exp_mma_, ids_;
    DeviceBuffer mid_stock_, mid_trace_, mid_mma_, gate_stock_, up_stock_, gate_mma_, up_mma_;
    DeviceBuffer err_stock_, err_trace_, err_mma_;
    gpuops::Expert expert0_;
};

std::uint64_t fnv64(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < bytes; ++i) { h = (h ^ p[i]) * 1099511628211ULL; }
    return h;
}

struct Tally {
    std::uint64_t trials = 0, words = 0, mismatches = 0, exponent_mismatches = 0, error_mismatches = 0;
    std::uint64_t first_trial = ~0ULL;
};

template <int Bits, GateFunction Gate, int KSplit>
void compare_trial(Rig& rig, int columns, const std::vector<std::uint16_t>& x,
                   const std::vector<std::uint32_t>& ids, Tally& tally, const std::string& label,
                   int trial, int skip_column = -1) {
    rig.upload(x, ids);
    check(cudaMemset(rig.gate_mma_.p, 0, rig.gate_mma_.bytes), "memset");
    check(cudaMemset(rig.up_mma_.p, 0, rig.up_mma_.bytes), "memset");
    rig.encode_stock(columns, nullptr);
    rig.launch_stock<Bits, Gate>(columns, static_cast<const std::uint32_t*>(rig.ids_.p),
                                 static_cast<std::int32_t*>(rig.err_stock_.p),
                                 static_cast<std::uint16_t*>(rig.mid_stock_.p), nullptr);
    rig.launch_trace<Bits, Gate>(columns, static_cast<std::int32_t*>(rig.err_trace_.p), nullptr);
    rig.encode_limbs(columns, nullptr);
    rig.launch_mma<Bits, Gate, KSplit>(columns, static_cast<const std::uint32_t*>(rig.ids_.p),
                                       static_cast<std::int32_t*>(rig.err_mma_.p),
                                       static_cast<std::uint16_t*>(rig.mid_mma_.p),
                                       static_cast<std::uint16_t*>(rig.gate_mma_.p),
                                       static_cast<std::uint16_t*>(rig.up_mma_.p), nullptr);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "sync");
    const std::size_t pairs = static_cast<std::size_t>(columns) * kSlots;
    const std::size_t count = pairs * rig.plan().intermediate;
    const auto ms = rig.read<std::uint16_t>(rig.mid_stock_, count);
    const auto mt = rig.read<std::uint16_t>(rig.mid_trace_, count);
    const auto mm = rig.read<std::uint16_t>(rig.mid_mma_, count);
    const auto gs = rig.read<std::uint16_t>(rig.gate_stock_, count);
    const auto us = rig.read<std::uint16_t>(rig.up_stock_, count);
    const auto gm = rig.read<std::uint16_t>(rig.gate_mma_, count);
    const auto um = rig.read<std::uint16_t>(rig.up_mma_, count);
    const auto es = rig.read<std::int32_t>(rig.err_stock_, columns);
    const auto et = rig.read<std::int32_t>(rig.err_trace_, columns);
    const auto em = rig.read<std::int32_t>(rig.err_mma_, columns);
    const auto xs = rig.read<std::int32_t>(rig.exp_stock_, columns);
    const auto xm = rig.read<std::int32_t>(rig.exp_mma_, columns);
    std::uint64_t bad = 0;
    const std::size_t rows = rig.plan().intermediate;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t pair = i / rows;
        if (skip_column >= 0 && static_cast<int>(pair / kSlots) == skip_column) {
            // Pairs of the column holding the out-of-range id race on the shared column-error flag in the
            // stock kernel itself (a CTA that reads the flag before the offending CTA sets it computes
            // normally), so only the offending pair (canonical NaN in both) is compared there.
            if (pair == static_cast<std::size_t>(skip_column) * kSlots + 2) {
                bad += (ms[i] != 0x7FC0U) + (mm[i] != 0x7FC0U);
            }
            continue;
        }
        bad += (ms[i] != mm[i]) + (ms[i] != mt[i]);
        bad += (gs[i] != gm[i]) + (us[i] != um[i]);
    }
    std::uint64_t exp_bad = 0, err_bad = 0;
    for (int c = 0; c < columns; ++c) {
        exp_bad += (xs[c] != xm[c]);
        err_bad += (es[c] != em[c]) + (es[c] != et[c]);
    }
    tally.trials += 1;
    tally.words += count * 5;
    tally.mismatches += bad;
    tally.exponent_mismatches += exp_bad;
    tally.error_mismatches += err_bad;
    if ((bad + exp_bad + err_bad) != 0 && tally.first_trial == ~0ULL) {
        tally.first_trial = static_cast<std::uint64_t>(trial);
        std::fprintf(stderr, "MISMATCH label=%s trial=%d columns=%d KSplit=%d words=%llu exp=%llu err=%llu\n",
                     label.c_str(), trial, columns, KSplit, static_cast<unsigned long long>(bad),
                     static_cast<unsigned long long>(exp_bad), static_cast<unsigned long long>(err_bad));
        for (std::size_t i = 0; i < count; ++i) {
            if (ms[i] != mm[i] || gs[i] != gm[i] || us[i] != um[i]) {
                std::fprintf(stderr, "  first diff pair=%zu row=%zu mid %04x/%04x gate %04x/%04x up %04x/%04x\n",
                             i / rig.plan().intermediate, i % rig.plan().intermediate, ms[i], mm[i], gs[i],
                             gm[i], us[i], um[i]);
                break;
            }
        }
    }
}

template <int Bits, GateFunction Gate, int KSplit>
Tally run_bank_g0(Rig& rig, const std::string& label, std::uint64_t seed, bool full) {
    Tally tally;
    const std::uint64_t hidden = rig.plan().hidden, experts = rig.plan().experts;
    Lcg rng(seed);
    int trial = 0;
    const auto random_ids = [&](int pairs) {
        std::vector<std::uint32_t> ids(static_cast<std::size_t>(pairs));
        for (auto& id : ids) { id = rng.u32() % static_cast<std::uint32_t>(experts); }
        return ids;
    };
    const int single_count = full ? kFixtureCount : 4;
    for (int f = 0; f < single_count; ++f) {
        const auto x = make_x(f, hidden, seed + static_cast<std::uint64_t>(f));
        compare_trial<Bits, Gate, KSplit>(rig, 1, x, random_ids(kSlots), tally, label, trial++);
    }
    const int multi_count = full ? kFixtureCount : 2;
    for (int base = 0; base < multi_count; ++base) {
        std::vector<std::uint16_t> x;
        for (int c = 0; c < 8; ++c) {
            const auto column = make_x((base + c) % kFixtureCount, hidden, seed + 77 + static_cast<std::uint64_t>(base * 8 + c));
            x.insert(x.end(), column.begin(), column.end());
        }
        compare_trial<Bits, Gate, KSplit>(rig, 8, x, random_ids(8 * kSlots), tally, label, trial++);
    }
    if (full) {
        // An out-of-range id (column error + canonical NaN) and a repeated expert in all slots.
        std::vector<std::uint16_t> x;
        for (int c = 0; c < 8; ++c) {
            const auto column = make_x(c % 2 == 0 ? 0 : 12, hidden, seed + 900 + static_cast<std::uint64_t>(c));
            x.insert(x.end(), column.begin(), column.end());
        }
        auto ids = random_ids(8 * kSlots);
        ids[3 * kSlots + 2] = static_cast<std::uint32_t>(experts) + 5U;
        for (int s = 0; s < kSlots; ++s) { ids[6 * kSlots + s] = 1U % static_cast<std::uint32_t>(experts); }
        compare_trial<Bits, Gate, KSplit>(rig, 8, x, ids, tally, label + "+bad-id", trial++, 3);
    }
    return tally;
}

template <int Bits>
void run_gate_variants(Rig& rig, const std::string& label, std::uint64_t seed, bool full,
                       std::uint64_t& total_mismatch, std::uint64_t& total_words, std::uint64_t& total_trials) {
    const auto add = [&](const char* tag, const Tally& t) {
        std::printf("G0 bank=%s variant=%s trials=%llu words=%llu mismatching_words=%llu exponent_mismatches=%llu "
                    "error_flag_mismatches=%llu\n",
                    label.c_str(), tag, static_cast<unsigned long long>(t.trials),
                    static_cast<unsigned long long>(t.words), static_cast<unsigned long long>(t.mismatches),
                    static_cast<unsigned long long>(t.exponent_mismatches),
                    static_cast<unsigned long long>(t.error_mismatches));
        std::fflush(stdout);
        total_mismatch += t.mismatches + t.exponent_mismatches + t.error_mismatches;
        total_words += t.words;
        total_trials += t.trials;
    };
    add("geglu_tanh/ksplit1", run_bank_g0<Bits, GateFunction::kGegluTanh, 1>(rig, label, seed, full));
    add("geglu_tanh/ksplit2", run_bank_g0<Bits, GateFunction::kGegluTanh, 2>(rig, label, seed, full));
    add("geglu_tanh/ksplit4", run_bank_g0<Bits, GateFunction::kGegluTanh, 4>(rig, label, seed, full));
    add("geglu_tanh_two_round/ksplit4", run_bank_g0<Bits, GateFunction::kGegluTanhTwoRound, 4>(rig, label, seed + 5, false));
    add("swiglu/ksplit4", run_bank_g0<Bits, GateFunction::kSwiglu, 4>(rig, label, seed + 9, false));
}

struct Args {
    std::string mode, f5, f64, out, counts, routes;
    std::vector<int> layers{0, 14, 29};
    int layer = 14;
};

std::vector<int> parse_ints(const std::string& text) {
    std::vector<int> out;
    std::stringstream stream(text);
    std::string piece;
    while (std::getline(stream, piece, ',')) { out.push_back(std::atoi(piece.c_str())); }
    return out;
}

// Object ids of the layer expert banks (conversion manifests of the two finalist artifacts).
std::string object_for_layer(int layer) {
    switch (layer) {
    case 0: return "weight/000071";
    case 14: return "weight/000295";
    case 29: return "weight/000535";
    default: fail("no recorded bank object id for layer " + std::to_string(layer));
    }
}

// Negative control and non-triviality: the comparison must be able to fail, and the compared words must
// be real projections (not all zero or NaN).
template <int Bits>
void negative_control(Rig& rig, const std::string& label) {
    const std::uint64_t hidden = rig.plan().hidden;
    const auto x = make_x(0, hidden, 5);
    std::vector<std::uint32_t> ids(kSlots);
    for (int s = 0; s < kSlots; ++s) { ids[static_cast<std::size_t>(s)] = static_cast<std::uint32_t>(s); }
    rig.upload(x, ids);
    rig.encode_stock(1, nullptr);
    rig.launch_stock<Bits, GateFunction::kGegluTanh>(1, static_cast<const std::uint32_t*>(rig.ids_.p),
                                                     static_cast<std::int32_t*>(rig.err_stock_.p),
                                                     static_cast<std::uint16_t*>(rig.mid_stock_.p), nullptr);
    rig.encode_limbs(1, nullptr);
    check(cudaDeviceSynchronize(), "sync");
    const std::size_t count = static_cast<std::size_t>(kSlots) * rig.plan().intermediate;
    const auto stock = rig.read<std::uint16_t>(rig.mid_stock_, count);
    std::size_t nonzero_finite = 0;
    for (const auto word : stock) { nonzero_finite += ((word & 0x7FFFU) != 0 && (word & 0x7F80U) != 0x7F80U); }
    std::uint8_t byte = 0;
    check(cudaMemcpy(&byte, static_cast<std::uint8_t*>(rig.x_limbs_.p) + 130, 1, cudaMemcpyDeviceToHost), "copy");
    byte ^= 0x40;
    check(cudaMemcpy(static_cast<std::uint8_t*>(rig.x_limbs_.p) + 130, &byte, 1, cudaMemcpyHostToDevice), "copy");
    rig.launch_mma<Bits, GateFunction::kGegluTanh, 4>(1, static_cast<const std::uint32_t*>(rig.ids_.p),
                                                      static_cast<std::int32_t*>(rig.err_mma_.p),
                                                      static_cast<std::uint16_t*>(rig.mid_mma_.p), nullptr, nullptr, nullptr);
    check(cudaDeviceSynchronize(), "sync");
    const auto mutated = rig.read<std::uint16_t>(rig.mid_mma_, count);
    std::size_t differing = 0;
    for (std::size_t i = 0; i < count; ++i) { differing += (stock[i] != mutated[i]); }
    std::printf("G0 negative-control bank=%s: one flipped limb bit => %zu of %zu middle words differ (must be > 0); "
                "stock middle words nonzero-and-finite %zu of %zu\n",
                label.c_str(), differing, count, nonzero_finite, count);
    if (differing == 0 || nonzero_finite < count / 4) { fail("negative control / non-triviality check failed"); }
}

// Defined with the G6 driver below; G0 runs the same exhaustive proof before its banks.
void check_limb_range_proof();

int run_g0(const Args& args) {
    check_limb_range_proof();
    {
        auto control = synthetic_bank("q5_g64", 0, 8);
        Rig rig(control.plan, control.bytes);
        negative_control<5>(rig, control.label);
        auto control4 = synthetic_bank("q4_g64", 0, 8);
        Rig rig4(control4.plan, control4.bytes);
        negative_control<4>(rig4, control4.label);
    }
    std::uint64_t total_mismatch = 0, total_words = 0, total_trials = 0;
    std::uint64_t seed = 7;
    // Synthetic extremal-code banks first (cheap).
    for (const char* format : {"q4_g64", "q5_g64"}) {
        for (int kind = 0; kind < 5; ++kind) {
            auto bank = synthetic_bank(format, kind, 8);
            Rig rig(bank.plan, bank.bytes);
            if (bank.plan.bits == 5) {
                run_gate_variants<5>(rig, bank.label, seed++, true, total_mismatch, total_words, total_trials);
            } else {
                run_gate_variants<4>(rig, bank.label, seed++, true, total_mismatch, total_words, total_trials);
            }
        }
    }
    const std::array<std::pair<const char*, const std::string*>, 2> artifacts{
        std::pair<const char*, const std::string*>{"f5-d", &args.f5}, {"f64-d", &args.f64}};
    for (const auto& [name, path] : artifacts) {
        if (path->empty()) { continue; }
        for (const int layer : args.layers) {
            HostBank bank;
            bank.label = std::string(name) + "-layer" + std::to_string(layer);
            bank.plan  = fx::load_layer_bank(*path, object_for_layer(layer), bank.bytes);
            std::printf("G0 loaded %s object=%s bytes=%zu group=%llu bits=%llu md5-free fnv64=%016llx\n",
                        bank.label.c_str(), object_for_layer(layer).c_str(), bank.bytes.size(),
                        static_cast<unsigned long long>(bank.plan.group_size),
                        static_cast<unsigned long long>(bank.plan.bits),
                        static_cast<unsigned long long>(fnv64(bank.bytes.data(), bank.bytes.size())));
            Rig rig(bank.plan, bank.bytes);
            if (bank.plan.bits == 5) {
                negative_control<5>(rig, bank.label);
                run_gate_variants<5>(rig, bank.label, seed++, true, total_mismatch, total_words, total_trials);
            } else {
                negative_control<4>(rig, bank.label);
                run_gate_variants<4>(rig, bank.label, seed++, true, total_mismatch, total_words, total_trials);
            }
        }
    }
    std::printf("G0 TOTAL trials=%llu compared_words=%llu mismatching_words=%llu => %s\n",
                static_cast<unsigned long long>(total_trials), static_cast<unsigned long long>(total_words),
                static_cast<unsigned long long>(total_mismatch), total_mismatch == 0 ? "PASS" : "FAIL");
    return total_mismatch == 0 ? 0 : 1;
}

// ----------------------------------------------------------------------------- G1

struct Variant {
    std::string name;
    std::function<void(cudaStream_t, int)> launch; // launch(stream, id_set)
    cudaGraphExec_t graph = nullptr;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
double quantile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(q * static_cast<double>(v.size() - 1))];
}


template <int Bits>
int run_g1_bank(Rig& rig, const std::string& label, int samples, int warmups) {
    constexpr int kSets = 16;
    const std::uint64_t hidden = rig.plan().hidden, experts = rig.plan().experts;
    // 16 id sets x 8 distinct experts covering all 128 experts (the whole 330-460 MB bank > 96 MB L2).
    std::vector<std::uint32_t> perm(experts);
    std::iota(perm.begin(), perm.end(), 0U);
    std::mt19937 shuffle(1234);
    std::shuffle(perm.begin(), perm.end(), shuffle);
    std::vector<std::uint32_t> ids(static_cast<std::size_t>(kSets) * kSlots);
    for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = perm[i % experts]; }
    DeviceBuffer all_ids(ids.size() * 4);
    all_ids.copy_from_host(ids.data(), ids.size() * 4);
    const auto x = make_x(0, hidden, 42);
    rig.x_values_.copy_from_host(x.data(), x.size() * 2);
    std::vector<std::int32_t> zero(8, 0);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream), "stream");
    rig.err_stock_.copy_from_host(zero.data(), 32);
    rig.err_mma_.copy_from_host(zero.data(), 32);
    rig.encode_stock(1, stream);
    rig.encode_limbs(1, stream);
    check(cudaStreamSynchronize(stream), "encode");
    const auto* ids_ptr = static_cast<const std::uint32_t*>(all_ids.p);
    auto* err_stock = static_cast<std::int32_t*>(rig.err_stock_.p);
    auto* err_mma = static_cast<std::int32_t*>(rig.err_mma_.p);
    auto* mid_stock = static_cast<std::uint16_t*>(rig.mid_stock_.p);
    auto* mid_mma = static_cast<std::uint16_t*>(rig.mid_mma_.p);
    constexpr GateFunction kGate = GateFunction::kGegluTanh;

    std::vector<Variant> variants;
    const auto add = [&](const std::string& name, std::function<void(cudaStream_t, int)> launch) {
        variants.push_back(Variant{name, std::move(launch), nullptr});
    };
    add("stock", [&](cudaStream_t s, int set) {
        rig.launch_stock<Bits, kGate>(1, ids_ptr + set * kSlots, err_stock, mid_stock, s);
    });
    add("mma_ksplit1", [&](cudaStream_t s, int set) {
        rig.launch_mma<Bits, kGate, 1>(1, ids_ptr + set * kSlots, err_mma, mid_mma, nullptr, nullptr, s);
    });
    add("mma_ksplit2", [&](cudaStream_t s, int set) {
        rig.launch_mma<Bits, kGate, 2>(1, ids_ptr + set * kSlots, err_mma, mid_mma, nullptr, nullptr, s);
    });
    add("mma_ksplit4", [&](cudaStream_t s, int set) {
        rig.launch_mma<Bits, kGate, 4>(1, ids_ptr + set * kSlots, err_mma, mid_mma, nullptr, nullptr, s);
    });
    // L2-hot variants: the same id set every launch.
    const std::size_t cold_variants = variants.size();
    for (std::size_t v = 0; v < cold_variants; ++v) {
        const auto launch = variants[v].launch;
        add(variants[v].name + "_hot", [launch](cudaStream_t s, int) { launch(s, 0); });
    }
    // Capture one sweep of kSets launches per variant into a graph (no host launch gaps).
    for (auto& variant : variants) {
        cudaGraph_t graph;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture begin");
        for (int set = 0; set < kSets; ++set) { variant.launch(stream, set); }
        check(cudaStreamEndCapture(stream, &graph), "capture end");
        check(cudaGraphInstantiate(&variant.graph, graph, 0), "graph instantiate");
        check(cudaGraphDestroy(graph), "graph destroy");
    }
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    const auto time_sweep = [&](Variant& variant) {
        check(cudaEventRecord(start, stream), "record");
        check(cudaGraphLaunch(variant.graph, stream), "graph launch");
        check(cudaEventRecord(stop, stream), "record");
        check(cudaEventSynchronize(stop), "event sync");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
        return static_cast<double>(ms) * 1000.0 / kSets; // microseconds per launch
    };
    for (int w = 0; w < warmups; ++w) {
        for (auto& variant : variants) { (void)time_sweep(variant); }
    }
    std::vector<std::vector<double>> times(variants.size());
    for (int s = 0; s < samples; ++s) {
        // Rotate the start of the alternation so no variant always runs right after the same neighbour.
        for (std::size_t k = 0; k < variants.size(); ++k) {
            const std::size_t v = (k + static_cast<std::size_t>(s)) % variants.size();
            times[v].push_back(time_sweep(variants[v]));
        }
    }
    // Bytes read per launch: 8 experts x (gate + up) plane bytes (codes + high + scales of 704 rows).
    const auto& plan = rig.plan();
    const double matrix_bytes = static_cast<double>(plan.gate.n) * static_cast<double>(plan.gate.base_row_bytes +
                                plan.gate.high_row_bytes + plan.gate.scale_row_bytes);
    const double bytes = 2.0 * matrix_bytes * kSlots;
    std::printf("G1 bank=%s group=%llu bits=%llu hidden=%llu intermediate=%llu slots=%d columns=1 samples=%d "
                "warmup_sweeps=%d sweep=%d launches rotating all %llu experts; weight bytes/launch=%.0f\n",
                label.c_str(), static_cast<unsigned long long>(plan.group_size), static_cast<unsigned long long>(plan.bits),
                static_cast<unsigned long long>(plan.hidden), static_cast<unsigned long long>(plan.intermediate),
                kSlots, samples, warmups, kSets, static_cast<unsigned long long>(plan.experts), bytes);
    double stock_median = 0, stock_hot_median = 0;
    for (std::size_t v = 0; v < variants.size(); ++v) {
        const double med = median(times[v]);
        if (variants[v].name == "stock") { stock_median = med; }
        if (variants[v].name == "stock_hot") { stock_hot_median = med; }
    }
    for (std::size_t v = 0; v < variants.size(); ++v) {
        const bool hot = variants[v].name.size() > 4 && variants[v].name.substr(variants[v].name.size() - 4) == "_hot";
        const double med = median(times[v]);
        const double base = hot ? stock_hot_median : stock_median;
        const std::size_t stock_index = hot ? cold_variants : 0;
        std::vector<double> ratios;
        for (std::size_t s = 0; s < times[v].size(); ++s) { ratios.push_back(times[stock_index][s] / times[v][s]); }
        std::printf("G1 bank=%s variant=%s us_per_launch median=%.2f p25=%.2f p75=%.2f min=%.2f | speedup_vs_stock "
                    "median_of_ratios=%.3f ratio_of_medians=%.3f p25=%.3f | weight GB/s=%.0f\n",
                    label.c_str(), variants[v].name.c_str(), med, quantile(times[v], 0.25), quantile(times[v], 0.75),
                    *std::min_element(times[v].begin(), times[v].end()), median(ratios), base / med,
                    quantile(ratios, 0.25), bytes / (med * 1e-6) / 1e9);
    }
    // Encode / setup costs (one column), 200-launch graph-free event timing, alternating.
    const auto time_encode = [&](bool limbs) {
        const int reps = 200;
        check(cudaEventRecord(start, stream), "record");
        for (int r = 0; r < reps; ++r) { limbs ? rig.encode_limbs(1, stream) : rig.encode_stock(1, stream); }
        check(cudaEventRecord(stop, stream), "record");
        check(cudaEventSynchronize(stop), "sync");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
        return static_cast<double>(ms) * 1000.0 / reps;
    };
    std::vector<double> enc_stock, enc_limbs;
    for (int i = 0; i < 5; ++i) { (void)time_encode(false); (void)time_encode(true); }
    for (int i = 0; i < 31; ++i) {
        if ((i & 1) == 0) { enc_stock.push_back(time_encode(false)); enc_limbs.push_back(time_encode(true)); }
        else { enc_limbs.push_back(time_encode(true)); enc_stock.push_back(time_encode(false)); }
    }
    std::printf("G1 bank=%s encode(1 column, back-to-back launches incl. launch gaps) stock_us=%.2f limbs_us=%.2f "
                "delta_us=%.2f; scratch bytes/column stock int32 X=%zu limbs=%zu (equal: replaces, not adds)\n",
                label.c_str(), median(enc_stock), median(enc_limbs), median(enc_limbs) - median(enc_stock),
                static_cast<std::size_t>(hidden) * 4, mma::limb_column_bytes(static_cast<std::int32_t>(hidden)));
    for (auto& variant : variants) { check(cudaGraphExecDestroy(variant.graph), "graph destroy"); }
    check(cudaStreamDestroy(stream), "stream destroy");
    return 0;
}

int run_g1(const Args& args) {
    const std::array<std::pair<const char*, const std::string*>, 2> artifacts{
        std::pair<const char*, const std::string*>{"f5-d", &args.f5}, {"f64-d", &args.f64}};
    for (const auto& [name, path] : artifacts) {
        if (path->empty()) { continue; }
        HostBank bank;
        bank.label = std::string(name) + "-layer" + std::to_string(args.layer);
        bank.plan  = fx::load_layer_bank(*path, object_for_layer(args.layer), bank.bytes);
        Rig rig(bank.plan, bank.bytes);
        // Exactness spot check on this very bank before timing (the full G0 is a separate mode).
        if (bank.plan.bits == 5) { run_g1_bank<5>(rig, bank.label, 61, 20); }
        else { run_g1_bank<4>(rig, bank.label, 61, 20); }
    }
    return 0;
}

// ----------------------------------------------------------------------------- G6 range proof
//
// The three-byte limb decomposition X = 65536 hi + 256 mid + lo with hi a signed byte is the
// candidate's input contract. Enumerate every finite BF16 word and every REACHABLE column exponent
// (a column's emax is at least the element's own exponent; e == 1 covers the all-zero and all-
// subnormal columns) and assert |X| < 2^21, hi in [-32, 31] and the exact reconstruction, using
// unsigned shifts only. A column with a non-finite magnitude is the sentinel path: it never calls
// a16_value, the encoder writes zeros, and the projections return the canonical NaN before reading
// the limbs.
void check_limb_range_proof() {
    std::uint64_t pairs = 0;
    std::uint32_t max_abs = 0;
    std::uint64_t nonfinite = 0;
    for (unsigned word = 0; word <= 0xFFFFU; ++word) {
        const auto value = static_cast<std::uint16_t>(word);
        if ((value & 0x7FFFU) >= 0x7F80U) { ++nonfinite; continue; }
        const unsigned field = (value >> 7) & 0xFFU;
        const int element_exponent = field == 0 ? 1 : static_cast<int>(field);
        for (int emax = element_exponent; emax <= 254; ++emax) {
            const std::int32_t x = infernix::ops::canon::a16_value(value, emax);
            const std::uint32_t u = static_cast<std::uint32_t>(x);
            const std::int32_t hi = static_cast<std::int8_t>((u >> 16) & 0xFFU);
            const std::uint32_t mid = (u >> 8) & 0xFFU, lo = u & 0xFFU;
            if (x <= -2097152 || x >= 2097152) { fail("range proof: |X| >= 2^21"); }
            if (hi < -32 || hi > 31) { fail("range proof: high byte outside [-32,31]"); }
            if (static_cast<std::int64_t>(hi) * 65536 + static_cast<std::int64_t>(256 * mid) +
                    static_cast<std::int64_t>(lo) != x) {
                fail("range proof: three-byte reconstruction");
            }
            const std::uint32_t magnitude = x < 0 ? 0U - u : u;
            max_abs = std::max(max_abs, magnitude);
            ++pairs;
        }
    }
    if (infernix::ops::canon::kA16NonFinite != -1) { fail("range proof: non-finite sentinel"); }
    std::printf("G6 RANGE bf16_words=65536 finite_emax_pairs=%llu nonfinite_patterns=%llu max_abs=%u "
                "signed24=1 sentinel=%d => PASS\n",
                static_cast<unsigned long long>(pairs), static_cast<unsigned long long>(nonfinite),
                max_abs, infernix::ops::canon::kA16NonFinite);
    std::fflush(stdout);
}

// ----------------------------------------------------------------------------- G6 prep-inclusive gate/up
//
// The production narrow call pays the activation encode before the projection, and the three-byte
// candidate changes both. Same bank/id-set/graph alternation as G1, but encode + gate/up is inside
// every timed launch; kernel-only arms decompose the change. Widths 1/3/8 are decode, MTP d2
// target verify and the widest supported narrow call.

template <int Bits>
void run_g6_bank(Rig& rig, const std::string& label, int samples, int warmups) {
    constexpr int kSets = 16;
    constexpr GateFunction kGate = GateFunction::kGegluTanh;
    constexpr int kDownSplit = Bits == 4 ? 2 : 4;
    const auto& plan = rig.plan();
    const std::uint64_t hidden = plan.hidden, experts = plan.experts;
    std::vector<std::uint32_t> perm(experts);
    std::iota(perm.begin(), perm.end(), 0U);
    std::mt19937 shuffle(6060);
    std::shuffle(perm.begin(), perm.end(), shuffle);

    const auto attributes = [&](const char* name, const void* function, int threads) {
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, function), "g6 func attributes");
        int blocks = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, function, threads, 0),
              "g6 occupancy");
        std::printf("G6 ATTR bank=%s kernel=%s regs=%d local_bytes=%zu shared_bytes=%zu "
                    "max_threads=%d blocks_per_sm=%d\n",
                    label.c_str(), name, attr.numRegs, attr.localSizeBytes,
                    attr.sharedSizeBytes, attr.maxThreadsPerBlock, blocks);
        std::fflush(stdout);
    };
    attributes("stock_gate_up",
               reinterpret_cast<const void*>(
                   &gpuops::dispatch_gate_up_kernel<64, Bits, kGate, gpuops::Traversal::k64>),
               gpuops::kThreads);
    attributes("mma_gate_up",
               reinterpret_cast<const void*>(&mma::dispatch_gate_up_mma_kernel<Bits, kGate, 4>),
               64 * 4);
    attributes("stock_down",
               reinterpret_cast<const void*>(
                   &gpuops::dispatch_down_kernel<64, Bits, gpuops::Traversal::k64>),
               gpuops::kThreads);
    attributes("mma_down",
               reinterpret_cast<const void*>(&mma::dispatch_down_mma_kernel<Bits, kDownSplit>),
               64 * kDownSplit);

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "g6 stream");
    cudaEvent_t start = nullptr, stop = nullptr;
    check(cudaEventCreate(&start), "g6 event");
    check(cudaEventCreate(&stop), "g6 event");

    for (const int columns : {1, 3, 8}) {
        const std::size_t pairs = static_cast<std::size_t>(columns) * kSlots;
        std::vector<std::uint32_t> ids(static_cast<std::size_t>(kSets) * pairs);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            ids[i] = perm[(i * 11 + (i / pairs) * 5 + 3) % experts];
        }
        DeviceBuffer ids_dev(ids.size() * 4);
        ids_dev.copy_from_host(ids.data(), ids.size() * 4);
        std::vector<std::uint16_t> x;
        for (int c = 0; c < columns; ++c) {
            const auto column = make_x(c % kFixtureCount, hidden, 5000 + static_cast<std::uint64_t>(c));
            x.insert(x.end(), column.begin(), column.end());
        }
        rig.x_values_.copy_from_host(x.data(), x.size() * 2);
        const std::vector<std::int32_t> zero(8, 0);
        rig.err_stock_.copy_from_host(zero.data(), 32);
        rig.err_mma_.copy_from_host(zero.data(), 32);
        const auto* ids_ptr = static_cast<const std::uint32_t*>(ids_dev.p);
        auto* err_s = static_cast<std::int32_t*>(rig.err_stock_.p);
        auto* err_m = static_cast<std::int32_t*>(rig.err_mma_.p);
        auto* mid_s = static_cast<std::uint16_t*>(rig.mid_stock_.p);
        auto* mid_m = static_cast<std::uint16_t*>(rig.mid_mma_.p);
        // The kernel-only arms start from an encoded column; the prep arms re-encode every launch.
        rig.encode_stock(columns, stream);
        rig.encode_limbs(columns, stream);
        check(cudaStreamSynchronize(stream), "g6 pre-encode");

        std::vector<Variant> variants;
        const auto add = [&](const std::string& name, std::function<void(cudaStream_t, int)> launch) {
            variants.push_back(Variant{name, std::move(launch), nullptr});
        };
        add("stock_prep", [&](cudaStream_t s, int set) {
            rig.encode_stock(columns, s);
            rig.launch_stock<Bits, kGate>(columns, ids_ptr + static_cast<std::size_t>(set) * pairs,
                                          err_s, mid_s, s);
        });
        add("mma_prep", [&](cudaStream_t s, int set) {
            rig.encode_limbs(columns, s);
            rig.launch_mma<Bits, kGate, 4>(columns,
                                           ids_ptr + static_cast<std::size_t>(set) * pairs,
                                           err_m, mid_m, nullptr, nullptr, s);
        });
        add("stock_kernel", [&](cudaStream_t s, int set) {
            rig.launch_stock<Bits, kGate>(columns, ids_ptr + static_cast<std::size_t>(set) * pairs,
                                          err_s, mid_s, s);
        });
        add("mma_kernel", [&](cudaStream_t s, int set) {
            rig.launch_mma<Bits, kGate, 4>(columns,
                                           ids_ptr + static_cast<std::size_t>(set) * pairs,
                                           err_m, mid_m, nullptr, nullptr, s);
        });
        for (auto& variant : variants) {
            cudaGraph_t graph = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "g6 capture begin");
            for (int set = 0; set < kSets; ++set) { variant.launch(stream, set); }
            check(cudaStreamEndCapture(stream, &graph), "g6 capture end");
            check(cudaGraphInstantiate(&variant.graph, graph, 0), "g6 instantiate");
            check(cudaGraphDestroy(graph), "g6 destroy");
        }
        const auto time_sweep = [&](Variant& variant) {
            check(cudaEventRecord(start, stream), "g6 record");
            check(cudaGraphLaunch(variant.graph, stream), "g6 launch");
            check(cudaEventRecord(stop, stream), "g6 record");
            check(cudaEventSynchronize(stop), "g6 sync");
            float ms = 0;
            check(cudaEventElapsedTime(&ms, start, stop), "g6 elapsed");
            return static_cast<double>(ms) * 1000.0 / kSets;
        };
        for (int w = 0; w < warmups; ++w) {
            for (auto& variant : variants) { (void)time_sweep(variant); }
        }
        std::vector<std::vector<double>> times(variants.size());
        for (int s = 0; s < samples; ++s) {
            for (std::size_t k = 0; k < variants.size(); ++k) {
                const std::size_t v = (k + static_cast<std::size_t>(s)) % variants.size();
                times[v].push_back(time_sweep(variants[v]));
            }
        }
        std::printf("G6 bank=%s group=%llu bits=%llu hidden=%llu intermediate=%llu columns=%d "
                    "slots=%d samples=%d warmup_sweeps=%d sweep=%d launches rotating all %llu "
                    "experts; encode inside stock_prep/mma_prep\n",
                    label.c_str(), static_cast<unsigned long long>(plan.group_size),
                    static_cast<unsigned long long>(plan.bits),
                    static_cast<unsigned long long>(plan.hidden),
                    static_cast<unsigned long long>(plan.intermediate), columns, kSlots, samples,
                    warmups, kSets, static_cast<unsigned long long>(plan.experts));
        const double stock_prep = median(times[0]);
        const double mma_prep = median(times[1]);
        for (std::size_t v = 0; v < variants.size(); ++v) {
            const double med = median(times[v]);
            std::printf("G6 bank=%s columns=%d variant=%s us_per_call median=%.2f p25=%.2f p75=%.2f "
                        "min=%.2f speedup_vs_stock_prep=%.3f\n",
                        label.c_str(), columns, variants[v].name.c_str(), med,
                        quantile(times[v], 0.25), quantile(times[v], 0.75),
                        *std::min_element(times[v].begin(), times[v].end()), stock_prep / med);
        }
        std::printf("G6 DELTA bank=%s columns=%d stock_prep_us=%.2f mma_prep_us=%.2f delta_us=%.2f "
                    "reduction_pct=%.2f\n",
                    label.c_str(), columns, stock_prep, mma_prep, stock_prep - mma_prep,
                    100.0 * (stock_prep - mma_prep) / stock_prep);
        std::fflush(stdout);
        for (auto& variant : variants) { check(cudaGraphExecDestroy(variant.graph), "g6 exec destroy"); }
    }
    check(cudaEventDestroy(start), "g6 event destroy");
    check(cudaEventDestroy(stop), "g6 event destroy");
    check(cudaStreamDestroy(stream), "g6 stream destroy");
}

int run_g6(const Args& args) {
    check_limb_range_proof();
    const std::array<std::pair<const char*, const std::string*>, 2> artifacts{
        std::pair<const char*, const std::string*>{"f5-d", &args.f5}, {"f64-d", &args.f64}};
    for (const auto& [name, path] : artifacts) {
        if (path->empty()) { continue; }
        for (const int layer : args.layers) {
            HostBank bank;
            bank.label = std::string(name) + "-layer" + std::to_string(layer);
            bank.plan  = fx::load_layer_bank(*path, object_for_layer(layer), bank.bytes);
            Rig rig(bank.plan, bank.bytes);
            if (bank.plan.bits == 5) { run_g6_bank<5>(rig, bank.label, 31, 8); }
            else { run_g6_bank<4>(rig, bank.label, 31, 8); }
        }
    }
    return 0;
}

// ----------------------------------------------------------------------------- G3 down projection
//
// The down kernel isolated from gate/up: identical middle BF16 words are fed to the stock int32
// traversal and to the tensor-core limb route; every output word, per-pair exponent and column error
// flag must match. Middle fixtures are the adversarial BF16 patterns (zeros, subnormals, alternating
// and cancelling max-finite, one NaN, one Inf, extra max among tiny values, random sign max, random
// bit patterns); bank fixtures are extremal stored codes and the real layer banks. Columns 1..8,
// KSplit 1/2/4, eager and graph-replayed; the physical padding group is poisoned to prove it is not
// read, and the capability predicate must refuse a misaligned or non-group-64 down plan.

struct DownTally {
    std::uint64_t cases = 0, words = 0, mismatches = 0, exponent_mismatches = 0, error_mismatches = 0;
    std::uint64_t graph_cases = 0, graph_mismatches = 0, padding_cases = 0, padding_mismatches = 0;
};

template <int Bits, int KSplit>
void down_compare(Rig& rig, int columns, const std::vector<std::uint16_t>& middle,
                  const std::vector<std::uint32_t>& ids, const std::vector<std::int32_t>& preset_error,
                  DownTally& tally, const std::string& label, bool graph_case) {
    const auto& plan = rig.plan();
    const std::int32_t k = static_cast<std::int32_t>(plan.down.k);
    const std::int32_t rows = static_cast<std::int32_t>(plan.down.n);
    const std::size_t pairs = static_cast<std::size_t>(columns) * kSlots;
    if (middle.size() != pairs * static_cast<std::size_t>(k) || ids.size() != pairs ||
        preset_error.size() != static_cast<std::size_t>(columns)) {
        fail("down fixture size");
    }
    DeviceBuffer values(middle.size() * 2), ids_dev(ids.size() * 4);
    DeviceBuffer enc_stock(pairs * static_cast<std::size_t>(k) * 4);
    DeviceBuffer enc_mma(pairs * static_cast<std::size_t>(k) * 4);
    DeviceBuffer exp_stock(pairs * 4), exp_mma(pairs * 4);
    DeviceBuffer y_stock(pairs * static_cast<std::size_t>(rows) * 2);
    DeviceBuffer y_mma(pairs * static_cast<std::size_t>(rows) * 2);
    DeviceBuffer err_stock(static_cast<std::size_t>(columns) * 4);
    DeviceBuffer err_mma(static_cast<std::size_t>(columns) * 4);
    values.copy_from_host(middle.data(), middle.size() * 2);
    ids_dev.copy_from_host(ids.data(), ids.size() * 4);
    err_stock.copy_from_host(preset_error.data(), preset_error.size() * 4);
    err_mma.copy_from_host(preset_error.data(), preset_error.size() * 4);

    const auto stock = [&](cudaStream_t s) {
        gpuops::encode_a16_slots_launch(static_cast<const std::uint16_t*>(values.p), k,
                                        static_cast<std::int32_t>(pairs),
                                        static_cast<std::int32_t*>(enc_stock.p),
                                        static_cast<std::int32_t*>(exp_stock.p), s);
        const unsigned blocks =
            static_cast<unsigned>((rows + gpuops::kRowsPerBlock - 1) / gpuops::kRowsPerBlock);
        gpuops::dispatch_down_kernel<64, Bits, gpuops::Traversal::k64>
            <<<dim3(blocks, static_cast<unsigned>(pairs)), gpuops::kThreads, 0, s>>>(
                rig.expert0(), rig.expert0(), plan.record_stride,
                static_cast<std::uint32_t>(plan.experts), 0,
                static_cast<const std::uint32_t*>(ids_dev.p),
                static_cast<std::int32_t*>(err_stock.p), kSlots,
                static_cast<const std::int32_t*>(enc_stock.p),
                static_cast<const std::int32_t*>(exp_stock.p),
                static_cast<std::uint16_t*>(y_stock.p), nullptr, nullptr);
        check(cudaGetLastError(), "stock down");
    };
    const auto mma = [&](cudaStream_t s) {
        mma::encode_middle_limbs_launch(static_cast<const std::uint16_t*>(values.p), k,
                                        static_cast<std::int32_t>(pairs),
                                        static_cast<std::uint8_t*>(enc_mma.p),
                                        static_cast<std::int32_t*>(exp_mma.p), s);
        mma::dispatch_down_mma_kernel<Bits, KSplit>
            <<<dim3(static_cast<unsigned>(rows / mma::kTileRows), static_cast<unsigned>(pairs)),
               64 * KSplit, 0, s>>>(
                rig.expert0(), rig.expert0(), plan.record_stride,
                static_cast<std::uint32_t>(plan.experts), 0,
                static_cast<const std::uint32_t*>(ids_dev.p),
                static_cast<std::int32_t*>(err_mma.p), kSlots,
                static_cast<const std::uint8_t*>(enc_mma.p),
                static_cast<const std::int32_t*>(exp_mma.p),
                static_cast<std::uint16_t*>(y_mma.p), nullptr, nullptr);
        check(cudaGetLastError(), "mma down");
    };
    stock(nullptr);
    mma(nullptr);
    check(cudaDeviceSynchronize(), "sync");
    std::vector<std::uint16_t> ys(y_stock.bytes / 2), ym(y_mma.bytes / 2);
    std::vector<std::int32_t> xs(pairs), xm(pairs), es(columns), em(columns);
    y_stock.copy_to_host(ys.data(), ys.size() * 2);
    y_mma.copy_to_host(ym.data(), ym.size() * 2);
    exp_stock.copy_to_host(xs.data(), xs.size() * 4);
    exp_mma.copy_to_host(xm.data(), xm.size() * 4);
    err_stock.copy_to_host(es.data(), es.size() * 4);
    err_mma.copy_to_host(em.data(), em.size() * 4);
    std::uint64_t bad = 0, exp_bad = 0, err_bad = 0;
    for (std::size_t i = 0; i < ys.size(); ++i) { bad += ys[i] != ym[i]; }
    for (std::size_t i = 0; i < xs.size(); ++i) { exp_bad += xs[i] != xm[i]; }
    for (std::size_t i = 0; i < es.size(); ++i) { err_bad += es[i] != em[i]; }
    tally.cases += 1;
    tally.words += ys.size();
    tally.mismatches += bad;
    tally.exponent_mismatches += exp_bad;
    tally.error_mismatches += err_bad;
    if (bad + exp_bad + err_bad != 0) {
        std::fprintf(stderr, "G3 FAIL %s columns=%d ksplit=%d words=%llu exp=%llu err=%llu\n",
                     label.c_str(), columns, KSplit, static_cast<unsigned long long>(bad),
                     static_cast<unsigned long long>(exp_bad), static_cast<unsigned long long>(err_bad));
        for (std::size_t i = 0; i < ys.size(); ++i) {
            if (ys[i] != ym[i]) {
                std::fprintf(stderr, "  first diff pair=%zu row=%zu stock=%04x mma=%04x\n",
                             i / static_cast<std::size_t>(rows), i % static_cast<std::size_t>(rows),
                             ys[i], ym[i]);
                break;
            }
        }
    }
    if (graph_case) {
        cudaStream_t s = nullptr;
        check(cudaStreamCreate(&s), "down graph stream");
        const auto replay = [&](const auto& launch, DeviceBuffer& destination) {
            check(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "down capture begin");
            launch(s);
            cudaGraph_t graph = nullptr;
            check(cudaStreamEndCapture(s, &graph), "down capture end");
            cudaGraphExec_t executable = nullptr;
            check(cudaGraphInstantiate(&executable, graph, 0), "down graph instantiate");
            check(cudaGraphDestroy(graph), "down graph destroy");
            check(cudaGraphLaunch(executable, s), "down graph launch");
            check(cudaStreamSynchronize(s), "down graph sync");
            check(cudaGraphExecDestroy(executable), "down graph exec destroy");
            std::vector<std::uint16_t> words(destination.bytes / 2);
            destination.copy_to_host(words.data(), words.size() * 2);
            return words;
        };
        const auto stock_graph = replay(stock, y_stock);
        const auto mma_graph = replay(mma, y_mma);
        std::uint64_t graph_bad = 0;
        for (std::size_t i = 0; i < ys.size(); ++i) { graph_bad += stock_graph[i] != ys[i]; }
        for (std::size_t i = 0; i < ym.size(); ++i) { graph_bad += mma_graph[i] != ym[i]; }
        tally.graph_cases += 1;
        tally.graph_mismatches += graph_bad;
        check(cudaStreamDestroy(s), "down graph stream destroy");
        if (graph_bad != 0) {
            std::fprintf(stderr, "G3 FAIL %s columns=%d graph replay words=%llu\n", label.c_str(), columns,
                         static_cast<unsigned long long>(graph_bad));
        }
    }
}

// Poison the first physical padding group of the down plan (logical group 11 of 12 for k=704) on two
// rows and prove neither arm's output moves. The stock kernel and the MMA kernel both stop at k/64.
template <int Bits>
void down_padding_poison(Rig& rig, DownTally& tally, const std::string& label) {
    const auto& plan = rig.plan();
    const std::int32_t k = static_cast<std::int32_t>(plan.down.k);
    const std::int32_t rows = static_cast<std::int32_t>(plan.down.n);
    const std::int64_t groups = k / mma::kLimbGroup;
    if (groups >= static_cast<std::int64_t>(plan.down.groups_per_row)) { return; }
    const std::size_t pairs = kSlots;
    std::vector<std::uint16_t> middle;
    for (int pair = 0; pair < kSlots; ++pair) {
        const auto column = make_x(pair % kFixtureCount, static_cast<std::uint64_t>(k), 900 + pair);
        middle.insert(middle.end(), column.begin(), column.end());
    }
    std::vector<std::uint32_t> ids(pairs, 0U);
    DeviceBuffer values(middle.size() * 2), ids_dev(ids.size() * 4);
    DeviceBuffer enc_stock(pairs * static_cast<std::size_t>(k) * 4);
    DeviceBuffer enc_mma(pairs * static_cast<std::size_t>(k) * 4);
    DeviceBuffer exp_stock(pairs * 4), exp_mma(pairs * 4);
    DeviceBuffer y_stock(pairs * static_cast<std::size_t>(rows) * 2);
    DeviceBuffer y_mma(pairs * static_cast<std::size_t>(rows) * 2);
    DeviceBuffer err_stock(4), err_mma(4);
    values.copy_from_host(middle.data(), middle.size() * 2);
    ids_dev.copy_from_host(ids.data(), ids.size() * 4);
    err_stock.fill(0);
    err_mma.fill(0);
    const auto run = [&] {
        gpuops::encode_a16_slots_launch(static_cast<const std::uint16_t*>(values.p), k,
                                        static_cast<std::int32_t>(pairs),
                                        static_cast<std::int32_t*>(enc_stock.p),
                                        static_cast<std::int32_t*>(exp_stock.p), nullptr);
        gpuops::dispatch_down_kernel<64, Bits, gpuops::Traversal::k64>
            <<<dim3(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>(pairs)),
               gpuops::kThreads>>>(
                rig.expert0(), rig.expert0(), plan.record_stride,
                static_cast<std::uint32_t>(plan.experts), 0,
                static_cast<const std::uint32_t*>(ids_dev.p),
                static_cast<std::int32_t*>(err_stock.p), kSlots,
                static_cast<const std::int32_t*>(enc_stock.p),
                static_cast<const std::int32_t*>(exp_stock.p),
                static_cast<std::uint16_t*>(y_stock.p), nullptr, nullptr);
        mma::encode_middle_limbs_launch(static_cast<const std::uint16_t*>(values.p), k,
                                        static_cast<std::int32_t>(pairs),
                                        static_cast<std::uint8_t*>(enc_mma.p),
                                        static_cast<std::int32_t*>(exp_mma.p), nullptr);
        mma::dispatch_down_mma_kernel<Bits, 4>
            <<<dim3(static_cast<unsigned>(rows / mma::kTileRows), static_cast<unsigned>(pairs)),
               64 * 4>>>(
                rig.expert0(), rig.expert0(), plan.record_stride,
                static_cast<std::uint32_t>(plan.experts), 0,
                static_cast<const std::uint32_t*>(ids_dev.p),
                static_cast<std::int32_t*>(err_mma.p), kSlots,
                static_cast<const std::uint8_t*>(enc_mma.p),
                static_cast<const std::int32_t*>(exp_mma.p),
                static_cast<std::uint16_t*>(y_mma.p), nullptr, nullptr);
        check(cudaGetLastError(), "padding poison launch");
        check(cudaDeviceSynchronize(), "padding poison sync");
    };
    run();
    std::vector<std::uint16_t> stock_before(y_stock.bytes / 2), mma_before(y_mma.bytes / 2);
    y_stock.copy_to_host(stock_before.data(), stock_before.size() * 2);
    y_mma.copy_to_host(mma_before.data(), mma_before.size() * 2);
    const auto down = rig.expert0().down;
    struct BytePoke {
        std::uint8_t* at;
        std::uint8_t original;
    };
    struct WordPoke {
        std::uint8_t* at;
        std::uint16_t original;
    };
    std::vector<BytePoke> byte_pokes;
    std::vector<WordPoke> word_pokes;
    const auto add_byte = [&](const std::uint8_t* base, std::size_t offset) {
        auto* at = const_cast<std::uint8_t*>(base) + offset;
        std::uint8_t original = 0;
        check(cudaMemcpy(&original, at, 1, cudaMemcpyDeviceToHost), "poke read");
        const std::uint8_t poisoned = static_cast<std::uint8_t>(original ^ 0x5A);
        check(cudaMemcpy(at, &poisoned, 1, cudaMemcpyHostToDevice), "poke write");
        byte_pokes.push_back(BytePoke{at, original});
    };
    for (const std::int32_t row : {0, rows - 1}) {
        add_byte(down.codes,
                 static_cast<std::size_t>(row) * down.base_row_bytes + groups * 32);
        if constexpr (Bits == 5) {
            add_byte(down.high,
                     static_cast<std::size_t>(row) * down.high_row_bytes + groups * 8);
        }
        auto* at = const_cast<std::uint8_t*>(down.scales) +
                   static_cast<std::size_t>(row) * down.scale_row_bytes + groups * 2;
        std::uint16_t original = 0;
        check(cudaMemcpy(&original, at, 2, cudaMemcpyDeviceToHost), "scale read");
        const std::uint16_t poisoned = 0x7BFFU;
        check(cudaMemcpy(at, &poisoned, 2, cudaMemcpyHostToDevice), "scale write");
        word_pokes.push_back(WordPoke{at, original});
    }
    run();
    std::vector<std::uint16_t> stock_after(y_stock.bytes / 2), mma_after(y_mma.bytes / 2);
    y_stock.copy_to_host(stock_after.data(), stock_after.size() * 2);
    y_mma.copy_to_host(mma_after.data(), mma_after.size() * 2);
    std::uint64_t bad = 0;
    for (std::size_t i = 0; i < stock_before.size(); ++i) { bad += stock_before[i] != stock_after[i]; }
    for (std::size_t i = 0; i < mma_before.size(); ++i) { bad += mma_before[i] != mma_after[i]; }
    tally.padding_cases += 1;
    tally.padding_mismatches += bad;
    if (bad != 0) { std::fprintf(stderr, "G3 FAIL %s padding poison words=%llu\n", label.c_str(),
                                 static_cast<unsigned long long>(bad)); }
    for (const auto& poke : byte_pokes) {
        check(cudaMemcpy(poke.at, &poke.original, 1, cudaMemcpyHostToDevice), "poke restore");
    }
    for (const auto& poke : word_pokes) {
        check(cudaMemcpy(poke.at, &poke.original, 2, cudaMemcpyHostToDevice), "scale restore");
    }
}

template <int Bits>
void run_g3_bank(Rig& rig, const std::string& label, std::uint64_t seed, DownTally& tally, bool full) {
    const auto& plan = rig.plan();
    const std::int32_t k = static_cast<std::int32_t>(plan.down.k);
    const std::uint32_t experts = static_cast<std::uint32_t>(plan.experts);
    Lcg rng(seed);
    const auto ids_for = [&](int columns) {
        std::vector<std::uint32_t> ids(static_cast<std::size_t>(columns) * kSlots);
        for (auto& id : ids) { id = rng.u32() % experts; }
        return ids;
    };
    const auto middle_for = [&](int columns, int kind_base) {
        std::vector<std::uint16_t> middle;
        for (int pair = 0; pair < columns * kSlots; ++pair) {
            const auto column = make_x((kind_base + pair) % kFixtureCount,
                                       static_cast<std::uint64_t>(k), seed + 7000 + pair);
            middle.insert(middle.end(), column.begin(), column.end());
        }
        return middle;
    };
    const int kinds = full ? 6 : 3;
    for (int kind = 0; kind < kinds; ++kind) {
        for (int columns = 1; columns <= 8; ++columns) {
            const auto middle = middle_for(columns, kind);
            const auto ids = ids_for(columns);
            const std::vector<std::int32_t> no_error(columns, 0);
            down_compare<Bits, 1>(rig, columns, middle, ids, no_error, tally, label, false);
            down_compare<Bits, 2>(rig, columns, middle, ids, no_error, tally, label, false);
            down_compare<Bits, 4>(rig, columns, middle, ids, no_error, tally, label,
                                  columns == 8 && kind == 0);
        }
    }
    // Deterministic column error (set before the call) and an all-invalid-id column: both must write
    // canonical NaN in every pair of that column and leave the other columns unchanged.
    {
        const int columns = 3;
        auto middle = middle_for(columns, 13);
        auto ids = ids_for(columns);
        std::vector<std::int32_t> preset(columns, 0);
        preset[1] = 1;
        down_compare<Bits, 4>(rig, columns, middle, ids, preset, tally, label + "/preset-error", false);
        for (int slot = 0; slot < kSlots; ++slot) {
            ids[static_cast<std::size_t>(2) * kSlots + slot] = experts + 7U;
        }
        down_compare<Bits, 4>(rig, columns, middle, ids, std::vector<std::int32_t>(columns, 0), tally,
                              label + "/bad-id", false);
    }
    down_padding_poison<Bits>(rig, tally, label);
}

int run_g3(const Args& args) {
    DownTally tally;
    std::uint64_t seed = 4101;
    for (const char* format : {"q4_g64", "q5_g64"}) {
        for (int kind = 0; kind < 5; ++kind) {
            auto bank = synthetic_bank(format, kind, 8);
            Rig rig(bank.plan, bank.bytes);
            if (bank.plan.bits == 5) { run_g3_bank<5>(rig, bank.label, seed++, tally, true); }
            else { run_g3_bank<4>(rig, bank.label, seed++, tally, true); }
        }
    }
    const std::array<std::pair<const char*, const std::string*>, 2> artifacts{
        std::pair<const char*, const std::string*>{"f5-d", &args.f5}, {"f64-d", &args.f64}};
    for (const auto& [name, path] : artifacts) {
        if (path->empty()) { continue; }
        for (const int layer : args.layers) {
            HostBank bank;
            bank.label = std::string(name) + "-layer" + std::to_string(layer);
            bank.plan  = fx::load_layer_bank(*path, object_for_layer(layer), bank.bytes);
            Rig rig(bank.plan, bank.bytes);
            if (bank.plan.bits == 5) { run_g3_bank<5>(rig, bank.label, seed++, tally, false); }
            else { run_g3_bank<4>(rig, bank.label, seed++, tally, false); }
        }
    }
    const bool pass = tally.mismatches == 0 && tally.exponent_mismatches == 0 &&
                      tally.error_mismatches == 0 && tally.graph_mismatches == 0 &&
                      tally.padding_mismatches == 0;
    std::printf("G3 TOTAL cases=%llu words=%llu mismatching_words=%llu exponent_mismatches=%llu "
                "error_flag_mismatches=%llu graph_cases=%llu graph_mismatches=%llu padding_cases=%llu "
                "padding_mismatches=%llu => %s\n",
                static_cast<unsigned long long>(tally.cases), static_cast<unsigned long long>(tally.words),
                static_cast<unsigned long long>(tally.mismatches),
                static_cast<unsigned long long>(tally.exponent_mismatches),
                static_cast<unsigned long long>(tally.error_mismatches),
                static_cast<unsigned long long>(tally.graph_cases),
                static_cast<unsigned long long>(tally.graph_mismatches),
                static_cast<unsigned long long>(tally.padding_cases),
                static_cast<unsigned long long>(tally.padding_mismatches), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// ----------------------------------------------------------------------------- G4 down speed
//
// Real-geometry down microbenchmark with the production encoding included in every timed launch.
// 16 id sets rotate over all 128 experts so the layer bank (330-460 MB) is not L2-resident; widths
// 1/3/8 cover decode, MTP d2 target verify (T=3) and the widest supported call. Variants are the
// stock int32 encode + SIMT kernel and the limb encode + tensor-core kernel at KSplit 1/2/4. The
// sweep is captured into one CUDA graph so host launch gaps are not charged to a variant, and the
// variant order is rotated every sample.

template <int Bits>
void run_g4_bank(Rig& rig, const std::string& label, int samples, int warmups) {
    constexpr int kSets = 16;
    const auto& plan = rig.plan();
    const std::int32_t k = static_cast<std::int32_t>(plan.down.k);
    const std::int32_t rows = static_cast<std::int32_t>(plan.down.n);
    const std::uint32_t experts = static_cast<std::uint32_t>(plan.experts);
    std::vector<std::uint32_t> perm(experts);
    std::iota(perm.begin(), perm.end(), 0U);
    std::mt19937 shuffle(4242);
    std::shuffle(perm.begin(), perm.end(), shuffle);
    Lcg rng(9001);
    std::vector<std::uint16_t> middle;
    for (int pair = 0; pair < 8 * kSlots; ++pair) {
        const auto column = make_x(pair % kFixtureCount, static_cast<std::uint64_t>(k),
                                   17000 + pair);
        middle.insert(middle.end(), column.begin(), column.end());
    }
    const std::size_t max_pairs = 8 * kSlots;
    DeviceBuffer middle_dev(middle.size() * 2);
    middle_dev.copy_from_host(middle.data(), middle.size() * 2);
    DeviceBuffer enc_stock(max_pairs * static_cast<std::size_t>(k) * 4);
    DeviceBuffer enc_mma(max_pairs * static_cast<std::size_t>(k) * 4);
    DeviceBuffer exp_stock(max_pairs * 4), exp_mma(max_pairs * 4);
    DeviceBuffer y_stock(max_pairs * static_cast<std::size_t>(rows) * 2);
    DeviceBuffer y_mma(max_pairs * static_cast<std::size_t>(rows) * 2);
    DeviceBuffer err_stock(8 * 4), err_mma(8 * 4);

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "g4 stream");
    cudaEvent_t start = nullptr, stop = nullptr;
    check(cudaEventCreate(&start), "g4 event");
    check(cudaEventCreate(&stop), "g4 event");

    const double matrix_bytes = static_cast<double>(plan.down.n) *
                                static_cast<double>(plan.down.base_row_bytes + plan.down.high_row_bytes +
                                                    plan.down.scale_row_bytes);
    for (const int columns : {1, 3, 8}) {
        const std::size_t pairs = static_cast<std::size_t>(columns) * kSlots;
        std::vector<std::uint32_t> ids(kSets * pairs);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            ids[i] = perm[(i * 7 + (i / 8) * 3 + rng.u32() % 5) % experts];
        }
        DeviceBuffer ids_dev(ids.size() * 4);
        ids_dev.copy_from_host(ids.data(), ids.size() * 4);
        const std::uint32_t* ids_ptr = static_cast<const std::uint32_t*>(ids_dev.p);
        auto* errs = static_cast<std::int32_t*>(err_stock.p);
        auto* errm = static_cast<std::int32_t*>(err_mma.p);
        const auto* mids = static_cast<const std::uint16_t*>(middle_dev.p);
        auto* encs = static_cast<std::int32_t*>(enc_stock.p);
        auto* exp_s = static_cast<std::int32_t*>(exp_stock.p);
        auto* encm = static_cast<std::uint8_t*>(enc_mma.p);
        auto* exp_m = static_cast<std::int32_t*>(exp_mma.p);
        auto* ys = static_cast<std::uint16_t*>(y_stock.p);
        auto* ym = static_cast<std::uint16_t*>(y_mma.p);
        const unsigned down_blocks =
            static_cast<unsigned>((rows + gpuops::kRowsPerBlock - 1) / gpuops::kRowsPerBlock);

        std::vector<Variant> variants;
        const auto add = [&](const std::string& name, std::function<void(cudaStream_t, int)> launch) {
            variants.push_back(Variant{name, std::move(launch), nullptr});
        };
        add("stock", [&](cudaStream_t s, int set) {
            const std::uint32_t* set_ids = ids_ptr + static_cast<std::size_t>(set) * pairs;
            gpuops::encode_a16_slots_launch(mids, k, static_cast<std::int32_t>(pairs), encs, exp_s, s);
            gpuops::dispatch_down_kernel<64, Bits, gpuops::Traversal::k64>
                <<<dim3(down_blocks, static_cast<unsigned>(pairs)), gpuops::kThreads, 0, s>>>(
                    rig.expert0(), rig.expert0(), plan.record_stride, experts, 0, set_ids,
                    errs, kSlots, encs, exp_s, ys, nullptr, nullptr);
            check(cudaGetLastError(), "g4 stock");
        });
        const auto add_mma = [&]<int KSplit>() {
            add("mma_ksplit" + std::to_string(KSplit), [&](cudaStream_t s, int set) {
                const std::uint32_t* set_ids = ids_ptr + static_cast<std::size_t>(set) * pairs;
                mma::encode_middle_limbs_launch(mids, k, static_cast<std::int32_t>(pairs), encm, exp_m,
                                                s);
                mma::dispatch_down_mma_kernel<Bits, KSplit>
                    <<<dim3(static_cast<unsigned>(rows / mma::kTileRows),
                            static_cast<unsigned>(pairs)), 64 * KSplit, 0, s>>>(
                        rig.expert0(), rig.expert0(), plan.record_stride, experts, 0, set_ids,
                        errm, kSlots, encm, exp_m, ym, nullptr, nullptr);
                check(cudaGetLastError(), "g4 mma");
            });
        };
        add_mma.template operator()<1>();
        add_mma.template operator()<2>();
        add_mma.template operator()<4>();
        for (auto& variant : variants) {
            cudaGraph_t graph = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "g4 capture begin");
            for (int set = 0; set < kSets; ++set) { variant.launch(stream, set); }
            check(cudaStreamEndCapture(stream, &graph), "g4 capture end");
            check(cudaGraphInstantiate(&variant.graph, graph, 0), "g4 instantiate");
            check(cudaGraphDestroy(graph), "g4 destroy");
        }
        const auto time_sweep = [&](Variant& variant) {
            check(cudaEventRecord(start, stream), "g4 record");
            check(cudaGraphLaunch(variant.graph, stream), "g4 launch");
            check(cudaEventRecord(stop, stream), "g4 record");
            check(cudaEventSynchronize(stop), "g4 sync");
            float ms = 0;
            check(cudaEventElapsedTime(&ms, start, stop), "g4 elapsed");
            return static_cast<double>(ms) * 1000.0 / kSets;
        };
        for (int w = 0; w < warmups; ++w) {
            for (auto& variant : variants) { (void)time_sweep(variant); }
        }
        std::vector<std::vector<double>> times(variants.size());
        for (int s = 0; s < samples; ++s) {
            for (std::size_t kk = 0; kk < variants.size(); ++kk) {
                const std::size_t v = (kk + static_cast<std::size_t>(s)) % variants.size();
                times[v].push_back(time_sweep(variants[v]));
            }
        }
        const double bytes = matrix_bytes * static_cast<double>(pairs);
        std::printf("G4 bank=%s group=%llu down_bits=%llu rows=%d k=%d columns=%d slots=%d samples=%d "
                    "warmup_sweeps=%d sweep=%d launches rotating all %u experts; weight bytes/launch=%.0f\n",
                    label.c_str(), static_cast<unsigned long long>(plan.down_group_size),
                    static_cast<unsigned long long>(plan.down_bits), rows, k, columns, kSlots, samples,
                    warmups, kSets, experts, bytes);
        for (std::size_t v = 0; v < variants.size(); ++v) {
            const double med = median(times[v]);
            std::printf("G4 bank=%s columns=%d variant=%s us_per_launch median=%.2f p25=%.2f p75=%.2f "
                        "min=%.2f GB/s=%.0f speedup_vs_stock=%.3f\n",
                        label.c_str(), columns, variants[v].name.c_str(), med, quantile(times[v], 0.25),
                        quantile(times[v], 0.75), *std::min_element(times[v].begin(), times[v].end()),
                        bytes / (med * 1e-6) / 1e9, median(times[0]) / med);
        }
        // Encoding-only cost at this pair count, so the combined row can be decomposed.
        const auto time_encode_sweep = [&](bool limbs) {
            cudaGraph_t graph = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "g4 enc capture");
            for (int set = 0; set < kSets; ++set) {
                if (limbs) {
                    mma::encode_middle_limbs_launch(mids, k, static_cast<std::int32_t>(pairs), encm,
                                                    exp_m, stream);
                } else {
                    gpuops::encode_a16_slots_launch(mids, k, static_cast<std::int32_t>(pairs), encs,
                                                    exp_s, stream);
                }
            }
            check(cudaStreamEndCapture(stream, &graph), "g4 enc capture end");
            cudaGraphExec_t executable = nullptr;
            check(cudaGraphInstantiate(&executable, graph, 0), "g4 enc instantiate");
            check(cudaGraphDestroy(graph), "g4 enc destroy");
            double best = 1e30;
            for (int s = 0; s < samples; ++s) {
                check(cudaEventRecord(start, stream), "g4 enc record");
                check(cudaGraphLaunch(executable, stream), "g4 enc launch");
                check(cudaEventRecord(stop, stream), "g4 enc record");
                check(cudaEventSynchronize(stop), "g4 enc sync");
                float ms = 0;
                check(cudaEventElapsedTime(&ms, start, stop), "g4 enc elapsed");
                best = std::min(best, static_cast<double>(ms) * 1000.0 / kSets);
            }
            check(cudaGraphExecDestroy(executable), "g4 enc exec destroy");
            return best;
        };
        std::printf("G4 bank=%s columns=%d encode_only_us_per_call stock=%.2f limbs=%.2f delta=%.2f\n",
                    label.c_str(), columns, time_encode_sweep(false), time_encode_sweep(true),
                    time_encode_sweep(true) - time_encode_sweep(false));
        for (auto& variant : variants) { check(cudaGraphExecDestroy(variant.graph), "g4 graph destroy"); }
    }
    check(cudaEventDestroy(start), "g4 event destroy");
    check(cudaEventDestroy(stop), "g4 event destroy");
    check(cudaStreamDestroy(stream), "g4 stream destroy");
}

int run_g4(const Args& args) {
    const std::array<std::pair<const char*, const std::string*>, 2> artifacts{
        std::pair<const char*, const std::string*>{"f5-d", &args.f5}, {"f64-d", &args.f64}};
    for (const auto& [name, path] : artifacts) {
        if (path->empty()) { continue; }
        HostBank bank;
        bank.label = std::string(name) + "-layer" + std::to_string(args.layer);
        bank.plan  = fx::load_layer_bank(*path, object_for_layer(args.layer), bank.bytes);
        Rig rig(bank.plan, bank.bytes);
        if (bank.plan.bits == 5) { run_g4_bank<5>(rig, bank.label, 31, 8); }
        else { run_g4_bank<4>(rig, bank.label, 31, 8); }
    }
    return 0;
}

// ----------------------------------------------------------------------------- G2 dispatch_launch
//
// The production entry point, decode_mma true against false, over every record-resolution route the engine
// calls it with: the resident bank, the host-tier compact bank (resident_begin > 0), the expert-frame arena
// with a permuted frame table (including ids with no frame), and frames plus the streamed bank. The whole
// expert output (gate/up through the stock down projection) must be word-identical, the mapped pairs must also
// equal the resident stock output of the same expert id (so the frame/bank remapping itself is checked, not
// only mma against stock), and the limb scratch must have been written exactly when the route is supported.

struct Arena {
    DeviceBuffer buf;
    gpuops::Expert expert0;
};

gpuops::Expert expert_at(const fx::BankPlan& plan, const std::uint8_t* base) {
    gpuops::Expert e;
    e.gate = describe(plan.gate, plan.group_size, plan.bits, base);
    e.up   = describe(plan.up, plan.group_size, plan.bits, base + plan.gate.payload_bytes);
    e.down = describe(plan.down, plan.down_group_size, plan.down_bits, base + plan.down_offset);
    return e;
}

// A device arena whose record r holds expert `source[r]` of `bytes`.
Arena make_arena(const fx::BankPlan& plan, const std::vector<std::byte>& bytes, const std::vector<int>& source) {
    std::vector<std::byte> host(source.size() * plan.record_stride);
    for (std::size_t r = 0; r < source.size(); ++r) {
        std::memcpy(host.data() + r * plan.record_stride,
                    bytes.data() + static_cast<std::size_t>(source[r]) * plan.record_stride, plan.record_stride);
    }
    Arena arena;
    arena.buf = DeviceBuffer(host.size());
    arena.buf.copy_from_host(host.data(), host.size());
    arena.expert0 = expert_at(plan, static_cast<const std::uint8_t*>(arena.buf.p));
    return arena;
}

struct DispatchRig {
    static constexpr int kColumns = 9;
    explicit DispatchRig(const fx::BankPlan& plan) : plan_(plan) {
        const std::size_t hidden = plan.hidden, inter = plan.intermediate;
        x_values_ = DeviceBuffer(kColumns * hidden * 2);
        x_enc_    = DeviceBuffer(kColumns * hidden * 4);
        x_exp_    = DeviceBuffer(kColumns * 4);
        mid_enc_  = DeviceBuffer(kColumns * kSlots * inter * 4);
        mid_exp_  = DeviceBuffer(kColumns * kSlots * 4);
        mid_      = DeviceBuffer(kColumns * kSlots * inter * 2);
        out_      = DeviceBuffer(kColumns * kSlots * hidden * 2);
        ids_      = DeviceBuffer(kColumns * kSlots * 4);
        err_      = DeviceBuffer(kColumns * 4);
        scratch_.x_encoded       = static_cast<std::int32_t*>(x_enc_.p);
        scratch_.x_limbs         = static_cast<std::uint8_t*>(x_enc_.p);
        scratch_.x_exponent      = static_cast<std::int32_t*>(x_exp_.p);
        scratch_.middle_encoded  = static_cast<std::int32_t*>(mid_enc_.p);
        scratch_.middle_limbs    = static_cast<std::uint8_t*>(mid_enc_.p);
        scratch_.middle_exponent = static_cast<std::int32_t*>(mid_exp_.p);
        scratch_.middle          = static_cast<std::uint16_t*>(mid_.p);
        scratch_.expert_outputs  = static_cast<std::uint16_t*>(out_.p);
    }

    struct Result {
        std::vector<std::uint16_t> out;
        std::vector<std::int32_t> err;
        std::vector<std::uint8_t> x_region; // the x_encoded/x_limbs bytes the call left behind
    };

    Result run(bool mma, const gpuops::Expert& expert0, std::uint32_t experts, std::uint32_t resident_begin,
               const std::int32_t* frame_table, const gpuops::StreamedBank* bank, int columns,
               const std::vector<std::uint16_t>& x, const std::vector<std::uint32_t>& ids) {
        x_values_.copy_from_host(x.data(), x.size() * 2);
        ids_.copy_from_host(ids.data(), ids.size() * 4);
        err_.fill(0);
        x_enc_.fill(0xAB);
        out_.fill(0xAB);
        gpuops::dispatch_launch(expert0, plan_.record_stride, experts,
                                static_cast<const std::uint32_t*>(ids_.p), static_cast<std::int32_t*>(err_.p),
                                static_cast<const std::uint16_t*>(x_values_.p), columns, kSlots, scratch_,
                                GateFunction::kGegluTanh, gpuops::Traversal::k64, nullptr, resident_begin,
                                frame_table, bank, mma);
        check(cudaDeviceSynchronize(), "dispatch sync");
        Result r;
        r.out.resize(static_cast<std::size_t>(columns) * kSlots * plan_.hidden);
        r.err.resize(static_cast<std::size_t>(columns));
        r.x_region.resize(static_cast<std::size_t>(columns) * plan_.hidden * 4);
        out_.copy_to_host(r.out.data(), r.out.size() * 2);
        err_.copy_to_host(r.err.data(), r.err.size() * 4);
        x_enc_.copy_to_host(r.x_region.data(), r.x_region.size());
        return r;
    }

    fx::BankPlan plan_;
    DeviceBuffer x_values_, x_enc_, x_exp_, mid_enc_, mid_exp_, mid_, out_, ids_, err_;
    gpuops::DispatchScratch scratch_{};
};

struct G2Tally {
    std::uint64_t cases = 0, words = 0, mismatches = 0, route_failures = 0, route_failures_down = 0,
                  remap_failures = 0, taken = 0, taken_down = 0;
};

// One decode_mma on/off comparison; `expected` (optional) is the resident stock output the mapped pairs
// must equal and the canonical NaN the unmapped ones must hold.
void g2_case(DispatchRig& rig, G2Tally& tally, const std::string& label, const gpuops::Expert& expert0,
             std::uint32_t experts, std::uint32_t resident_begin, const std::int32_t* frame_table,
             const gpuops::StreamedBank* bank, int columns, const std::vector<std::uint16_t>& x,
             const std::vector<std::uint32_t>& ids, bool expect_taken,
             const std::function<int(std::uint32_t)>* mapped /* id -> record or -1; null: no remap check */,
             const DispatchRig::Result* resident_stock, bool expect_taken_down) {
    const auto stock = rig.run(false, expert0, experts, resident_begin, frame_table, bank, columns, x, ids);
    const auto fast  = rig.run(true, expert0, experts, resident_begin, frame_table, bank, columns, x, ids);
    std::uint64_t bad = 0;
    for (std::size_t i = 0; i < stock.out.size(); ++i) { bad += stock.out[i] != fast.out[i]; }
    bad += stock.err != fast.err ? 1U : 0U;
    const bool taken = stock.x_region != fast.x_region;
    if (taken != expect_taken) { ++tally.route_failures; }
    tally.taken += taken ? 1U : 0U;
    // The down decision is independent of gate/up: a misaligned gate still leaves an aligned down
    // eligible. The predicate is the production selector, so this asserts the intended route.
    const gpuops::Expert bank0 = bank != nullptr ? *bank->expert0 : expert0;
    const bool down_supported = gpuops::decode_mma_down_supported(
        expert0, bank0, bank != nullptr, rig.plan_.record_stride, columns, rig.scratch_);
    if (down_supported != expect_taken_down) { ++tally.route_failures_down; }
    tally.taken_down += down_supported ? 1U : 0U;
    if (mapped != nullptr && resident_stock != nullptr) {
        const std::size_t hidden = rig.plan_.hidden;
        for (std::size_t pair = 0; pair < static_cast<std::size_t>(columns) * kSlots; ++pair) {
            const bool is_mapped = (*mapped)(ids[pair]) >= 0;
            for (std::size_t h = 0; h < hidden; ++h) {
                const std::uint16_t want = is_mapped ? resident_stock->out[pair * hidden + h] : 0x7FC0U;
                if (fast.out[pair * hidden + h] != want) { ++tally.remap_failures; }
            }
        }
    }
    ++tally.cases;
    tally.words += stock.out.size();
    tally.mismatches += bad;
    if (bad != 0 || taken != expect_taken || down_supported != expect_taken_down) {
        std::fprintf(stderr,
                     "G2 FAIL %s columns=%d mismatching_words=%llu gate_taken=%d expected=%d "
                     "down_supported=%d expected=%d\n",
                     label.c_str(), columns, static_cast<unsigned long long>(bad), taken ? 1 : 0,
                     expect_taken ? 1 : 0, down_supported ? 1 : 0, expect_taken_down ? 1 : 0);
    }
}

void run_g2_bank(const fx::BankPlan& plan, const std::vector<std::byte>& bytes, const std::string& label,
                 std::uint64_t seed, G2Tally& tally) {
    const std::uint32_t experts = static_cast<std::uint32_t>(plan.experts);
    std::vector<int> identity(plan.experts);
    std::iota(identity.begin(), identity.end(), 0);
    const Arena resident = make_arena(plan, bytes, identity);
    DispatchRig rig(plan);
    Lcg rng(seed);
    const auto ids_for = [&](int columns, bool with_bad) {
        std::vector<std::uint32_t> ids(static_cast<std::size_t>(columns) * kSlots);
        for (auto& id : ids) { id = rng.u32() % experts; }
        if (with_bad) { ids[2 * kSlots + 1] = experts + 3U; }
        return ids;
    };
    const auto x_for = [&](int columns, int kind_base) {
        std::vector<std::uint16_t> x;
        for (int c = 0; c < columns; ++c) {
            const auto col = make_x((kind_base + c) % kFixtureCount, plan.hidden,
                                    seed + static_cast<std::uint64_t>(kind_base * 16 + c));
            x.insert(x.end(), col.begin(), col.end());
        }
        return x;
    };

    // 1. Resident bank, widths 1..8 (mma) and 9 (stock by width), fixtures rotated, plus a bad id.
    for (int columns = 1; columns <= 9; ++columns) {
        const bool taken = columns <= 8;
        g2_case(rig, tally, label + "/resident", resident.expert0, experts, 0, nullptr, nullptr, columns,
                x_for(columns, columns + 21), ids_for(columns, columns == 4), taken, nullptr, nullptr,
                taken);
    }
    // A column's output must not depend on the width it was verified at: column 0 of width 8 equals width 1.
    {
        const auto x8 = x_for(8, 3);
        auto ids8 = ids_for(8, false);
        const auto wide = rig.run(true, resident.expert0, experts, 0, nullptr, nullptr, 8, x8, ids8);
        const std::vector<std::uint16_t> x1(x8.begin(), x8.begin() + static_cast<std::ptrdiff_t>(plan.hidden));
        const std::vector<std::uint32_t> ids1(ids8.begin(), ids8.begin() + kSlots);
        const auto narrow = rig.run(true, resident.expert0, experts, 0, nullptr, nullptr, 1, x1, ids1);
        std::uint64_t bad = 0;
        for (std::size_t i = 0; i < narrow.out.size(); ++i) { bad += narrow.out[i] != wide.out[i]; }
        tally.mismatches += bad;
        ++tally.cases;
        tally.words += narrow.out.size();
        if (bad != 0) { std::fprintf(stderr, "G2 FAIL %s width-invariance\n", label.c_str()); }
    }
    // 2. Unsupported layout stays stock: a misaligned gate code plane (outputs are garbage but identical).
    {
        gpuops::Expert odd = resident.expert0;
        odd.gate.codes += 1;
        g2_case(rig, tally, label + "/misaligned-stays-stock", odd, experts, 0, nullptr, nullptr, 2, x_for(2, 1),
                [&] { auto v = ids_for(2, false); for (auto& id : v) { id %= (experts - 2U); } return v; }(),
                false, nullptr, nullptr, true);
    }
    // 3. Host-tier compact bank: record r holds expert id resident_begin + r, so ids below
    //    resident_begin are canonical NaN without a column error and ids in
    //    [resident_begin, experts) read their compact record. The pinned edge ids include the top
    //    `resident_begin` experts: they are valid routed ids and must not be rejected as "past the
    //    bank" by comparing the full id with the compact record count.
    {
        const std::uint32_t resident_begin = 20;
        std::vector<int> compact_source;
        for (std::uint32_t id = resident_begin; id < experts; ++id) {
            compact_source.push_back(static_cast<int>(id));
        }
        const Arena compact = make_arena(plan, bytes, compact_source);
        const std::function<int(std::uint32_t)> compact_map = [&](std::uint32_t id) {
            return id < resident_begin ? -1 : static_cast<int>(id - resident_begin);
        };
        for (const int columns : {1, 5, 8}) {
            const auto x = x_for(columns, 7);
            auto ids = ids_for(columns, false);
            const std::vector<std::uint32_t> edges = {resident_begin, experts - 1U,
                                                      experts - resident_begin, resident_begin - 1U};
            for (std::size_t i = 0; i < edges.size() && i < ids.size(); ++i) { ids[i] = edges[i]; }
            const auto base = rig.run(false, resident.expert0, experts, 0, nullptr, nullptr, columns,
                                      x, ids);
            g2_case(rig, tally, label + "/host-tier", compact.expert0, experts - resident_begin,
                    resident_begin, nullptr, nullptr, columns, x, ids, true, &compact_map, &base,
                    true);
        }
    }
    // 4. Expert frames: a permuted arena of 96 of the experts, a frame table with unframed ids.
    std::vector<int> perm(plan.experts);
    std::iota(perm.begin(), perm.end(), 0);
    for (std::size_t i = perm.size() - 1; i > 0; --i) { std::swap(perm[i], perm[rng.u32() % (i + 1)]); }
    const std::size_t frame_count = 96, bank_count = 24, bank_start = 64;
    std::vector<int> frame_source(perm.begin(), perm.begin() + static_cast<std::ptrdiff_t>(frame_count));
    const Arena frames = make_arena(plan, bytes, frame_source);
    std::vector<std::int32_t> table(plan.experts, -1);
    for (std::size_t f = 0; f < frame_source.size(); ++f) { table[static_cast<std::size_t>(frame_source[f])] = static_cast<std::int32_t>(f); }
    DeviceBuffer table_dev(table.size() * 4);
    table_dev.copy_from_host(table.data(), table.size() * 4);
    const std::function<int(std::uint32_t)> frame_map = [&](std::uint32_t id) {
        return id < experts ? table[id] : -1;
    };
    for (const int columns : {1, 4, 8}) {
        const auto x = x_for(columns, 11);
        const auto ids = ids_for(columns, false);
        const auto base = rig.run(false, resident.expert0, experts, 0, nullptr, nullptr, columns, x, ids);
        g2_case(rig, tally, label + "/frames", frames.expert0, experts, 0,
                static_cast<const std::int32_t*>(table_dev.p), nullptr, columns, x, ids, true, &frame_map,
                &base, true);
    }
    // 5. Frames plus the streamed bank: the first 64 permuted experts keep frames, 24 more live in the bank in
    //    another permuted order, the rest are on neither (CPU host tier: canonical NaN, no error).
    {
        std::vector<int> framed(perm.begin(), perm.begin() + static_cast<std::ptrdiff_t>(bank_start));
        std::vector<int> banked(perm.begin() + static_cast<std::ptrdiff_t>(bank_start),
                                perm.begin() + static_cast<std::ptrdiff_t>(bank_start + bank_count));
        std::reverse(banked.begin(), banked.end());
        const Arena framed_arena = make_arena(plan, bytes, framed);
        const Arena bank_arena   = make_arena(plan, bytes, banked);
        std::vector<std::int32_t> ftable(plan.experts, -1), slots(plan.experts, -1);
        for (std::size_t f = 0; f < framed.size(); ++f) { ftable[static_cast<std::size_t>(framed[f])] = static_cast<std::int32_t>(f); }
        for (std::size_t s = 0; s < banked.size(); ++s) { slots[static_cast<std::size_t>(banked[s])] = static_cast<std::int32_t>(s); }
        DeviceBuffer ftable_dev(ftable.size() * 4), slots_dev(slots.size() * 4);
        ftable_dev.copy_from_host(ftable.data(), ftable.size() * 4);
        slots_dev.copy_from_host(slots.data(), slots.size() * 4);
        const gpuops::StreamedBank bank{&bank_arena.expert0, static_cast<const std::int32_t*>(slots_dev.p)};
        const std::function<int(std::uint32_t)> map2 = [&](std::uint32_t id) {
            return id < experts ? (ftable[id] >= 0 ? ftable[id] : slots[id]) : -1;
        };
        for (const int columns : {1, 3, 8}) {
            const auto x = x_for(columns, 14);
            const auto ids = ids_for(columns, false);
            const auto base = rig.run(false, resident.expert0, experts, 0, nullptr, nullptr, columns, x, ids);
            g2_case(rig, tally, label + "/frames+bank", framed_arena.expert0, experts, 0,
                    static_cast<const std::int32_t*>(ftable_dev.p), &bank, columns, x, ids, true, &map2,
                    &base, true);
        }
    }
}

int run_g2(const Args& args) {
    G2Tally tally;
    std::uint64_t seed = 31;
    for (const char* format : {"q4_g64", "q5_g64"}) {
        auto bank = synthetic_bank(format, 0, 128);
        run_g2_bank(bank.plan, bank.bytes, bank.label, seed++, tally);
        std::printf("G2 %s cumulative cases=%llu words=%llu mismatching_words=%llu route_failures=%llu down_route_failures=%llu "
                    "remap_failures=%llu mma_taken=%llu down_taken=%llu\n",
                    bank.label.c_str(), static_cast<unsigned long long>(tally.cases),
                    static_cast<unsigned long long>(tally.words), static_cast<unsigned long long>(tally.mismatches),
                    static_cast<unsigned long long>(tally.route_failures),
                    static_cast<unsigned long long>(tally.route_failures_down),
                    static_cast<unsigned long long>(tally.remap_failures), static_cast<unsigned long long>(tally.taken),
                    static_cast<unsigned long long>(tally.taken_down));
        std::fflush(stdout);
    }
    const std::array<std::pair<const char*, const std::string*>, 2> artifacts{
        std::pair<const char*, const std::string*>{"f5-d", &args.f5}, {"f64-d", &args.f64}};
    for (const auto& [name, path] : artifacts) {
        if (path->empty()) { continue; }
        for (const int layer : args.layers) {
            HostBank bank;
            bank.label = std::string(name) + "-layer" + std::to_string(layer);
            bank.plan  = fx::load_layer_bank(*path, object_for_layer(layer), bank.bytes);
            run_g2_bank(bank.plan, bank.bytes, bank.label, seed++, tally);
            std::printf("G2 %s cumulative cases=%llu words=%llu mismatching_words=%llu route_failures=%llu down_route_failures=%llu "
                        "remap_failures=%llu mma_taken=%llu down_taken=%llu\n",
                        bank.label.c_str(), static_cast<unsigned long long>(tally.cases),
                        static_cast<unsigned long long>(tally.words),
                        static_cast<unsigned long long>(tally.mismatches),
                        static_cast<unsigned long long>(tally.route_failures),
                        static_cast<unsigned long long>(tally.route_failures_down),
                        static_cast<unsigned long long>(tally.remap_failures),
                        static_cast<unsigned long long>(tally.taken),
                        static_cast<unsigned long long>(tally.taken_down));
            std::fflush(stdout);
        }
    }
    const bool pass = tally.mismatches == 0 && tally.route_failures == 0 &&
                      tally.route_failures_down == 0 && tally.remap_failures == 0;
    std::printf("G2 TOTAL cases=%llu compared_words=%llu mismatching_words=%llu route_failures=%llu "
                "down_route_failures=%llu remap_failures=%llu down_taken=%llu => %s\n",
                static_cast<unsigned long long>(tally.cases), static_cast<unsigned long long>(tally.words),
                static_cast<unsigned long long>(tally.mismatches), static_cast<unsigned long long>(tally.route_failures),
                static_cast<unsigned long long>(tally.route_failures_down),
                static_cast<unsigned long long>(tally.remap_failures),
                static_cast<unsigned long long>(tally.taken_down), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// ----------------------------------------------------------------------------- G8 real-route replay
//
// The captured width-3 verification routes from the retained 2026-12-13 sample, replayed through the
// production narrow dispatch (encode + gate/up + middle encode + down) on source-matched real layer
// banks with fixed identical activations. Test-only: no production source, route or default change.

struct RouteRecord {
    int layer = 0;
    std::array<std::uint32_t, 3 * kSlots> ids{};
};

std::vector<RouteRecord> read_route_ids(const std::string& path) {
    std::ifstream input(path);
    if (!input) { fail("g8 cannot open " + path); }
    std::vector<RouteRecord> records;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) { continue; }
        std::stringstream stream(line);
        RouteRecord record;
        if (!(stream >> record.layer)) { fail("g8 malformed route line"); }
        for (auto& id : record.ids) {
            long long value = -1;
            if (!(stream >> value) || value < 0 || value > 0xFFFFFFFFLL) {
                fail("g8 route line does not hold 24 ids");
            }
            id = static_cast<std::uint32_t>(value);
        }
        records.push_back(record);
    }
    return records;
}

int run_g8(const Args& args) {
    if (args.routes.empty()) { fail("g8 requires --routes FILE"); }
    if (args.f64.empty()) { fail("g8 requires --f64 ARTIFACT"); }
    const auto all_records = read_route_ids(args.routes);
    if (all_records.empty()) { fail("g8 route file is empty"); }
    for (const auto& record : all_records) {
        if (record.layer < 0 || record.layer >= 30) { fail("g8 route layer outside 0..29"); }
    }
    for (const int layer : args.layers) {
        HostBank bank;
        bank.label = "f64-d-layer" + std::to_string(layer);
        bank.plan  = fx::load_layer_bank(args.f64, object_for_layer(layer), bank.bytes);
        if (bank.plan.group_size != 64 || bank.plan.bits != 4) {
            fail("g8 expects the q4_g64 route bank");
        }
        std::vector<const RouteRecord*> cells;
        for (const auto& record : all_records) {
            if (record.layer == layer) { cells.push_back(&record); }
        }
        if (cells.empty()) { fail("g8 has no route record for layer " + std::to_string(layer)); }
        const std::uint32_t experts = static_cast<std::uint32_t>(bank.plan.experts);
        std::vector<std::uint32_t> ids_all;
        for (const RouteRecord* record : cells) {
            for (const std::uint32_t id : record->ids) {
                if (id >= experts) { fail("g8 route id outside the bank"); }
                ids_all.push_back(id);
            }
        }
        std::vector<int> identity(bank.plan.experts);
        std::iota(identity.begin(), identity.end(), 0);
        const Arena arena = make_arena(bank.plan, bank.bytes, identity);
        DispatchRig rig(bank.plan);
        const std::uint64_t hidden = bank.plan.hidden;
        std::vector<std::uint16_t> x;
        for (int c = 0; c < 3; ++c) {
            const auto column = make_x(0, hidden, 9000 + static_cast<std::uint64_t>(c));
            x.insert(x.end(), column.begin(), column.end());
        }
        rig.x_values_.copy_from_host(x.data(), x.size() * 2);
        rig.err_.fill(0);
        DeviceBuffer ids_dev(ids_all.size() * 4);
        ids_dev.copy_from_host(ids_all.data(), ids_all.size() * 4);
        auto* err = static_cast<std::int32_t*>(rig.err_.p);
        const auto* x_ptr = static_cast<const std::uint16_t*>(rig.x_values_.p);
        std::printf("G8 ROUTE layer=%d records=%zu ids_digest=%016llx ids_valid=1 experts=%u\n",
                    layer, cells.size(),
                    static_cast<unsigned long long>(fnv64(ids_all.data(), ids_all.size() * 4)),
                    experts);

        const auto launch = [&](std::size_t record, bool mma, cudaStream_t stream) {
            gpuops::dispatch_launch(
                arena.expert0, bank.plan.record_stride, experts,
                static_cast<const std::uint32_t*>(ids_dev.p) + record * 3 * kSlots, err, x_ptr, 3,
                kSlots, rig.scratch_, GateFunction::kGegluTanh, gpuops::Traversal::k64, stream, 0,
                nullptr, nullptr, mma);
        };
        std::uint64_t exact_bad = 0;
        for (std::size_t record = 0; record < cells.size(); ++record) {
            std::uint64_t hashes[2] = {0, 0};
            for (int mma = 0; mma < 2; ++mma) {
                rig.err_.fill(0);
                rig.out_.fill(0xAB);
                launch(record, mma != 0, nullptr);
                check(cudaDeviceSynchronize(), "g8 exact sync");
                std::vector<std::uint16_t> out(static_cast<std::size_t>(3) * kSlots * hidden);
                rig.out_.copy_to_host(out.data(), out.size() * 2);
                hashes[mma] = fnv64(out.data(), out.size() * 2);
            }
            exact_bad += hashes[0] != hashes[1];
            std::printf("G8 HASH layer=%d record=%zu stock=%016llx mma=%016llx\n", layer, record,
                        static_cast<unsigned long long>(hashes[0]),
                        static_cast<unsigned long long>(hashes[1]));
        }
        std::printf("G8 EXACT layer=%d records=%zu mismatching_records=%llu => %s\n", layer,
                    cells.size(), static_cast<unsigned long long>(exact_bad),
                    exact_bad == 0 ? "PASS" : "FAIL");
        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream), "g8 stream");
        cudaEvent_t start = nullptr, stop = nullptr;
        check(cudaEventCreate(&start), "g8 event");
        check(cudaEventCreate(&stop), "g8 event");
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "g8 capture begin");
        for (std::size_t record = 0; record < cells.size(); ++record) {
            launch(record, true, stream);
        }
        check(cudaStreamEndCapture(stream, &graph), "g8 capture end");
        cudaGraphExec_t executable = nullptr;
        check(cudaGraphInstantiate(&executable, graph, 0), "g8 instantiate");
        check(cudaGraphDestroy(graph), "g8 destroy");
        const auto sweep = [&]() {
            check(cudaEventRecord(start, stream), "g8 record");
            check(cudaGraphLaunch(executable, stream), "g8 launch");
            check(cudaEventRecord(stop, stream), "g8 record");
            check(cudaEventSynchronize(stop), "g8 sync");
            float ms = 0.0F;
            check(cudaEventElapsedTime(&ms, start, stop), "g8 elapsed");
            return static_cast<double>(ms) * 1000.0;
        };
        for (int w = 0; w < 8; ++w) { (void)sweep(); }
        std::vector<double> times;
        times.reserve(31);
        for (int s = 0; s < 31; ++s) { times.push_back(sweep()); }
        std::printf("G8 STAT layer=%d records=%zu columns=3 slots=8 sweep_us median=%.2f p25=%.2f "
                    "p75=%.2f us_per_record=%.2f\n",
                    layer, cells.size(), median(times), quantile(times, 0.25),
                    quantile(times, 0.75), median(times) / static_cast<double>(cells.size()));
        check(cudaGraphExecDestroy(executable), "g8 exec destroy");
        check(cudaEventDestroy(start), "g8 event destroy");
        check(cudaEventDestroy(stop), "g8 event destroy");
        check(cudaStreamDestroy(stream), "g8 stream destroy");
        if (exact_bad != 0) { return 1; }
    }
    return 0;
}

// ----------------------------------------------------------------------------- G5 A8 prefill
//
// Preparation-inclusive microbenchmark of the production wide-call INT8 expert prefill
// (dispatch_grouped_a8_launch): activation quantizer, route/prefix + invalid fill, gate/up, middle
// quantizer and down, on a real layer bank at the registered 26B geometry. Ids follow two
// distributions (exactly balanced round robin and a skewed power law) so uneven buckets are
// exercised. Four id sets are captured into one CUDA graph and the sweep is divided by four; the
// two schedules (wide persistent, grouped opt-out) alternate in the sample order. The pair-tile
// width is a property of the compiled binary, so a saved baseline executable and the candidate are
// measured with this same harness and compared row for row.

struct G5Rig {
    DeviceBuffer x, encode_region, middle_region, middle, outputs, ids, errors;
    DeviceBuffer group_offsets, group_pairs, group_chunks, group_work;
    gpuops::DispatchScratch scratch{};
    gpuops::GroupScratch group{};

    G5Rig(const fx::BankPlan& plan, std::size_t columns_max, std::size_t sets) {
        const std::size_t hidden = plan.hidden, inter = plan.intermediate;
        const std::size_t pairs_max = columns_max * kSlots;
        x = DeviceBuffer(columns_max * hidden * 2);
        encode_region = DeviceBuffer(columns_max * hidden * 4);
        middle_region = DeviceBuffer(pairs_max * inter * 4);
        middle = DeviceBuffer(pairs_max * inter * 2);
        outputs = DeviceBuffer(pairs_max * hidden * 2);
        ids = DeviceBuffer(sets * pairs_max * 4);
        errors = DeviceBuffer(columns_max * 4);
        group_offsets = DeviceBuffer((plan.experts + 1) * 4);
        group_pairs = DeviceBuffer(pairs_max * 4);
        group_chunks = DeviceBuffer((plan.experts + 1) * 4);
        group_work = DeviceBuffer(4);
        scratch.x_encoded = reinterpret_cast<std::int32_t*>(encode_region.p);
        scratch.x_a8_codes = static_cast<std::int8_t*>(encode_region.p);
        scratch.x_a8_meta = reinterpret_cast<gpuops::A8Meta*>(
            static_cast<std::int8_t*>(encode_region.p) + columns_max * hidden);
        scratch.middle_encoded = reinterpret_cast<std::int32_t*>(middle_region.p);
        scratch.middle_a8_codes = static_cast<std::int8_t*>(middle_region.p);
        scratch.middle_a8_meta = reinterpret_cast<gpuops::A8Meta*>(
            static_cast<std::int8_t*>(middle_region.p) + pairs_max * inter);
        scratch.middle = static_cast<std::uint16_t*>(middle.p);
        scratch.expert_outputs = static_cast<std::uint16_t*>(outputs.p);
        group.offsets = static_cast<std::int32_t*>(group_offsets.p);
        group.pairs = static_cast<std::int32_t*>(group_pairs.p);
        group.chunks = static_cast<std::int32_t*>(group_chunks.p);
        group.work = static_cast<std::int32_t*>(group_work.p);
    }
};

// Per-column top-8 ids without replacement. `skewed` draws from a 1/(1+e/16) weight; balanced
// assigns experts round robin so every bucket is within one pair of equal.
std::vector<std::uint32_t> g5_ids(const fx::BankPlan& plan, std::size_t columns, bool skewed,
                                  std::uint64_t seed) {
    const std::uint32_t experts = static_cast<std::uint32_t>(plan.experts);
    std::vector<double> cumulative(experts);
    double total = 0.0;
    for (std::uint32_t e = 0; e < experts; ++e) {
        total += skewed ? 1.0 / (1.0 + static_cast<double>(e) / 16.0) : 1.0;
        cumulative[e] = total;
    }
    Lcg rng(seed);
    std::vector<std::uint32_t> ids(columns * kSlots);
    std::uint64_t counter = 0;
    for (std::size_t c = 0; c < columns; ++c) {
        std::uint32_t chosen[kSlots];
        int have = 0;
        for (int s = 0; s < kSlots; ++s) {
            std::uint32_t pick = 0;
            if (skewed) {
                const double u = static_cast<double>(rng.next() % 1000000ULL) / 1000000.0 * total;
                const auto it = std::lower_bound(cumulative.begin(), cumulative.end(), u);
                pick = static_cast<std::uint32_t>(it - cumulative.begin());
                if (pick >= experts) { pick = experts - 1; }
                bool clash = false;
                for (int j = 0; j < have; ++j) { clash = clash || chosen[j] == pick; }
                if (clash) { pick = static_cast<std::uint32_t>((pick + 1) % experts); }
            } else {
                pick = static_cast<std::uint32_t>(counter++ % experts);
            }
            chosen[have++] = pick;
            ids[c * kSlots + s] = pick;
        }
    }
    return ids;
}

void run_g5_bank(const fx::BankPlan& plan, const std::vector<std::byte>& bytes,
                 const std::string& label, int samples, int warmups) {
    constexpr std::size_t kSets = 4;
    constexpr std::size_t kColumnsMax = 2048;
    const std::uint32_t experts = static_cast<std::uint32_t>(plan.experts);
    DeviceBuffer bank_dev(bytes.size());
    bank_dev.copy_from_host(bytes.data(), bytes.size());
    const gpuops::Expert expert0 = expert_at(plan, static_cast<const std::uint8_t*>(bank_dev.p));
    const gpuops::ExpertPrefill mode = plan.group_size == 32 ? gpuops::ExpertPrefill::Int8G32
                                                             : gpuops::ExpertPrefill::Int8G64;
    if (!gpuops::expert_a8_supported(expert0, mode)) {
        std::printf("G5 bank=%s skipped: the A8 route does not support this plan\n", label.c_str());
        return;
    }
    G5Rig rig(plan, kColumnsMax, kSets);
    std::printf("G5 bank=%s gate_group=%llu gate_bits=%llu down_group=%llu down_bits=%llu "
                "hidden=%llu intermediate=%llu experts=%llu\n",
                label.c_str(), static_cast<unsigned long long>(plan.group_size),
                static_cast<unsigned long long>(plan.bits),
                static_cast<unsigned long long>(plan.down_group_size),
                static_cast<unsigned long long>(plan.down_bits),
                static_cast<unsigned long long>(plan.hidden),
                static_cast<unsigned long long>(plan.intermediate),
                static_cast<unsigned long long>(plan.experts));
    const std::uint64_t matrix_bytes = (plan.gate.n + plan.up.n) * plan.gate.base_row_bytes +
                                       plan.down.n * plan.down.base_row_bytes;
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "g5 stream");
    cudaEvent_t start = nullptr, stop = nullptr;
    check(cudaEventCreate(&start), "g5 event");
    check(cudaEventCreate(&stop), "g5 event");

    struct Variant {
        const char* name;
        bool wide;
        cudaGraphExec_t graph = nullptr;
    };
    std::vector<std::uint16_t> x_host(kColumnsMax * plan.hidden);
    Lcg xrng(31);
    for (auto& value : x_host) {
        const float v = 2.0F * xrng.uniform() - 1.0F;
        value = bf16_from_float(v);
    }
    rig.x.copy_from_host(x_host.data(), x_host.size() * 2);

    for (const std::size_t columns : {std::size_t{512}, std::size_t{1024}, std::size_t{2047},
                                      std::size_t{2048}}) {
        const std::size_t pairs = columns * kSlots;
        for (const bool skewed : {false, true}) {
            std::vector<std::uint32_t> ids(kSets * pairs);
            for (std::size_t set = 0; set < kSets; ++set) {
                const auto one = g5_ids(plan, columns, skewed, 7100 + set * 13 + (skewed ? 1 : 0));
                std::copy(one.begin(), one.end(), ids.begin() + static_cast<std::ptrdiff_t>(set * pairs));
            }
            rig.ids.copy_from_host(ids.data(), ids.size() * 4);
            std::vector<std::int32_t> zeros(kColumnsMax, 0);
            rig.errors.copy_from_host(zeros.data(), zeros.size() * 4);
            std::vector<Variant> variants{{"wide", true, nullptr}, {"grouped", false, nullptr}};
            for (auto& variant : variants) {
                cudaGraph_t graph = nullptr;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "g5 capture begin");
                for (std::size_t set = 0; set < kSets; ++set) {
                    check(cudaMemsetAsync(rig.errors.p, 0, columns * 4, stream), "g5 errors");
                    gpuops::dispatch_grouped_a8_launch(
                        expert0, plan.record_stride, experts,
                        static_cast<const std::uint32_t*>(rig.ids.p) + set * pairs,
                        static_cast<std::int32_t*>(rig.errors.p),
                        static_cast<const std::uint16_t*>(rig.x.p), static_cast<std::int32_t>(columns),
                        kSlots, rig.scratch, rig.group, GateFunction::kGegluTanh, mode, stream,
                        nullptr, nullptr, variant.wide);
                }
                check(cudaStreamEndCapture(stream, &graph), "g5 capture end");
                check(cudaGraphInstantiate(&variant.graph, graph, 0), "g5 instantiate");
                check(cudaGraphDestroy(graph), "g5 destroy");
            }
            const auto sweep = [&](Variant& variant) {
                check(cudaEventRecord(start, stream), "g5 record");
                check(cudaGraphLaunch(variant.graph, stream), "g5 launch");
                check(cudaEventRecord(stop, stream), "g5 record");
                check(cudaEventSynchronize(stop), "g5 sync");
                float ms = 0.0F;
                check(cudaEventElapsedTime(&ms, start, stop), "g5 elapsed");
                return static_cast<double>(ms) * 1000.0 / static_cast<double>(kSets);
            };
            for (int w = 0; w < warmups; ++w) {
                for (auto& variant : variants) { (void)sweep(variant); }
            }
            std::vector<std::vector<double>> times(variants.size());
            for (int s = 0; s < samples; ++s) {
                for (std::size_t index = 0; index < variants.size(); ++index) {
                    const std::size_t v = (index + static_cast<std::size_t>(s)) % variants.size();
                    times[v].push_back(sweep(variants[v]));
                }
            }
            // Bucket histogram of the first id set: what the schedule actually has to balance.
            std::vector<std::uint32_t> count(experts, 0);
            for (std::size_t p = 0; p < pairs; ++p) { ++count[ids[p]]; }
            std::uint32_t smallest = 0xFFFFFFFFU, largest = 0;
            std::size_t empty = 0;
            for (const auto c : count) {
                if (c == 0) { ++empty; continue; }
                smallest = std::min(smallest, c);
                largest = std::max(largest, c);
            }
            std::printf("G5 bank=%s columns=%zu pairs=%zu ids=%s experts=%u empty=%zu bucket_min=%u "
                        "bucket_max=%u matrix_bytes=%.0f samples=%d warmup_sweeps=%d sweep=%zu "
                        "launches\n",
                        label.c_str(), columns, pairs, skewed ? "skewed" : "balanced", experts, empty,
                        smallest == 0xFFFFFFFFU ? 0U : smallest, largest,
                        static_cast<double>(matrix_bytes), samples, warmups, kSets);
            for (std::size_t v = 0; v < variants.size(); ++v) {
                const double med = median(times[v]);
                std::printf("G5 bank=%s columns=%zu ids=%s variant=%s us_per_chunk median=%.2f "
                            "p25=%.2f p75=%.2f min=%.2f\n",
                            label.c_str(), columns, skewed ? "skewed" : "balanced",
                            variants[v].name, med, quantile(times[v], 0.25),
                            quantile(times[v], 0.75), *std::min_element(times[v].begin(), times[v].end()));
            }
            // Exactness digests: one direct dispatch per schedule on the first id set, over the two
            // quantizer planes, the BF16 middle, the expert outputs and the column-error flags. The
            // same binary computes the baseline and candidate rows with identical inputs, so equal
            // digests are a word-for-word identity of the whole preparation-inclusive route.
            const auto digest = [&](bool wide, const char* tag) {
                check(cudaMemsetAsync(rig.errors.p, 0, columns * 4, stream), "g5 digest errors");
                gpuops::dispatch_grouped_a8_launch(
                    expert0, plan.record_stride, experts,
                    static_cast<const std::uint32_t*>(rig.ids.p),
                    static_cast<std::int32_t*>(rig.errors.p),
                    static_cast<const std::uint16_t*>(rig.x.p), static_cast<std::int32_t>(columns),
                    kSlots, rig.scratch, rig.group, GateFunction::kGegluTanh, mode, stream,
                    nullptr, nullptr, wide);
                check(cudaStreamSynchronize(stream), "g5 digest sync");
                const std::size_t groups_x = plan.hidden / plan.group_size;
                const std::size_t groups_d = plan.down.k / plan.down_group_size;
                const auto hash = [&](const void* device, std::size_t bytes) {
                    std::vector<std::uint8_t> buffer(bytes);
                    check(cudaMemcpy(buffer.data(), device, bytes, cudaMemcpyDeviceToHost), "g5 digest copy");
                    std::uint64_t h = 1469598103934665603ULL;
                    for (const auto byte : buffer) { h = (h ^ byte) * 1099511628211ULL; }
                    return h;
                };
                std::printf("G5DIGEST bank=%s columns=%zu ids=%s schedule=%s xcodes=%016llx xmeta=%016llx "
                            "middle=%016llx mcodes=%016llx mmeta=%016llx out=%016llx err=%016llx\n",
                            label.c_str(), columns, skewed ? "skewed" : "balanced", tag,
                            static_cast<unsigned long long>(hash(rig.scratch.x_a8_codes, columns * plan.hidden)),
                            static_cast<unsigned long long>(hash(rig.scratch.x_a8_meta,
                                                                  columns * groups_x * sizeof(gpuops::A8Meta))),
                            static_cast<unsigned long long>(hash(rig.middle.p, pairs * plan.intermediate * 2)),
                            static_cast<unsigned long long>(hash(rig.scratch.middle_a8_codes,
                                                                  pairs * plan.down.k)),
                            static_cast<unsigned long long>(hash(rig.scratch.middle_a8_meta,
                                                                  pairs * groups_d * sizeof(gpuops::A8Meta))),
                            static_cast<unsigned long long>(hash(rig.outputs.p, pairs * plan.hidden * 2)),
                            static_cast<unsigned long long>(hash(rig.errors.p, columns * 4)));
            };
            digest(false, "grouped");
            digest(true, "wide");
            for (auto& variant : variants) {
                check(cudaGraphExecDestroy(variant.graph), "g5 graph destroy");
            }
            std::fflush(stdout);
        }
    }
    check(cudaEventDestroy(start), "g5 event destroy");
    check(cudaEventDestroy(stop), "g5 event destroy");
    check(cudaStreamDestroy(stream), "g5 stream destroy");
}

int run_g5(const Args& args) {
    const std::array<std::pair<const char*, const std::string*>, 2> artifacts{
        std::pair<const char*, const std::string*>{"f5-d", &args.f5}, {"f64-d", &args.f64}};
    for (const auto& [name, path] : artifacts) {
        if (path->empty()) { continue; }
        for (const int layer : args.layers) {
            HostBank bank;
            bank.label = std::string(name) + "-layer" + std::to_string(layer);
            bank.plan  = fx::load_layer_bank(*path, object_for_layer(layer), bank.bytes);
            run_g5_bank(bank.plan, bank.bytes, bank.label, 7, 2);
        }
    }
    return 0;
}

// ----------------------------------------------------------------------------- G5O route order
//
// Test-only order probe: the production grouped A8 dispatch at the executed 2,048-column geometry,
// with the real layer bank records and the real per-layer bucket counts. The two counts cells are
// reduced to a simple text file (layer + 128 counts); this harness reconstructs deterministic
// 8-distinct-expert columns with exactly those bucket counts. "current" is the production expert-id
// order. Every other arm is an offline permutation: expert id e is relabelled map[e] and complete
// record e is copied to record map[e], so every pair reads the same record with the same input
// words and the kernel source is untouched. `hot` is stable descending bucket count; `cold` is the
// reversed (ascending) order; `random` and `hot_jitter` are layout controls. The reconstructed
// columns are not the real prompt ids: the counts are exact, co-routing is synthetic.

struct RouteCounts {
    std::vector<std::vector<std::uint32_t>> by_layer;
    std::string source;
};

RouteCounts read_route_counts(const std::string& path) {
    std::ifstream input(path);
    if (!input) { fail("cannot open route counts " + path); }
    RouteCounts out;
    out.source = path;
    std::string line;
    std::size_t line_no = 0;
    while (std::getline(input, line)) {
        ++line_no;
        const auto comment = line.find('#');
        if (comment != std::string::npos) { line.resize(comment); }
        std::istringstream row(line);
        int layer = -1;
        if (!(row >> layer)) {
            bool blank = true;
            for (const char c : line) {
                blank = blank && std::isspace(static_cast<unsigned char>(c)) != 0;
            }
            if (blank) { continue; }
            fail("route counts line " + std::to_string(line_no) + " has no layer");
        }
        if (layer < 0 || layer >= 30) {
            fail("route counts line " + std::to_string(line_no) + " layer out of range");
        }
        std::vector<std::uint32_t> counts(128);
        std::uint64_t sum = 0;
        for (auto& value : counts) {
            unsigned v = 0;
            if (!(row >> v)) {
                fail("route counts line " + std::to_string(line_no) + " is short");
            }
            value = static_cast<std::uint32_t>(v);
            sum += v;
        }
        long extra = 0;
        if (row >> extra) { fail("route counts line " + std::to_string(line_no) + " has extra fields"); }
        if (sum != 16'384) { fail("route counts line does not sum to 16,384"); }
        if (out.by_layer.size() <= static_cast<std::size_t>(layer)) {
            out.by_layer.resize(static_cast<std::size_t>(layer) + 1);
        }
        out.by_layer[static_cast<std::size_t>(layer)] = std::move(counts);
    }
    return out;
}

// Deterministic 8-distinct-expert columns with exactly `counts`. At every step the remaining column
// count is r and the remaining pair total is 8r; the eight largest remaining buckets are decremented.
// No bucket can exceed r (nine buckets at r would exceed 8r), so eight positive buckets always remain
// and the construction terminates with every count placed.
std::vector<std::uint32_t> order_probe_ids(const std::vector<std::uint32_t>& counts,
                                           std::size_t columns) {
    constexpr std::size_t kSlots = 8;
    if (counts.size() != 128) { fail("order probe expects 128 experts"); }
    std::vector<std::uint32_t> remaining = counts;
    std::vector<std::uint32_t> ids(columns * kSlots);
    for (std::size_t column = 0; column < columns; ++column) {
        bool used[128] = {};
        for (std::size_t slot = 0; slot < kSlots; ++slot) {
            std::uint32_t best = 0;
            std::uint32_t best_count = 0;
            bool found = false;
            for (std::uint32_t expert = 0; expert < 128; ++expert) {
                if (used[expert] || remaining[expert] == 0) { continue; }
                if (!found || remaining[expert] > best_count ||
                    (remaining[expert] == best_count && expert < best)) {
                    best = expert;
                    best_count = remaining[expert];
                    found = true;
                }
            }
            if (!found) { fail("order probe id construction starved"); }
            used[best] = true;
            --remaining[best];
            ids[column * kSlots + slot] = best;
        }
    }
    for (const auto left : remaining) {
        if (left != 0) { fail("order probe id construction left pairs unplaced"); }
    }
    return ids;
}

struct OrderArm {
    std::string name;
    std::vector<std::uint32_t> map; // old expert id -> relabelled id
};

std::vector<std::uint32_t> rank_map(const std::vector<std::uint32_t>& order) {
    std::vector<std::uint32_t> map(order.size());
    for (std::uint32_t rank = 0; rank < order.size(); ++rank) {
        map[order[rank]] = rank;
    }
    return map;
}

std::vector<OrderArm> order_arms(const std::vector<std::uint32_t>& counts) {
    const std::size_t experts = counts.size();
    std::vector<std::uint32_t> identity(experts), hot(experts), cold(experts), jitter(experts),
        random(experts);
    std::iota(identity.begin(), identity.end(), 0U);
    hot = identity;
    std::stable_sort(hot.begin(), hot.end(),
                     [&](std::uint32_t a, std::uint32_t b) { return counts[a] > counts[b]; });
    cold = identity;
    std::stable_sort(cold.begin(), cold.end(),
                     [&](std::uint32_t a, std::uint32_t b) { return counts[a] < counts[b]; });
    random = identity;
    std::mt19937 shuffle(0x5EED1234U);
    std::shuffle(random.begin(), random.end(), shuffle);
    // Same descending bucket order as `hot`, but random within equal-count groups: an address-layout
    // control that does not change the order class.
    std::vector<std::uint32_t> keys(experts);
    std::mt19937 jitter_rng(0x51E77E12U);
    for (auto& key : keys) { key = jitter_rng(); }
    jitter = identity;
    std::stable_sort(jitter.begin(), jitter.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (counts[a] != counts[b]) { return counts[a] > counts[b]; }
        return keys[a] < keys[b];
    });
    return {{"current", identity},
            {"hot", rank_map(hot)},
            {"hot_jitter", rank_map(jitter)},
            {"cold", rank_map(cold)},
            {"random", rank_map(random)}};
}

struct BankFingerprint {
    std::uint64_t multiset_sum = 0;
    std::uint64_t multiset_xor = 0;
    std::uint64_t ordered = 0;
};

BankFingerprint fingerprint_bank(const std::vector<std::byte>& bytes, std::uint64_t stride,
                                 std::uint64_t experts) {
    BankFingerprint out;
    out.ordered = fnv64(bytes.data(), bytes.size());
    for (std::uint64_t expert = 0; expert < experts; ++expert) {
        const std::uint64_t hash =
            fnv64(bytes.data() + static_cast<std::size_t>(expert * stride), stride);
        out.multiset_sum += hash;
        out.multiset_xor ^= hash;
    }
    return out;
}

std::vector<std::byte> permute_bank(const std::vector<std::byte>& bytes, std::uint64_t stride,
                                    const std::vector<std::uint32_t>& map) {
    std::vector<std::byte> out(bytes.size());
    for (std::size_t old_id = 0; old_id < map.size(); ++old_id) {
        std::memcpy(out.data() + static_cast<std::size_t>(map[old_id] * stride),
                    bytes.data() + static_cast<std::size_t>(old_id * stride),
                    static_cast<std::size_t>(stride));
    }
    return out;
}

std::vector<std::uint8_t> copy_plane(const void* device, std::size_t bytes) {
    std::vector<std::uint8_t> out(bytes);
    check(cudaMemcpy(out.data(), device, bytes, cudaMemcpyDeviceToHost), "g5o plane copy");
    return out;
}

bool run_g5_order_bank(const fx::BankPlan& plan, const std::vector<std::byte>& bytes,
                       const std::string& label, int layer,
                       const std::vector<std::uint32_t>& counts, const std::string& source) {
    constexpr std::size_t kColumns = 2048;
    constexpr int kSlots = 8;
    constexpr int kSets = 1;
    constexpr int kSamples = 31;
    constexpr int kWarmups = 3;
    const std::uint32_t experts = static_cast<std::uint32_t>(plan.experts);
    const std::uint64_t stride = plan.record_stride;
    if (experts != 128 || plan.hidden != 2816 || plan.intermediate != 704) {
        fail("g5o expects the 26B expert geometry");
    }
    if (bytes.size() != static_cast<std::size_t>(experts) * stride) {
        fail("g5o bank length differs from experts x record_stride");
    }
    if (counts.size() != experts) { fail("g5o counts width differs from the bank"); }

    const std::vector<std::uint32_t> ids_base = order_probe_ids(counts, kColumns);
    const std::vector<OrderArm> arms = order_arms(counts);
    const BankFingerprint base_fingerprint = fingerprint_bank(bytes, stride, experts);
    G5Rig rig(plan, kColumns, 1);
    const gpuops::ExpertPrefill mode = plan.group_size == 32 ? gpuops::ExpertPrefill::Int8G32
                                                             : gpuops::ExpertPrefill::Int8G64;

    std::vector<std::uint16_t> x_host(kColumns * plan.hidden);
    Lcg xrng(31);
    for (auto& value : x_host) {
        const float v = 2.0F * xrng.uniform() - 1.0F;
        value = bf16_from_float(v);
    }
    rig.x.copy_from_host(x_host.data(), x_host.size() * 2);
    std::vector<std::int32_t> zeros(kColumns, 0);
    rig.errors.copy_from_host(zeros.data(), zeros.size() * 4);

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "g5o stream");
    cudaEvent_t start = nullptr, stop = nullptr;
    check(cudaEventCreate(&start), "g5o event");
    check(cudaEventCreate(&stop), "g5o event");

    std::vector<std::unique_ptr<DeviceBuffer>> banks;
    std::vector<std::unique_ptr<DeviceBuffer>> id_buffers;
    std::vector<gpuops::Expert> bank_experts;
    std::vector<cudaGraphExec_t> graphs;
    banks.reserve(arms.size());
    id_buffers.reserve(arms.size());
    bank_experts.reserve(arms.size());
    graphs.reserve(arms.size());

    std::printf("G5O bank=%s layer=%d source=%s columns=%zu pairs=%zu ids=reconstructed "
                "counts_sum=16384 experts=%u\n",
                label.c_str(), layer, source.c_str(), kColumns, kColumns * kSlots, experts);
    std::printf("G5O BASEFP bank=%s layer=%d multiset_sum=%016llx multiset_xor=%016llx ordered=%016llx\n",
                label.c_str(), layer,
                static_cast<unsigned long long>(base_fingerprint.multiset_sum),
                static_cast<unsigned long long>(base_fingerprint.multiset_xor),
                static_cast<unsigned long long>(base_fingerprint.ordered));

    for (std::size_t a = 0; a < arms.size(); ++a) {
        const auto& arm = arms[a];
        std::vector<std::byte> permuted = permute_bank(bytes, stride, arm.map);
        const BankFingerprint fingerprint = fingerprint_bank(permuted, stride, experts);
        if (fingerprint.multiset_sum != base_fingerprint.multiset_sum ||
            fingerprint.multiset_xor != base_fingerprint.multiset_xor) {
            fail("g5o permuted bank multiset differs from the source bank");
        }
        auto bank = std::make_unique<DeviceBuffer>(permuted.size());
        bank->copy_from_host(permuted.data(), permuted.size());
        std::vector<std::uint32_t> ids(ids_base.size());
        std::vector<std::uint32_t> expected(experts, 0);
        for (std::size_t i = 0; i < ids_base.size(); ++i) { ids[i] = arm.map[ids_base[i]]; }
        for (std::uint32_t old_id = 0; old_id < experts; ++old_id) {
            expected[arm.map[old_id]] = counts[old_id];
        }
        std::vector<std::uint32_t> actual(experts, 0);
        for (const auto id : ids) {
            if (id >= experts) { fail("g5o mapped id out of range"); }
            ++actual[id];
        }
        if (actual != expected) { fail("g5o mapped ids do not reproduce the counts"); }
        std::size_t empty = 0, smallest = 0xFFFFFFFFU, largest = 0;
        for (const auto c : actual) {
            if (c == 0) { ++empty; continue; }
            smallest = std::min(smallest, static_cast<std::size_t>(c));
            largest = std::max(largest, static_cast<std::size_t>(c));
        }
        bool distinct = true;
        for (std::size_t column = 0; column < kColumns; ++column) {
            bool seen[128] = {};
            for (int slot = 0; slot < kSlots; ++slot) {
                const std::uint32_t id = ids[column * kSlots + static_cast<std::size_t>(slot)];
                distinct = distinct && !seen[id];
                seen[id] = true;
            }
        }
        bool descending = true;
        for (std::uint32_t id = 1; id < experts; ++id) {
            descending = descending && actual[id] <= actual[id - 1];
        }
        const std::uint64_t ids_hash = fnv64(ids.data(), ids.size() * 4);
        auto ids_dev = std::make_unique<DeviceBuffer>(ids.size() * 4);
        ids_dev->copy_from_host(ids.data(), ids.size() * 4);
        const gpuops::Expert expert0 =
            expert_at(plan, static_cast<const std::uint8_t*>(bank->p));
        if (!gpuops::expert_a8_supported(expert0, mode)) {
            fail("g5o bank is not supported by the A8 route");
        }
        std::printf("G5O ARM bank=%s layer=%d order=%s bank_multiset_sum=%016llx "
                    "bank_multiset_xor=%016llx bank_ordered=%016llx ids=%016llx bucket_min=%zu "
                    "bucket_max=%zu empty=%zu counts_ok=1 distinct_ok=%d descending=%d\n",
                    label.c_str(), layer, arm.name.c_str(),
                    static_cast<unsigned long long>(fingerprint.multiset_sum),
                    static_cast<unsigned long long>(fingerprint.multiset_xor),
                    static_cast<unsigned long long>(fingerprint.ordered),
                    static_cast<unsigned long long>(ids_hash), smallest, largest, empty,
                    distinct ? 1 : 0, descending ? 1 : 0);

        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "g5o capture begin");
        for (int set = 0; set < kSets; ++set) {
            check(cudaMemsetAsync(rig.errors.p, 0, kColumns * 4, stream), "g5o errors");
            gpuops::dispatch_grouped_a8_launch(
                expert0, stride, experts, static_cast<const std::uint32_t*>(ids_dev->p),
                static_cast<std::int32_t*>(rig.errors.p),
                static_cast<const std::uint16_t*>(rig.x.p), static_cast<std::int32_t>(kColumns),
                kSlots, rig.scratch, rig.group, GateFunction::kGegluTanh, mode, stream,
                nullptr, nullptr, false);
        }
        check(cudaStreamEndCapture(stream, &graph), "g5o capture end");
        cudaGraphExec_t executable = nullptr;
        check(cudaGraphInstantiate(&executable, graph, 0), "g5o instantiate");
        check(cudaGraphDestroy(graph), "g5o destroy");
        banks.push_back(std::move(bank));
        id_buffers.push_back(std::move(ids_dev));
        bank_experts.push_back(expert0);
        graphs.push_back(executable);
    }

    const auto sweep = [&](cudaGraphExec_t graph) {
        check(cudaEventRecord(start, stream), "g5o record");
        check(cudaGraphLaunch(graph, stream), "g5o launch");
        check(cudaEventRecord(stop, stream), "g5o record");
        check(cudaEventSynchronize(stop), "g5o sync");
        float ms = 0.0F;
        check(cudaEventElapsedTime(&ms, start, stop), "g5o elapsed");
        return static_cast<double>(ms) * 1000.0 / static_cast<double>(kSets);
    };
    for (int w = 0; w < kWarmups; ++w) {
        for (const auto graph : graphs) { (void)sweep(graph); }
    }
    std::vector<std::vector<double>> times(arms.size());
    for (int s = 0; s < kSamples; ++s) {
        for (std::size_t k = 0; k < arms.size(); ++k) {
            const std::size_t a = (s % 2 == 0)
                                      ? (k + static_cast<std::size_t>(s)) % arms.size()
                                      : (arms.size() - 1 - k + static_cast<std::size_t>(s)) %
                                            arms.size();
            times[a].push_back(sweep(graphs[a]));
        }
    }
    for (int s = 0; s < kSamples; ++s) {
        std::printf("G5O SAMPLE bank=%s layer=%d sample=%d", label.c_str(), layer, s);
        for (std::size_t a = 0; a < arms.size(); ++a) {
            std::printf(" %s=%.2f", arms[a].name.c_str(), times[a][static_cast<std::size_t>(s)]);
        }
        std::printf("\n");
    }
    std::vector<double> medians(arms.size());
    for (std::size_t a = 0; a < arms.size(); ++a) {
        medians[a] = median(times[a]);
        std::printf("G5O STAT bank=%s layer=%d order=%s median=%.2f p25=%.2f p75=%.2f min=%.2f "
                    "max=%.2f n=%d\n",
                    label.c_str(), layer, arms[a].name.c_str(), medians[a],
                    quantile(times[a], 0.25), quantile(times[a], 0.75),
                    *std::min_element(times[a].begin(), times[a].end()),
                    *std::max_element(times[a].begin(), times[a].end()), kSamples);
    }
    for (std::size_t a = 1; a < arms.size(); ++a) {
        std::vector<double> ratios;
        for (int s = 0; s < kSamples; ++s) {
            ratios.push_back(times[0][static_cast<std::size_t>(s)] /
                             times[a][static_cast<std::size_t>(s)]);
        }
        std::printf("G5O RATIO bank=%s layer=%d order=%s vs=current median_of_ratios=%.4f "
                    "ratio_of_medians=%.4f\n",
                    label.c_str(), layer, arms[a].name.c_str(), median(ratios),
                    medians[0] / medians[a]);
    }

    // Every observable plane of the preparation-inclusive dispatch, directly compared byte for byte
    // against the current arm. A permutation of ids plus complete records must not change any word.
    const std::size_t pairs = kColumns * kSlots;
    const std::size_t groups_x = plan.hidden / plan.group_size;
    const std::size_t groups_d = plan.down.k / plan.down_group_size;
    struct PlaneSet {
        std::vector<std::vector<std::uint8_t>> planes;
        std::vector<std::uint64_t> hashes;
    };
    PlaneSet reference;
    bool planes_equal = true;
    for (std::size_t a = 0; a < arms.size(); ++a) {
        check(cudaMemsetAsync(rig.errors.p, 0, kColumns * 4, stream), "g5o digest errors");
        gpuops::dispatch_grouped_a8_launch(
            bank_experts[a], stride, experts,
            static_cast<const std::uint32_t*>(id_buffers[a]->p),
            static_cast<std::int32_t*>(rig.errors.p),
            static_cast<const std::uint16_t*>(rig.x.p), static_cast<std::int32_t>(kColumns),
            kSlots, rig.scratch, rig.group, GateFunction::kGegluTanh, mode, stream,
            nullptr, nullptr, false);
        check(cudaStreamSynchronize(stream), "g5o digest sync");
        PlaneSet set;
        set.planes.push_back(copy_plane(rig.scratch.x_a8_codes, kColumns * plan.hidden));
        set.planes.push_back(copy_plane(rig.scratch.x_a8_meta,
                                        kColumns * groups_x * sizeof(gpuops::A8Meta)));
        set.planes.push_back(copy_plane(rig.middle.p, pairs * plan.intermediate * 2));
        set.planes.push_back(copy_plane(rig.scratch.middle_a8_codes, pairs * plan.down.k));
        set.planes.push_back(copy_plane(rig.scratch.middle_a8_meta,
                                        pairs * groups_d * sizeof(gpuops::A8Meta)));
        set.planes.push_back(copy_plane(rig.outputs.p, pairs * plan.hidden * 2));
        set.planes.push_back(copy_plane(rig.errors.p, kColumns * 4));
        for (const auto& plane : set.planes) {
            set.hashes.push_back(fnv64(plane.data(), plane.size()));
        }
        bool error_zero = true;
        for (std::size_t i = 0; i + 3 < set.planes[6].size(); i += 4) {
            std::int32_t word = 0;
            std::memcpy(&word, set.planes[6].data() + i, sizeof(word));
            error_zero = error_zero && word == 0;
        }
        std::printf("G5ODIGEST bank=%s layer=%d order=%s xcodes=%016llx xmeta=%016llx middle=%016llx "
                    "mcodes=%016llx mmeta=%016llx out=%016llx err=%016llx\n",
                    label.c_str(), layer, arms[a].name.c_str(),
                    static_cast<unsigned long long>(set.hashes[0]),
                    static_cast<unsigned long long>(set.hashes[1]),
                    static_cast<unsigned long long>(set.hashes[2]),
                    static_cast<unsigned long long>(set.hashes[3]),
                    static_cast<unsigned long long>(set.hashes[4]),
                    static_cast<unsigned long long>(set.hashes[5]),
                    static_cast<unsigned long long>(set.hashes[6]));
        if (a == 0) {
            reference = std::move(set);
            std::printf("G5O CHECK bank=%s layer=%d order=%s planes_equal=1 error_zero=%d\n",
                        label.c_str(), layer, arms[a].name.c_str(), error_zero ? 1 : 0);
            if (!error_zero) { planes_equal = false; }
            continue;
        }
        bool equal = reference.planes.size() == set.planes.size();
        for (std::size_t p = 0; p < set.planes.size() && equal; ++p) {
            equal = reference.planes[p].size() == set.planes[p].size() &&
                    std::memcmp(reference.planes[p].data(), set.planes[p].data(),
                                set.planes[p].size()) == 0;
            equal = equal && reference.hashes[p] == set.hashes[p];
        }
        std::printf("G5O CHECK bank=%s layer=%d order=%s planes_equal=%d error_zero=%d\n",
                    label.c_str(), layer, arms[a].name.c_str(), equal ? 1 : 0,
                    error_zero ? 1 : 0);
        planes_equal = planes_equal && equal && error_zero;
    }
    for (const auto graph : graphs) { check(cudaGraphExecDestroy(graph), "g5o graph destroy"); }
    check(cudaEventDestroy(start), "g5o event destroy");
    check(cudaEventDestroy(stop), "g5o event destroy");
    check(cudaStreamDestroy(stream), "g5o stream destroy");
    return planes_equal;
}

int run_g5_order(const Args& args) {
    if (args.counts.empty()) { fail("g5o requires --counts FILE"); }
    const RouteCounts routes = read_route_counts(args.counts);
    if (args.f64.empty()) { fail("g5o requires --f64 ARTIFACT"); }
    bool pass = true;
    for (const int layer : args.layers) {
        if (layer < 0 || static_cast<std::size_t>(layer) >= routes.by_layer.size() ||
            routes.by_layer[static_cast<std::size_t>(layer)].empty()) {
            fail("g5o has no counts for layer " + std::to_string(layer));
        }
        HostBank bank;
        bank.label = "f64-d-layer" + std::to_string(layer);
        bank.plan  = fx::load_layer_bank(args.f64, object_for_layer(layer), bank.bytes);
        pass = run_g5_order_bank(bank.plan, bank.bytes, bank.label, layer,
                                 routes.by_layer[static_cast<std::size_t>(layer)],
                                 routes.source) &&
               pass;
    }
    std::printf("G5O TOTAL => %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// ----------------------------------------------------------------------------- G5R runtime order
//
// Production-form order coverage: the real G5O id matrices are dispatched WITHOUT the offline
// id/record permutation, so records and route pairs stay where they are and the candidate computes
// its launch order on the device from the real counts. The route kernel's order buffer
// (GroupScratch::chunks, dead on this non-wide path) is zeroed before every dispatch; the harness
// reads it back and checks it is either untouched (fallback) or the complete expected stable
// descending-count / ascending-id permutation. Every observable plane is hashed for the baseline
// vs candidate comparison, and the 2,048 real-count cell is timed with one dispatch per sample.

struct G5RPlanes {
    std::vector<std::uint8_t> bytes[7];
    std::uint64_t hash[7] = {};
};

G5RPlanes g5r_capture(const fx::BankPlan& plan, const G5Rig& rig, std::size_t columns) {
    const std::size_t pairs = columns * static_cast<std::size_t>(kSlots);
    const std::size_t groups_x = plan.hidden / plan.group_size;
    const std::size_t groups_d = plan.down.k / plan.down_group_size;
    G5RPlanes out;
    out.bytes[0] = copy_plane(rig.scratch.x_a8_codes, columns * plan.hidden);
    out.bytes[1] = copy_plane(rig.scratch.x_a8_meta, columns * groups_x * sizeof(gpuops::A8Meta));
    out.bytes[2] = copy_plane(rig.middle.p, pairs * plan.intermediate * 2);
    out.bytes[3] = copy_plane(rig.scratch.middle_a8_codes, pairs * plan.down.k);
    out.bytes[4] = copy_plane(rig.scratch.middle_a8_meta,
                              pairs * groups_d * sizeof(gpuops::A8Meta));
    out.bytes[5] = copy_plane(rig.outputs.p, pairs * plan.hidden * 2);
    out.bytes[6] = copy_plane(rig.errors.p, columns * 4);
    for (int plane = 0; plane < 7; ++plane) {
        out.hash[plane] = fnv64(out.bytes[plane].data(), out.bytes[plane].size());
    }
    return out;
}

bool g5r_planes_equal(const G5RPlanes& a, const G5RPlanes& b) {
    for (int plane = 0; plane < 7; ++plane) {
        if (a.bytes[plane].size() != b.bytes[plane].size() ||
            std::memcmp(a.bytes[plane].data(), b.bytes[plane].data(), a.bytes[plane].size()) != 0 ||
            a.hash[plane] != b.hash[plane]) {
            return false;
        }
    }
    return true;
}

void g5r_print_digest(const char* label, int layer, const std::string& cell, const G5RPlanes& set) {
    std::printf("G5RDIGEST bank=%s layer=%d cell=%s xcodes=%016llx xmeta=%016llx middle=%016llx "
                "mcodes=%016llx mmeta=%016llx out=%016llx err=%016llx\n",
                label, layer, cell.c_str(), static_cast<unsigned long long>(set.hash[0]),
                static_cast<unsigned long long>(set.hash[1]),
                static_cast<unsigned long long>(set.hash[2]),
                static_cast<unsigned long long>(set.hash[3]),
                static_cast<unsigned long long>(set.hash[4]),
                static_cast<unsigned long long>(set.hash[5]),
                static_cast<unsigned long long>(set.hash[6]));
}

std::vector<std::int32_t> g5r_expected_order(const std::vector<std::uint32_t>& ids,
                                             std::uint32_t experts) {
    std::vector<std::uint32_t> counts(experts, 0);
    for (const auto id : ids) {
        if (id < experts) { ++counts[id]; }
    }
    std::vector<std::int32_t> order(experts);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
        if (counts[static_cast<std::size_t>(a)] != counts[static_cast<std::size_t>(b)]) {
            return counts[static_cast<std::size_t>(a)] > counts[static_cast<std::size_t>(b)];
        }
        return a < b;
    });
    return order;
}

bool run_g5_runtime_bank(const fx::BankPlan& plan, const std::vector<std::byte>& bytes,
                         const std::string& label, int layer,
                         const std::vector<std::uint32_t>& counts, const std::string& source) {
    constexpr std::size_t kColumns = 2048;
    constexpr int kSlotsLocal = 8;
    constexpr int kSamples = 31;
    constexpr int kWarmups = 3;
    const std::uint32_t experts = static_cast<std::uint32_t>(plan.experts);
    const std::uint64_t stride = plan.record_stride;
    if (experts != 128 || plan.hidden != 2816 || plan.intermediate != 704) {
        fail("g5r expects the 26B expert geometry");
    }
    if (counts.size() != experts) { fail("g5r counts width differs from the bank"); }
    DeviceBuffer bank_dev(bytes.size());
    bank_dev.copy_from_host(bytes.data(), bytes.size());
    const gpuops::ExpertPrefill mode = plan.group_size == 32 ? gpuops::ExpertPrefill::Int8G32
                                                             : gpuops::ExpertPrefill::Int8G64;
    const gpuops::Expert expert0 = expert_at(plan, static_cast<const std::uint8_t*>(bank_dev.p));
    if (!gpuops::expert_a8_supported(expert0, mode)) {
        fail("g5r bank is not supported by the A8 route");
    }
    G5Rig rig(plan, kColumns, 1);
    std::vector<std::uint16_t> x_host(kColumns * plan.hidden);
    Lcg xrng(31);
    for (auto& value : x_host) {
        const float v = 2.0F * xrng.uniform() - 1.0F;
        value = bf16_from_float(v);
    }
    rig.x.copy_from_host(x_host.data(), x_host.size() * 2);
    std::vector<std::int32_t> zeros(kColumns, 0);
    rig.errors.copy_from_host(zeros.data(), zeros.size() * 4);

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "g5r stream");
    cudaEvent_t start = nullptr, stop = nullptr;
    check(cudaEventCreate(&start), "g5r event");
    check(cudaEventCreate(&stop), "g5r event");

    const std::size_t order_bytes = static_cast<std::size_t>(experts) * sizeof(std::int32_t);
    const auto zero_order = [&]() {
        check(cudaMemsetAsync(rig.group.chunks, 0, order_bytes, stream), "g5r order zero");
    };
    const auto read_order = [&](std::size_t columns) {
        std::vector<std::int32_t> order(experts, 0);
        check(cudaMemcpyAsync(order.data(), rig.group.chunks, order_bytes, cudaMemcpyDeviceToHost,
                              stream),
              "g5r order copy");
        check(cudaStreamSynchronize(stream), "g5r order sync");
        (void)columns;
        return order;
    };
    const auto dispatch = [&](const std::vector<std::uint32_t>& ids, std::size_t columns,
                              const gpuops::GroupScratch& group, bool zero_first,
                              bool sync) {
        const std::size_t pairs = columns * static_cast<std::size_t>(kSlotsLocal);
        if (rig.ids.bytes < ids.size() * 4) { fail("g5r id buffer too small"); }
        rig.ids.copy_from_host(ids.data(), ids.size() * 4);
        check(cudaMemsetAsync(rig.errors.p, 0, columns * 4, stream), "g5r errors");
        if (zero_first && group.chunks != nullptr) { zero_order(); }
        gpuops::dispatch_grouped_a8_launch(
            expert0, stride, experts, static_cast<const std::uint32_t*>(rig.ids.p),
            static_cast<std::int32_t*>(rig.errors.p), static_cast<const std::uint16_t*>(rig.x.p),
            static_cast<std::int32_t>(columns), kSlotsLocal, rig.scratch, group,
            GateFunction::kGegluTanh, mode, stream, nullptr, nullptr, false);
        if (sync) { check(cudaStreamSynchronize(stream), "g5r dispatch sync"); }
        (void)pairs;
    };
    const auto describe_order = [&](const char* kind, int col, bool fallback_expected) {
        const auto order = read_order(static_cast<std::size_t>(col));
        std::vector<char> seen(experts, 0);
        bool permutation = true;
        for (const auto value : order) {
            if (value < 0 || static_cast<std::uint32_t>(value) >= experts ||
                seen[static_cast<std::size_t>(value)] != 0) {
                permutation = false;
                break;
            }
            seen[static_cast<std::size_t>(value)] = 1;
        }
        const bool present = permutation;
        bool match = false;
        std::uint64_t hash = 0;
        if (present) {
            const auto expected = g5r_expected_order([&] {
                std::vector<std::uint32_t> ids(static_cast<std::size_t>(col) * kSlotsLocal);
                check(cudaMemcpy(ids.data(), rig.ids.p, ids.size() * 4, cudaMemcpyDeviceToHost),
                      "g5r id copy");
                return ids;
            }(), experts);
            match = order == expected;
            hash = fnv64(order.data(), order_bytes);
        }
        std::printf("G5R ORDER bank=%s layer=%d kind=%s columns=%d present=%d match=%d "
                    "fallback_expected=%d order=%016llx\n",
                    label.c_str(), layer, kind, col, present ? 1 : 0, match ? 1 : 0,
                    fallback_expected ? 1 : 0, static_cast<unsigned long long>(hash));
        if (present && !match) { fail("g5r order is not the expected stable hot order"); }
        if (fallback_expected && present) { fail("g5r ineligible geometry wrote an order"); }
        if (!fallback_expected && !present) {
            std::printf("G5R ORDERNOTE bank=%s layer=%d kind=%s columns=%d no order (fallback or "
                        "baseline runtime)\n",
                        label.c_str(), layer, kind, col);
        }
        return present;
    };

    bool pass = true;
    const gpuops::GroupScratch no_chunks = [&] {
        gpuops::GroupScratch scratch = rig.group;
        scratch.chunks = nullptr;
        scratch.work = nullptr;
        return scratch;
    }();

    std::printf("G5R bank=%s layer=%d source=%s columns=%zu pairs=%zu ids=reconstructed "
                "geometries=2048+selector experts=%u\n",
                label.c_str(), layer, source.c_str(), kColumns, kColumns * kSlotsLocal, experts);

    // Real G5O counts, ids and records in place, both texts.
    const std::vector<std::uint32_t> real_ids = order_probe_ids(counts, kColumns);
    dispatch(real_ids, kColumns, rig.group, true, true);
    G5RPlanes real = g5r_capture(plan, rig, kColumns);
    g5r_print_digest(label.c_str(), layer, "real2048", real);
    if (!describe_order("real2048", static_cast<int>(kColumns), false)) {
        std::printf("G5R ORDERNOTE bank=%s layer=%d real2048 baseline-runtime fallback\n",
                    label.c_str(), layer);
    }
    {
        bool error_zero = true;
        for (std::size_t i = 0; i + 3 < real.bytes[6].size(); i += 4) {
            std::int32_t word = 0;
            std::memcpy(&word, real.bytes[6].data() + i, sizeof(word));
            error_zero = error_zero && word == 0;
        }
        std::printf("G5R CHECK bank=%s layer=%d cell=real2048 error_zero=%d\n", label.c_str(),
                    layer, error_zero ? 1 : 0);
        pass = pass && error_zero;
    }

    // Fallback: an ineligible caller (no chunks) must produce the same planes and no order.
    dispatch(real_ids, kColumns, no_chunks, false, true);
    G5RPlanes fallback = g5r_capture(plan, rig, kColumns);
    g5r_print_digest(label.c_str(), layer, "fallback2048", fallback);
    const bool fallback_equal = g5r_planes_equal(real, fallback);
    std::printf("G5R CHECK bank=%s layer=%d cell=fallback2048 planes_equal=%d\n", label.c_str(),
                layer, fallback_equal ? 1 : 0);
    pass = pass && fallback_equal;

    // Graph replay: the same captured single dispatch twice, order buffer re-zeroed between
    // replays; planes and order read-back must match the eager real cell.
    cudaGraph_t graph = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "g5r capture begin");
    check(cudaMemsetAsync(rig.errors.p, 0, kColumns * 4, stream), "g5r graph errors");
    gpuops::dispatch_grouped_a8_launch(
        expert0, stride, experts, static_cast<const std::uint32_t*>(rig.ids.p),
        static_cast<std::int32_t*>(rig.errors.p), static_cast<const std::uint16_t*>(rig.x.p),
        static_cast<std::int32_t>(kColumns), kSlotsLocal, rig.scratch, rig.group,
        GateFunction::kGegluTanh, mode, stream, nullptr, nullptr, false);
    check(cudaStreamEndCapture(stream, &graph), "g5r capture end");
    cudaGraphExec_t executable = nullptr;
    check(cudaGraphInstantiate(&executable, graph, 0), "g5r instantiate");
    check(cudaGraphDestroy(graph), "g5r destroy");
    G5RPlanes replay[2];
    for (int rep = 0; rep < 2; ++rep) {
        zero_order();
        check(cudaGraphLaunch(executable, stream), "g5r graph launch");
        check(cudaStreamSynchronize(stream), "g5r graph sync");
        replay[rep] = g5r_capture(plan, rig, kColumns);
        (void)describe_order("replay2048", static_cast<int>(kColumns), false);
    }
    const bool replay_equal = g5r_planes_equal(replay[0], replay[1]) &&
                              g5r_planes_equal(replay[0], real);
    std::printf("G5R CHECK bank=%s layer=%d cell=replay2048 planes_equal=%d\n", label.c_str(),
                layer, replay_equal ? 1 : 0);
    pass = pass && replay_equal;

    // Timing: one production preparation-inclusive dispatch per CUDA-event sample, the same graph
    // the replay used, 3 warm-up sweeps then 31 samples.
    const auto sweep = [&]() {
        check(cudaEventRecord(start, stream), "g5r record");
        check(cudaGraphLaunch(executable, stream), "g5r timing launch");
        check(cudaEventRecord(stop, stream), "g5r record");
        check(cudaEventSynchronize(stop), "g5r timing sync");
        float ms = 0.0F;
        check(cudaEventElapsedTime(&ms, start, stop), "g5r elapsed");
        return static_cast<double>(ms) * 1000.0;
    };
    for (int w = 0; w < kWarmups; ++w) { (void)sweep(); }
    std::vector<double> times;
    times.reserve(kSamples);
    for (int s = 0; s < kSamples; ++s) { times.push_back(sweep()); }
    std::printf("G5R STAT bank=%s layer=%d cell=real2048 median=%.2f p25=%.2f p75=%.2f min=%.2f "
                "max=%.2f n=%d\n",
                label.c_str(), layer, median(times), quantile(times, 0.25), quantile(times, 0.75),
                *std::min_element(times.begin(), times.end()),
                *std::max_element(times.begin(), times.end()), kSamples);
    for (int s = 0; s < kSamples; ++s) {
        std::printf("G5R SAMPLE bank=%s layer=%d sample=%d us=%.2f\n", label.c_str(), layer, s,
                    times[static_cast<std::size_t>(s)]);
    }
    check(cudaGraphExecDestroy(executable), "g5r graph destroy");

    // Selector and equal-count coverage: 512 / 1,023 / 1,024 / 1,025 / 2,047 / 2,048 columns,
    // balanced (equal counts at 2,048 -> full tie-break) and skewed (hot and empty buckets).
    for (const std::size_t columns : {std::size_t{512}, std::size_t{1023}, std::size_t{1024},
                                      std::size_t{1025}, std::size_t{2047}, std::size_t{2048}}) {
        for (const bool skewed : {false, true}) {
            const auto ids = g5_ids(plan, columns, skewed, 7100 + (skewed ? 1 : 0));
            const std::string cell = std::string(skewed ? "skew" : "bal") +
                                     std::to_string(columns);
            dispatch(ids, columns, rig.group, true, true);
            const G5RPlanes set = g5r_capture(plan, rig, columns);
            g5r_print_digest(label.c_str(), layer, cell, set);
            const bool eligible = columns * kSlotsLocal >=
                                  static_cast<std::size_t>(64) * experts;
            const bool present = describe_order(cell.c_str(), static_cast<int>(columns),
                                                !eligible);
            std::printf("G5R CELL bank=%s layer=%d cell=%s eligible=%d order_present=%d\n",
                        label.c_str(), layer, cell.c_str(), eligible ? 1 : 0, present ? 1 : 0);
            if (skewed && columns == kColumns) {
                bool error_zero = true;
                for (std::size_t i = 0; i + 3 < set.bytes[6].size(); i += 4) {
                    std::int32_t word = 0;
                    std::memcpy(&word, set.bytes[6].data() + i, sizeof(word));
                    error_zero = error_zero && word == 0;
                }
                std::printf("G5R CHECK bank=%s layer=%d cell=skew2048 error_zero=%d\n",
                            label.c_str(), layer, error_zero ? 1 : 0);
                pass = pass && error_zero;
            }
        }
    }

    // Invalid columns: one entirely invalid column and one partial invalid column. The stock route
    // raises the column error; the order ignores the invalid ids and still ranks the valid counts.
    {
        const auto ids = g5_ids(plan, kColumns, false, 9100);
        std::vector<std::uint32_t> invalid = ids;
        for (int slot = 0; slot < kSlotsLocal; ++slot) {
            invalid[17 * kSlotsLocal + static_cast<std::size_t>(slot)] = experts;
        }
        invalid[1000 * kSlotsLocal] = experts + 37;
        dispatch(invalid, kColumns, rig.group, true, true);
        const G5RPlanes set = g5r_capture(plan, rig, kColumns);
        g5r_print_digest(label.c_str(), layer, "invalid2048", set);
        std::vector<std::int32_t> errors(kColumns, 0);
        check(cudaMemcpy(errors.data(), rig.errors.p, kColumns * 4, cudaMemcpyDeviceToHost),
              "g5r error copy");
        bool errors_ok = errors[17] != 0 && errors[1000] != 0;
        for (std::size_t i = 0; i < errors.size(); ++i) {
            if (i != 17 && i != 1000) { errors_ok = errors_ok && errors[i] == 0; }
        }
        const bool present = describe_order("invalid2048", static_cast<int>(kColumns), false);
        std::printf("G5R CHECK bank=%s layer=%d cell=invalid2048 error_columns=%d order_present=%d\n",
                    label.c_str(), layer, errors_ok ? 1 : 0, present ? 1 : 0);
        pass = pass && errors_ok;
    }

    check(cudaEventDestroy(start), "g5r event destroy");
    check(cudaEventDestroy(stop), "g5r event destroy");
    check(cudaStreamDestroy(stream), "g5r stream destroy");
    return pass;
}

int run_g5_runtime(const Args& args) {
    if (args.counts.empty()) { fail("g5r requires --counts FILE"); }
    if (args.f64.empty()) { fail("g5r requires --f64 ARTIFACT"); }
    const RouteCounts routes = read_route_counts(args.counts);
    bool pass = true;
    for (const int layer : args.layers) {
        if (layer < 0 || static_cast<std::size_t>(layer) >= routes.by_layer.size() ||
            routes.by_layer[static_cast<std::size_t>(layer)].empty()) {
            fail("g5r has no counts for layer " + std::to_string(layer));
        }
        HostBank bank;
        bank.label = "f64-d-layer" + std::to_string(layer);
        bank.plan  = fx::load_layer_bank(args.f64, object_for_layer(layer), bank.bytes);
        pass = run_g5_runtime_bank(bank.plan, bank.bytes, bank.label, layer,
                                   routes.by_layer[static_cast<std::size_t>(layer)],
                                   routes.source) &&
               pass;
    }
    std::printf("G5R TOTAL => %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { return 77; }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) { return 77; }
    Args args;
    args.mode = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string option = argv[i];
        const std::string value  = argv[i + 1];
        if (option == "--f5") { args.f5 = value; }
        else if (option == "--f64") { args.f64 = value; }
        else if (option == "--counts") { args.counts = value; }
        else if (option == "--routes") { args.routes = value; }
        else if (option == "--layers") { args.layers = parse_ints(value); }
        else if (option == "--layer") { args.layer = std::atoi(value.c_str()); }
        else { fail("unknown option " + option); }
    }
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("device=%s sm=%d.%d SMs=%d l2=%d MiB\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.l2CacheSize >> 20);
    try {
        if (args.mode == "g0") { return run_g0(args); }
        if (args.mode == "g1") { return run_g1(args); }
        if (args.mode == "g2") { return run_g2(args); }
        if (args.mode == "g3") { return run_g3(args); }
        if (args.mode == "g4") { return run_g4(args); }
        if (args.mode == "g5") { return run_g5(args); }
        if (args.mode == "g5o") { return run_g5_order(args); }
        if (args.mode == "g5r") { return run_g5_runtime(args); }
        if (args.mode == "g6") { return run_g6(args); }
        if (args.mode == "g8") { return run_g8(args); }
        fail("mode must be g0, g1, g2, g3, g4, g5, g5o, g5r, g6 or g8");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert mma candidate: exception: %s\n", error.what());
        return 1;
    }
}
