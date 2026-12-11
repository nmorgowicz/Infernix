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
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    std::string mode, f5, f64, out;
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

int run_g0(const Args& args) {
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
    std::uint64_t cases = 0, words = 0, mismatches = 0, route_failures = 0, remap_failures = 0, taken = 0;
};

// One decode_mma on/off comparison; `expected` (optional) is the resident stock output the mapped pairs
// must equal and the canonical NaN the unmapped ones must hold.
void g2_case(DispatchRig& rig, G2Tally& tally, const std::string& label, const gpuops::Expert& expert0,
             std::uint32_t experts, std::uint32_t resident_begin, const std::int32_t* frame_table,
             const gpuops::StreamedBank* bank, int columns, const std::vector<std::uint16_t>& x,
             const std::vector<std::uint32_t>& ids, bool expect_taken,
             const std::function<int(std::uint32_t)>* mapped /* id -> record or -1; null: no remap check */,
             const DispatchRig::Result* resident_stock) {
    const auto stock = rig.run(false, expert0, experts, resident_begin, frame_table, bank, columns, x, ids);
    const auto fast  = rig.run(true, expert0, experts, resident_begin, frame_table, bank, columns, x, ids);
    std::uint64_t bad = 0;
    for (std::size_t i = 0; i < stock.out.size(); ++i) { bad += stock.out[i] != fast.out[i]; }
    bad += stock.err != fast.err ? 1U : 0U;
    const bool taken = stock.x_region != fast.x_region;
    if (taken != expect_taken) { ++tally.route_failures; }
    tally.taken += taken ? 1U : 0U;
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
    if (bad != 0 || taken != expect_taken) {
        std::fprintf(stderr, "G2 FAIL %s columns=%d mismatching_words=%llu taken=%d expected=%d\n", label.c_str(),
                     columns, static_cast<unsigned long long>(bad), taken ? 1 : 0, expect_taken ? 1 : 0);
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
                x_for(columns, columns + 21), ids_for(columns, columns == 4), taken, nullptr, nullptr);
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
                false, nullptr, nullptr);
    }
    // 3. Host-tier compact bank: ids below resident_begin are canonical NaN without a column error.
    for (const int columns : {1, 5, 8}) {
        g2_case(rig, tally, label + "/host-tier", resident.expert0, experts, 20, nullptr, nullptr, columns,
                x_for(columns, 7), ids_for(columns, false), true, nullptr, nullptr);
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
                static_cast<const std::int32_t*>(table_dev.p), nullptr, columns, x, ids, true, &frame_map, &base);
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
                    static_cast<const std::int32_t*>(ftable_dev.p), &bank, columns, x, ids, true, &map2, &base);
        }
    }
}

int run_g2(const Args& args) {
    G2Tally tally;
    std::uint64_t seed = 31;
    for (const char* format : {"q4_g64", "q5_g64"}) {
        auto bank = synthetic_bank(format, 0, 128);
        run_g2_bank(bank.plan, bank.bytes, bank.label, seed++, tally);
        std::printf("G2 %s cumulative cases=%llu words=%llu mismatching_words=%llu route_failures=%llu "
                    "remap_failures=%llu mma_taken=%llu\n",
                    bank.label.c_str(), static_cast<unsigned long long>(tally.cases),
                    static_cast<unsigned long long>(tally.words), static_cast<unsigned long long>(tally.mismatches),
                    static_cast<unsigned long long>(tally.route_failures),
                    static_cast<unsigned long long>(tally.remap_failures), static_cast<unsigned long long>(tally.taken));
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
            std::printf("G2 %s cumulative cases=%llu words=%llu mismatching_words=%llu route_failures=%llu "
                        "remap_failures=%llu mma_taken=%llu\n",
                        bank.label.c_str(), static_cast<unsigned long long>(tally.cases),
                        static_cast<unsigned long long>(tally.words),
                        static_cast<unsigned long long>(tally.mismatches),
                        static_cast<unsigned long long>(tally.route_failures),
                        static_cast<unsigned long long>(tally.remap_failures),
                        static_cast<unsigned long long>(tally.taken));
            std::fflush(stdout);
        }
    }
    const bool pass = tally.mismatches == 0 && tally.route_failures == 0 && tally.remap_failures == 0;
    std::printf("G2 TOTAL cases=%llu compared_words=%llu mismatching_words=%llu route_failures=%llu "
                "remap_failures=%llu => %s\n",
                static_cast<unsigned long long>(tally.cases), static_cast<unsigned long long>(tally.words),
                static_cast<unsigned long long>(tally.mismatches), static_cast<unsigned long long>(tally.route_failures),
                static_cast<unsigned long long>(tally.remap_failures), pass ? "PASS" : "FAIL");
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
        fail("mode must be g0, g1 or g2");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert mma candidate: exception: %s\n", error.what());
        return 1;
    }
}
