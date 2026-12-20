// Op-level qualification of the wide-call INT8 activation route for the Gemma 4 26B-A4B routed
// experts (--gemma4-moe-prefill int8-g32|int8-g64). A synthetic gemma4_expert_rs_k64_v1 bank of a
// small geometry is built on the host, the exact grouped A16 route produces the reference, and the
// INT8 route must stay within the activation-quantization tolerance while preserving the route
// contract (zero activation -> zero, a non-finite column -> canonical NaN, an out-of-range id ->
// canonical NaN, and bit-identical A16-vs-A8 for a zero activation). CPU-only policy, GPU kernels.

#include "core/device.h"
#include "core/tensor.h"
#include "core/weight_view.h"
#include "models/gemma4/execution/gpu_expert.h"
#include "ops/common/canonical_math.h"
#include "ops/gemma4_moe/moe_block.h"
#include "ops/gemma4_moe/rowsplit_a16_expert.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
namespace gpuops = infernix::ops::gemma4_moe;
namespace canon = infernix::ops::canon;

constexpr std::int32_t kSlots = gpuops::kRouterTopK;

[[noreturn]] void fail(const std::string& detail) {
    throw std::runtime_error("expert a8: " + detail);
}

void require(bool condition, const std::string& detail) {
    if (!condition) { fail(detail); }
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        fail(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

void store_u16_le(std::byte* data, std::uint16_t word) {
    data[0] = std::byte(word & 0xFFU);
    data[1] = std::byte((word >> 8) & 0xFFU);
}

constexpr std::array<std::uint16_t, 12> kScaleWords{
    0x0001U, 0x0200U, 0x03FFU, 0x0400U, 0x0801U, 0x0C00U,
    0x1000U, 0x1401U, 0x1800U, 0x1C00U, 0x2000U, 0x2800U,
};

// Deterministic non-trivial codes and finite nonnegative scales.
std::vector<std::byte> build_bank(const Gemma4ExpertBankGeometry& geometry, std::uint32_t seed) {
    std::vector<std::byte> bank(static_cast<std::size_t>(geometry.payload_bytes()), std::byte{0});
    const auto fill = [&](std::uint64_t expert, const RowSplitMatrixPlan& plan, std::uint64_t offset,
                          std::uint32_t kind) {
        const std::uint64_t groups = plan.k / geometry.group_size;
        std::byte* matrix = bank.data() + geometry.record_offset(expert) + offset;
        for (std::uint64_t row = 0; row < plan.n; ++row) {
            for (std::uint64_t group = 0; group < groups; ++group) {
                std::byte* base = matrix + row * plan.base_row_bytes +
                                  group * plan.base_bytes_per_group;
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
                            static_cast<std::uint32_t>(group) * 15485863U +
                            kind * 32452843U + static_cast<std::uint32_t>(i) * 49979687U);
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

template <class T>
class Device {
public:
    Device() = default;
    explicit Device(std::size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(&pointer_), count * sizeof(T)), "cudaMalloc");
    }
    ~Device() {
        if (pointer_ != nullptr) { cudaFree(pointer_); }
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&& other) noexcept : pointer_(other.pointer_) { other.pointer_ = nullptr; }
    Device& operator=(Device&& other) noexcept {
        if (this != &other) {
            if (pointer_ != nullptr) { cudaFree(pointer_); }
            pointer_       = other.pointer_;
            other.pointer_ = nullptr;
        }
        return *this;
    }
    T* get() { return pointer_; }
    const T* get() const { return pointer_; }
    void upload(const std::vector<T>& values) {
        check(cudaMemcpy(pointer_, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice),
              "upload");
    }
    void download(std::vector<T>& values) const {
        check(cudaMemcpy(values.data(), pointer_, values.size() * sizeof(T),
                         cudaMemcpyDeviceToHost),
              "download");
    }

private:
    T* pointer_ = nullptr;
};

struct Fixture {
    Gemma4ExpertBankGeometry geometry;
    std::int32_t columns = 512;
    std::int64_t pairs   = 0;
    Device<std::byte> bank{};
    Device<std::uint16_t> x{};
    Device<std::uint32_t> ids{};
    Device<std::int32_t> errors{};
    Device<std::int32_t> group_offsets{};
    Device<std::int32_t> group_pairs{};
    Device<std::int32_t> group_chunks{};
    Device<std::int32_t> group_work{};
    Device<std::int32_t> x_exponent{};
    Device<std::int32_t> middle_exponent{};
    Device<std::uint16_t> middle{};
    Device<std::uint16_t> outputs{};
    Device<std::int8_t> encode_region{};
    Device<std::int8_t> middle_region{};
    ops::gemma4_moe::DispatchScratch scratch{};
    ops::gemma4_moe::GroupScratch group{};
    std::vector<std::uint16_t> x_host;
};

Fixture make_fixture(QType gate_up, QType down, std::uint32_t seed, std::int32_t columns = 512) {
    std::array<std::uint64_t, 3> shape{128, 2816, 704};
    Fixture f;
    f.columns  = columns;
    f.geometry = gemma4_expert_bank_geometry(gate_up, down, shape);
    f.pairs    = static_cast<std::int64_t>(f.columns) * kSlots;
    const std::uint64_t hidden = f.geometry.hidden;
    const std::uint64_t inter  = f.geometry.intermediate;

    const auto bytes = build_bank(f.geometry, seed);
    f.bank = Device<std::byte>(bytes.size());
    check(cudaMemcpy(f.bank.get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice), "bank");

    f.x_host.resize(static_cast<std::size_t>(f.columns) * hidden);
    std::uint32_t state = seed * 747796405U + 2891336453U;
    for (auto& value : f.x_host) {
        state = state * 1664525U + 1013904223U;
        const float u = static_cast<float>((state >> 8) & 0xFFFFU) / 65536.0F;
        const float v = (u - 0.5F) * 4.0F;
        const std::uint16_t bits = canon::f32_to_bf16_rn(v);
        value = bits;
    }
    f.x = Device<std::uint16_t>(f.x_host.size());
    f.x.upload(f.x_host);

    std::vector<std::uint32_t> ids(static_cast<std::size_t>(f.pairs));
    for (std::int32_t c = 0; c < f.columns; ++c) {
        for (std::int32_t s = 0; s < kSlots; ++s) {
            ids[static_cast<std::size_t>(c) * kSlots + s] = static_cast<std::uint32_t>(
                (static_cast<std::uint32_t>(c) * static_cast<std::uint32_t>(c) * 5U + c / 3 +
                 static_cast<std::uint32_t>(s) * 13U + seed) % (f.geometry.experts - 2));
        }
    }
    f.ids = Device<std::uint32_t>(ids.size());
    f.ids.upload(ids);
    f.errors = Device<std::int32_t>(static_cast<std::size_t>(f.columns));
    check(cudaMemset(f.errors.get(), 0, f.columns * sizeof(std::int32_t)), "errors");
    f.group_offsets = Device<std::int32_t>(static_cast<std::size_t>(f.geometry.experts) + 1);
    f.group_pairs   = Device<std::int32_t>(static_cast<std::size_t>(f.pairs));
    f.group_chunks  = Device<std::int32_t>(static_cast<std::size_t>(f.geometry.experts) + 1);
    f.group_work    = Device<std::int32_t>(1);
    f.x_exponent    = Device<std::int32_t>(static_cast<std::size_t>(f.columns));
    f.middle_exponent = Device<std::int32_t>(static_cast<std::size_t>(f.pairs));
    f.middle        = Device<std::uint16_t>(static_cast<std::size_t>(f.pairs) * inter);
    f.outputs       = Device<std::uint16_t>(static_cast<std::size_t>(f.pairs) * hidden);
    f.encode_region = Device<std::int8_t>(static_cast<std::size_t>(4) * f.columns * hidden);
    f.middle_region = Device<std::int8_t>(static_cast<std::size_t>(4) * f.pairs * inter);

    f.scratch.x_encoded      = reinterpret_cast<std::int32_t*>(f.encode_region.get());
    f.scratch.x_exponent     = f.x_exponent.get();
    f.scratch.middle_encoded = reinterpret_cast<std::int32_t*>(f.middle_region.get());
    f.scratch.middle_exponent = f.middle_exponent.get();
    f.scratch.middle          = f.middle.get();
    f.scratch.expert_outputs  = f.outputs.get();
    f.scratch.x_a8_codes      = f.encode_region.get();
    f.scratch.x_a8_meta       = reinterpret_cast<gpuops::A8Meta*>(
        f.encode_region.get() + static_cast<std::size_t>(f.columns) * hidden);
    f.scratch.middle_a8_codes = f.middle_region.get();
    f.scratch.middle_a8_meta  = reinterpret_cast<gpuops::A8Meta*>(
        f.middle_region.get() + static_cast<std::size_t>(f.pairs) * inter);
    f.group.offsets = f.group_offsets.get();
    f.group.pairs   = f.group_pairs.get();
    f.group.chunks  = f.group_chunks.get();
    f.group.work    = f.group_work.get();
    return f;
}

struct Row {
    std::vector<std::uint16_t> middle;
    std::vector<std::uint16_t> outputs;
};

Row run(Fixture& f, gpuops::GateFunction gate, gpuops::ExpertPrefill mode, bool wide = false) {
    const auto expert0 = models::gemma4::gpu::device_expert(f.geometry, f.bank.get(), 0);
    // Poison the destinations so a row a kernel never writes cannot hide behind a prior run.
    check(cudaMemset(f.middle.get(), 0xA5, static_cast<std::size_t>(f.pairs) * f.geometry.intermediate * 2),
          "poison middle");
    check(cudaMemset(f.outputs.get(), 0xA5, static_cast<std::size_t>(f.pairs) * f.geometry.hidden * 2),
          "poison outputs");
    if (mode == gpuops::ExpertPrefill::A16) {
        gpuops::dispatch_grouped_launch(
            expert0, f.geometry.record_stride, static_cast<std::uint32_t>(f.geometry.experts),
            f.ids.get(), f.errors.get(), f.x.get(), f.columns, kSlots, f.scratch, f.group, gate,
            gpuops::Traversal::k64, nullptr);
    } else {
        gpuops::dispatch_grouped_a8_launch(
            expert0, f.geometry.record_stride, static_cast<std::uint32_t>(f.geometry.experts),
            f.ids.get(), f.errors.get(), f.x.get(), f.columns, kSlots, f.scratch, f.group, gate,
            mode, nullptr, nullptr, nullptr, wide);
    }
    check(cudaStreamSynchronize(nullptr), "sync");
    Row row;
    row.middle.resize(static_cast<std::size_t>(f.pairs) * f.geometry.intermediate);
    row.outputs.resize(static_cast<std::size_t>(f.pairs) * f.geometry.hidden);
    f.middle.download(row.middle);
    f.outputs.download(row.outputs);
    return row;
}

float bf16_value(std::uint16_t bits) { return canon::bf16_to_f32(bits); }

// Mean relative L2 error over the routed pairs, and the worst per-pair relative L2 error.
std::pair<double, double> relative_errors(const std::vector<std::uint16_t>& reference,
                                          const std::vector<std::uint16_t>& candidate,
                                          std::int64_t pairs, std::uint64_t width) {
    double sum_ratio = 0.0;
    double worst     = 0.0;
    std::int64_t used = 0;
    for (std::int64_t pair = 0; pair < pairs; ++pair) {
        double reference_norm = 0.0;
        double error_norm     = 0.0;
        for (std::uint64_t i = 0; i < width; ++i) {
            const double a = bf16_value(reference[pair * width + i]);
            const double b = bf16_value(candidate[pair * width + i]);
            if (!std::isfinite(a)) { continue; }
            reference_norm += a * a;
            error_norm += (b - a) * (b - a);
        }
        if (reference_norm == 0.0) { continue; }
        const double ratio = std::sqrt(error_norm / reference_norm);
        sum_ratio += ratio;
        worst = std::max(worst, ratio);
        ++used;
    }
    require(used > 0, "no finite reference rows");
    return {sum_ratio / static_cast<double>(used), worst};
}

void check_canonical_nan(const Row& row, std::int64_t pair, std::uint64_t width) {
    for (std::uint64_t i = 0; i < width; ++i) {
        require(row.outputs[pair * width + i] == 0x7FC0U,
                "an invalid/non-finite pair is not the canonical NaN");
    }
}

void exercise(QType gate_up, QType down, gpuops::ExpertPrefill mode, std::uint32_t seed,
              std::int32_t columns = 512) {
    Fixture f = make_fixture(gate_up, down, seed, columns);
    const auto reference = run(f, gpuops::GateFunction::kGegluTanh, gpuops::ExpertPrefill::A16);
    const auto candidate = run(f, gpuops::GateFunction::kGegluTanh, mode);
    // The wide (persistent) schedule must reproduce the grouped kernel's bits exactly.
    const auto wide = run(f, gpuops::GateFunction::kGegluTanh, mode, true);
    for (std::size_t i = 0; i < candidate.middle.size(); ++i) {
        require(candidate.middle[i] == wide.middle[i],
                "the wide gate/up schedule is not bit-identical to the grouped kernel (middle)");
    }
    for (std::size_t i = 0; i < candidate.outputs.size(); ++i) {
        require(candidate.outputs[i] == wide.outputs[i],
                "the wide schedule changed the down route's outputs");
    }
    const auto widths = std::pair<std::uint64_t, std::uint64_t>{f.geometry.hidden,
                                                                f.geometry.intermediate};

    const auto [middle_mean, middle_worst] =
        relative_errors(reference.middle, candidate.middle, f.pairs, widths.second);
    const auto [output_mean, output_worst] =
        relative_errors(reference.outputs, candidate.outputs, f.pairs, widths.first);
    std::printf("  gate/up %d down %d int8-g%d columns %d: middle relL2 mean %.4f worst %.4f | "
                "output relL2 mean %.4f worst %.4f\n",
                static_cast<int>(gate_up), static_cast<int>(down),
                mode == gpuops::ExpertPrefill::Int8G32 ? 32 : 64, columns, middle_mean,
                middle_worst, output_mean, output_worst);
    require(middle_mean < 0.02 && output_mean < 0.02,
            "the INT8 route's mean relative L2 error exceeds 2 percent");
    require(middle_worst < 0.10 && output_worst < 0.10,
            "the INT8 route's worst-pair relative L2 error exceeds 10 percent");
}

void check_contract(std::int32_t columns) {
    // A zero activation must be exactly zero on both routes.
    Fixture zero = make_fixture(QType::Q4_G64_FP16, QType::Q4_G64_FP16, 11, columns);
    std::fill(zero.x_host.begin(), zero.x_host.end(), 0);
    zero.x.upload(zero.x_host);
    const auto a16 = run(zero, gpuops::GateFunction::kGegluTanh, gpuops::ExpertPrefill::A16);
    const auto a8  = run(zero, gpuops::GateFunction::kGegluTanh, gpuops::ExpertPrefill::Int8G64);
    for (std::size_t i = 0; i < a16.outputs.size(); ++i) {
        require(a16.outputs[i] == a8.outputs[i], "a zero activation is not bit-identical");
        require(a16.outputs[i] == 0U, "a zero activation is not zero");
    }

    // A non-finite value in a column makes every one of its pairs the canonical NaN.
    Fixture bad = make_fixture(QType::Q4_G64_FP16, QType::Q4_G64_FP16, 12, columns);
    bad.x_host[0] = 0x7F80U; // +inf in column 0
    bad.x.upload(bad.x_host);
    const auto bad_a8 = run(bad, gpuops::GateFunction::kGegluTanh, gpuops::ExpertPrefill::Int8G64);
    for (std::int32_t slot = 0; slot < kSlots; ++slot) {
        check_canonical_nan(bad_a8, slot, bad.geometry.hidden);
    }

    // An out-of-range id must leave every output of that pair the canonical NaN.
    Fixture routed = make_fixture(QType::Q5_G64_FP16, QType::Q5_G64_FP16, 13, columns);
    std::vector<std::uint32_t> ids(static_cast<std::size_t>(routed.pairs));
    for (std::int32_t c = 0; c < routed.columns; ++c) {
        for (std::int32_t s = 0; s < kSlots; ++s) {
            ids[static_cast<std::size_t>(c) * kSlots + s] =
                (c == 3 && s == 5) ? 999U
                                   : static_cast<std::uint32_t>((c + s) % routed.geometry.experts);
        }
    }
    routed.ids.upload(ids);
    const auto out = run(routed, gpuops::GateFunction::kGegluTanh, gpuops::ExpertPrefill::Int8G64);
    check_canonical_nan(out, 3 * kSlots + 5, routed.geometry.hidden);

    // The wide schedule keeps the route contract too.
    const auto zero_wide = run(zero, gpuops::GateFunction::kGegluTanh, gpuops::ExpertPrefill::Int8G64, true);
    for (std::size_t i = 0; i < a16.outputs.size(); ++i) {
        require(a16.outputs[i] == zero_wide.outputs[i], "the wide zero activation is not zero");
    }
    const auto bad_wide = run(bad, gpuops::GateFunction::kGegluTanh, gpuops::ExpertPrefill::Int8G64, true);
    for (std::int32_t slot = 0; slot < kSlots; ++slot) {
        check_canonical_nan(bad_wide, slot, bad.geometry.hidden);
    }
    const auto routed_wide = run(routed, gpuops::GateFunction::kGegluTanh, gpuops::ExpertPrefill::Int8G64, true);
    check_canonical_nan(routed_wide, 3 * kSlots + 5, routed.geometry.hidden);
}

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("no CUDA device; skipping\n");
            return 77;
        }
        check(cudaSetDevice(0), "cudaSetDevice");

        std::printf("expert A8 qualification (hidden 2816, intermediate 704, 128 experts, 512 columns)\n");
        exercise(QType::Q4_G64_FP16, QType::Q4_G64_FP16, gpuops::ExpertPrefill::Int8G64, 1);
        exercise(QType::Q4_G32_FP16, QType::Q4_G32_FP16, gpuops::ExpertPrefill::Int8G32, 2);
        exercise(QType::Q5_G64_FP16, QType::Q5_G64_FP16, gpuops::ExpertPrefill::Int8G64, 3);
        exercise(QType::Q5_G64_FP16, QType::Q4_G64_FP16, gpuops::ExpertPrefill::Int8G64, 4);
        check_contract(512);
        // Selector boundary: 1,024 columns x 8 slots is exactly one 64-pair tile per expert on the
        // 128-expert bank, so the grouped gate/up runs its wide pair geometry here while the 512-column
        // arms above stay on the 32-pair control. Same format arms, same wide-vs-grouped bit identity,
        // same A16 tolerance and route contract.
        std::printf("expert A8 qualification, wide-pair boundary (1,024 columns)\n");
        exercise(QType::Q4_G64_FP16, QType::Q4_G64_FP16, gpuops::ExpertPrefill::Int8G64, 5, 1024);
        exercise(QType::Q4_G32_FP16, QType::Q4_G32_FP16, gpuops::ExpertPrefill::Int8G32, 6, 1024);
        exercise(QType::Q5_G64_FP16, QType::Q5_G64_FP16, gpuops::ExpertPrefill::Int8G64, 7, 1024);
        exercise(QType::Q5_G64_FP16, QType::Q4_G64_FP16, gpuops::ExpertPrefill::Int8G64, 8, 1024);
        check_contract(1024);
        std::printf("PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
