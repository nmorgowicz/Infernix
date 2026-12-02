// Real-weight qualification of the production 26B-A4B MoE block on the retained Google layer-0
// fixture (see docs/gemma4-26b-hf-trace-20261202 and addendum §9.16).
//
// This is not a synthetic fixture test. It reads the immutable evidence directory produced by
// `gemma4_26b_hf_block_trace.py`:
//   * bank.bin                      real q4_g64_fp16 layer-0 expert bank, 16 nonzero records
//   * dense_{gate,up,down}.u16      real BF16 dense FFN matrices
//   * router_{proj,scale}.u16, per_expert_scale.u16
//   * the five BF16 block norms and case{0,1}_residual.u16 (frozen real embedding-derived columns)
//   * case{0,1}_*.f32 / *_reprfp32.f32  the retained HF stage trace (diagnostic comparison only)
//
// Gates (preregistered in the tooling addendum §9.16 before the first GPU run; see there for the
// exact definitions):
//   G1 identity/coverage: the bank verifies; the routed ids are exactly the retained ids and all
//      lie in the 16 nonzero records; an unused record is all zero (an unused zero record cannot
//      masquerade as coverage), and every selected expert output is nonzero.
//   G2 router: GPU ids equal the untouched CPU reference's, and q/logits/weights are BIT-IDENTICAL
//      to it (same canonical arithmetic on the same BF16 tensors).
//   G3 experts: every routed expert output is BIT-IDENTICAL to the untouched CPU reference on the
//      same represented bank.
//   G4 dense: every dense gate/up/down element of BOTH arms is within the standard FP32
//      FMA-summation bound of the FP64 exact dot product of the BF16 operands plus the BF16
//      output-storage rounding:
//          |stored - ideal| <= gamma_K*S + 2^-8*S*(1 + gamma_K) + 2^-134,
//      S = sum |w_k x_k| in FP64, u = 2^-24, gamma_K = K u/(1-K u). The second term is the BF16
//      tensor boundary the block stores; it is not an FP32 reduction allowance. This is a
//      theorem, not a threshold calibrated on the fixture. The production arm and the CPU
//      reference are independent reduction orders of the same represented values.
//   G5 boundary stages: GeGLU, every norm, the expert-id-order combine, the h1+h2 mix and the
//      final BF16 add/scale are recomputed on the host from the GPU's own inputs and must be
//      BIT-IDENTICAL to the GPU stages.
//   G6 diagnostic arm: with DenseRoute::kSerialDiagnostic the complete block (dense included) is
//      BIT-IDENTICAL to the untouched CPU reference on these real weights.
//   G7 guards: no workspace guard byte changed.
//   HF comparison is diagnostic only (relative L2 against the retained HF stage files): those
//   arms differ in weight representation/decoding and reduction order, so they cannot be a
//   bit-equality gate for the quantized A16 experts. The first GPU-vs-CPU divergence is reported.
//
// Skips (77) when INFERNIX_GEMMA4_26B_TRACE does not name the evidence directory. No downloads,
// no checkpoint read, no model construction, no shard hash.

#include "artifact/gemma4_expert_bank.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight_view.h"
#include "models/gemma4/execution/gpu_moe_block.h"
#include "models/gemma4/reference/moe_reference.h"
#include "ops/common/canonical_math.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::gemma4;
namespace canon = infernix::ops::canon;
namespace gpuops = infernix::ops::gemma4_moe;
namespace fs = std::filesystem;

constexpr std::uint64_t kExperts      = 128;
constexpr std::uint64_t kHidden       = 2816;
constexpr std::uint64_t kIntermediate = 704;
constexpr std::uint64_t kDense        = 2112;
constexpr std::int32_t kColumns       = 2;
constexpr std::int32_t kSlots         = 8;
constexpr std::uint64_t kBankBytes    = 416808960;
constexpr std::uint32_t kExpectedIds[2][8] = {
    {124, 17, 0, 32, 41, 53, 20, 6},
    {17, 60, 111, 91, 116, 26, 103, 106},
};
constexpr std::uint32_t kNonzeroExperts[] = {0, 6, 17, 20, 26, 32, 41, 53,
                                             60, 91, 103, 106, 111, 116, 124, 127};

[[noreturn]] void fail(const std::string& detail) {
    throw std::runtime_error("gemma4 real gpu block test: " + detail);
}

void require(bool condition, const std::string& detail) {
    if (!condition) { fail(detail); }
}

std::vector<std::byte> read_bytes(const fs::path& path, std::uint64_t expected) {
    std::error_code error;
    const auto size = fs::file_size(path, error);
    if (error) { fail("cannot stat " + path.string()); }
    if (size != expected) {
        fail(path.filename().string() + " is " + std::to_string(size) + " bytes, expected " +
             std::to_string(expected));
    }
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
std::vector<T> read_array(const fs::path& path, std::size_t count) {
    const auto bytes = read_bytes(path, static_cast<std::uint64_t>(count * sizeof(T)));
    std::vector<T> values(count);
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

std::vector<std::uint16_t> read_u16(const fs::path& path, std::size_t count) {
    return read_array<std::uint16_t>(path, count);
}

std::vector<float> read_f32(const fs::path& path, std::size_t count) {
    return read_array<float>(path, count);
}

std::vector<std::uint32_t> read_u32(const fs::path& path, std::size_t count) {
    return read_array<std::uint32_t>(path, count);
}

DeviceBuffer upload(const void* data, std::size_t bytes) {
    DeviceBuffer buffer(bytes);
    buffer.copy_from_host(data, bytes);
    return buffer;
}

std::vector<std::uint16_t> from_device_words(const std::uint16_t* device, std::size_t count) {
    return test::from_device<std::uint16_t>(device, count);
}

std::vector<float> from_device_floats(const float* device, std::size_t count) {
    return test::from_device<float>(device, count);
}

std::vector<std::uint32_t> from_device_ids(const std::uint32_t* device, std::size_t count) {
    return test::from_device<std::uint32_t>(device, count);
}

float bf16_to_f32(std::uint16_t word) { return canon::bf16_to_f32(word); }

double rel_l2(const std::vector<std::uint16_t>& actual, const std::vector<std::uint16_t>& expected) {
    require(actual.size() == expected.size(), "rel_l2: size mismatch");
    double numerator = 0.0;
    double denominator = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = bf16_to_f32(actual[i]);
        const double e = bf16_to_f32(expected[i]);
        numerator += (a - e) * (a - e);
        denominator += e * e;
    }
    return denominator > 0.0 ? std::sqrt(numerator / denominator)
                             : (numerator > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
}

double rel_l2(const std::vector<float>& actual, const std::vector<float>& expected) {
    require(actual.size() == expected.size(), "rel_l2: size mismatch");
    double numerator = 0.0;
    double denominator = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i];
        const double e = expected[i];
        numerator += (a - e) * (a - e);
        denominator += e * e;
    }
    return denominator > 0.0 ? std::sqrt(numerator / denominator)
                             : (numerator > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
}

bool bits_equal(const std::vector<std::uint16_t>& actual,
                const std::vector<std::uint16_t>& expected) {
    return actual.size() == expected.size() &&
           std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(std::uint16_t)) == 0;
}

bool bits_equal(const std::vector<float>& actual, const std::vector<float>& expected) {
    return actual.size() == expected.size() &&
           std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0;
}

void require_bits(const std::vector<std::uint16_t>& actual,
                  const std::vector<std::uint16_t>& expected, const std::string& label) {
    require(actual.size() == expected.size(), label + ": size mismatch");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            fail(label + ": first bit difference at " + std::to_string(i) + ": gpu " +
                 std::to_string(actual[i]) + " reference " + std::to_string(expected[i]) + " (" +
                 std::to_string(bf16_to_f32(actual[i])) + " vs " +
                 std::to_string(bf16_to_f32(expected[i])) + ")");
        }
    }
}

void require_bits(const std::vector<float>& actual, const std::vector<float>& expected,
                  const std::string& label) {
    require(actual.size() == expected.size(), label + ": size mismatch");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        std::uint32_t a = 0;
        std::uint32_t e = 0;
        std::memcpy(&a, &actual[i], 4);
        std::memcpy(&e, &expected[i], 4);
        if (a != e) {
            fail(label + ": first bit difference at " + std::to_string(i) + ": " +
                 std::to_string(actual[i]) + " vs " + std::to_string(expected[i]));
        }
    }
}

std::vector<std::uint16_t> cpu_rmsnorm_bf16(const std::vector<std::uint16_t>& x,
                                            const std::vector<std::uint16_t>& gain, float eps) {
    std::vector<std::uint16_t> out(x.size());
    reference::rmsnorm_bf16(x, gain, eps, out);
    return out;
}

std::vector<std::uint16_t> cpu_rmsnorm_f32(const std::vector<float>& x,
                                           const std::vector<std::uint16_t>& gain, float eps) {
    std::vector<std::uint16_t> out(x.size());
    reference::rmsnorm_f32(x, gain, eps, out);
    return out;
}

std::vector<std::uint16_t> cpu_mix(const std::vector<std::uint16_t>& h1,
                                   const std::vector<std::uint16_t>& h2) {
    std::vector<std::uint16_t> out(h1.size());
    for (std::size_t i = 0; i < h1.size(); ++i) {
        out[i] = canon::f32_to_bf16_rn(canon::add_rn(bf16_to_f32(h1[i]), bf16_to_f32(h2[i])));
    }
    return out;
}

std::vector<std::uint16_t> cpu_final_scale(const std::vector<std::uint16_t>& residual,
                                           const std::vector<std::uint16_t>& final_norm,
                                           std::uint16_t layer_scalar) {
    std::vector<std::uint16_t> out(residual.size());
    for (std::size_t i = 0; i < residual.size(); ++i) {
        const std::uint16_t summed =
            canon::f32_to_bf16_rn(canon::add_rn(bf16_to_f32(residual[i]),
                                                bf16_to_f32(final_norm[i])));
        out[i] = canon::f32_to_bf16_rn(
            canon::mul_rn(bf16_to_f32(summed), bf16_to_f32(layer_scalar)));
    }
    return out;
}

// The pinned HF expert-id-order combine, host-side, over the GPU's own slot outputs/ids/weights.
std::vector<std::uint16_t> cpu_combine(const std::vector<std::uint16_t>& outputs,  // [slots][hidden]
                                       const std::vector<float>& weights,
                                       const std::vector<std::uint32_t>& ids,
                                       std::size_t hidden) {
    require(outputs.size() == ids.size() * hidden, "combine: output size");
    std::vector<std::size_t> order(ids.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return ids[a] < ids[b]; });
    std::vector<std::uint16_t> accumulator(hidden, 0);
    for (const std::size_t slot : order) {
        const float weight = weights[slot];
        for (std::size_t h = 0; h < hidden; ++h) {
            const float product =
                canon::mul_rn(weight, bf16_to_f32(outputs[slot * hidden + h]));
            require(std::isfinite(product), "combine product is not finite");
            const std::uint16_t term = canon::f32_to_bf16_rn(product);
            require((term & 0x7F80U) != 0x7F80U, "combine term overflowed BF16");
            const float sum =
                canon::add_rn(bf16_to_f32(accumulator[h]), bf16_to_f32(term));
            require(std::isfinite(sum), "combine sum is not finite");
            accumulator[h] = canon::f32_to_bf16_rn(sum);
        }
    }
    return accumulator;
}

struct BoundResult {
    double max_ratio = 0.0;
    std::size_t violations = 0;
    std::size_t first_violation = std::numeric_limits<std::size_t>::max();
    double worst_abs = 0.0;
    double worst_bound = 0.0;
};

// |stored BF16 - FP64 ideal| against the standard FMA-summation bound of R = rows x K @ x plus
// the one-time BF16 storage rounding. The output boundary is BF16 (a block tensor), so the stored
// value may differ from the FP32 accumulator by up to a BF16 ulp; that is a storage-boundary term,
// not an FP32 reduction allowance.
BoundResult check_dense_bound(const std::vector<std::uint16_t>& weights,
                              std::uint64_t rows, std::uint64_t k,
                              const std::vector<std::uint16_t>& x,
                              const std::vector<std::uint16_t>& out,
                              const std::string& label) {
    require(weights.size() == rows * k && x.size() == k && out.size() == rows,
            label + ": dense bound input size");
    const double u = std::ldexp(1.0, -24);
    const double n = static_cast<double>(k);
    const double gamma = n * u / (1.0 - n * u);
    // BF16 round-to-nearest has 8 significant bits: |bf16(a)-a| <= 2^-9 |a| for normal a. Use the
    // full ulp (2^-8) as a conservative constant, and 2^-134 below the smallest BF16 normal.
    const double bf16_storage = std::ldexp(1.0, -8);
    const double bf16_subnormal = std::ldexp(1.0, -134);
    BoundResult result;
    for (std::uint64_t row = 0; row < rows; ++row) {
        const std::uint16_t* w = weights.data() + row * k;
        double ideal = 0.0;
        double absolute_sum = 0.0;
        for (std::uint64_t j = 0; j < k; ++j) {
            const double product = double(bf16_to_f32(w[j])) * double(bf16_to_f32(x[j]));
            ideal += product;
            absolute_sum += std::fabs(product);
        }
        const double bound = (gamma + bf16_storage * (1.0 + gamma)) * absolute_sum +
                             bf16_subnormal;
        const double error = std::fabs(double(bf16_to_f32(out[row])) - ideal);
        const double ratio = bound > 0.0 ? error / bound : (error > 0.0 ? INFINITY : 0.0);
        if (ratio > result.max_ratio) {
            result.max_ratio = ratio;
            result.worst_abs = error;
            result.worst_bound = bound;
        }
        if (error > bound * (1.0 + 1e-12)) {
            ++result.violations;
            if (result.first_violation == std::numeric_limits<std::size_t>::max()) {
                result.first_violation = row;
            }
        }
    }
    return result;
}

void report_bound(const std::string& label, const BoundResult& result) {
    std::printf(
        "dense-bound %-22s max_ratio=%.6f worst_abs=%.6g worst_bound=%.6g violations=%zu\n",
        label.c_str(), result.max_ratio, result.worst_abs, result.worst_bound, result.violations);
    require(result.violations == 0,
            label + ": " + std::to_string(result.violations) +
                " element(s) exceed the FP32 FMA-summation bound; first at " +
                std::to_string(result.first_violation));
}

std::uint16_t layer_scalar_from_manifest(const fs::path& path, float* eps) {
    std::ifstream stream(path);
    require(bool(stream), "cannot open manifest.txt");
    std::string line;
    std::uint16_t layer_scalar = 0;
    bool have_scalar = false;
    bool have_eps = false;
    while (std::getline(stream, line)) {
        if (line.rfind("eps=", 0) == 0) {
            *eps = std::strtof(line.c_str() + 4, nullptr);
            have_eps = true;
        } else if (line.rfind("layer_scalar_bits=", 0) == 0) {
            layer_scalar = static_cast<std::uint16_t>(
                std::strtoul(line.c_str() + 18, nullptr, 10));
            have_scalar = true;
        }
    }
    require(have_eps && have_scalar, "manifest.txt lacks eps/layer_scalar_bits");
    return layer_scalar;
}

struct HostFixture {
    std::vector<std::byte> bank;
    std::vector<std::uint16_t> dense_gate;
    std::vector<std::uint16_t> dense_up;
    std::vector<std::uint16_t> dense_down;
    std::vector<std::uint16_t> pre_ffn_norm;
    std::vector<std::uint16_t> post_ffn_norm_1;
    std::vector<std::uint16_t> pre_ffn_norm_2;
    std::vector<std::uint16_t> post_ffn_norm_2;
    std::vector<std::uint16_t> post_ffn_norm;
    std::vector<std::uint16_t> router_proj;
    std::vector<std::uint16_t> router_scale;
    std::vector<std::uint16_t> per_expert_scale;
    std::array<std::vector<std::uint16_t>, kColumns> residual;
    std::array<std::vector<std::uint32_t>, kColumns> retained_ids;
    std::array<std::vector<float>, kColumns> retained_weights;
};

HostFixture load_fixture(const fs::path& directory) {
    HostFixture fixture;
    fixture.bank = read_bytes(directory / "bank.bin", kBankBytes);
    const std::size_t dense_elements = static_cast<std::size_t>(kDense * kHidden);
    fixture.dense_gate = read_u16(directory / "dense_gate.u16", dense_elements);
    fixture.dense_up = read_u16(directory / "dense_up.u16", dense_elements);
    fixture.dense_down = read_u16(directory / "dense_down.u16", dense_elements);
    fixture.pre_ffn_norm = read_u16(directory / "pre_ffn_norm.u16", kHidden);
    fixture.post_ffn_norm_1 = read_u16(directory / "post_ffn_norm_1.u16", kHidden);
    fixture.pre_ffn_norm_2 = read_u16(directory / "pre_ffn_norm_2.u16", kHidden);
    fixture.post_ffn_norm_2 = read_u16(directory / "post_ffn_norm_2.u16", kHidden);
    fixture.post_ffn_norm = read_u16(directory / "post_ffn_norm.u16", kHidden);
    fixture.router_proj = read_u16(directory / "router_proj.u16", kExperts * kHidden);
    fixture.router_scale = read_u16(directory / "router_scale.u16", kHidden);
    fixture.per_expert_scale = read_u16(directory / "per_expert_scale.u16", kExperts);
    for (std::int32_t column = 0; column < kColumns; ++column) {
        const std::string prefix = "case" + std::to_string(column);
        fixture.residual[column] = read_u16(directory / (prefix + "_residual.u16"), kHidden);
        fixture.retained_ids[column] = read_u32(directory / (prefix + "_ids.u32"), kSlots);
        fixture.retained_weights[column] =
            read_f32(directory / (prefix + "_weights.f32"), kSlots);
    }
    return fixture;
}

struct StageSnapshot {
    std::vector<std::uint16_t> pre_norm;       // [columns][hidden]
    std::vector<std::uint16_t> expert_input;   // [columns][hidden]
    std::vector<std::uint16_t> dense_gate;     // [columns][dense]
    std::vector<std::uint16_t> dense_up;       // [columns][dense]
    std::vector<std::uint16_t> dense_middle;   // [columns][dense]
    std::vector<std::uint16_t> dense_out;      // [columns][hidden]
    std::vector<std::uint16_t> h1;             // [columns][hidden]
    std::vector<std::uint16_t> moe_out;        // [columns][hidden]
    std::vector<std::uint16_t> h2;             // [columns][hidden]
    std::vector<float> mixed;                  // [columns][hidden]
    std::vector<std::uint16_t> final_norm;     // [columns][hidden]
    std::vector<std::uint16_t> out;            // [columns][hidden]
    std::vector<std::uint32_t> ids;            // [columns][slots]
    std::vector<float> weights;                // [columns][slots]
    std::vector<float> logits;                 // [columns][experts]
    std::vector<float> query;                  // [columns][hidden]
    std::vector<std::uint16_t> experts;        // [columns][slots][hidden]
};

StageSnapshot snapshot(const gpu::BlockWorkspace& workspace) {
    const std::size_t columns = static_cast<std::size_t>(workspace.columns());
    const std::size_t dense = static_cast<std::size_t>(workspace.dense_intermediate());
    const std::size_t hidden = static_cast<std::size_t>(workspace.hidden());
    const std::size_t slots = static_cast<std::size_t>(kSlots);
    StageSnapshot out;
    out.pre_norm = from_device_words(workspace.pre_norm(), columns * hidden);
    out.expert_input = from_device_words(workspace.expert_input(), columns * hidden);
    out.dense_gate = from_device_words(workspace.dense_gate_values(), columns * dense);
    out.dense_up = from_device_words(workspace.dense_up_values(), columns * dense);
    out.dense_middle = from_device_words(workspace.dense_middle(), columns * dense);
    out.dense_out = from_device_words(workspace.dense_out(), columns * hidden);
    out.h1 = from_device_words(workspace.h1(), columns * hidden);
    out.moe_out = from_device_words(workspace.moe_out(), columns * hidden);
    out.h2 = from_device_words(workspace.h2(), columns * hidden);
    out.mixed = from_device_floats(workspace.mixed(), columns * hidden);
    out.final_norm = from_device_words(workspace.final_norm(), columns * hidden);
    out.ids = from_device_ids(workspace.router_ids(), columns * slots);
    out.weights = from_device_floats(workspace.router_weights(), columns * slots);
    out.logits = from_device_floats(workspace.router_logits(), columns * kExperts);
    out.query = from_device_floats(workspace.router_normalized(), columns * hidden);
    out.experts = from_device_words(workspace.expert_outputs(), columns * slots * hidden);
    return out;
}

std::vector<std::uint16_t> slice_column(const std::vector<std::uint16_t>& stage, std::int32_t col,
                                  std::size_t width) {
    return std::vector<std::uint16_t>(stage.begin() + static_cast<std::ptrdiff_t>(col * width),
                                      stage.begin() + static_cast<std::ptrdiff_t>((col + 1) * width));
}

std::vector<float> slice_column(const std::vector<float>& stage, std::int32_t col, std::size_t width) {
    return std::vector<float>(stage.begin() + static_cast<std::ptrdiff_t>(col * width),
                              stage.begin() + static_cast<std::ptrdiff_t>((col + 1) * width));
}

std::vector<std::uint32_t> slice_column(const std::vector<std::uint32_t>& stage, std::int32_t col,
                                  std::size_t width) {
    return std::vector<std::uint32_t>(stage.begin() + static_cast<std::ptrdiff_t>(col * width),
                                      stage.begin() + static_cast<std::ptrdiff_t>((col + 1) * width));
}

std::vector<std::uint16_t> expert_slot(const std::vector<std::uint16_t>& experts, std::int32_t col,
                                       std::size_t slot) {
    const std::size_t base =
        (static_cast<std::size_t>(col) * kSlots + slot) * static_cast<std::size_t>(kHidden);
    return std::vector<std::uint16_t>(experts.begin() + static_cast<std::ptrdiff_t>(base),
                                      experts.begin() + static_cast<std::ptrdiff_t>(base + kHidden));
}

// Record coverage: a record is "nonzero" if any byte of its encoded matrices is nonzero. The
// trace packed only the routed experts; the other records are all zero, so routing to one of them
// would silently produce a zero contribution.
std::vector<bool> nonzero_records(const Gemma4ExpertBankGeometry& geometry,
                                  const std::vector<std::byte>& bank) {
    std::vector<bool> nonzero(static_cast<std::size_t>(geometry.experts), false);
    for (std::uint64_t expert = 0; expert < geometry.experts; ++expert) {
        const auto begin = bank.begin() + static_cast<std::ptrdiff_t>(geometry.record_offset(expert));
        const auto end = begin + static_cast<std::ptrdiff_t>(geometry.record_bytes);
        nonzero[static_cast<std::size_t>(expert)] =
            std::any_of(begin, end, [](std::byte value) { return value != std::byte{0}; });
    }
    return nonzero;
}

struct HfStage {
    std::vector<float> dense_gate;
    std::vector<float> dense_up;
    std::vector<float> dense_middle;
    std::vector<float> dense;
    std::vector<float> h1;
    std::vector<float> moe;
    std::vector<float> h2;
    std::vector<float> mixed;
    std::vector<float> final_norm;
    std::vector<float> out;
    std::array<std::vector<float>, kSlots> experts;
};

HfStage load_hf_stage(const fs::path& directory, std::int32_t column) {
    const std::string prefix = "case" + std::to_string(column);
    HfStage stage;
    stage.dense_gate = read_f32(directory / (prefix + "_dense_gate.f32"), kDense);
    stage.dense_up = read_f32(directory / (prefix + "_dense_up.f32"), kDense);
    stage.dense_middle = read_f32(directory / (prefix + "_dense_middle.f32"), kDense);
    stage.dense = read_f32(directory / (prefix + "_dense.f32"), kHidden);
    stage.h1 = read_f32(directory / (prefix + "_h1.f32"), kHidden);
    stage.moe = read_f32(directory / (prefix + "_moe.f32"), kHidden);
    stage.h2 = read_f32(directory / (prefix + "_h2.f32"), kHidden);
    stage.mixed = read_f32(directory / (prefix + "_mixed.f32"), kHidden);
    stage.final_norm = read_f32(directory / (prefix + "_final_norm.f32"), kHidden);
    stage.out = read_f32(directory / (prefix + "_out.f32"), kHidden);
    for (std::size_t slot = 0; slot < kSlots; ++slot) {
        stage.experts[slot] = read_f32(
            directory / (prefix + "_expert" + std::to_string(slot) + "_reprfp32.f32"), kHidden);
    }
    return stage;
}

std::vector<float> widen(const std::vector<std::uint16_t>& words) {
    std::vector<float> values(words.size());
    for (std::size_t i = 0; i < words.size(); ++i) { values[i] = bf16_to_f32(words[i]); }
    return values;
}

void diagnose_first_divergence(const StageSnapshot& cpu, const StageSnapshot& gpu_block) {
    std::printf("first-divergence scan (CPU reference vs production GPU block):\n");
    const std::size_t dense = kDense;
    const std::size_t hidden = kHidden;
    for (std::int32_t col = 0; col < kColumns; ++col) {
        const auto find_first = [&](const std::vector<std::uint16_t>& a,
                                    const std::vector<std::uint16_t>& b,
                                    std::size_t width, const char* name) {
            const std::size_t base = static_cast<std::size_t>(col) * width;
            for (std::size_t i = 0; i < width; ++i) {
                if (a[base + i] != b[base + i]) {
                    std::printf(
                        "  case %d %-16s first at %zu: cpu %.9g (0x%04X) gpu %.9g (0x%04X)\n", col,
                        name, i, bf16_to_f32(a[base + i]), a[base + i], bf16_to_f32(b[base + i]),
                        b[base + i]);
                    return;
                }
            }
        };
        find_first(cpu.dense_gate, gpu_block.dense_gate, dense, "dense_gate");
        find_first(cpu.dense_up, gpu_block.dense_up, dense, "dense_up");
        find_first(cpu.dense_middle, gpu_block.dense_middle, dense, "dense_middle");
        find_first(cpu.dense_out, gpu_block.dense_out, hidden, "dense_out");
        find_first(cpu.h1, gpu_block.h1, hidden, "h1");
        find_first(cpu.moe_out, gpu_block.moe_out, hidden, "moe_out");
        find_first(cpu.h2, gpu_block.h2, hidden, "h2");
        find_first(cpu.final_norm, gpu_block.final_norm, hidden, "final_norm");
        find_first(cpu.out, gpu_block.out, hidden, "out");
    }
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        const char* trace_env = std::getenv("INFERNIX_GEMMA4_26B_TRACE");
        if (trace_env == nullptr || *trace_env == '\0') {
            std::printf(
                "SKIP: INFERNIX_GEMMA4_26B_TRACE is not set (real 26B layer-0 evidence directory)\n");
            return 77;
        }
        const fs::path directory(trace_env);
        if (!fs::exists(directory / "bank.bin") || !fs::exists(directory / "manifest.txt")) {
            std::printf("SKIP: %s is not the retained 26B layer-0 trace directory\n",
                        directory.string().c_str());
            return 77;
        }
        if (test::cuda_unavailable()) {
            std::printf("SKIP: no CUDA device\n");
            return 77;
        }

        const auto started = std::chrono::steady_clock::now();
        const auto elapsed_s = [&] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        };

        float eps = 0.0F;
        const std::uint16_t layer_scalar = layer_scalar_from_manifest(directory / "manifest.txt", &eps);
        require(eps > 0.0F && std::isfinite(eps), "fixture eps is not positive finite");

        HostFixture fixture = load_fixture(directory);
        std::printf("loaded fixture tensors\n");
        const auto geometry = gemma4_expert_bank_geometry(
            QType::Q4_G64_FP16, std::array<std::uint64_t, 3>{kExperts, kHidden, kIntermediate});
        require(geometry.payload_bytes() == kBankBytes, "fixture bank geometry length");
        require(geometry.record_stride == 3256320, "fixture bank record stride");
        require(fixture.bank.size() == geometry.payload_bytes(), "loaded bank length");

        std::printf("geometry ready: bank %llu record %llu stride %llu\n",
                    static_cast<unsigned long long>(geometry.payload_bytes()),
                    static_cast<unsigned long long>(geometry.record_bytes),
                    static_cast<unsigned long long>(geometry.record_stride));
        const auto verify_started = std::chrono::steady_clock::now();
        const auto receipt =
            artifact::verify_gemma4_expert_bank(geometry, std::span<const std::byte>(fixture.bank));
        const double verify_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - verify_started).count();
        std::printf(
            "fixture: %s bank=%llu bytes record_bytes=%llu stride=%llu padding_groups=%llu "
            "verify=%.3fs\n",
            directory.string().c_str(), static_cast<unsigned long long>(geometry.payload_bytes()),
            static_cast<unsigned long long>(receipt.record_bytes),
            static_cast<unsigned long long>(receipt.record_stride),
            static_cast<unsigned long long>(receipt.padding_groups), verify_seconds);

        // G1: real records only. The trace packed 16 experts; the rest are all zero.
        const std::vector<bool> nonzero = nonzero_records(geometry, fixture.bank);
        std::vector<std::uint32_t> nonzero_ids;
        for (std::size_t expert = 0; expert < nonzero.size(); ++expert) {
            if (nonzero[expert]) { nonzero_ids.push_back(static_cast<std::uint32_t>(expert)); }
        }
        require(nonzero_ids.size() == 16, "the fixture must have exactly 16 nonzero expert records");
        require(std::equal(nonzero_ids.begin(), nonzero_ids.end(), std::begin(kNonzeroExperts)),
                "nonzero records disagree with the retained selected-expert list");
        require(!nonzero[1], "the unused expert 1 record is not zero; coverage check is void");
        std::printf("records: nonzero=%zu unused-expert-1-zero=%s\n", nonzero_ids.size(),
                    nonzero[1] ? "no" : "yes");

        std::printf("record coverage resolved\n");
        // CPU reference over the same represented bank.
        reference::MoeBlockWeights reference_weights;
        reference_weights.dense_gate = fixture.dense_gate;
        reference_weights.dense_up = fixture.dense_up;
        reference_weights.dense_down = fixture.dense_down;
        reference_weights.pre_ffn_norm = fixture.pre_ffn_norm;
        reference_weights.post_ffn_norm_1 = fixture.post_ffn_norm_1;
        reference_weights.pre_ffn_norm_2 = fixture.pre_ffn_norm_2;
        reference_weights.post_ffn_norm_2 = fixture.post_ffn_norm_2;
        reference_weights.post_ffn_norm = fixture.post_ffn_norm;
        reference_weights.router_weights.projection = fixture.router_proj;
        reference_weights.router_weights.scale = fixture.router_scale;
        reference_weights.router_weights.per_expert_scale = fixture.per_expert_scale;
        reference_weights.geometry = geometry;
        reference_weights.bank = std::span<const std::byte>(fixture.bank);
        reference_weights.dense_intermediate = kDense;
        reference_weights.eps = eps;
        reference_weights.layer_scalar = layer_scalar;
        reference_weights.gate = canon::GateFunction::kGegluTanh;

        std::array<reference::BlockTrace, kColumns> cpu_trace;
        std::array<std::vector<std::uint16_t>, kColumns> cpu_out;
        const auto cpu_started = std::chrono::steady_clock::now();
        for (std::int32_t column = 0; column < kColumns; ++column) {
            cpu_out[column].resize(kHidden);
            reference::moe_block_forward(reference_weights, fixture.residual[column],
                                         cpu_out[column], &cpu_trace[column]);
        }
        const double cpu_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - cpu_started).count();
        std::printf("cpu-reference: 2 real columns in %.3fs\n", cpu_seconds);

        // Router ids must be the retained ones before anything else is trusted.
        for (std::int32_t column = 0; column < kColumns; ++column) {
            for (std::size_t slot = 0; slot < kSlots; ++slot) {
                require(cpu_trace[column].router.ids[slot] == kExpectedIds[column][slot],
                        "CPU reference router id disagrees with the retained real route");
                require(fixture.retained_ids[column][slot] == kExpectedIds[column][slot],
                        "retained ids file disagrees with the receipt");
            }
            for (std::size_t slot = 0; slot < kSlots; ++slot) {
                require(nonzero[cpu_trace[column].router.ids[slot]],
                        "a routed id names a zero expert record (zero cannot count as coverage)");
            }
        }

        std::printf("cpu reference done\n");
        // Device uploads.
        DeviceBuffer bank_device = upload(fixture.bank.data(), fixture.bank.size());
        DeviceBuffer dense_gate_device = upload(fixture.dense_gate.data(), fixture.dense_gate.size() * 2);
        DeviceBuffer dense_up_device = upload(fixture.dense_up.data(), fixture.dense_up.size() * 2);
        DeviceBuffer dense_down_device = upload(fixture.dense_down.data(), fixture.dense_down.size() * 2);
        DeviceBuffer pre_norm_device = upload(fixture.pre_ffn_norm.data(), fixture.pre_ffn_norm.size() * 2);
        DeviceBuffer post_norm_1_device = upload(fixture.post_ffn_norm_1.data(), fixture.post_ffn_norm_1.size() * 2);
        DeviceBuffer pre_norm_2_device = upload(fixture.pre_ffn_norm_2.data(), fixture.pre_ffn_norm_2.size() * 2);
        DeviceBuffer post_norm_2_device = upload(fixture.post_ffn_norm_2.data(), fixture.post_ffn_norm_2.size() * 2);
        DeviceBuffer post_norm_device = upload(fixture.post_ffn_norm.data(), fixture.post_ffn_norm.size() * 2);
        DeviceBuffer router_proj_device = upload(fixture.router_proj.data(), fixture.router_proj.size() * 2);
        DeviceBuffer router_scale_device = upload(fixture.router_scale.data(), fixture.router_scale.size() * 2);
        DeviceBuffer per_expert_scale_device =
            upload(fixture.per_expert_scale.data(), fixture.per_expert_scale.size() * 2);

        std::vector<std::uint16_t> residual_columns(static_cast<std::size_t>(kColumns) * kHidden);
        for (std::int32_t column = 0; column < kColumns; ++column) {
            std::copy(fixture.residual[column].begin(), fixture.residual[column].end(),
                      residual_columns.begin() + static_cast<std::ptrdiff_t>(column * kHidden));
        }
        DeviceBuffer residual_device = upload(residual_columns.data(), residual_columns.size() * 2);
        DeviceBuffer out_device(static_cast<std::size_t>(kColumns) * kHidden * 2);

        gpu::BlockWeights block_weights;
        block_weights.dense_gate = static_cast<const std::uint16_t*>(dense_gate_device.p);
        block_weights.dense_up = static_cast<const std::uint16_t*>(dense_up_device.p);
        block_weights.dense_down = static_cast<const std::uint16_t*>(dense_down_device.p);
        block_weights.pre_ffn_norm = static_cast<const std::uint16_t*>(pre_norm_device.p);
        block_weights.post_ffn_norm_1 = static_cast<const std::uint16_t*>(post_norm_1_device.p);
        block_weights.pre_ffn_norm_2 = static_cast<const std::uint16_t*>(pre_norm_2_device.p);
        block_weights.post_ffn_norm_2 = static_cast<const std::uint16_t*>(post_norm_2_device.p);
        block_weights.post_ffn_norm = static_cast<const std::uint16_t*>(post_norm_device.p);
        block_weights.router.projection = static_cast<const std::uint16_t*>(router_proj_device.p);
        block_weights.router.scale = static_cast<const std::uint16_t*>(router_scale_device.p);
        block_weights.router.per_expert_scale =
            static_cast<const std::uint16_t*>(per_expert_scale_device.p);
        block_weights.router.experts = static_cast<std::int32_t>(kExperts);
        block_weights.router.hidden = static_cast<std::int32_t>(kHidden);
        block_weights.dense_intermediate = kDense;
        block_weights.eps = eps;
        block_weights.layer_scalar = layer_scalar;

        gpu::BlockWorkspace workspace;
        workspace.prepare(geometry, kDense, kColumns);

        const std::uint16_t* residual_ptr = static_cast<const std::uint16_t*>(residual_device.p);
        std::uint16_t* out_ptr = static_cast<std::uint16_t*>(out_device.p);
        const auto* bank_ptr = static_cast<const std::byte*>(bank_device.p);

        std::printf("device uploads done; launching production block\n");
        const auto gpu_started = std::chrono::steady_clock::now();
        gpu::moe_block_forward(geometry, bank_ptr, block_weights, residual_ptr, out_ptr, workspace,
                               canon::GateFunction::kGegluTanh, nullptr,
                               gpuops::Traversal::k64, gpu::DenseRoute::kRegistered);
        test::cuda_synchronize(nullptr);
        const double production_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - gpu_started).count();
        require(workspace.guards_intact(), "production block overwrote a workspace guard byte");
        const std::vector<std::int32_t> router_error =
            test::from_device<std::int32_t>(workspace.router_error(), kColumns);
        for (std::int32_t column = 0; column < kColumns; ++column) {
            require(router_error[column] == 0,
                    "the production router failed closed on finite real weights");
        }
        StageSnapshot production = snapshot(workspace);
        production.out = from_device_words(out_ptr, static_cast<std::size_t>(kColumns) * kHidden);
        std::printf("gpu-production: 2 real columns in %.3fs, guards ok\n", production_seconds);

        // G2: router bit identity with the CPU reference.
        for (std::int32_t column = 0; column < kColumns; ++column) {
            const auto ids = slice_column(production.ids, column, kSlots);
            std::vector<std::uint32_t> expected_ids(cpu_trace[column].router.ids.begin(),
                                                    cpu_trace[column].router.ids.end());
            std::vector<std::uint32_t> retained(fixture.retained_ids[column].begin(),
                                                fixture.retained_ids[column].end());
            require(ids == expected_ids, "GPU router ids differ from the CPU reference");
            require(ids == retained, "GPU router ids differ from the retained real route");
            require(bits_equal(slice_column(production.logits, column, kExperts),
                               cpu_trace[column].router.logits),
                    "GPU router logits are not bit-identical to the CPU reference");
            require(bits_equal(slice_column(production.weights, column, kSlots),
                               std::vector<float>(cpu_trace[column].router.weights.begin(),
                                                  cpu_trace[column].router.weights.end())),
                    "GPU router weights are not bit-identical to the CPU reference");
            require(bits_equal(slice_column(production.query, column, kHidden),
                               cpu_trace[column].router.query),
                    "GPU router q is not bit-identical to the CPU reference");
        }
        std::printf("router: ids exact and q/logits/weights bit-identical (2 real columns)\n");

        // G3/G5: experts and boundary stages, each from the GPU's own inputs.
        for (std::int32_t column = 0; column < kColumns; ++column) {
            const auto ids_words = slice_column(production.ids, column, kSlots);
            const auto weights_words = slice_column(production.weights, column, kSlots);
            const auto expert_input = slice_column(production.expert_input, column, kHidden);
            const auto expected_expert_input =
                cpu_rmsnorm_bf16(fixture.residual[column], fixture.pre_ffn_norm_2, eps);
            require_bits(expert_input, expected_expert_input, "expert input norm");

            std::vector<std::uint16_t> gpu_experts(static_cast<std::size_t>(kSlots) * kHidden);
            for (std::size_t slot = 0; slot < kSlots; ++slot) {
                const auto y = expert_slot(production.experts, column, slot);
                std::copy(y.begin(), y.end(),
                          gpu_experts.begin() + static_cast<std::ptrdiff_t>(slot * kHidden));
                std::vector<std::uint16_t> expected(kHidden);
                reference::expert_forward(geometry, reference_weights.bank, ids_words[slot],
                                          expert_input, expected, canon::GateFunction::kGegluTanh);
                require_bits(y, expected, "expert slot " + std::to_string(slot) + " case " +
                                              std::to_string(column));
                require_bits(y, cpu_trace[column].expert_out[slot],
                             "expert slot vs CPU block trace " + std::to_string(slot));
                const double norm =
                    std::sqrt(std::inner_product(y.begin(), y.end(), y.begin(), 0.0,
                                                 std::plus<>(),
                                                 [](std::uint16_t a, std::uint16_t b) {
                                                     const double av = bf16_to_f32(a);
                                                     const double bv = bf16_to_f32(b);
                                                     return av * bv;
                                                 }));
                require(norm > 0.0, "a routed real expert produced an all-zero output");
            }
            const auto expected_moe = cpu_combine(gpu_experts, weights_words, ids_words, kHidden);
            require_bits(slice_column(production.moe_out, column, kHidden), expected_moe,
                         "expert-id-order combine");
            require_bits(slice_column(production.h1, column, kHidden),
                         cpu_rmsnorm_bf16(slice_column(production.dense_out, column, kHidden),
                                          fixture.post_ffn_norm_1, eps),
                         "post_ffn_norm_1");
            const auto moe_column = slice_column(production.moe_out, column, kHidden);
            const auto expected_h2 = cpu_rmsnorm_bf16(moe_column, fixture.post_ffn_norm_2, eps);
            require_bits(slice_column(production.h2, column, kHidden), expected_h2,
                         "post_ffn_norm_2");
            const auto expected_mixed =
                cpu_mix(slice_column(production.h1, column, kHidden),
                        slice_column(production.h2, column, kHidden));
            require_bits(slice_column(production.mixed, column, kHidden), widen(expected_mixed),
                         "h1+h2 mix");
            const auto expected_final =
                cpu_rmsnorm_f32(widen(expected_mixed), fixture.post_ffn_norm, eps);
            require_bits(slice_column(production.final_norm, column, kHidden), expected_final,
                         "final norm");
            const auto expected_out =
                cpu_final_scale(fixture.residual[column], expected_final, layer_scalar);
            require_bits(slice_column(production.out, column, kHidden), expected_out,
                         "final residual add + layer scalar");
            // The canonical GeGLU on the GPU's own gate/up must equal the canonical CPU product.
            const auto gpu_gate = slice_column(production.dense_gate, column, kDense);
            const auto gpu_up = slice_column(production.dense_up, column, kDense);
            std::vector<std::uint16_t> expected_middle(kDense);
            for (std::size_t i = 0; i < kDense; ++i) {
                expected_middle[i] = canon::geglu_bf16(gpu_gate[i], gpu_up[i]);
            }
            require_bits(slice_column(production.dense_middle, column, kDense), expected_middle,
                         "canonical GeGLU");
            require_bits(slice_column(production.pre_norm, column, kHidden),
                         cpu_rmsnorm_bf16(fixture.residual[column], fixture.pre_ffn_norm, eps),
                         "pre_ffn_norm");
        }
        std::printf(
            "boundaries: experts/GeGLU/norms/combine/mix/final-scale bit-identical "
            "(2 real columns, 16 routed experts)\n");

        // G4: the dense reduction bound, each arm against its own FP64 ideal.
        for (std::int32_t column = 0; column < kColumns; ++column) {
            const auto pre = slice_column(production.pre_norm, column, kHidden);
            const auto gate = slice_column(production.dense_gate, column, kDense);
            const auto up = slice_column(production.dense_up, column, kDense);
            const auto middle = slice_column(production.dense_middle, column, kDense);
            const auto dense_output = slice_column(production.dense_out, column, kHidden);
            const std::string suffix = " case " + std::to_string(column);
            report_bound("production gate" + suffix,
                         check_dense_bound(fixture.dense_gate, kDense, kHidden, pre, gate,
                                           "production gate"));
            report_bound("production up" + suffix,
                         check_dense_bound(fixture.dense_up, kDense, kHidden, pre, up,
                                           "production up"));
            report_bound("production down" + suffix,
                         check_dense_bound(fixture.dense_down, kHidden, kDense, middle,
                                           dense_output, "production down"));
        }
        // CPU reference arm within the same bound (independent reduction order, same values).
        for (std::int32_t column = 0; column < kColumns; ++column) {
            const auto cpu_pre = cpu_rmsnorm_bf16(fixture.residual[column], fixture.pre_ffn_norm, eps);
            const std::string suffix = " case " + std::to_string(column);
            report_bound("cpu gate" + suffix,
                         check_dense_bound(fixture.dense_gate, kDense, kHidden, cpu_pre,
                                           cpu_trace[column].dense_gate, "cpu gate"));
            report_bound("cpu up" + suffix,
                         check_dense_bound(fixture.dense_up, kDense, kHidden, cpu_pre,
                                           cpu_trace[column].dense_up, "cpu up"));
            report_bound("cpu down" + suffix,
                         check_dense_bound(fixture.dense_down, kHidden, kDense,
                                           cpu_trace[column].dense_middle,
                                           cpu_trace[column].dense_out, "cpu down"));
        }

        // G6: the exact-serial diagnostic arm must be bit-identical to the CPU reference.
        gpu::moe_block_forward(geometry, bank_ptr, block_weights, residual_ptr, out_ptr, workspace,
                               canon::GateFunction::kGegluTanh, nullptr,
                               gpuops::Traversal::k64, gpu::DenseRoute::kSerialDiagnostic);
        test::cuda_synchronize(nullptr);
        require(workspace.guards_intact(), "serial block overwrote a workspace guard byte");
        StageSnapshot serial = snapshot(workspace);
        serial.out = from_device_words(out_ptr, static_cast<std::size_t>(kColumns) * kHidden);
        for (std::int32_t column = 0; column < kColumns; ++column) {
            require_bits(slice_column(serial.dense_gate, column, kDense),
                         cpu_trace[column].dense_gate, "serial dense gate");
            require_bits(slice_column(serial.dense_up, column, kDense), cpu_trace[column].dense_up,
                         "serial dense up");
            require_bits(slice_column(serial.dense_middle, column, kDense),
                         cpu_trace[column].dense_middle, "serial dense middle");
            require_bits(slice_column(serial.dense_out, column, kHidden), cpu_trace[column].dense_out,
                         "serial dense out");
            require_bits(slice_column(serial.h1, column, kHidden), cpu_trace[column].h1, "serial h1");
            require_bits(slice_column(serial.moe_out, column, kHidden), cpu_trace[column].moe_out,
                         "serial moe");
            require_bits(slice_column(serial.h2, column, kHidden), cpu_trace[column].h2, "serial h2");
            require_bits(slice_column(serial.mixed, column, kHidden), cpu_trace[column].mixed,
                         "serial mixed");
            require_bits(slice_column(serial.final_norm, column, kHidden), cpu_trace[column].final_norm,
                         "serial final norm");
            require_bits(slice_column(serial.out, column, kHidden), cpu_out[column], "serial out");
        }
        std::printf("serial-diagnostic: full block bit-identical to the CPU reference (real weights)\n");

        // Diagnostic HF comparison: not a bit-equality gate. These are the retained HF arms; the
        // expert arms decode the same represented weights in FP32, so their distance is reduction
        // order and represented-vs-source representation, never a kernel identity claim.
        std::printf("hf-diagnostic (relative L2; not a gate):\n");
        for (std::int32_t column_index = 0; column_index < kColumns; ++column_index) {
            const HfStage hf = load_hf_stage(directory, column_index);
            const auto print_one = [&](const char* name, const std::vector<std::uint16_t>& gpu_stage,
                                      std::size_t width, const std::vector<float>& hf_stage) {
                std::printf("  case %d %-12s production=%.6g\n", column_index, name,
                            rel_l2(widen(slice_column(gpu_stage, column_index, width)), hf_stage));
            };
            print_one("dense_gate", production.dense_gate, kDense, hf.dense_gate);
            print_one("dense_up", production.dense_up, kDense, hf.dense_up);
            print_one("dense_middle", production.dense_middle, kDense, hf.dense_middle);
            print_one("dense", production.dense_out, kHidden, hf.dense);
            print_one("h1", production.h1, kHidden, hf.h1);
            print_one("moe", production.moe_out, kHidden, hf.moe);
            print_one("h2", production.h2, kHidden, hf.h2);
            std::printf("  case %d %-12s production=%.6g\n", column_index, "mixed",
                        rel_l2(slice_column(production.mixed, column_index, kHidden), hf.mixed));
            print_one("final_norm", production.final_norm, kHidden, hf.final_norm);
            print_one("out", production.out, kHidden, hf.out);
            for (std::size_t slot = 0; slot < kSlots; ++slot) {
                const auto gpu_expert = widen(expert_slot(production.experts, column_index, slot));
                std::printf("  case %d expert%-2zu    production=%.6g\n", column_index, slot,
                            rel_l2(gpu_expert, hf.experts[slot]));
            }
            // The serial diagnostic arm's dense stages against the same HF files, for context.
            std::printf("  case %d serial-dense_gate=%.6g serial-dense=%.6g\n", column_index,
                        rel_l2(widen(slice_column(serial.dense_gate, column_index, kDense)), hf.dense_gate),
                        rel_l2(widen(slice_column(serial.dense_out, column_index, kHidden)), hf.dense));
        }

        diagnose_first_divergence(
            [&] {
                StageSnapshot cpu;
                for (std::int32_t column = 0; column < kColumns; ++column) {
                    cpu.dense_gate.insert(cpu.dense_gate.end(), cpu_trace[column].dense_gate.begin(),
                                          cpu_trace[column].dense_gate.end());
                    cpu.dense_up.insert(cpu.dense_up.end(), cpu_trace[column].dense_up.begin(),
                                        cpu_trace[column].dense_up.end());
                    cpu.dense_middle.insert(cpu.dense_middle.end(),
                                            cpu_trace[column].dense_middle.begin(),
                                            cpu_trace[column].dense_middle.end());
                    cpu.dense_out.insert(cpu.dense_out.end(), cpu_trace[column].dense_out.begin(),
                                         cpu_trace[column].dense_out.end());
                    cpu.h1.insert(cpu.h1.end(), cpu_trace[column].h1.begin(),
                                  cpu_trace[column].h1.end());
                    cpu.moe_out.insert(cpu.moe_out.end(), cpu_trace[column].moe_out.begin(),
                                       cpu_trace[column].moe_out.end());
                    cpu.h2.insert(cpu.h2.end(), cpu_trace[column].h2.begin(),
                                  cpu_trace[column].h2.end());
                    cpu.final_norm.insert(cpu.final_norm.end(),
                                          cpu_trace[column].final_norm.begin(),
                                          cpu_trace[column].final_norm.end());
                    cpu.out.insert(cpu.out.end(), cpu_out[column].begin(), cpu_out[column].end());
                }
                return cpu;
            }(),
            production);

        const double total_seconds = elapsed_s();
        std::printf(
            "real gpu moe block: all gates passed; total=%.3fs (cpu=%.3fs gpu-production=%.3fs "
            "bank-verify=%.3fs)\n",
            total_seconds, cpu_seconds, production_seconds, verify_seconds);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
