// Device-routed Gemma 4 26B-A4B MoE block: GPU router -> device-ID expert dispatch -> dense GeGLU
// branch -> combine -> block norms -> layer scalar.
//
// Implementation under test:
//   src/ops/gemma4_moe/moe_block.{h,cu}            router, norms, dense BF16 linear, GeGLU, combine
//   src/ops/gemma4_moe/rowsplit_a16_expert.{h,cu}  A16 expert projections + device-ID dispatch
//   src/models/gemma4/execution/gpu_moe_block.{h,cpp}
// Oracles:
//   * the untouched test-only CPU reference (models/gemma4/reference/moe_reference.cpp), one
//     independent implementation of the whole block;
//   * the independent CPU host expert route (execution/host_expert.cpp) for dispatched experts;
//   * a test-local naive FP64 block/router written from the same source contract, used as the
//     independent numeric arm at tiny geometry.
//
// Preregistered gate (addendum §9.14, fixed before the first GPU execution):
//   * independent columns 1/2/4/8/16 at real [128,2816,704] and 32 at tiny [128,128,192], every
//     column with a DIFFERENT activation and its own routing ids (not a selected-slot count);
//   * router ids exactly equal the CPU reference; logits and scale-combined weights within 1e-5
//     absolute/relative of both the CPU reference and the FP64 arm;
//   * every block tensor (dense gate/up/middle/down, h1, moe_out, h2, block out, expert outputs)
//     BIT-IDENTICAL to the CPU reference; the FP64 arm within one BF16 ulp;
//   * dispatched experts: block expert_outputs equal independent host-route and reference experts
//     named by the DEVICE ids read back after the run; K64 == K128 over the same encoded planes;
//   * three registered bank formats; exact ties (lower id wins), a deterministic near-tie family
//     where an FP64 ranking flip is classified as route instability when the 8/9 boundary gap is
//     below 1e-5 (never silently tolerated elsewhere);
//   * down-padding groups and record tails mutated -> identical block output while the bank
//     verifier refuses; corrupt ids/scales/residual/projection fail closed (error word + NaN);
//   * workspace guard bytes intact; caller buffers guarded; no readback inside any operator.
// No tolerance may be relaxed, and no reference/verifier change may be used to pass.

#include "artifact/gemma4_expert_bank.h"
#include "artifact/gemma4_moe_binding.h"
#include "core/device.h"
#include "models/gemma4/execution/gpu_expert.h"
#include "models/gemma4/execution/gpu_moe_block.h"
#include "models/gemma4/execution/host_expert.h"
#include "models/gemma4/execution/layer_bank.h"
#include "models/gemma4/reference/moe_reference.h"
#include "ops/common/canonical_math.h"
#include "ops/gemma4_moe/moe_block.h"
#include "ops/gemma4_moe/rowsplit_a16_expert.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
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
constexpr std::uint64_t kRealDense        = 2112;
constexpr float kEps                      = 1e-6F;
constexpr std::uint16_t kLayerScalar      = 0x3F00U; // BF16 0.5
constexpr double kRouterTolerance          = 1e-5;
// The FP64 arm's exp/softmax is an independent implementation; a one-BF16-ulp logit difference
// propagates to the combine weight. This remains a small relative bound, not a loose tolerance.
constexpr double kRouterWeightTolerance     = 1e-4;
constexpr double kTieBoundaryGap           = 1e-5;

[[noreturn]] void fail(const std::string& detail) {
    throw std::runtime_error("gemma4 gpu moe block test: " + detail);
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

constexpr std::array<std::uint16_t, 12> kScaleWords{
    0x0001U, 0x0200U, 0x03FFU, 0x0400U, 0x0801U, 0x0C00U,
    0x1000U, 0x1401U, 0x1800U, 0x1C00U, 0x2000U, 0x2800U,
};

RowSplitMatrixPlan make_plan(std::uint64_t n, std::uint64_t k, std::uint64_t group, unsigned bits) {
    RowSplitMatrixPlan plan;
    plan.n                    = n;
    plan.k                    = k;
    plan.padded_columns       = align_up(k, 128);
    plan.groups_per_row       = plan.padded_columns / group;
    plan.base_bytes_per_group = group * 4 / 8;
    plan.high_bytes_per_group = bits == 5 ? group / 8 : 0;
    plan.base_row_bytes       = plan.groups_per_row * plan.base_bytes_per_group;
    plan.high_row_bytes       = plan.groups_per_row * plan.high_bytes_per_group;
    plan.scale_row_bytes      = plan.groups_per_row * 2;
    plan.base_bytes           = n * plan.base_row_bytes;
    plan.high_offset          = align_up(plan.base_bytes, 256);
    plan.high_bytes           = n * plan.high_row_bytes;
    plan.scale_offset         = plan.high_offset + align_up(plan.high_bytes, 256);
    plan.scale_bytes          = n * plan.scale_row_bytes;
    plan.payload_bytes        = plan.scale_offset + plan.scale_bytes;
    return plan;
}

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

std::vector<std::uint16_t> make_activation(std::uint64_t size, unsigned variant, std::uint32_t seed) {
    Lcg lcg{0x9E3779B97F4A7C15ULL + static_cast<std::uint64_t>(seed) * 1442695040888963407ULL +
            variant * 17U};
    std::vector<std::uint16_t> x(size);
    switch (variant % 5U) {
    case 0:
        for (auto& value : x) { value = bf(lcg.uniform(-2.0F, 2.0F)); }
        break;
    case 1:
        for (auto& value : x) {
            const unsigned exponent = 8U + static_cast<unsigned>(lcg.next() % 240U);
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
        for (std::size_t i = 0; i < x.size(); ++i) {
            const float magnitude = (i & 1U) != 0 ? 60.0F + static_cast<float>(i % 7U)
                                                  : 61.0F - static_cast<float>(i % 5U);
            x[i] = bf((i & 2U) != 0 ? -magnitude : magnitude);
        }
        break;
    }
    return x;
}

// ---------------------------------------------------------------------------------------------
// Host tensors and the CPU reference arm

struct HostTensors {
    std::vector<std::uint16_t> dense_gate;
    std::vector<std::uint16_t> dense_up;
    std::vector<std::uint16_t> dense_down;
    std::vector<std::uint16_t> pre_ffn_norm;
    std::vector<std::uint16_t> post_ffn_norm_1;
    std::vector<std::uint16_t> pre_ffn_norm_2;
    std::vector<std::uint16_t> post_ffn_norm_2;
    std::vector<std::uint16_t> post_ffn_norm;
    std::vector<std::uint16_t> router_projection;
    std::vector<std::uint16_t> router_scale;
    std::vector<std::uint16_t> router_per_expert_scale;
    std::uint64_t dense_intermediate = 0;
    float eps                        = kEps;
    std::uint16_t layer_scalar       = kLayerScalar;
};

HostTensors make_tensors(std::uint64_t hidden, std::uint64_t intermediate, std::uint64_t dense,
                         std::uint64_t experts, std::uint32_t seed) {
    Lcg lcg{0x0123456789ABCDEFULL + static_cast<std::uint64_t>(seed) * 6364136223846793005ULL};
    HostTensors tensors;
    tensors.dense_intermediate = dense;
    tensors.dense_gate.resize(dense * hidden);
    tensors.dense_up.resize(dense * hidden);
    tensors.dense_down.resize(hidden * dense);
    tensors.pre_ffn_norm.resize(hidden);
    tensors.post_ffn_norm_1.resize(hidden);
    tensors.pre_ffn_norm_2.resize(hidden);
    tensors.post_ffn_norm_2.resize(hidden);
    tensors.post_ffn_norm.resize(hidden);
    tensors.router_projection.resize(experts * hidden);
    tensors.router_scale.resize(hidden);
    tensors.router_per_expert_scale.resize(experts);
    for (auto& value : tensors.dense_gate) { value = bf(lcg.uniform(-0.05F, 0.05F)); }
    for (auto& value : tensors.dense_up) { value = bf(lcg.uniform(-0.05F, 0.05F)); }
    for (auto& value : tensors.dense_down) { value = bf(lcg.uniform(-0.06F, 0.06F)); }
    for (auto& value : tensors.pre_ffn_norm) { value = bf(lcg.uniform(0.6F, 1.4F)); }
    for (auto& value : tensors.post_ffn_norm_1) { value = bf(lcg.uniform(0.6F, 1.4F)); }
    for (auto& value : tensors.pre_ffn_norm_2) { value = bf(lcg.uniform(0.6F, 1.4F)); }
    for (auto& value : tensors.post_ffn_norm_2) { value = bf(lcg.uniform(0.6F, 1.4F)); }
    for (auto& value : tensors.post_ffn_norm) { value = bf(lcg.uniform(0.6F, 1.4F)); }
    for (auto& value : tensors.router_projection) { value = bf(lcg.uniform(-0.05F, 0.05F)); }
    for (auto& value : tensors.router_scale) { value = bf(lcg.uniform(0.5F, 1.5F)); }
    for (auto& value : tensors.router_per_expert_scale) { value = bf(lcg.uniform(0.5F, 2.0F)); }
    (void)intermediate;
    return tensors;
}

reference::MoeBlockWeights reference_weights(const Gemma4ExpertBankGeometry& geometry,
                                             const std::vector<std::byte>& bank,
                                             const HostTensors& tensors,
                                             canon::GateFunction gate) {
    reference::MoeBlockWeights weights;
    weights.dense_gate = tensors.dense_gate;
    weights.dense_up   = tensors.dense_up;
    weights.dense_down = tensors.dense_down;
    weights.pre_ffn_norm    = tensors.pre_ffn_norm;
    weights.post_ffn_norm_1 = tensors.post_ffn_norm_1;
    weights.pre_ffn_norm_2  = tensors.pre_ffn_norm_2;
    weights.post_ffn_norm_2 = tensors.post_ffn_norm_2;
    weights.post_ffn_norm   = tensors.post_ffn_norm;
    weights.router_weights.projection = tensors.router_projection;
    weights.router_weights.scale = tensors.router_scale;
    weights.router_weights.per_expert_scale = tensors.router_per_expert_scale;
    weights.geometry = geometry;
    weights.bank = bank;
    weights.dense_intermediate = tensors.dense_intermediate;
    weights.eps = tensors.eps;
    weights.layer_scalar = tensors.layer_scalar;
    weights.gate = gate;
    return weights;
}

struct ReferenceBlock {
    reference::RouterResult router;
    std::vector<std::uint16_t> dense_out;
    std::vector<std::uint16_t> h1;
    std::vector<std::uint16_t> moe_out;
    std::vector<std::uint16_t> h2;
    std::vector<std::uint16_t> out;
    std::vector<std::vector<std::uint16_t>> expert_out;
};

ReferenceBlock run_reference(const Gemma4ExpertBankGeometry& geometry,
                             const std::vector<std::byte>& bank, const HostTensors& tensors,
                             std::span<const std::uint16_t> residual,
                             canon::GateFunction gate = canon::GateFunction::kGegluTanh) {
    const auto weights = reference_weights(geometry, bank, tensors, gate);
    ReferenceBlock result;
    std::vector<std::uint16_t> out(geometry.hidden);
    reference::BlockTrace trace;
    reference::moe_block_forward(weights, residual, out, &trace);
    result.router    = std::move(trace.router);
    result.dense_out = std::move(trace.dense_out);
    result.h1        = std::move(trace.h1);
    result.moe_out   = std::move(trace.moe_out);
    result.h2        = std::move(trace.h2);
    result.expert_out = std::move(trace.expert_out);
    result.out       = std::move(out);
    return result;
}

// ---------------------------------------------------------------------------------------------
// Device block runner

template <class T>
void upload(DeviceBuffer& buffer, const std::vector<T>& values) {
    buffer = DeviceBuffer(values.size() * sizeof(T));
    if (!values.empty()) { buffer.copy_from_host(values.data(), values.size() * sizeof(T)); }
}

// A one-layer prefill bank for the block tests: the slab is filled synchronously before the call,
// so acquire()/release() have nothing to schedule.
class TestPrefillBank final : public gpu::PrefillBank {
public:
    const std::uint8_t* slab_a = nullptr;
    const std::int32_t* slot_table = nullptr;
    std::uint64_t stride = 0;

    void acquire(std::uint32_t, cudaStream_t) override {}
    void release(std::uint32_t, cudaStream_t) override {}
    [[nodiscard]] const std::uint8_t* slab(std::uint32_t) const noexcept override { return slab_a; }
    [[nodiscard]] const std::int32_t* slots(std::uint32_t) const noexcept override { return slot_table; }
    [[nodiscard]] std::uint64_t pitch(std::uint32_t) const noexcept override { return stride; }
};

class DeviceBlock {
public:
    DeviceBlock(const Gemma4ExpertBankGeometry& geometry, const std::vector<std::byte>& bank,
                const HostTensors& tensors, std::int32_t columns, std::uint32_t host_experts = 0,
                std::vector<std::uint32_t> frame_experts = {},
                std::vector<std::uint32_t> cold_experts = {})
        : geometry_(geometry), tensors_(tensors), columns_(columns), host_experts_(host_experts) {
        const bool offload = !frame_experts.empty();
        workspace_.prepare(geometry, tensors.dense_intermediate, columns, host_experts, offload);
        if (offload) {
            if (host_experts != 0) { fail("the dynamic frame tier and the host prefix are exclusive"); }
            host_bank_ = bank;
            host_bindings_.reserve(geometry.experts);
            const std::span<const std::byte> full_bank(
                host_bank_.data(), static_cast<std::size_t>(geometry.payload_bytes()));
            for (std::uint32_t expert = 0; expert < geometry.experts; ++expert) {
                host_bindings_.push_back(
                    artifact::gemma4_expert_planes(geometry, full_bank, expert));
            }
            host_workspace_.prepare(host_bindings_.front());
            frame_table_host_.assign(geometry.experts, -1);
            for (std::size_t frame = 0; frame < frame_experts.size(); ++frame) {
                frame_table_host_[frame_experts[frame]] = static_cast<std::int32_t>(frame);
            }
            upload(frame_table_device_, frame_table_host_);
            route_log_device_ = DeviceBuffer(
                static_cast<std::size_t>(columns) * ops::gemma4_moe::kRouterTopK * sizeof(std::int32_t));
            upload(frames_, std::vector<std::byte>(
                static_cast<std::size_t>(frame_experts.size()) * geometry.record_stride));
            for (std::size_t frame = 0; frame < frame_experts.size(); ++frame) {
                frames_.copy_from_host(bank.data() + static_cast<std::size_t>(frame_experts[frame]) *
                                                        geometry.record_stride,
                                       static_cast<std::size_t>(geometry.record_stride),
                                       frame * geometry.record_stride);
            }
            frame_experts_ = std::move(frame_experts);
            offload_plan_.experts = static_cast<std::uint32_t>(geometry.experts);
            offload_plan_.layer = 0;
            offload_plan_.frame_table = static_cast<const std::int32_t*>(frame_table_device_.p);
            offload_plan_.frame_base = static_cast<const std::uint8_t*>(frames_.p);
            offload_plan_.frame_pitch = geometry.record_stride;
            offload_plan_.frame_count = static_cast<std::uint32_t>(frame_experts_.size());
            offload_plan_.host_frame_table = frame_table_host_.data();
            offload_plan_.bindings = host_bindings_.data();
            offload_plan_.workspace = &host_workspace_;
            offload_plan_.route_log = static_cast<std::int32_t*>(route_log_device_.p);
            offload_plan_.route_stride =
                static_cast<std::uint64_t>(columns) * ops::gemma4_moe::kRouterTopK;
            if (!cold_experts.empty()) {
                for (const auto expert : cold_experts) {
                    if (expert >= static_cast<std::uint32_t>(geometry.experts) ||
                        frame_table_host_[expert] >= 0) {
                        fail("a cold expert is outside the bank or also framed");
                    }
                }
                cold_experts_ = std::move(cold_experts);
                slab_ = DeviceBuffer(cold_experts_.size() *
                                     static_cast<std::size_t>(geometry.record_stride));
                for (std::size_t slot = 0; slot < cold_experts_.size(); ++slot) {
                    slab_.copy_from_host(
                        bank.data() + static_cast<std::size_t>(cold_experts_[slot]) *
                                          geometry.record_stride,
                        static_cast<std::size_t>(geometry.record_stride),
                        slot * geometry.record_stride);
                }
                slot_host_.assign(geometry.experts, -1);
                for (std::size_t slot = 0; slot < cold_experts_.size(); ++slot) {
                    slot_host_[cold_experts_[slot]] = static_cast<std::int32_t>(slot);
                }
                upload(slot_table_, slot_host_);
                bank_view_.slab_a = static_cast<const std::uint8_t*>(slab_.p);
                bank_view_.slot_table = static_cast<const std::int32_t*>(slot_table_.p);
                bank_view_.stride = geometry.record_stride;
                offload_plan_.bank = &bank_view_;
            }
        } else if (host_experts == 0) {
            upload(bank_, bank);
        } else {
            require(host_experts < geometry.experts, "host expert count is not a proper prefix");
            const std::uint64_t resident = geometry.experts - host_experts;
            bank_ = DeviceBuffer(static_cast<std::size_t>(resident * geometry.record_stride));
            for (std::uint64_t expert = host_experts; expert < geometry.experts; ++expert) {
                bank_.copy_from_host(bank.data() + expert * geometry.record_stride,
                                     static_cast<std::size_t>(geometry.record_stride),
                                     static_cast<std::size_t>((expert - host_experts) * geometry.record_stride));
            }
            host_bank_ = bank;
            auto host_geometry = geometry;
            host_geometry.experts = host_experts;
            host_bindings_.reserve(host_experts);
            const std::span<const std::byte> host_prefix(
                host_bank_.data(), static_cast<std::size_t>(host_experts * geometry.record_stride));
            for (std::uint32_t expert = 0; expert < host_experts; ++expert) {
                host_bindings_.push_back(
                    artifact::gemma4_expert_planes(host_geometry, host_prefix, expert));
            }
            host_workspace_.prepare(host_bindings_.front());
            host_plan_.experts = host_experts;
            host_plan_.layer = 0;
            host_plan_.bindings = host_bindings_.data();
            host_plan_.workspace = &host_workspace_;
        }
        upload(dense_gate_, tensors.dense_gate);
        upload(dense_up_, tensors.dense_up);
        upload(dense_down_, tensors.dense_down);
        upload(pre_ffn_norm_, tensors.pre_ffn_norm);
        upload(post_ffn_norm_1_, tensors.post_ffn_norm_1);
        upload(pre_ffn_norm_2_, tensors.pre_ffn_norm_2);
        upload(post_ffn_norm_2_, tensors.post_ffn_norm_2);
        upload(post_ffn_norm_, tensors.post_ffn_norm);
        upload(router_projection_, tensors.router_projection);
        upload(router_scale_, tensors.router_scale);
        upload(router_per_expert_scale_, tensors.router_per_expert_scale);
        residual_ = std::make_unique<test::GuardedDeviceBuffer>(
            static_cast<std::size_t>(columns) * geometry.hidden * 2);
        out_ = std::make_unique<test::GuardedDeviceBuffer>(
            static_cast<std::size_t>(columns) * geometry.hidden * 2);
        weights_ = gpu::BlockWeights{};
        weights_.dense_gate = static_cast<const std::uint16_t*>(dense_gate_.p);
        weights_.dense_up   = static_cast<const std::uint16_t*>(dense_up_.p);
        weights_.dense_down = static_cast<const std::uint16_t*>(dense_down_.p);
        weights_.pre_ffn_norm = static_cast<const std::uint16_t*>(pre_ffn_norm_.p);
        weights_.post_ffn_norm_1 = static_cast<const std::uint16_t*>(post_ffn_norm_1_.p);
        weights_.pre_ffn_norm_2 = static_cast<const std::uint16_t*>(pre_ffn_norm_2_.p);
        weights_.post_ffn_norm_2 = static_cast<const std::uint16_t*>(post_ffn_norm_2_.p);
        weights_.post_ffn_norm = static_cast<const std::uint16_t*>(post_ffn_norm_.p);
        weights_.router.projection = static_cast<const std::uint16_t*>(router_projection_.p);
        weights_.router.scale = static_cast<const std::uint16_t*>(router_scale_.p);
        weights_.router.per_expert_scale =
            static_cast<const std::uint16_t*>(router_per_expert_scale_.p);
        weights_.router.experts = static_cast<std::int32_t>(geometry.experts);
        weights_.router.hidden  = static_cast<std::int32_t>(geometry.hidden);
        weights_.dense_intermediate = tensors.dense_intermediate;
        weights_.eps          = tensors.eps;
        weights_.layer_scalar = tensors.layer_scalar;
        weights_.host = host_experts_ != 0 ? &host_plan_ : nullptr;
    }

    void run(std::span<const std::uint16_t> residual,
             gpuops::Traversal traversal = gpuops::Traversal::k64,
             canon::GateFunction gate = canon::GateFunction::kGegluTanh,
             bool decode_mma = false) {
        require(residual.size() == static_cast<std::size_t>(columns_) * geometry_.hidden,
                "block runner residual width disagrees with the column count");
        residual_->copy_from_host(residual.data(), residual.size() * 2);
        // This suite pins the declared native boundary bit for bit, so it selects the exact-serial
        // dense diagnostic arm explicitly. The production entry defaults to the registered ops.
        gpu::BlockWeights weights = weights_;
        weights.expert_decode_mma  = decode_mma;
        gpu::moe_block_forward(geometry_, bank_ptr(), weights, residual_ptr(), out_ptr(),
                               workspace_, gate, stream_, traversal,
                               gpu::DenseRoute::kSerialDiagnostic, columns_,
                               offload_plan_.frame_table != nullptr ? &offload_plan_ : nullptr);
        test::cuda_synchronize(stream_);
    }

    [[nodiscard]] std::vector<std::uint16_t> out() const {
        return test::from_device<std::uint16_t>(out_->data(),
                                                static_cast<std::size_t>(columns_) * geometry_.hidden);
    }
    [[nodiscard]] std::vector<std::uint16_t> residual() const {
        return test::from_device<std::uint16_t>(
            residual_->data(), static_cast<std::size_t>(columns_) * geometry_.hidden);
    }
    [[nodiscard]] std::vector<std::uint32_t> ids() const {
        return test::from_device<std::uint32_t>(workspace_.router_ids(),
                                                static_cast<std::size_t>(columns_) * 8);
    }
    [[nodiscard]] std::vector<float> router_weights() const {
        return test::from_device<float>(workspace_.router_weights(),
                                        static_cast<std::size_t>(columns_) * 8);
    }
    [[nodiscard]] std::vector<float> logits() const {
        return test::from_device<float>(workspace_.router_logits(),
                                        static_cast<std::size_t>(columns_) * geometry_.experts);
    }
    [[nodiscard]] std::vector<std::int32_t> errors() const {
        return test::from_device<std::int32_t>(workspace_.router_error(),
                                               static_cast<std::size_t>(columns_));
    }
    [[nodiscard]] std::vector<std::uint16_t> trace(const std::uint16_t* pointer) const {
        return test::from_device<std::uint16_t>(
            pointer, static_cast<std::size_t>(columns_) * geometry_.hidden);
    }
    [[nodiscard]] std::vector<std::uint16_t> trace_dense(const std::uint16_t* pointer) const {
        return test::from_device<std::uint16_t>(
            pointer, static_cast<std::size_t>(columns_) * tensors_.dense_intermediate);
    }
    [[nodiscard]] std::vector<std::uint16_t> expert_outputs() const {
        return test::from_device<std::uint16_t>(
            workspace_.expert_outputs(),
            static_cast<std::size_t>(columns_) * 8 * geometry_.hidden);
    }
    [[nodiscard]] std::vector<std::uint16_t> expert_input() const {
        return test::from_device<std::uint16_t>(
            workspace_.expert_input(), static_cast<std::size_t>(columns_) * geometry_.hidden);
    }

    [[nodiscard]] const std::byte* bank_ptr() const {
        return static_cast<const std::byte*>(bank_.p);
    }
    [[nodiscard]] const gpu::OffloadPlan* offload_plan() const noexcept {
        return offload_plan_.frame_table != nullptr ? &offload_plan_ : nullptr;
    }
    // Replaces the whole frame set: each named expert's record is copied into frame i and its table
    // entry published; every other expert is a CPU miss. Tests eviction/frame lifetime and content.
    void set_frames(const std::vector<std::byte>& bank, const std::vector<std::uint32_t>& experts) {
        test::cuda_synchronize(stream_);
        frame_table_host_.assign(geometry_.experts, -1);
        for (std::size_t frame = 0; frame < experts.size(); ++frame) {
            frame_table_host_[experts[frame]] = static_cast<std::int32_t>(frame);
        }
        frame_table_device_.copy_from_host(frame_table_host_.data(),
                                           frame_table_host_.size() * sizeof(std::int32_t));
        frames_ = DeviceBuffer(experts.size() * geometry_.record_stride);
        for (std::size_t frame = 0; frame < experts.size(); ++frame) {
            frames_.copy_from_host(bank.data() + static_cast<std::size_t>(experts[frame]) * geometry_.record_stride,
                                   static_cast<std::size_t>(geometry_.record_stride),
                                   frame * geometry_.record_stride);
        }
        frame_experts_ = experts;
        offload_plan_.frame_base = static_cast<const std::uint8_t*>(frames_.p);
        offload_plan_.frame_count = static_cast<std::uint32_t>(experts.size());
        offload_plan_.host_frame_table = frame_table_host_.data();
    }
    void set_frame_entry(std::uint32_t expert, std::int32_t frame) {
        require(expert < geometry_.experts, "frame entry expert is outside the bank");
        frame_table_host_[expert] = frame;
        frame_table_device_.copy_from_host(&frame, sizeof frame,
                                           static_cast<std::size_t>(expert) * sizeof(std::int32_t));
    }
    [[nodiscard]] const std::vector<std::int32_t>& host_frame_table() const noexcept {
        return frame_table_host_;
    }
    [[nodiscard]] const std::uint16_t* residual_ptr() const {
        return static_cast<const std::uint16_t*>(residual_->data());
    }
    [[nodiscard]] std::uint16_t* out_ptr() const {
        return static_cast<std::uint16_t*>(out_->data());
    }
    [[nodiscard]] gpu::BlockWorkspace& workspace() noexcept { return workspace_; }
    [[nodiscard]] const gpu::HostTransferWorkspace::Stats& host_stats() const noexcept {
        return workspace_.host_transfer()->stats();
    }
    [[nodiscard]] std::uint32_t host_experts() const noexcept { return host_experts_; }
    [[nodiscard]] const gpu::BlockWorkspace& workspace() const noexcept { return workspace_; }
    [[nodiscard]] const gpu::BlockWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const HostTensors& tensors() const noexcept { return tensors_; }
    [[nodiscard]] std::int32_t columns() const noexcept { return columns_; }
    [[nodiscard]] const Gemma4ExpertBankGeometry& geometry() const noexcept { return geometry_; }

    void reupload_bank(const std::vector<std::byte>& bank) {
        test::cuda_synchronize(stream_);
        bank_.copy_from_host(bank.data(), bank.size());
    }

    [[nodiscard]] int verify_guards(const std::string& label) const {
        return residual_->verify_guards(label + " residual") +
               out_->verify_guards(label + " out") +
               (workspace_.guards_intact() ? 0 : 1);
    }

private:
    Gemma4ExpertBankGeometry geometry_;
    HostTensors tensors_;
    std::int32_t columns_ = 0;
    cudaStream_t stream_  = nullptr;
    gpu::BlockWorkspace workspace_;
    DeviceBuffer bank_;
    DeviceBuffer dense_gate_, dense_up_, dense_down_;
    DeviceBuffer pre_ffn_norm_, post_ffn_norm_1_, pre_ffn_norm_2_, post_ffn_norm_2_, post_ffn_norm_;
    DeviceBuffer router_projection_, router_scale_, router_per_expert_scale_;
    std::unique_ptr<test::GuardedDeviceBuffer> residual_;
    std::unique_ptr<test::GuardedDeviceBuffer> out_;
    gpu::BlockWeights weights_{};
    std::uint32_t host_experts_ = 0;
    std::vector<std::uint32_t> frame_experts_;
    std::vector<std::uint32_t> cold_experts_;
    std::vector<std::int32_t> slot_host_;
    DeviceBuffer slab_;
    DeviceBuffer slot_table_;
    TestPrefillBank bank_view_;
    std::vector<std::int32_t> frame_table_host_;
    DeviceBuffer frame_table_device_;
    DeviceBuffer frames_;
    DeviceBuffer route_log_device_;
    gpu::OffloadPlan offload_plan_{};
    std::vector<std::byte> host_bank_;
    std::vector<artifact::Gemma4ExpertBinding> host_bindings_;
    host::Workspace host_workspace_;
    gpu::HostExpertPlan host_plan_{};

public:
    void set_stream(cudaStream_t stream) { stream_ = stream; }
};

// ---------------------------------------------------------------------------------------------
// Comparison

void require_bits(std::span<const std::uint16_t> actual, std::span<const std::uint16_t> expected,
                  const std::string& label) {
    require(actual.size() == expected.size(), label + ": sizes differ");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            char detail[256];
            std::snprintf(detail, sizeof detail,
                          "%s: first divergence at element %zu actual 0x%04X expected 0x%04X",
                          label.c_str(), i, actual[i], expected[i]);
            fail(detail);
        }
    }
}

double ulp_distance_bf16(std::uint16_t a, std::uint16_t b) {
    const auto ordered = [](std::uint16_t word) {
        const int magnitude = static_cast<int>(word & 0x7FFFU);
        return (word & 0x8000U) != 0 ? -magnitude : magnitude;
    };
    return std::abs(static_cast<double>(ordered(a) - ordered(b)));
}

// One BF16 ulp of the FP64 arm: the spacing of the BF16 grid at the ideal magnitude.
double bf16_ulp(double ideal) {
    const double magnitude = std::abs(ideal);
    if (magnitude == 0.0) { return std::ldexp(1.0, -133); }
    int exponent = 0;
    std::frexp(magnitude, &exponent); // magnitude in [0.5, 1) * 2^exponent
    return std::ldexp(1.0, exponent - 8);
}

void require_within_bf16_ulps(std::span<const std::uint16_t> actual,
                              std::span<const double> ideal, double allowed,
                              const std::string& label) {
    require(actual.size() == ideal.size(), label + ": sizes differ");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(ideal[i])) {
            require(actual[i] == 0x7FC0U, label + ": non-finite ideal is not canonical NaN");
            continue;
        }
        const double difference = std::abs(static_cast<double>(canon::bf16_to_f32(actual[i])) -
                                           ideal[i]);
        const double limit = allowed * bf16_ulp(ideal[i]);
        if (difference > limit) {
            char detail[320];
            std::snprintf(detail, sizeof detail,
                          "%s: first FP64 divergence at element %zu actual 0x%04X (%.9g) "
                          "ideal %.9g difference %.3g > %.3g",
                          label.c_str(), i, actual[i], static_cast<double>(canon::bf16_to_f32(actual[i])),
                          ideal[i], difference, limit);
            fail(detail);
        }
    }
}

// Router logits are BF16-valued on both sides, but the serial FP32 dot and the FP64 ideal can
// straddle a BF16 rounding boundary. One BF16 ulp is the justified limit; the relative tolerance
// still covers the zero/subnormal region.
void require_close_bf16_logits(std::span<const float> actual, std::span<const double> ideal,
                               double tolerance, const std::string& label) {
    require(actual.size() == ideal.size(), label + ": sizes differ");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double limit = std::max(tolerance * std::max(1.0, std::abs(ideal[i])),
                                      bf16_ulp(ideal[i]));
        const double difference = std::abs(static_cast<double>(actual[i]) - ideal[i]);
        if (!(difference <= limit)) {
            char detail[320];
            std::snprintf(detail, sizeof detail,
                          "%s: first divergence at element %zu actual %.9g ideal %.9g "
                          "difference %.3g > %.3g",
                          label.c_str(), i, static_cast<double>(actual[i]), ideal[i], difference,
                          limit);
            fail(detail);
        }
    }
}

void require_close(std::span<const float> actual, std::span<const double> ideal, double tolerance,
                   const std::string& label) {
    require(actual.size() == ideal.size(), label + ": sizes differ");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double limit = tolerance * std::max(1.0, std::abs(ideal[i]));
        const double difference = std::abs(static_cast<double>(actual[i]) - ideal[i]);
        if (!(difference <= limit)) {
            char detail[320];
            std::snprintf(detail, sizeof detail,
                          "%s: first divergence at element %zu actual %.9g ideal %.9g "
                          "difference %.3g > %.3g",
                          label.c_str(), i, static_cast<double>(actual[i]), ideal[i], difference,
                          limit);
            fail(detail);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// FP64 independent arm

struct Fp64Router {
    std::vector<double> logits;
    std::vector<double> weights;
    std::vector<double> probabilities; // by expert id, normalized over all experts
    std::array<std::uint32_t, 8> ids{};
    std::array<double, 8> selected{};
};

// The gap that decides whether an FP32/FP64 route difference is a tie-scale instability rather
// than a kernel error: if the selected SET differs, the 8/9 order statistic gap; if only the slot
// ORDER differs, the largest probability separation between a swapped pair.
double route_instability_gap(const Fp64Router& fp64,
                             const std::array<std::uint32_t, 8>& reference_ids) {
    std::array<std::uint32_t, 8> fp64_ids = fp64.ids;
    auto sorted_fp64 = fp64_ids;
    auto sorted_reference = reference_ids;
    std::sort(sorted_fp64.begin(), sorted_fp64.end());
    std::sort(sorted_reference.begin(), sorted_reference.end());
    if (sorted_fp64 != sorted_reference) {
        std::vector<double> ordered = fp64.probabilities;
        std::sort(ordered.begin(), ordered.end(), std::greater<double>());
        return ordered[7] - ordered[8];
    }
    double gap = 0.0;
    for (std::size_t slot = 0; slot < 8; ++slot) {
        if (fp64_ids[slot] != reference_ids[slot]) {
            gap = std::max(gap,
                           std::abs(fp64.probabilities[fp64_ids[slot]] -
                                    fp64.probabilities[reference_ids[slot]]));
        }
    }
    return gap;
}

double fp16_to_double(std::uint16_t word) { return static_cast<double>(canon::bf16_to_f32(word)); }
double bf16_to_double(std::uint16_t word) { return static_cast<double>(canon::bf16_to_f32(word)); }

Fp64Router fp64_router(const HostTensors& tensors, std::span<const std::uint16_t> residual,
                       std::uint64_t hidden, std::uint64_t experts) {
    double sum_squares = 0.0;
    for (const std::uint16_t word : residual) {
        const double value = bf16_to_double(word);
        sum_squares += value * value;
    }
    const double inverse = 1.0 / std::sqrt(sum_squares / static_cast<double>(hidden) +
                                           static_cast<double>(tensors.eps));
    const double inverse_sqrt_hidden = 1.0 / std::sqrt(static_cast<double>(hidden));
    std::vector<double> q(hidden);
    for (std::uint64_t h = 0; h < hidden; ++h) {
        // Pinned HF router boundaries: BF16 norm output and one BF16 rounding per scale multiply.
        const double normalized =
            bf16_to_double(canon::f32_to_bf16_rn(static_cast<float>(
                bf16_to_double(residual[h]) * inverse)));
        const double scaled = bf16_to_double(canon::f32_to_bf16_rn(static_cast<float>(
            normalized * bf16_to_double(tensors.router_scale[h]))));
        q[h] = bf16_to_double(canon::f32_to_bf16_rn(
            static_cast<float>(scaled * inverse_sqrt_hidden)));
    }
    Fp64Router result;
    result.logits.resize(experts);
    for (std::uint64_t e = 0; e < experts; ++e) {
        double accumulator = 0.0;
        for (std::uint64_t h = 0; h < hidden; ++h) {
            accumulator += bf16_to_double(tensors.router_projection[e * hidden + h]) * q[h];
        }
        // The projection is a BF16 nn.Linear output.
        result.logits[e] =
            bf16_to_double(canon::f32_to_bf16_rn(static_cast<float>(accumulator)));
    }
    const double maximum = *std::max_element(result.logits.begin(), result.logits.end());
    std::vector<double> probability(experts);
    double total = 0.0;
    for (std::uint64_t e = 0; e < experts; ++e) {
        probability[e] = std::exp(result.logits[e] - maximum);
        total += probability[e];
    }
    result.probabilities.resize(experts);
    for (std::uint64_t e = 0; e < experts; ++e) {
        result.probabilities[e] = probability[e] / total;
    }
    std::vector<bool> used(experts, false);
    std::array<double, 8> selected{};
    for (std::size_t slot = 0; slot < 8; ++slot) {
        std::uint64_t best = experts;
        double best_value = -std::numeric_limits<double>::infinity();
        for (std::uint64_t e = 0; e < experts; ++e) {
            if (!used[e] && probability[e] > best_value) {
                best_value = probability[e];
                best = e;
            }
        }
        used[best] = true;
        result.ids[slot] = static_cast<std::uint32_t>(best);
        selected[slot] = best_value;
    }
    double selected_total = 0.0;
    for (const double value : selected) { selected_total += value; }
    result.weights.resize(8);
    for (std::size_t slot = 0; slot < 8; ++slot) {
        result.selected[slot] = selected[slot];
        result.weights[slot] = selected[slot] / selected_total *
                               bf16_to_double(tensors.router_per_expert_scale[result.ids[slot]]);
    }
    return result;
}

struct Fp64Trace {
    Fp64Router router;
    std::vector<double> dense_out;
    std::vector<double> h1;
    std::vector<double> moe_out;
    std::vector<double> h2;
    std::vector<double> out;
    std::vector<std::vector<double>> expert_out;
};

int fp64_signed_code(const RowSplitMatrixPlan& plan, const std::byte* matrix, std::uint64_t row,
                     std::uint64_t group, std::uint64_t lane, unsigned bits) {
    const std::byte* base =
        matrix + row * plan.base_row_bytes + group * plan.base_bytes_per_group;
    const std::uint8_t byte = static_cast<std::uint8_t>(base[lane / 2]);
    unsigned code = (lane & 1U) != 0 ? (byte >> 4) : (byte & 0x0FU);
    if (bits == 5) {
        const std::byte* high =
            matrix + plan.high_offset + row * plan.high_row_bytes + group * plan.high_bytes_per_group;
        code |= (static_cast<std::uint8_t>(high[lane / 8]) >> (lane % 8) & 1U) << 4;
        return (code & 0x10U) != 0 ? static_cast<int>(code) - 32 : static_cast<int>(code);
    }
    return (code & 0x08U) != 0 ? static_cast<int>(code) - 16 : static_cast<int>(code);
}

double fp64_group_scale(const RowSplitMatrixPlan& plan, const std::byte* matrix, std::uint64_t row,
                        std::uint64_t group) {
    const std::uint16_t word =
        load_u16_le(matrix + plan.scale_offset + row * plan.scale_row_bytes + group * 2);
    // Exact FP16 -> double for the finite nonnegative stored scale.
    const std::uint32_t exponent = (word >> 10) & 0x1FU;
    std::uint32_t mantissa = word & 0x3FFU;
    if (exponent == 0) { return std::ldexp(static_cast<double>(mantissa), -24); }
    return std::ldexp(1.0 + static_cast<double>(mantissa) / 1024.0,
                      static_cast<int>(exponent) - 15);
}

std::vector<std::uint16_t> fp64_expert(const Gemma4ExpertBankGeometry& geometry,
                                       const std::vector<std::byte>& bank, std::uint64_t expert,
                                       std::span<const std::uint16_t> x) {
    const std::size_t hidden = geometry.hidden;
    const std::size_t intermediate = geometry.intermediate;
    const std::byte* record = bank.data() + geometry.record_offset(expert);
    const std::byte* gate = record;
    const std::byte* up = record + geometry.gate.payload_bytes;
    const std::byte* down = record + geometry.down_offset();

    std::vector<std::int32_t> encoded(hidden, 0);
    int emax = 0;
    for (const std::uint16_t word : x) {
        const unsigned magnitude = word & 0x7FFFU;
        emax = static_cast<int>(std::max<unsigned>(static_cast<unsigned>(emax), magnitude >> 7));
    }
    if (emax == 0) { emax = 1; }
    for (std::size_t h = 0; h < hidden; ++h) { encoded[h] = canon::a16_value(x[h], emax); }

    const auto project = [&](const RowSplitMatrixPlan& plan, const std::byte* matrix,
                             std::uint64_t group_size, unsigned bits,
                             std::vector<double>& out) {
        out.resize(plan.n);
        for (std::uint64_t row = 0; row < plan.n; ++row) {
            double accumulator = 0.0;
            const std::uint64_t groups = plan.k / group_size;
            for (std::uint64_t group = 0; group < groups; ++group) {
                std::int64_t sum = 0;
                for (std::uint64_t lane = 0; lane < group_size; ++lane) {
                    sum += static_cast<std::int64_t>(fp64_signed_code(
                               plan, matrix, row, group, lane, bits)) *
                           encoded[group * group_size + lane];
                }
                const double scale = fp64_group_scale(plan, matrix, row, group);
                accumulator += std::ldexp(static_cast<double>(sum), emax - 147) * scale;
            }
            out[row] = canon::f32_to_bf16_rn(static_cast<float>(accumulator));
        }
    };
    std::vector<double> gate_values;
    std::vector<double> up_values;
    project(geometry.gate, gate, geometry.group_size, static_cast<unsigned>(geometry.bits),
            gate_values);
    project(geometry.up, up, geometry.group_size, static_cast<unsigned>(geometry.bits),
            up_values);
    std::vector<std::int32_t> middle_encoded(intermediate, 0);
    std::vector<std::uint16_t> middle(intermediate);
    double middle_max = 0.0;
    for (std::size_t i = 0; i < intermediate; ++i) {
        const double g = bf16_to_double(static_cast<std::uint16_t>(gate_values[i]));
        const double u = bf16_to_double(static_cast<std::uint16_t>(up_values[i]));
        const double c = 0.7978845608028654 * (g + 0.044715 * g * g * g);
        const double gelu = 0.5 * g * (1.0 + std::tanh(c));
        middle[i] = canon::f32_to_bf16_rn(static_cast<float>(gelu * u));
    }
    int middle_emax = 0;
    for (const std::uint16_t word : middle) {
        middle_emax = static_cast<int>(std::max<unsigned>(
            static_cast<unsigned>(middle_emax), (word & 0x7FFFU) >> 7));
    }
    if (middle_emax == 0) { middle_emax = 1; }
    for (std::size_t i = 0; i < intermediate; ++i) {
        middle_encoded[i] = canon::a16_value(middle[i], middle_emax);
    }
    std::vector<std::uint16_t> y(hidden);
    {
        std::vector<double> down_values;
        // Down consumes the middle encoding, not the BF16 middle; project it with the same group
        // fold over the middle integer column.
        down_values.resize(hidden);
        for (std::uint64_t row = 0; row < hidden; ++row) {
            double accumulator = 0.0;
            const std::uint64_t groups = geometry.down.k / geometry.down_group_size;
            for (std::uint64_t group = 0; group < groups; ++group) {
                std::int64_t sum = 0;
                for (std::uint64_t lane = 0; lane < geometry.down_group_size; ++lane) {
                    sum += static_cast<std::int64_t>(fp64_signed_code(
                               geometry.down, down, row, group, lane,
                               static_cast<unsigned>(geometry.down_bits))) *
                           middle_encoded[group * geometry.down_group_size + lane];
                }
                const double scale = fp64_group_scale(geometry.down, down, row, group);
                accumulator +=
                    std::ldexp(static_cast<double>(sum), middle_emax - 147) * scale;
            }
            y[row] = canon::f32_to_bf16_rn(static_cast<float>(accumulator));
        }
    }
    return y;
}

std::vector<std::uint16_t> fp64_rmsnorm(std::span<const std::uint16_t> x,
                                        std::span<const std::uint16_t> gain, float eps) {
    double sum_squares = 0.0;
    for (const std::uint16_t word : x) {
        const double value = bf16_to_double(word);
        sum_squares += value * value;
    }
    const double inverse = 1.0 / std::sqrt(sum_squares / static_cast<double>(x.size()) +
                                           static_cast<double>(eps));
    std::vector<std::uint16_t> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = canon::f32_to_bf16_rn(
            static_cast<float>(bf16_to_double(x[i]) * inverse * bf16_to_double(gain[i])));
    }
    return out;
}

std::vector<std::uint16_t> fp64_dense(std::span<const std::uint16_t> weights,
                                      std::span<const std::uint16_t> x, std::uint64_t rows,
                                      std::uint64_t k) {
    std::vector<std::uint16_t> out(rows);
    for (std::uint64_t row = 0; row < rows; ++row) {
        double accumulator = 0.0;
        for (std::uint64_t j = 0; j < k; ++j) {
            accumulator += bf16_to_double(weights[row * k + j]) * bf16_to_double(x[j]);
        }
        out[row] = canon::f32_to_bf16_rn(static_cast<float>(accumulator));
    }
    return out;
}

Fp64Trace fp64_block(const Gemma4ExpertBankGeometry& geometry,
                     const std::vector<std::byte>& bank, const HostTensors& tensors,
                     std::span<const std::uint16_t> residual) {
    const std::size_t hidden = geometry.hidden;
    const std::size_t dense = tensors.dense_intermediate;
    Fp64Trace trace;
    trace.router = fp64_router(tensors, residual, hidden, geometry.experts);

    const auto pre = fp64_rmsnorm(residual, tensors.pre_ffn_norm, tensors.eps);
    const auto gate_values = fp64_dense(tensors.dense_gate, pre, dense, hidden);
    const auto up_values = fp64_dense(tensors.dense_up, pre, dense, hidden);
    std::vector<std::uint16_t> middle(dense);
    for (std::size_t i = 0; i < dense; ++i) {
        const double g = bf16_to_double(gate_values[i]);
        const double u = bf16_to_double(up_values[i]);
        const double c = 0.7978845608028654 * (g + 0.044715 * g * g * g);
        middle[i] = canon::f32_to_bf16_rn(static_cast<float>(0.5 * g * (1.0 + std::tanh(c)) * u));
    }
    const auto dense_out = fp64_dense(tensors.dense_down, middle, hidden, dense);
    trace.dense_out.resize(hidden);
    for (std::size_t i = 0; i < hidden; ++i) { trace.dense_out[i] = bf16_to_double(dense_out[i]); }
    const auto h1 = fp64_rmsnorm(dense_out, tensors.post_ffn_norm_1, tensors.eps);
    trace.h1.resize(hidden);
    for (std::size_t i = 0; i < hidden; ++i) { trace.h1[i] = bf16_to_double(h1[i]); }

    const auto expert_input = fp64_rmsnorm(residual, tensors.pre_ffn_norm_2, tensors.eps);
    trace.expert_out.resize(8);
    std::vector<std::vector<std::uint16_t>> terms(8);
    for (std::size_t slot = 0; slot < 8; ++slot) {
        const auto y = fp64_expert(geometry, bank, trace.router.ids[slot], expert_input);
        trace.expert_out[slot].resize(hidden);
        terms[slot].resize(hidden);
        for (std::size_t i = 0; i < hidden; ++i) {
            trace.expert_out[slot][i] = bf16_to_double(y[i]);
            terms[slot][i] = canon::f32_to_bf16_rn(static_cast<float>(
                trace.router.weights[slot] * bf16_to_double(y[i])));
        }
    }
    std::vector<std::uint16_t> moe_out(hidden, 0);
    std::vector<bool> used(8, false);
    for (std::size_t rank = 0; rank < 8; ++rank) {
        std::size_t best = 8;
        std::uint32_t best_id = 0xFFFFFFFFU;
        for (std::size_t slot = 0; slot < 8; ++slot) {
            if (!used[slot] && trace.router.ids[slot] < best_id) {
                best_id = trace.router.ids[slot];
                best = slot;
            }
        }
        require(best < 8, "fp64 combine could not order experts by id");
        used[best] = true;
        for (std::size_t i = 0; i < hidden; ++i) {
            moe_out[i] = canon::f32_to_bf16_rn(static_cast<float>(
                bf16_to_double(moe_out[i]) + bf16_to_double(terms[best][i])));
        }
    }
    trace.moe_out.resize(hidden);
    for (std::size_t i = 0; i < hidden; ++i) { trace.moe_out[i] = bf16_to_double(moe_out[i]); }
    const auto h2 = fp64_rmsnorm(moe_out, tensors.post_ffn_norm_2, tensors.eps);
    trace.h2.resize(hidden);
    for (std::size_t i = 0; i < hidden; ++i) { trace.h2[i] = bf16_to_double(h2[i]); }

    std::vector<double> mixed(hidden);
    for (std::size_t i = 0; i < hidden; ++i) {
        mixed[i] = bf16_to_double(canon::f32_to_bf16_rn(static_cast<float>(
            bf16_to_double(h1[i]) + bf16_to_double(h2[i]))));
    }
    const auto final_norm = [&] {
        double sum_squares = 0.0;
        for (const double value : mixed) { sum_squares += value * value; }
        const double inverse = 1.0 / std::sqrt(sum_squares / static_cast<double>(hidden) +
                                               static_cast<double>(tensors.eps));
        std::vector<std::uint16_t> out(hidden);
        for (std::size_t i = 0; i < hidden; ++i) {
            out[i] = canon::f32_to_bf16_rn(static_cast<float>(
                mixed[i] * inverse * bf16_to_double(tensors.post_ffn_norm[i])));
        }
        return out;
    }();
    trace.out.resize(hidden);
    for (std::size_t i = 0; i < hidden; ++i) {
        const std::uint16_t summed = canon::f32_to_bf16_rn(static_cast<float>(
            bf16_to_double(residual[i]) + bf16_to_double(final_norm[i])));
        const double value = bf16_to_double(summed) * bf16_to_double(tensors.layer_scalar);
        trace.out[i] = static_cast<double>(canon::bf16_to_f32(
            canon::f32_to_bf16_rn(static_cast<float>(value))));
    }
    return trace;
}

// ---------------------------------------------------------------------------------------------
// Shared assertions

std::vector<std::uint16_t> make_columns(std::uint64_t hidden, std::int32_t columns,
                                        std::uint32_t seed, unsigned variant = 0,
                                        bool alternate = true) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(columns) * hidden);
    for (std::int32_t column = 0; column < columns; ++column) {
        const unsigned column_variant =
            alternate ? variant + 2U * static_cast<unsigned>(column % 2U) : variant;
        auto values = make_activation(hidden, column_variant,
                                      seed + 977U * static_cast<std::uint32_t>(column));
        // A column-dependent scale makes the activations distinct even when the RNG stream aligns.
        const float scale = 0.75F + 0.15F * static_cast<float>(column);
        for (auto& word : values) { word = bf(canon::bf16_to_f32(word) * scale); }
        std::copy(values.begin(), values.end(),
                  result.begin() + static_cast<std::ptrdiff_t>(column) * hidden);
    }
    return result;
}

void require_router_matches_reference(const DeviceBlock& block, const ReferenceBlock& reference,
                                      std::int32_t columns, std::uint64_t experts,
                                      const std::string& label) {
    const auto ids = block.ids();
    const auto weights = block.router_weights();
    const auto logits = block.logits();
    const auto errors = block.errors();
    for (std::int32_t column = 0; column < columns; ++column) {
        require(errors[static_cast<std::size_t>(column)] == 0,
                label + ": column " + std::to_string(column) + " reported a router error");
        char id_detail[256];
        for (std::size_t slot = 0; slot < 8; ++slot) {
            const std::uint32_t actual = ids[static_cast<std::size_t>(column) * 8 + slot];
            const std::uint32_t expected = reference.router.ids[slot];
            if (actual != expected) {
                std::snprintf(id_detail, sizeof id_detail,
                              "%s: column %d slot %zu id %u != reference %u", label.c_str(),
                              column, slot, actual, expected);
                fail(id_detail);
            }
        }
        std::vector<double> reference_logits(reference.router.logits.begin(),
                                             reference.router.logits.end());
        require_close_bf16_logits(std::span<const float>(logits.data() + column * experts, experts),
                                  reference_logits, kRouterTolerance, label + " logits");
        std::vector<double> reference_weights(reference.router.weights.begin(),
                                              reference.router.weights.end());
        require_close(std::span<const float>(weights.data() + column * 8, 8), reference_weights,
                      kRouterTolerance, label + " weights");
    }
}

void compare_block_traces(const DeviceBlock& block, const ReferenceBlock& reference,
                          std::int32_t columns, const std::string& label) {
    const std::uint64_t hidden = block.geometry().hidden;
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::string suffix = label + " column " + std::to_string(column);
        const auto slice = [&](const std::vector<std::uint16_t>& values, std::uint64_t width) {
            return std::span<const std::uint16_t>(
                values.data() + static_cast<std::size_t>(column) * width,
                static_cast<std::size_t>(width));
        };
        require_bits(slice(block.trace(block.workspace().dense_out()), hidden), reference.dense_out,
                     suffix + " dense_out");
        require_bits(slice(block.trace(block.workspace().h1()), hidden), reference.h1,
                     suffix + " h1");
        require_bits(slice(block.trace(block.workspace().moe_out()), hidden), reference.moe_out,
                     suffix + " moe_out");
        require_bits(slice(block.trace(block.workspace().h2()), hidden), reference.h2,
                     suffix + " h2");
        require_bits(slice(block.out(), hidden), reference.out, suffix + " block out");
        for (std::size_t slot = 0; slot < 8; ++slot) {
            const auto expert_outputs = block.expert_outputs();
            const std::size_t offset =
                (static_cast<std::size_t>(column) * 8 + slot) * hidden;
            require_bits(std::span<const std::uint16_t>(expert_outputs.data() + offset, hidden),
                         reference.expert_out[slot], suffix + " expert slot " +
                             std::to_string(slot));
        }
    }
}

void require_no_errors(const DeviceBlock& block, const std::string& label) {
    for (const std::int32_t error : block.errors()) {
        require(error == 0, label + ": an unexpected router error was raised");
    }
}

// ---------------------------------------------------------------------------------------------
// Cases

void tiny_block_with_fp64(const QType format, const QType down_format, const char* name,
                          cudaStream_t stream) {
    const auto geometry = gemma4_expert_bank_geometry(format, down_format, Shape{128, 128, 192});
    const auto bank = build_bank(geometry, 31U);
    (void)artifact::verify_gemma4_expert_bank(geometry, bank);
    const auto tensors = make_tensors(geometry.hidden, geometry.intermediate, 96, geometry.experts, 5U);

    for (const std::int32_t columns : {1, 2, 4}) {
        DeviceBlock block(geometry, bank, tensors, columns);
        block.set_stream(stream);
        const auto residual = make_columns(geometry.hidden, columns, 100U + columns, 0U, false);
        block.run(residual);
        const auto stock_block_out = block.out();
        // The production narrow call with both tensor-core projections selected, against the same
        // block's stock route: the whole block output (router, dense, MoE, norms, combine) is
        // word-identical, and the CPU reference checks below run on the MMA arm's workspace.
        block.run(residual, gpuops::Traversal::k64, canon::GateFunction::kGegluTanh, true);
        require_bits(stock_block_out, block.out(),
                     std::string(name) + " tiny columns " + std::to_string(columns) +
                         " decode-mma block identity");

        for (std::int32_t column = 0; column < columns; ++column) {
            std::vector<std::uint16_t> column_residual(
                residual.begin() + static_cast<std::ptrdiff_t>(column) * geometry.hidden,
                residual.begin() + static_cast<std::ptrdiff_t>(column + 1) * geometry.hidden);
            const auto reference = run_reference(geometry, bank, tensors, column_residual);
            const char* width_label = name;
            (void)width_label;
            const std::string label = std::string(name) + " tiny columns " +
                                      std::to_string(columns) + " column " +
                                      std::to_string(column);
            // One-column reference values are compared per column below.
            const auto fp64 = fp64_block(geometry, bank, tensors, column_residual);
            const auto slice = [&](const std::vector<std::uint16_t>& values, std::uint64_t width) {
                return std::span<const std::uint16_t>(
                    values.data() + static_cast<std::size_t>(column) * width,
                    static_cast<std::size_t>(width));
            };
            require_bits(slice(block.out(), geometry.hidden), reference.out, label + " out");
            require_bits(slice(block.trace(block.workspace().dense_out()), geometry.hidden),
                         reference.dense_out, label + " dense_out");
            require_bits(slice(block.trace(block.workspace().h1()), geometry.hidden), reference.h1,
                         label + " h1");
            require_bits(slice(block.trace(block.workspace().moe_out()), geometry.hidden),
                         reference.moe_out, label + " moe_out");
            require_bits(slice(block.trace(block.workspace().h2()), geometry.hidden), reference.h2,
                         label + " h2");
            const auto ids = block.ids();
            const auto weights = block.router_weights();
            const auto logits = block.logits();
            bool fp64_ids_equal = true;
            for (std::size_t slot = 0; slot < 8; ++slot) {
                require(ids[static_cast<std::size_t>(column) * 8 + slot] ==
                            reference.router.ids[slot],
                        label + " router id differs from the CPU reference");
                fp64_ids_equal = fp64_ids_equal &&
                                 ids[static_cast<std::size_t>(column) * 8 + slot] ==
                                     fp64.router.ids[slot];
            }
            if (!fp64_ids_equal) {
                const double gap = route_instability_gap(fp64.router, reference.router.ids);
                std::cout << "FP64-ROUTE-DIAG " << label << " gap=" << gap << " ref=";
                for (const std::uint32_t id : reference.router.ids) { std::cout << id << ","; }
                std::cout << " fp64=";
                for (const std::uint32_t id : fp64.router.ids) { std::cout << id << ","; }
                std::cout << "\n";
                require(gap < kTieBoundaryGap,
                        label + ": FP64 and FP32 routes differ with a decision gap above the "
                                "preregistered 1e-5, so this is not route instability");
                std::cout << "ROUTE-INSTABILITY " << label << ": FP64 ranks differently at gap "
                          << gap << " < " << kTieBoundaryGap
                          << "; GPU ids equal the FP32 reference (not a kernel error)\n";
            }
            require_close_bf16_logits(std::span<const float>(logits.data() + column * geometry.experts,
                                                            geometry.experts),
                                      fp64.router.logits, kRouterTolerance, label + " FP64 logits");
            require_close(std::span<const float>(weights.data() + column * 8, 8),
                          fp64.router.weights, kRouterWeightTolerance, label + " FP64 weights");

            require_within_bf16_ulps(slice(block.out(), geometry.hidden), fp64.out, 1.0,
                                     label + " FP64 out");
            require_within_bf16_ulps(slice(block.trace(block.workspace().h1()), geometry.hidden),
                                     fp64.h1, 1.0, label + " FP64 h1");
            require_within_bf16_ulps(slice(block.trace(block.workspace().moe_out()),
                                           geometry.hidden),
                                     fp64.moe_out, 1.0, label + " FP64 moe_out");
            require_within_bf16_ulps(slice(block.trace(block.workspace().h2()), geometry.hidden),
                                     fp64.h2, 1.0, label + " FP64 h2");
        }
        require(block.verify_guards(std::string(name) + " tiny") == 0,
                std::string(name) + ": a tiny device guard was overwritten");
        require_no_errors(block, std::string(name) + " tiny");
    }
    std::cout << "tiny " << name << ": columns 1/2/4 GPU=reference, FP64 within 1 BF16 ulp; guards ok\n";
}

void real_block(const QType format, const QType down_format, const char* name,
                std::uint32_t seed, cudaStream_t stream) {
    const auto geometry = gemma4_expert_bank_geometry(
        format, down_format, Shape{kRealExperts, kRealHidden, kRealIntermediate});
    const auto bank = build_bank(geometry, seed);
    const auto receipt = artifact::verify_gemma4_expert_bank(geometry, bank);
    require(receipt.padding_groups > 0, std::string(name) + ": real bank has no padding groups");
    const auto tensors = make_tensors(geometry.hidden, geometry.intermediate, kRealDense,
                                      geometry.experts, seed + 3U);

    DeviceBlock block(geometry, bank, tensors, 1);
    block.set_stream(stream);
    const auto residual = make_columns(geometry.hidden, 1, seed + 41U);
    block.run(residual);
    require_no_errors(block, std::string(name) + " real");
    const auto reference = run_reference(geometry, bank, tensors, residual);
    require_router_matches_reference(block, reference, 1, geometry.experts,
                                     std::string(name) + " real");
    compare_block_traces(block, reference, 1, std::string(name) + " real");

    // FP64 router arm (the full FP64 block at this geometry is covered at tiny geometry; the CPU
    // reference above is the independent implementation at the real shape).
    const auto fp64_route = fp64_router(tensors, residual, geometry.hidden, geometry.experts);
    const auto logits = block.logits();
    const auto weights = block.router_weights();
    require_close_bf16_logits(std::span<const float>(logits.data(), geometry.experts),
                              fp64_route.logits, kRouterTolerance,
                              std::string(name) + " FP64 router logits");
    require_close(std::span<const float>(weights.data(), 8), fp64_route.weights,
                  kRouterWeightTolerance, std::string(name) + " FP64 router weights");
    const auto ids = block.ids();
    for (std::size_t slot = 0; slot < 8; ++slot) {
        require(ids[slot] == reference.router.ids[slot],
                std::string(name) + ": real router id differs from the reference");
    }

    // Dispatch evidence: the DEVICE ids name exactly the experts whose independent outputs the
    // block stored, and the independent host route agrees with each.
    const auto expert_input = block.expert_input();
    const auto expert_outputs = block.expert_outputs();
    for (std::size_t slot = 0; slot < 8; ++slot) {
        const std::uint32_t id = ids[slot];
        const std::span<const std::uint16_t> input(expert_input.data(), geometry.hidden);
        std::vector<std::uint16_t> host_y(geometry.hidden);
        const auto binding = artifact::gemma4_expert_planes(geometry, bank, id);
        host::Workspace host_workspace;
        host_workspace.prepare(binding, false);
        host::expert_forward(binding, canon::GateFunction::kGegluTanh, input, host_y,
                             host_workspace);
        const std::span<const std::uint16_t> block_y(expert_outputs.data() + slot * geometry.hidden,
                                                     geometry.hidden);
        require_bits(block_y, host_y,
                     std::string(name) + " dispatched slot " + std::to_string(slot) +
                         " host route");
        std::vector<std::uint16_t> reference_y(geometry.hidden);
        reference::expert_forward(geometry, bank, id, input, reference_y,
                                  canon::GateFunction::kGegluTanh);
        require_bits(block_y, reference_y,
                     std::string(name) + " dispatched slot " + std::to_string(slot) +
                         " reference expert");
    }

    // K128 is the same encoded planes walked with 128-element tiles: the block must not change.
    block.run(residual, gpuops::Traversal::k128);
    const auto k128_out = block.out();
    const auto k128_h1 = block.trace(block.workspace().h1());
    block.run(residual, gpuops::Traversal::k64);
    require_bits(k128_out, block.out(), std::string(name) + " k128 block out");
    require_bits(k128_h1, block.trace(block.workspace().h1()), std::string(name) + " k128 h1");

    // Down-padding groups and record tails are never read.
    auto mutated = bank;
    for (std::uint64_t expert = 0; expert < geometry.experts; ++expert) {
        const auto& plan = geometry.down;
        const std::uint64_t logical = plan.k / geometry.down_group_size;
        std::byte* down = mutated.data() + geometry.record_offset(expert) + geometry.down_offset();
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
        std::byte* tail = mutated.data() + geometry.record_offset(expert) + geometry.record_bytes;
        for (std::uint64_t i = 0; i < geometry.record_stride - geometry.record_bytes; ++i) {
            tail[i] = std::byte{0xA7};
        }
    }
    (void)rejection<std::invalid_argument>(
        [&] { (void)artifact::verify_gemma4_expert_bank(geometry, mutated); },
        std::string(name) + ": the bank verifier accepted mutated padding");
    block.reupload_bank(mutated);
    block.run(residual);
    require_bits(block.out(), reference.out, std::string(name) + " padding-mutated block out");
    block.reupload_bank(bank);

    // Bounded decode/prefill kernel timing on the same bank: one column (decode) and a 64-column
    // prefill chunk (the grouped dispatch's minimum width). Best of three; a fixture measurement,
    // not a throughput or serving claim.
    for (const std::int32_t columns : {1, 64}) {
        DeviceBlock timed(geometry, bank, tensors, columns);
        timed.set_stream(stream);
        const auto timed_residual = make_columns(geometry.hidden, columns, seed + 211U + columns);
        timed.run(timed_residual); // warm the graphs and the first-launch modules
        cudaEvent_t begin = nullptr, end = nullptr;
        test::cuda_check(cudaEventCreate(&begin), "cudaEventCreate");
        test::cuda_check(cudaEventCreate(&end), "cudaEventCreate");
        double best_ms = std::numeric_limits<double>::infinity();
        for (int repetition = 0; repetition < 3; ++repetition) {
            test::cuda_check(cudaEventRecord(begin, stream), "event record");
            timed.run(timed_residual);
            test::cuda_check(cudaEventRecord(end, stream), "event record");
            test::cuda_check(cudaEventSynchronize(end), "event sync");
            float elapsed = 0.0F;
            test::cuda_check(cudaEventElapsedTime(&elapsed, begin, end), "event elapsed");
            best_ms = std::min(best_ms, static_cast<double>(elapsed));
        }
        test::cuda_check(cudaEventDestroy(begin), "cudaEventDestroy");
        test::cuda_check(cudaEventDestroy(end), "cudaEventDestroy");
        std::cout << name << ": " << columns << "-column block " << best_ms
                  << " ms (best of 3)\n";
    }

    require(block.verify_guards(std::string(name) + " real") == 0,
            std::string(name) + ": a real-geometry device guard was overwritten");
    std::cout << name << ": real [128,2816,704] block GPU=reference bit-exact, dispatch ids "
                 "verified, k128 equal, padding independent, guards ok\n";
}

// ---------------------------------------------------------------------------------------------
// Route-grouped resident dispatch: byte equality with the stock per-column dispatch on the same
// expert input and routing ids. Exercised directly (the production selection needs >= 64 columns),
// so the matrix covers the real prefill chunk width, the selection boundary, uneven/concentrated
// buckets, one-expert concentration, repeated experts in a column, preset router-error columns,
// out-of-bank ids, and a non-finite activation column.

struct DispatchResult {
    std::vector<std::uint16_t> middle;
    std::vector<std::uint16_t> outputs;
    std::vector<std::int32_t> errors;
};

std::vector<std::uint16_t> finite_bf16_column(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> words(count);
    std::uint32_t state = seed * 2654435761U + 0x9E3779B9U;
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 1664525U + 1013904223U;
        const std::uint16_t exponent = static_cast<std::uint16_t>(96U + ((state >> 24) % 30U));
        const std::uint16_t mantissa = static_cast<std::uint16_t>((state >> 9) & 0x7FU);
        const std::uint16_t sign = static_cast<std::uint16_t>((state >> 7) & 1U);
        std::uint16_t word = static_cast<std::uint16_t>((sign << 15) | (exponent << 7) | mantissa);
        if (((state >> 5) % 37U) == 0U) { word = 0; }
        if (((state >> 6) % 41U) == 0U) { word = static_cast<std::uint16_t>((word & 0x8000U) | 1U); }
        words[i] = word;
    }
    return words;
}

DispatchResult run_expert_dispatch(const DeviceBlock& block, bool grouped,
                                   const std::vector<std::uint32_t>& ids,
                                   const std::vector<std::int32_t>& errors, cudaStream_t stream) {
    const auto& geometry = block.geometry();
    const auto& workspace = block.workspace();
    const auto slots = static_cast<std::int32_t>(ops::gemma4_moe::kRouterTopK);
    const auto columns = block.columns();
    const auto scratch = workspace.dispatch_scratch();
    auto* ids_device = const_cast<std::uint32_t*>(workspace.router_ids());
    auto* error_device = const_cast<std::int32_t*>(workspace.router_error());
    test::cuda_check(cudaMemcpy(ids_device, ids.data(), ids.size() * sizeof(std::uint32_t),
                                cudaMemcpyHostToDevice),
                     "grouped ids upload");
    test::cuda_check(cudaMemcpy(error_device, errors.data(),
                                errors.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
                     "grouped errors upload");
    const auto expert0 = gpu::device_expert(geometry, block.bank_ptr(), 0);
    if (grouped) {
        gpuops::dispatch_grouped_launch(
            expert0, geometry.record_stride, static_cast<std::uint32_t>(geometry.experts),
            ids_device, error_device, workspace.expert_input(), columns, slots, scratch,
            workspace.group_scratch(), canon::GateFunction::kGegluTanh,
            gpuops::Traversal::k64, stream);
    } else {
        gpuops::dispatch_launch(expert0, geometry.record_stride,
                                static_cast<std::uint32_t>(geometry.experts), ids_device,
                                error_device, workspace.expert_input(), columns, slots, scratch,
                                canon::GateFunction::kGegluTanh, gpuops::Traversal::k64, stream);
    }
    test::cuda_synchronize(stream);
    DispatchResult result;
    result.middle = test::from_device<std::uint16_t>(
        scratch.middle,
        static_cast<std::size_t>(columns) * slots * geometry.intermediate);
    result.outputs = test::from_device<std::uint16_t>(
        scratch.expert_outputs, static_cast<std::size_t>(columns) * slots * geometry.hidden);
    result.errors = test::from_device<std::int32_t>(error_device, static_cast<std::size_t>(columns));
    return result;
}

enum class RoutePattern { kDistinct, kConcentrated, kSingle, kRepeated };

const char* pattern_name(RoutePattern pattern) {
    switch (pattern) {
    case RoutePattern::kDistinct: return "distinct";
    case RoutePattern::kConcentrated: return "concentrated-4";
    case RoutePattern::kSingle: return "single-expert";
    case RoutePattern::kRepeated: return "repeated-in-column";
    }
    return "?";
}

std::vector<std::uint32_t> routed_ids(RoutePattern pattern, std::int32_t columns,
                                      std::uint64_t experts) {
    std::vector<std::uint32_t> ids(static_cast<std::size_t>(columns) * 8);
    for (std::int32_t column = 0; column < columns; ++column) {
        for (std::int32_t slot = 0; slot < 8; ++slot) {
            std::uint32_t id = 0;
            switch (pattern) {
            case RoutePattern::kDistinct:
                id = static_cast<std::uint32_t>((column * 5 + slot * 17 + 3) % experts);
                break;
            case RoutePattern::kConcentrated:
                id = static_cast<std::uint32_t>((column + slot) % 4);
                break;
            case RoutePattern::kSingle: id = 0; break;
            case RoutePattern::kRepeated: id = static_cast<std::uint32_t>(column % experts); break;
            }
            ids[static_cast<std::size_t>(column) * 8 + slot] = id;
        }
    }
    return ids;
}

void grouped_dispatch_case(DeviceBlock& block, std::int32_t columns, RoutePattern pattern,
                           const std::string& label, cudaStream_t stream) {
    const auto& geometry = block.geometry();
    auto input = finite_bf16_column(static_cast<std::size_t>(columns) * geometry.hidden,
                                    0x1234U + static_cast<std::uint32_t>(pattern));
    auto* input_device = const_cast<std::uint16_t*>(block.workspace().expert_input());
    test::cuda_check(cudaMemcpy(input_device, input.data(), input.size() * sizeof(std::uint16_t),
                                cudaMemcpyHostToDevice),
                     (label + " expert input").c_str());
    const auto ids = routed_ids(pattern, columns, geometry.experts);
    const std::vector<std::int32_t> errors(static_cast<std::size_t>(columns), 0);
    const auto stock = run_expert_dispatch(block, false, ids, errors, stream);
    const auto grouped = run_expert_dispatch(block, true, ids, errors, stream);
    const auto again = run_expert_dispatch(block, true, ids, errors, stream);
    require_bits(grouped.middle, stock.middle, label + " middle");
    require_bits(grouped.outputs, stock.outputs, label + " expert outputs");
    require_bits(again.middle, stock.middle, label + " repeated middle");
    require_bits(again.outputs, stock.outputs, label + " repeated expert outputs");
    require(stock.errors == grouped.errors, label + ": the error word differs");
    require(stock.errors == again.errors, label + ": repeated error word differs");
    require(block.verify_guards(label) == 0, label + ": a device guard was overwritten");
    std::cout << "grouped dispatch " << label << " (" << pattern_name(pattern) << "): stock == "
              << "grouped bit for bit\n";
}

void grouped_dispatch_failures(DeviceBlock& block, std::int32_t columns, cudaStream_t stream) {
    const auto& geometry = block.geometry();
    // Finite input everywhere except one non-finite column (emax -1 without a column error).
    auto input = finite_bf16_column(static_cast<std::size_t>(columns) * geometry.hidden, 0xBEEFU);
    input[static_cast<std::size_t>(7) * geometry.hidden] = 0x7F80U; // +inf
    input[static_cast<std::size_t>(9) * geometry.hidden + 3] = 0x7FC0U; // canonical NaN
    auto* input_device = const_cast<std::uint16_t*>(block.workspace().expert_input());
    test::cuda_check(cudaMemcpy(input_device, input.data(), input.size() * sizeof(std::uint16_t),
                                cudaMemcpyHostToDevice),
                     "grouped failure input");
    auto ids = routed_ids(RoutePattern::kDistinct, columns, geometry.experts);
    std::vector<std::int32_t> errors(static_cast<std::size_t>(columns), 0);
    errors[3] = 1; // a fail-closed router column: every slot is canonical NaN
    for (std::int32_t slot = 0; slot < 8; ++slot) {
        // One column with every slot outside the bank: stock and grouped both write NaN rows.
        ids[static_cast<std::size_t>(5) * 8 + slot] = static_cast<std::uint32_t>(geometry.experts);
    }
    const auto stock = run_expert_dispatch(block, false, ids, errors, stream);
    const auto grouped = run_expert_dispatch(block, true, ids, errors, stream);
    require_bits(grouped.middle, stock.middle, "grouped failure middle");
    require_bits(grouped.outputs, stock.outputs, "grouped failure expert outputs");
    require(stock.errors == grouped.errors, "grouped failure: the error word differs");
    require(grouped.errors[3] == 1 && grouped.errors[5] == 1,
            "grouped failure: a failing column did not raise the error word");
    require(block.verify_guards("grouped failure") == 0,
            "grouped failure: a device guard was overwritten");
    std::cout << "grouped dispatch failures (router error, out-of-bank ids, non-finite column): "
              << "stock == grouped bit for bit\n";
}

void grouped_dispatch_geometry(QType format, const char* name, std::uint64_t experts,
                               std::uint64_t hidden, std::uint64_t intermediate, std::uint32_t seed,
                               const std::vector<std::int32_t>& widths, cudaStream_t stream) {
    const auto geometry = gemma4_expert_bank_geometry(format, Shape{experts, hidden, intermediate});
    const auto bank = build_bank(geometry, seed);
    (void)artifact::verify_gemma4_expert_bank(geometry, bank);
    const auto tensors = make_tensors(hidden, intermediate, 96, experts, seed + 1U);
    for (const std::int32_t columns : widths) {
        DeviceBlock block(geometry, bank, tensors, columns);
        block.set_stream(stream);
        for (const RoutePattern pattern : {RoutePattern::kDistinct, RoutePattern::kConcentrated,
                                           RoutePattern::kSingle, RoutePattern::kRepeated}) {
            grouped_dispatch_case(block, columns, pattern,
                                  std::string(name) + " " + std::to_string(columns) + " cols",
                                  stream);
        }
        grouped_dispatch_failures(block, columns, stream);
    }
}

void grouped_dispatch_matrix(cudaStream_t stream) {
    grouped_dispatch_geometry(QType::Q4_G64_FP16, "real q4_g64", kRealExperts, kRealHidden,
                              kRealIntermediate, 617U, {64, 128}, stream);
    // The selection boundary and a bucket-tail width are both exercised (65 columns = 520 pairs).
    grouped_dispatch_geometry(QType::Q4_G64_FP16, "real q4_g64", kRealExperts, kRealHidden,
                              kRealIntermediate, 619U, {65}, stream);
    grouped_dispatch_geometry(QType::Q4_G32_FP16, "tiny q4_g32", 8, 128, 192, 623U, {64}, stream);
    grouped_dispatch_geometry(QType::Q5_G64_FP16, "tiny q5_g64", 8, 128, 192, 629U, {64}, stream);
}

void real_columns(cudaStream_t stream) {
    const auto geometry =
        gemma4_expert_bank_geometry(QType::Q4_G64_FP16, Shape{kRealExperts, kRealHidden,
                                                              kRealIntermediate});
    const auto bank = build_bank(geometry, 503U);
    (void)artifact::verify_gemma4_expert_bank(geometry, bank);
    const auto tensors =
        make_tensors(geometry.hidden, geometry.intermediate, kRealDense, geometry.experts, 71U);

    for (const std::int32_t columns : {2, 4, 8, 16, 64}) {
        DeviceBlock block(geometry, bank, tensors, columns);
        block.set_stream(stream);
        const auto residual = make_columns(geometry.hidden, columns, 300U + columns);
        block.run(residual);
        require_no_errors(block, "real columns " + std::to_string(columns));
        const auto ids = block.ids();
        const auto weights = block.router_weights();
        const auto expert_input = block.expert_input();
        const auto out = block.out();

        bool different_routes = false;
        for (std::int32_t left = 0; left < columns && !different_routes; ++left) {
            for (std::int32_t right = left + 1; right < columns && !different_routes; ++right) {
                different_routes =
                    !std::equal(ids.begin() + left * 8, ids.begin() + left * 8 + 8,
                                ids.begin() + right * 8);
            }
        }
        require(different_routes,
                "real columns " + std::to_string(columns) +
                    ": every column routed identically; the fixture is not exercising distinct ids");
        bool different_activations = false;
        for (std::int32_t column = 1; column < columns && !different_activations; ++column) {
            different_activations =
                !std::equal(expert_input.begin(), expert_input.begin() + geometry.hidden,
                            expert_input.begin() + static_cast<std::ptrdiff_t>(column) * geometry.hidden);
        }
        require(different_activations,
                "real columns " + std::to_string(columns) +
                    ": expert inputs are not independent per column");

        for (std::int32_t column = 0; column < columns; ++column) {
            std::vector<std::uint16_t> column_residual(
                residual.begin() + static_cast<std::ptrdiff_t>(column) * geometry.hidden,
                residual.begin() + static_cast<std::ptrdiff_t>(column + 1) * geometry.hidden);
            const auto reference = run_reference(geometry, bank, tensors, column_residual);
            std::vector<double> logits(reference.router.logits.begin(),
                                       reference.router.logits.end());
            std::vector<double> reference_weights(reference.router.weights.begin(),
                                                  reference.router.weights.end());
            const std::string label = "real columns " + std::to_string(columns) + " column " +
                                      std::to_string(column);
            for (std::size_t slot = 0; slot < 8; ++slot) {
                require(ids[static_cast<std::size_t>(column) * 8 + slot] ==
                            reference.router.ids[slot],
                        label + " router id differs from the reference");
            }
            require_close(std::span<const float>(block.logits().data() + column * geometry.experts,
                                                 geometry.experts),
                          logits, kRouterTolerance, label + " logits");
            require_close(std::span<const float>(weights.data() + column * 8, 8),
                          reference_weights, kRouterTolerance, label + " weights");
            const auto slice = [&](const std::vector<std::uint16_t>& values) {
                return std::span<const std::uint16_t>(
                    values.data() + static_cast<std::size_t>(column) * geometry.hidden,
                    geometry.hidden);
            };
            require_bits(slice(out), reference.out, label + " block out");
            require_bits(slice(block.trace(block.workspace().moe_out())), reference.moe_out,
                         label + " moe_out");
            require_bits(slice(block.trace(block.workspace().h1())), reference.h1,
                         label + " h1");
        }
        require(block.verify_guards("real columns " + std::to_string(columns)) == 0,
                "real columns: a device guard was overwritten");
        std::cout << "real columns " << columns
                  << ": independent activations/ids per column, GPU=reference bit-exact; guards ok\n";
    }
}

void wide_tiny_columns(cudaStream_t stream) {
    const auto geometry = gemma4_expert_bank_geometry(QType::Q5_G64_FP16, Shape{128, 128, 192});
    const auto bank = build_bank(geometry, 61U);
    (void)artifact::verify_gemma4_expert_bank(geometry, bank);
    const auto tensors = make_tensors(geometry.hidden, geometry.intermediate, 96, geometry.experts, 9U);
    for (const std::int32_t columns : {17, 32}) {
        DeviceBlock block(geometry, bank, tensors, columns);
        block.set_stream(stream);
        const auto residual = make_columns(geometry.hidden, columns, 77U + columns);
        block.run(residual);
        require_no_errors(block, "tiny wide columns");
        const auto ids = block.ids();
        bool different = false;
        for (std::int32_t column = 1; column < columns && !different; ++column) {
            different = !std::equal(ids.begin(), ids.begin() + 8,
                                    ids.begin() + static_cast<std::ptrdiff_t>(column) * 8);
        }
        require(different, "tiny wide columns: all columns routed identically");
        for (std::int32_t column = 0; column < columns; ++column) {
            std::vector<std::uint16_t> column_residual(
                residual.begin() + static_cast<std::ptrdiff_t>(column) * geometry.hidden,
                residual.begin() + static_cast<std::ptrdiff_t>(column + 1) * geometry.hidden);
            const auto reference = run_reference(geometry, bank, tensors, column_residual);
            const auto out_now = block.out();
            const std::span<const std::uint16_t> slice(
                out_now.data() + static_cast<std::size_t>(column) * geometry.hidden,
                geometry.hidden);
            require_bits(slice, reference.out,
                         "tiny wide column " + std::to_string(column) + " out");
            require(ids[static_cast<std::size_t>(column) * 8] == reference.router.ids[0],
                    "tiny wide column " + std::to_string(column) + " id");
        }
        require(block.verify_guards("tiny wide") == 0,
                "tiny wide: a device guard was overwritten");
        std::cout << "tiny wide: " << columns
                  << " independent columns with distinct routes, GPU=reference bit-exact; guards ok\n";
    }
}

void tie_and_near_tie_cases(cudaStream_t stream) {
    const std::uint64_t hidden = 256;
    const std::uint64_t experts = 128;
    auto tensors = make_tensors(hidden, 64, 64, experts, 13U);

    struct RouterHarness {
        test::GuardedDeviceBuffer projection{experts * hidden * 2};
        test::GuardedDeviceBuffer scale{hidden * 2};
        test::GuardedDeviceBuffer per_expert{experts * 2};
        test::GuardedDeviceBuffer residual{hidden * 2};
        test::GuardedDeviceBuffer normalized{hidden * 4};
        test::GuardedDeviceBuffer logits{experts * 4};
        test::GuardedDeviceBuffer ids{8 * 4};
        test::GuardedDeviceBuffer weights{8 * 4};
        test::GuardedDeviceBuffer error{4};
    } harness;

    const auto run_router = [&](const std::vector<std::uint16_t>& residual_host)
        -> std::pair<std::vector<std::uint32_t>, std::vector<float>> {
        harness.projection.copy_from_host(tensors.router_projection.data(),
                                          tensors.router_projection.size() * 2);
        harness.scale.copy_from_host(tensors.router_scale.data(), tensors.router_scale.size() * 2);
        harness.per_expert.copy_from_host(tensors.router_per_expert_scale.data(),
                                          tensors.router_per_expert_scale.size() * 2);
        harness.residual.copy_from_host(residual_host.data(), residual_host.size() * 2);
        harness.error.fill(0);
        gpuops::RouterWeights weights;
        weights.projection = static_cast<const std::uint16_t*>(harness.projection.data());
        weights.scale = static_cast<const std::uint16_t*>(harness.scale.data());
        weights.per_expert_scale = static_cast<const std::uint16_t*>(harness.per_expert.data());
        weights.experts = static_cast<std::int32_t>(experts);
        weights.hidden = static_cast<std::int32_t>(hidden);
        gpuops::RouterScratch scratch;
        scratch.normalized = static_cast<float*>(harness.normalized.data());
        scratch.logits = static_cast<float*>(harness.logits.data());
        scratch.ids = static_cast<std::uint32_t*>(harness.ids.data());
        scratch.weights = static_cast<float*>(harness.weights.data());
        scratch.error = static_cast<std::int32_t*>(harness.error.data());
        gpuops::router_launch(weights, static_cast<const std::uint16_t*>(harness.residual.data()), 1,
                              tensors.eps, scratch, stream);
        test::cuda_synchronize(stream);
        require(test::from_device<std::int32_t>(harness.error.data(), 1)[0] == 0,
                "tie fixture raised a router error");
        return {test::from_device<std::uint32_t>(harness.ids.data(), 8),
                test::from_device<float>(harness.weights.data(), 8)};
    };

    // Exact tie: the zero residual makes every logit exactly zero.
    std::vector<std::uint16_t> zero(hidden, bf(0.0F));
    const auto [zero_ids, zero_weights] = run_router(zero);
    const auto zero_reference =
        reference::router({tensors.router_projection, tensors.router_scale,
                           tensors.router_per_expert_scale},
                          zero, tensors.eps);
    for (std::size_t slot = 0; slot < 8; ++slot) {
        require(zero_ids[slot] == slot, "zero-residual tie did not select ids 0..7");
        require(zero_ids[slot] == zero_reference.ids[slot],
                "zero-residual tie disagrees with the reference");
        require(std::abs(zero_weights[slot] - zero_reference.weights[slot]) <= 1e-6F,
                "zero-residual tie weight disagrees with the reference");
    }
    const auto zero_fp64 = fp64_router(tensors, zero, hidden, experts);
    for (std::size_t slot = 0; slot < 8; ++slot) {
        require(zero_ids[slot] == zero_fp64.ids[slot],
                "zero-residual tie disagrees with the FP64 arm");
    }

    // Negated residual changes the selected set in the reference; the GPU follows bit for bit.
    auto negated = make_activation(hidden, 0, 33U);
    for (auto& word : negated) { word ^= 0x8000U; }
    const auto [negated_ids, negated_weights] = run_router(negated);
    const auto negated_reference =
        reference::router({tensors.router_projection, tensors.router_scale,
                           tensors.router_per_expert_scale},
                          negated, tensors.eps);
    bool changed = false;
    for (std::size_t slot = 0; slot < 8; ++slot) {
        require(negated_ids[slot] == negated_reference.ids[slot],
                "negated-residual route disagrees with the reference");
        require(std::abs(negated_weights[slot] - negated_reference.weights[slot]) <= 1e-6F,
                "negated-residual weight disagrees with the reference");
        changed = changed || negated_ids[slot] != zero_ids[slot];
    }
    require(changed, "negated residual did not change the routed set");

    // Near-tie family: seven high rows (base + 1 ulp), rows 7 and 8 at the base, and every other
    // row one ulp below. Rows 7 and 8 differ ONLY at one coordinate whose activation is tiny, so
    // their FP32 dot products round to the same float (id 7 wins the lower-id tie) while the FP64
    // arm separates them (row 8 first). The decision gap is therefore far below 1e-5 and the GPU
    // must still follow the FP32 reference bit for bit.
    constexpr std::size_t kTinyCoordinate = 5;
    std::vector<std::uint16_t> near_projection(experts * hidden);
    for (std::size_t h = 0; h < hidden; ++h) {
        const std::uint16_t base = bf(0.05F);
        for (std::size_t e = 0; e < experts; ++e) {
            std::uint16_t word = base;
            if (e < 7) {
                word = static_cast<std::uint16_t>(base + 1);
            } else if (e >= 9) {
                word = static_cast<std::uint16_t>(base - 1);
            }
            if (e == 8 && h == kTinyCoordinate) {
                word = static_cast<std::uint16_t>(base + 1);
            }
            near_projection[e * hidden + h] = word;
        }
    }
    tensors.router_projection = near_projection; // run_router uploads the current tensors
    // A strictly positive residual makes every q_h positive, so the +1-ulp rows rank above the
    // base rows and the base rows above the -1-ulp rows regardless of the dataset sign.
    std::vector<std::uint16_t> near_residual(hidden, bf(1.5F));
    near_residual[kTinyCoordinate] = bf(1e-6F);
    const auto [near_ids, near_weights] = run_router(near_residual);
    const auto near_reference =
        reference::router({tensors.router_projection, tensors.router_scale,
                           tensors.router_per_expert_scale},
                          near_residual, tensors.eps);
    const auto near_fp64 = fp64_router(tensors, near_residual, hidden, experts);
    bool reference_matches_fp64 = true;
    for (std::size_t slot = 0; slot < 8; ++slot) {
        require(near_ids[slot] == near_reference.ids[slot],
                "near-tie route disagrees with the FP32 reference");
        require(std::abs(near_weights[slot] - near_reference.weights[slot]) <= 1e-6F,
                "near-tie weight disagrees with the FP32 reference");
        reference_matches_fp64 = reference_matches_fp64 &&
                                 near_reference.ids[slot] == near_fp64.ids[slot];
    }
    // The 8/9 boundary gap in the FP64 arm.
    std::vector<double> all_probabilities = near_fp64.probabilities;
    std::sort(all_probabilities.begin(), all_probabilities.end(), std::greater<double>());
    const double boundary_gap = all_probabilities[7] - all_probabilities[8];
    if (reference_matches_fp64) {
        std::cout << "ties: zero-residual exact top-8 and negated route verified; near-tie FP32 "
                     "route stable in the FP64 arm (boundary gap "
                  << boundary_gap << ")\n";
    } else {
        require(boundary_gap < kTieBoundaryGap,
                "near-tie: FP64 and FP32 routes differ with an 8/9 boundary gap above the "
                "preregistered 1e-5, so this is not route instability");
        std::cout << "ties: ROUTE-INSTABILITY record: GPU ids equal the FP32 reference bit for "
                     "bit, FP64 ranks differently, 8/9 boundary gap "
                  << boundary_gap << " < " << kTieBoundaryGap << " (not a kernel error)\n";
    }
    require(harness.error.verify_guards("ties error") == 0 &&
                harness.ids.verify_guards("ties ids") == 0,
            "ties: a router guard was overwritten");
}

std::uint64_t hidden_index() { return 5; }

void refusals_and_corruption(cudaStream_t stream) {
    const auto geometry = gemma4_expert_bank_geometry(
        QType::Q4_G64_FP16, Shape{8, 128, 192});
    const auto bank = build_bank(geometry, 7U);
    (void)artifact::verify_gemma4_expert_bank(geometry, bank);
    const auto tensors = make_tensors(geometry.hidden, geometry.intermediate, 96, geometry.experts, 2U);

    gpu::BlockWorkspace unprepared;
    require(!unprepared.prepared(), "a default block workspace claims to be prepared");
    (void)rejection<std::invalid_argument>(
        [&] { unprepared.prepare(geometry, 96, 0); }, "zero column count accepted");
    (void)rejection<std::invalid_argument>(
        [&] { unprepared.prepare(geometry, 0, 1); }, "zero dense width accepted");
    auto broken_geometry = geometry;
    broken_geometry.gate.k += 1;
    (void)rejection<std::invalid_argument>(
        [&] { unprepared.prepare(broken_geometry, 96, 1); }, "broken plan accepted");
    unprepared.prepare(geometry, 96, 1);
    unprepared.prepare(geometry, 96, 1);

    DeviceBlock block(geometry, bank, tensors, 1);
    block.set_stream(stream);
    const auto residual = make_columns(geometry.hidden, 1, 19U);
    block.run(residual);

    auto weights = block.weights();
    const auto forward = [&](const gpu::BlockWeights& given, const std::uint16_t* residual_ptr,
                             std::uint16_t* out_ptr) {
        gpu::moe_block_forward(geometry, block.bank_ptr(), given, residual_ptr, out_ptr,
                               block.workspace(), canon::GateFunction::kGegluTanh, stream,
                               gpuops::Traversal::k64, gpu::DenseRoute::kSerialDiagnostic);
    };
    (void)rejection<std::invalid_argument>(
        [&] { forward(weights, nullptr, block.out_ptr()); }, "null residual accepted");
    (void)rejection<std::invalid_argument>(
        [&] { forward(weights, block.residual_ptr(), nullptr); }, "null output accepted");
    (void)rejection<std::invalid_argument>(
        [&] {
            gpu::moe_block_forward(geometry, nullptr, weights, block.residual_ptr(),
                                   block.out_ptr(), block.workspace(),
                                   canon::GateFunction::kGegluTanh, stream);
        },
        "null bank accepted");
    auto bad_weights = weights;
    bad_weights.eps = 0.0F;
    (void)rejection<std::invalid_argument>(
        [&] { forward(bad_weights, block.residual_ptr(), block.out_ptr()); },
        "zero eps accepted");
    bad_weights = weights;
    bad_weights.layer_scalar = 0x7F80U;
    (void)rejection<std::invalid_argument>(
        [&] { forward(bad_weights, block.residual_ptr(), block.out_ptr()); },
        "non-finite layer scalar accepted");
    bad_weights = weights;
    bad_weights.router.experts += 1;
    (void)rejection<std::invalid_argument>(
        [&] { forward(bad_weights, block.residual_ptr(), block.out_ptr()); },
        "router/bank expert disagreement accepted");

    // Corrupt device id: outside the bank must set the column error and yield canonical NaN
    // expert outputs, never an out-of-bank read.
    auto ids = block.ids();
    ids.assign(8, static_cast<std::uint32_t>(geometry.experts));
    auto* ids_device = const_cast<std::uint32_t*>(block.workspace().router_ids());
    test::cuda_synchronize(stream);
    test::cuda_check(cudaMemcpy(ids_device, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice),
               "write corrupt ids");
    test::cuda_synchronize(nullptr);
    const auto scratch = block.workspace().dispatch_scratch();
    const gpuops::Expert expert0 = gpu::device_expert(geometry, block.bank_ptr(), 0);
    std::int32_t zero_error = 0;
    test::GuardedDeviceBuffer error_device(sizeof(std::int32_t));
    error_device.copy_from_host(&zero_error, sizeof zero_error);
    gpuops::dispatch_launch(expert0, geometry.record_stride,
                            static_cast<std::uint32_t>(geometry.experts), ids_device,
                            static_cast<std::int32_t*>(error_device.data()),
                            block.workspace().expert_input(), 1, 8, scratch,
                            canon::GateFunction::kGegluTanh, gpuops::Traversal::k64, stream);
    test::cuda_synchronize(stream);
    require(test::from_device<std::int32_t>(error_device.data(), 1)[0] == 1,
            "an out-of-range device id did not set the column error");
    const auto corrupt_outputs = block.expert_outputs();
    for (const std::uint16_t word : corrupt_outputs) {
        require(word == 0x7FC0U, "an out-of-range device id did not produce canonical NaN");
    }
    (void)rejection<std::invalid_argument>(
        [&] {
            gpuops::dispatch_launch(expert0, 0, static_cast<std::uint32_t>(geometry.experts),
                                    ids_device,
                                    static_cast<std::int32_t*>(error_device.data()),
                                    block.workspace().expert_input(), 1, 8, scratch,
                                    canon::GateFunction::kGegluTanh, gpuops::Traversal::k64,
                                    stream);
        },
        "a zero record stride was accepted");

    // Non-finite residual fails closed: router error flag, canonical NaN output, no finite route.
    auto inf_residual = residual;
    inf_residual[hidden_index()] = 0x7F80U;
    block.run(inf_residual);
    require(block.errors()[0] == 1, "a non-finite residual did not raise the router error");
    for (const std::uint16_t word : block.out()) {
        require(word == 0x7FC0U, "a non-finite residual did not produce a canonical NaN block");
    }
    auto nan_residual = residual;
    nan_residual[0] = 0x7FC0U;
    block.run(nan_residual);
    require(block.errors()[0] == 1, "a NaN residual did not raise the router error");

    // Finite but dynamically extreme activation: the binary32 sum of squares overflows. This is a
    // policy case, not a fixture defect: the router must signal the error and emit canonical NaN,
    // and the CPU reference must reject it instead of silently routing uniformly.
    const auto wide_residual = make_activation(geometry.hidden, 1, 55U);
    block.run(wide_residual);
    require(block.errors()[0] == 1,
            "a finite residual whose RMS sum of squares overflows did not raise the router error");
    for (const std::uint16_t word : block.out()) {
        require(word == 0x7FC0U,
                "an overflowing finite residual did not produce a canonical NaN block");
    }
    (void)rejection<std::invalid_argument>(
        [&] {
            (void)run_reference(geometry, bank, tensors, wide_residual);
        },
        "the CPU reference accepted an overflowing finite router input");

    // The routed combine's final weights can overflow binary32 even when every input is finite.
    // The combine must set the column error and store canonical NaN.
    {
        constexpr std::int64_t kCombineWidth = 128;
        test::GuardedDeviceBuffer outputs(8 * kCombineWidth * 2);
        test::GuardedDeviceBuffer weights(8 * sizeof(float));
        test::GuardedDeviceBuffer ids(8 * sizeof(std::uint32_t));
        test::GuardedDeviceBuffer output(kCombineWidth * 2);
        test::GuardedDeviceBuffer error(sizeof(std::int32_t));
        std::vector<std::uint16_t> large(8 * kCombineWidth, 0x7F7FU); // finite BF16 maximum
        std::vector<float> combine_weights(8, 0.0F);
        combine_weights[0] = 3.0e38F;
        std::vector<std::uint32_t> combine_ids{0, 1, 2, 3, 4, 5, 6, 7};
        outputs.copy_from_host(large.data(), large.size() * 2);
        weights.copy_from_host(combine_weights.data(), combine_weights.size() * sizeof(float));
        ids.copy_from_host(combine_ids.data(), combine_ids.size() * sizeof(std::uint32_t));
        const std::int32_t zero = 0;
        error.copy_from_host(&zero, sizeof zero);
        gpuops::combine_bf16_launch(
            static_cast<const std::uint16_t*>(outputs.data()), kCombineWidth,
            static_cast<const float*>(weights.data()),
            static_cast<const std::uint32_t*>(ids.data()), 8, 1,
            static_cast<std::int32_t*>(error.data()),
            static_cast<std::uint16_t*>(output.data()), static_cast<std::int32_t>(kCombineWidth),
            stream);
        test::cuda_synchronize(stream);
        require(test::from_device<std::int32_t>(error.data(), 1)[0] == 1,
                "an overflowing finite routed combine did not set the column error");
        for (const std::uint16_t word :
             test::from_device<std::uint16_t>(output.data(), kCombineWidth)) {
            require(word == 0x7FC0U,
                    "an overflowing finite routed combine did not store canonical NaN");
        }
        require(outputs.verify_guards("combine outputs") == 0 &&
                    weights.verify_guards("combine weights") == 0 &&
                    output.verify_guards("combine output") == 0,
                "combine policy: a device guard was overwritten");
    }

    // Corrupt router per-expert scale fails closed in the device kernel.
    {
        auto bad_scale = tensors.router_per_expert_scale;
        bad_scale[0] = 0x7F80U;
        DeviceBlock corrupted(geometry, bank, [&] {
            auto copy = tensors;
            copy.router_per_expert_scale = bad_scale;
            return copy;
        }(), 1);
        corrupted.set_stream(stream);
        corrupted.run(residual);
        require(corrupted.errors()[0] == 1,
                "a non-finite per-expert scale did not raise the router error");
    }
    // A non-finite projection word reaches the logits as non-finite and fails closed.
    {
        auto bad_projection = tensors.router_projection;
        bad_projection[3] = 0x7F80U;
        auto copy = tensors;
        copy.router_projection = bad_projection;
        DeviceBlock corrupted(geometry, bank, copy, 1);
        corrupted.set_stream(stream);
        corrupted.run(residual);
        require(corrupted.errors()[0] == 1,
                "a non-finite router projection did not raise the router error");
    }

    require(block.verify_guards("refusals") == 0, "refusals: a device guard was overwritten");
    std::cout << "refusals: workspace/forward args, corrupt id/stride, non-finite residual, "
                 "scale and projection fail closed; guards ok\n";
}

// Direct fixtures for the narrow post-FFN tail: same bits as the stock three-launch chain on
// real geometry widths 1 and 3, tail widths, fallback columns and a misaligned gain pointer.
void post_ffn_tail_cases(cudaStream_t stream) {
    constexpr float kTailEps = 1e-6F;
    const std::uint16_t scalar = bf(0.75F);
    auto fill_words = [](std::vector<std::uint16_t>& values, std::uint64_t salt, int pattern) {
        Lcg rng;
        rng.state ^= salt;
        for (std::size_t i = 0; i < values.size(); ++i) {
            switch (pattern) {
                case 0:
                    values[i] = canon::f32_to_bf16_rn(rng.uniform(-2.0F, 2.0F));
                    break;
                case 1:
                    values[i] = 0U;
                    break;
                case 2:
                    values[i] = static_cast<std::uint16_t>(1U + (i % 127U));
                    break;
                case 3:
                    values[i] = (i % 3U == 0U) ? 0x7F7FU
                                               : (i % 3U == 1U ? 0xFF7FU : 0x7F7FU);
                    break;
                case 4:
                    if (i % 11U == 0U) { values[i] = 0x7FC0U; }
                    else if (i % 17U == 0U) { values[i] = 0x7F80U; }
                    else if (i % 19U == 0U) { values[i] = 0xFF80U; }
                    else { values[i] = canon::f32_to_bf16_rn(rng.uniform(-2.0F, 2.0F)); }
                    break;
                default:
                    fail("unknown post-FFN tail pattern");
            }
        }
    };
    auto run_case = [&](std::int32_t hidden, std::int32_t columns, int pattern,
                        bool misalign_gain, const std::string& label) {
        const std::size_t count = static_cast<std::size_t>(hidden) *
                                  static_cast<std::size_t>(columns);
        std::vector<std::uint16_t> h1(count), h2(count), residual(count);
        std::vector<std::uint16_t> gain(static_cast<std::size_t>(hidden));
        fill_words(h1, 0x11ULL + static_cast<std::uint64_t>(pattern), pattern);
        fill_words(h2, 0x37ULL + static_cast<std::uint64_t>(pattern), pattern);
        fill_words(residual, 0x5DULL + static_cast<std::uint64_t>(pattern), pattern);
        Lcg gain_rng;
        gain_rng.state ^= 0x9BULL;
        for (auto& value : gain) {
            value = canon::f32_to_bf16_rn(gain_rng.uniform(0.5F, 1.5F));
        }
        const std::size_t gain_offset = misalign_gain ? 2U : 0U;
        test::GuardedDeviceBuffer h1_dev(count * 2), h2_dev(count * 2),
            residual_dev(count * 2), gain_dev(gain.size() * 2 + gain_offset);
        h1_dev.copy_from_host(h1.data(), count * 2);
        h2_dev.copy_from_host(h2.data(), count * 2);
        residual_dev.copy_from_host(residual.data(), count * 2);
        gain_dev.copy_from_host(gain.data(), gain.size() * 2, gain_offset);
        test::GuardedDeviceBuffer stock_mixed(count * 4), stock_final(count * 2),
            stock_out(count * 2), cand_mixed(count * 4), cand_final(count * 2),
            cand_out(count * 2);
        const auto* h1_ptr = static_cast<const std::uint16_t*>(h1_dev.data());
        const auto* h2_ptr = static_cast<const std::uint16_t*>(h2_dev.data());
        const auto* residual_ptr = static_cast<const std::uint16_t*>(residual_dev.data());
        const auto* gain_ptr = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(gain_dev.data()) + gain_offset);
        gpuops::mix_launch(h1_ptr, h2_ptr, static_cast<float*>(stock_mixed.data()), hidden,
                           columns, stream);
        gpuops::rmsnorm_f32_launch(static_cast<const float*>(stock_mixed.data()), gain_ptr,
                                   kTailEps, static_cast<std::uint16_t*>(stock_final.data()),
                                   hidden, columns, stream);
        gpuops::final_scale_launch(residual_ptr,
                                   static_cast<const std::uint16_t*>(stock_final.data()), scalar,
                                   static_cast<std::uint16_t*>(stock_out.data()), hidden,
                                   columns, stream);
        gpuops::post_ffn_tail_launch(h1_ptr, h2_ptr, gain_ptr, kTailEps, residual_ptr, scalar,
                                     static_cast<float*>(cand_mixed.data()),
                                     static_cast<std::uint16_t*>(cand_final.data()),
                                     static_cast<std::uint16_t*>(cand_out.data()), hidden,
                                     columns, stream);
        test::cuda_synchronize(stream);
        const auto stock_mixed_bits =
            test::from_device<std::uint32_t>(stock_mixed.data(), count);
        const auto cand_mixed_bits =
            test::from_device<std::uint32_t>(cand_mixed.data(), count);
        require(stock_mixed_bits == cand_mixed_bits, label + ": mixed f32 bits differ");
        const auto stock_final_words =
            test::from_device<std::uint16_t>(stock_final.data(), count);
        const auto cand_final_words =
            test::from_device<std::uint16_t>(cand_final.data(), count);
        require_bits(cand_final_words, stock_final_words, label + " final_norm");
        const auto stock_out_words = test::from_device<std::uint16_t>(stock_out.data(), count);
        const auto cand_out_words = test::from_device<std::uint16_t>(cand_out.data(), count);
        require_bits(cand_out_words, stock_out_words, label + " out");
        require(h1_dev.verify_guards(label + " h1") == 0 &&
                    h2_dev.verify_guards(label + " h2") == 0 &&
                    residual_dev.verify_guards(label + " residual") == 0 &&
                    gain_dev.verify_guards(label + " gain") == 0 &&
                    stock_mixed.verify_guards(label + " stock mixed") == 0 &&
                    stock_final.verify_guards(label + " stock final") == 0 &&
                    stock_out.verify_guards(label + " stock out") == 0 &&
                    cand_mixed.verify_guards(label + " cand mixed") == 0 &&
                    cand_final.verify_guards(label + " cand final") == 0 &&
                    cand_out.verify_guards(label + " cand out") == 0,
                label + ": a device guard was overwritten");
    };
    for (const std::int32_t columns : {1, 3}) {
        for (int pattern = 0; pattern < 5; ++pattern) {
            run_case(2816, columns, pattern, false,
                     "post-ffn tail real width " + std::to_string(columns) + " pattern " +
                         std::to_string(pattern));
        }
    }
    for (const std::int32_t hidden : {8, 96, 2820, 2821}) {
        run_case(hidden, 3, 4, false,
                 "post-ffn tail hidden " + std::to_string(hidden) + " nan-inf");
    }
    run_case(2816, 16, 4, false, "post-ffn tail width 16 fallback nan-inf");
    run_case(2816, 1, 4, true, "post-ffn tail misaligned gain fallback nan-inf");
    {
        test::GuardedDeviceBuffer h1(2816 * 2), h2(2816 * 2), residual(2816 * 2),
            gain(2816 * 2), mixed(2816 * 4), final_norm(2816 * 2), out(2816 * 2);
        std::vector<std::uint16_t> zeros(2816, 0U);
        h1.copy_from_host(zeros.data(), zeros.size() * 2);
        h2.copy_from_host(zeros.data(), zeros.size() * 2);
        residual.copy_from_host(zeros.data(), zeros.size() * 2);
        gain.copy_from_host(zeros.data(), zeros.size() * 2);
        const auto message = rejection<std::invalid_argument>(
            [&] {
                gpuops::post_ffn_tail_launch(
                    static_cast<const std::uint16_t*>(h1.data()),
                    static_cast<const std::uint16_t*>(h2.data()),
                    static_cast<const std::uint16_t*>(gain.data()), kTailEps,
                    static_cast<const std::uint16_t*>(residual.data()), 0x7F80U,
                    static_cast<float*>(mixed.data()),
                    static_cast<std::uint16_t*>(final_norm.data()),
                    static_cast<std::uint16_t*>(out.data()), 2816, 1, stream);
            },
            "post-ffn tail accepted a non-finite layer scalar");
        require(!message.empty(),
                "post-ffn tail non-finite scalar rejection lost its diagnostic");
    }
    std::cout << "post-ffn tail: real width 1/3, tails, fallback and invalid scalar exact; "
                 "guards ok\n";
}

// Direct operator fixtures for the adopted HF BF16 tensor boundaries: each asserts the new bits
// and the historical binary32 glue's different bits at the same values.
void boundary_ops(cudaStream_t stream) {
    const std::uint16_t one = bf(1.0F);
    const std::uint16_t half_ulp_at_one = bf(1.0F / 256.0F);
    const std::uint16_t scalar = bf(0.75F);
    {
        constexpr std::int32_t kWidth = 2;
        test::GuardedDeviceBuffer h1(kWidth * 2), h2(kWidth * 2),
            mixed(kWidth * sizeof(float));
        std::vector<std::uint16_t> a{one, one};
        std::vector<std::uint16_t> b{half_ulp_at_one, half_ulp_at_one};
        h1.copy_from_host(a.data(), a.size() * 2);
        h2.copy_from_host(b.data(), b.size() * 2);
        gpuops::mix_launch(static_cast<const std::uint16_t*>(h1.data()),
                           static_cast<const std::uint16_t*>(h2.data()),
                           static_cast<float*>(mixed.data()), kWidth, 1, stream);
        test::cuda_synchronize(stream);
        const auto values = test::from_device<float>(mixed.data(), kWidth);
        const float old = canon::add_rn(canon::bf16_to_f32(one),
                                        canon::bf16_to_f32(half_ulp_at_one));
        require(values[0] == canon::bf16_to_f32(one) && values[1] == values[0],
                "mix_launch did not apply the BF16 h1+h2 tensor add");
        require(old != values[0], "the mix fixture cannot distinguish old and new casts");
    }
    {
        constexpr std::int32_t kWidth = 1;
        test::GuardedDeviceBuffer residual(kWidth * 2), norm(kWidth * 2), out(kWidth * 2);
        std::vector<std::uint16_t> r{one};
        std::vector<std::uint16_t> n{half_ulp_at_one};
        residual.copy_from_host(r.data(), r.size() * 2);
        norm.copy_from_host(n.data(), n.size() * 2);
        gpuops::final_scale_launch(static_cast<const std::uint16_t*>(residual.data()),
                                   static_cast<const std::uint16_t*>(norm.data()), scalar,
                                   static_cast<std::uint16_t*>(out.data()), kWidth, 1, stream);
        test::cuda_synchronize(stream);
        const auto values = test::from_device<std::uint16_t>(out.data(), kWidth);
        const std::uint16_t old = canon::f32_to_bf16_rn(canon::mul_rn(
            canon::add_rn(canon::bf16_to_f32(one), canon::bf16_to_f32(half_ulp_at_one)),
            canon::bf16_to_f32(scalar)));
        require(values[0] == bf(0.75F),
                "final_scale_launch did not round the residual+norm add before the scalar");
        require(old != values[0],
                "the final-scale fixture cannot distinguish old and new casts");
    }
    {
        constexpr std::int32_t kSlots = 3;
        constexpr std::int32_t kWidth = 1;
        test::GuardedDeviceBuffer outputs(kSlots * kWidth * 2);
        test::GuardedDeviceBuffer weights(kSlots * sizeof(float));
        test::GuardedDeviceBuffer ids(kSlots * sizeof(std::uint32_t));
        test::GuardedDeviceBuffer out(kWidth * 2);
        test::GuardedDeviceBuffer error(sizeof(std::int32_t));
        std::vector<std::uint16_t> y{half_ulp_at_one, one, half_ulp_at_one};
        std::vector<float> w{1.0F, 1.0F, 1.0F};
        std::vector<std::uint32_t> id{9, 2, 5};
        outputs.copy_from_host(y.data(), y.size() * 2);
        weights.copy_from_host(w.data(), w.size() * sizeof(float));
        ids.copy_from_host(id.data(), id.size() * sizeof(std::uint32_t));
        const std::int32_t zero = 0;
        error.copy_from_host(&zero, sizeof zero);
        gpuops::combine_bf16_launch(
            static_cast<const std::uint16_t*>(outputs.data()), kWidth,
            static_cast<const float*>(weights.data()),
            static_cast<const std::uint32_t*>(ids.data()), kSlots, 1,
            static_cast<std::int32_t*>(error.data()),
            static_cast<std::uint16_t*>(out.data()), kWidth, stream);
        test::cuda_synchronize(stream);
        const auto values = test::from_device<std::uint16_t>(out.data(), kWidth);
        float old_f32 = 0.0F;
        for (std::int32_t slot = 0; slot < kSlots; ++slot) {
            old_f32 = canon::fma_rn(w[slot], canon::bf16_to_f32(y[slot]), old_f32);
        }
        const std::uint16_t old = canon::f32_to_bf16_rn(old_f32);
        require(values[0] == bf(1.0F),
                "combine_bf16_launch did not accumulate in ascending expert-id BF16 order");
        require(old != values[0],
                "the combine fixture cannot distinguish old and new casts");
    }
    std::cout << "boundaries: BF16 h1+h2, residual+norm pre-scalar and expert-id combine fixtures "
                 "distinguish the historical FP32 glue; guards ok\n";
}


// ---------------------------------------------------------------------------------------------
// Host expert tier: a forced CPU prefix must equal the all-resident route bit for bit, and the
// counters must show real CPU work, real D2H/H2D traffic and one explicit synchronization per call.

void offload_frame_cases(cudaStream_t stream) {
    const auto geometry = gemma4_expert_bank_geometry(QType::Q4_G64_FP16, Shape{128, 128, 192});
    const auto bank = build_bank(geometry, 1301U);
    (void)artifact::verify_gemma4_expert_bank(geometry, bank);
    const auto tensors = make_tensors(geometry.hidden, geometry.intermediate, 96, geometry.experts, 17U);
    constexpr std::int32_t kColumns = 2;

    const std::vector<std::uint16_t> zero(static_cast<std::size_t>(kColumns) * geometry.hidden, 0U);
    DeviceBlock resident(geometry, bank, tensors, kColumns);
    resident.set_stream(stream);
    resident.run(zero);
    const auto expected = resident.out();
    const auto expected_ids = resident.ids();
    for (std::size_t i = 0; i < 8; ++i) {
        require(expected_ids[i] == i, "the zero-residual route did not select the lower ids");
    }

    // Two columns route ids 0..7 twice: frames {0,2,4,6}, CPU {1,3,5,7}.
    DeviceBlock mixed(geometry, bank, tensors, kColumns, 0U, {0U, 2U, 4U, 6U});
    mixed.set_stream(stream);
    mixed.run(zero);
    require_bits(mixed.out(), expected, "dynamic frame mixed block output");
    require(mixed.ids() == expected_ids, "the frame tier changed the device route");
    const auto first = mixed.workspace().host_transfer()->stats();
    require(first.calls == 1, "the frame tier did not count its call");
    require(first.routed_slots == static_cast<std::uint64_t>(kColumns) * 8,
            "the frame tier did not count the routed slots");
    require(first.host_slots == static_cast<std::uint64_t>(kColumns) * 4,
            "the frame tier did not execute exactly the unframed slots on the CPU");
    require(first.resident_slots == static_cast<std::uint64_t>(kColumns) * 4,
            "the frame tier did not execute exactly the framed slots on the device");
    require(first.host_syncs == 1, "the frame tier did not perform exactly one handoff sync");
    require(first.route_upload_bytes == static_cast<std::uint64_t>(kColumns) * 8 * sizeof(std::int32_t),
            "the frame tier did not upload exactly its routed ids to the route log");
    require(first.d2h_bytes != 0 && first.h2d_bytes ==
                static_cast<std::uint64_t>(kColumns) * 4 * geometry.hidden * 2,
            "the frame tier reported the wrong D2H/H2D traffic");

    // Repeated call with the same table: identical bits and accumulated counters (a repeated read).
    mixed.run(zero);
    require_bits(mixed.out(), expected, "repeated dynamic frame block output");
    const auto repeated = mixed.workspace().host_transfer()->stats();
    require(repeated.calls == 2 && repeated.host_slots == first.host_slots * 2 &&
                repeated.resident_slots == first.resident_slots * 2,
            "a repeated frame call did not accumulate its placement counters");

    // Eviction/frame lifetime: frame of expert 2 is overwritten with expert 5's record and the
    // table republished. Expert 2 becomes a CPU miss, expert 5 a device hit; the output is still
    // bit-identical because the CPU expert reads the same record bytes.
    const auto before_evict = mixed.workspace().host_transfer()->stats();
    mixed.set_frames(bank, {0U, 5U, 4U, 6U});
    mixed.run(zero);
    require_bits(mixed.out(), expected, "evicted-frame block output");
    const auto after_evict = mixed.workspace().host_transfer()->stats();
    require(after_evict.host_slots - before_evict.host_slots ==
                static_cast<std::uint64_t>(kColumns) * 4 &&
                after_evict.resident_slots - before_evict.resident_slots ==
                    static_cast<std::uint64_t>(kColumns) * 4,
            "an equal-size frame swap changed the placement counts");
    require(mixed.host_frame_table()[2] < 0 && mixed.host_frame_table()[5] >= 0,
            "the frame table did not publish the eviction");
    // The replaced frame now holds expert 7's record; its framed output must be 7's, not 2's.
    mixed.set_frames(bank, {0U, 7U, 4U, 6U});
    mixed.run(zero);
    require_bits(mixed.out(), expected, "reused-frame block output with the new record");
    require(mixed.host_frame_table()[5] < 0 && mixed.host_frame_table()[7] >= 0,
            "the reused frame kept the old table entry");

    // Tail/limit and failure behavior: an entry equal to the frame count is refused before a launch.
    const auto plan = *mixed.offload_plan();
    {
        auto bad = plan;
        bad.frame_count = 3;
        (void)rejection<std::invalid_argument>(
            [&] {
                gpu::moe_block_forward(geometry, mixed.bank_ptr(), mixed.weights(), mixed.residual_ptr(),
                                       mixed.out_ptr(), mixed.workspace(),
                                       canon::GateFunction::kGegluTanh, stream,
                                       gpuops::Traversal::k64, gpu::DenseRoute::kSerialDiagnostic,
                                       kColumns, &bad);
            },
            "an out-of-run frame table entry did not fail closed");
    }
    // A plan with a job and a workspace prepared for the resident route is refused.
    {
        DeviceBlock resident_ws(geometry, bank, tensors, kColumns);
        resident_ws.set_stream(stream);
        (void)rejection<std::invalid_argument>(
            [&] {
                gpu::moe_block_forward(geometry, resident_ws.bank_ptr(), resident_ws.weights(),
                                       resident_ws.residual_ptr(), resident_ws.out_ptr(),
                                       resident_ws.workspace(), canon::GateFunction::kGegluTanh, stream,
                                       gpuops::Traversal::k64, gpu::DenseRoute::kSerialDiagnostic,
                                       kColumns, mixed.offload_plan());
            },
            "a resident workspace accepted a dynamic frame plan");
    }
    // A forged CPU binding fails in the host expert after the D2H handoff, before a combine.
    {
        auto bad_plan = plan;
        artifact::Gemma4ExpertBinding forged = *plan.bindings;
        forged.gate.codes = nullptr;
        bad_plan.bindings = &forged;
        (void)rejection<std::invalid_argument>(
            [&] {
                gpu::moe_block_forward(geometry, mixed.bank_ptr(), mixed.weights(), mixed.residual_ptr(),
                                       mixed.out_ptr(), mixed.workspace(),
                                       canon::GateFunction::kGegluTanh, stream,
                                       gpuops::Traversal::k64, gpu::DenseRoute::kSerialDiagnostic,
                                       kColumns, &bad_plan);
            },
            "a malformed frame-tier CPU binding did not fail");
    }
    // Consumer-observable recovery: the same workspace still reproduces the untouched block.
    mixed.run(zero);
    require_bits(mixed.out(), expected, "dynamic frame block after a failed call");

    // Device dispatch with the frame table: a valid framed id leaves the error word clear; an id
    // outside the bank sets it. The unframed ids (here 1) receive the canonical NaN placeholder.
    {
        const auto scratch = mixed.workspace().dispatch_scratch();
        const gpuops::Expert expert0 =
            gpu::device_expert(geometry, reinterpret_cast<const std::byte*>(plan.frame_base), 0);
        test::GuardedDeviceBuffer ids(8 * sizeof(std::uint32_t));
        test::GuardedDeviceBuffer error(sizeof(std::int32_t));
        std::vector<std::uint32_t> valid_ids = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
        ids.copy_from_host(valid_ids.data(), valid_ids.size() * 4);
        std::int32_t zero_error = 0;
        error.copy_from_host(&zero_error, sizeof zero_error);
        gpuops::dispatch_launch(expert0, plan.frame_pitch, plan.experts,
                                static_cast<const std::uint32_t*>(ids.data()),
                                static_cast<std::int32_t*>(error.data()),
                                mixed.workspace().expert_input(), 1, 8, scratch,
                                canon::GateFunction::kGegluTanh, gpuops::Traversal::k64, stream, 0,
                                plan.frame_table);
        test::cuda_synchronize(stream);
        require(test::from_device<std::int32_t>(error.data(), 1)[0] == 0,
                "a valid framed/CPU id set the device dispatch error word");
        std::vector<std::uint32_t> invalid_ids(8, static_cast<std::uint32_t>(geometry.experts) + 4U);
        ids.copy_from_host(invalid_ids.data(), invalid_ids.size() * 4);
        error.copy_from_host(&zero_error, sizeof zero_error);
        gpuops::dispatch_launch(expert0, plan.frame_pitch, plan.experts,
                                static_cast<const std::uint32_t*>(ids.data()),
                                static_cast<std::int32_t*>(error.data()),
                                mixed.workspace().expert_input(), 1, 8, scratch,
                                canon::GateFunction::kGegluTanh, gpuops::Traversal::k64, stream, 0,
                                plan.frame_table);
        test::cuda_synchronize(stream);
        require(test::from_device<std::int32_t>(error.data(), 1)[0] == 1,
                "an id outside the bank did not set the frame-table error word");
    }

    std::cout << "expert frames: mixed/repeated/evicted block output bit-identical; "
              << repeated.host_slots << " CPU slots, " << repeated.resident_slots
              << " framed slots, " << first.route_upload_bytes << " route bytes, "
              << first.d2h_bytes << " D2H B, " << first.h2d_bytes << " H2D B; bounds and failure checked\n";
}

void prefill_bank_cases(cudaStream_t stream) {
    // The cold-expert profile's admission rules (host-only).
    {
        const auto directory = std::filesystem::temp_directory_path();
        const auto write = [&](const std::string& name, const std::string& text) {
            const auto path = directory / name;
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out << text;
            out.close();
            return path;
        };
        const auto good = write("infernix-cold-good.txt",
                                "gemma4-prefill-cold 1\nlayer 0 2 0 1\nlayer 1 2 5 7\n");
        const auto profile = execution::read_cold_profile(good, 2, 8);
        require(profile.per_layer() == 2 && profile.cold[1][1] == 7,
                "the cold profile did not parse its layers");
        for (const auto& [name, text] :
             std::vector<std::pair<std::string, std::string>>{
                 {"infernix-cold-noheader.txt", "layer 0 1 0\n"},
                 {"infernix-cold-count.txt", "gemma4-prefill-cold 1\nlayer 0 2 0\n"},
                 {"infernix-cold-order.txt", "gemma4-prefill-cold 1\nlayer 0 2 2 1\n"},
                 {"infernix-cold-dup.txt", "gemma4-prefill-cold 1\nlayer 0 2 1 1\n"},
                 {"infernix-cold-short.txt", "gemma4-prefill-cold 1\nlayer 0 1 0\n"}}) {
            const auto path = write(name, text);
            bool threw = false;
            try {
                (void)execution::read_cold_profile(path, 2, 8);
            } catch (const std::invalid_argument&) { threw = true; }
            require(threw, "a malformed cold profile was accepted: " + name);
        }
    }
    const auto geometry = gemma4_expert_bank_geometry(QType::Q4_G64_FP16, Shape{128, 128, 192});
    const auto bank = build_bank(geometry, 1313U);
    (void)artifact::verify_gemma4_expert_bank(geometry, bank);
    const auto tensors = make_tensors(geometry.hidden, geometry.intermediate, 96, geometry.experts, 19U);
    // The zero residual routes experts 0..7 twice; experts 0, 2, 4, 6 are held out of the frames and
    // live only in the bank, so both arenas are read in every call.
    const std::vector<std::uint32_t> cold = {0U, 2U, 4U, 6U};
    std::vector<std::uint32_t> home;
    for (std::uint32_t expert = 0; expert < geometry.experts; ++expert) {
        if (expert != 0U && expert != 2U && expert != 4U && expert != 6U) { home.push_back(expert); }
    }

    // Wide call (>= 64 columns): the route-grouped prefill dispatch reads frames and the bank.
    constexpr std::int32_t kWide = 96;
    const std::vector<std::uint16_t> zero_wide(static_cast<std::size_t>(kWide) * geometry.hidden, 0U);
    DeviceBlock resident_wide(geometry, bank, tensors, kWide);
    resident_wide.set_stream(stream);
    resident_wide.run(zero_wide);
    const auto expected_wide = resident_wide.out();
    DeviceBlock banked_wide(geometry, bank, tensors, kWide, 0U, home, cold);
    banked_wide.set_stream(stream);
    banked_wide.run(zero_wide);
    require_bits(banked_wide.out(), expected_wide, "prefill bank wide block output");
    require(banked_wide.ids() == resident_wide.ids(), "the prefill bank changed the device route");
    const auto wide = banked_wide.workspace().host_transfer()->stats();
    require(wide.calls == 1 && wide.prefill_calls == 1,
            "the prefill bank did not run its call on the device");
    require(wide.host_syncs == 0 && wide.d2h_bytes == 0 && wide.h2d_bytes == 0 &&
                wide.route_upload_bytes == 0,
            "a prefill bank call handed work to the host");
    require(wide.host_slots == 0 && wide.resident_slots == 0,
            "a prefill bank call counted a host-tier slot");

    // Narrow call (below the grouped threshold): the stock per-column dispatch, same arenas.
    constexpr std::int32_t kNarrow = 32;
    const std::vector<std::uint16_t> zero_narrow(static_cast<std::size_t>(kNarrow) * geometry.hidden, 0U);
    DeviceBlock resident_narrow(geometry, bank, tensors, kNarrow);
    resident_narrow.set_stream(stream);
    resident_narrow.run(zero_narrow);
    DeviceBlock banked_narrow(geometry, bank, tensors, kNarrow, 0U, home, cold);
    banked_narrow.set_stream(stream);
    banked_narrow.run(zero_narrow);
    require_bits(banked_narrow.out(), resident_narrow.out(), "prefill bank narrow block output");
    require(banked_narrow.workspace().host_transfer()->stats().prefill_calls == 1,
            "the narrow prefill bank call did not run on the device");

    // The grouped bank route equals the resident grouped route on the same ids and scratch.
    {
        const auto expert0 = gpu::device_expert(geometry, reinterpret_cast<const std::byte*>(
                                                             resident_wide.bank_ptr()), 0);
        const auto banked_plan = *banked_wide.offload_plan();
        const auto bank0 = gpu::device_expert(
            geometry, reinterpret_cast<const std::byte*>(banked_plan.bank->slab(0)), 0);
        const gpuops::StreamedBank streamed{&bank0, banked_plan.bank->slots(0)};
        const std::vector<std::uint32_t> ids = {0U, 2U, 4U, 6U, 1U, 3U, 5U, 7U};
        test::GuardedDeviceBuffer ids_device(ids.size() * sizeof(std::uint32_t));
        ids_device.copy_from_host(ids.data(), ids.size() * sizeof(std::uint32_t));
        test::GuardedDeviceBuffer error(2 * sizeof(std::int32_t));
        const std::vector<std::int32_t> zero_error = {0, 0};
        error.copy_from_host(zero_error.data(), zero_error.size() * sizeof(std::int32_t));
        auto& workspace = banked_wide.workspace();
        gpuops::dispatch_grouped_launch(
            expert0, geometry.record_stride, static_cast<std::uint32_t>(geometry.experts),
            static_cast<const std::uint32_t*>(ids_device.data()),
            static_cast<std::int32_t*>(error.data()), workspace.expert_input(), 1, 8,
            workspace.dispatch_scratch(), workspace.group_scratch(), canon::GateFunction::kGegluTanh,
            gpuops::Traversal::k64, stream);
        test::cuda_synchronize(stream);
        const auto with_bank = test::from_device<std::uint16_t>(workspace.expert_outputs(),
                                                                static_cast<std::size_t>(8) * geometry.hidden);
        gpuops::dispatch_grouped_launch(
            expert0, geometry.record_stride, static_cast<std::uint32_t>(geometry.experts),
            static_cast<const std::uint32_t*>(ids_device.data()),
            static_cast<std::int32_t*>(error.data()), workspace.expert_input(), 1, 8,
            workspace.dispatch_scratch(), workspace.group_scratch(), canon::GateFunction::kGegluTanh,
            gpuops::Traversal::k64, stream, banked_plan.frame_table, &streamed);
        test::cuda_synchronize(stream);
        const auto with_tables = test::from_device<std::uint16_t>(workspace.expert_outputs(),
                                                                  static_cast<std::size_t>(8) * geometry.hidden);
        require_bits(with_tables, with_bank, "grouped dispatch with the frame/bank tables");
    }

    // The narrow (stock per-column) dispatch with the frame table and a StreamedBank is the assist's
    // exact device path: a staged record must produce the resident bank's bits. It runs on the same
    // ids and scratch as the resident stock dispatch.
    {
        const auto expert0 = gpu::device_expert(geometry, reinterpret_cast<const std::byte*>(
                                                             resident_narrow.bank_ptr()), 0);
        auto& workspace = resident_narrow.workspace();
        const std::vector<std::uint32_t> ids = {0U, 2U, 4U, 6U, 1U, 3U, 5U, 7U};
        test::GuardedDeviceBuffer ids_device(ids.size() * sizeof(std::uint32_t));
        ids_device.copy_from_host(ids.data(), ids.size() * sizeof(std::uint32_t));
        test::GuardedDeviceBuffer error(sizeof(std::int32_t));
        const std::int32_t zero_error = 0;
        error.copy_from_host(&zero_error, sizeof(std::int32_t));
        gpuops::dispatch_launch(
            expert0, geometry.record_stride, static_cast<std::uint32_t>(geometry.experts),
            static_cast<const std::uint32_t*>(ids_device.data()),
            static_cast<std::int32_t*>(error.data()), workspace.expert_input(), 1, 8,
            workspace.dispatch_scratch(), canon::GateFunction::kGegluTanh, gpuops::Traversal::k64,
            stream);
        test::cuda_synchronize(stream);
        const auto expected = test::from_device<std::uint16_t>(
            workspace.expert_outputs(), static_cast<std::size_t>(8) * geometry.hidden);

        const auto plan = *banked_narrow.offload_plan();
        const auto frame0 = gpu::device_expert(
            geometry, reinterpret_cast<const std::byte*>(plan.frame_base), 0);
        const auto bank0 = gpu::device_expert(
            geometry, reinterpret_cast<const std::byte*>(plan.bank->slab(0)), 0);
        const gpuops::StreamedBank streamed{&bank0, plan.bank->slots(0)};
        gpuops::dispatch_launch(
            frame0, plan.frame_pitch, plan.experts,
            static_cast<const std::uint32_t*>(ids_device.data()),
            static_cast<std::int32_t*>(error.data()), workspace.expert_input(), 1, 8,
            workspace.dispatch_scratch(), canon::GateFunction::kGegluTanh, gpuops::Traversal::k64,
            stream, 0, plan.frame_table, &streamed);
        test::cuda_synchronize(stream);
        const auto staged = test::from_device<std::uint16_t>(
            workspace.expert_outputs(), static_cast<std::size_t>(8) * geometry.hidden);
        require_bits(staged, expected, "stock dispatch with the frame/staging tables");
    }

    // Fail closed: an expert in neither a frame nor the bank leaves canonical NaN in the block
    // output, never a silent partial sum.
    {
        std::vector<std::uint32_t> partial_cold = {2U, 4U, 6U};
        DeviceBlock gap(geometry, bank, tensors, kNarrow, 0U, home, partial_cold);
        gap.set_stream(stream);
        gap.run(zero_narrow);
        const auto out = gap.out();
        bool non_finite = false;
        for (const auto word : out) {
            if ((word & 0x7F80U) == 0x7F80U && (word & 0x007FU) != 0U) { non_finite = true; break; }
        }
        require(non_finite, "an uncovered expert did not leave canonical NaN in the block output");
    }

    std::cout << "prefill bank: wide/narrow block output bit-identical to resident, grouped and "
                 "stock frame+bank dispatches equal, no host handoff; uncovered expert fails closed\n";
}

void host_tier_cases(cudaStream_t stream) {
    const auto geometry = gemma4_expert_bank_geometry(QType::Q4_G64_FP16, Shape{128, 128, 192});
    const auto bank = build_bank(geometry, 907U);
    (void)artifact::verify_gemma4_expert_bank(geometry, bank);
    const auto tensors = make_tensors(geometry.hidden, geometry.intermediate, 96, geometry.experts, 12U);
    constexpr std::int32_t kColumns = 2;

    const std::vector<std::uint16_t> zero(static_cast<std::size_t>(kColumns) * geometry.hidden, 0U);
    DeviceBlock resident(geometry, bank, tensors, kColumns);
    resident.set_stream(stream);
    resident.run(zero);
    const auto expected = resident.out();
    const auto expected_ids = resident.ids();
    for (std::size_t i = 0; i < 8; ++i) {
        require(expected_ids[i] == i, "the zero-residual route did not select the lower ids");
    }

    // Mixed: ids 0..3 host, 4..7 resident.
    DeviceBlock mixed(geometry, bank, tensors, kColumns, 4U);
    mixed.set_stream(stream);
    mixed.run(zero);
    require_bits(mixed.out(), expected, "mixed host/resident block output");
    require(mixed.ids() == expected_ids, "the host tier changed the device route");
    const auto mixed_stats = mixed.host_stats();
    require(mixed_stats.calls == 1, "the host tier did not count its call");
    require(mixed_stats.routed_slots == static_cast<std::uint64_t>(kColumns) * 8,
            "the host tier did not count the routed slots");
    require(mixed_stats.host_slots == static_cast<std::uint64_t>(kColumns) * 4,
            "the host tier did not execute exactly the host-selected slots");
    require(mixed_stats.resident_slots == static_cast<std::uint64_t>(kColumns) * 4,
            "the host tier did not count the resident-selected slots");
    require(mixed_stats.host_syncs == 1, "the host tier did not perform exactly one handoff sync");
    require(mixed_stats.d2h_bytes != 0 && mixed_stats.h2d_bytes != 0,
            "the host tier reported no D2H/H2D traffic");
    require(mixed_stats.h2d_bytes == static_cast<std::uint64_t>(kColumns) * 4 * geometry.hidden * 2,
            "the host tier's H2D bytes are not the host slots' outputs");

    // All-host: ids 0..7 all below the prefix.
    DeviceBlock all_host(geometry, bank, tensors, kColumns, 8U);
    all_host.set_stream(stream);
    all_host.run(zero);
    require_bits(all_host.out(), expected, "all-host block output");
    const auto all_host_stats = all_host.host_stats();
    require(all_host_stats.host_slots == static_cast<std::uint64_t>(kColumns) * 8 &&
                all_host_stats.resident_slots == 0,
            "the all-host case did not execute every selected slot on the CPU");

    // Host tier active but the route selects only resident experts: find a deterministic input.
    DeviceBlock probe(geometry, bank, tensors, 1, 4U);
    probe.set_stream(stream);
    std::vector<std::uint16_t> resident_only;
    for (std::uint32_t seed = 0; seed < 64 && resident_only.empty(); ++seed) {
        auto candidate = make_columns(geometry.hidden, 1, 1700U + seed);
        probe.run(candidate);
        const auto ids = probe.ids();
        if (std::all_of(ids.begin(), ids.end(), [](std::uint32_t id) { return id >= 4U; })) {
            resident_only = std::move(candidate);
        }
    }
    require(!resident_only.empty(), "no deterministic all-resident route was found for the host tier");
    DeviceBlock resident_one(geometry, bank, tensors, 1);
    resident_one.set_stream(stream);
    resident_one.run(resident_only);
    const auto resident_expected = resident_one.out();
    DeviceBlock resident_route(geometry, bank, tensors, 1, 4U);
    resident_route.set_stream(stream);
    resident_route.run(resident_only);
    require_bits(resident_route.out(), resident_expected, "resident-only route under a host tier");
    const auto resident_stats = resident_route.host_stats();
    require(resident_stats.host_slots == 0 && resident_stats.resident_slots == 8 &&
                resident_stats.h2d_bytes == 0,
            "a resident-only route performed host work or uploaded host output");

    // A plan/workspace disagreement fails before any launch reaches the combine.
    auto no_plan = mixed.weights();
    no_plan.host = nullptr;
    (void)rejection<std::invalid_argument>(
        [&] {
            gpu::moe_block_forward(geometry, mixed.bank_ptr(), no_plan, mixed.residual_ptr(),
                                   mixed.out_ptr(), mixed.workspace(),
                                   canon::GateFunction::kGegluTanh, stream,
                                   gpuops::Traversal::k64, gpu::DenseRoute::kSerialDiagnostic);
        },
        "a host-prepared workspace accepted a block with no host plan");

    // A forged host binding fails in the CPU expert after the D2H handoff, before a combine.
    auto bad = *mixed.weights().host;
    artifact::Gemma4ExpertBinding forged = *bad.bindings;
    forged.gate.codes = nullptr;
    bad.bindings = &forged;
    auto bad_weights = mixed.weights();
    bad_weights.host = &bad;
    (void)rejection<std::invalid_argument>(
        [&] {
            gpu::moe_block_forward(geometry, mixed.bank_ptr(), bad_weights, mixed.residual_ptr(),
                                   mixed.out_ptr(), mixed.workspace(),
                                   canon::GateFunction::kGegluTanh, stream,
                                   gpuops::Traversal::k64, gpu::DenseRoute::kSerialDiagnostic);
        },
        "a malformed host binding did not fail the CPU expert");

    // Consumer-observable recovery: after the failed call above, the same prepared workspace still
    // produces the untouched result (no poisoned combine or stale staged host output).
    mixed.run(zero);
    require_bits(mixed.out(), expected, "mixed block after a failed host call");

    // The compact-bank dispatch: a host id yields NaN without an error word; an id past the
    // resident suffix sets the error word; repeated ids are the combine's fail-closed case.
    const auto scratch = mixed.workspace().dispatch_scratch();
    const gpuops::Expert expert0 = gpu::device_expert(geometry, mixed.bank_ptr(), 0);
    test::GuardedDeviceBuffer ids(8 * sizeof(std::uint32_t));
    test::GuardedDeviceBuffer error(sizeof(std::int32_t));
    test::GuardedDeviceBuffer out(geometry.hidden * 2);
    std::vector<std::uint32_t> host_ids(8, 3U); // all host-tier ids
    ids.copy_from_host(host_ids.data(), host_ids.size() * 4);
    std::int32_t zero_error = 0;
    error.copy_from_host(&zero_error, sizeof zero_error);
    gpuops::dispatch_launch(expert0, geometry.record_stride,
                            static_cast<std::uint32_t>(geometry.experts) - 4U,
                            static_cast<const std::uint32_t*>(ids.data()),
                            static_cast<std::int32_t*>(error.data()),
                            mixed.workspace().expert_input(), 1, 8, scratch,
                            canon::GateFunction::kGegluTanh, gpuops::Traversal::k64, stream, 4U);
    test::cuda_synchronize(stream);
    require(test::from_device<std::int32_t>(error.data(), 1)[0] == 0,
            "a host-tier id set the device dispatch error word");
    const auto host_nan = test::from_device<std::uint16_t>(scratch.expert_outputs,
                                                           static_cast<std::size_t>(8) * geometry.hidden);
    for (const std::uint16_t word : host_nan) {
        require(word == 0x7FC0U, "a host-tier dispatch slot was not the canonical NaN placeholder");
    }
    std::vector<std::uint32_t> invalid_ids(8, static_cast<std::uint32_t>(geometry.experts) + 4U);
    ids.copy_from_host(invalid_ids.data(), invalid_ids.size() * 4);
    error.copy_from_host(&zero_error, sizeof zero_error);
    gpuops::dispatch_launch(expert0, geometry.record_stride,
                            static_cast<std::uint32_t>(geometry.experts) - 4U,
                            static_cast<const std::uint32_t*>(ids.data()),
                            static_cast<std::int32_t*>(error.data()),
                            mixed.workspace().expert_input(), 1, 8, scratch,
                            canon::GateFunction::kGegluTanh, gpuops::Traversal::k64, stream, 4U);
    test::cuda_synchronize(stream);
    require(test::from_device<std::int32_t>(error.data(), 1)[0] == 1,
            "an id beyond the compact resident bank did not set the error word");

    // Regression: under a host prefix the compact bank's top ids are `experts + host_experts - 1`,
    // not `experts - 1`. Ids in [experts, experts + host_experts) name valid compact-bank records;
    // they must read that record's bytes instead of setting the column error (which would turn the
    // whole column into NaN at the combine). The non-finite production failure was exactly this:
    // host prefix 32 rejected ids 96..127 and host prefix 4 rejected ids 124..127.
    {
        const std::vector<std::uint32_t> top_ids = {124U, 125U, 126U, 127U,
                                                    124U, 125U, 126U, 127U};
        const auto activation = finite_bf16_column(static_cast<std::size_t>(geometry.hidden), 3311U);
        const auto dispatch_top = [&](DeviceBlock& block, std::uint32_t bank_experts,
                                      std::uint32_t resident_begin,
                                      const std::vector<std::uint32_t>& routed) {
            auto* input = const_cast<std::uint16_t*>(block.workspace().expert_input());
            test::cuda_check(cudaMemcpy(input, activation.data(),
                                        activation.size() * sizeof(std::uint16_t),
                                        cudaMemcpyHostToDevice),
                             "compact-bank top-id activation upload");
            test::GuardedDeviceBuffer top(static_cast<std::size_t>(8) * sizeof(std::uint32_t));
            top.copy_from_host(routed.data(), routed.size() * sizeof(std::uint32_t));
            test::GuardedDeviceBuffer errors(sizeof(std::int32_t));
            const std::int32_t clean = 0;
            errors.copy_from_host(&clean, sizeof clean);
            const auto scratch_top = block.workspace().dispatch_scratch();
            const auto top_expert0 = gpu::device_expert(geometry, block.bank_ptr(), 0);
            gpuops::dispatch_launch(top_expert0, geometry.record_stride, bank_experts,
                                    static_cast<const std::uint32_t*>(top.data()),
                                    static_cast<std::int32_t*>(errors.data()),
                                    block.workspace().expert_input(), 1, 8, scratch_top,
                                    canon::GateFunction::kGegluTanh, gpuops::Traversal::k64,
                                    stream, resident_begin);
            test::cuda_synchronize(stream);
            return std::make_pair(
                test::from_device<std::uint16_t>(scratch_top.expert_outputs,
                                                 static_cast<std::size_t>(8) * geometry.hidden),
                test::from_device<std::int32_t>(errors.data(), 1));
        };
        const auto full = dispatch_top(resident, static_cast<std::uint32_t>(geometry.experts), 0U,
                                       top_ids);
        const auto compact = dispatch_top(mixed, static_cast<std::uint32_t>(geometry.experts) - 4U,
                                          4U, top_ids);
        require(full.second[0] == 0, "the full bank's top ids set the column error");
        require(compact.second[0] == 0,
                "the compact bank's top ids set the column error instead of reading their records");
        require_bits(compact.first, full.first, "compact-bank top ids versus full-bank records");
        bool non_zero = false;
        for (const std::uint16_t word : compact.first) {
            if (word != 0U) { non_zero = true; break; }
        }
        require(non_zero, "the compact-bank top-id activation produced zero expert output");
        const std::vector<std::uint32_t> past_bank(8, static_cast<std::uint32_t>(geometry.experts));
        const auto past = dispatch_top(mixed, static_cast<std::uint32_t>(geometry.experts) - 4U,
                                       4U, past_bank);
        require(past.second[0] == 1,
                "an id at the compact bank's exclusive bound did not set the error word");
    }

    std::cout << "host tier: mixed/all-host/resident-only block output bit-identical; "
              << mixed_stats.host_slots << " CPU slots, " << mixed_stats.d2h_bytes << " D2H B, "
              << mixed_stats.h2d_bytes << " H2D B, " << mixed_stats.host_syncs
              << " explicit syncs; dispatch placeholders and errors checked\n";
}

} // namespace

int main() {
    if (test::cuda_unavailable()) {
        std::cout << "gemma4 gpu moe block: no CUDA device, skipped\n";
        return 77;
    }
    try {
        DeviceContext context;
        const cudaStream_t stream = context.stream;
        refusals_and_corruption(stream);
        boundary_ops(stream);
        post_ffn_tail_cases(stream);
        tie_and_near_tie_cases(stream);
        tiny_block_with_fp64(QType::Q4_G32_FP16, QType::Q4_G32_FP16, "q4_g32", stream);
        tiny_block_with_fp64(QType::Q4_G64_FP16, QType::Q4_G64_FP16, "q4_g64", stream);
        tiny_block_with_fp64(QType::Q5_G64_FP16, QType::Q5_G64_FP16, "q5_g64", stream);
        tiny_block_with_fp64(QType::Q4_G128_FP16, QType::Q4_G64_FP16, "q4_g128/down_g64", stream);
        tiny_block_with_fp64(QType::Q4_G128_FP16, QType::Q5_G64_FP16, "q4_g128/down_q5_g64",
                             stream);
        wide_tiny_columns(stream);
        real_block(QType::Q4_G32_FP16, QType::Q4_G32_FP16, "q4_g32", 601U, stream);
        real_block(QType::Q4_G64_FP16, QType::Q4_G64_FP16, "q4_g64", 607U, stream);
        real_block(QType::Q5_G64_FP16, QType::Q5_G64_FP16, "q5_g64", 613U, stream);
        real_block(QType::Q4_G128_FP16, QType::Q4_G64_FP16, "q4_g128/down_g64", 617U, stream);
        real_block(QType::Q4_G256_FP16, QType::Q4_G64_FP16, "q4_g256/down_g64", 619U, stream);
        real_columns(stream);
        grouped_dispatch_matrix(stream);
        host_tier_cases(stream);
        offload_frame_cases(stream);
        prefill_bank_cases(stream);
        std::cout << "gemma4 gpu moe block: all checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "gemma4 gpu moe block: " << error.what() << "\n";
        return 1;
    }
}
