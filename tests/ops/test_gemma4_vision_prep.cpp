#include "infernix/ops/gemma4_vision_prep.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

// BF16 output storage rounding is part of the Op's numerical criterion, not the oracle's.
constexpr PointwiseCriterion kCriterion{2.0e-5, 4.0e-3};

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

int run_scale_case(const char* label, int pixels, int tokens, std::uint32_t seed) {
    const std::size_t count = static_cast<std::size_t>(pixels) * tokens;
    std::vector<float> patches(count);
    fill_uniform(patches, seed, 0.0f, 1.0f);
    round_to_bf16(patches);
    std::vector<double> expected(count);
    for (std::size_t i = 0; i < count; ++i) {
        expected[i] = 2.0 * (static_cast<double>(patches[i]) - 0.5);
    }
    const auto bits = bf16_bits(patches);
    GuardedDeviceBuffer dpatches(count * 2), dout(count * 2);
    dpatches.copy_from_host(bits.data(), dpatches.bytes());
    Tensor patch_tensor(dpatches.data(), DType::BF16, {pixels, tokens});
    Tensor out_tensor(dout.data(), DType::BF16, {pixels, tokens});
    ops::gemma4_vision_scale_patches(patch_tensor, out_tensor, nullptr);
    cuda_synchronize();
    int failures = verify_pointwise(label, from_device_bf16(dout.data(), count), expected,
                                    kCriterion);
    failures += verify_exact("scale patches source unchanged",
                             from_device<std::uint16_t>(dpatches.data(), count), bits);
    failures += dpatches.verify_guards("scale patches source");
    failures += dout.verify_guards("scale patches output");
    return failures;
}

int run_rope_case(const char* label, int tokens, std::uint32_t seed) {
    constexpr int kDim   = 72;
    constexpr int kHeads = 16;
    constexpr int kHalf  = 18;
    constexpr double kTheta = 100.0;
    const std::size_t count = static_cast<std::size_t>(kDim) * kHeads * tokens;
    std::vector<float> q(count), k(count);
    fill_uniform(q, seed, -2.0f, 2.0f);
    fill_uniform(k, seed + 1u, -2.0f, 2.0f);
    round_to_bf16(q);
    round_to_bf16(k);

    // The reference reads exactly the FP32 angles the kernel reads.
    std::vector<float> table(static_cast<std::size_t>(kDim) * tokens);
    double frequency[kHalf];
    for (int i = 0; i < kHalf; ++i) { frequency[i] = std::pow(kTheta, -2.0 * i / 36.0); }
    for (int t = 0; t < tokens; ++t) {
        const int x = static_cast<int>((t * 37 + 11) % 120);
        const int y = static_cast<int>((t * 53 + 7) % 120);
        float* row = table.data() + static_cast<std::size_t>(t) * kDim;
        for (int axis = 0; axis < 2; ++axis) {
            const double coordinate = axis == 0 ? x : y;
            float* angles           = row + axis * 36;
            for (int i = 0; i < kHalf; ++i) {
                const double angle = coordinate * frequency[i];
                angles[i]          = static_cast<float>(std::cos(angle));
                angles[kHalf + i]  = static_cast<float>(std::sin(angle));
            }
        }
    }

    auto rotate = [&](const std::vector<float>& source) {
        std::vector<double> ideal(source.size());
        for (int t = 0; t < tokens; ++t) {
            const float* angles = table.data() + static_cast<std::size_t>(t) * kDim;
            for (int head = 0; head < kHeads; ++head) {
                for (int axis = 0; axis < 2; ++axis) {
                    for (int i = 0; i < kHalf; ++i) {
                        const std::size_t base =
                            (static_cast<std::size_t>(t) * kHeads + head) * kDim + axis * 36 + i;
                        // The kernel rounds each product to bf16 (HF multiplies bf16 tensors) before the add.
                        const auto product = [](float x, float y) {
                            return static_cast<double>(bf16_to_f32(f32_to_bf16(x * y)));
                        };
                        const float a = source[base];
                        const float b = source[base + kHalf];
                        const float c = angles[axis * 36 + i];
                        const float s = angles[axis * 36 + kHalf + i];
                        ideal[base]         = product(a, c) - product(b, s);
                        ideal[base + kHalf] = product(b, c) + product(a, s);
                    }
                }
            }
        }
        return ideal;
    };
    const auto expected_q = rotate(q);
    const auto expected_k = rotate(k);

    const auto q_bits = bf16_bits(q);
    const auto k_bits = bf16_bits(k);
    GuardedDeviceBuffer dtable(table.size() * sizeof(float)), dq(count * 2), dk(count * 2);
    dtable.copy_from_host(table.data(), dtable.bytes());
    dq.copy_from_host(q_bits.data(), dq.bytes());
    dk.copy_from_host(k_bits.data(), dk.bytes());
    Tensor table_tensor(dtable.data(), DType::FP32, {kDim, tokens});
    Tensor q_tensor(dq.data(), DType::BF16, {kDim, kHeads, tokens});
    Tensor k_tensor(dk.data(), DType::BF16, {kDim, kHeads, tokens});
    ops::gemma4_vision_axial_rope(table_tensor, q_tensor, k_tensor, nullptr);
    cuda_synchronize();
    int failures = verify_pointwise(std::string(label) + " q",
                                    from_device_bf16(dq.data(), count), expected_q, kCriterion);
    failures += verify_pointwise(std::string(label) + " k",
                                 from_device_bf16(dk.data(), count), expected_k, kCriterion);
    failures += verify_exact("rope table unchanged",
                             from_device<float>(dtable.data(), table.size()), table);
    failures += dtable.verify_guards("rope table");
    failures += dq.verify_guards("rope q");
    failures += dk.verify_guards("rope k");
    return failures;
}

// Bin b holds members[offsets[b] .. offsets[b+1]) in token order, as V2/V3 build it.
struct PoolPlan {
    std::vector<std::int32_t> offsets;
    std::vector<std::int32_t> members;
};

PoolPlan pool_plan(int cols, int real_rows, int total_tokens, int pool, int pooled) {
    const int bins_x = cols / pool;
    std::vector<int> bin_of_token(static_cast<std::size_t>(total_tokens), -1);
    PoolPlan plan;
    plan.offsets.assign(static_cast<std::size_t>(pooled) + 1, 0);
    for (int t = 0; t < total_tokens; ++t) {
        const int x = t % cols;
        const int y = t / cols;
        if (y >= real_rows) { continue; }
        const int bin = (x / pool) + bins_x * (y / pool);
        bin_of_token[static_cast<std::size_t>(t)] = bin;
        ++plan.offsets[static_cast<std::size_t>(bin) + 1];
    }
    for (int bin = 0; bin < pooled; ++bin) {
        plan.offsets[static_cast<std::size_t>(bin) + 1] += plan.offsets[static_cast<std::size_t>(bin)];
    }
    plan.members.resize(static_cast<std::size_t>(plan.offsets.back()));
    std::vector<std::int32_t> fill(plan.offsets.begin(), plan.offsets.end() - 1);
    for (int t = 0; t < total_tokens; ++t) {
        const int bin = bin_of_token[static_cast<std::size_t>(t)];
        if (bin >= 0) {
            plan.members[static_cast<std::size_t>(fill[static_cast<std::size_t>(bin)]++)] = t;
        }
    }
    return plan;
}

int run_pool_case(const char* label, int width, int cols, int real_rows, int pad_tokens,
                  std::uint32_t seed) {
    constexpr int kPool      = 3;
    const int total_tokens   = cols * real_rows + pad_tokens;
    const int bins_x         = cols / kPool;
    const int bins_y         = real_rows / kPool;
    const int pooled         = bins_x * bins_y;
    const double gain        = std::sqrt(static_cast<double>(width)) /
                        static_cast<double>(kPool * kPool);
    const std::size_t hidden_count = static_cast<std::size_t>(width) * total_tokens;
    std::vector<float> hidden(hidden_count), bias(width), scale(width);
    fill_uniform(hidden, seed, -3.0f, 3.0f);
    fill_uniform(bias, seed + 1u, -1.5f, 1.5f);
    fill_uniform(scale, seed + 2u, -1.5f, 1.5f);
    round_to_bf16(hidden);
    round_to_bf16(bias);
    round_to_bf16(scale);

    const PoolPlan plan = pool_plan(cols, real_rows, total_tokens, kPool, pooled);
    std::vector<double> expected(static_cast<std::size_t>(width) * pooled);
    for (int bin = 0; bin < pooled; ++bin) {
        for (int d = 0; d < width; ++d) {
            double sum = 0.0;
            for (int at = plan.offsets[static_cast<std::size_t>(bin)];
                 at < plan.offsets[static_cast<std::size_t>(bin) + 1]; ++at) {
                sum += static_cast<double>(
                    hidden[static_cast<std::size_t>(plan.members[static_cast<std::size_t>(at)]) *
                               width +
                           d]);
            }
            const double centered =
                sum * gain - static_cast<double>(bias[static_cast<std::size_t>(d)]);
            expected[static_cast<std::size_t>(bin) * width + d] =
                centered * static_cast<double>(scale[static_cast<std::size_t>(d)]);
        }
    }

    const auto hidden_bits = bf16_bits(hidden);
    GuardedDeviceBuffer dhidden(hidden_count * 2), doffsets((pooled + 1) * 4),
        dmembers(plan.members.size() * 4), dbias(width * 2), dscale(width * 2),
        dout(static_cast<std::size_t>(width) * pooled * 2);
    dhidden.copy_from_host(hidden_bits.data(), dhidden.bytes());
    doffsets.copy_from_host(plan.offsets.data(), doffsets.bytes());
    dmembers.copy_from_host(plan.members.data(), dmembers.bytes());
    dbias.copy_from_host(bf16_bits(bias).data(), dbias.bytes());
    dscale.copy_from_host(bf16_bits(scale).data(), dscale.bytes());
    Tensor hidden_tensor(dhidden.data(), DType::BF16, {width, total_tokens});
    Tensor offsets_tensor(doffsets.data(), DType::I32, {pooled + 1});
    Tensor members_tensor(dmembers.data(), DType::I32,
                          {static_cast<std::int32_t>(plan.members.size())});
    Tensor bias_tensor(dbias.data(), DType::BF16, {width});
    Tensor scale_tensor(dscale.data(), DType::BF16, {width});
    Tensor out_tensor(dout.data(), DType::BF16, {width, pooled});
    ops::gemma4_vision_pool(hidden_tensor, offsets_tensor, members_tensor, bias_tensor,
                            scale_tensor, gain, out_tensor, nullptr);
    cuda_synchronize();
    int failures = verify_pointwise(label,
                                    from_device_bf16(dout.data(),
                                                     static_cast<std::size_t>(width) * pooled),
                                    expected, kCriterion);
    failures += verify_exact("pool hidden unchanged",
                             from_device<std::uint16_t>(dhidden.data(), hidden_count),
                             hidden_bits);
    failures += dhidden.verify_guards("pool hidden");
    failures += doffsets.verify_guards("pool offsets");
    failures += dmembers.verify_guards("pool members");
    failures += dout.verify_guards("pool output");
    return failures;
}

int run_rmsnorm_case(const char* label, int width, int rows, float eps, std::uint32_t seed) {
    const std::size_t count = static_cast<std::size_t>(width) * rows;
    std::vector<float> input(count);
    fill_uniform(input, seed, -8.0f, 8.0f);
    round_to_bf16(input);
    std::vector<double> expected(count);
    for (int row = 0; row < rows; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * width;
        double sum_squares     = 0.0;
        for (int d = 0; d < width; ++d) {
            const double value = input[base + d];
            sum_squares += value * value;
        }
        const double inverse = 1.0 / std::sqrt(sum_squares / width + eps);
        for (int d = 0; d < width; ++d) { expected[base + d] = input[base + d] * inverse; }
    }
    const auto bits = bf16_bits(input);
    GuardedDeviceBuffer dx(count * 2), dout(count * 2);
    dx.copy_from_host(bits.data(), dx.bytes());
    Tensor x_tensor(dx.data(), DType::BF16, {width, rows});
    Tensor out_tensor(dout.data(), DType::BF16, {width, rows});
    ops::gemma4_vision_rmsnorm(x_tensor, eps, out_tensor, nullptr);
    cuda_synchronize();
    int failures =
        verify_pointwise(label, from_device_bf16(dout.data(), count), expected, kCriterion);
    failures += verify_exact("rmsnorm input unchanged",
                             from_device<std::uint16_t>(dx.data(), count), bits);
    failures += dx.verify_guards("rmsnorm input");
    failures += dout.verify_guards("rmsnorm output");
    return failures;
}

} // namespace

INFERNIX_OP_TEST(gemma4_vision_scale_patches) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = run_scale_case("scale patches 280", 768, 2520, 101u);
    failures += run_scale_case("scale patches 1120", 768, 10080, 202u);
    std::cout << (failures ? "FAIL" : "OK") << " gemma4_vision_scale_patches\n";
    return failures ? 1 : 0;
}

INFERNIX_OP_TEST(gemma4_vision_axial_rope) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = run_rope_case("axial rope 280", 2520, 303u);
    failures += run_rope_case("axial rope 1120", 10080, 404u);
    std::cout << (failures ? "FAIL" : "OK") << " gemma4_vision_axial_rope\n";
    return failures ? 1 : 0;
}

INFERNIX_OP_TEST(gemma4_vision_pool) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    // 280 soft tokens: 2520 patches on a 60x42 grid, 1152 hidden.
    int failures = run_pool_case("pool 280 60x42", 1152, 60, 42, 0, 505u);
    // 1120 soft tokens: 10,080 patches on a 120x84 grid.
    failures += run_pool_case("pool 1120 120x84", 1152, 120, 84, 0, 606u);
    // The padded-batch shape: 2340 real patches (60x39) plus 180 pad tokens.
    failures += run_pool_case("pool 280 padded batch", 1152, 60, 39, 180, 707u);
    std::cout << (failures ? "FAIL" : "OK") << " gemma4_vision_pool\n";
    return failures ? 1 : 0;
}

INFERNIX_OP_TEST(gemma4_vision_rmsnorm) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    constexpr float kEps = 1.0e-6f;
    int failures = run_rmsnorm_case("weightless rms hidden 1152x1120", 1152, 1120, kEps, 808u);
    failures += run_rmsnorm_case("weightless rms heads 72x2520", 72, 16 * 2520, kEps, 909u);
    failures += run_rmsnorm_case("weightless rms heads 72x10080", 72, 16 * 10080, kEps, 1010u);
    std::cout << (failures ? "FAIL" : "OK") << " gemma4_vision_rmsnorm\n";
    return failures ? 1 : 0;
}
