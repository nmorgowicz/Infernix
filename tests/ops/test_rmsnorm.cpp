#include "infernix/ops/rmsnorm.h"
#include "ops/op_family.h"
#include "ops/norm_test_common.h"
#include "core/device.h"
#include "core/decode_graph.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;
using namespace infernix::test::norm;

namespace {

// BF16 RNE alone can incur almost 2^-8 relative error; the gross bound must
// contain that storage error as well as FP32 reduction/rsqrt error.
constexpr ReductionCriterion rmsnorm_bf16_criterion() {
    return {/*relative_l2*/ 1.85e-3, /*gross_absolute*/ 1.0e-5,
            /*gross_relative_to_max_reference*/ 3.95e-3};
}

std::vector<double> rmsnorm_oracle(const std::vector<float>& input,
                                   const std::vector<float>& weight, const Shape& shape,
                                   bool unit_offset) {
    std::vector<double> output(input.size());
    const auto row_count = static_cast<std::int64_t>(shape.rows) * shape.tokens;
    for (std::int64_t row = 0; row < row_count; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * shape.d;
        double sum_squares     = 0.0;
        for (std::int32_t column = 0; column < shape.d; ++column) {
            const double value = input[base + column];
            sum_squares += value * value;
        }
        const double inverse = 1.0 / std::sqrt(sum_squares / static_cast<double>(shape.d) + kEps);
        for (std::int32_t column = 0; column < shape.d; ++column) {
            const double gain     = static_cast<double>(weight[column]) + (unit_offset ? 1.0 : 0.0);
            output[base + column] = static_cast<double>(input[base + column]) * inverse * gain;
        }
    }
    return output;
}

int run_case(const char* label, const Shape& shape, bool unit_offset, std::uint32_t seed,
             float input_scale = 4.0F, bool bf16x2_unaligned = false, bool replay = false,
             int width = 0) {
    const std::size_t count = shape.elements();
    std::vector<float> input(count), weight(shape.d);
    fill_uniform(input, seed, -input_scale, input_scale);
    fill_uniform(weight, seed + 1U, -1.5F, 1.5F);
    round_to_bf16(input);
    round_to_bf16(weight);
    weight[0] =
        unit_offset ? -1.0F : 0.0F; // Exact zero gain, without an intermediate BF16 gain cast.

    DeviceInput device_input  = make_input(input, bf16x2_unaligned);
    DeviceInput device_weight = make_input(weight, bf16x2_unaligned);
    const std::size_t leading = bf16x2_unaligned ? sizeof(std::uint16_t) : 0;
    GuardedDeviceBuffer output(leading + count * sizeof(std::uint16_t));
    output.fill(0xff);
    void* output_data = static_cast<std::uint8_t*>(output.data()) + leading;

    Tensor input_tensor = tensor_for(device_input.data, shape);
    Tensor weight_tensor(device_weight.data, DType::BF16, {shape.d});
    Tensor output_tensor = tensor_for(output_data, shape);
    if (width) {
        input_tensor = Tensor(device_input.data, DType::BF16,
                              {shape.d, shape.rows, width, shape.tokens / width});
        output_tensor =
            Tensor(output_data, DType::BF16, {shape.d, shape.rows, width, shape.tokens / width});
    }
    DeviceContext device;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    const auto launch = [&] {
        ops::rmsnorm(input_tensor, weight_tensor, kEps, unit_offset, output_tensor, device.stream);
    };
    int failures = 0;
    for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
        if (phase) {
            for (auto& value : input) value = -value;
            for (auto& value : weight) value = -value;
            const std::size_t offset = bf16x2_unaligned ? 1 : 0;
            for (std::size_t i = 0; i < input.size(); ++i)
                device_input.expected[i + offset] = f32_to_bf16(input[i]);
            for (std::size_t i = 0; i < weight.size(); ++i)
                device_weight.expected[i + offset] = f32_to_bf16(weight[i]);
            CUDA_CHECK(cudaMemcpy(device_input.storage.p, device_input.expected.data(),
                                  device_input.expected.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(device_weight.storage.p, device_weight.expected.data(),
                                  device_weight.expected.size() * 2, cudaMemcpyHostToDevice));
        }
        output.fill(0xff);
        cuda_synchronize();
        if (replay && phase == 0) {
            definition.capture(device.stream, launch);
            graph.instantiate(definition);
        }
        if (replay)
            graph.launch(device.stream);
        else
            launch();
        cuda_synchronize(device.stream);
        const auto reference = rmsnorm_oracle(input, weight, shape, unit_offset);
        failures += verify_reduction(label, from_device_bf16(output_data, count), reference,
                                     rmsnorm_bf16_criterion());
        failures += verify_output_storage(std::string(label) + " output", output, bf16x2_unaligned);
        failures += verify_preserved(std::string(label) + " preserves input", device_input);
        failures += verify_preserved(std::string(label) + " preserves weight", device_weight);
    }
    return failures;
}

// The aligned hidden-5376 route must round exactly as the generic kernel, which the same rows
// reach through a buffer offset by one element.
int run_generic_order_case(int tokens, bool unit_offset, std::uint32_t seed, float input_scale) {
    constexpr int d         = 5376;
    const std::size_t count = static_cast<std::size_t>(d) * tokens;
    std::vector<float> input(count), weight(d);
    fill_uniform(input, seed, -input_scale, input_scale);
    fill_uniform(weight, seed + 1U, -1.5F, 1.5F);
    std::vector<std::uint16_t> input_bits(count), weight_bits(d);
    for (std::size_t i = 0; i < count; ++i) input_bits[i] = f32_to_bf16(input[i]);
    for (int i = 0; i < d; ++i) weight_bits[static_cast<std::size_t>(i)] = f32_to_bf16(weight[i]);

    DeviceContext device;
    std::vector<std::vector<std::uint16_t>> results;
    for (int shift : {0, 1}) {
        DeviceBuffer x_buf((count + 1) * 2), w_buf((d + 1) * 2), out_buf((count + 1) * 2);
        x_buf.copy_from_host(input_bits.data(), count * 2, shift * 2);
        w_buf.copy_from_host(weight_bits.data(), d * 2, shift * 2);
        Tensor x(static_cast<std::uint16_t*>(x_buf.p) + shift, DType::BF16, {d, tokens});
        Tensor w(static_cast<std::uint16_t*>(w_buf.p) + shift, DType::BF16, {d});
        Tensor out(static_cast<std::uint16_t*>(out_buf.p) + shift, DType::BF16, {d, tokens});
        ops::rmsnorm(x, w, kEps, unit_offset, out, device.stream);
        cuda_synchronize(device.stream);
        results.emplace_back(count);
        out_buf.copy_to_host(results.back().data(), count * 2, shift * 2);
    }
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < count; ++i) mismatches += results[0][i] != results[1][i];
    if (mismatches == 0) return 0;
    std::cout << "FAIL rmsnorm hidden5376 generic order T=" << tokens
              << (unit_offset ? " offset" : " plain") << ": " << mismatches << " of " << count
              << " differ\n";
    return 1;
}

std::vector<std::uint16_t> bf16_pattern(int pattern, std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> bits(count);
    if (pattern == 0) {
        std::vector<float> values(count);
        fill_uniform(values, seed, -4.0F, 4.0F);
        for (std::size_t i = 0; i < count; ++i) bits[i] = f32_to_bf16(values[i]);
        return bits;
    }
    static const std::uint16_t kSubnormal[] = {0x0001U, 0x0002U, 0x007fU, 0x8001U,
                                               0x807fU, 0x0000U, 0x007eU, 0x8002U};
    static const std::uint16_t kMaxFinite[] = {0x7f7fU, 0xff7fU, 0x7f00U, 0xff00U,
                                               0x0001U, 0x3f80U, 0xbf80U, 0x0000U};
    static const std::uint16_t kNanInf[] = {0x7fc0U, 0x7e00U, 0x7f80U, 0xff80U, 0x7f7fU,
                                            0xff7fU, 0x0001U, 0x0000U, 0x3f80U, 0xbf80U};
    static const std::uint16_t kExtremeGain[] = {0x7f7fU, 0xff7fU, 0x0001U, 0x8001U, 0x7f80U,
                                                 0xff80U, 0x7fc0U, 0x0000U, 0x3f80U, 0xbf80U,
                                                 0x4000U, 0xc000U};
    const std::uint16_t* table = kSubnormal;
    std::size_t size            = sizeof(kSubnormal) / sizeof(kSubnormal[0]);
    if (pattern == 1) {
        for (auto& word : bits) word = 0x0000U;
        return bits;
    }
    if (pattern == 2) {
        size = sizeof(kMaxFinite) / sizeof(kMaxFinite[0]);
        table = kMaxFinite;
    } else if (pattern == 3) {
        size = sizeof(kNanInf) / sizeof(kNanInf[0]);
        table = kNanInf;
    } else if (pattern == 4) {
        size = sizeof(kExtremeGain) / sizeof(kExtremeGain[0]);
        table = kExtremeGain;
    }
    for (std::size_t i = 0; i < count; ++i) bits[i] = table[i % size];
    return bits;
}

Tensor shaped_bf16(void* data, const std::vector<std::int32_t>& ne) {
    if (ne.size() == 1) return Tensor(data, DType::BF16, {ne[0]});
    if (ne.size() == 2) return Tensor(data, DType::BF16, {ne[0], ne[1]});
    if (ne.size() == 3) return Tensor(data, DType::BF16, {ne[0], ne[1], ne[2]});
    return Tensor(data, DType::BF16, {ne[0], ne[1], ne[2], ne[3]});
}

std::size_t ne_count(const std::vector<std::int32_t>& ne) {
    std::size_t count = 1;
    for (auto dim : ne) count *= static_cast<std::size_t>(dim);
    return count;
}

// Aligned d=2816 rows<=8 plain takes the new order route; a one-word misaligned pointer reaches
// the stock generic kernel (aligned2 false). Compare raw BF16 output words for the same values,
// including guards, preserved inputs/weights, and every single-pointer misalignment.
int run_2816_order_alignment(const std::string& label, const std::vector<std::int32_t>& ne,
                             const std::vector<std::uint16_t>& x_bits,
                             const std::vector<std::uint16_t>& w_bits, bool unit_offset) {
    const std::size_t count  = x_bits.size();
    const std::size_t wcount = w_bits.size();
    DeviceContext device;
    const auto run_one = [&](int sx, int sw, int so, std::vector<std::uint16_t>& words) {
        std::vector<std::uint16_t> x_expected(static_cast<std::size_t>(sx) + count + 1, 0x5a5aU);
        for (std::size_t i = 0; i < count; ++i) x_expected[static_cast<std::size_t>(sx) + i] = x_bits[i];
        std::vector<std::uint16_t> w_expected(static_cast<std::size_t>(sw) + wcount + 1, 0x5a5aU);
        for (std::size_t i = 0; i < wcount; ++i) w_expected[static_cast<std::size_t>(sw) + i] = w_bits[i];
        const std::vector<std::uint16_t> out_expected(static_cast<std::size_t>(so) + count + 1, 0xffffU);
        DeviceBuffer x_buf   = to_device(x_expected);
        DeviceBuffer w_buf   = to_device(w_expected);
        DeviceBuffer out_buf = to_device(out_expected);
        Tensor x = shaped_bf16(static_cast<std::uint16_t*>(x_buf.p) + sx, ne);
        Tensor w(static_cast<std::uint16_t*>(w_buf.p) + sw, DType::BF16, {ne[0]});
        Tensor out = shaped_bf16(static_cast<std::uint16_t*>(out_buf.p) + so, ne);
        ops::rmsnorm(x, w, kEps, unit_offset, out, device.stream);
        cuda_synchronize(device.stream);
        int fails = 0;
        fails += verify_exact((label + " input preserved").c_str(),
                              from_device<std::uint16_t>(x_buf, x_expected.size()), x_expected);
        fails += verify_exact((label + " weight preserved").c_str(),
                              from_device<std::uint16_t>(w_buf, w_expected.size()), w_expected);
        const auto got = from_device<std::uint16_t>(out_buf, out_expected.size());
        fails += verify_exact((label + " output prefix").c_str(),
                              std::vector<std::uint16_t>(got.begin(), got.begin() + so),
                              std::vector<std::uint16_t>(static_cast<std::size_t>(so), 0xffffU));
        fails += verify_exact((label + " output suffix").c_str(),
                              std::vector<std::uint16_t>(got.begin() + so + count, got.end()),
                              std::vector<std::uint16_t>(1, 0xffffU));
        words.assign(got.begin() + so, got.begin() + so + count);
        return fails;
    };
    std::vector<std::uint16_t> reference;
    int failures = run_one(0, 0, 0, reference);
    const int shifts[4][3] = {{1, 1, 1}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (const auto& shift : shifts) {
        std::vector<std::uint16_t> got;
        const std::string tag = label + " shift" + std::to_string(shift[0]) +
                                std::to_string(shift[1]) + std::to_string(shift[2]);
        failures += run_one(shift[0], shift[1], shift[2], got);
        failures += verify_exact((tag + " vs stock generic").c_str(), got, reference);
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(rmsnorm) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_case("rmsnorm offset [5120,1]", {5120, 1}, true, 1101U);
    failures += run_case("rmsnorm offset [5120,128]", {5120, 128}, true, 1102U);
    failures += run_case("rmsnorm offset [5120,1024]", {5120, 1024}, true, 1107U);
    failures += run_case("rmsnorm offset [2048,7]", {2048, 7}, true, 1103U);
    failures += run_case("rmsnorm offset [256,24,7]", {256, 24, 7}, true, 1104U);
    failures += run_case("rmsnorm offset [256,2,1]", {256, 2}, true, 1105U);
    failures += run_case("rmsnorm offset [256,4,48]", {256, 4, 48}, true, 1106U);
    failures += run_case("rmsnorm plain [2048,1]", {2048, 1}, false, 1201U);
    failures += run_case("rmsnorm plain [2048,128]", {2048, 128}, false, 1202U);
    failures += run_case("rmsnorm plain [128,32,7]", {128, 32, 7}, false, 1203U);
    failures += run_case("rmsnorm plain [128,8,128]", {128, 8, 128}, false, 1204U);
    failures += run_case("rmsnorm offset unaligned [128,32]", {128, 32}, true, 1301U, 4.0F, true);
    failures += run_case("rmsnorm plain unaligned [128,8]", {128, 8}, false, 1302U, 4.0F, true);
    failures += run_case("rmsnorm plain near-zero [128,32]", {128, 32}, false, 1303U, 1.0e-5F);
    for (int t = 1; t <= 128; ++t) {
        const bool graph = t == 1 || t == 2 || t == 7 || t == 8 || t == 15 || t == 16 || t == 31 ||
                           t == 32 || t == 63 || t == 64 || t == 65 || t == 96 || t == 127 ||
                           t == 128;
        for (bool offset : {false, true}) {
            const auto label =
                "rmsnorm hidden5120 T=" + std::to_string(t) + (offset ? " offset" : " plain");
            failures += run_case(label.c_str(), {5120, 1, t}, offset, 1400U + t, 4.f, false, graph);
        }
        for (int heads : {4, 24}) {
            const auto label =
                "rmsnorm QK256 H=" + std::to_string(heads) + " T=" + std::to_string(t);
            failures +=
                run_case(label.c_str(), {256, heads, t}, true, 1600U + t, 4.f, false, graph);
        }
    }
    for (int t : {129, 256, 1024, 2048})
        for (bool offset : {false, true})
            failures += run_case("rmsnorm hidden prefill", {5120, 1, t}, offset, 1700U + t, 4.f,
                                 false, true);
    for (int t : {129, 256, 1024, 2048})
        for (int heads : {4, 24})
            failures +=
                run_case("rmsnorm QK prefill", {256, heads, t}, true, 1750U + t, 4.f, false, true);
    // Gemma 4 hidden (5376): the aligned route keeps the generic kernel's summation order.
    for (int t : {1, 2, 5, 6, 17, 2048})
        for (bool offset : {false, true}) {
            const auto label =
                "rmsnorm hidden5376 T=" + std::to_string(t) + (offset ? " offset" : " plain");
            failures +=
                run_case(label.c_str(), {5376, 1, t}, offset, 2100U + t, 4.f, false, t <= 6);
        }
    failures += run_case("rmsnorm hidden5376 unaligned", {5376, 1, 3}, false, 2110U, 4.f, true);
    for (int t : {1, 7, 407})
        for (bool offset : {false, true})
            for (float scale : {1.e-3f, 4.f, 300.f})
                failures += run_generic_order_case(t, offset, 2200U + t, scale);
    // Gemma 4 26B narrow hidden (d=2816, rows <= 8): the aligned route must match the stock
    // generic kernel reached through a one-word misalignment, bit for bit.
    const auto run_2816 = [&](const char* label, std::vector<std::int32_t> ne, int xpat,
                              int wpat, bool unit_offset = false) {
        const std::size_t count = ne_count(ne);
        const auto x_bits =
            bf16_pattern(xpat, count, 3100U + static_cast<std::uint32_t>(ne.size()));
        const auto w_bits =
            bf16_pattern(wpat, static_cast<std::size_t>(ne[0]), 3200U + static_cast<std::uint32_t>(xpat));
        failures += run_2816_order_alignment(label, ne, x_bits, w_bits, unit_offset);
    };
    run_2816("rmsnorm d2816 plain [2816,1] random", {2816, 1}, 0, 0);
    run_2816("rmsnorm d2816 plain [2816,1,3] random", {2816, 1, 3}, 0, 0);
    run_2816("rmsnorm d2816 plain [2816,1,8] random", {2816, 1, 8}, 0, 0);
    run_2816("rmsnorm d2816 plain [2816,1,1] width1", {2816, 1, 1}, 0, 0);
    run_2816("rmsnorm d2816 plain [2816,1,3,1] width3", {2816, 1, 3, 1}, 0, 0);
    run_2816("rmsnorm d2816 plain [2816,1,8,1] width8", {2816, 1, 8, 1}, 0, 0);
    run_2816("rmsnorm d2816 plain [2816,8] rows8", {2816, 8}, 0, 0);
    run_2816("rmsnorm d2816 zero", {2816, 1, 3}, 1, 1);
    run_2816("rmsnorm d2816 subnormal", {2816, 1, 3}, 5, 5);
    run_2816("rmsnorm d2816 maxfinite", {2816, 1, 3}, 2, 2);
    run_2816("rmsnorm d2816 naninf", {2816, 1, 3}, 3, 3);
    run_2816("rmsnorm d2816 naninf rows1", {2816, 1}, 3, 3);
    run_2816("rmsnorm d2816 extreme gain rows8", {2816, 1, 8}, 0, 4);
    run_2816("rmsnorm d2816 naninf extreme gain", {2816, 1, 3}, 3, 4);
    run_2816("rmsnorm d2816 width8 extreme gain", {2816, 1, 8, 1}, 0, 4);
    run_2816("rmsnorm d2816 fallback [2816,1,9]", {2816, 1, 9}, 0, 0);
    run_2816("rmsnorm d2816 fallback [2816,1,16]", {2816, 1, 16}, 0, 0);
    run_2816("rmsnorm d2816 fallback [2816,1,64]", {2816, 1, 64}, 0, 0);
    run_2816("rmsnorm d2816 fallback [2816,2,5]", {2816, 2, 5}, 0, 0);
    run_2816("rmsnorm d2816 offset [2816,1,3]", {2816, 1, 3}, 0, 0, true);
    failures += run_case("rmsnorm plain d2816 rows8 graph", {2816, 1, 8}, false, 3101U, 4.f,
                         false, true);
    failures += run_case("rmsnorm plain d2816 width8 graph", {2816, 1, 8}, false, 3102U, 4.f,
                         false, true, 8);
    failures += run_case("rmsnorm plain d2816 unaligned graph", {2816, 1, 3}, false, 3103U, 4.f,
                         true, true);
    failures += run_case("rmsnorm plain d2816 fallback graph", {2816, 1, 16}, false, 3104U, 4.f,
                         false, true);
    failures += run_case("rmsnorm offset d2816 graph", {2816, 1, 3}, true, 3105U, 4.f, false,
                         true);
    for (int width : {2, 3, 8, 9, 15, 16})
        for (int batch : {1, 8}) {
            for (bool offset : {false, true})
                failures += run_case("rmsnorm hidden W/B", {5120, 1, width * batch}, offset,
                                     1800U + width, 4.f, false, true, width);
            for (int heads : {4, 24})
                failures += run_case("rmsnorm QK W/B", {256, heads, width * batch}, true,
                                     1900U + width, 4.f, false, true, width);
        }
    for (float scale : {0.0f, 1.e-5f, 4096.f})
        for (bool offset : {false, true}) {
            failures += run_case("rmsnorm hidden scale/unaligned", {5120, 1, 17}, offset, 2001U,
                                 scale, true, true);
            failures += run_case("rmsnorm QK scale/unaligned", {256, 4, 17}, offset, 2002U, scale,
                                 true, true);
        }
    // Rows wider than every fast route take the preloaded route (8192 < d <= 16384): the Qwen4
    // MTP hidden_norm (d = 10240, offset) at its decode widths, then that route's edges and the
    // generic kernel just past it.
    for (int t = 1; t <= 5; ++t) {
        const auto label = "rmsnorm hidden_norm d10240 T=" + std::to_string(t);
        failures += run_case(label.c_str(), {10240, 1, t}, true, 2100U + t, 4.f, false, t == 1 || t == 4);
    }
    failures += run_case("rmsnorm plain d8200 unaligned", {8200, 3}, false, 2110U, 4.f, true);
    failures += run_case("rmsnorm offset d16384", {16384, 2}, true, 2111U);
    failures += run_case("rmsnorm plain d16392 generic", {16392, 2}, false, 2112U);
    std::cout << (failures ? "FAIL" : "OK") << " rmsnorm\n";
    return failures ? 1 : 0;
}
