#include "infernix/ops/geglu.h"
#include "ops/common/canonical_math.h"
#include "ops/linear/fp8/fp8_a8_plan.h"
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

constexpr PointwiseCriterion kCriterion{2.0e-6, 4.05e-3};

double gelu_tanh(double z) {
    constexpr double c = 0.79788456080286535587989211986876;
    return 0.5 * z * (1.0 + std::tanh(c * (z + 0.044715 * z * z * z)));
}

int run_case(const char* label, std::int32_t rows, std::int32_t columns, std::uint32_t seed) {
    const std::size_t count = static_cast<std::size_t>(rows) * columns;
    std::vector<float> gate(count), up(count);
    fill_uniform(gate, seed, -6.0f, 6.0f);
    fill_uniform(up, seed + 1, -6.0f, 6.0f);
    round_to_bf16(gate);
    round_to_bf16(up);
    std::vector<double> expected(count);
    for (std::size_t i = 0; i < count; ++i) { expected[i] = gelu_tanh(gate[i]) * up[i]; }

    std::vector<std::uint16_t> gate_bits(count), up_bits(count);
    for (std::size_t i = 0; i < count; ++i) {
        gate_bits[i] = f32_to_bf16(gate[i]);
        up_bits[i]   = f32_to_bf16(up[i]);
    }
    GuardedDeviceBuffer device_gate(count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_up(count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_out(count * sizeof(std::uint16_t));
    device_gate.copy_from_host(gate_bits.data(), device_gate.bytes());
    device_up.copy_from_host(up_bits.data(), device_up.bytes());
    Tensor gate_tensor(device_gate.data(), DType::BF16, {rows, columns});
    Tensor up_tensor(device_up.data(), DType::BF16, {rows, columns});
    Tensor out_tensor(device_out.data(), DType::BF16, {rows, columns});
    ops::geglu(gate_tensor, up_tensor, out_tensor, nullptr);
    cuda_synchronize();
    int failures = verify_pointwise(label, from_device_bf16(device_out.data(), count), expected,
                                    kCriterion);
    failures += device_gate.verify_guards("geglu gate");
    failures += device_up.verify_guards("geglu up");
    failures += device_out.verify_guards("geglu out");
    return failures;
}

int run_strided_gate_up_case(const char* label, std::int32_t rows, std::int32_t columns,
                             std::uint32_t seed, bool canonical = false) {
    const std::size_t count = static_cast<std::size_t>(rows) * columns;
    std::vector<float> gate(count), up(count);
    fill_uniform(gate, seed, -6.0f, 6.0f);
    fill_uniform(up, seed + 1, -6.0f, 6.0f);
    round_to_bf16(gate);
    round_to_bf16(up);

    std::vector<float> gate_up(2 * count);
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t source = static_cast<std::size_t>(column) * rows;
        const std::size_t target = static_cast<std::size_t>(column) * 2 * rows;
        std::copy_n(gate.data() + source, rows, gate_up.data() + target);
        std::copy_n(up.data() + source, rows, gate_up.data() + target + rows);
    }

    std::vector<double> expected(count);
    for (std::size_t i = 0; i < count; ++i) { expected[i] = gelu_tanh(gate[i]) * up[i]; }

    std::vector<std::uint16_t> gate_up_bits(gate_up.size());
    for (std::size_t i = 0; i < gate_up.size(); ++i) { gate_up_bits[i] = f32_to_bf16(gate_up[i]); }
    GuardedDeviceBuffer device_gate_up(gate_up_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_out(count * sizeof(std::uint16_t));
    device_gate_up.copy_from_host(gate_up_bits.data(), device_gate_up.bytes());

    Tensor gate_up_tensor(device_gate_up.data(), DType::BF16, {2 * rows, columns});
    Tensor gate_tensor = gate_up_tensor.slice(0, 0, rows);
    Tensor up_tensor   = gate_up_tensor.slice(0, rows, rows);
    Tensor out_tensor(device_out.data(), DType::BF16, {rows, columns});
    ops::geglu(gate_tensor, up_tensor, out_tensor, nullptr, nullptr, nullptr,
               canonical ? ops::GegluVariant::kCanonical : ops::GegluVariant::kTanh);
    cuda_synchronize();

    int failures = 0;
    if (canonical) {
        std::vector<std::uint16_t> expected_bits(count);
        for (std::int32_t column = 0; column < columns; ++column) {
            for (std::int32_t row = 0; row < rows; ++row) {
                const std::size_t source = static_cast<std::size_t>(column) * 2 * rows + row;
                expected_bits[static_cast<std::size_t>(column) * rows + row] =
                    infernix::ops::canon::geglu_bf16(gate_up_bits[source],
                                                     gate_up_bits[source + rows]);
            }
        }
        failures += verify_exact(label,
                                 from_device<std::uint16_t>(device_out.data(), count),
                                 expected_bits);
    } else {
        failures += verify_pointwise(label, from_device_bf16(device_out.data(), count),
                                     expected, kCriterion);
    }
    failures += verify_exact("geglu strided inputs unchanged",
                             from_device<std::uint16_t>(device_gate_up.data(), gate_up_bits.size()),
                             gate_up_bits);
    failures += device_gate_up.verify_guards("geglu strided inputs");
    failures += device_out.verify_guards("geglu strided out");
    return failures;
}

// The kCanonical evaluation form must equal canonical_math.h's geglu_bf16 bit for bit on both a
// contiguous and a strided call, and must actually differ from the kTanh default on this fixture
// (otherwise the selector would be untested).
int run_canonical_case(const char* label, std::int32_t rows, std::int32_t columns,
                       std::uint32_t seed) {
    const std::size_t count = static_cast<std::size_t>(rows) * columns;
    std::vector<float> gate(count), up(count);
    fill_uniform(gate, seed, -6.0f, 6.0f);
    fill_uniform(up, seed + 1, -6.0f, 6.0f);
    round_to_bf16(gate);
    round_to_bf16(up);
    std::vector<std::uint16_t> gate_bits(count), up_bits(count), expected(count);
    for (std::size_t i = 0; i < count; ++i) {
        gate_bits[i] = f32_to_bf16(gate[i]);
        up_bits[i] = f32_to_bf16(up[i]);
        expected[i] = infernix::ops::canon::geglu_bf16(gate_bits[i], up_bits[i]);
    }
    GuardedDeviceBuffer device_gate(count * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_up(count * sizeof(std::uint16_t));
    GuardedDeviceBuffer canonical(count * sizeof(std::uint16_t));
    GuardedDeviceBuffer default_form(count * sizeof(std::uint16_t));
    device_gate.copy_from_host(gate_bits.data(), device_gate.bytes());
    device_up.copy_from_host(up_bits.data(), device_up.bytes());
    Tensor gate_tensor(device_gate.data(), DType::BF16, {rows, columns});
    Tensor up_tensor(device_up.data(), DType::BF16, {rows, columns});
    Tensor canonical_tensor(canonical.data(), DType::BF16, {rows, columns});
    Tensor default_tensor(default_form.data(), DType::BF16, {rows, columns});
    ops::geglu(gate_tensor, up_tensor, canonical_tensor, nullptr, nullptr, nullptr,
               ops::GegluVariant::kCanonical);
    ops::geglu(gate_tensor, up_tensor, default_tensor, nullptr);
    cuda_synchronize();
    int failures = verify_exact(label, from_device<std::uint16_t>(canonical.data(), count),
                                expected);
    const auto canonical_bits = from_device<std::uint16_t>(canonical.data(), count);
    const auto default_bits = from_device<std::uint16_t>(default_form.data(), count);
    std::size_t differences = 0;
    for (std::size_t i = 0; i < count; ++i) {
        differences += canonical_bits[i] != default_bits[i] ? 1 : 0;
    }
    if (differences == 0) {
        std::cout << "FAIL " << label << ": kCanonical produced the kTanh bits\n";
        ++failures;
    }
    failures += device_gate.verify_guards("geglu canonical gate");
    failures += device_up.verify_guards("geglu canonical up");
    failures += canonical.verify_guards("geglu canonical out");
    return failures;
}

// The kHfTwoRound form is the pinned HF boundary: the ATen gelu_pytorch_tanh expression rounded
// to BF16, then the BF16 product. It must differ from kCanonical where the stable sigmoid act and
// the literal 1+tanh saturate/cancel differently, and it must reproduce the actual-HF bits at the
// deterministic fixtures. The independent actual-module check lives in
// tests/models/gemma4/test_gemma4_geglu_rounding.py.
int run_hf_two_round_case() {
    struct Fixture {
        std::uint16_t gate;
        std::uint16_t up;
        std::uint16_t expected;
    };
    // -2.375 * 1.5: the two-round product is exactly BF16-representable (0xbcfc) while the native
    // canonical one-round product is 0xbcfb, so the selector is observable and backend-stable
    // (the activation is far from a BF16 rounding boundary). -6.0 * 1.5: the literal 1+tanh
    // saturates to zero, so the HF two-round product is -0.0 (0x8000), while the stable canonical
    // act keeps 0xaf0b. The -4.625 actual-HF one-ulp case is exercised by the Python module test.
    const Fixture fixtures[] = {
        {infernix::ops::canon::f32_to_bf16_rn(-2.375f),
         infernix::ops::canon::f32_to_bf16_rn(1.5f), 0xbcfc},
        {infernix::ops::canon::f32_to_bf16_rn(-6.0f),
         infernix::ops::canon::f32_to_bf16_rn(1.5f), 0x8000},
    };
    constexpr std::int32_t kCount = 2;
    std::vector<std::uint16_t> gate_bits, up_bits, expected;
    for (const auto& fixture : fixtures) {
        gate_bits.push_back(fixture.gate);
        up_bits.push_back(fixture.up);
        expected.push_back(fixture.expected);
    }
    GuardedDeviceBuffer device_gate(kCount * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_up(kCount * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_out(kCount * sizeof(std::uint16_t));
    GuardedDeviceBuffer canonical_out(kCount * sizeof(std::uint16_t));
    device_gate.copy_from_host(gate_bits.data(), device_gate.bytes());
    device_up.copy_from_host(up_bits.data(), device_up.bytes());
    Tensor gate_tensor(device_gate.data(), DType::BF16, {kCount, 1});
    Tensor up_tensor(device_up.data(), DType::BF16, {kCount, 1});
    Tensor out_tensor(device_out.data(), DType::BF16, {kCount, 1});
    Tensor canonical_tensor(canonical_out.data(), DType::BF16, {kCount, 1});
    ops::geglu(gate_tensor, up_tensor, out_tensor, nullptr, nullptr, nullptr,
               ops::GegluVariant::kHfTwoRound);
    ops::geglu(gate_tensor, up_tensor, canonical_tensor, nullptr, nullptr, nullptr,
               ops::GegluVariant::kCanonical);
    cuda_synchronize();
    int failures = verify_exact("geglu HF two-round fixtures",
                                from_device<std::uint16_t>(device_out.data(), kCount), expected);
    const auto produced = from_device<std::uint16_t>(device_out.data(), kCount);
    const auto canonical = from_device<std::uint16_t>(canonical_out.data(), kCount);
    if (produced[1] == canonical[1]) {
        std::cout << "FAIL geglu HF two-round: the saturating fixture matched canonical\n";
        ++failures;
    }
    // The shared expert gate helper must agree with the op's element arithmetic bit for bit.
    for (std::int32_t i = 0; i < kCount; ++i) {
        const auto helper = infernix::ops::canon::gate_mul_bf16<
            infernix::ops::canon::GateFunction::kGegluTanhTwoRound>(gate_bits[i], up_bits[i]);
        if (helper != produced[i]) {
            std::cout << "FAIL geglu HF two-round: expert gate helper disagrees at " << i << "\n";
            ++failures;
        }
    }
    failures += device_gate.verify_guards("geglu hf gate");
    failures += device_up.verify_guards("geglu hf up");
    failures += device_out.verify_guards("geglu hf out");
    return failures;
}

} // namespace

int fp8_codes_match_quantize(std::int32_t rows, std::int32_t columns) {
    const std::size_t count = static_cast<std::size_t>(rows) * columns;
    const std::size_t wide  = static_cast<std::size_t>(rows) * 2 * columns;
    std::vector<float> gate(wide / 2), up(wide / 2);
    fill_uniform(gate, 7u, -4.0f, 4.0f);
    fill_uniform(up, 8u, -4.0f, 4.0f);
    round_to_bf16(gate);
    round_to_bf16(up);
    std::vector<std::uint16_t> bits(wide);
    for (std::size_t col = 0; col < static_cast<std::size_t>(columns); ++col) {
        for (std::int32_t row = 0; row < rows; ++row) {
            bits[col * rows * 2 + row]            = f32_to_bf16(gate[col * rows + row]);
            bits[col * rows * 2 + rows + row]     = f32_to_bf16(up[col * rows + row]);
        }
    }
    GuardedDeviceBuffer packed(bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer out_fused(count * sizeof(std::uint16_t));
    GuardedDeviceBuffer out_plain(count * sizeof(std::uint16_t));
    GuardedDeviceBuffer codes_fused(count);
    GuardedDeviceBuffer codes_ref(count);
    GuardedDeviceBuffer scales_fused(static_cast<std::size_t>(columns) * sizeof(float));
    GuardedDeviceBuffer scales_ref(static_cast<std::size_t>(columns) * sizeof(float));
    packed.copy_from_host(bits.data(), packed.bytes());
    Tensor wide_tensor(packed.data(), DType::BF16, {2 * rows, columns});
    Tensor gate_tensor = wide_tensor.slice(0, 0, rows);
    Tensor up_tensor   = wide_tensor.slice(0, rows, rows);
    Tensor fused(out_fused.data(), DType::BF16, {rows, columns});
    Tensor plain(out_plain.data(), DType::BF16, {rows, columns});
    ops::geglu(gate_tensor, up_tensor, fused, nullptr, static_cast<std::uint8_t*>(codes_fused.data()),
               static_cast<float*>(scales_fused.data()));
    ops::geglu(gate_tensor, up_tensor, plain, nullptr);
    Weight weight;
    weight.k = rows;
    infernix::ops::detail::Fp8A8Workspace scratch{
        static_cast<std::uint8_t*>(codes_ref.data()), static_cast<float*>(scales_ref.data()),
        nullptr};
    infernix::ops::detail::launch_fp8_a8_quantize(plain, weight, scratch, nullptr);
    cuda_synchronize();
    const auto fused_bf16 = from_device<std::uint16_t>(out_fused.data(), count);
    const auto plain_bf16 = from_device<std::uint16_t>(out_plain.data(), count);
    int failures          = fused_bf16 == plain_bf16 ? 0 : 1;
    if (failures != 0) { std::cout << "FAIL geglu fp8 changed the bf16 output\n"; }
    const auto a = from_device<std::uint8_t>(codes_fused.data(), count);
    const auto b = from_device<std::uint8_t>(codes_ref.data(), count);
    if (a != b) {
        std::cout << "FAIL geglu fp8 codes differ from the quantize kernel\n";
        failures += 1;
    }
    const auto sa = from_device<float>(scales_fused.data(), static_cast<std::size_t>(columns));
    const auto sb = from_device<float>(scales_ref.data(), static_cast<std::size_t>(columns));
    if (sa != sb) {
        std::cout << "FAIL geglu fp8 scales differ from the quantize kernel\n";
        failures += 1;
    }
    return failures;
}

INFERNIX_OP_TEST(geglu) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = run_case("geglu [21504,8]", 21504, 8, 41u);
    failures += run_case("geglu odd", 1, 7, 42u);
    failures += run_strided_gate_up_case("geglu strided [21504,8]", 21504, 8, 43u);
    failures += run_strided_gate_up_case("geglu strided odd", 7, 3, 44u);
    failures += run_canonical_case("geglu canonical [2112,2]", 2112, 2, 45u);
    failures += run_canonical_case("geglu canonical [21504,8]", 21504, 8, 46u);
    failures += run_strided_gate_up_case("geglu canonical strided [2112,2]", 2112, 2, 47u, true);
    failures += run_hf_two_round_case();
    failures += fp8_codes_match_quantize(21504, 4);
    std::cout << (failures ? "FAIL" : "OK") << " geglu\n";
    return failures ? 1 : 0;
}
