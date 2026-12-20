// The gate-function axis of offloaded_sparse_moe: canonical GeGLU (the Gemma 4 checkpoint's
// gelu_pytorch_tanh) beside the unchanged SwiGLU, and one existing expert route under both.
// Host-only: needs no GPU.
//
// Oracles:
//   - GELU_tanh and SiLU against binary64 libm over every BF16 gate value and representative up values,
//     at 1 BF16 ulp of the correctly rounded product (the subnormal range by one subnormal step);
//   - SwiGLU's published BF16 bits and the published A4/A16 expert golden hashes, bit for bit;
//   - the vector/ISA paths against the scalar canonical functions, bit for bit;
//   - the exact W4A16 CPU route's outputs under both gates against an FP64 expert oracle whose only
//     BF16 boundaries are y_gate, y_up and h (the route's own).

#include "ops/op_family.h"
#include "ops/common/canonical_math.h"
#include "ops/offloaded_sparse_moe/cpu/w4a16_expert.h"
#include "ops/offloaded_moe_fixtures.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace canon    = infernix::ops::canon;
namespace moe      = infernix::ops::offloaded_moe;
namespace fixtures = infernix::test::offloaded_moe;
using fixtures::Expert;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

// The FP64 tanh-GELU the checkpoint specifies (gelu_pytorch_tanh). 0.5 (1 + tanh a) is evaluated as
// sigmoid(2a): the literal 1 + tanh cancels in binary64 from a < -18 (the difference falls below 1's
// ulp), so it is not an FP64 oracle there; the two forms are mathematically identical.
double gelu_tanh_ref(double g) {
    const double a = 0.7978845608028654 * (g + 0.044715 * g * g * g);
    return g / (1.0 + std::exp(-2.0 * a));
}

double silu_ref(double g) { return g / (1.0 + std::exp(-g)); }

// Whether a BF16 result is within `ulps` BF16 ulps of the correctly rounded `ref`. The reference is
// rounded to binary32 (correctly) and then to BF16; a reference beyond the largest finite BF16 may
// legitimately round to +-inf. A zero reference admits the subnormal steps below it.
bool within_bf16_ulps(std::uint16_t got_h, double ref, double ulps) {
    if (std::isnan(ref)) { return (got_h & 0x7F80U) == 0x7F80U && (got_h & 0x7FU) != 0; }
    const double got = canon::bf16_to_f32(got_h);
    if (std::fabs(ref) > std::numeric_limits<float>::max()) {
        return std::isinf(got) && std::signbit(got) == std::signbit(ref);
    }
    const std::uint16_t center = canon::f32_to_bf16_rn(static_cast<float>(ref));
    if ((center & 0x7F80U) == 0x7F80U) { // the reference rounds past BF16's largest finite value
        return got_h == center || (std::fabs(ref) >= 3.3895313892515355e38 && std::isinf(got) &&
                                   std::signbit(got) == std::signbit(ref));
    }
    const double c = canon::bf16_to_f32(center);
    const double ulp = c == 0.0 ? std::ldexp(1.0, -133) : std::ldexp(1.0, std::ilogb(c) - 7);
    return std::fabs(got - c) <= ulps * ulp;
}

// ---------------------------------------------------------------------------- canonical functions

void test_canonical_oracles() {
    const std::uint16_t ups[] = {0x3F80 /* 1 */, 0xBF80 /* -1 */, 0x0000 /* 0 */, 0x3F00 /* 0.5 */, 0x4000 /* 2 */};
    double worst_gelu = 0, worst_silu = 0;
    int gelu_bad = 0, silu_bad = 0, swiglu_diff = 0, nan_bad = 0;
    for (std::uint32_t u = 0; u < 65536; ++u) {
        const auto gate = static_cast<std::uint16_t>(u);
        const double g  = canon::bf16_to_f32(gate);
        for (std::uint16_t up : ups) {
            const double ub = canon::bf16_to_f32(up);
            const std::uint16_t gs = canon::gate_mul_bf16<canon::GateFunction::kSwiglu>(gate, up);
            const std::uint16_t gg = canon::gate_mul_bf16<canon::GateFunction::kGegluTanh>(gate, up);
            if (gs != canon::swiglu_bf16(gate, up)) { ++swiglu_diff; }
            if (std::isnan(g) || std::isnan(ub)) {
                if ((gate & 0x7F80U) == 0x7F80U && (gate & 0x7FU) != 0) {
                    if (gg != 0x7FC0U || gs != 0x7FC0U) { ++nan_bad; }
                }
                continue;
            }
            const double sref = silu_ref(g) * ub;
            const double gref = gelu_tanh_ref(g) * ub;
            if (!within_bf16_ulps(gs, sref, 1.0)) { ++silu_bad; }
            if (!within_bf16_ulps(gg, gref, 1.0)) {
                if (gelu_bad < 8) {
                    std::fprintf(stderr, "GELU diff gate %04x (%g) up %04x (%g): got %04x (%g) ref %g\n", gate, g, up,
                                 ub, gg, canon::bf16_to_f32(gg), gref);
                }
                ++gelu_bad;
            }
            const double sp = std::fabs(sref), gp = std::fabs(gref);
            if (std::isfinite(sref) && sp >= std::ldexp(1.0, -126) && sp <= 1.0e38) {
                const double ulp = std::ldexp(1.0, std::ilogb(sp) - 7);
                worst_silu       = std::max(worst_silu, std::fabs(canon::bf16_to_f32(gs) - sref) / ulp);
            }
            if (std::isfinite(gref) && gp >= std::ldexp(1.0, -126) && gp <= 1.0e38) {
                const double ulp = std::ldexp(1.0, std::ilogb(gp) - 7);
                worst_gelu       = std::max(worst_gelu, std::fabs(canon::bf16_to_f32(gg) - gref) / ulp);
            }
        }
    }
    std::printf("gate oracle: SiLU %.3f BF16 ulp, GELU_tanh %.3f BF16 ulp over every BF16 gate\n", worst_silu,
                worst_gelu);
    check(swiglu_diff == 0, "gate_mul_bf16<kSwiglu> is swiglu_bf16 bit for bit");
    check(silu_bad == 0, "SwiGLU within 1 BF16 ulp of the FP64 reference");
    check(gelu_bad == 0, "GeGLU within 1 BF16 ulp of the FP64 gelu_pytorch_tanh reference");
    check(nan_bad == 0, "a NaN gate gives the canonical NaN under both gates");
}

void test_edge_values() {
    // Large positive: GELU_tanh(g) = g to BF16. Large negative: the product is zero (or -0).
    for (std::uint16_t g : {std::uint16_t{0x4120} /* 10 */, std::uint16_t{0x4220} /* 40 */}) {
        const std::uint16_t h = canon::geglu_bf16(g, 0x3F80);
        check((h & 0x7FFFU) == (g & 0x7FFFU), "large positive GeGLU is the gate itself");
    }
    // -10 is still a tiny negative value (GELU_tanh(-10) = -1.4e-37); -40 underflows to -0.
    const std::uint16_t small = canon::geglu_bf16(0xC120, 0x3F80);
    check((small & 0x8000U) != 0 && std::fabs(canon::bf16_to_f32(small)) <= std::ldexp(1.0F, -100),
          "GeGLU(-10) is a tiny negative value");
    check((canon::geglu_bf16(0xC220, 0x3F80) & 0x7FFFU) == 0, "large negative GeGLU is zero");
    check(canon::geglu_bf16(0x0000, 0x3F80) == 0x0000, "GeGLU(0) is 0");
    check(canon::geglu_bf16(0x8000, 0x3F80) == 0x8000 || canon::geglu_bf16(0x8000, 0x3F80) == 0x0000,
          "GeGLU(-0) is a zero");
    // Denormal range: the gate and the product are both representable subnormals.
    const std::uint16_t tiny = canon::f32_to_bf16_rn(std::ldexp(1.0F, -133));
    check(tiny == 0x0001, "the smallest BF16 subnormal");
    check(canon::geglu_bf16(0x0001, 0x3F80) == 0x0000, "half of the smallest subnormal rounds to zero");
    check(canon::geglu_bf16(0x0080 /* 2^-126 */, 0x3F80) == 0x0040, "half of the smallest normal is exact");
    check(canon::geglu_bf16(0x7F80, 0x3F80) == 0x7F80, "GeGLU(+inf) is +inf");
    check(canon::geglu_bf16(0x7FC1, 0x3F80) == 0x7FC0, "a NaN gate gives the canonical NaN");
}

// ---------------------------------------------------------------------------- route composition

std::vector<std::uint16_t> run_a16(moe::CpuIsa isa, const moe::ExpertShape& shape, const Expert& e,
                                   const std::vector<std::uint16_t>& x, int ncols, canon::GateFunction gate) {
    const auto h = static_cast<std::size_t>(shape.hidden);
    std::vector<std::uint16_t> y(static_cast<std::size_t>(ncols) * h);
    const std::uint16_t* xp[moe::kMaxColumns];
    std::uint16_t* yp[moe::kMaxColumns];
    for (int c = 0; c < ncols; ++c) {
        xp[c] = &x[static_cast<std::size_t>(c) * h];
        yp[c] = &y[static_cast<std::size_t>(c) * h];
    }
    // The CPU route now takes its gate as a compile-time parameter; this is the same switch a future
    // loader/bank would make once, per expert, not per element.
    switch (gate) {
    case canon::GateFunction::kSwiglu:
        moe::expert_forward_a16<canon::GateFunction::kSwiglu>(isa, shape, e.record.data(), e.scales, ncols, xp, yp);
        break;
    case canon::GateFunction::kGegluTanh:
        moe::expert_forward_a16<canon::GateFunction::kGegluTanh>(isa, shape, e.record.data(), e.scales, ncols, xp, yp);
        break;
    }
    return y;
}

// Weight (doubled code times scaled block scale) of row `row` at k in a matrix of `blocks` blocks.
std::int64_t weight_int(const std::uint8_t* matrix, int blocks, int row, int k) {
    const int rg = row / 16, r = row % 16, b = k / 16, kk = k % 16;
    const std::uint8_t* unit = matrix + (static_cast<std::size_t>(rg) * blocks + b) * moe::kUnitBytes;
    const std::uint8_t byte  = unit[32 * (kk / 4) + 4 * (r % 8) + kk % 4];
    const unsigned code      = r < 8 ? (byte & 15U) : (byte >> 4);
    return static_cast<std::int64_t>(canon::e2m1_x2(code)) * canon::e4m3_scaled(unit[128 + r]);
}

// The exact W4A16 CPU route against FP64 with the route's own BF16 boundaries: y_gate, y_up and h are
// rounded to BF16 once; the gate function is evaluated in FP64; the down sum is FP64; y is one BF16
// rounding.
void test_route_fp64(const moe::ExpertShape& shape) {
    std::mt19937 rng(31);
    const int hidden = shape.hidden, intermediate = shape.intermediate;
    for (canon::GateFunction gate : {canon::GateFunction::kSwiglu, canon::GateFunction::kGegluTanh}) {
        for (int trial = 0; trial < 2; ++trial) {
            const Expert e = fixtures::random_a16_expert(rng, shape);
            const auto x   = trial == 0 ? fixtures::random_activations(rng, 1, hidden)
                                        : fixtures::wide_range_activations(rng, 1, hidden);
            const auto y   = run_a16(moe::CpuIsa::kScalar, shape, e, x, 1, gate);
            const std::uint8_t* gu = e.record.data();
            const std::uint8_t* dn = e.record.data() + shape.gate_up_bytes();
            std::vector<std::uint16_t> hq(static_cast<std::size_t>(intermediate));
            for (int i = 0; i < intermediate; ++i) {
                double g = 0, u = 0;
                for (int k = 0; k < hidden; ++k) {
                    const double xv = canon::bf16_to_f32(x[static_cast<std::size_t>(k)]);
                    g += static_cast<double>(weight_int(gu, shape.gate_up_blocks(), 2 * i, k)) * xv;
                    u += static_cast<double>(weight_int(gu, shape.gate_up_blocks(), 2 * i + 1, k)) * xv;
                }
                g *= std::ldexp(1.0, -10) * e.scales.alpha_gate;
                u *= std::ldexp(1.0, -10) * e.scales.alpha_up;
                const float gb = canon::bf16_to_f32(canon::f32_to_bf16_rn(static_cast<float>(g)));
                const float ub = canon::bf16_to_f32(canon::f32_to_bf16_rn(static_cast<float>(u)));
                const double act = gate == canon::GateFunction::kSwiglu ? silu_ref(gb) : gelu_tanh_ref(gb);
                hq[static_cast<std::size_t>(i)] = canon::f32_to_bf16_rn(static_cast<float>(act * ub));
            }
            int bad = 0;
            for (int row = 0; row < hidden; ++row) {
                double acc = 0, mag = 0;
                for (int k = 0; k < intermediate; ++k) {
                    const double t = static_cast<double>(weight_int(dn, shape.down_blocks(), row, k)) *
                                     canon::bf16_to_f32(hq[static_cast<std::size_t>(k)]);
                    acc += t;
                    mag += std::fabs(t);
                }
                const double scale = std::ldexp(1.0, -10) * e.scales.alpha_down;
                const double ref   = acc * scale;
                const double got   = canon::bf16_to_f32(y[static_cast<std::size_t>(row)]);
                const double tol   = std::ldexp(std::fabs(ref), -7) + mag * scale * std::ldexp(1.0, -7) + 1e-30;
                if (std::fabs(got - ref) > tol) { ++bad; }
            }
            std::printf("route FP64 %s H %d trial %d: %d of %d outputs outside tolerance\n",
                        gate == canon::GateFunction::kSwiglu ? "SwiGLU" : "GeGLU", hidden, trial, bad, hidden);
            check(bad == 0, "the W4A16 route's output is within BF16 rounding of the FP64 oracle");
        }
    }
}

void test_route_isa_equality(const moe::ExpertShape& shape) {
    std::mt19937 rng(32);
    const Expert e = fixtures::random_a16_expert(rng, shape);
    for (int ncols : {1, 3, 8}) {
        const auto x = fixtures::random_activations(rng, ncols, shape.hidden);
        for (canon::GateFunction gate : {canon::GateFunction::kSwiglu, canon::GateFunction::kGegluTanh}) {
            const auto ref = run_a16(moe::CpuIsa::kScalar, shape, e, x, ncols, gate);
            for (moe::CpuIsa isa : {moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
                if (!moe::cpu_isa_supported(isa)) { continue; }
                check(run_a16(isa, shape, e, x, ncols, gate) == ref, "every CPU ISA gives the route's bits");
            }
        }
    }
}

void test_vector_gate() {
    std::mt19937 rng(33);
    std::vector<std::uint16_t> g(65536), u(65536), h(65536), ref(65536);
    for (std::size_t i = 0; i < g.size(); ++i) {
        g[i] = static_cast<std::uint16_t>(rng());
        u[i] = static_cast<std::uint16_t>(rng());
    }
    for (moe::CpuIsa isa : {moe::CpuIsa::kScalar, moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni,
                            moe::CpuIsa::kAvx512Vnni}) {
        if (!moe::cpu_isa_supported(isa)) { continue; }
        moe::gate_mul_bf16_n<canon::GateFunction::kSwiglu>(isa, g.data(), u.data(), 65536, h.data());
        for (std::size_t i = 0; i < g.size(); ++i) {
            ref[i] = canon::gate_mul_bf16<canon::GateFunction::kSwiglu>(g[i], u[i]);
        }
        check(h == ref, "vector SwiGLU equals the canonical scalar function");
        moe::gate_mul_bf16_n<canon::GateFunction::kGegluTanh>(isa, g.data(), u.data(), 65536, h.data());
        for (std::size_t i = 0; i < g.size(); ++i) {
            ref[i] = canon::gate_mul_bf16<canon::GateFunction::kGegluTanh>(g[i], u[i]);
        }
        check(h == ref, "vector GeGLU equals the canonical scalar function");
    }
    // A tail shorter than the vector step, on the vector ISAs.
    const int n = 65531;
    for (moe::CpuIsa isa : {moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
        if (!moe::cpu_isa_supported(isa)) { continue; }
        moe::gate_mul_bf16_n<canon::GateFunction::kGegluTanh>(isa, g.data(), u.data(), n, h.data());
        check(std::equal(h.begin(), h.begin() + n, ref.begin()), "GeGLU vector tail");
    }
}

void test_geometry_and_admission() {
    static_assert(moe::FlashNextExperts::kGate == canon::GateFunction::kSwiglu);
    static_assert(moe::Qwen3_5_122BExperts::kGate == canon::GateFunction::kSwiglu);
    using GemmaLike = moe::ExpertGeometry<64, 64, canon::GateFunction::kGegluTanh>;
    static_assert(GemmaLike::kGate == canon::GateFunction::kGegluTanh);
    check(moe::gate_admitted(moe::kFlashNextShape, canon::GateFunction::kSwiglu), "SwiGLU is admitted");
    check(!moe::gate_admitted(moe::kFlashNextShape, canon::GateFunction::kGegluTanh), "GeGLU is not admitted");
    check(!moe::gate_admitted(moe::kQwen3_5_122BShape, canon::GateFunction::kGegluTanh),
          "GeGLU is not admitted at any registered geometry");
    moe::with_expert_geometry_as<canon::GateFunction::kGegluTanh>(moe::kFlashNextShape, [&]<class G>() {
        check(G::kGate == canon::GateFunction::kGegluTanh && G::kHidden == moe::kHidden,
              "with_expert_geometry_as instantiates the same geometry at the chosen gate");
    });
}

void test_goldens() {
    for (moe::CpuIsa isa : {moe::CpuIsa::kScalar, moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni,
                            moe::CpuIsa::kAvx512Vnni}) {
        if (!moe::cpu_isa_supported(isa)) { continue; }
        for (int ncols : {1, 4}) {
            const auto g = fixtures::golden_a16_case(ncols);
            const auto y = run_a16(isa, moe::kFlashNextShape, g.expert, g.x, ncols, canon::GateFunction::kSwiglu);
            const std::uint64_t h = fixtures::output_hash(y);
            const std::uint64_t want = ncols == 1 ? fixtures::kGoldenA16_1 : fixtures::kGoldenA16_4;
            if (h != want) { std::fprintf(stderr, "golden A16 %s N %d: %016llx\n", moe::cpu_isa_name(isa), ncols,
                                          static_cast<unsigned long long>(h)); }
            check(h == want, "the published A16 golden hash under SwiGLU is unchanged");
        }
    }
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_gate_cpu) {
    test_canonical_oracles();
    test_edge_values();
    test_vector_gate();
    test_geometry_and_admission();
    for (const moe::ExpertShape& shape : {moe::kFlashNextShape, moe::kQwen3_5_122BShape}) {
        test_route_fp64(shape);
        test_route_isa_equality(shape);
    }
    test_goldens();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all offloaded_moe gate-axis CPU checks passed\n");
    return 0;
}
