#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q5/q5_shapes.h"
#include "infernix/ops/linear.h"
#include <array>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Q5Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
    ShapeEntry{1024, 5120, select_q5_n1024_k5120},   ShapeEntry{6144, 5120, select_q5_n6144_k5120},
    ShapeEntry{7168, 5120, select_q5_n7168_k5120},   ShapeEntry{5120, 6144, select_q5_n5120_k6144},
    ShapeEntry{5120, 17408, select_q5_n5120_k17408}, ShapeEntry{1152, 1152, select_q5_n1152_k1152},
    ShapeEntry{1152, 4304, select_q5_n1152_k4304},
    ShapeEntry{16384, 5376, select_q5_n16384_k5376}, ShapeEntry{18432, 5376, select_q5_n18432_k5376},
    ShapeEntry{43008, 5376, select_q5_n43008_k5376}, ShapeEntry{5376, 8192, select_q5_n5376_k8192},
    ShapeEntry{5376, 16384, select_q5_n5376_k16384}, ShapeEntry{5376, 21504, select_q5_n5376_k21504},
};
} // namespace

Q5Launch select_q5_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("q5 linear: T must be positive");
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    throw std::invalid_argument("q5 linear: unsupported shape");
}

Q5Launch select_q5_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy) || column_invariant(policy))
        throw std::invalid_argument("q5 linear: unsupported policy");
    return select_q5_a16_launch(n, k, t);
}

// The six Gemma 4 31B trunk projections. Only these register the column-invariant route.
bool q5_trunk_shape(std::int32_t n, std::int32_t k) noexcept {
    if (k == 5376) { return n == 16384 || n == 18432 || n == 43008; }
    return n == 5376 && (k == 8192 || k == 16384 || k == 21504);
}

void q5_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (column_invariant(policy)) {
        if (!q5_trunk_shape(weight.n, weight.k)) {
            throw std::invalid_argument("q5 linear: no column-invariant route for this problem");
        }
        // Widths 1..4 take the shipped trunk kernels (Q5A16DirectRows keeps the per-lane K map and
        // accumulation order of the one-column kernel, so they are bit-identical at every width).
        if (tokens <= 4) {
            select_q5_a16_launch(weight.n, weight.k, tokens)(x, weight, out, stream);
            return;
        }
        // 5..8 columns: the one-column route once per column. The 5..8-column sliced_r16_t8 kernel
        // reduces K with tensor cores and does not keep that order (measured 2026-12-09: one o_proj
        // value at 9.5e-7), so an eight-column verify pass must not take it.
        for (std::int32_t column = 0; column < tokens; ++column) {
            const Tensor input_column = x.slice(1, column, 1);
            Tensor output_column      = out.slice(1, column, 1);
            linear(input_column, weight, output_column, stream);
        }
        return;
    }
    select_q5_launch(weight.n, weight.k, tokens, policy)(x, weight, out, stream);
}
} // namespace infernix::ops::detail
