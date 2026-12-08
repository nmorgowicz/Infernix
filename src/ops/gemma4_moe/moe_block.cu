// Device router, norms, dense branch and block glue of one Gemma 4 26B-A4B MoE block
// (contract: docs/maintainer/gemma4-model.md; test support: addendum §9.14). The expert operator
// itself lives in rowsplit_a16_expert.cu. Everything here is canonical_math.h arithmetic so this
// route's bits equal the test-only CPU reference and are repeatable on every launch of this route.
// That is a pinned diagnostic boundary, not a claim that a differently-ordered production kernel
// is wrong: other reduction orders are covered by a declared envelope.
#include "ops/gemma4_moe/moe_block.h"

#include "core/device.h"
#include "ops/gemma4_moe/norm_columns.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops::gemma4_moe {
namespace {

constexpr int kBlockThreads = 256;
constexpr int kDenseThreads = 256;

[[noreturn]] void reject(const std::string& detail) {
    throw std::invalid_argument("gemma4 moe block: " + detail);
}

__device__ __forceinline__ bool bf16_finite(std::uint16_t word) {
    return (word & 0x7F80U) != 0x7F80U;
}

__device__ __forceinline__ bool f32_finite(float value) {
    return (canon::f32_bits(value) & 0x7F800000U) != 0x7F800000U;
}

__device__ __forceinline__ float sqrt_rn(float value) {
    return __fsqrt_rn(value);
}

// ---------------------------------------------------------------------------------------------
// Router: one CTA per (REAL column, expert group) in the logits kernel and one warp per column in
// the selection kernel. The router's ascending binary32 fold is a contract, so the norm fold, every
// dot product, the softmax total and the top-8 order are still folded by one thread in ascending
// order; the other threads stage memory, compute element-wise results that do not reduce, and
// evaluate block-wide predicates. Shared staging, 16-byte projection loads with a four-vector
// prefetch pipeline and the expert-group split change data movement and which CTA folds which
// experts only: the element order and every canon::fma_rn/add_rn/mul_rn/div_rn/exp_c call are the
// stock sequence.

__device__ __forceinline__ float fold8_bf16(uint4 word, const float* q, float accumulator) {
    // uint4 is four little-endian uint32 words: x holds h and h+1, then y, z, w. Folding in this
    // order is the stock ascending-h order.
    accumulator = canon::fma_rn(canon::bf16_to_f32(static_cast<std::uint16_t>(word.x & 0xFFFFU)),
                                q[0], accumulator);
    accumulator = canon::fma_rn(canon::bf16_to_f32(static_cast<std::uint16_t>(word.x >> 16)),
                                q[1], accumulator);
    accumulator = canon::fma_rn(canon::bf16_to_f32(static_cast<std::uint16_t>(word.y & 0xFFFFU)),
                                q[2], accumulator);
    accumulator = canon::fma_rn(canon::bf16_to_f32(static_cast<std::uint16_t>(word.y >> 16)),
                                q[3], accumulator);
    accumulator = canon::fma_rn(canon::bf16_to_f32(static_cast<std::uint16_t>(word.z & 0xFFFFU)),
                                q[4], accumulator);
    accumulator = canon::fma_rn(canon::bf16_to_f32(static_cast<std::uint16_t>(word.z >> 16)),
                                q[5], accumulator);
    accumulator = canon::fma_rn(canon::bf16_to_f32(static_cast<std::uint16_t>(word.w & 0xFFFFU)),
                                q[6], accumulator);
    accumulator = canon::fma_rn(canon::bf16_to_f32(static_cast<std::uint16_t>(word.w >> 16)),
                                q[7], accumulator);
    return accumulator;
}

// The same ascending eight-word fold with the value as both factors (the sum-of-squares contract).
__device__ __forceinline__ float square_fold_bf16(std::uint16_t word, float accumulator) {
    const float value = canon::bf16_to_f32(word);
    return canon::fma_rn(value, value, accumulator);
}

__device__ __forceinline__ float fold8_square_bf16(uint4 word, float accumulator) {
    accumulator = square_fold_bf16(static_cast<std::uint16_t>(word.x & 0xFFFFU), accumulator);
    accumulator = square_fold_bf16(static_cast<std::uint16_t>(word.x >> 16), accumulator);
    accumulator = square_fold_bf16(static_cast<std::uint16_t>(word.y & 0xFFFFU), accumulator);
    accumulator = square_fold_bf16(static_cast<std::uint16_t>(word.y >> 16), accumulator);
    accumulator = square_fold_bf16(static_cast<std::uint16_t>(word.z & 0xFFFFU), accumulator);
    accumulator = square_fold_bf16(static_cast<std::uint16_t>(word.z >> 16), accumulator);
    accumulator = square_fold_bf16(static_cast<std::uint16_t>(word.w & 0xFFFFU), accumulator);
    accumulator = square_fold_bf16(static_cast<std::uint16_t>(word.w >> 16), accumulator);
    return accumulator;
}

// One CTA per (real column, expert group). The group splits the column's expert dot products over
// several CTAs, which the profile asked for: at width one the single CTA fetched the whole 721 KiB
// projection on one SM (DRAM 1 %, SM active 0.6 % of the kernel, 153 us per layer, 37 % of decode).
// Every fold stays the stock one-thread ascending sequence; the group only picks which experts this
// CTA folds, and each per-column predicate is evaluated identically in every group of the column.
constexpr int kRouterGroupExperts = 16;
constexpr int kRouterSelectThreads = 32;

__global__ __launch_bounds__(kBlockThreads) void router_kernel(
    const std::uint16_t* __restrict__ residual, const std::uint16_t* __restrict__ projection,
    const std::uint16_t* __restrict__ scale, const std::uint16_t* __restrict__ per_expert_scale,
    float eps, float inverse_sqrt_hidden, std::int32_t hidden, std::int32_t experts,
    float* __restrict__ normalized, float* __restrict__ logits, std::int32_t* __restrict__ error) {
    const int column = static_cast<int>(blockIdx.x);
    const int group  = static_cast<int>(blockIdx.y);
    const int tid    = static_cast<int>(threadIdx.x);
    // A single-CTA launch covers every expert (wide calls and banks narrower than one group); a
    // grouped launch covers exactly this group's experts.
    const int span = static_cast<int>(gridDim.y) > 1 ? kRouterGroupExperts : experts;
    const int first_expert = group * span;
    if (first_expert >= experts) { return; }
    const int last_expert = first_expert + span < experts ? first_expert + span : experts;
    const std::uint16_t* r = residual + static_cast<std::size_t>(column) * hidden;
    float* q = normalized + static_cast<std::size_t>(column) * hidden;
    float* l = logits + static_cast<std::size_t>(column) * experts;

    // Dynamic shared: staged BF16 residual and staged FP32 q. The staging keeps the contract folds
    // off the dependent global-load chain.
    extern __shared__ __align__(16) unsigned char router_shared[];
    const std::size_t q_offset =
        (static_cast<std::size_t>(hidden) * sizeof(std::uint16_t) + 15) & ~std::size_t{15};
    std::uint16_t* staged = reinterpret_cast<std::uint16_t*>(router_shared);
    float* staged_q = reinterpret_cast<float*>(router_shared + q_offset);

    __shared__ int column_bad;
    __shared__ float column_inverse;

    int local_bad = (!(eps > 0.0F) || !f32_finite(eps)) ? 1 : 0;
    for (std::int32_t h = tid; h < hidden; h += kBlockThreads) {
        const std::uint16_t word = r[h];
        staged[h] = word;
        if (!bf16_finite(word)) { local_bad = 1; }
    }
    for (std::int32_t h = tid; h < hidden; h += kBlockThreads) {
        if (!bf16_finite(scale[h])) { local_bad = 1; }
    }
    for (std::int32_t e = tid; e < experts; e += kBlockThreads) {
        if (!bf16_finite(per_expert_scale[e])) { local_bad = 1; }
    }
    // A predicate OR is not an arithmetic fold: the initial-bad path is the stock fail-closed path.
    if (__syncthreads_or(local_bad) != 0) {
        // Column-uniform: every group of this column sees the same residual, scale and per-expert
        // scale, so group 0 owns the flag and the id/weight zeroing belongs to router_select_kernel,
        // which reads this flag before it selects.
        if (tid == 0 && group == 0) { error[column] = 1; }
        if (group == 0) {
            for (std::int32_t h = tid; h < hidden; h += kBlockThreads) { q[h] = 0.0F; }
        }
        for (std::int32_t e = first_expert + tid; e < last_expert; e += kBlockThreads) { l[e] = 0.0F; }
        return;
    }
    if (tid == 0) {
        // The ascending chain is the contract, so one thread keeps it; the eight-wide register
        // prefetch only removes the dependent shared-load latency in front of each fma_rn.
        float sum_squares = 0.0F;
        if (hidden % 8 == 0 && hidden >= 8) {
            const uint4* vectors = reinterpret_cast<const uint4*>(staged);
            const std::int32_t count = hidden / 8;
            for (std::int32_t v = 0; v < count; ++v) {
                sum_squares = fold8_square_bf16(vectors[v], sum_squares);
            }
        } else {
            for (std::int32_t h = 0; h < hidden; ++h) {
                sum_squares = square_fold_bf16(staged[h], sum_squares);
            }
        }
        const float mean = canon::div_rn(sum_squares, static_cast<float>(hidden));
        const float denominator = sqrt_rn(canon::add_rn(mean, eps));
        const float inverse = canon::div_rn(1.0F, denominator);
        if (!f32_finite(sum_squares) || !f32_finite(mean) || !f32_finite(denominator) ||
            !f32_finite(inverse) || !(inverse > 0.0F)) {
            // Finite inputs can overflow the binary32 sum of squares. Fail closed, as stock does.
            column_bad = 1;
            if (group == 0) { error[column] = 1; }
            column_inverse = 0.0F;
        } else {
            column_inverse = inverse;
            column_bad = 0;
        }
    }
    __syncthreads();
    if (column_bad != 0) {
        if (group == 0) {
            for (std::int32_t h = tid; h < hidden; h += kBlockThreads) { q[h] = 0.0F; }
        }
        for (std::int32_t e = first_expert + tid; e < last_expert; e += kBlockThreads) { l[e] = 0.0F; }
        return;
    }

    const float inverse = column_inverse;
    for (std::int32_t h = tid; h < hidden; h += kBlockThreads) {
        // The pinned HF router rounds the no-scale norm output to BF16, then each of the two
        // multiplies (scale, H^-1/2) back to BF16. Same values and same rounding as stock.
        const float normalized_value = canon::bf16_to_f32(
            canon::f32_to_bf16_rn(canon::mul_rn(canon::bf16_to_f32(staged[h]), inverse)));
        const float scaled = canon::bf16_to_f32(
            canon::f32_to_bf16_rn(canon::mul_rn(normalized_value, canon::bf16_to_f32(scale[h]))));
        const float value = canon::bf16_to_f32(
            canon::f32_to_bf16_rn(canon::mul_rn(scaled, inverse_sqrt_hidden)));
        staged_q[h] = value;
        if (group == 0) { q[h] = value; }
    }
    __syncthreads();
    int q_bad = 0;
    for (std::int32_t h = tid; h < hidden; h += kBlockThreads) {
        if (!f32_finite(staged_q[h])) { q_bad = 1; }
    }
    if (__syncthreads_or(q_bad) != 0) {
        // Stock leaves q at its computed values on this path and zeroes only logits/ids/weights.
        if (tid == 0 && group == 0) { error[column] = 1; }
        for (std::int32_t e = first_expert + tid; e < last_expert; e += kBlockThreads) { l[e] = 0.0F; }
        return;
    }

    // Projection: one thread per expert, ascending h. 16-byte loads with a four-vector prefetch
    // pipeline change only how the same values arrive; the fold is the stock fma_rn chain.
    const bool vector_aligned =
        (reinterpret_cast<std::uintptr_t>(projection) % 16U == 0U) && (hidden % 8 == 0);
    for (std::int32_t e = first_expert + tid; e < last_expert; e += kBlockThreads) {
        const std::uint16_t* row = projection + static_cast<std::size_t>(e) * hidden;
        float accumulator = 0.0F;
        if (vector_aligned) {
            const uint4* vectors = reinterpret_cast<const uint4*>(row);
            const std::int32_t count = hidden / 8;
            std::int32_t h = 0;
            std::int32_t v = 0;
            if (count >= 8) {
                uint4 buf0 = __ldg(vectors + 0);
                uint4 buf1 = __ldg(vectors + 1);
                uint4 buf2 = __ldg(vectors + 2);
                uint4 buf3 = __ldg(vectors + 3);
                for (; v + 8 <= count; v += 4) {
                    const uint4 a = buf0;
                    const uint4 b = buf1;
                    const uint4 c = buf2;
                    const uint4 d = buf3;
                    buf0 = __ldg(vectors + v + 4);
                    buf1 = __ldg(vectors + v + 5);
                    buf2 = __ldg(vectors + v + 6);
                    buf3 = __ldg(vectors + v + 7);
                    accumulator = fold8_bf16(a, staged_q + (v + 0) * 8, accumulator);
                    accumulator = fold8_bf16(b, staged_q + (v + 1) * 8, accumulator);
                    accumulator = fold8_bf16(c, staged_q + (v + 2) * 8, accumulator);
                    accumulator = fold8_bf16(d, staged_q + (v + 3) * 8, accumulator);
                }
                if (v < count) {
                    accumulator = fold8_bf16(buf0, staged_q + (v + 0) * 8, accumulator);
                    accumulator = fold8_bf16(buf1, staged_q + (v + 1) * 8, accumulator);
                    accumulator = fold8_bf16(buf2, staged_q + (v + 2) * 8, accumulator);
                    accumulator = fold8_bf16(buf3, staged_q + (v + 3) * 8, accumulator);
                    v += 4;
                }
                h = v * 8;
            }
            for (; h < hidden; ++h) {
                accumulator = canon::fma_rn(canon::bf16_to_f32(row[h]), staged_q[h], accumulator);
            }
        } else {
            for (std::int32_t h = 0; h < hidden; ++h) {
                accumulator = canon::fma_rn(canon::bf16_to_f32(row[h]), staged_q[h], accumulator);
            }
        }
        // The pinned HF projection is a BF16 nn.Linear: its output tensor is BF16.
        l[e] = canon::bf16_to_f32(canon::f32_to_bf16_rn(accumulator));
    }
    if (tid == 0 && group == 0) { error[column] = 0; }
    return;
}
// ---------------------------------------------------------------------------------------------
// Router selection: one warp per column, run after the logits kernel. The 128 dependent projection
// folds of a column are what the expert groups spread over CTAs; the selection tail is a fixed
// 128-expert fold that no longer has to share a CTA with them. The maximum, the softmax total, the
// top-8 order and every weight fold are the stock one-thread ascending sequences; only the
// element-wise term evaluation and the per-term division are spread over the warp, which cannot
// change a single bit because those expressions do not reduce.
__device__ __forceinline__ void router_zero_selection(std::uint32_t* selected,
                                                      float* selected_weights) {
    for (std::int32_t s = 0; s < kRouterTopK; ++s) {
        selected[s] = 0;
        selected_weights[s] = 0.0F;
    }
}

__global__ __launch_bounds__(kRouterSelectThreads) void router_select_kernel(
    const std::uint16_t* __restrict__ per_expert_scale, std::int32_t experts,
    const float* __restrict__ logits, std::uint32_t* __restrict__ ids,
    float* __restrict__ weights, std::int32_t* __restrict__ error) {
    const int column = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const float* l = logits + static_cast<std::size_t>(column) * experts;
    std::uint32_t* selected = ids + static_cast<std::size_t>(column) * kRouterTopK;
    float* selected_weights = weights + static_cast<std::size_t>(column) * kRouterTopK;

    extern __shared__ __align__(16) unsigned char select_shared[];
    float* probabilities = reinterpret_cast<float*>(select_shared);
    __shared__ float column_maximum;
    __shared__ float column_total;

    // Any fail-closed verdict the logits kernel reached is already stored; honour it here so the
    // id/weight outputs stay zero exactly as the fused router left them.
    if (error[column] != 0) {
        if (tid == 0) { router_zero_selection(selected, selected_weights); }
        return;
    }
    int local_bad = 0;
    for (std::int32_t e = tid; e < experts; e += kRouterSelectThreads) {
        if (!f32_finite(l[e])) { local_bad = 1; }
    }
    if (__syncthreads_or(local_bad) != 0) {
        if (tid == 0) {
            error[column] = 1;
            router_zero_selection(selected, selected_weights);
        }
        return;
    }
    if (tid == 0) {
        float maximum = -INFINITY;
        for (std::int32_t e = 0; e < experts; ++e) {
            maximum = l[e] > maximum ? l[e] : maximum;
        }
        column_maximum = maximum;
    }
    __syncthreads();
    const float maximum = column_maximum;
    // Reference fold: term = exp_c(l[e] - max), accumulated in ascending e, then each term is
    // divided by that total. Memoising the term is the same expression evaluated once.
    for (std::int32_t e = tid; e < experts; e += kRouterSelectThreads) {
        probabilities[e] = canon::exp_c(canon::add_rn(l[e], -maximum));
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
        for (std::int32_t e = 0; e < experts; ++e) {
            total = canon::add_rn(total, probabilities[e]);
        }
        column_total = total;
    }
    __syncthreads();
    const float total = column_total;
    if (!f32_finite(total) || !(total > 0.0F)) {
        if (tid == 0) {
            error[column] = 1;
            router_zero_selection(selected, selected_weights);
        }
        return;
    }
    for (std::int32_t e = tid; e < experts; e += kRouterSelectThreads) {
        probabilities[e] = canon::div_rn(probabilities[e], total);
    }
    __syncthreads();
    if (tid != 0) { return; }

    // Stable top-8 in slot-major order with the stock strict '>' rule (lower id wins an exact tie).
    // Retiring a chosen term to -INFINITY is the stock "already chosen" skip: every probability is
    // non-negative, so a retired slot can never win the strict '>' again, and no candidate moves.
    std::uint32_t chosen[kRouterTopK];
    float chosen_probability[kRouterTopK];
    for (std::int32_t slot = 0; slot < kRouterTopK; ++slot) {
        std::int32_t best = -1;
        float best_probability = -INFINITY;
        for (std::int32_t e = 0; e < experts; ++e) {
            const float probability = probabilities[e];
            if (probability > best_probability) {
                best_probability = probability;
                best = e;
            }
        }
        if (best < 0) {
            error[column] = 1;
            router_zero_selection(selected, selected_weights);
            return;
        }
        chosen[slot] = static_cast<std::uint32_t>(best);
        chosen_probability[slot] = best_probability;
        probabilities[best] = -INFINITY;
    }

    float selected_total = 0.0F;
    for (std::int32_t slot = 0; slot < kRouterTopK; ++slot) {
        selected_total = canon::add_rn(selected_total, chosen_probability[slot]);
    }
    if (!f32_finite(selected_total) || !(selected_total > 0.0F)) {
        error[column] = 1;
        router_zero_selection(selected, selected_weights);
        return;
    }
    for (std::int32_t slot = 0; slot < kRouterTopK; ++slot) {
        const float normalized_weight = canon::div_rn(chosen_probability[slot], selected_total);
        const float combined = canon::mul_rn(
            normalized_weight, canon::bf16_to_f32(per_expert_scale[chosen[slot]]));
        if (!f32_finite(combined)) {
            error[column] = 1;
            router_zero_selection(selected, selected_weights);
            return;
        }
        selected_weights[slot] = combined;
    }
    for (std::int32_t slot = 0; slot < kRouterTopK; ++slot) {
        selected[slot] = chosen[slot];
    }
}

// ---------------------------------------------------------------------------------------------
// Dense BF16 branch: one thread per output element, ascending K fma.

__global__ __launch_bounds__(kDenseThreads) void dense_kernel(
    const std::uint16_t* __restrict__ weights, const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ out, std::int32_t rows, std::int32_t k, std::int32_t columns) {
    const std::int64_t index =
        static_cast<std::int64_t>(blockIdx.x) * kDenseThreads + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(rows) * columns;
    if (index >= total) { return; }
    const std::int32_t row = static_cast<std::int32_t>(index % rows);
    const std::int32_t column = static_cast<std::int32_t>(index / rows);
    const std::uint16_t* w = weights + static_cast<std::size_t>(row) * k;
    const std::uint16_t* input = x + static_cast<std::size_t>(column) * k;
    float accumulator = 0.0F;
    for (std::int32_t j = 0; j < k; ++j) {
        accumulator = canon::fma_rn(canon::bf16_to_f32(w[j]), canon::bf16_to_f32(input[j]),
                                    accumulator);
    }
    out[static_cast<std::size_t>(column) * rows + row] = canon::f32_to_bf16_rn(accumulator);
}

template <GateFunction Gate>
__global__ __launch_bounds__(kDenseThreads) void geglu_canon_kernel(
    const std::uint16_t* __restrict__ gate, const std::uint16_t* __restrict__ up,
    std::uint16_t* __restrict__ out, std::int32_t count) {
    const std::int32_t index =
        static_cast<std::int32_t>(blockIdx.x) * kDenseThreads + static_cast<std::int32_t>(threadIdx.x);
    if (index >= count) { return; }
    out[index] = canon::gate_mul_bf16<Gate>(gate[index], up[index]);
}

__global__ __launch_bounds__(kDenseThreads) void mix_kernel(
    const std::uint16_t* __restrict__ h1, const std::uint16_t* __restrict__ h2,
    float* __restrict__ mixed, std::int32_t count) {
    const std::int32_t index =
        static_cast<std::int32_t>(blockIdx.x) * kDenseThreads + static_cast<std::int32_t>(threadIdx.x);
    if (index >= count) { return; }
    // HF adds the two BF16 branch norms as BF16 tensors before the final norm.
    mixed[index] = canon::bf16_to_f32(canon::f32_to_bf16_rn(
        canon::add_rn(canon::bf16_to_f32(h1[index]), canon::bf16_to_f32(h2[index]))));
}

__device__ __forceinline__ bool bf16_overflow(std::uint16_t word) {
    return (word & 0x7F80U) == 0x7F80U;
}

__global__ __launch_bounds__(kDenseThreads) void combine_bf16_kernel(
    const std::uint16_t* __restrict__ outputs, std::uint64_t stride,
    const float* __restrict__ weights, const std::uint32_t* __restrict__ ids,
    std::int32_t slots, std::int32_t* __restrict__ column_error,
    std::uint16_t* __restrict__ out, std::int32_t hidden) {
    const std::int64_t index =
        static_cast<std::int64_t>(blockIdx.x) * kDenseThreads + threadIdx.x;
    if (index >= hidden) { return; }
    const std::int32_t column = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t h = static_cast<std::int32_t>(index);
    std::uint16_t accumulator = 0; // +0 BF16
    std::uint32_t previous = 0;
    bool have_previous = false;
    bool bad = false;
    for (std::int32_t rank = 0; rank < slots && !bad; ++rank) {
        // HF's Gemma4TextExperts visits expert_hit in ascending expert-id order and index_add_s
        // each contribution into a BF16 accumulator, so the add order is by id, not router slot.
        std::int32_t best_slot = -1;
        std::uint32_t best_id = 0xFFFFFFFFU;
        for (std::int32_t slot = 0; slot < slots; ++slot) {
            const std::uint32_t id = __ldg(ids + column * slots + slot);
            if (have_previous && id <= previous) { continue; }
            if (id < best_id) {
                best_id = id;
                best_slot = slot;
            }
        }
        if (best_slot < 0) { bad = true; break; }
        const std::uint16_t value =
            __ldg(outputs + static_cast<std::uint64_t>(column * slots + best_slot) * stride + h);
        const float product =
            canon::mul_rn(__ldg(weights + column * slots + best_slot), canon::bf16_to_f32(value));
        if (!f32_finite(product)) { bad = true; break; }
        const std::uint16_t term = canon::f32_to_bf16_rn(product);
        if (bf16_overflow(term)) { bad = true; break; }
        const float sum = canon::add_rn(canon::bf16_to_f32(accumulator), canon::bf16_to_f32(term));
        if (!f32_finite(sum)) { bad = true; break; }
        accumulator = canon::f32_to_bf16_rn(sum);
        if (bf16_overflow(accumulator)) { bad = true; break; }
        previous = best_id;
        have_previous = true;
    }
    if (bad) {
        atomicExch(column_error + column, 1);
        out[static_cast<std::size_t>(column) * hidden + h] = 0x7FC0U;
        return;
    }
    out[static_cast<std::size_t>(column) * hidden + h] = accumulator;
}

__global__ __launch_bounds__(kDenseThreads) void final_scale_kernel(
    const std::uint16_t* __restrict__ residual, const std::uint16_t* __restrict__ final_norm,
    std::uint16_t layer_scalar, std::uint16_t* __restrict__ out, std::int32_t count) {
    const std::int32_t index =
        static_cast<std::int32_t>(blockIdx.x) * kDenseThreads + static_cast<std::int32_t>(threadIdx.x);
    if (index >= count) { return; }
    // HF rounds the residual + final-norm tensor add to BF16 before multiplying by the BF16
    // layer scalar; the multiply is a second BF16 tensor rounding.
    const std::uint16_t summed = canon::f32_to_bf16_rn(
        canon::add_rn(canon::bf16_to_f32(residual[index]),
                      canon::bf16_to_f32(final_norm[index])));
    out[index] = canon::f32_to_bf16_rn(
        canon::mul_rn(canon::bf16_to_f32(summed), canon::bf16_to_f32(layer_scalar)));
}

} // namespace

void router_launch(const RouterWeights& weights, const std::uint16_t* residual,
                   std::int32_t columns, float eps, const RouterScratch& scratch,
                   cudaStream_t stream) {
    if (residual == nullptr || weights.projection == nullptr || weights.scale == nullptr ||
        weights.per_expert_scale == nullptr || scratch.normalized == nullptr ||
        scratch.logits == nullptr || scratch.ids == nullptr || scratch.weights == nullptr ||
        scratch.error == nullptr) {
        reject("router received a null device pointer");
    }
    if (columns <= 0) { reject("router has no columns"); }
    if (weights.hidden <= 0 || weights.experts < kRouterTopK) {
        reject("router dimensions are empty or admit fewer than eight experts");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) { reject("router eps is not positive finite"); }
    const float inverse_sqrt_hidden =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(weights.hidden)));
    const std::size_t residual_words = static_cast<std::size_t>(weights.hidden);
    const std::size_t q_offset =
        (residual_words * sizeof(std::uint16_t) + 15) & ~std::size_t{15};
    const std::size_t shared_bytes = q_offset + residual_words * sizeof(float);
    if (shared_bytes > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(router_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(shared_bytes)));
    }
    // Narrow calls (decode, MTP draft/verify) get the expert groups: one CTA per 16 experts keeps
    // the 721 KiB projection off a single SM. Wide calls already fill the device one CTA per real
    // column, and there the groups would only replicate the staging read eight times.
    const int group_experts = kRouterGroupExperts;
    const bool split = weights.experts > group_experts && columns <= 8;
    const int groups = split ? (weights.experts + group_experts - 1) / group_experts : 1;
    const dim3 router_grid(static_cast<unsigned>(columns), static_cast<unsigned>(groups));
    router_kernel<<<router_grid, kBlockThreads, shared_bytes, stream>>>(
        residual, weights.projection, weights.scale, weights.per_expert_scale, eps,
        inverse_sqrt_hidden, weights.hidden, weights.experts, scratch.normalized, scratch.logits,
        scratch.error);
    CUDA_CHECK(cudaGetLastError());
    const std::size_t select_shared =
        static_cast<std::size_t>(weights.experts) * sizeof(float);
    router_select_kernel<<<static_cast<unsigned>(columns), kRouterSelectThreads, select_shared,
                           stream>>>(weights.per_expert_scale, weights.experts, scratch.logits,
                                     scratch.ids, scratch.weights, scratch.error);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_bf16_launch(const std::uint16_t* x, const std::uint16_t* gain, float eps,
                         std::uint16_t* out, std::int32_t hidden, std::int32_t columns,
                         cudaStream_t stream) {
    if (x == nullptr || gain == nullptr || out == nullptr) {
        reject("rmsnorm received a null device pointer");
    }
    if (hidden <= 0 || columns <= 0) { reject("rmsnorm has an empty dimension"); }
    if (!(eps > 0.0F) || !std::isfinite(eps)) { reject("rmsnorm eps is not positive finite"); }
    const std::size_t shared_bytes = static_cast<std::size_t>(hidden) * sizeof(std::uint16_t);
    if (shared_bytes <= 48 * 1024) {
        norm::rmsnorm_columns_staged_kernel<std::uint16_t>
            <<<static_cast<unsigned>(columns), norm::kBlockThreads, shared_bytes, stream>>>(
                x, gain, eps, out, hidden);
    } else {
        norm::rmsnorm_columns_kernel<std::uint16_t>
            <<<static_cast<unsigned>(columns), norm::kBlockThreads, 0, stream>>>(
                x, gain, eps, out, hidden);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_f32_launch(const float* x, const std::uint16_t* gain, float eps, std::uint16_t* out,
                        std::int32_t hidden, std::int32_t columns, cudaStream_t stream) {
    if (x == nullptr || gain == nullptr || out == nullptr) {
        reject("rmsnorm_f32 received a null device pointer");
    }
    if (hidden <= 0 || columns <= 0) { reject("rmsnorm_f32 has an empty dimension"); }
    if (!(eps > 0.0F) || !std::isfinite(eps)) { reject("rmsnorm_f32 eps is not positive finite"); }
    const std::size_t shared_bytes = static_cast<std::size_t>(hidden) * sizeof(float);
    if (shared_bytes <= 48 * 1024) {
        norm::rmsnorm_columns_staged_kernel<float>
            <<<static_cast<unsigned>(columns), norm::kBlockThreads, shared_bytes, stream>>>(
                x, gain, eps, out, hidden);
    } else {
        norm::rmsnorm_columns_kernel<float>
            <<<static_cast<unsigned>(columns), norm::kBlockThreads, 0, stream>>>(
                x, gain, eps, out, hidden);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dense_launch(const std::uint16_t* weights, const std::uint16_t* x, std::uint16_t* out,
                  std::int32_t rows, std::int32_t k, std::int32_t columns, cudaStream_t stream) {
    if (weights == nullptr || x == nullptr || out == nullptr) {
        reject("dense linear received a null device pointer");
    }
    if (rows <= 0 || k <= 0 || columns <= 0) { reject("dense linear has an empty dimension"); }
    const std::int64_t total = static_cast<std::int64_t>(rows) * columns;
    const unsigned blocks =
        static_cast<unsigned>((total + kDenseThreads - 1) / kDenseThreads);
    dense_kernel<<<blocks, kDenseThreads, 0, stream>>>(weights, x, out, rows, k, columns);
    CUDA_CHECK(cudaGetLastError());
}

void geglu_canon_launch(const std::uint16_t* gate, const std::uint16_t* up, std::uint16_t* out,
                        std::int32_t count, canon::GateFunction gate_function,
                        cudaStream_t stream) {
    if (gate == nullptr || up == nullptr || out == nullptr) {
        reject("geglu received a null device pointer");
    }
    if (count <= 0) { reject("geglu has an empty element count"); }
    const unsigned blocks = static_cast<unsigned>((count + kDenseThreads - 1) / kDenseThreads);
    switch (gate_function) {
    case canon::GateFunction::kGegluTanh:
        geglu_canon_kernel<canon::GateFunction::kGegluTanh><<<blocks, kDenseThreads, 0, stream>>>(
            gate, up, out, count);
        break;
    case canon::GateFunction::kGegluTanhTwoRound:
        geglu_canon_kernel<canon::GateFunction::kGegluTanhTwoRound>
            <<<blocks, kDenseThreads, 0, stream>>>(gate, up, out, count);
        break;
    default:
        reject("the dense block's gate function is not GeGLU");
    }
    CUDA_CHECK(cudaGetLastError());
}

void mix_launch(const std::uint16_t* h1, const std::uint16_t* h2, float* mixed,
                std::int32_t hidden, std::int32_t columns, cudaStream_t stream) {
    if (h1 == nullptr || h2 == nullptr || mixed == nullptr) {
        reject("mix received a null device pointer");
    }
    if (hidden <= 0 || columns <= 0) { reject("mix has an empty dimension"); }
    const std::int64_t total = static_cast<std::int64_t>(hidden) * columns;
    const unsigned blocks = static_cast<unsigned>((total + kDenseThreads - 1) / kDenseThreads);
    mix_kernel<<<blocks, kDenseThreads, 0, stream>>>(h1, h2, mixed,
                                                    static_cast<std::int32_t>(total));
    CUDA_CHECK(cudaGetLastError());
}

void combine_bf16_launch(const std::uint16_t* outputs, std::uint64_t stride,
                         const float* weights, const std::uint32_t* ids, std::int32_t slots,
                         std::int32_t columns, std::int32_t* column_error, std::uint16_t* out,
                         std::int32_t hidden, cudaStream_t stream) {
    if (outputs == nullptr || weights == nullptr || ids == nullptr || column_error == nullptr ||
        out == nullptr) {
        reject("combine_bf16 received a null device pointer");
    }
    if (slots <= 0 || columns <= 0 || hidden <= 0 || stride < static_cast<std::uint64_t>(hidden)) {
        reject("combine_bf16 received an empty or inconsistent shape");
    }
    const unsigned blocks = static_cast<unsigned>((hidden + kDenseThreads - 1) / kDenseThreads);
    combine_bf16_kernel<<<dim3(blocks, static_cast<unsigned>(columns)), kDenseThreads, 0, stream>>>(
        outputs, stride, weights, ids, slots, column_error, out, hidden);
    CUDA_CHECK(cudaGetLastError());
}

void final_scale_launch(const std::uint16_t* residual, const std::uint16_t* final_norm,
                        std::uint16_t layer_scalar, std::uint16_t* out, std::int32_t hidden,
                        std::int32_t columns, cudaStream_t stream) {
    if (residual == nullptr || final_norm == nullptr || out == nullptr) {
        reject("final scale received a null device pointer");
    }
    if (hidden <= 0 || columns <= 0) { reject("final scale has an empty dimension"); }
    if ((layer_scalar & 0x7F80U) == 0x7F80U) { reject("final scale scalar is not finite"); }
    const std::int64_t total = static_cast<std::int64_t>(hidden) * columns;
    const unsigned blocks = static_cast<unsigned>((total + kDenseThreads - 1) / kDenseThreads);
    final_scale_kernel<<<blocks, kDenseThreads, 0, stream>>>(
        residual, final_norm, layer_scalar, out, static_cast<std::int32_t>(total));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::gemma4_moe
