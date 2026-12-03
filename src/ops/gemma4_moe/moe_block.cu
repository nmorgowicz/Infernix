// Device router, norms, dense branch and block glue of one Gemma 4 26B-A4B MoE block
// (contract: docs/maintainer/gemma4-model.md; test support: addendum §9.14). The expert operator
// itself lives in rowsplit_a16_expert.cu. Everything here is canonical_math.h arithmetic so this
// route's bits equal the test-only CPU reference and are repeatable on every launch of this route.
// That is a pinned diagnostic boundary, not a claim that a differently-ordered production kernel
// is wrong: other reduction orders are covered by a declared envelope.
#include "ops/gemma4_moe/moe_block.h"

#include "core/device.h"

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
// Router: one CTA per REAL column (grid.x == columns; no fictitious columns at width one). The
// router's ascending binary32 fold is a contract, so the norm fold, every dot product and the
// softmax total are still folded by one thread in ascending order; the other threads stage
// memory, compute element-wise results that do not reduce, and evaluate block-wide predicates.
// Shared staging and 16-byte projection loads change data movement only: the element order and
// every canon::fma_rn/add_rn/mul_rn/div_rn/exp_c call are the stock sequence.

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

__global__ __launch_bounds__(kBlockThreads) void router_kernel(
    const std::uint16_t* __restrict__ residual, const std::uint16_t* __restrict__ projection,
    const std::uint16_t* __restrict__ scale, const std::uint16_t* __restrict__ per_expert_scale,
    float eps, float inverse_sqrt_hidden, std::int32_t hidden, std::int32_t experts,
    float* __restrict__ normalized, float* __restrict__ logits, std::uint32_t* __restrict__ ids,
    float* __restrict__ weights, std::int32_t* __restrict__ error) {
    const int column = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const std::uint16_t* r = residual + static_cast<std::size_t>(column) * hidden;
    float* q = normalized + static_cast<std::size_t>(column) * hidden;
    float* l = logits + static_cast<std::size_t>(column) * experts;
    std::uint32_t* selected = ids + static_cast<std::size_t>(column) * kRouterTopK;
    float* selected_weights = weights + static_cast<std::size_t>(column) * kRouterTopK;

    // Dynamic shared: staged BF16 residual, staged FP32 q, and one probability per expert. The
    // residual/q staging keeps the contract folds off the dependent global-load chain; the
    // probabilities memoise exp_c(l[e] - max).
    extern __shared__ __align__(16) unsigned char router_shared[];
    const std::size_t q_offset =
        (static_cast<std::size_t>(hidden) * sizeof(std::uint16_t) + 15) & ~std::size_t{15};
    std::uint16_t* staged = reinterpret_cast<std::uint16_t*>(router_shared);
    float* staged_q = reinterpret_cast<float*>(router_shared + q_offset);
    float* probabilities = staged_q + static_cast<std::size_t>(hidden);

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
        if (tid == 0) {
            error[column] = 1;
            for (std::int32_t s = 0; s < kRouterTopK; ++s) {
                selected[s] = 0;
                selected_weights[s] = 0.0F;
            }
        }
        for (std::int32_t h = tid; h < hidden; h += kBlockThreads) { q[h] = 0.0F; }
        for (std::int32_t e = tid; e < experts; e += kBlockThreads) { l[e] = 0.0F; }
        return;
    }
    if (tid == 0) {
        error[column] = 0;
        float sum_squares = 0.0F;
        for (std::int32_t h = 0; h < hidden; ++h) {
            const float value = canon::bf16_to_f32(staged[h]);
            sum_squares = canon::fma_rn(value, value, sum_squares);
        }
        const float mean = canon::div_rn(sum_squares, static_cast<float>(hidden));
        const float denominator = sqrt_rn(canon::add_rn(mean, eps));
        const float inverse = canon::div_rn(1.0F, denominator);
        if (!f32_finite(sum_squares) || !f32_finite(mean) || !f32_finite(denominator) ||
            !f32_finite(inverse) || !(inverse > 0.0F)) {
            // Finite inputs can overflow the binary32 sum of squares. Fail closed, as stock does.
            column_bad = 1;
            error[column] = 1;
            column_inverse = 0.0F;
            for (std::int32_t s = 0; s < kRouterTopK; ++s) {
                selected[s] = 0;
                selected_weights[s] = 0.0F;
            }
        } else {
            column_inverse = inverse;
            column_bad = 0;
        }
    }
    __syncthreads();
    if (column_bad != 0) {
        for (std::int32_t h = tid; h < hidden; h += kBlockThreads) { q[h] = 0.0F; }
        for (std::int32_t e = tid; e < experts; e += kBlockThreads) { l[e] = 0.0F; }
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
        q[h] = value;
    }
    __syncthreads();
    int q_bad = 0;
    for (std::int32_t h = tid; h < hidden; h += kBlockThreads) {
        if (!f32_finite(staged_q[h])) { q_bad = 1; }
    }
    if (__syncthreads_or(q_bad) != 0) {
        // Stock leaves q at its computed values on this path and zeroes only logits/ids/weights.
        if (tid == 0) {
            error[column] = 1;
            for (std::int32_t s = 0; s < kRouterTopK; ++s) {
                selected[s] = 0;
                selected_weights[s] = 0.0F;
            }
        }
        for (std::int32_t e = tid; e < experts; e += kBlockThreads) { l[e] = 0.0F; }
        return;
    }

    // Projection: one thread per expert, ascending h. 16-byte loads and a prefetch of the next 8
    // BF16 words change only how the same values arrive; the fold is the stock fma_rn chain.
    const bool vector_aligned =
        (reinterpret_cast<std::uintptr_t>(projection) % 16U == 0U) && (hidden % 8 == 0);
    for (std::int32_t e = tid; e < experts; e += kBlockThreads) {
        const std::uint16_t* row = projection + static_cast<std::size_t>(e) * hidden;
        float accumulator = 0.0F;
        if (vector_aligned) {
            std::int32_t h = 0;
            if (hidden >= 8) {
                uint4 current = __ldg(reinterpret_cast<const uint4*>(row));
                h = 8;
                for (; h + 8 <= hidden; h += 8) {
                    const uint4 next = __ldg(reinterpret_cast<const uint4*>(row + h));
                    accumulator = fold8_bf16(current, staged_q + (h - 8), accumulator);
                    current = next;
                }
                accumulator = fold8_bf16(current, staged_q + (h - 8), accumulator);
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
    __syncthreads();
    if (tid != 0) { return; }

    for (std::int32_t e = 0; e < experts; ++e) {
        if (!f32_finite(l[e])) {
            error[column] = 1;
            for (std::int32_t s = 0; s < kRouterTopK; ++s) {
                selected[s] = 0;
                selected_weights[s] = 0.0F;
            }
            return;
        }
    }

    float maximum = -INFINITY;
    for (std::int32_t e = 0; e < experts; ++e) {
        maximum = l[e] > maximum ? l[e] : maximum;
    }
    // Reference fold: term = exp_c(l[e] - max), accumulated in ascending e, then each term is
    // divided by that total. Memoising the term is the same expression evaluated once.
    float total = 0.0F;
    for (std::int32_t e = 0; e < experts; ++e) {
        const float term = canon::exp_c(canon::add_rn(l[e], -maximum));
        probabilities[e] = term;
        total = canon::add_rn(total, term);
    }
    if (!f32_finite(total) || !(total > 0.0F)) {
        error[column] = 1;
        for (std::int32_t s = 0; s < kRouterTopK; ++s) {
            selected[s] = 0;
            selected_weights[s] = 0.0F;
        }
        return;
    }
    for (std::int32_t e = 0; e < experts; ++e) {
        probabilities[e] = canon::div_rn(probabilities[e], total);
    }

    // Stable top-8 in slot-major order with the stock strict '>' rule (lower id wins an exact tie).
    std::uint32_t chosen[kRouterTopK];
    float chosen_probability[kRouterTopK];
    for (std::int32_t slot = 0; slot < kRouterTopK; ++slot) {
        std::int32_t best = -1;
        float best_probability = -INFINITY;
        for (std::int32_t e = 0; e < experts; ++e) {
            bool used = false;
            for (std::int32_t previous = 0; previous < slot; ++previous) {
                used = used || chosen[previous] == static_cast<std::uint32_t>(e);
            }
            if (used) { continue; }
            const float probability = probabilities[e];
            if (probability > best_probability) {
                best_probability = probability;
                best = e;
            }
        }
        if (best < 0) {
            error[column] = 1;
            for (std::int32_t s = 0; s < kRouterTopK; ++s) {
                selected[s] = 0;
                selected_weights[s] = 0.0F;
            }
            return;
        }
        chosen[slot] = static_cast<std::uint32_t>(best);
        chosen_probability[slot] = best_probability;
    }

    float selected_total = 0.0F;
    for (std::int32_t slot = 0; slot < kRouterTopK; ++slot) {
        selected_total = canon::add_rn(selected_total, chosen_probability[slot]);
    }
    if (!f32_finite(selected_total) || !(selected_total > 0.0F)) {
        error[column] = 1;
        for (std::int32_t s = 0; s < kRouterTopK; ++s) {
            selected[s] = 0;
            selected_weights[s] = 0.0F;
        }
        return;
    }
    for (std::int32_t slot = 0; slot < kRouterTopK; ++slot) {
        const float normalized_weight = canon::div_rn(chosen_probability[slot], selected_total);
        const float combined = canon::mul_rn(
            normalized_weight, canon::bf16_to_f32(per_expert_scale[chosen[slot]]));
        if (!f32_finite(combined)) {
            error[column] = 1;
            for (std::int32_t s = 0; s < kRouterTopK; ++s) {
                selected[s] = 0;
                selected_weights[s] = 0.0F;
            }
            return;
        }
        selected_weights[slot] = combined;
    }
    for (std::int32_t slot = 0; slot < kRouterTopK; ++slot) {
        selected[slot] = chosen[slot];
    }
}

// ---------------------------------------------------------------------------------------------
// Norms. One CTA per column; the sum of squares is the reference's ascending fma fold.

template <class Value>
__device__ __forceinline__ float element_value(Value value);
template <>
__device__ __forceinline__ float element_value<std::uint16_t>(std::uint16_t value) {
    return canon::bf16_to_f32(value);
}
template <>
__device__ __forceinline__ float element_value<float>(float value) {
    return value;
}

template <class Value>
__global__ __launch_bounds__(kBlockThreads) void rmsnorm_columns_kernel(
    const Value* __restrict__ x, const std::uint16_t* __restrict__ gain, float eps,
    std::uint16_t* __restrict__ out, std::int32_t hidden) {
    const int column = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const Value* source = x + static_cast<std::size_t>(column) * hidden;
    std::uint16_t* destination = out + static_cast<std::size_t>(column) * hidden;
    __shared__ float inverse;
    if (tid == 0) {
        float sum_squares = 0.0F;
        for (std::int32_t h = 0; h < hidden; ++h) {
            const float value = element_value<Value>(source[h]);
            sum_squares = canon::fma_rn(value, value, sum_squares);
        }
        const float mean = canon::div_rn(sum_squares, static_cast<float>(hidden));
        const float denominator = sqrt_rn(canon::add_rn(mean, eps));
        inverse = canon::div_rn(1.0F, denominator);
    }
    __syncthreads();
    const float inv = inverse;
    for (std::int32_t h = tid; h < hidden; h += kBlockThreads) {
        const float value = canon::mul_rn(element_value<Value>(source[h]), inv);
        destination[h] = canon::f32_to_bf16_rn(
            canon::mul_rn(value, canon::bf16_to_f32(gain[h])));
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
    const std::size_t shared_bytes = q_offset + residual_words * sizeof(float) +
                                     static_cast<std::size_t>(weights.experts) * sizeof(float);
    if (shared_bytes > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(router_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(shared_bytes)));
    }
    router_kernel<<<static_cast<unsigned>(columns), kBlockThreads, shared_bytes, stream>>>(
        residual, weights.projection, weights.scale, weights.per_expert_scale, eps,
        inverse_sqrt_hidden, weights.hidden, weights.experts, scratch.normalized, scratch.logits,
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
    rmsnorm_columns_kernel<std::uint16_t>
        <<<static_cast<unsigned>(columns), kBlockThreads, 0, stream>>>(x, gain, eps, out, hidden);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_f32_launch(const float* x, const std::uint16_t* gain, float eps, std::uint16_t* out,
                        std::int32_t hidden, std::int32_t columns, cudaStream_t stream) {
    if (x == nullptr || gain == nullptr || out == nullptr) {
        reject("rmsnorm_f32 received a null device pointer");
    }
    if (hidden <= 0 || columns <= 0) { reject("rmsnorm_f32 has an empty dimension"); }
    if (!(eps > 0.0F) || !std::isfinite(eps)) { reject("rmsnorm_f32 eps is not positive finite"); }
    rmsnorm_columns_kernel<float>
        <<<static_cast<unsigned>(columns), kBlockThreads, 0, stream>>>(x, gain, eps, out, hidden);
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
