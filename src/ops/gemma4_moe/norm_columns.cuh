#pragma once

// Device RMSNorm kernels for one Gemma 4 26B-A4B MoE block column.
//
// The arithmetic is pinned: one thread folds the sum of squares over ascending h in binary32 with
// `canon::fma_rn`, then every element is `bf16_rn(mul_rn(mul_rn(x, inv), gain))`. The staged kernel
// changes only where thread 0 reads x from (shared memory instead of global); it does not reorder a
// single fold, multiply or rounding. The stock kernel is kept here for the byte-exact test harness.

#include "ops/common/canonical_math.h"
#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::gemma4_moe::norm {

inline constexpr int kBlockThreads = 256;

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

// Stock route: one CTA per column; thread 0 folds the sum of squares from global memory while the
// other threads wait, then every thread writes its output elements.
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
        const float denominator = __fsqrt_rn(canon::add_rn(mean, eps));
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

// Staged route: the CTA copies x into shared memory, then thread 0 performs the same ascending
// fold over the staged values. The output phase reads the staged values instead of global memory.
// Dynamic shared memory must hold `hidden * sizeof(Value)` bytes.
template <class Value>
__global__ __launch_bounds__(kBlockThreads) void rmsnorm_columns_staged_kernel(
    const Value* __restrict__ x, const std::uint16_t* __restrict__ gain, float eps,
    std::uint16_t* __restrict__ out, std::int32_t hidden) {
    const int column = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const Value* source = x + static_cast<std::size_t>(column) * hidden;
    std::uint16_t* destination = out + static_cast<std::size_t>(column) * hidden;
    extern __shared__ __align__(16) unsigned char staged_raw[];
    Value* staged = reinterpret_cast<Value*>(staged_raw);

    for (std::int32_t h = tid; h < hidden; h += kBlockThreads) {
        staged[h] = source[h];
    }
    __syncthreads();

    __shared__ float inverse;
    if (tid == 0) {
        float sum_squares = 0.0F;
        for (std::int32_t h = 0; h < hidden; ++h) {
            const float value = element_value<Value>(staged[h]);
            sum_squares = canon::fma_rn(value, value, sum_squares);
        }
        const float mean = canon::div_rn(sum_squares, static_cast<float>(hidden));
        const float denominator = __fsqrt_rn(canon::add_rn(mean, eps));
        inverse = canon::div_rn(1.0F, denominator);
    }
    __syncthreads();

    const float inv = inverse;
    for (std::int32_t h = tid; h < hidden; h += kBlockThreads) {
        const float value = canon::mul_rn(element_value<Value>(staged[h]), inv);
        destination[h] = canon::f32_to_bf16_rn(
            canon::mul_rn(value, canon::bf16_to_f32(gain[h])));
    }
}

} // namespace infernix::ops::gemma4_moe::norm
