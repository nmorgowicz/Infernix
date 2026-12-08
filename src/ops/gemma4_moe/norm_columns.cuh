#pragma once

// Device RMSNorm kernels for one Gemma 4 26B-A4B MoE block column.
//
// The arithmetic is pinned: one thread folds the sum of squares over ascending h in binary32 with
// `canon::fma_rn`, then every element is `bf16_rn(mul_rn(mul_rn(x, inv), gain))`. The staged kernel
// changes only how the column is moved and which threads wait for the fold; it does not reorder a
// single fold, multiply or rounding. The stock kernel is kept here for the byte-exact test harness.
//
// The staged kernel's fold is a dependent binary32 fma chain, so it cannot be split across threads
// or CTAs without changing the rounding: the lever is latency, not work. On a narrow call (decode,
// MTP draft/verify: at most `kNarrowColumns` columns, so the device is idle) warp 0's lane 0 folds
// the sum of squares from global memory with an eight-word (128-byte) prefetch window while warps
// 1..7 stage the same column into shared memory for the output phase, so the stage no longer runs
// ahead of the fold on the critical path, and the output phase reads and writes 16 bytes at a time.
// Wide calls (prefill: one CTA per bucket column) keep the stock staged order, where the stage is
// cheap and the fold's own global read would only add traffic.

#include "ops/common/canonical_math.h"
#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::gemma4_moe::norm {

inline constexpr int kBlockThreads = 256;
// The stage is done by warps 1..7 while warp 0's lane 0 folds, so the two phases overlap.
inline constexpr int kFoldThreads  = 32;
inline constexpr int kStageThreads = kBlockThreads - kFoldThreads;
// Eight 16-byte words in flight covers the shared/L2 latency of one eight-element fma group.
inline constexpr int kFoldPrefetch = 8;
// Decode, MTP draft and verify launch one or two columns; prefill launches one CTA per bucket
// column. Only the narrow calls have an idle device to overlap the fold with, so only they take
// the overlapped fold (the router's expert groups split on the same width for the same reason).
inline constexpr int kNarrowColumns = 8;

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

// One 16-byte word: eight BF16 values or four FP32 values, both in ascending h inside the word.
template <class Value>
struct VectorWord;
template <>
struct VectorWord<std::uint16_t> {
    using type = uint4;
    static constexpr int kElements = 8;
};
template <>
struct VectorWord<float> {
    using type = uint4;
    static constexpr int kElements = 4;
};

// Ascending-h sum-of-squares fold over one 16-byte word. Element order and every `fma_rn` are the
// stock sequence: this only reads the same elements eight (or four) at a time.
template <class Value>
__device__ __forceinline__ float fold_word(uint4 word, float accumulator);

template <>
__device__ __forceinline__ float fold_word<std::uint16_t>(uint4 word, float accumulator) {
    const std::uint16_t packed[8] = {
        static_cast<std::uint16_t>(word.x & 0xFFFFU), static_cast<std::uint16_t>(word.x >> 16),
        static_cast<std::uint16_t>(word.y & 0xFFFFU), static_cast<std::uint16_t>(word.y >> 16),
        static_cast<std::uint16_t>(word.z & 0xFFFFU), static_cast<std::uint16_t>(word.z >> 16),
        static_cast<std::uint16_t>(word.w & 0xFFFFU), static_cast<std::uint16_t>(word.w >> 16)};
    INFERNIX_CANON_UNROLL
    for (int i = 0; i < 8; ++i) {
        const float value = canon::bf16_to_f32(packed[i]);
        accumulator = canon::fma_rn(value, value, accumulator);
    }
    return accumulator;
}

template <>
__device__ __forceinline__ float fold_word<float>(uint4 word, float accumulator) {
    const float values[4] = {canon::f32_from_bits(word.x), canon::f32_from_bits(word.y),
                             canon::f32_from_bits(word.z), canon::f32_from_bits(word.w)};
    INFERNIX_CANON_UNROLL
    for (int i = 0; i < 4; ++i) {
        accumulator = canon::fma_rn(values[i], values[i], accumulator);
    }
    return accumulator;
}

// One element's output, `bf16_rn(mul_rn(mul_rn(x, inv), gain))`, per element and in any order.
__device__ __forceinline__ std::uint16_t scale_element(float value, float gain, float inv) {
    return canon::f32_to_bf16_rn(canon::mul_rn(canon::mul_rn(value, inv), gain));
}

// The output phase over one 16-byte word: same per-element arithmetic, 16-byte reads and writes.
template <class Value>
__device__ __forceinline__ uint4 scale_word(uint4 staged, uint4 gain, float inv);

template <>
__device__ __forceinline__ uint4 scale_word<std::uint16_t>(uint4 staged, uint4 gain, float inv) {
    const std::uint16_t packed[8] = {
        static_cast<std::uint16_t>(staged.x & 0xFFFFU), static_cast<std::uint16_t>(staged.x >> 16),
        static_cast<std::uint16_t>(staged.y & 0xFFFFU), static_cast<std::uint16_t>(staged.y >> 16),
        static_cast<std::uint16_t>(staged.z & 0xFFFFU), static_cast<std::uint16_t>(staged.z >> 16),
        static_cast<std::uint16_t>(staged.w & 0xFFFFU), static_cast<std::uint16_t>(staged.w >> 16)};
    const std::uint16_t gain_packed[8] = {
        static_cast<std::uint16_t>(gain.x & 0xFFFFU), static_cast<std::uint16_t>(gain.x >> 16),
        static_cast<std::uint16_t>(gain.y & 0xFFFFU), static_cast<std::uint16_t>(gain.y >> 16),
        static_cast<std::uint16_t>(gain.z & 0xFFFFU), static_cast<std::uint16_t>(gain.z >> 16),
        static_cast<std::uint16_t>(gain.w & 0xFFFFU), static_cast<std::uint16_t>(gain.w >> 16)};
    std::uint16_t result[8];
    INFERNIX_CANON_UNROLL
    for (int i = 0; i < 8; ++i) {
        result[i] = scale_element(canon::bf16_to_f32(packed[i]),
                                  canon::bf16_to_f32(gain_packed[i]), inv);
    }
    uint4 word;
    word.x = static_cast<std::uint32_t>(result[0]) | (static_cast<std::uint32_t>(result[1]) << 16);
    word.y = static_cast<std::uint32_t>(result[2]) | (static_cast<std::uint32_t>(result[3]) << 16);
    word.z = static_cast<std::uint32_t>(result[4]) | (static_cast<std::uint32_t>(result[5]) << 16);
    word.w = static_cast<std::uint32_t>(result[6]) | (static_cast<std::uint32_t>(result[7]) << 16);
    return word;
}

// The FP32 route keeps the element-wise output phase: one 16-byte word of `gain` carries eight
// BF16 weights against four FP32 values, so a word-parallel stage would read the gain lanes out of
// step. Only the BF16 route (the decode path) vectorizes the store.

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

// Staged route. Narrow call: warps 1..7 copy x into shared memory while warp 0's lane 0 performs
// the same ascending fold over the same values, read from global memory with an eight-word
// prefetch window; the single `__syncthreads` then releases the output phase, which reads the
// staged values and writes its result 16 bytes at a time. Dynamic shared memory must hold
// `hidden * sizeof(Value)` bytes. A wide call, the FP32 route, a column that is not 16-byte aligned
// on every pointer, or a `hidden` that is not a whole number of words takes the stock staged order
// in every phase.
template <class Value>
__global__ __launch_bounds__(kBlockThreads) void rmsnorm_columns_staged_kernel(
    const Value* __restrict__ x, const std::uint16_t* __restrict__ gain, float eps,
    std::uint16_t* __restrict__ out, std::int32_t hidden) {
    using Word = typename VectorWord<Value>::type;
    constexpr int kElements = VectorWord<Value>::kElements;
    const int column = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const Value* source = x + static_cast<std::size_t>(column) * hidden;
    std::uint16_t* destination = out + static_cast<std::size_t>(column) * hidden;
    extern __shared__ __align__(16) unsigned char staged_raw[];
    Value* staged = reinterpret_cast<Value*>(staged_raw);

    const int vectors = hidden / kElements;
    // Uniform across the CTA: it reads only `hidden` and the four pointers, so both branches may
    // hold their own `__syncthreads`.
    const bool vectorized =
        (kElements == 8) && (hidden % kElements) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(source) | reinterpret_cast<std::uintptr_t>(destination) |
          reinterpret_cast<std::uintptr_t>(staged) | reinterpret_cast<std::uintptr_t>(gain)) &
         15U) == 0;
    // A wide call already fills the device one CTA per column, so its stage is cheap and the
    // fold's own global read only adds traffic; it keeps the stock staged order.
    const bool overlapped = static_cast<int>(gridDim.x) <= kNarrowColumns;
    __shared__ float inverse;

    if (!vectorized || !overlapped) {
        // Stock staged order: every thread stages, thread 0 folds the staged values, every thread
        // writes. Used by the FP32 route, by wide (prefill) calls and by any column that is not a
        // whole number of 16-byte words.
        for (std::int32_t h = tid; h < hidden; h += kBlockThreads) { staged[h] = source[h]; }
        __syncthreads();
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
        return;
    }

    const Word* source_words = reinterpret_cast<const Word*>(source);
    // Warps 1..7 stage the column for the output phase while warp 0's lane 0 folds it.
    if (tid >= kFoldThreads) {
        Word* staged_words = reinterpret_cast<Word*>(staged);
        for (int v = tid - kFoldThreads; v < vectors; v += kStageThreads) {
            staged_words[v] = source_words[v];
        }
    }
    if (tid == 0) {
        float sum_squares = 0.0F;
        Word buffer[kFoldPrefetch];
        const int depth = vectors < kFoldPrefetch ? vectors : kFoldPrefetch;
        INFERNIX_CANON_UNROLL
        for (int i = 0; i < kFoldPrefetch; ++i) {
            if (i < depth) { buffer[i] = __ldg(&source_words[i]); }
        }
        int v = 0;
        for (; v + kFoldPrefetch <= vectors; v += kFoldPrefetch) {
            INFERNIX_CANON_UNROLL
            for (int i = 0; i < kFoldPrefetch; ++i) {
                const Word current = buffer[i];
                if (v + kFoldPrefetch + i < vectors) {
                    buffer[i] = __ldg(&source_words[v + kFoldPrefetch + i]);
                }
                sum_squares = fold_word<Value>(current, sum_squares);
            }
        }
        for (; v < vectors; ++v) {
            sum_squares = fold_word<Value>(__ldg(&source_words[v]), sum_squares);
        }
        const float mean = canon::div_rn(sum_squares, static_cast<float>(hidden));
        const float denominator = __fsqrt_rn(canon::add_rn(mean, eps));
        inverse = canon::div_rn(1.0F, denominator);
    }
    __syncthreads();

    const float inv = inverse;
    if constexpr (kElements == 8) {
        const Word* staged_words = reinterpret_cast<const Word*>(staged);
        const Word* gain_words   = reinterpret_cast<const Word*>(gain);
        Word* destination_words  = reinterpret_cast<Word*>(destination);
        for (int v = tid; v < vectors; v += kBlockThreads) {
            destination_words[v] = scale_word<Value>(staged_words[v], gain_words[v], inv);
        }
    }
}

} // namespace infernix::ops::gemma4_moe::norm
