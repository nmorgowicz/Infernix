// Route-grouped resident expert dispatch, isolated in its own translation unit.
//
// The arithmetic, workspace and selection are Candidate B's; only the TU boundary differs from the
// original Candidate B tree. Keeping the stock rowsplit_a16_expert.cu free of the grouped kernels
// tests whether their co-location changed the stock decode path's code or arena layout.
#include "ops/gemma4_moe/rowsplit_a16_expert.h"

#include "core/device.h"
#include "core/graph_timing.h"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::ops::gemma4_moe {
namespace {

[[noreturn]] void reject(const std::string& detail) {
    throw std::invalid_argument("gemma4 gpu expert: " + detail);
}

// Same IMAD.WIDE primitive as the stock route (a16_limbs.cuh): s += a * b exactly in int64.
__device__ __forceinline__ void imad_wide(long long& s, int a, int b) {
    asm("mad.wide.s32 %0, %1, %2, %0;" : "+l"(s) : "r"(a), "r"(b));
}

// Exact int64 group contribution, copied unchanged from the stock expert TU.
__device__ __forceinline__ float group_contribution(long long sum, int emax, float scale) {
    const int exponent = emax - 147;
    const int high     = exponent / 2;
    const int low      = exponent - high;
    const float step_high = canon::f32_from_bits(static_cast<std::uint32_t>(high + 127) << 23);
    const float step_low  = canon::f32_from_bits(static_cast<std::uint32_t>(low + 127) << 23);
    return canon::mul_rn(
        canon::mul_rn(canon::mul_rn(canon::i64_to_f32_rn(sum), step_high), step_low), scale);
}

// Bank-record shift, copied unchanged from the stock expert TU.
__device__ __forceinline__ Expert shift_expert(const Expert& expert, std::size_t shift) {
    Expert shifted = expert;
    shifted.gate.codes = expert.gate.codes + shift;
    shifted.gate.scales = expert.gate.scales + shift;
    if (expert.gate.high != nullptr) { shifted.gate.high = expert.gate.high + shift; }
    shifted.up.codes = expert.up.codes + shift;
    shifted.up.scales = expert.up.scales + shift;
    if (expert.up.high != nullptr) { shifted.up.high = expert.up.high + shift; }
    shifted.down.codes = expert.down.codes + shift;
    shifted.down.scales = expert.down.scales + shift;
    if (expert.down.high != nullptr) { shifted.down.high = expert.down.high + shift; }
    return shifted;
}

// A bucket's record: the frame table first, then the streamed prefill bank. Both resolve to the
// same bytes the stock route reads, so a grouped output equals the stock dispatch's bit for bit.
struct BucketRecord {
    Expert expert;
    bool valid = false;
};

__device__ __forceinline__ BucketRecord resolve_bucket(const Expert& frames, const Expert& bank0,
                                                      std::uint64_t record_stride,
                                                      const std::int32_t* __restrict__ frame_table,
                                                      const std::int32_t* __restrict__ bank_slots,
                                                      std::uint32_t expert_id) {
    if (frame_table != nullptr) {
        const int frame = __ldg(frame_table + expert_id);
        if (frame >= 0) {
            return BucketRecord{shift_expert(frames, static_cast<std::size_t>(frame) * record_stride),
                                true};
        }
        if (bank_slots != nullptr) {
            const int slot = __ldg(bank_slots + expert_id);
            if (slot >= 0) {
                return BucketRecord{
                    shift_expert(bank0, static_cast<std::size_t>(slot) * record_stride), true};
            }
        }
        return BucketRecord{frames, false};
    }
    return BucketRecord{shift_expert(frames, static_cast<std::size_t>(expert_id) * record_stride),
                        true};
}

__device__ __forceinline__ bool bucket_record_exists(const std::uint32_t id,
                                                     const std::int32_t* __restrict__ frame_table,
                                                     const std::int32_t* __restrict__ bank_slots) {
    if (frame_table != nullptr) {
        if (__ldg(frame_table + id) >= 0) { return true; }
        return bank_slots != nullptr && __ldg(bank_slots + id) >= 0;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Route-grouped resident dispatch. See the header for the arithmetic contract and the exact-integer
// bound. One warp owns one (column, slot) pair and its 32 lanes own 32 consecutive matrix rows, so
// the group reduction is per-lane (no warp shuffle) and an expert's code bytes are decoded once per
// (row, group) and reused for every pair of its bucket. The activation column of each logical group
// is staged in shared memory and read as a broadcast.

namespace {

constexpr int kGroupedWarps       = 8;
constexpr int kGroupedThreads     = kGroupedWarps * 32;
constexpr int kGroupedRowsPerTile = 32; // one lane per row
constexpr int kGroupedPairSplit   = 4;  // z splits a concentrated bucket's chunks over CTAs

// The signed codes of one row's logical group, parsed from the same packed planes the scalar
// project_row reads: byte j low nibble = lane 2j, high nibble = lane 2j + 1, Q5 high bit l%8 of
// high byte l/8.
template <int G, int Bits>
struct GroupCodeWords {
    static constexpr int kBytes     = G * 4 / 8;
    static constexpr int kHighBytes = Bits == 5 ? G / 8 : 0;

    unsigned words[kBytes / 4];
    unsigned high[kHighBytes == 0 ? 1 : (kHighBytes + 3) / 4];

    __device__ __forceinline__ void load(const std::uint8_t* base, const std::uint8_t* high_ptr) {
        const uint4* source = reinterpret_cast<const uint4*>(base);
#pragma unroll
        for (int i = 0; i < kBytes / 16; ++i) {
            const uint4 value = source[i];
            words[4 * i + 0] = value.x;
            words[4 * i + 1] = value.y;
            words[4 * i + 2] = value.z;
            words[4 * i + 3] = value.w;
        }
        if constexpr (Bits == 5) {
            if constexpr (kHighBytes == 8) {
                const uint2 value = *reinterpret_cast<const uint2*>(high_ptr);
                high[0] = value.x;
                high[1] = value.y;
            } else {
                high[0] = *reinterpret_cast<const unsigned*>(high_ptr);
            }
        }
    }

    __device__ __forceinline__ int code(int j) const {
        const unsigned packed = words[j >> 3];
        const unsigned byte   = (packed >> (8 * ((j >> 1) & 3))) & 0xFFU;
        unsigned value        = (j & 1) != 0 ? (byte >> 4) : (byte & 0x0FU);
        if constexpr (Bits == 5) {
            value |= ((high[j >> 5] >> (j & 31)) & 1U) << 4;
        }
        constexpr int kSign = 1 << (Bits - 1);
        constexpr int kSpan = 1 << Bits;
        return static_cast<int>(value) >= kSign ? static_cast<int>(value) - kSpan
                                                : static_cast<int>(value);
    }
};

// Counts the routed pairs per expert on the device, writes the exclusive prefix offsets and a
// pair list grouped by expert (the bucket order is not observable), and raises the column error for
// an id outside [0, experts) exactly as the stock gate/up CTA does. One CTA: a MoE call has at most
// a few thousand pairs.
__global__ __launch_bounds__(kGroupedThreads) void grouped_route_kernel(
    const std::uint32_t* __restrict__ ids, std::int32_t* __restrict__ column_error,
    std::uint32_t experts, std::int32_t columns, std::int32_t slots,
    std::int32_t* __restrict__ offsets, std::int32_t* __restrict__ pairs,
    const std::int32_t* __restrict__ frame_table, const std::int32_t* __restrict__ bank_slots,
    std::int32_t* __restrict__ chunk_prefix = nullptr,
    std::int32_t* __restrict__ work_counter = nullptr,
    std::int32_t* __restrict__ expert_order = nullptr) {
    extern __shared__ int counts[]; // [experts], then reused as the placement cursor
    const int tid = static_cast<int>(threadIdx.x);
    const int total = columns * slots;
    for (std::uint32_t e = static_cast<std::uint32_t>(tid); e < experts;
         e += static_cast<std::uint32_t>(blockDim.x)) {
        counts[e] = 0;
    }
    __syncthreads();
    for (int p = tid; p < total; p += blockDim.x) {
        const std::uint32_t id = ids[p];
        if (id >= experts) {
            atomicExch(column_error + p / slots, 1);
        } else if (bucket_record_exists(id, frame_table, bank_slots)) {
            atomicAdd(&counts[id], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        constexpr int kChunkPairs = 32; // kA8PairsPerTile (asserted equal below)
        int running = 0;
        int chunks_running = 0;
        for (std::uint32_t e = 0; e < experts; ++e) {
            offsets[e] = running;
            running += counts[e];
            if (chunk_prefix != nullptr) {
                chunk_prefix[e] = chunks_running;
                chunks_running += (counts[e] + kChunkPairs - 1) / kChunkPairs;
            }
        }
        offsets[experts] = running;
        if (chunk_prefix != nullptr) {
            chunk_prefix[experts] = chunks_running;
            *work_counter = 0;
        }
    }
    __syncthreads();
    if (expert_order != nullptr) {
        // Deterministic launch order from the counts already in shared memory: descending valid
        // bucket length, ties to the lower id. Each rank has exactly one possible owner, so the
        // writes are independent of thread scheduling, and invalid ids (never counted) rank last
        // with the empty buckets.
        for (std::uint32_t e = static_cast<std::uint32_t>(tid); e < experts;
             e += static_cast<std::uint32_t>(blockDim.x)) {
            const int count = counts[e];
            int rank = 0;
            for (std::uint32_t f = 0; f < experts; ++f) {
                const int other = counts[f];
                rank += (other > count || (other == count && f < e)) ? 1 : 0;
            }
            expert_order[rank] = static_cast<std::int32_t>(e);
        }
    }
    __syncthreads();
    for (std::uint32_t e = static_cast<std::uint32_t>(tid); e < experts;
         e += static_cast<std::uint32_t>(blockDim.x)) {
        counts[e] = offsets[e];
    }
    __syncthreads();
    for (int p = tid; p < total; p += blockDim.x) {
        const std::uint32_t id = ids[p];
        if (id < experts && bucket_record_exists(id, frame_table, bank_slots)) {
            const int position = atomicAdd(&counts[id], 1);
            pairs[position]   = p;
        }
    }
}

// Every pair whose id is outside the bank is not in any bucket, and the stock gate/up CTA writes
// canonical NaN rows for it. Fill those destinations once, before the grouped kernels (a healthy
// route makes this a read of one id per block).
__global__ __launch_bounds__(kGroupedThreads) void grouped_invalid_kernel(
    const std::uint32_t* __restrict__ ids, std::uint32_t experts,
    std::int32_t intermediate, std::int32_t hidden, std::uint16_t* __restrict__ middle,
    std::uint16_t* __restrict__ outputs, const std::int32_t* __restrict__ frame_table,
    const std::int32_t* __restrict__ bank_slots) {
    const int pair = static_cast<int>(blockIdx.x);
    const std::uint32_t id = ids[pair];
    if (id < experts && bucket_record_exists(id, frame_table, bank_slots)) { return; }
    for (int i = static_cast<int>(threadIdx.x); i < intermediate; i += kGroupedThreads) {
        middle[static_cast<std::size_t>(pair) * intermediate + i] = 0x7FC0U;
    }
    for (int i = static_cast<int>(threadIdx.x); i < hidden; i += kGroupedThreads) {
        outputs[static_cast<std::size_t>(pair) * hidden + i] = 0x7FC0U;
    }
}

// gate/up of one bucket chunk: warp = pair, lane = matrix row. The per-group int64 sums are exact;
// the ascending binary32 fold and the one BF16 rounding are project_row's.
template <int G, int Bits, GateFunction Gate>
__global__ __launch_bounds__(kGroupedThreads) void grouped_gate_up_kernel(
    Expert expert0, Expert bank0, std::uint64_t record_stride,
    const std::int32_t* __restrict__ column_error,
    const std::int32_t* __restrict__ x_encoded, const std::int32_t* __restrict__ x_exponent,
    std::uint16_t* __restrict__ middle, const std::int32_t* __restrict__ group_offsets,
    const std::int32_t* __restrict__ group_pairs, std::int32_t rows, std::int32_t k,
    std::int32_t slots, const std::int32_t* __restrict__ frame_table,
    const std::int32_t* __restrict__ bank_slots) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kGroupedRowsPerTile + lane;
    const int expert_id = static_cast<int>(blockIdx.y);
    const std::int32_t begin = group_offsets[expert_id];
    const std::int32_t end   = group_offsets[expert_id + 1];
    if (begin == end) { return; }
    const BucketRecord bucket =
        resolve_bucket(expert0, bank0, record_stride, frame_table, bank_slots,
                       static_cast<std::uint32_t>(expert_id));
    if (!bucket.valid) { return; } // grouped_invalid_kernel already wrote its canonical NaN
    const Expert& expert = bucket.expert;
    const std::int32_t groups = k / G;
    const int chunks = (end - begin + kGroupedWarps - 1) / kGroupedWarps;

    __shared__ int s_pair[kGroupedWarps];
    __shared__ int s_column[kGroupedWarps];
    __shared__ int s_exponent[kGroupedWarps];
    __shared__ int s_error[kGroupedWarps];
    __shared__ std::int32_t xs[kGroupedWarps * G];

    for (int chunk = static_cast<int>(blockIdx.z); chunk < chunks; chunk += kGroupedPairSplit) {
        const std::int32_t base = begin + chunk * kGroupedWarps;
        if (threadIdx.x < kGroupedWarps) {
            const int index = static_cast<int>(threadIdx.x);
            const std::int32_t bucket_pair = base + index;
            int pair = -1, column = -1, exponent = -1, error = 0;
            if (bucket_pair < end) {
                pair   = group_pairs[bucket_pair];
                column = pair / slots;
                error  = column_error[column] != 0 ? 1 : 0;
                if (error == 0) { exponent = x_exponent[column]; }
            }
            s_pair[index]     = pair;
            s_column[index]   = column;
            s_exponent[index] = exponent;
            s_error[index]    = error;
        }
        __syncthreads();
        const int pair    = s_pair[warp];
        const int emax    = s_exponent[warp];
        const bool usable = pair >= 0 && emax >= 0 && s_error[warp] == 0;
        float acc_gate = 0.0F;
        float acc_up   = 0.0F;
        for (std::int32_t group = 0; group < groups; ++group) {
            for (int i = static_cast<int>(threadIdx.x); i < kGroupedWarps * G;
                 i += kGroupedThreads) {
                const int local   = i / G;
                const int element = i - local * G;
                std::int32_t value = 0;
                if (s_pair[local] >= 0 && s_exponent[local] >= 0 && s_error[local] == 0) {
                    value = x_encoded[static_cast<std::size_t>(s_column[local]) * k +
                                      static_cast<std::size_t>(group) * G + element];
                }
                xs[i] = value;
            }
            __syncthreads();
            if (usable && row < rows) {
                GroupCodeWords<G, Bits> gate_codes;
                GroupCodeWords<G, Bits> up_codes;
                const std::size_t group_offset = static_cast<std::size_t>(group) * (G * 4 / 8);
                const std::size_t row_base =
                    static_cast<std::size_t>(row) * expert.gate.base_row_bytes;
                const std::size_t up_base =
                    static_cast<std::size_t>(row) * expert.up.base_row_bytes;
                const std::uint8_t* gate_high = nullptr;
                const std::uint8_t* up_high   = nullptr;
                if constexpr (Bits == 5) {
                    const std::size_t high_offset = static_cast<std::size_t>(group) * (G / 8);
                    gate_high = expert.gate.high +
                                static_cast<std::size_t>(row) * expert.gate.high_row_bytes +
                                high_offset;
                    up_high = expert.up.high +
                              static_cast<std::size_t>(row) * expert.up.high_row_bytes +
                              high_offset;
                }
                gate_codes.load(expert.gate.codes + row_base + group_offset, gate_high);
                up_codes.load(expert.up.codes + up_base + group_offset, up_high);
                long long partial_gate[4] = {0, 0, 0, 0};
                long long partial_up[4]   = {0, 0, 0, 0};
#pragma unroll
                for (int j = 0; j < G; ++j) {
                    const int x = xs[warp * G + j];
                    imad_wide(partial_gate[j & 3], gate_codes.code(j), x);
                    imad_wide(partial_up[j & 3], up_codes.code(j), x);
                }
                const long long sum_gate =
                    (partial_gate[0] + partial_gate[1]) + (partial_gate[2] + partial_gate[3]);
                const long long sum_up =
                    (partial_up[0] + partial_up[1]) + (partial_up[2] + partial_up[3]);
                const std::uint16_t gate_scale_word =
                    *reinterpret_cast<const std::uint16_t*>(
                        expert.gate.scales + static_cast<std::size_t>(row) *
                                                 expert.gate.scale_row_bytes +
                        static_cast<std::size_t>(group) * 2);
                const std::uint16_t up_scale_word =
                    *reinterpret_cast<const std::uint16_t*>(
                        expert.up.scales + static_cast<std::size_t>(row) *
                                               expert.up.scale_row_bytes +
                        static_cast<std::size_t>(group) * 2);
                const float gate_scale = __half2float(__ushort_as_half(gate_scale_word));
                const float up_scale   = __half2float(__ushort_as_half(up_scale_word));
                acc_gate = canon::add_rn(acc_gate, group_contribution(sum_gate, emax, gate_scale));
                acc_up   = canon::add_rn(acc_up, group_contribution(sum_up, emax, up_scale));
            }
            __syncthreads();
        }
        if (pair >= 0 && row < rows) {
            std::uint16_t value;
            if (usable) {
                value = canon::gate_mul_bf16<Gate>(canon::f32_to_bf16_rn(acc_gate),
                                                   canon::f32_to_bf16_rn(acc_up));
            } else if (s_error[warp] != 0) {
                value = 0x7FC0U;
            } else {
                // A non-finite activation column: project_row returns the canonical A16 NaN for
                // both operands and the boundary consumes those bits, as the stock kernel does.
                value = canon::gate_mul_bf16<Gate>(0x7FC0U, 0x7FC0U);
            }
            middle[static_cast<std::size_t>(pair) * rows + row] = value;
        }
    }
}

// down of one bucket chunk: the same lane-per-row group sum, one matrix.
template <int G, int Bits>
__global__ __launch_bounds__(kGroupedThreads) void grouped_down_kernel(
    Expert expert0, Expert bank0, std::uint64_t record_stride,
    const std::int32_t* __restrict__ column_error, const std::int32_t* __restrict__ middle_encoded,
    const std::int32_t* __restrict__ middle_exponent, std::uint16_t* __restrict__ outputs,
    const std::int32_t* __restrict__ group_offsets, const std::int32_t* __restrict__ group_pairs,
    std::int32_t rows, std::int32_t k, std::int32_t slots,
    const std::int32_t* __restrict__ frame_table,
    const std::int32_t* __restrict__ bank_slots) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kGroupedRowsPerTile + lane;
    const int expert_id = static_cast<int>(blockIdx.y);
    const std::int32_t begin = group_offsets[expert_id];
    const std::int32_t end   = group_offsets[expert_id + 1];
    if (begin == end) { return; }
    const BucketRecord bucket =
        resolve_bucket(expert0, bank0, record_stride, frame_table, bank_slots,
                       static_cast<std::uint32_t>(expert_id));
    if (!bucket.valid) { return; }
    const Expert& expert = bucket.expert;
    const std::int32_t groups = k / G;
    const int chunks = (end - begin + kGroupedWarps - 1) / kGroupedWarps;

    __shared__ int s_pair[kGroupedWarps];
    __shared__ int s_column[kGroupedWarps];
    __shared__ int s_exponent[kGroupedWarps];
    __shared__ int s_error[kGroupedWarps];
    __shared__ std::int32_t xs[kGroupedWarps * G];

    for (int chunk = static_cast<int>(blockIdx.z); chunk < chunks; chunk += kGroupedPairSplit) {
        const std::int32_t base = begin + chunk * kGroupedWarps;
        if (threadIdx.x < kGroupedWarps) {
            const int index = static_cast<int>(threadIdx.x);
            const std::int32_t bucket_pair = base + index;
            int pair = -1, column = -1, exponent = -1, error = 0;
            if (bucket_pair < end) {
                pair   = group_pairs[bucket_pair];
                column = pair / slots;
                error  = column_error[column] != 0 ? 1 : 0;
                if (error == 0) { exponent = middle_exponent[pair]; }
            }
            s_pair[index]     = pair;
            s_column[index]   = column;
            s_exponent[index] = exponent;
            s_error[index]    = error;
        }
        __syncthreads();
        const int pair    = s_pair[warp];
        const int emax    = s_exponent[warp];
        const bool usable = pair >= 0 && emax >= 0 && s_error[warp] == 0;
        float acc = 0.0F;
        for (std::int32_t group = 0; group < groups; ++group) {
            for (int i = static_cast<int>(threadIdx.x); i < kGroupedWarps * G;
                 i += kGroupedThreads) {
                const int local   = i / G;
                const int element = i - local * G;
                std::int32_t value = 0;
                if (s_pair[local] >= 0 && s_exponent[local] >= 0 && s_error[local] == 0) {
                    value = middle_encoded[static_cast<std::size_t>(s_pair[local]) * k +
                                           static_cast<std::size_t>(group) * G + element];
                }
                xs[i] = value;
            }
            __syncthreads();
            if (usable && row < rows) {
                GroupCodeWords<G, Bits> codes;
                const std::size_t group_offset = static_cast<std::size_t>(group) * (G * 4 / 8);
                const std::size_t row_base =
                    static_cast<std::size_t>(row) * expert.down.base_row_bytes;
                const std::uint8_t* high = nullptr;
                if constexpr (Bits == 5) {
                    high = expert.down.high +
                           static_cast<std::size_t>(row) * expert.down.high_row_bytes +
                           static_cast<std::size_t>(group) * (G / 8);
                }
                codes.load(expert.down.codes + row_base + group_offset, high);
                long long partial[4] = {0, 0, 0, 0};
#pragma unroll
                for (int j = 0; j < G; ++j) {
                    imad_wide(partial[j & 3], codes.code(j), xs[warp * G + j]);
                }
                const long long sum =
                    (partial[0] + partial[1]) + (partial[2] + partial[3]);
                const std::uint16_t scale_word = *reinterpret_cast<const std::uint16_t*>(
                    expert.down.scales + static_cast<std::size_t>(row) *
                                             expert.down.scale_row_bytes +
                    static_cast<std::size_t>(group) * 2);
                const float scale = __half2float(__ushort_as_half(scale_word));
                acc = canon::add_rn(acc, group_contribution(sum, emax, scale));
            }
            __syncthreads();
        }
        if (pair >= 0 && row < rows) {
            const std::uint16_t value =
                usable ? canon::f32_to_bf16_rn(acc) : 0x7FC0U;
            outputs[static_cast<std::size_t>(pair) * rows + row] = value;
        }
    }
}

template <GateFunction Gate>
void grouped_pair_launch(const Expert& expert0, const Expert& bank0, std::uint64_t record_stride,
                         std::uint32_t experts, const std::uint32_t* ids,
                         std::int32_t* column_error, const std::uint16_t* expert_input,
                         std::int32_t columns, std::int32_t slots, const DispatchScratch& scratch,
                         const GroupScratch& group, cudaStream_t stream,
                         const std::int32_t* frame_table, const std::int32_t* bank_slots) {
    encode_a16_slots_launch(expert_input, expert0.gate.k, columns, scratch.x_encoded,
                            scratch.x_exponent, stream);
    grouped_route_kernel<<<1, kGroupedThreads, static_cast<std::size_t>(experts) * sizeof(int),
                           stream>>>(ids, column_error, experts, columns, slots,
                                     group.offsets, group.pairs, frame_table, bank_slots);
    CUDA_CHECK(cudaGetLastError());
    const unsigned pairs = static_cast<unsigned>(columns * slots);
    grouped_invalid_kernel<<<pairs, kGroupedThreads, 0, stream>>>(
        ids, experts, expert0.gate.rows, expert0.down.rows, scratch.middle,
        scratch.expert_outputs, frame_table, bank_slots);
    CUDA_CHECK(cudaGetLastError());
    const unsigned gate_blocks =
        static_cast<unsigned>((expert0.gate.rows + kGroupedRowsPerTile - 1) /
                              kGroupedRowsPerTile);
    const auto gate_launch = [&]<int G, int Bits>() {
        grouped_gate_up_kernel<G, Bits, Gate>
            <<<dim3(gate_blocks, experts, kGroupedPairSplit), kGroupedThreads, 0, stream>>>(
                expert0, bank0, record_stride, column_error, scratch.x_encoded,
                scratch.x_exponent, scratch.middle, group.offsets, group.pairs,
                expert0.gate.rows, expert0.gate.k, slots, frame_table, bank_slots);
    };
    if (expert0.gate.group_size == 64 && expert0.gate.bits == 4) {
        gate_launch.template operator()<64, 4>();
    } else if (expert0.gate.group_size == 64) {
        gate_launch.template operator()<64, 5>();
    } else if (expert0.gate.group_size == 128) {
        gate_launch.template operator()<128, 4>();
    } else if (expert0.gate.group_size == 256) {
        gate_launch.template operator()<256, 4>();
    } else if (expert0.gate.bits == 4) {
        gate_launch.template operator()<32, 4>();
    } else {
        gate_launch.template operator()<32, 5>();
    }
    CUDA_CHECK(cudaGetLastError());
    encode_a16_slots_launch(scratch.middle, expert0.gate.rows, columns * slots,
                            scratch.middle_encoded, scratch.middle_exponent, stream);
    const unsigned down_blocks =
        static_cast<unsigned>((expert0.down.rows + kGroupedRowsPerTile - 1) /
                              kGroupedRowsPerTile);
    const auto down_launch = [&]<int G, int Bits>() {
        grouped_down_kernel<G, Bits>
            <<<dim3(down_blocks, experts, kGroupedPairSplit), kGroupedThreads, 0, stream>>>(
                expert0, bank0, record_stride, column_error, scratch.middle_encoded,
                scratch.middle_exponent, scratch.expert_outputs, group.offsets, group.pairs,
                expert0.down.rows, expert0.down.k, slots, frame_table, bank_slots);
    };
    if (expert0.down.group_size == 64 && expert0.down.bits == 4) {
        down_launch.template operator()<64, 4>();
    } else if (expert0.down.group_size == 64) {
        down_launch.template operator()<64, 5>();
    } else if (expert0.down.bits == 4) {
        down_launch.template operator()<32, 4>();
    } else {
        down_launch.template operator()<32, 5>();
    }
    CUDA_CHECK(cudaGetLastError());
}

template <GateFunction Gate>
void grouped_gate_launch(const Expert& expert0, const Expert& bank0, std::uint64_t record_stride,
                         std::uint32_t experts, const std::uint32_t* ids,
                         std::int32_t* column_error, const std::uint16_t* expert_input,
                         std::int32_t columns, std::int32_t slots,
                         const DispatchScratch& scratch, const GroupScratch& group,
                         cudaStream_t stream, const std::int32_t* frame_table,
                         const std::int32_t* bank_slots) {
    grouped_pair_launch<Gate>(expert0, bank0, record_stride, experts, ids, column_error,
                              expert_input, columns, slots, scratch, group, stream, frame_table,
                              bank_slots);
}

} // namespace

void require_group(const Expert& expert0, std::uint64_t record_stride, std::uint32_t experts,
                   std::int32_t columns, std::int32_t slots, const GroupScratch& group) {
    require_dispatch(expert0, record_stride, experts, columns, slots);
    if (group.offsets == nullptr || group.pairs == nullptr) {
        reject("grouped dispatch received a missing device scratch pointer");
    }
    if (experts > kGroupedDispatchMaxExperts) {
        reject("grouped dispatch bank has more experts than the shared count table holds");
    }
}

void dispatch_grouped_launch(const Expert& expert0, std::uint64_t record_stride,
                             std::uint32_t experts, const std::uint32_t* ids,
                             std::int32_t* column_error, const std::uint16_t* expert_input,
                             std::int32_t columns, std::int32_t slots,
                             const DispatchScratch& scratch, const GroupScratch& group,
                             GateFunction gate, Traversal traversal, cudaStream_t stream,
                             const std::int32_t* frame_table, const StreamedBank* bank) {
    if (ids == nullptr || column_error == nullptr || expert_input == nullptr) {
        reject("grouped dispatch received a null device routing pointer");
    }
    if (scratch.x_encoded == nullptr || scratch.x_exponent == nullptr ||
        scratch.middle_encoded == nullptr || scratch.middle_exponent == nullptr ||
        scratch.middle == nullptr || scratch.expert_outputs == nullptr) {
        reject("grouped dispatch received a missing device scratch pointer");
    }
    require_group(expert0, record_stride, experts, columns, slots, group);
    if (bank != nullptr) {
        if (frame_table == nullptr || bank->expert0 == nullptr || bank->slots == nullptr) {
            reject("a streamed bank needs its frame table, a record plan and a slot table");
        }
        require_geometry(*bank->expert0);
    }
    const Expert bank0 = bank != nullptr ? *bank->expert0 : expert0;
    const std::int32_t* bank_slots = bank != nullptr ? bank->slots : nullptr;
    (void)traversal; // both stock tilings fold the same logical groups in ascending order
    switch (gate) {
    case GateFunction::kGegluTanh:
        grouped_gate_launch<GateFunction::kGegluTanh>(expert0, bank0, record_stride, experts, ids,
                                                      column_error, expert_input, columns, slots,
                                                      scratch, group, stream, frame_table,
                                                      bank_slots);
        break;
    case GateFunction::kGegluTanhTwoRound:
        grouped_gate_launch<GateFunction::kGegluTanhTwoRound>(expert0, bank0, record_stride, experts,
                                                              ids, column_error, expert_input,
                                                              columns, slots, scratch, group,
                                                              stream, frame_table, bank_slots);
        break;
    case GateFunction::kSwiglu:
        grouped_gate_launch<GateFunction::kSwiglu>(expert0, bank0, record_stride, experts, ids,
                                                   column_error, expert_input, columns, slots,
                                                   scratch, group, stream, frame_table,
                                                   bank_slots);
        break;
    }
}


// ---------------------------------------------------------------------------------------------
// Wide-call INT8 activation route (--gemma4-moe-prefill int8-g32|int8-g64)
//
// The activation is quantized once per (column or pair, logical group): INT8 codes with the scale
// max|x| / 127 (two low mantissa bits cleared), the same convention the 31B native-Q5 INT8 prefill
// uses. The weights are the stored signed codes exactly, loaded as their unsigned u8 representation
// (0..15 for q4, 0..31 for q5) and corrected after the MMA with the group's activation code sum:
//
//   sum_j (w_u_j - offset) * q_j = MMA_u8s8(w_u, q) - offset * sum_j q_j
//
// so the integer dot is exact and only the activation's precision is lossy. Accumulation is one
// int32 per logical group, folded in ascending group order with two binary32 multiplies (activation
// scale, weight scale) and add_rn, then one bf16_rn at the end, mirroring the A16 contract's shape.
//
// The tensor-core tile is m16n8k32: M = 16 weight rows, N = 8 (column, slot) pairs, K = 32 values.
// A CTA is four warps over 64 weight rows and 16 pairs; its grid is (pair split, row tiles,
// experts) over the grouped route's expert buckets, so no host routing is needed.
// Each chunk stages its real pair indices from the bucket list (group_pairs) and reads/writes through
// them, so the bucket order is not observable and a column error yields the canonical NaN like the A16
// route. Padding groups are never read; a non-finite activation column carries NaN scales and
// therefore NaN outputs.

namespace {

constexpr int kA8PairsPerTile  = 32; // 4 m16n8 n-tiles: one weight-row decode serves twice the pairs
constexpr int kA8NTiles        = kA8PairsPerTile / 8;
// Eight warps: four 16-row groups, and each row group's two warps own one 16-pair half (two m16n8
// tiles). Halving the per-warp pair count keeps the accumulators at the 16-pair kernel's footprint,
// so the CTA keeps ~64 registers and the resident-warp count that made the 16-pair N-tile fast,
// while the CTA as a whole decodes each weight row twice less often. The two warps of a row group
// read the same A code bytes; a 32-byte sector is requested 2 (K halves) x 2 (steps) x 2 (pair-half
// warps) = 8 times per CTA unless the group's bytes are shared, so the grouped kernel stages one
// cooperative copy per logical group in shared memory. That duplication is source-derived request
// multiplicity; the DRAM share of the duplicate requests was not isolated by a counter.
constexpr int kA8WarpsPerRow   = 2;
constexpr int kA8NTilesLocal   = kA8NTiles / kA8WarpsPerRow;
constexpr int kA8RowsPerCta    = 64; // 4 row groups x 16 rows
constexpr int kA8Threads       = 32 * (kA8RowsPerCta / 16) * kA8WarpsPerRow; // 8 warps
constexpr int kA8RowGroups     = 4;  // wide queue slices of the row-block loop (see the kernel note)

// Grouped gate/up pair geometry. The 32-pair tile above is the proven control and the only geometry
// the persistent wide schedule and the down kernel use. The 64-pair tile keeps two m16n8 n-tiles
// (16 pairs) per warp and instead doubles the pair-half warps of every 16-row group from two to
// four, so the per-thread accumulators, the A-fragment expressions and the ascending group fold are
// unchanged while one CTA's single staged weight copy serves twice the pairs (the staged bytes are
// per CTA, not per pair). The previously rejected 64-pair shape doubled the n-tiles per warp at
// four warps and cost REG 126; more warps at the same per-warp tile is the different resource
// model this arm tests. A bucket smaller than the tile leaves the tail slots empty exactly as the
// 32-pair tile does, so the launch picks the geometry from the mean bucket size.
constexpr int kA8GatePairsMin  = 32;
constexpr int kA8GatePairsMax  = 64;

// Cooperative gate/up A staging (grouped kernel, G <= 64 only). One logical group's raw code bytes
// for the CTA's 64 rows are copied once into shared memory: 2 matrices x 64 rows x G/2 bytes. Rows
// are padded by 8 bytes so the four 2-byte fragment addresses of a row fall on distinct banks
// across the eight rows a warp touches. The Q5 high plane gets its own padded rows. Metadata and
// weight scales for the same group are staged beside the codes, under the same barriers.
constexpr int kA8StageGroupBytes = 32; // G/2 for G = 64 (the widest staged group)
constexpr int kA8CodeRowMax      = kA8StageGroupBytes + 8;
constexpr int kA8HighRowMax      = 16; // G/8 = 8 for G = 64, plus 8 bytes of padding
constexpr int kA8Stages          = 2;
static_assert(kA8PairsPerTile == 32, "the route kernel's chunk constant must match");
static_assert(kA8NTiles * 8 == kA8PairsPerTile, "one m16n8 tile per eight pairs");
static_assert(kA8Threads == 256 && kA8NTilesLocal == 2, "eight warps, two n-tiles each");
constexpr int kA8PairSplit     = 4;
constexpr int kA8QuantThreads  = 256;

// Unsigned codes of four consecutive K values of one weight row, packed into the A-fragment byte
// order [K0, K1, K2, K3]. The stored layout pairs K 2j and 2j+1 in byte j (low / high nibble).
template <int Bits>
__device__ __forceinline__ unsigned a8_weight_codes(const std::uint8_t* __restrict__ codes,
                                                    const std::uint8_t* __restrict__ high,
                                                    int byte_offset, int high_byte, int high_shift) {
    const unsigned word = *reinterpret_cast<const unsigned short*>(codes + byte_offset);
    const unsigned lo   = word & 0x00000F0Fu;             // bytes: K0, K2
    const unsigned hi   = (word >> 4) & 0x00000F0Fu;      // bytes: K1, K3
    // Selector nibbles low-to-high 0,4,1,5: lo.b0 (K0), hi.b0 (K1), lo.b1 (K2), hi.b1 (K3).
    unsigned bytes      = __byte_perm(lo, hi, 0x5140);
    if constexpr (Bits == 5) {
        const unsigned hb     = static_cast<unsigned>(high[high_byte]) >> high_shift;
        const unsigned spread = (hb & 1u) | ((hb & 2u) << 7) | ((hb & 4u) << 14) | ((hb & 8u) << 21);
        bytes |= spread << 4;
    }
    // Two's-complement code v (4- or 5-bit) is (v ^ sign_bit) - sign_bit: XOR is byte-wise exact, and
    // the unsigned value is corrected after the MMA by subtracting sign_bit * (activation code sum).
    bytes ^= Bits == 5 ? 0x10101010u : 0x08080808u;
    return bytes;
}

// The four A registers of one 16x32 tile at `ko` (the thread's K quarter): a0/a1 rows r/r+8 at
// K 0-15, a2/a3 the same rows at K 16-31. Four consecutive K values are one register.
template <int Bits>
__device__ __forceinline__ void a8_load_a(const RowSplitMatrix& m, int row0, int row1, int ko,
                                          unsigned (&frag)[4]) {
    const std::size_t base0 = static_cast<std::size_t>(row0) * m.base_row_bytes;
    const std::size_t base1 = static_cast<std::size_t>(row1) * m.base_row_bytes;
    const std::uint8_t* high = m.high;
    const std::size_t high0 = static_cast<std::size_t>(row0) * m.high_row_bytes;
    const std::size_t high1 = static_cast<std::size_t>(row1) * m.high_row_bytes;
    frag[0] = a8_weight_codes<Bits>(m.codes + base0, high == nullptr ? nullptr : high + high0,
                                    ko / 2, ko / 8, ko & 7);
    frag[1] = a8_weight_codes<Bits>(m.codes + base1, high == nullptr ? nullptr : high + high1,
                                    ko / 2, ko / 8, ko & 7);
    frag[2] = a8_weight_codes<Bits>(m.codes + base0, high == nullptr ? nullptr : high + high0,
                                    (ko + 16) / 2, (ko + 16) / 8, (ko + 16) & 7);
    frag[3] = a8_weight_codes<Bits>(m.codes + base1, high == nullptr ? nullptr : high + high1,
                                    (ko + 16) / 2, (ko + 16) / 8, (ko + 16) & 7);
}

// The same four A registers, built from one staged group's bytes. `ko` is the K offset inside the
// group (0 <= ko < G); the row pointers already include the shared row stride, so the byte offsets
// are the group-local ones. The packing expressions are a8_weight_codes', unchanged.
template <int Bits>
__device__ __forceinline__ void a8_load_a_staged(const std::uint8_t* row0,
                                                 const std::uint8_t* row1,
                                                 const std::uint8_t* high0,
                                                 const std::uint8_t* high1, int ko,
                                                 unsigned (&frag)[4]) {
    frag[0] = a8_weight_codes<Bits>(row0, high0, ko / 2, ko / 8, ko & 7);
    frag[1] = a8_weight_codes<Bits>(row1, high1, ko / 2, ko / 8, ko & 7);
    frag[2] = a8_weight_codes<Bits>(row0, high0, (ko + 16) / 2, (ko + 16) / 8, (ko + 16) & 7);
    frag[3] = a8_weight_codes<Bits>(row1, high1, (ko + 16) / 2, (ko + 16) / 8, (ko + 16) & 7);
}

// One logical group of the CTA's gate/up A operands: both matrices' raw code bytes (and the Q5
// high plane), the tile's A8Meta words and the CTA's weight scales. Copies use cp.async so the
// staging of group g+1 overlaps the compute of group g; 8-byte units keep every reachable row
// padding/alignment valid. Tail rows and empty slots are never read by a stored output.
template <int G, int Bits, int PairsPerTile>
__device__ __forceinline__ void a8_stage_gate_up(
    const Expert& expert, int g, int rows, int row_origin, std::uint8_t* code_dst,
    std::uint8_t* high_dst, A8Meta* meta_dst, std::uint32_t* scale_dst,
    const A8Meta* __restrict__ act_meta, const int* s_pair, int slots, int groups) {
    constexpr int kGroupBytes = G / 2;
    constexpr int kCodeParts  = kGroupBytes / 8;
    constexpr int kCodeChunks = 2 * kA8RowsPerCta * kCodeParts;
    for (int i = static_cast<int>(threadIdx.x); i < kCodeChunks; i += static_cast<int>(blockDim.x)) {
        const int part   = i % kCodeParts;
        const int row    = (i / kCodeParts) % kA8RowsPerCta;
        const int matrix = i / (kCodeParts * kA8RowsPerCta);
        const int global_row = row_origin + row;
        if (global_row >= rows) { continue; }
        const RowSplitMatrix& m = matrix == 0 ? expert.gate : expert.up;
        __pipeline_memcpy_async(
            code_dst + (matrix * kA8RowsPerCta + row) * kA8CodeRowMax + part * 8,
            m.codes + static_cast<std::size_t>(global_row) * m.base_row_bytes +
                static_cast<std::size_t>(g) * kGroupBytes + part * 8,
            8);
    }
    if constexpr (Bits == 5) {
        constexpr int kHighBytes  = G / 8;
        constexpr int kHighChunks = 2 * kA8RowsPerCta;
        for (int i = static_cast<int>(threadIdx.x); i < kHighChunks;
             i += static_cast<int>(blockDim.x)) {
            const int matrix     = i / kA8RowsPerCta;
            const int row        = i % kA8RowsPerCta;
            const int global_row = row_origin + row;
            if (global_row >= rows) { continue; }
            const RowSplitMatrix& m = matrix == 0 ? expert.gate : expert.up;
            __pipeline_memcpy_async(
                high_dst + (matrix * kA8RowsPerCta + row) * kA8HighRowMax,
                m.high + static_cast<std::size_t>(global_row) * m.high_row_bytes +
                    static_cast<std::size_t>(g) * kHighBytes,
                kHighBytes);
        }
    }
    if (threadIdx.x < PairsPerTile) {
        const int slot = static_cast<int>(threadIdx.x);
        const int pair = s_pair[slot];
        if (pair >= 0) {
            __pipeline_memcpy_async(
                meta_dst + slot,
                act_meta + static_cast<std::size_t>(pair / slots) * groups + g,
                static_cast<int>(sizeof(A8Meta)));
        } else {
            meta_dst[slot] = A8Meta{0.0F, 0}; // never contributes to a stored output
        }
    }
    // The scales are 2 bytes per (row, matrix, group), too small for an efficient cp.async unit;
    // the direct load overlaps the cp.async wait and the barrier, and the upper word half stays 0.
    for (int i = static_cast<int>(threadIdx.x); i < 2 * kA8RowsPerCta;
         i += static_cast<int>(blockDim.x)) {
        const int matrix     = i / kA8RowsPerCta;
        const int row        = i % kA8RowsPerCta;
        const int global_row = row_origin + row;
        if (global_row >= rows) { continue; }
        const RowSplitMatrix& m = matrix == 0 ? expert.gate : expert.up;
        const std::uint16_t word = *reinterpret_cast<const std::uint16_t*>(
            m.scales + static_cast<std::size_t>(global_row) * m.scale_row_bytes +
            static_cast<std::size_t>(g) * 2);
        scale_dst[matrix * kA8RowsPerCta + row] = word;
    }
}

// One CTA-quantizer: `tokens` columns of `k` BF16 values -> INT8 codes [tokens][k] and one A8Meta
// per group. Group lanes are adjacent threads of one warp (k is a multiple of G, and the loop stride
// is a multiple of a warp), so the max/sum reductions are xor shuffles inside the group.
template <int G>
__global__ __launch_bounds__(kA8QuantThreads) void a8_quantize_kernel(
    const std::uint16_t* __restrict__ values, std::int8_t* __restrict__ codes,
    A8Meta* __restrict__ meta, std::int32_t k) {
    constexpr int kLanes = G / 8;
    static_assert(G % 32 == 0 && kLanes <= 32, "activation group");
    const int token   = static_cast<int>(blockIdx.x);
    const int groups  = k / G;
    const int units    = k / 8;
    extern __shared__ int a8_quant_shared[];
    float* smax = reinterpret_cast<float*>(a8_quant_shared);
    int* bad    = a8_quant_shared + groups;
    const int tid = static_cast<int>(threadIdx.x);
    for (int g = tid; g < groups; g += static_cast<int>(blockDim.x)) { smax[g] = 0.0F; }
    if (tid == 0) { *bad = 0; }
    __syncthreads();

    const std::uint16_t* column = values + static_cast<std::size_t>(token) * k;
    for (int unit = tid; unit < units; unit += static_cast<int>(blockDim.x)) {
        const uint4 raw = *reinterpret_cast<const uint4*>(column + unit * 8);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float ma = 0.0F;
        bool broken = false;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 f = __bfloat1622float2(pairs[h]);
            ma     = fmaxf(ma, fmaxf(fabsf(f.x), fabsf(f.y)));
            broken = broken || !(fabsf(f.x) <= 3.402823466e38F) ||
                     !(fabsf(f.y) <= 3.402823466e38F);
        }
        unsigned any_bad = broken ? 1U : 0U;
        const unsigned active = __activemask();
#pragma unroll
        for (int offset = 1; offset < kLanes; offset <<= 1) {
            ma      = fmaxf(ma, __shfl_xor_sync(active, ma, offset));
            any_bad |= __shfl_xor_sync(active, any_bad, offset);
        }
        if ((unit % kLanes) == 0) {
            const int group = unit / kLanes;
            smax[group]      = ma;
            if (any_bad != 0U) { atomicOr(bad, 1); }
        }
    }
    __syncthreads();

    const bool column_bad = *bad != 0;
    A8Meta* row_meta       = meta + static_cast<std::size_t>(token) * groups;
    std::int8_t* row_codes = codes + static_cast<std::size_t>(token) * k;
    for (int unit = tid; unit < units; unit += static_cast<int>(blockDim.x)) {
        const uint4 raw = *reinterpret_cast<const uint4*>(column + unit * 8);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float v[8];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 f = __bfloat1622float2(pairs[h]);
            v[2 * h]       = f.x;
            v[2 * h + 1]   = f.y;
        }
        const int group = unit / kLanes;
        const float largest = smax[group];
        float s = largest > 0.0F ? __fdiv_rn(largest, 127.0F) : 1.0F;
        s = __uint_as_float(__float_as_uint(s) & 0xFFFFFFFCu);
        if (column_bad) { s = __uint_as_float(0x7FC00000u); }
        const float inv = __frcp_rn(s);
        unsigned lo = 0U, hi = 0U;
        int sum = 0;
        if (!column_bad) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int e0 = static_cast<int>(fminf(fmaxf(rintf(v[2 * b] * inv), -127.0F), 127.0F));
                const int e1 = static_cast<int>(fminf(fmaxf(rintf(v[2 * b + 1] * inv), -127.0F), 127.0F));
                sum += e0 + e1;
                // Natural K order (unlike the 31B kernel's [even|odd] chunk permutation): the B
                // fragment loads read four consecutive K values of one column.
                if (b < 2) {
                    lo |= (static_cast<unsigned>(e0) & 0xFFu) << (16 * b);
                    lo |= (static_cast<unsigned>(e1) & 0xFFu) << (16 * b + 8);
                } else {
                    hi |= (static_cast<unsigned>(e0) & 0xFFu) << (16 * (b - 2));
                    hi |= (static_cast<unsigned>(e1) & 0xFFu) << (16 * (b - 2) + 8);
                }
            }
        }
        const unsigned active = __activemask();
#pragma unroll
        for (int offset = 1; offset < kLanes; offset <<= 1) {
            sum += __shfl_xor_sync(active, sum, offset);
        }
        *reinterpret_cast<unsigned*>(row_codes + unit * 8)     = lo;
        *reinterpret_cast<unsigned*>(row_codes + unit * 8 + 4) = hi;
        if ((unit % kLanes) == 0) { row_meta[group] = A8Meta{s, sum}; }
    }
}

// gate/up of one bucket chunk: four 16-row groups, and each 16-pair n-tile pair of a row group is
// one pair-half warp. PairsPerTile is 32 (two pair-half warps per row group, 256 threads, the
// proven control) or 64 (four, 512 threads); every warp still owns two m16n8 n-tiles and both
// matrices, so the accumulator footprint, the staged byte expressions and the ascending fold are
// independent of the tile width. The grid's fastest axis is the pair split (blockIdx.x), then the
// row block (y) and the expert (z), so the kA8PairSplit CTAs that stream one expert's row
// block are adjacent in launch order and share the same L2 residency window.
template <int G, int Bits, GateFunction Gate, int PairsPerTile>
__global__ __launch_bounds__(32 * kA8RowGroups * (PairsPerTile / 16),
                             PairsPerTile == kA8GatePairsMin ? 4 : 2)
void grouped_a8_gate_up_kernel(
    Expert expert0, Expert bank0, std::uint64_t record_stride,
    const std::int8_t* __restrict__ act_codes, const A8Meta* __restrict__ act_meta,
    std::uint16_t* __restrict__ middle, const std::int32_t* __restrict__ group_offsets,
    const std::int32_t* __restrict__ group_pairs,
    const std::int32_t* __restrict__ column_error, std::int32_t rows, std::int32_t k,
    std::int32_t slots, const std::int32_t* __restrict__ frame_table,
    const std::int32_t* __restrict__ bank_slots,
    const std::int32_t* __restrict__ expert_order) {
    constexpr int kSteps = G / 32;
    constexpr int kOffset = Bits == 5 ? 16 : 8;
    static_assert(PairsPerTile == kA8GatePairsMin || PairsPerTile == kA8GatePairsMax,
                  "the grouped gate/up tile is the 32- or 64-pair geometry");
    constexpr int kWarpsPerRow = PairsPerTile / 16; // one pair-half warp per 16 pairs
    constexpr int kNTilesLocal = 2;                 // an m16n8 n-tile pair per warp
    static_assert(kWarpsPerRow * kNTilesLocal * 8 == PairsPerTile, "two n-tiles per warp");
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int id = lane >> 2, quarter = lane & 3;
    const int row_group = warp / kWarpsPerRow;
    const int nt_base   = (warp % kWarpsPerRow) * kNTilesLocal;
    const int row_base  = static_cast<int>(blockIdx.y) * kA8RowsPerCta + row_group * 16;
    int expert_id = static_cast<int>(blockIdx.z);
    if constexpr (G == 64 && Bits == 4 && PairsPerTile == kA8GatePairsMax) {
        if (expert_order != nullptr) { expert_id = static_cast<int>(expert_order[blockIdx.z]); }
    }
    const std::int32_t begin = group_offsets[expert_id];
    const std::int32_t end   = group_offsets[expert_id + 1];
    if (begin == end) { return; }
    const BucketRecord bucket =
        resolve_bucket(expert0, bank0, record_stride, frame_table, bank_slots,
                       static_cast<std::uint32_t>(expert_id));
    if (!bucket.valid) { return; }
    const Expert& expert = bucket.expert;
    const int groups = k / G;
    const int chunks = (end - begin + PairsPerTile - 1) / PairsPerTile;
    const int a_row0 = min(row_base + id, rows - 1);
    const int a_row1 = min(row_base + id + 8, rows - 1);

    // The bucket lists the routed pairs in scan order, so bucket position != pair index: stage the
    // chunk's real pair indices once, then read the activation row and write the destination through
    // them (the A16 route's mapping). `s_pair` is -1 past the bucket's end.
    __shared__ int s_pair[PairsPerTile];
    __shared__ int s_error[PairsPerTile];
    // One cooperative copy of each logical group's gate/up operands (see a8_stage_gate_up). The
    // fixed row stride is sized for the widest staged group (G = 64); G > 64 keeps the direct path.
    __shared__ __align__(16) std::uint8_t s_codes[kA8Stages][2][kA8RowsPerCta][kA8CodeRowMax];
    __shared__ std::uint8_t
        s_high[kA8Stages][2][kA8RowsPerCta][Bits == 5 ? kA8HighRowMax : 1];
    __shared__ A8Meta s_meta[kA8Stages][PairsPerTile];
    __shared__ std::uint32_t s_scale[kA8Stages][2][kA8RowsPerCta];
    constexpr bool kStagedOperands = G <= 64;
    const int row_origin = static_cast<int>(blockIdx.y) * kA8RowsPerCta;
    const int srow0      = a_row0 - row_origin;
    const int srow1      = a_row1 - row_origin;
    for (int chunk = static_cast<int>(blockIdx.x); chunk < chunks; chunk += kA8PairSplit) {
        const std::int32_t chunk_begin = begin + chunk * PairsPerTile;
        if (threadIdx.x < PairsPerTile) {
            const int index = static_cast<int>(threadIdx.x);
            const std::int32_t bucket_pair = chunk_begin + index;
            const int pair = bucket_pair < end ? group_pairs[bucket_pair] : -1;
            s_pair[index]  = pair;
            s_error[index] = pair >= 0 && column_error[pair / slots] != 0 ? 1 : 0;
        }
        __syncthreads();
        const std::int8_t* b_codes[kNTilesLocal];
#pragma unroll
        for (int nt = 0; nt < kNTilesLocal; ++nt) {
            const int pair = max(s_pair[(nt_base + nt) * 8 + id], 0);
            // The x quantizer writes one row per COLUMN; the (column, slot) pairs of a column share it.
            b_codes[nt] = act_codes + static_cast<std::size_t>(pair / slots) * k;
        }
        if constexpr (kStagedOperands) {
            a8_stage_gate_up<G, Bits, PairsPerTile>(
                expert, 0, rows, row_origin, &s_codes[0][0][0][0], &s_high[0][0][0][0],
                s_meta[0], &s_scale[0][0][0], act_meta, s_pair, slots, groups);
            __pipeline_commit();
        }
        float run_gate[kNTilesLocal][4] = {};
        float run_up[kNTilesLocal][4]   = {};
        for (int g = 0; g < groups; ++g) {
            [[maybe_unused]] int stage = 0;
            if constexpr (kStagedOperands) {
                stage = g & (kA8Stages - 1);
                if (g + 1 < groups) {
                    a8_stage_gate_up<G, Bits, PairsPerTile>(
                        expert, g + 1, rows, row_origin, &s_codes[1 - stage][0][0][0],
                        &s_high[1 - stage][0][0][0], s_meta[1 - stage],
                        &s_scale[1 - stage][0][0], act_meta, s_pair, slots, groups);
                    __pipeline_commit();
                    __pipeline_wait_prior(1);
                } else {
                    __pipeline_wait_prior(0);
                }
                __syncthreads();
            }
            int dot_gate[kNTilesLocal][4] = {};
            int dot_up[kNTilesLocal][4]   = {};
#pragma unroll
            for (int step = 0; step < kSteps; ++step) {
                const int ko = (g * kSteps + step) * 32 + quarter * 4;
                unsigned ag[4], au[4];
                if constexpr (kStagedOperands) {
                    const int ko_local = step * 32 + quarter * 4;
                    const std::uint8_t* ghigh0 = nullptr;
                    const std::uint8_t* ghigh1 = nullptr;
                    const std::uint8_t* uhigh0 = nullptr;
                    const std::uint8_t* uhigh1 = nullptr;
                    if constexpr (Bits == 5) {
                        ghigh0 = &s_high[stage][0][srow0][0];
                        ghigh1 = &s_high[stage][0][srow1][0];
                        uhigh0 = &s_high[stage][1][srow0][0];
                        uhigh1 = &s_high[stage][1][srow1][0];
                    }
                    a8_load_a_staged<Bits>(&s_codes[stage][0][srow0][0],
                                           &s_codes[stage][0][srow1][0], ghigh0, ghigh1,
                                           ko_local, ag);
                    a8_load_a_staged<Bits>(&s_codes[stage][1][srow0][0],
                                           &s_codes[stage][1][srow1][0], uhigh0, uhigh1,
                                           ko_local, au);
                } else {
                    a8_load_a<Bits>(expert.gate, a_row0, a_row1, ko, ag);
                    a8_load_a<Bits>(expert.up, a_row0, a_row1, ko, au);
                }
#pragma unroll
                for (int nt = 0; nt < kNTilesLocal; ++nt) {
                    const unsigned b0 =
                        *reinterpret_cast<const unsigned*>(b_codes[nt] + ko);
                    const unsigned b1 =
                        *reinterpret_cast<const unsigned*>(b_codes[nt] + ko + 16);
                    mma_u8s8_k32(dot_gate[nt][0], dot_gate[nt][1], dot_gate[nt][2],
                                 dot_gate[nt][3], ag[0], ag[1], ag[2], ag[3], b0, b1);
                    mma_u8s8_k32(dot_up[nt][0], dot_up[nt][1], dot_up[nt][2], dot_up[nt][3],
                                 au[0], au[1], au[2], au[3], b0, b1);
                }
            }
            for (int nt = 0; nt < kNTilesLocal; ++nt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = row_base + id + h * 8;
                    if (row >= rows) { continue; }
                    std::uint16_t gate_scale_word;
                    std::uint16_t up_scale_word;
                    if constexpr (kStagedOperands) {
                        gate_scale_word = *reinterpret_cast<const std::uint16_t*>(
                            &s_scale[stage][0][row - row_origin]);
                        up_scale_word = *reinterpret_cast<const std::uint16_t*>(
                            &s_scale[stage][1][row - row_origin]);
                    } else {
                        gate_scale_word = *reinterpret_cast<const std::uint16_t*>(
                            expert.gate.scales + static_cast<std::size_t>(row) *
                                                     expert.gate.scale_row_bytes +
                            static_cast<std::size_t>(g) * 2);
                        up_scale_word = *reinterpret_cast<const std::uint16_t*>(
                            expert.up.scales + static_cast<std::size_t>(row) *
                                                   expert.up.scale_row_bytes +
                            static_cast<std::size_t>(g) * 2);
                    }
                    const float gate_scale = __half2float(__ushort_as_half(gate_scale_word));
                    const float up_scale   = __half2float(__ushort_as_half(up_scale_word));
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int pair = s_pair[(nt_base + nt) * 8 + 2 * quarter + c];
                        if (pair < 0) { continue; }
                        A8Meta meta;
                        if constexpr (kStagedOperands) {
                            meta = s_meta[stage][(nt_base + nt) * 8 + 2 * quarter + c];
                        } else {
                            meta = act_meta[static_cast<std::size_t>(pair / slots) * groups + g];
                        }
                        const int gate_int = dot_gate[nt][2 * h + c] - kOffset * meta.sum;
                        const int up_int   = dot_up[nt][2 * h + c] - kOffset * meta.sum;
                        const float gate_value = canon::mul_rn(
                            canon::mul_rn(__int2float_rn(gate_int), meta.scale), gate_scale);
                        const float up_value = canon::mul_rn(
                            canon::mul_rn(__int2float_rn(up_int), meta.scale), up_scale);
                        run_gate[nt][2 * h + c] =
                            canon::add_rn(run_gate[nt][2 * h + c], gate_value);
                        run_up[nt][2 * h + c] = canon::add_rn(run_up[nt][2 * h + c], up_value);
                    }
                }
            }
            if constexpr (kStagedOperands) {
                __syncthreads(); // this group's staged bytes are consumed before its stage refills
            }
        }
        for (int nt = 0; nt < kNTilesLocal; ++nt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = row_base + id + h * 8;
                if (row >= rows) { continue; }
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int slot = (nt_base + nt) * 8 + 2 * quarter + c;
                    const int pair = s_pair[slot];
                    if (pair < 0) { continue; }
                    middle[static_cast<std::size_t>(pair) * rows + row] =
                        s_error[slot] != 0
                            ? 0x7FC0U
                            : canon::gate_mul_bf16<Gate>(
                                  canon::f32_to_bf16_rn(run_gate[nt][2 * h + c]),
                                  canon::f32_to_bf16_rn(run_up[nt][2 * h + c]));
                }
            }
        }
        __syncthreads();
    }
}

// Persistent wide-call gate/up (upstream wide_expert_a8's schedule, our arithmetic): a fixed grid
// of CTAs pulls (expert, chunk) work items from an atomic counter (dynamic tiles) and runs the
// stock grouped gate/up math unchanged, so every output is the grouped kernel's bits. Each item
// stages its 16 pairs' per-group activation slices and A8Meta through a three-stage cp.async
// pipeline (the activations stay hot across the item's row blocks; the weight fragments are read
// exactly as the grouped kernel reads them). Work decomposition and the per-group fold order are
// value-neutral: every (row, pair) output sees the same operands in the same order as today.
struct WideStaging {
    static constexpr int kStages = 3;
    static constexpr int kSliceBytes(int group) { return kA8PairsPerTile * group; }
    static constexpr int kMetaBytes = kA8PairsPerTile * static_cast<int>(sizeof(A8Meta));
    static constexpr int kPairBytes = kA8PairsPerTile * static_cast<int>(sizeof(int));
    static constexpr int kSharedBytes(int group) {
        return kStages * (kSliceBytes(group) + kMetaBytes) + 2 * kPairBytes + 16;
    }
};

template <int G>
__device__ __forceinline__ void wide_prefetch(const std::int8_t* __restrict__ act_codes,
                                              const A8Meta* __restrict__ act_meta,
                                              const int* s_pair, int group,
                                              int slots, int groups, int k, std::int8_t* codes_stage,
                                              A8Meta* meta_stage) {
    // 16 pairs x G code bytes, then 16 A8Meta words (the x quantizer writes one meta row per
    // COLUMN: meta[(pair / slots) * groups + group]). G is a multiple of 16, so the group slice of
    // a row is a run of 16-byte chunks: chunk t of pair i is handled by thread t.
    const int chunk = static_cast<int>(threadIdx.x);
#pragma unroll
    for (int i = 0; i < kA8PairsPerTile; ++i) {
        const int pair = s_pair[i];
        if (pair >= 0 && chunk < G / 16) {
            // The x quantizer writes one code row per COLUMN; the (column, slot) pairs share it.
            __pipeline_memcpy_async(codes_stage + i * G + chunk * 16,
                                    act_codes + static_cast<std::size_t>(pair / slots) * k +
                                        group * G + chunk * 16, 16);
        }
        if (pair >= 0 && chunk == i) {
            __pipeline_memcpy_async(meta_stage + i,
                                    act_meta + static_cast<std::size_t>(pair / slots) * groups + group,
                                    sizeof(A8Meta));
        }
    }
}

template <int G, int Bits, GateFunction Gate>
__global__ __launch_bounds__(kA8Threads) void grouped_a8_wide_gate_up_kernel(
    Expert expert0, Expert bank0, std::uint64_t record_stride,
    const std::int8_t* __restrict__ act_codes, const A8Meta* __restrict__ act_meta,
    std::uint16_t* __restrict__ middle, const std::int32_t* __restrict__ group_offsets,
    const std::int32_t* __restrict__ group_pairs, const std::int32_t* __restrict__ chunk_prefix,
    std::int32_t* __restrict__ work_counter, const std::int32_t* __restrict__ column_error,
    std::int32_t rows, std::int32_t k, std::int32_t experts, std::int32_t slots,
    const std::int32_t* __restrict__ frame_table, const std::int32_t* __restrict__ bank_slots) {
    constexpr int kSteps  = G / 32;
    constexpr int kOffset = Bits == 5 ? 16 : 8;
    constexpr int kStages = WideStaging::kStages;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int id = lane >> 2, quarter = lane & 3;
    const int row_group = warp / kA8WarpsPerRow;
    const int nt_base   = (warp % kA8WarpsPerRow) * kA8NTilesLocal;
    const int groups     = k / G;
    const int row_blocks = (rows + kA8RowsPerCta - 1) / kA8RowsPerCta;
    // A work item is one (expert, pair chunk, row-block slice). Without the row slice a 2,048-column
    // chunk at N=32 leaves ~3 resident CTAs per SM (512 items on 170 SMs) and the weight stream loses
    // its memory-level parallelism; slicing the row loop keeps the item count at the N=16 value while
    // every item still reads a disjoint set of weight rows, so the bytes and the fold are unchanged.
    const int kRowSlice = (row_blocks + kA8RowGroups - 1) / kA8RowGroups;
    const int total      = chunk_prefix[experts] * kA8RowGroups;

    extern __shared__ __align__(16) unsigned char wide_shared[];
    auto* codes_stages  = reinterpret_cast<std::int8_t*>(wide_shared);
    auto* meta_stages   = reinterpret_cast<A8Meta*>(codes_stages + kStages * kA8PairsPerTile * G);
    int* s_pair         = reinterpret_cast<int*>(meta_stages + kStages * kA8PairsPerTile);
    int* s_error        = s_pair + kA8PairsPerTile;
    int* s_item         = s_error + kA8PairsPerTile;

    for (;;) {
        __syncthreads(); // every thread has read the previous item before it is replaced
        if (threadIdx.x == 0) { *s_item = atomicAdd(work_counter, 1); }
        __syncthreads();
        const int item = *s_item;
        if (item >= total) { return; }
        const int logical   = item / kA8RowGroups;
        const int row_slice = item - logical * kA8RowGroups;
        // Binary search of the owning expert in the chunk prefix (monotone, experts <= 12,288).
        int expert_id = 0;
        {
            int lo = 0, hi = static_cast<int>(experts) - 1;
            while (lo <= hi) {
                const int mid = (lo + hi) / 2;
                if (chunk_prefix[mid + 1] <= logical) { lo = mid + 1; } else { expert_id = mid; hi = mid - 1; }
            }
        }
        const int expert_id_found = expert_id;
        const std::int32_t begin = group_offsets[expert_id_found];
        const std::int32_t end   = group_offsets[expert_id_found + 1];
        const BucketRecord bucket =
            resolve_bucket(expert0, bank0, record_stride, frame_table, bank_slots,
                           static_cast<std::uint32_t>(expert_id_found));
        if (!bucket.valid || begin == end) { continue; }
        const Expert& expert = bucket.expert;
        const int chunk      = logical - chunk_prefix[expert_id_found];

        if (threadIdx.x < kA8PairsPerTile) {
            const int index          = static_cast<int>(threadIdx.x);
            const std::int32_t bucket_pair = begin + chunk * kA8PairsPerTile + index;
            const int pair = bucket_pair < end ? group_pairs[bucket_pair] : -1;
            s_pair[index]  = pair;
            s_error[index] = pair >= 0 && column_error[pair / slots] != 0 ? 1 : 0;
        }
        __syncthreads();
        const int k_stride = k;
        __pipeline_wait_prior(0);
        __syncthreads();
        const int row_begin = row_slice * kRowSlice;
        const int row_end   = min(row_blocks, row_begin + kRowSlice);
        for (int row_block = row_begin; row_block < row_end; ++row_block) {
            const int row_base = row_block * kA8RowsPerCta + row_group * 16;
            const int a_row0 = min(row_base + id, rows - 1);
            const int a_row1 = min(row_base + id + 8, rows - 1);
            // Prime the pipeline for this row block (the slices re-stream from L2).
            if (groups > 0) {
                wide_prefetch<G>(act_codes, act_meta, s_pair, 0, slots, groups, k_stride,
                                 codes_stages, meta_stages);
            }
            __pipeline_commit();
            if (groups > 1) {
                wide_prefetch<G>(act_codes, act_meta, s_pair, 1, slots, groups, k_stride,
                                 codes_stages + kA8PairsPerTile * G, meta_stages + kA8PairsPerTile);
            }
            __pipeline_commit();
            float run_gate[kA8NTilesLocal][4] = {};
            float run_up[kA8NTilesLocal][4]   = {};
            for (int g = 0; g < groups; ++g) {
                const int stage = g % kStages;
                __pipeline_wait_prior(kStages - 2); // the slice of g landed; <=kStages-2 in flight
                __syncthreads();
                if (g + kStages - 1 < groups) {
                    wide_prefetch<G>(act_codes, act_meta, s_pair, g + kStages - 1, slots, groups,
                                     k_stride,
                                     codes_stages + (g + kStages - 1) % kStages * kA8PairsPerTile * G,
                                     meta_stages + (g + kStages - 1) % kStages * kA8PairsPerTile);
                }
                __pipeline_commit();
                const std::int8_t* codes_stage = codes_stages + stage * kA8PairsPerTile * G;
                const A8Meta* meta_stage = meta_stages + stage * kA8PairsPerTile;
                const std::int8_t* b_codes[kA8NTilesLocal];
#pragma unroll
                for (int nt = 0; nt < kA8NTilesLocal; ++nt) {
                    // Slot i's slice is staged at row i; an empty slot's stale row is never stored.
                    b_codes[nt] = codes_stage + ((nt_base + nt) * 8 + id) * G;
                }
                int dot_gate[kA8NTilesLocal][4] = {};
                int dot_up[kA8NTilesLocal][4]   = {};
#pragma unroll
                for (int step = 0; step < kSteps; ++step) {
                    const int ko = step * 32 + quarter * 4;
                    unsigned ag[4], au[4];
                    a8_load_a<Bits>(expert.gate, a_row0, a_row1, g * G / 32 * 32 + ko, ag);
                    a8_load_a<Bits>(expert.up, a_row0, a_row1, g * G / 32 * 32 + ko, au);
#pragma unroll
                    for (int nt = 0; nt < kA8NTilesLocal; ++nt) {
                        const unsigned b0 = *reinterpret_cast<const unsigned*>(b_codes[nt] + ko);
                        const unsigned b1 = *reinterpret_cast<const unsigned*>(b_codes[nt] + ko + 16);
                        mma_u8s8_k32(dot_gate[nt][0], dot_gate[nt][1], dot_gate[nt][2],
                                     dot_gate[nt][3], ag[0], ag[1], ag[2], ag[3], b0, b1);
                        mma_u8s8_k32(dot_up[nt][0], dot_up[nt][1], dot_up[nt][2], dot_up[nt][3],
                                     au[0], au[1], au[2], au[3], b0, b1);
                    }
                }
                for (int nt = 0; nt < kA8NTilesLocal; ++nt) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int row = row_base + id + h * 8;
                        if (row >= rows) { continue; }
                        const std::uint16_t gate_scale_word = *reinterpret_cast<const std::uint16_t*>(
                            expert.gate.scales + static_cast<std::size_t>(row) *
                                                    expert.gate.scale_row_bytes +
                            static_cast<std::size_t>(g) * 2);
                        const std::uint16_t up_scale_word = *reinterpret_cast<const std::uint16_t*>(
                            expert.up.scales + static_cast<std::size_t>(row) *
                                                  expert.up.scale_row_bytes +
                            static_cast<std::size_t>(g) * 2);
                        const float gate_scale = __half2float(__ushort_as_half(gate_scale_word));
                        const float up_scale   = __half2float(__ushort_as_half(up_scale_word));
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int slot = (nt_base + nt) * 8 + 2 * quarter + c;
                            const int pair = s_pair[slot];
                            if (pair < 0) { continue; }
                            const A8Meta meta = meta_stage[slot];
                            const int gate_int = dot_gate[nt][2 * h + c] - kOffset * meta.sum;
                            const int up_int   = dot_up[nt][2 * h + c] - kOffset * meta.sum;
                            const float gate_value = canon::mul_rn(
                                canon::mul_rn(__int2float_rn(gate_int), meta.scale), gate_scale);
                            const float up_value = canon::mul_rn(
                                canon::mul_rn(__int2float_rn(up_int), meta.scale), up_scale);
                            run_gate[nt][2 * h + c] =
                                canon::add_rn(run_gate[nt][2 * h + c], gate_value);
                            run_up[nt][2 * h + c] = canon::add_rn(run_up[nt][2 * h + c], up_value);
                        }
                    }
                }
                __syncthreads(); // the staged slice is consumed before its stage may be refilled
            }
            for (int nt = 0; nt < kA8NTilesLocal; ++nt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = row_base + id + h * 8;
                    if (row >= rows) { continue; }
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int slot = (nt_base + nt) * 8 + 2 * quarter + c;
                        const int pair = s_pair[slot];
                        if (pair < 0) { continue; }
                        middle[static_cast<std::size_t>(pair) * rows + row] =
                            s_error[slot] != 0
                                ? 0x7FC0U
                                : canon::gate_mul_bf16<Gate>(
                                      canon::f32_to_bf16_rn(run_gate[nt][2 * h + c]),
                                      canon::f32_to_bf16_rn(run_up[nt][2 * h + c]));
                    }
                }
            }
            __pipeline_wait_prior(0);
            __syncthreads();
        }
        __syncthreads(); // the pair staging of the last item precedes the next item's overwrite
    }
}

// down of one bucket chunk: the same 32-pair tile in one matrix, but four warps x four n-tiles:
// the down grid has 44 row blocks and a short K, so it already has enough CTAs, and the wider
// per-warp tile measured faster than the eight-warp pair-split layout in the engine.
constexpr int kA8DownThreads = 128;
template <int G, int Bits, bool Ordered = false>
__global__ __launch_bounds__(kA8DownThreads) void grouped_a8_down_kernel(
    Expert expert0, Expert bank0, std::uint64_t record_stride,
    const std::int8_t* __restrict__ act_codes, const A8Meta* __restrict__ act_meta,
    std::uint16_t* __restrict__ outputs, const std::int32_t* __restrict__ group_offsets,
    const std::int32_t* __restrict__ group_pairs,
    const std::int32_t* __restrict__ column_error, std::int32_t rows, std::int32_t k,
    std::int32_t slots, const std::int32_t* __restrict__ frame_table,
    const std::int32_t* __restrict__ bank_slots,
    const std::int32_t* __restrict__ expert_order) {
    constexpr int kSteps = G / 32;
    constexpr int kOffset = Bits == 5 ? 16 : 8;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int id = lane >> 2, quarter = lane & 3;
    const int row_base  = static_cast<int>(blockIdx.y) * kA8RowsPerCta + warp * 16;
    int expert_id = static_cast<int>(blockIdx.z);
    if constexpr (Ordered) {
        if (expert_order != nullptr) { expert_id = static_cast<int>(expert_order[blockIdx.z]); }
    }
    const std::int32_t begin = group_offsets[expert_id];
    const std::int32_t end   = group_offsets[expert_id + 1];
    if (begin == end) { return; }
    const BucketRecord bucket =
        resolve_bucket(expert0, bank0, record_stride, frame_table, bank_slots,
                       static_cast<std::uint32_t>(expert_id));
    if (!bucket.valid) { return; }
    const Expert& expert = bucket.expert;
    const int groups = k / G;
    const int chunks = (end - begin + kA8PairsPerTile - 1) / kA8PairsPerTile;
    const int a_row0 = min(row_base + id, rows - 1);
    const int a_row1 = min(row_base + id + 8, rows - 1);
    __shared__ int s_pair[kA8PairsPerTile];
    __shared__ int s_error[kA8PairsPerTile];
    for (int chunk = static_cast<int>(blockIdx.x); chunk < chunks; chunk += kA8PairSplit) {
        const std::int32_t chunk_begin = begin + chunk * kA8PairsPerTile;
        if (threadIdx.x < kA8PairsPerTile) {
            const int index = static_cast<int>(threadIdx.x);
            const std::int32_t bucket_pair = chunk_begin + index;
            const int pair = bucket_pair < end ? group_pairs[bucket_pair] : -1;
            s_pair[index]  = pair;
            s_error[index] = pair >= 0 && column_error[pair / slots] != 0 ? 1 : 0;
        }
        __syncthreads();
        const std::int8_t* b_codes[kA8NTiles];
#pragma unroll
        for (int nt = 0; nt < kA8NTiles; ++nt) {
            const int pair = max(s_pair[nt * 8 + id], 0);
            b_codes[nt] = act_codes + static_cast<std::size_t>(pair) * k;
        }
        float run[kA8NTiles][4] = {};
        // Only the pinned 64-group 4-bit down instantiation takes the early, de-duplicated
        // scale/meta schedule: it keeps 7 CTAs/SM (REG 72). The 5-bit and 32-group
        // instantiations measured higher register pressure (REG 80/79, 6 CTAs/SM), and the
        // 5-bit 64-group probe regressed under skewed buckets, so they keep the baseline
        // per-consumer reads unchanged.
        constexpr bool kHoistScales = G == 64 && Bits == 4;
        for (int g = 0; g < groups; ++g) {
            std::uint16_t scale_word[2] = {0U, 0U};
            if constexpr (kHoistScales) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = row_base + id + h * 8;
                    if (row < rows) {
                        scale_word[h] = *reinterpret_cast<const std::uint16_t*>(
                            expert.down.scales + static_cast<std::size_t>(row) *
                                                     expert.down.scale_row_bytes +
                            static_cast<std::size_t>(g) * 2);
                    }
                }
            }
            int dot[kA8NTiles][4] = {};
#pragma unroll
            for (int step = 0; step < kSteps; ++step) {
                const int ko = (g * kSteps + step) * 32 + quarter * 4;
                unsigned ad[4];
                a8_load_a<Bits>(expert.down, a_row0, a_row1, ko, ad);
#pragma unroll
                for (int nt = 0; nt < kA8NTiles; ++nt) {
                    const unsigned b0 =
                        *reinterpret_cast<const unsigned*>(b_codes[nt] + ko);
                    const unsigned b1 =
                        *reinterpret_cast<const unsigned*>(b_codes[nt] + ko + 16);
                    mma_u8s8_k32(dot[nt][0], dot[nt][1], dot[nt][2], dot[nt][3],
                                 ad[0], ad[1], ad[2], ad[3], b0, b1);
                }
            }
            for (int nt = 0; nt < kA8NTiles; ++nt) {
                A8Meta meta[2];
                if constexpr (kHoistScales) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int pair = s_pair[nt * 8 + 2 * quarter + c];
                        if (pair >= 0) {
                            meta[c] = act_meta[static_cast<std::size_t>(pair) * groups + g];
                        }
                    }
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = row_base + id + h * 8;
                    if (row >= rows) { continue; }
                    float weight_scale;
                    if constexpr (kHoistScales) {
                        weight_scale = __half2float(__ushort_as_half(scale_word[h]));
                    } else {
                        const std::uint16_t scale_half = *reinterpret_cast<const std::uint16_t*>(
                            expert.down.scales + static_cast<std::size_t>(row) *
                                                     expert.down.scale_row_bytes +
                            static_cast<std::size_t>(g) * 2);
                        weight_scale = __half2float(__ushort_as_half(scale_half));
                    }
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int pair = s_pair[nt * 8 + 2 * quarter + c];
                        if (pair < 0) { continue; }
                        A8Meta value_meta;
                        if constexpr (kHoistScales) {
                            value_meta = meta[c];
                        } else {
                            value_meta =
                                act_meta[static_cast<std::size_t>(pair) * groups + g];
                        }
                        const int value_int = dot[nt][2 * h + c] - kOffset * value_meta.sum;
                        const float value =
                            canon::mul_rn(canon::mul_rn(__int2float_rn(value_int),
                                                        value_meta.scale),
                                          weight_scale);
                        run[nt][2 * h + c] = canon::add_rn(run[nt][2 * h + c], value);
                    }
                }
            }
        }
        for (int nt = 0; nt < kA8NTiles; ++nt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = row_base + id + h * 8;
                if (row >= rows) { continue; }
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int slot = nt * 8 + 2 * quarter + c;
                    const int pair = s_pair[slot];
                    if (pair < 0) { continue; }
                    outputs[static_cast<std::size_t>(pair) * rows + row] =
                        s_error[slot] != 0 ? 0x7FC0U
                                           : canon::f32_to_bf16_rn(run[nt][2 * h + c]);
                }
            }
        }
        __syncthreads();
    }
}

template <int G>
void a8_quantize_launch(const std::uint16_t* values, std::int8_t* codes, A8Meta* meta,
                        std::int32_t tokens, std::int32_t k, cudaStream_t stream) {
    const int groups = k / G;
    a8_quantize_kernel<G><<<static_cast<unsigned>(tokens), kA8QuantThreads,
                            static_cast<std::size_t>(groups + 1) * sizeof(int), stream>>>(
        values, codes, meta, k);
    CUDA_CHECK(cudaGetLastError());
}

template <int G, int Bits, GateFunction Gate>
void a8_pair_launch(const Expert& expert0, const Expert& bank0, std::uint64_t record_stride,
                    std::uint32_t experts, const std::uint32_t* ids, std::int32_t* column_error,
                    const std::uint16_t* expert_input, std::int32_t columns, std::int32_t slots,
                    const DispatchScratch& scratch, const GroupScratch& group, cudaStream_t stream,
                    const std::int32_t* frame_table, const std::int32_t* bank_slots,
                    bool wide_kernel) {
    core::graph_timing_mark_custom(core::GraphPhase::kExpertActivationQuantize, true, stream);
    a8_quantize_launch<G>(expert_input, scratch.x_a8_codes, scratch.x_a8_meta, columns,
                          expert0.gate.k, stream);
    core::graph_timing_mark_custom(core::GraphPhase::kExpertActivationQuantize, false, stream);
    core::graph_timing_mark_custom(core::GraphPhase::kExpertRoute, true, stream);
    // Resident 128-expert top-8 Q4G64 calls on the 64-pair gate/up geometry launch their expert
    // CTAs in descending valid bucket order. `group.chunks` is dead on this non-wide path (the wide
    // persistent route owns it as its chunk prefix), is per BlockWorkspace, and is read by the two
    // kernels only after this route CTA on the same stream. Any other format, tile geometry, width,
    // tier or a caller without that scratch keeps the identity order.
    const bool hot_expert_order =
        !wide_kernel && frame_table == nullptr && bank_slots == nullptr && experts == 128 &&
        slots == 8 && expert0.gate.group_size == 64 && expert0.gate.bits == 4 &&
        expert0.down.group_size == 64 && expert0.down.bits == 4 && group.chunks != nullptr &&
        static_cast<std::int64_t>(columns) * slots >=
            static_cast<std::int64_t>(kA8GatePairsMax) * experts;
    const std::int32_t* expert_order = hot_expert_order ? group.chunks : nullptr;
    std::int32_t* order_buffer = hot_expert_order ? group.chunks : nullptr;
    grouped_route_kernel<<<1, kGroupedThreads, static_cast<std::size_t>(experts) * sizeof(int),
                           stream>>>(ids, column_error, experts, columns, slots, group.offsets,
                                     group.pairs, frame_table, bank_slots,
                                     wide_kernel ? group.chunks : nullptr,
                                     wide_kernel ? group.work : nullptr, order_buffer);
    CUDA_CHECK(cudaGetLastError());
    const unsigned pairs = static_cast<unsigned>(columns * slots);
    grouped_invalid_kernel<<<pairs, kGroupedThreads, 0, stream>>>(
        ids, experts, expert0.gate.rows, expert0.down.rows, scratch.middle, scratch.expert_outputs,
        frame_table, bank_slots);
    CUDA_CHECK(cudaGetLastError());
    core::graph_timing_mark_custom(core::GraphPhase::kExpertRoute, false, stream);

    const unsigned gate_blocks = static_cast<unsigned>((expert0.gate.rows + kA8RowsPerCta - 1) /
                                                       kA8RowsPerCta);
    core::graph_timing_mark_custom(core::GraphPhase::kExpertGateUp, true, stream);
    if (wide_kernel) {
        // The persistent wide schedule: one occupancy-sized wave of CTAs pulling (expert, chunk)
        // items. The shared footprint depends only on the group size, so the wave is per-G.
        auto wide_launch = [&]<int WG>() {
            constexpr int kShared = WideStaging::kSharedBytes(WG);
            static const int wave = [=] {
                int device = 0, sms = 1, per_sm = 1;
                cudaGetDevice(&device);
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
                cudaFuncSetAttribute(grouped_a8_wide_gate_up_kernel<WG, Bits, Gate>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, kShared);
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &per_sm, grouped_a8_wide_gate_up_kernel<WG, Bits, Gate>, kA8Threads, kShared);
                return sms * (per_sm > 0 ? per_sm : 1);
            }();
            grouped_a8_wide_gate_up_kernel<WG, Bits, Gate>
                <<<wave, kA8Threads, kShared, stream>>>(
                    expert0, bank0, record_stride, scratch.x_a8_codes, scratch.x_a8_meta,
                    scratch.middle, group.offsets, group.pairs, group.chunks, group.work,
                    column_error, expert0.gate.rows, expert0.gate.k,
                    static_cast<std::int32_t>(experts), slots, frame_table, bank_slots);
            CUDA_CHECK(cudaGetLastError());
        };
        wide_launch.template operator()<G>();
        // fall through to the shared down path below
    } else {
        // Geometry selector: the 64-pair tile is only occupied when an expert's mean bucket holds at
        // least one full tile, because a CTA whose bucket is shorter than the tile leaves its extra
        // pair-half warps idle (the row blocks and the grid are the same in both geometries). A
        // 2,048-column prefill chunk over a 128-expert bank routes ~128 pairs per bucket and takes
        // the wide tile; 512-column tails do not. Skewed routing is measured on both sides.
        const std::int64_t tile_pairs = static_cast<std::int64_t>(columns) * slots;
        const std::int64_t mean_bucket =
            static_cast<std::int64_t>(kA8GatePairsMax) * static_cast<std::int64_t>(experts);
        // The wider tile pays only where the group's weight bytes are staged once per CTA: at G > 64
        // the kernel reads the A operands directly, so extra pair-half warps would only duplicate
        // those requests. Those formats keep the 32-pair geometry.
        const bool wide_pairs = G <= 64 && tile_pairs >= mean_bucket;
        const auto gate_launch = [&]<int P>() {
            grouped_a8_gate_up_kernel<G, Bits, Gate, P>
                <<<dim3(kA8PairSplit, gate_blocks, experts), 32 * kA8RowGroups * (P / 16), 0,
                   stream>>>(expert0, bank0, record_stride, scratch.x_a8_codes, scratch.x_a8_meta,
                             scratch.middle, group.offsets, group.pairs, column_error,
                             expert0.gate.rows, expert0.gate.k, slots, frame_table, bank_slots,
                             expert_order);
            CUDA_CHECK(cudaGetLastError());
        };
        if (wide_pairs) {
            gate_launch.template operator()<kA8GatePairsMax>();
        } else {
            gate_launch.template operator()<kA8GatePairsMin>();
        }
    }
    core::graph_timing_mark_custom(core::GraphPhase::kExpertGateUp, false, stream);

    // The middle carries one activation per pair; quantize at the down matrix's own group size.
    core::graph_timing_mark_custom(core::GraphPhase::kExpertMiddleEncode, true, stream);
    const auto middle_quantize = [&]<int DG>() {
        a8_quantize_launch<DG>(scratch.middle, scratch.middle_a8_codes, scratch.middle_a8_meta,
                               columns * slots, expert0.down.k, stream);
    };
    if (expert0.down.group_size == 32) {
        middle_quantize.template operator()<32>();
    } else {
        middle_quantize.template operator()<64>();
    }
    core::graph_timing_mark_custom(core::GraphPhase::kExpertMiddleEncode, false, stream);
    const unsigned down_blocks = static_cast<unsigned>((expert0.down.rows + kA8RowsPerCta - 1) /
                                                       kA8RowsPerCta);
    core::graph_timing_mark_custom(core::GraphPhase::kExpertDown, true, stream);
    const auto down_launch = [&]<int DG, int DBits, bool Ordered>() {
        grouped_a8_down_kernel<DG, DBits, Ordered>
            <<<dim3(kA8PairSplit, down_blocks, experts), kA8DownThreads, 0, stream>>>(
                expert0, bank0, record_stride, scratch.middle_a8_codes, scratch.middle_a8_meta,
                scratch.expert_outputs, group.offsets, group.pairs, column_error, expert0.down.rows,
                expert0.down.k, slots, frame_table, bank_slots, expert_order);
        CUDA_CHECK(cudaGetLastError());
    };
    if (expert0.down.group_size == 32 && expert0.down.bits == 4) {
        down_launch.template operator()<32, 4, false>();
    } else if (expert0.down.group_size == 32) {
        down_launch.template operator()<32, 5, false>();
    } else if (expert0.down.bits == 4) {
        if (expert_order != nullptr) {
            down_launch.template operator()<64, 4, true>();
        } else {
            down_launch.template operator()<64, 4, false>();
        }
    } else {
        down_launch.template operator()<64, 5, false>();
    }
    core::graph_timing_mark_custom(core::GraphPhase::kExpertDown, false, stream);
}

template <GateFunction Gate>
void a8_gate_launch(const Expert& expert0, const Expert& bank0, std::uint64_t record_stride,
                    std::uint32_t experts, const std::uint32_t* ids, std::int32_t* column_error,
                    const std::uint16_t* expert_input, std::int32_t columns, std::int32_t slots,
                    const DispatchScratch& scratch, const GroupScratch& group, cudaStream_t stream,
                    const std::int32_t* frame_table, const std::int32_t* bank_slots,
                    bool wide_kernel) {
    const auto gate_format = std::pair<std::int32_t, std::int32_t>{expert0.gate.group_size,
                                                                   expert0.gate.bits};
    if (gate_format == std::pair<std::int32_t, std::int32_t>{32, 4}) {
        a8_pair_launch<32, 4, Gate>(expert0, bank0, record_stride, experts, ids, column_error,
                                    expert_input, columns, slots, scratch, group, stream,
                                    frame_table, bank_slots, wide_kernel);
    } else if (gate_format == std::pair<std::int32_t, std::int32_t>{32, 5}) {
        a8_pair_launch<32, 5, Gate>(expert0, bank0, record_stride, experts, ids, column_error,
                                    expert_input, columns, slots, scratch, group, stream,
                                    frame_table, bank_slots, wide_kernel);
    } else if (gate_format == std::pair<std::int32_t, std::int32_t>{64, 4}) {
        a8_pair_launch<64, 4, Gate>(expert0, bank0, record_stride, experts, ids, column_error,
                                    expert_input, columns, slots, scratch, group, stream,
                                    frame_table, bank_slots, wide_kernel);
    } else if (gate_format == std::pair<std::int32_t, std::int32_t>{64, 5}) {
        a8_pair_launch<64, 5, Gate>(expert0, bank0, record_stride, experts, ids, column_error,
                                    expert_input, columns, slots, scratch, group, stream,
                                    frame_table, bank_slots, wide_kernel);
    } else if (gate_format == std::pair<std::int32_t, std::int32_t>{128, 4}) {
        a8_pair_launch<128, 4, Gate>(expert0, bank0, record_stride, experts, ids, column_error,
                                     expert_input, columns, slots, scratch, group, stream,
                                     frame_table, bank_slots, wide_kernel);
    } else if (gate_format == std::pair<std::int32_t, std::int32_t>{256, 4}) {
        a8_pair_launch<256, 4, Gate>(expert0, bank0, record_stride, experts, ids, column_error,
                                     expert_input, columns, slots, scratch, group, stream,
                                     frame_table, bank_slots, wide_kernel);
    } else {
        reject("A8 expert prefill does not support this gate/up format");
    }
}

} // namespace

bool expert_a8_supported(const Expert& expert0, ExpertPrefill mode) noexcept {
    if (mode == ExpertPrefill::A16) { return true; }
    const std::int32_t wanted = mode == ExpertPrefill::Int8G32 ? 32 : 64;
    const auto role_ok = [](const RowSplitMatrix& m, std::int32_t group) {
        return m.group_size == group && (m.bits == 4 || m.bits == 5) && m.k % group == 0 &&
               m.rows % 8 == 0 && m.base_row_bytes > 0 && m.scales != nullptr &&
               (m.bits == 5 ? m.high != nullptr : true);
    };
    return role_ok(expert0.gate, wanted) && role_ok(expert0.up, wanted) &&
           role_ok(expert0.down, expert0.down.group_size) &&
           (expert0.down.group_size == 32 || expert0.down.group_size == 64);
}

void dispatch_grouped_a8_launch(const Expert& expert0, std::uint64_t record_stride,
                                std::uint32_t experts, const std::uint32_t* ids,
                                std::int32_t* column_error, const std::uint16_t* expert_input,
                                std::int32_t columns, std::int32_t slots,
                                const DispatchScratch& scratch, const GroupScratch& group,
                                GateFunction gate, ExpertPrefill prefill, cudaStream_t stream,
                                const std::int32_t* frame_table, const StreamedBank* bank,
                                bool wide_kernel) {
    if (ids == nullptr || column_error == nullptr || expert_input == nullptr) {
        reject("A8 grouped dispatch received a null device routing pointer");
    }
    if (scratch.x_a8_codes == nullptr || scratch.x_a8_meta == nullptr ||
        scratch.middle_a8_codes == nullptr || scratch.middle_a8_meta == nullptr) {
        reject("A8 grouped dispatch received a missing device scratch pointer");
    }
    require_group(expert0, record_stride, experts, columns, slots, group);
    if (prefill == ExpertPrefill::A16) {
        reject("A8 grouped dispatch requires an INT8 activation mode");
    }
    if (wide_kernel && (group.chunks == nullptr || group.work == nullptr)) {
        reject("the wide A8 gate/up kernel needs the chunk prefix and work counter scratch");
    }
    const std::int32_t wanted = prefill == ExpertPrefill::Int8G32 ? 32 : 64;
    if (expert0.gate.group_size != wanted) {
        reject("the A8 activation group does not match the bank's gate/up group size");
    }
    if (expert0.gate.bits != 4 && expert0.gate.bits != 5) {
        reject("A8 grouped dispatch supports only 4- and 5-bit expert codes");
    }
    if (bank != nullptr) {
        if (frame_table == nullptr || bank->expert0 == nullptr || bank->slots == nullptr) {
            reject("a streamed bank needs its frame table, a record plan and a slot table");
        }
        require_geometry(*bank->expert0);
    }
    const Expert bank0 = bank != nullptr ? *bank->expert0 : expert0;
    const std::int32_t* bank_slots = bank != nullptr ? bank->slots : nullptr;
    switch (gate) {
    case GateFunction::kGegluTanh:
        a8_gate_launch<GateFunction::kGegluTanh>(expert0, bank0, record_stride, experts, ids,
                                                 column_error, expert_input, columns, slots, scratch,
                                                 group, stream, frame_table, bank_slots, wide_kernel);
        break;
    case GateFunction::kGegluTanhTwoRound:
        a8_gate_launch<GateFunction::kGegluTanhTwoRound>(
            expert0, bank0, record_stride, experts, ids, column_error, expert_input, columns,
            slots, scratch, group, stream, frame_table, bank_slots, wide_kernel);
        break;
    case GateFunction::kSwiglu:
        a8_gate_launch<GateFunction::kSwiglu>(expert0, bank0, record_stride, experts, ids,
                                              column_error, expert_input, columns, slots, scratch,
                                              group, stream, frame_table, bank_slots, wide_kernel);
        break;
    }
}

} // namespace infernix::ops::gemma4_moe
