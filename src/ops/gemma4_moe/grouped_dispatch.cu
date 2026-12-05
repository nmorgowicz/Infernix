// Route-grouped resident expert dispatch, isolated in its own translation unit.
//
// The arithmetic, workspace and selection are Candidate B's; only the TU boundary differs from the
// original Candidate B tree. Keeping the stock rowsplit_a16_expert.cu free of the grouped kernels
// tests whether their co-location changed the stock decode path's code or arena layout.
#include "ops/gemma4_moe/rowsplit_a16_expert.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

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
    const std::int32_t* __restrict__ frame_table, const std::int32_t* __restrict__ bank_slots) {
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
        int running = 0;
        for (std::uint32_t e = 0; e < experts; ++e) {
            offsets[e] = running;
            running += counts[e];
        }
        offsets[experts] = running;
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


} // namespace infernix::ops::gemma4_moe
