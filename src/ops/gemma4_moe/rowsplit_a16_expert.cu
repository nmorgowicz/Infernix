// GPU RowSplit A16 expert kernels (see rowsplit_a16_expert.h for the pinned contract and the
// representation/reuse boundary). Self-contained in the non-RDC Gemma archive: the host launchers
// below call no device code defined in another translation unit.
#include "ops/gemma4_moe/rowsplit_a16_expert.h"

#include "core/device.h"
#include "core/graph_timing.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace infernix::ops::gemma4_moe {
namespace {

constexpr int kRowsPerBlock = 8;
constexpr int kThreads      = kRowsPerBlock * 32;
constexpr int kEncodeThreads = 256;
constexpr int kCombineThreads = 256;
constexpr std::uint32_t kFullWarp = 0xffffffffu;

[[noreturn]] void reject(const std::string& detail) {
    throw std::invalid_argument("gemma4 gpu expert: " + detail);
}

[[nodiscard]] std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

// Same IMAD.WIDE primitive as the wide A16 route (a16_limbs.cuh): s += a * b exactly in int64.
__device__ __forceinline__ void imad_wide(long long& s, int a, int b) {
    asm("mad.wide.s32 %0, %1, %2, %0;" : "+l"(s) : "r"(a), "r"(b));
}

// Exact int64 sum of one group's per-lane partials; lane 0 holds the sum.
__device__ __forceinline__ long long warp_sum(long long value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(kFullWarp, value, offset);
    }
    return value;
}

// c_g = fl32(P_g) * 2^(emax - 147) * scale_g, the power of two in two exact steps, then the one
// binary32 rounding by the stored FP16 group scale (host_expert.cpp's group_contribution).
__device__ __forceinline__ float group_contribution(long long sum, int emax, float scale) {
    const int exponent = emax - 147;
    const int high     = exponent / 2;
    const int low      = exponent - high;
    const float step_high = canon::f32_from_bits(static_cast<std::uint32_t>(high + 127) << 23);
    const float step_low  = canon::f32_from_bits(static_cast<std::uint32_t>(low + 127) << 23);
    return canon::mul_rn(
        canon::mul_rn(canon::mul_rn(canon::i64_to_f32_rn(sum), step_high), step_low), scale);
}

// row_split_k128_v1 signed code of one lane: the byte/bit rules of q4_rowsplit_storage.cuh.
template <int Bits>
__device__ __forceinline__ int decode_code(const std::uint8_t* base, const std::uint8_t* high,
                                           int lane) {
    const std::uint8_t packed = base[lane >> 1];
    unsigned code = (lane & 1) != 0 ? (packed >> 4) : (packed & 0x0FU);
    if constexpr (Bits == 5) {
        code |= static_cast<unsigned>((high[lane >> 3] >> (lane & 7)) & 1U) << 4;
    }
    constexpr int kSign = 1 << (Bits - 1);
    constexpr int kSpan = 1 << Bits;
    return code >= kSign ? static_cast<int>(code) - kSpan : static_cast<int>(code);
}

// One stored row over the logical groups. The warp loads a whole group cooperatively (coalesced
// codes and X), reduces the exact integer sum, and lane 0 folds that group's contribution into the
// binary32 accumulator before the next group, so the fold is the contract's ascending order. A
// group is G elements; each lane owns G/32 consecutive codes (one each at g32, two at g64, four at
// g128, eight at g256), so the same traversal covers every registered group width. A non-finite
// activation column returns the canonical A16 NaN without reading the planes.
template <int G, int Bits, Traversal Tr>
__device__ __forceinline__ std::uint16_t project_row(const RowSplitMatrix& matrix, int row,
                                                     const std::int32_t* __restrict__ x,
                                                     int emax) {
    (void)sizeof(Tr); // both tilings fold the same logical groups in ascending order
    if (emax < 0) { return 0x7FC0U; }
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int groups = matrix.k / G;
    // One group's exact int64 per-lane partial. The sum is an integer, so the warp tree
    // that reduces it cannot change the result; only the *order of the folds* is part of
    // the contract, and that stays ascending below.
    const auto partial = [&](int group) -> long long {
        const std::uint8_t* base =
            matrix.codes + static_cast<std::size_t>(row) * matrix.base_row_bytes +
            static_cast<std::size_t>(group) * (G * 4 / 8);
        const std::uint8_t* high = nullptr;
        if constexpr (Bits == 5) {
            high = matrix.high + static_cast<std::size_t>(row) * matrix.high_row_bytes +
                   static_cast<std::size_t>(group) * (G / 8);
        }
        long long sum = 0;
        constexpr int kPerLane = G / 32;
        const std::int32_t* xg = x + static_cast<std::size_t>(group) * G;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int j = lane * kPerLane + i;
            imad_wide(sum, decode_code<Bits>(base, high, j), xg[j]);
        }
        return sum;
    };
    // Keep a window of group partials in flight so the next groups' code and activation
    // loads issue while the current group's warp reduction and fold run. Without it the
    // row is a chain of ~44 dependent 5-step reductions with no loads in between, which
    // is the decode GEMV's real cost. The fold still consumes the groups in ascending
    // order with one add_rn each, so the binary32 accumulator is bit-identical.
    constexpr int kPrefetch = 4;
    long long pending[kPrefetch];
#pragma unroll
    for (int i = 0; i < kPrefetch; ++i) { pending[i] = i < groups ? partial(i) : 0; }
    float acc = 0.0F;
    for (int group = 0; group < groups; ++group) {
        long long sum = warp_sum(pending[0]);
#pragma unroll
        for (int i = 1; i < kPrefetch; ++i) { pending[i - 1] = pending[i]; }
        const int next = group + kPrefetch;
        pending[kPrefetch - 1] = next < groups ? partial(next) : 0;
        if (lane == 0) {
            const std::uint16_t scale_word = *reinterpret_cast<const std::uint16_t*>(
                matrix.scales + static_cast<std::size_t>(row) * matrix.scale_row_bytes +
                static_cast<std::size_t>(group) * 2);
            const float scale = __half2float(__ushort_as_half(scale_word));
            acc = canon::add_rn(acc, group_contribution(sum, emax, scale));
        }
    }
    const std::uint16_t bits = canon::f32_to_bf16_rn(acc);
    return static_cast<std::uint16_t>(__shfl_sync(kFullWarp, bits, 0));
}

// One CTA of kRowsPerBlock warps, one warp per matrix row.
template <int G, int Bits, GateFunction Gate, Traversal Tr>
__global__ __launch_bounds__(kThreads) void gate_up_kernel(
    RowSplitMatrix gate, RowSplitMatrix up, const std::int32_t* __restrict__ encoded,
    const std::int32_t* __restrict__ exponent, std::uint16_t* __restrict__ middle,
    std::uint16_t* __restrict__ gate_values, std::uint16_t* __restrict__ up_values) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kRowsPerBlock + warp;
    if (row >= gate.rows) { return; }
    const int emax = __ldg(exponent);
    const std::uint16_t gate_value = project_row<G, Bits, Tr>(gate, row, encoded, emax);
    const std::uint16_t up_value   = project_row<G, Bits, Tr>(up, row, encoded, emax);
    middle[row] = canon::gate_mul_bf16<Gate>(gate_value, up_value);
    if (gate_values != nullptr) { gate_values[row] = gate_value; }
    if (up_values != nullptr) { up_values[row] = up_value; }
}

template <int G, int Bits, Traversal Tr>
__global__ __launch_bounds__(kThreads) void down_kernel(
    RowSplitMatrix down, const std::int32_t* __restrict__ encoded,
    const std::int32_t* __restrict__ exponent, std::uint16_t* __restrict__ out) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kRowsPerBlock + warp;
    if (row >= down.rows) { return; }
    out[row] = project_row<G, Bits, Tr>(down, row, encoded, __ldg(exponent));
}

// Canonical A16 column encoding, one CTA: the integer maximum of the BF16 magnitude keys, then X
// per element. A non-finite column stores kA16NonFinite and zeros, as the host route does.
__global__ __launch_bounds__(kEncodeThreads) void encode_a16_kernel(
    const std::uint16_t* __restrict__ values, std::int32_t count,
    std::int32_t* __restrict__ encoded, std::int32_t* __restrict__ exponent_out) {
    __shared__ unsigned warp_keys[kEncodeThreads / 32];
    __shared__ int column_exponent;
    const int tid = static_cast<int>(threadIdx.x);
    unsigned key  = 0;
    for (int i = tid; i < count; i += kEncodeThreads) {
        const unsigned magnitude = values[i] & 0x7FFFU;
        key                      = magnitude > key ? magnitude : key;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned other = __shfl_down_sync(kFullWarp, key, offset);
        key                  = other > key ? other : key;
    }
    if ((tid & 31) == 0) { warp_keys[tid >> 5] = key; }
    __syncthreads();
    if (tid == 0) {
        unsigned largest = 0;
        for (int warp = 0; warp < kEncodeThreads / 32; ++warp) {
            largest = warp_keys[warp] > largest ? warp_keys[warp] : largest;
        }
        const int emax = largest >= 0x7F80U
                             ? canon::kA16NonFinite
                             : (largest >> 7) == 0 ? 1 : static_cast<int>(largest >> 7);
        column_exponent = emax;
        *exponent_out   = emax;
    }
    __syncthreads();
    const int emax = column_exponent;
    for (int i = tid; i < count; i += kEncodeThreads) {
        encoded[i] = emax == canon::kA16NonFinite ? 0 : canon::a16_value(values[i], emax);
    }
}

__global__ __launch_bounds__(kCombineThreads) void combine_kernel(
    const std::uint16_t* __restrict__ outputs, std::uint64_t stride,
    const float* __restrict__ weights, std::int32_t count, std::uint16_t* __restrict__ out,
    std::int32_t hidden) {
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x) * kCombineThreads +
                           static_cast<std::int32_t>(threadIdx.x);
    if (h >= hidden) { return; }
    float acc = 0.0F;
    for (std::int32_t slot = 0; slot < count; ++slot) {
        const float weight = __ldg(weights + slot);
        const std::uint16_t value =
            __ldg(outputs + static_cast<std::uint64_t>(slot) * stride + h);
        acc = canon::add_rn(acc, canon::mul_rn(weight, canon::bf16_to_f32(value)));
    }
    out[h] = canon::f32_to_bf16_rn(acc);
}

// ---------------------------------------------------------------------------------------------
// Device-ID dispatch kernels. Each CTA is (row tile, (column, slot)). The selected expert id and
// the column error flag are read from device memory; the expert's plane pointers are formed by
// adding id * record_stride to expert 0's matrix pointers, exactly the fixed-stride record layout
// the binder verified. An out-of-range id sets the column's error flag and writes the canonical
// NaN; it never forms an address outside the bank.

__global__ __launch_bounds__(kEncodeThreads) void encode_a16_slots_kernel(
    const std::uint16_t* __restrict__ values, std::int32_t count, std::int32_t* __restrict__ encoded,
    std::int32_t* __restrict__ exponent_out) {
    __shared__ unsigned warp_keys[kEncodeThreads / 32];
    __shared__ int column_exponent;
    const int slot = static_cast<int>(blockIdx.x);
    const std::uint16_t* column = values + static_cast<std::size_t>(slot) * count;
    const int tid = static_cast<int>(threadIdx.x);
    unsigned key  = 0;
    for (int i = tid; i < count; i += kEncodeThreads) {
        const unsigned magnitude = column[i] & 0x7FFFU;
        key                      = magnitude > key ? magnitude : key;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned other = __shfl_down_sync(kFullWarp, key, offset);
        key                  = other > key ? other : key;
    }
    if ((tid & 31) == 0) { warp_keys[tid >> 5] = key; }
    __syncthreads();
    if (tid == 0) {
        unsigned largest = 0;
        for (int warp = 0; warp < kEncodeThreads / 32; ++warp) {
            largest = warp_keys[warp] > largest ? warp_keys[warp] : largest;
        }
        const int emax = largest >= 0x7F80U
                             ? canon::kA16NonFinite
                             : (largest >> 7) == 0 ? 1 : static_cast<int>(largest >> 7);
        column_exponent = emax;
        exponent_out[slot] = emax;
    }
    __syncthreads();
    const int emax = column_exponent;
    std::int32_t* destination = encoded + static_cast<std::size_t>(slot) * count;
    for (int i = tid; i < count; i += kEncodeThreads) {
        destination[i] = emax == canon::kA16NonFinite ? 0 : canon::a16_value(column[i], emax);
    }
}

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

// Resolves one routed id to the record it reads: a dynamic frame index from `frame_table`
// (negative: try the streamed bank, then the CPU host tier fills the slot), a streamed-bank record,
// or the compact resident-bank offset. With a frame table, `experts` is the full expert count and
// an id outside [0, experts) is a device error. Without one, `experts` counts the compact bank's
// records, which hold ids [resident_begin, resident_begin + experts): ids below `resident_begin`
// are CPU host-tier slots (NaN, no error) and ids at or above that exclusive bound are a device
// error. The frame entry wins over the bank, so a promoted expert always reads its frame.
struct Resolved {
    Expert expert;
    int slot   = -2; // >= 0: the record's index; -1: nothing holds it (NaN, no error); -2: bad id
    int error  = -2;
};

__device__ __forceinline__ Resolved resolve_record(const std::uint32_t id, std::uint32_t experts,
                                                   std::uint32_t resident_begin,
                                                   const std::int32_t* __restrict__ frame_table,
                                                   const Expert& frames, const Expert& bank0,
                                                   const std::int32_t* __restrict__ bank_slots,
                                                   std::uint64_t record_stride) {
    if (frame_table != nullptr) {
        if (id >= experts) { return Resolved{frames, -2, -2}; }
        const int frame = __ldg(frame_table + id);
        if (frame >= 0) {
            return Resolved{shift_expert(frames, static_cast<std::size_t>(frame) * record_stride),
                            frame, 0};
        }
        if (bank_slots != nullptr) {
            const int slot = __ldg(bank_slots + id);
            if (slot >= 0) {
                return Resolved{shift_expert(bank0, static_cast<std::size_t>(slot) * record_stride),
                                slot, 0};
            }
        }
        return Resolved{frames, -1, -1}; // a CPU host-tier slot: the CPU fills it before the combine
    }
    if (id < resident_begin) { return Resolved{frames, -1, -1}; }
    const std::uint32_t slot = id - resident_begin;
    if (slot >= experts) { return Resolved{frames, -2, -2}; }
    return Resolved{shift_expert(frames, static_cast<std::size_t>(slot) * record_stride),
                    static_cast<int>(slot), 0};
}

template <int G, int Bits, GateFunction Gate, Traversal Tr>
__global__ __launch_bounds__(kThreads) void dispatch_gate_up_kernel(
    Expert expert0, Expert bank0, std::uint64_t record_stride, std::uint32_t experts,
    std::uint32_t resident_begin, const std::uint32_t* __restrict__ ids,
    std::int32_t* __restrict__ column_error,
    std::int32_t slots, const std::int32_t* __restrict__ x_encoded,
    const std::int32_t* __restrict__ x_exponent, std::uint16_t* __restrict__ middle,
    const std::int32_t* __restrict__ frame_table,
    const std::int32_t* __restrict__ bank_slots) {
    const int pair = static_cast<int>(blockIdx.y);
    const int column = pair / slots;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kRowsPerBlock + warp;
    if (row >= expert0.gate.rows) { return; }
    std::uint16_t* destination =
        middle + static_cast<std::size_t>(pair) * expert0.gate.rows;
    const std::uint32_t id = __ldg(ids + pair);
    if (__ldg(column_error + column) != 0) {
        destination[row] = 0x7FC0U;
        return;
    }
    const Resolved record = resolve_record(id, experts, resident_begin, frame_table, expert0,
                                           bank0, bank_slots, record_stride);
    if (record.error == -1) { // a CPU host-tier slot: the CPU fills it before the combine
        destination[row] = 0x7FC0U;
        return;
    }
    if (record.error < 0) {
        if (threadIdx.x == 0) { atomicExch(column_error + column, 1); }
        destination[row] = 0x7FC0U;
        return;
    }
    const Expert& expert = record.expert;
    const int emax = __ldg(x_exponent + column);
    const std::int32_t* encoded =
        x_encoded + static_cast<std::size_t>(column) * expert.gate.k;
    const std::uint16_t gate_value = project_row<G, Bits, Tr>(expert.gate, row, encoded, emax);
    const std::uint16_t up_value   = project_row<G, Bits, Tr>(expert.up, row, encoded, emax);
    destination[row] = canon::gate_mul_bf16<Gate>(gate_value, up_value);
}

template <int G, int Bits, Traversal Tr>
__global__ __launch_bounds__(kThreads) void dispatch_down_kernel(
    Expert expert0, Expert bank0, std::uint64_t record_stride, std::uint32_t experts,
    std::uint32_t resident_begin, const std::uint32_t* __restrict__ ids,
    std::int32_t* __restrict__ column_error,
    std::int32_t slots, const std::int32_t* __restrict__ middle_encoded,
    const std::int32_t* __restrict__ middle_exponent, std::uint16_t* __restrict__ outputs,
    const std::int32_t* __restrict__ frame_table,
    const std::int32_t* __restrict__ bank_slots) {
    const int pair = static_cast<int>(blockIdx.y);
    const int column = pair / slots;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kRowsPerBlock + warp;
    if (row >= expert0.down.rows) { return; }
    std::uint16_t* destination =
        outputs + static_cast<std::size_t>(pair) * expert0.down.rows;
    const std::uint32_t id = __ldg(ids + pair);
    if (__ldg(column_error + column) != 0) {
        destination[row] = 0x7FC0U;
        return;
    }
    const Resolved record = resolve_record(id, experts, resident_begin, frame_table, expert0,
                                           bank0, bank_slots, record_stride);
    if (record.error < 0) {
        if (record.error == -2 && threadIdx.x == 0) { atomicExch(column_error + column, 1); }
        destination[row] = 0x7FC0U;
        return;
    }
    const Expert& expert = record.expert;
    const std::int32_t* encoded =
        middle_encoded + static_cast<std::size_t>(pair) * expert.down.k;
    destination[row] =
        project_row<G, Bits, Tr>(expert.down, row, encoded, __ldg(middle_exponent + pair));
}

void require_plan(const RowSplitMatrix& matrix, const std::string& name, bool require_pointers) {
    if (matrix.rows <= 0 || matrix.k <= 0) { reject(name + ": zero dimension"); }
    if (matrix.group_size != 32 && matrix.group_size != 64 && matrix.group_size != 128 &&
        matrix.group_size != 256) {
        reject(name + ": group size is not 32, 64, 128 or 256");
    }
    if (matrix.bits != 4 && matrix.bits != 5) { reject(name + ": code width is neither 4 nor 5"); }
    if (matrix.k % matrix.group_size != 0) {
        reject(name + ": logical K is not a whole number of stored groups");
    }
    if (matrix.k % 64 != 0) { reject(name + ": logical K is not a whole number of K64 tiles"); }
    if (matrix.padded_columns != static_cast<std::int32_t>(align_up(matrix.k, 128))) {
        reject(name + ": padded columns are not K aligned to 128");
    }
    if (matrix.groups_per_row != matrix.padded_columns / matrix.group_size) {
        reject(name + ": group count disagrees with the padded columns");
    }
    const std::int32_t code_bytes = matrix.group_size * 4 / 8;
    const std::int32_t high_bytes = matrix.bits == 5 ? matrix.group_size / 8 : 0;
    if (matrix.base_row_bytes != matrix.groups_per_row * code_bytes) {
        reject(name + ": base row bytes disagree with the group plane");
    }
    if (matrix.high_row_bytes != matrix.groups_per_row * high_bytes) {
        reject(name + ": high row bytes disagree with the Q5 plane");
    }
    if (matrix.scale_row_bytes != matrix.groups_per_row * 2) {
        reject(name + ": scale row bytes disagree with the group count");
    }
    if (require_pointers) {
        if (matrix.codes == nullptr || matrix.scales == nullptr) {
            reject(name + ": a missing device plane pointer");
        }
        if ((matrix.bits == 5) != (matrix.high != nullptr)) {
            reject(name + ": Q5 high-plane pointer disagrees with the code width");
        }
    }
}

} // namespace

bool same_plan(const RowSplitMatrix& a, const RowSplitMatrix& b) noexcept {
    return a.codes == b.codes && a.high == b.high && a.scales == b.scales &&
           a.rows == b.rows && a.k == b.k && a.padded_columns == b.padded_columns &&
           a.groups_per_row == b.groups_per_row && a.base_row_bytes == b.base_row_bytes &&
           a.high_row_bytes == b.high_row_bytes && a.scale_row_bytes == b.scale_row_bytes &&
           a.group_size == b.group_size && a.bits == b.bits;
}

bool same_expert(const Expert& a, const Expert& b) noexcept {
    return same_plan(a.gate, b.gate) && same_plan(a.up, b.up) && same_plan(a.down, b.down);
}

void require_geometry(const Expert& expert) {
    require_plan(expert.gate, "gate", false);
    require_plan(expert.up, "up", false);
    require_plan(expert.down, "down", false);
    if (expert.gate.group_size != expert.up.group_size ||
        expert.gate.bits != expert.up.bits) {
        reject("gate and up disagree on group size or code width");
    }
    if (expert.down.group_size != 32 && expert.down.group_size != 64) {
        reject("down group size is neither 32 nor 64");
    }
    if (expert.gate.rows != expert.up.rows) { reject("gate and up intermediate rows differ"); }
    if (expert.gate.k != expert.up.k) { reject("gate and up hidden widths differ"); }
    if (expert.down.rows != expert.gate.k) { reject("down row count differs from the hidden width"); }
    if (expert.down.k != expert.gate.rows) {
        reject("down logical K differs from the intermediate width");
    }
}

void require_expert(const Expert& expert, const Workspace& workspace) {
    require_geometry(expert);
    require_plan(expert.gate, "gate", true);
    require_plan(expert.up, "up", true);
    require_plan(expert.down, "down", true);
    if (workspace.x_encoded == nullptr || workspace.x_exponent == nullptr ||
        workspace.middle_encoded == nullptr || workspace.middle_exponent == nullptr ||
        workspace.middle == nullptr) {
        reject("a missing workspace pointer");
    }
    if ((workspace.gate_values == nullptr) != (workspace.up_values == nullptr)) {
        reject("gate/up trace storage is half present");
    }
}

void encode_a16_launch(const std::uint16_t* values, std::int32_t count, std::int32_t* encoded,
                       std::int32_t* exponent_out, cudaStream_t stream) {
    if (values == nullptr || encoded == nullptr || exponent_out == nullptr) {
        reject("A16 encoding received a null device pointer");
    }
    if (count <= 0) { reject("A16 encoding received an empty column"); }
    encode_a16_kernel<<<1, kEncodeThreads, 0, stream>>>(values, count, encoded, exponent_out);
    CUDA_CHECK(cudaGetLastError());
}

template <int G, int Bits, Traversal Tr>
void project_dispatch(const RowSplitMatrix& matrix, const std::int32_t* encoded,
                      const std::int32_t* exponent, std::uint16_t* out, cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>((matrix.rows + kRowsPerBlock - 1) / kRowsPerBlock);
    down_kernel<G, Bits, Tr><<<blocks, kThreads, 0, stream>>>(matrix, encoded, exponent, out);
    CUDA_CHECK(cudaGetLastError());
}

void project_launch(const RowSplitMatrix& matrix, const std::int32_t* encoded,
                    const std::int32_t* exponent, std::uint16_t* out, Traversal traversal,
                    cudaStream_t stream) {
    if (matrix.codes == nullptr || matrix.scales == nullptr || encoded == nullptr ||
        exponent == nullptr || out == nullptr) {
        reject("projection received a null device pointer");
    }
    const auto launch = [&]<int G, int Bits>() {
        if (traversal == Traversal::k64) {
            project_dispatch<G, Bits, Traversal::k64>(matrix, encoded, exponent, out, stream);
        } else {
            project_dispatch<G, Bits, Traversal::k128>(matrix, encoded, exponent, out, stream);
        }
    };
    if (matrix.group_size == 64 && matrix.bits == 4) { launch.template operator()<64, 4>(); }
    else if (matrix.group_size == 64) { launch.template operator()<64, 5>(); }
    else if (matrix.group_size == 128) { launch.template operator()<128, 4>(); }
    else if (matrix.group_size == 256) { launch.template operator()<256, 4>(); }
    else if (matrix.bits == 4) { launch.template operator()<32, 4>(); }
    else { launch.template operator()<32, 5>(); }
}

template <GateFunction Gate, Traversal Tr, int G, int Bits>
void gate_up_dispatch(const Expert& expert, const Workspace& workspace, cudaStream_t stream) {
    const unsigned blocks =
        static_cast<unsigned>((expert.gate.rows + kRowsPerBlock - 1) / kRowsPerBlock);
    gate_up_kernel<G, Bits, Gate, Tr><<<blocks, kThreads, 0, stream>>>(
        expert.gate, expert.up, workspace.x_encoded, workspace.x_exponent, workspace.middle,
        workspace.gate_values, workspace.up_values);
    CUDA_CHECK(cudaGetLastError());
}

template <Traversal Tr>
void gate_up_launch(const Expert& expert, const Workspace& workspace, GateFunction gate,
                    cudaStream_t stream) {
    const auto launch = [&]<GateFunction Gate>() {
        if (expert.gate.group_size == 64 && expert.gate.bits == 4) {
            gate_up_dispatch<Gate, Tr, 64, 4>(expert, workspace, stream);
        } else if (expert.gate.group_size == 64) {
            gate_up_dispatch<Gate, Tr, 64, 5>(expert, workspace, stream);
        } else if (expert.gate.group_size == 128) {
            gate_up_dispatch<Gate, Tr, 128, 4>(expert, workspace, stream);
        } else if (expert.gate.group_size == 256) {
            gate_up_dispatch<Gate, Tr, 256, 4>(expert, workspace, stream);
        } else if (expert.gate.bits == 4) {
            gate_up_dispatch<Gate, Tr, 32, 4>(expert, workspace, stream);
        } else {
            gate_up_dispatch<Gate, Tr, 32, 5>(expert, workspace, stream);
        }
    };
    switch (gate) {
    case GateFunction::kGegluTanh: launch.template operator()<GateFunction::kGegluTanh>(); break;
    case GateFunction::kGegluTanhTwoRound:
        launch.template operator()<GateFunction::kGegluTanhTwoRound>();
        break;
    case GateFunction::kSwiglu: launch.template operator()<GateFunction::kSwiglu>(); break;
    }
}

template <Traversal Tr>
void down_launch(const Expert& expert, const Workspace& workspace, std::uint16_t* y,
                 cudaStream_t stream) {
    const auto launch = [&]<int G, int Bits>() {
        const unsigned blocks =
            static_cast<unsigned>((expert.down.rows + kRowsPerBlock - 1) / kRowsPerBlock);
        down_kernel<G, Bits, Tr><<<blocks, kThreads, 0, stream>>>(
            expert.down, workspace.middle_encoded, workspace.middle_exponent, y);
        CUDA_CHECK(cudaGetLastError());
    };
    if (expert.down.group_size == 64 && expert.down.bits == 4) { launch.template operator()<64, 4>(); }
    else if (expert.down.group_size == 64) { launch.template operator()<64, 5>(); }
    else if (expert.down.bits == 4) { launch.template operator()<32, 4>(); }
    else { launch.template operator()<32, 5>(); }
}

void expert_forward_encoded_launch(const Expert& expert, std::uint16_t* y,
                                   const Workspace& workspace, GateFunction gate,
                                   Traversal traversal, cudaStream_t stream) {
    // `expert` was validated once by the caller's prepared workspace (require_geometry); a launch
    // re-checks only the workspace pointers and the output, so no per-call arithmetic validation.
    if (workspace.x_encoded == nullptr || workspace.x_exponent == nullptr ||
        workspace.middle_encoded == nullptr || workspace.middle_exponent == nullptr ||
        workspace.middle == nullptr) {
        reject("a missing workspace pointer");
    }
    if ((workspace.gate_values == nullptr) != (workspace.up_values == nullptr)) {
        reject("gate/up trace storage is half present");
    }
    if (y == nullptr) { reject("expert output is null"); }
    const auto run = [&]<Traversal Tr>() {
        gate_up_launch<Tr>(expert, workspace, gate, stream);
        encode_a16_launch(workspace.middle, expert.gate.rows, workspace.middle_encoded,
                          workspace.middle_exponent, stream);
        down_launch<Tr>(expert, workspace, y, stream);
    };
    if (traversal == Traversal::k64) { run.template operator()<Traversal::k64>(); }
    else { run.template operator()<Traversal::k128>(); }
}

void expert_forward_launch(const Expert& expert, const std::uint16_t* x, std::uint16_t* y,
                           const Workspace& workspace, GateFunction gate, Traversal traversal,
                           cudaStream_t stream) {
    if (x == nullptr) { reject("expert activation is null"); }
    encode_a16_launch(x, expert.gate.k, workspace.x_encoded, workspace.x_exponent, stream);
    expert_forward_encoded_launch(expert, y, workspace, gate, traversal, stream);
}

void combine_launch(const std::uint16_t* outputs, std::uint64_t stride, const float* weights,
                    std::int32_t count, std::uint16_t* out, std::int32_t hidden,
                    cudaStream_t stream) {
    if (outputs == nullptr || weights == nullptr || out == nullptr) {
        reject("combine received a null device pointer");
    }
    if (count <= 0 || hidden <= 0 || stride < static_cast<std::uint64_t>(hidden)) {
        reject("combine received an empty or inconsistent shape");
    }
    const unsigned blocks = static_cast<unsigned>((hidden + kCombineThreads - 1) / kCombineThreads);
    combine_kernel<<<blocks, kCombineThreads, 0, stream>>>(outputs, stride, weights, count, out,
                                                           hidden);
    CUDA_CHECK(cudaGetLastError());
}

void encode_a16_slots_launch(const std::uint16_t* values, std::int32_t count, std::int32_t slots,
                             std::int32_t* encoded, std::int32_t* exponent, cudaStream_t stream) {
    if (values == nullptr || encoded == nullptr || exponent == nullptr) {
        reject("slot A16 encoding received a null device pointer");
    }
    if (count <= 0 || slots <= 0) { reject("slot A16 encoding received an empty column or slot set"); }
    encode_a16_slots_kernel<<<static_cast<unsigned>(slots), kEncodeThreads, 0, stream>>>(
        values, count, encoded, exponent);
    CUDA_CHECK(cudaGetLastError());
}

void require_dispatch(const Expert& expert0, std::uint64_t record_stride, std::uint32_t experts,
                      std::int32_t columns, std::int32_t slots) {
    require_geometry(expert0);
    if (record_stride == 0) { reject("dispatch record stride is zero"); }
    if (experts == 0) { reject("dispatch bank has no experts"); }
    if (columns <= 0 || slots <= 0) { reject("dispatch has an empty column or slot axis"); }
    if (expert0.gate.codes == nullptr || expert0.gate.scales == nullptr ||
        expert0.up.codes == nullptr || expert0.up.scales == nullptr ||
        expert0.down.codes == nullptr || expert0.down.scales == nullptr) {
        reject("dispatch expert 0 has a missing device plane pointer");
    }
}

namespace mma_candidate {
void gate_up_launch(const Expert& expert0, const Expert& bank0, std::uint64_t record_stride,
                    std::uint32_t experts, std::uint32_t resident_begin, const std::uint32_t* ids,
                    std::int32_t* column_error, const std::uint16_t* expert_input,
                    std::int32_t columns, std::int32_t slots, const DispatchScratch& scratch,
                    GateFunction gate, cudaStream_t stream, const std::int32_t* frame_table,
                    const std::int32_t* bank_slots);
void encode_middle_limbs_launch(const std::uint16_t* middle, std::int32_t count, std::int32_t pairs,
                                std::uint8_t* limbs, std::int32_t* exponent, cudaStream_t stream);
void down_launch(const Expert& expert0, const Expert& bank0, std::uint64_t record_stride,
                 std::uint32_t experts, std::uint32_t resident_begin, const std::uint32_t* ids,
                 std::int32_t* column_error, std::int32_t columns, std::int32_t slots,
                 const std::uint8_t* middle_limbs, const std::int32_t* middle_exponent,
                 std::uint16_t* outputs, cudaStream_t stream,
                 const std::int32_t* frame_table, const std::int32_t* bank_slots);
constexpr int kDecodeMmaMaxGroups = 48; // asserted equal to kMaxGroups in rowsplit_a16_expert_mma.cuh
constexpr int kDecodeMmaTileRows  = 16; // asserted equal to kTileRows there
} // namespace mma_candidate

// One RowSplit gate/up matrix the decode tensor-core kernel can read: group 64, Q4/Q5, 64-aligned K
// within the shared contribution table, 16-row tiles and the 8/2-byte vector loads of its fragments.
[[nodiscard]] bool decode_mma_matrix_ok(const RowSplitMatrix& m, std::uint64_t record_stride) noexcept {
    const auto aligned = [](const void* p, std::uintptr_t a) {
        return reinterpret_cast<std::uintptr_t>(p) % a == 0;
    };
    if (m.group_size != 64 || (m.bits != 4 && m.bits != 5)) { return false; }
    if (m.k <= 0 || m.k % 64 != 0 || m.k / 64 > mma_candidate::kDecodeMmaMaxGroups) { return false; }
    if (m.rows <= 0 || m.rows % mma_candidate::kDecodeMmaTileRows != 0) { return false; }
    if (m.base_row_bytes % 8 != 0 || m.scale_row_bytes % 2 != 0 || record_stride % 8 != 0) { return false; }
    if (!aligned(m.codes, 8) || !aligned(m.scales, 2)) { return false; }
    if (m.bits == 5 && (m.high == nullptr || m.high_row_bytes % 2 != 0 || !aligned(m.high, 2))) {
        return false;
    }
    return true;
}

// Whether this call may use the decode tensor-core gate/up kernel: narrow width (1..8 columns), the limb
// scratch present, and every record it can resolve (frames/resident `expert0`, streamed `bank0`) in the
// supported layout. Anything else keeps the stock kernel, which stays the route for g32/g128/g256 and
// unaligned or wide layouts.
[[nodiscard]] bool decode_mma_supported(const Expert& expert0, const Expert& bank0, bool has_bank,
                                        std::uint64_t record_stride, std::int32_t columns,
                                        const DispatchScratch& scratch) noexcept {
    if (scratch.x_limbs == nullptr || columns < 1 || columns > 8) { return false; }
    const auto ok = [&](const Expert& e) {
        return decode_mma_matrix_ok(e.gate, record_stride) && decode_mma_matrix_ok(e.up, record_stride) &&
               e.gate.bits == e.up.bits && e.gate.k == e.up.k && e.gate.rows == e.up.rows;
    };
    if (!ok(expert0)) { return false; }
    if (has_bank) {
        return ok(bank0) && bank0.gate.bits == expert0.gate.bits && bank0.gate.k == expert0.gate.k &&
               bank0.gate.rows == expert0.gate.rows &&
               bank0.gate.base_row_bytes == expert0.gate.base_row_bytes &&
               bank0.gate.high_row_bytes == expert0.gate.high_row_bytes &&
               bank0.gate.scale_row_bytes == expert0.gate.scale_row_bytes &&
               bank0.up.base_row_bytes == expert0.up.base_row_bytes &&
               bank0.up.high_row_bytes == expert0.up.high_row_bytes &&
               bank0.up.scale_row_bytes == expert0.up.scale_row_bytes;
    }
    return true;
}

// Whether this call may use the decode tensor-core down kernel. It is independent of the gate/up
// decision: a bank with an unsupported gate/up layout but a group-64 Q4/Q5 down still takes it, and
// the stock gate/up keeps writing the BF16 middle the limb encoder reads. The per-pair limb planes
// alias middle_encoded, so the capacity that region already has for `columns * slots * down.k` int32
// values is exactly the limb plane's 4 bytes per element.
[[nodiscard]] bool decode_mma_down_supported(const Expert& expert0, const Expert& bank0, bool has_bank,
                                             std::uint64_t record_stride, std::int32_t columns,
                                             const DispatchScratch& scratch) noexcept {
    if (scratch.middle_limbs == nullptr || scratch.middle_exponent == nullptr) { return false; }
    if (columns < 1 || columns > 8) { return false; }
    if (!decode_mma_matrix_ok(expert0.down, record_stride)) { return false; }
    if (has_bank) {
        return decode_mma_matrix_ok(bank0.down, record_stride) &&
               bank0.down.bits == expert0.down.bits && bank0.down.k == expert0.down.k &&
               bank0.down.rows == expert0.down.rows &&
               bank0.down.group_size == expert0.down.group_size &&
               bank0.down.base_row_bytes == expert0.down.base_row_bytes &&
               bank0.down.high_row_bytes == expert0.down.high_row_bytes &&
               bank0.down.scale_row_bytes == expert0.down.scale_row_bytes;
    }
    return true;
}

namespace {

template <GateFunction Gate, Traversal Tr>
void dispatch_pair(const Expert& expert0, const Expert& bank0, std::uint64_t record_stride,
                   std::uint32_t experts, std::uint32_t resident_begin, const std::uint32_t* ids,
                   std::int32_t* column_error, const std::uint16_t* expert_input,
                   std::int32_t columns, std::int32_t slots, const DispatchScratch& scratch,
                   cudaStream_t stream, const std::int32_t* frame_table,
                   const std::int32_t* bank_slots, bool use_mma, bool use_down_mma) {
    core::graph_timing_mark_custom(core::GraphPhase::kExpertGateUp, true, stream);
    if (use_mma) {
        mma_candidate::gate_up_launch(expert0, bank0, record_stride, experts, resident_begin, ids,
                                      column_error, expert_input, columns, slots, scratch, Gate,
                                      stream, frame_table, bank_slots);
    } else {
    encode_a16_slots_launch(expert_input, expert0.gate.k, columns, scratch.x_encoded,
                            scratch.x_exponent, stream);
    const unsigned gate_blocks =
        static_cast<unsigned>((expert0.gate.rows + kRowsPerBlock - 1) / kRowsPerBlock);
    const auto gate_launch = [&]<int G, int Bits>() {
        dispatch_gate_up_kernel<G, Bits, Gate, Tr>
            <<<dim3(gate_blocks, static_cast<unsigned>(columns * slots)), kThreads, 0, stream>>>(
                expert0, bank0, record_stride, experts, resident_begin, ids, column_error, slots,
                scratch.x_encoded, scratch.x_exponent, scratch.middle, frame_table, bank_slots);
    };
    const auto gate_format = std::pair<std::int32_t, std::int32_t>{expert0.gate.group_size,
                                                                   expert0.gate.bits};
    if (gate_format == std::pair<std::int32_t, std::int32_t>{64, 4}) {
        gate_launch.template operator()<64, 4>();
    } else if (gate_format == std::pair<std::int32_t, std::int32_t>{64, 5}) {
        gate_launch.template operator()<64, 5>();
    } else if (gate_format == std::pair<std::int32_t, std::int32_t>{128, 4}) {
        gate_launch.template operator()<128, 4>();
    } else if (gate_format == std::pair<std::int32_t, std::int32_t>{256, 4}) {
        gate_launch.template operator()<256, 4>();
    } else if (gate_format == std::pair<std::int32_t, std::int32_t>{32, 4}) {
        gate_launch.template operator()<32, 4>();
    } else {
        gate_launch.template operator()<32, 5>();
    }
    CUDA_CHECK(cudaGetLastError());
    }
    core::graph_timing_mark_custom(core::GraphPhase::kExpertGateUp, false, stream);
    core::graph_timing_mark_custom(core::GraphPhase::kExpertMiddleEncode, true, stream);
    if (use_down_mma) {
        mma_candidate::encode_middle_limbs_launch(scratch.middle, expert0.down.k, columns * slots,
                                                  scratch.middle_limbs, scratch.middle_exponent,
                                                  stream);
    } else {
        encode_a16_slots_launch(scratch.middle, expert0.gate.rows, columns * slots,
                                scratch.middle_encoded, scratch.middle_exponent, stream);
    }
    core::graph_timing_mark_custom(core::GraphPhase::kExpertMiddleEncode, false, stream);
    core::graph_timing_mark_custom(core::GraphPhase::kExpertDown, true, stream);
    if (use_down_mma) {
        mma_candidate::down_launch(expert0, bank0, record_stride, experts, resident_begin, ids,
                                   column_error, columns, slots, scratch.middle_limbs,
                                   scratch.middle_exponent, scratch.expert_outputs, stream,
                                   frame_table, bank_slots);
    } else {
        const unsigned down_blocks =
            static_cast<unsigned>((expert0.down.rows + kRowsPerBlock - 1) / kRowsPerBlock);
        const auto stock_down_launch = [&]<int G, int Bits>() {
            dispatch_down_kernel<G, Bits, Tr>
                <<<dim3(down_blocks, static_cast<unsigned>(columns * slots)), kThreads, 0,
                   stream>>>(expert0, bank0, record_stride, experts, resident_begin, ids,
                             column_error, slots, scratch.middle_encoded,
                             scratch.middle_exponent, scratch.expert_outputs, frame_table,
                             bank_slots);
        };
        if (expert0.down.group_size == 64 && expert0.down.bits == 4) {
            stock_down_launch.template operator()<64, 4>();
        } else if (expert0.down.group_size == 64) {
            stock_down_launch.template operator()<64, 5>();
        } else if (expert0.down.bits == 4) {
            stock_down_launch.template operator()<32, 4>();
        } else {
            stock_down_launch.template operator()<32, 5>();
        }
        CUDA_CHECK(cudaGetLastError());
    }
    core::graph_timing_mark_custom(core::GraphPhase::kExpertDown, false, stream);
}

template <Traversal Tr>
void dispatch_gate(const Expert& expert0, const Expert& bank0, std::uint64_t record_stride,
                   std::uint32_t experts, std::uint32_t resident_begin, const std::uint32_t* ids,
                   std::int32_t* column_error, const std::uint16_t* expert_input,
                   std::int32_t columns, std::int32_t slots, const DispatchScratch& scratch,
                   GateFunction gate, cudaStream_t stream, const std::int32_t* frame_table,
                   const std::int32_t* bank_slots, bool use_mma, bool use_down_mma) {
    const auto launch = [&]<GateFunction Gate>() {
        dispatch_pair<Gate, Tr>(expert0, bank0, record_stride, experts, resident_begin, ids,
                                column_error, expert_input, columns, slots, scratch, stream,
                                frame_table, bank_slots, use_mma, use_down_mma);
    };
    switch (gate) {
    case GateFunction::kGegluTanh: launch.template operator()<GateFunction::kGegluTanh>(); break;
    case GateFunction::kGegluTanhTwoRound:
        launch.template operator()<GateFunction::kGegluTanhTwoRound>();
        break;
    case GateFunction::kSwiglu: launch.template operator()<GateFunction::kSwiglu>(); break;
    }
}

} // namespace

void dispatch_launch(const Expert& expert0, std::uint64_t record_stride, std::uint32_t experts,
                     const std::uint32_t* ids, std::int32_t* column_error,
                     const std::uint16_t* expert_input, std::int32_t columns, std::int32_t slots,
                     const DispatchScratch& scratch, GateFunction gate, Traversal traversal,
                     cudaStream_t stream, std::uint32_t resident_begin,
                     const std::int32_t* frame_table, const StreamedBank* bank, bool decode_mma) {
    if (ids == nullptr || column_error == nullptr || expert_input == nullptr) {
        reject("dispatch received a null device routing pointer");
    }
    if (scratch.x_encoded == nullptr || scratch.x_exponent == nullptr ||
        scratch.middle_encoded == nullptr || scratch.middle_exponent == nullptr ||
        scratch.middle == nullptr || scratch.expert_outputs == nullptr) {
        reject("dispatch received a missing device scratch pointer");
    }
    require_dispatch(expert0, record_stride, experts, columns, slots);
    if (bank != nullptr) {
        if (frame_table == nullptr || bank->expert0 == nullptr || bank->slots == nullptr) {
            reject("a streamed bank needs its frame table, a record plan and a slot table");
        }
        require_geometry(*bank->expert0);
    }
    const Expert bank0 = bank != nullptr ? *bank->expert0 : expert0;
    const std::int32_t* bank_slots = bank != nullptr ? bank->slots : nullptr;
    const bool use_mma = decode_mma && decode_mma_supported(expert0, bank0, bank != nullptr,
                                                            record_stride, columns, scratch);
    const bool use_down_mma =
        decode_mma && decode_mma_down_supported(expert0, bank0, bank != nullptr, record_stride,
                                                columns, scratch);
    const auto run = [&]<Traversal Tr>() {
        dispatch_gate<Tr>(expert0, bank0, record_stride, experts, resident_begin, ids,
                          column_error, expert_input, columns, slots, scratch, gate, stream,
                          frame_table, bank_slots, use_mma, use_down_mma);
    };
    if (traversal == Traversal::k64) { run.template operator()<Traversal::k64>(); }
    else { run.template operator()<Traversal::k128>(); }
}

} // namespace infernix::ops::gemma4_moe

// The decode gate/up tensor-core route (kernels, limb encode and launcher). Last so it sees the helpers above.
#include "ops/gemma4_moe/rowsplit_a16_expert_mma.cuh"
