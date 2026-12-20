#pragma once

// DecodeExpertMMA (docs/plans/20261207-dc-26b-speed-work.md, SpeedDecode-2): the narrow (decode) dispatch
// gate/up projection with the per-group exact integer sum P_g evaluated on the int8 tensor cores instead
// of project_row's mad.wide + int64 shuffle tree. Included at the end of rowsplit_a16_expert.cu (one
// translation unit); the stock kernels stay compiled in as the oracle and as the route for every layout
// this header does not cover (see decode_mma_supported in that file).
//
// This header must be included AFTER ops/gemma4_moe/rowsplit_a16_expert.cu in the same translation
// unit: it reuses that file's unnamed-namespace helpers (resolve_record, group_contribution, Expert,
// RowSplitMatrix) verbatim so the arithmetic after P_g is the very same code, not a copy.
//
// Contract preserved (rowsplit_a16_expert.h):
//   P_g = sum_{j in group} signed_code_j * X_j                    exact integer
//   c_g = group_contribution(P_g, emax, fp16 scale)                same function as project_row
//   acc = ascending add_rn over groups, one bf16_rn                same order (ordered smem fold below)
//
// Exact evaluation of P_g (limbs as in offloaded_sparse_moe/cuda/a16_limbs.cuh, adapted):
//   X = 2048 (X >> 11) + (X & 2047), and per 16 elements one m16n8k32 MMA pair with K = the block twice:
//     A = [8c | c]  (signed bytes: Q4 8c in [-64,56], Q5 8c in [-128,120])
//     B_hi = [H1 | H0]   H1 = X >> 14 (s8), H0 = (X >> 11) & 7       -> c . (X >> 11)
//     B_lo = [L1 | L0]   L1 = (X >> 3) & 255 (u8), L0 = X & 7         -> c . (X & 2047)
//   Four blocks (one 64-element logical group) chain in the same accumulators (|hi| <= 2^20, |lo| <
//   2^22: int32 safe), then P_g = (int64(hi) << 11) + lo, so no int32 overflow of P_g can occur.
//
// What differs from the in-tree Qwen narrow_a16_mma.cuh (it does NOT transfer verbatim):
//   * the weights are row_split_k128_v1 Q4/Q5 signed codes with ONE FP16 scale per 64-element group and
//     an ascending binary32 fold of group_contribution, not NVFP4 E2M1 codes with e4m3 block scales
//     accumulated as an exact int64 S = sum_b scaled(s_b) P_b. The group sum P_g stays an exact integer,
//     the (float) fold must remain in ascending order, so K cannot be split across MMA accumulators
//     without an ordered second stage: partial groups are folded in shared memory in ascending order.
//   * the matrix is stored row by row (code bytes of a group contiguous per row), not in 144-byte
//     16-row units, so A fragments are formed from per-row 8-byte loads, and the K slot -> element map
//     is permuted (arbitrary but shared by A and B): thread t of a group owns elements 16t..16t+15,
//     MMA j uses elements 16t + 8 (j >> 1) + 2 i + (j & 1), i = 0..3.
//   * activation limbs are stored in that permuted order as four 32-bit words per (group, j, t).

#include "ops/gemma4_moe/rowsplit_a16_expert.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::gemma4_moe::mma_candidate {

constexpr int kTileRows       = 16;
constexpr int kLimbGroup      = 64;
constexpr int kLimbGroupBytes = 256; // 4 MMAs x 4 t x 16 bytes
constexpr int kMaxGroups      = 48;  // shared contribution table bound: K <= 3,072
constexpr int kLimbThreads    = 256;

// Bytes of limb scratch one activation column needs (4 bytes per element, same as the int32 X it replaces).
constexpr std::size_t limb_column_bytes(std::int32_t k) {
    return static_cast<std::size_t>(k / kLimbGroup) * kLimbGroupBytes;
}

__device__ __forceinline__ void mma_s8s8(int (&d)[4], unsigned a0, unsigned a1, unsigned a2,
                                          unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                 "{%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8u8(int (&d)[4], unsigned a0, unsigned a1, unsigned a2,
                                          unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                 "{%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// P_g reconstructed from the two exact int32 limb sums: the high term is (X >> 11) and the low term is
// (X & 2047), so P = hi * 2048 + lo. The multiply is defined for a negative hi; a signed left shift of
// a negative int64 would be undefined in C++ even though the hardware defines it.
__device__ __forceinline__ long long limb_group_sum(int hi, int lo) {
    return static_cast<long long>(hi) * 2048 + static_cast<long long>(lo);
}

// Four stored codes (one per byte, unsigned 0..2^Bits-1) -> four signed bytes c and 8c. Branch-free SWAR
// sign extension: ((u ^ S) + (128 - S)) ^ 0x80 per byte, no byte carries (each byte sum < 256).
template <int Bits>
__device__ __forceinline__ void signed_codes(unsigned u, unsigned& c, unsigned& c8) {
    constexpr unsigned kSign = 1U << (Bits - 1);
    c  = ((u ^ (kSign * 0x01010101U)) + ((128U - kSign) * 0x01010101U)) ^ 0x80808080U;
    c8 = (c << 3) & 0xF8F8F8F8U;
}

// The fragment bytes of MMA j (0..3) of a row from its eight codes words x (elements 0..7) and y
// (elements 8..15) and, for Q5, the two high-plane bytes (hh bits 0..7 of x's elements, 8..15 of y's).
template <int Bits>
__device__ __forceinline__ void row_fragment(unsigned x, unsigned y, unsigned hh, int j, unsigned& c,
                                              unsigned& c8) {
    const unsigned word = (j & 2) != 0 ? y : x;
    const int parity    = j & 1;
    unsigned u          = (word >> (4 * parity)) & 0x0F0F0F0FU;
    if constexpr (Bits == 5) {
        const unsigned high_byte = (hh >> (8 * (j >> 1))) & 0xFFU;
        const unsigned spread    = (high_byte >> parity) & 0x55U;
        u |= (spread * 0x00410410U) & 0x10101010U;
    }
    signed_codes<Bits>(u, c, c8);
}

// Per (column): the canonical A16 exponent, then the activation limbs. One CTA per column. The record
// (group, j, t) is 16 bytes: H1 | H0 | L1 | L0 words, byte i = element 64 group + 16 t + 8 (j>>1) + 2 i + (j&1).
__global__ __launch_bounds__(kLimbThreads) void encode_a16_limbs_slots_kernel(
    const std::uint16_t* __restrict__ values, std::int32_t count, std::uint8_t* __restrict__ limbs,
    std::int32_t* __restrict__ exponent_out) {
    __shared__ unsigned warp_keys[kLimbThreads / 32];
    __shared__ int column_exponent;
    const int slot = static_cast<int>(blockIdx.x);
    const std::uint16_t* column = values + static_cast<std::size_t>(slot) * count;
    const int tid = static_cast<int>(threadIdx.x);
    unsigned key  = 0;
    for (int i = tid; i < count; i += kLimbThreads) {
        const unsigned magnitude = column[i] & 0x7FFFU;
        key                      = magnitude > key ? magnitude : key;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned other = __shfl_down_sync(0xffffffffu, key, offset);
        key                  = other > key ? other : key;
    }
    if ((tid & 31) == 0) { warp_keys[tid >> 5] = key; }
    __syncthreads();
    if (tid == 0) {
        unsigned largest = 0;
        for (int warp = 0; warp < kLimbThreads / 32; ++warp) {
            largest = warp_keys[warp] > largest ? warp_keys[warp] : largest;
        }
        const int emax = largest >= 0x7F80U
                             ? canon::kA16NonFinite
                             : (largest >> 7) == 0 ? 1 : static_cast<int>(largest >> 7);
        column_exponent    = emax;
        exponent_out[slot] = emax;
    }
    __syncthreads();
    const int emax = column_exponent;
    uint4* destination = reinterpret_cast<uint4*>(limbs + static_cast<std::size_t>(slot) * count * 4);
    const int records  = (count / kLimbGroup) * 16;
    for (int r = tid; r < records; r += kLimbThreads) {
        const int group = r >> 4, j = (r >> 2) & 3, t = r & 3;
        const int first = group * kLimbGroup + 16 * t + 8 * (j >> 1) + (j & 1);
        unsigned h1 = 0, h0 = 0, l1 = 0, l0 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::int32_t x =
                emax == canon::kA16NonFinite ? 0 : canon::a16_value(column[first + 2 * i], emax);
            h1 |= (static_cast<unsigned>(x >> 14) & 0xFFU) << (8 * i);
            h0 |= (static_cast<unsigned>(x >> 11) & 0x07U) << (8 * i);
            l1 |= (static_cast<unsigned>(x >> 3) & 0xFFU) << (8 * i);
            l0 |= (static_cast<unsigned>(x) & 0x07U) << (8 * i);
        }
        destination[r] = make_uint4(h1, h0, l1, l0);
    }
}

// One CTA = one 16-row tile of one (column, slot) pair: warp (m, part) computes the group contributions
// of matrix m (0 gate, 1 up) for its K part into shared memory; the 32 fold threads then add each row's
// contributions in ascending group order, and 16 threads write the GeGLU middle. Q4/Q5, group 64 only.
template <int Bits, GateFunction Gate, int KSplit>
__global__ __launch_bounds__(64 * KSplit) void dispatch_gate_up_mma_kernel(
    Expert expert0, Expert bank0, std::uint64_t record_stride, std::uint32_t experts,
    std::uint32_t resident_begin, const std::uint32_t* __restrict__ ids,
    std::int32_t* __restrict__ column_error, std::int32_t slots,
    const std::uint8_t* __restrict__ x_limbs, const std::int32_t* __restrict__ x_exponent,
    std::uint16_t* __restrict__ middle, std::uint16_t* __restrict__ gate_values,
    std::uint16_t* __restrict__ up_values, const std::int32_t* __restrict__ frame_table,
    const std::int32_t* __restrict__ bank_slots) {
    __shared__ float contribution[2][kTileRows][kMaxGroups + 1];
    __shared__ std::uint16_t folded[2][kTileRows];
    const int pair   = static_cast<int>(blockIdx.y);
    const int column = pair / slots;
    const int tid    = static_cast<int>(threadIdx.x);
    const int row0   = static_cast<int>(blockIdx.x) * kTileRows;
    std::uint16_t* destination = middle + static_cast<std::size_t>(pair) * expert0.gate.rows;
    const auto write_all = [&](std::uint16_t value) {
        if (tid < kTileRows) { destination[row0 + tid] = value; }
    };
    const std::uint32_t id = __ldg(ids + pair);
    if (__ldg(column_error + column) != 0) { write_all(0x7FC0U); return; }
    const Resolved record = resolve_record(id, experts, resident_begin, frame_table, expert0, bank0,
                                           bank_slots, record_stride);
    if (record.error == -1) { write_all(0x7FC0U); return; }
    if (record.error < 0) {
        if (tid == 0) { atomicExch(column_error + column, 1); }
        write_all(0x7FC0U);
        return;
    }
    const Expert& expert = record.expert;
    const int emax       = __ldg(x_exponent + column);
    if (emax < 0) { // non-finite column: project_row returns the canonical NaN for gate and up
        if (tid < kTileRows) {
            destination[row0 + tid] = canon::gate_mul_bf16<Gate>(0x7FC0U, 0x7FC0U);
            if (gate_values != nullptr) {
                gate_values[static_cast<std::size_t>(pair) * expert.gate.rows + row0 + tid] = 0x7FC0U;
                up_values[static_cast<std::size_t>(pair) * expert.gate.rows + row0 + tid]   = 0x7FC0U;
            }
        }
        return;
    }
    const int groups = expert.gate.k / kLimbGroup;
    const int lane = tid & 31, warp = tid >> 5;
    const int m = warp & 1, part = warp >> 1;
    const int g = lane >> 2, t = lane & 3;
    const int per_part = (groups + KSplit - 1) / KSplit;
    const int first    = part * per_part;
    const int last     = min(groups, first + per_part);
    const RowSplitMatrix& matrix = m != 0 ? expert.up : expert.gate;
    const std::uint8_t* codes_a = matrix.codes +
                                  static_cast<std::size_t>(row0 + g) * matrix.base_row_bytes + 8 * t;
    const std::uint8_t* codes_b = codes_a + static_cast<std::size_t>(8) * matrix.base_row_bytes;
    const std::uint8_t* high_a  = nullptr;
    const std::uint8_t* high_b  = nullptr;
    if constexpr (Bits == 5) {
        high_a = matrix.high + static_cast<std::size_t>(row0 + g) * matrix.high_row_bytes + 2 * t;
        high_b = high_a + static_cast<std::size_t>(8) * matrix.high_row_bytes;
    }
    const std::uint8_t* scale_a =
        matrix.scales + static_cast<std::size_t>(row0 + g) * matrix.scale_row_bytes;
    const std::uint8_t* scale_b = scale_a + static_cast<std::size_t>(8) * matrix.scale_row_bytes;
    const std::uint8_t* limbs =
        x_limbs + static_cast<std::size_t>(column) * groups * kLimbGroupBytes + 16 * t;
#pragma unroll 4
    for (int group = first; group < last; ++group) {
        const uint2 ca = __ldg(reinterpret_cast<const uint2*>(codes_a + group * 32));
        const uint2 cb = __ldg(reinterpret_cast<const uint2*>(codes_b + group * 32));
        unsigned ha = 0, hb = 0;
        if constexpr (Bits == 5) {
            ha = __ldg(reinterpret_cast<const std::uint16_t*>(high_a + group * 8));
            hb = __ldg(reinterpret_cast<const std::uint16_t*>(high_b + group * 8));
        }
        std::uint16_t sa = 0, sb = 0;
        if (t == 0) {
            sa = __ldg(reinterpret_cast<const std::uint16_t*>(scale_a + group * 2));
            sb = __ldg(reinterpret_cast<const std::uint16_t*>(scale_b + group * 2));
        }
        const std::uint8_t* limb_group = limbs + static_cast<std::size_t>(group) * kLimbGroupBytes;
        uint4 limb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            limb[j] = __ldg(reinterpret_cast<const uint4*>(limb_group + 64 * j));
        }
        int hi[4] = {0, 0, 0, 0};
        int lo[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned ca_c, ca_8, cb_c, cb_8;
            row_fragment<Bits>(ca.x, ca.y, ha, j, ca_c, ca_8);
            row_fragment<Bits>(cb.x, cb.y, hb, j, cb_c, cb_8);
            mma_s8s8(hi, ca_8, cb_8, ca_c, cb_c, limb[j].x, limb[j].y);
            mma_s8u8(lo, ca_8, cb_8, ca_c, cb_c, limb[j].z, limb[j].w);
        }
        if (t == 0) {
            const long long pa = limb_group_sum(hi[0], lo[0]);
            const long long pb = limb_group_sum(hi[2], lo[2]);
            contribution[m][g][group] =
                group_contribution(pa, emax, __half2float(__ushort_as_half(sa)));
            contribution[m][g + 8][group] =
                group_contribution(pb, emax, __half2float(__ushort_as_half(sb)));
        }
    }
    __syncthreads();
    if (tid < 2 * kTileRows) {
        const int mm = tid >> 4, row = tid & 15;
        float acc = 0.0F;
        for (int group = 0; group < groups; ++group) {
            acc = canon::add_rn(acc, contribution[mm][row][group]);
        }
        folded[mm][row] = canon::f32_to_bf16_rn(acc);
    }
    __syncthreads();
    if (tid < kTileRows) {
        const std::uint16_t gate_value = folded[0][tid];
        const std::uint16_t up_value   = folded[1][tid];
        destination[row0 + tid]        = canon::gate_mul_bf16<Gate>(gate_value, up_value);
        if (gate_values != nullptr) {
            gate_values[static_cast<std::size_t>(pair) * expert.gate.rows + row0 + tid] = gate_value;
            up_values[static_cast<std::size_t>(pair) * expert.gate.rows + row0 + tid]   = up_value;
        }
    }
}

// One CTA = one 16-row tile of one (column, slot) pair of the down projection. The four (or KSplit)
// warps own disjoint ascending K ranges of the same 16 rows; t == 0 lanes write each group's exact
// group_contribution into shared memory, and one thread per row folds the groups in ascending order
// with add_rn, exactly project_row's float order. The activation is the pair's own middle column, so
// the limb planes are indexed by pair, not by the call's column. Down has 2816 rows / 704 K (11
// logical groups) on the 26B bank; physical padding groups past k/64 are never read.
template <int Bits, int KSplit>
__global__ __launch_bounds__(64 * KSplit) void dispatch_down_mma_kernel(
    Expert expert0, Expert bank0, std::uint64_t record_stride, std::uint32_t experts,
    std::uint32_t resident_begin, const std::uint32_t* __restrict__ ids,
    std::int32_t* __restrict__ column_error, std::int32_t slots,
    const std::uint8_t* __restrict__ middle_limbs, const std::int32_t* __restrict__ middle_exponent,
    std::uint16_t* __restrict__ outputs, const std::int32_t* __restrict__ frame_table,
    const std::int32_t* __restrict__ bank_slots) {
    __shared__ float contribution[kTileRows][kMaxGroups + 1];
    __shared__ std::uint16_t folded[kTileRows];
    const int pair   = static_cast<int>(blockIdx.y);
    const int column = pair / slots;
    const int tid    = static_cast<int>(threadIdx.x);
    const int row0   = static_cast<int>(blockIdx.x) * kTileRows;
    std::uint16_t* destination = outputs + static_cast<std::size_t>(pair) * expert0.down.rows;
    const auto write_all = [&](std::uint16_t value) {
        if (tid < kTileRows) { destination[row0 + tid] = value; }
    };
    const std::uint32_t id = __ldg(ids + pair);
    if (__ldg(column_error + column) != 0) { write_all(0x7FC0U); return; }
    const Resolved record = resolve_record(id, experts, resident_begin, frame_table, expert0, bank0,
                                           bank_slots, record_stride);
    if (record.error == -1) { write_all(0x7FC0U); return; }
    if (record.error < 0) {
        if (tid == 0) { atomicExch(column_error + column, 1); }
        write_all(0x7FC0U);
        return;
    }
    const Expert& expert = record.expert;
    const int emax       = __ldg(middle_exponent + pair);
    if (emax < 0) { // project_row's canonical NaN for a non-finite middle column
        write_all(0x7FC0U);
        return;
    }
    const int groups = expert.down.k / kLimbGroup;
    const int lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int per_part = (groups + KSplit - 1) / KSplit;
    const int first    = warp * per_part;
    const int last     = min(groups, first + per_part);
    const RowSplitMatrix& matrix = expert.down;
    const std::uint8_t* codes_a = matrix.codes +
                                  static_cast<std::size_t>(row0 + g) * matrix.base_row_bytes + 8 * t;
    const std::uint8_t* codes_b = codes_a + static_cast<std::size_t>(8) * matrix.base_row_bytes;
    const std::uint8_t* high_a  = nullptr;
    const std::uint8_t* high_b  = nullptr;
    if constexpr (Bits == 5) {
        high_a = matrix.high + static_cast<std::size_t>(row0 + g) * matrix.high_row_bytes + 2 * t;
        high_b = high_a + static_cast<std::size_t>(8) * matrix.high_row_bytes;
    }
    const std::uint8_t* scale_a =
        matrix.scales + static_cast<std::size_t>(row0 + g) * matrix.scale_row_bytes;
    const std::uint8_t* scale_b = scale_a + static_cast<std::size_t>(8) * matrix.scale_row_bytes;
    const std::uint8_t* limbs =
        middle_limbs + static_cast<std::size_t>(pair) * groups * kLimbGroupBytes + 16 * t;
#pragma unroll 4
    for (int group = first; group < last; ++group) {
        const uint2 ca = __ldg(reinterpret_cast<const uint2*>(codes_a + group * 32));
        const uint2 cb = __ldg(reinterpret_cast<const uint2*>(codes_b + group * 32));
        unsigned ha = 0, hb = 0;
        if constexpr (Bits == 5) {
            ha = __ldg(reinterpret_cast<const std::uint16_t*>(high_a + group * 8));
            hb = __ldg(reinterpret_cast<const std::uint16_t*>(high_b + group * 8));
        }
        std::uint16_t sa = 0, sb = 0;
        if (t == 0) {
            sa = __ldg(reinterpret_cast<const std::uint16_t*>(scale_a + group * 2));
            sb = __ldg(reinterpret_cast<const std::uint16_t*>(scale_b + group * 2));
        }
        const std::uint8_t* limb_group = limbs + static_cast<std::size_t>(group) * kLimbGroupBytes;
        uint4 limb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            limb[j] = __ldg(reinterpret_cast<const uint4*>(limb_group + 64 * j));
        }
        int hi[4] = {0, 0, 0, 0};
        int lo[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned ca_c, ca_8, cb_c, cb_8;
            row_fragment<Bits>(ca.x, ca.y, ha, j, ca_c, ca_8);
            row_fragment<Bits>(cb.x, cb.y, hb, j, cb_c, cb_8);
            mma_s8s8(hi, ca_8, cb_8, ca_c, cb_c, limb[j].x, limb[j].y);
            mma_s8u8(lo, ca_8, cb_8, ca_c, cb_c, limb[j].z, limb[j].w);
        }
        if (t == 0) {
            contribution[g][group] = group_contribution(limb_group_sum(hi[0], lo[0]), emax,
                                                       __half2float(__ushort_as_half(sa)));
            contribution[g + 8][group] = group_contribution(limb_group_sum(hi[2], lo[2]), emax,
                                                            __half2float(__ushort_as_half(sb)));
        }
    }
    __syncthreads();
    if (tid < kTileRows) {
        float acc = 0.0F;
        for (int group = 0; group < groups; ++group) {
            acc = canon::add_rn(acc, contribution[tid][group]);
        }
        folded[tid] = canon::f32_to_bf16_rn(acc);
    }
    __syncthreads();
    if (tid < kTileRows) { destination[row0 + tid] = folded[tid]; }
}

// Host launch: limb encode of the column(s), then the gate/up kernel with the in-CTA K split of 4.
// The limb planes live in scratch.x_limbs (aliases the int32 x_encoded region: 4 bytes per element
// either way), so nothing is allocated. The down projection has its own per-pair limb planes below.
void gate_up_launch(const Expert& expert0, const Expert& bank0, std::uint64_t record_stride,
                    std::uint32_t experts, std::uint32_t resident_begin, const std::uint32_t* ids,
                    std::int32_t* column_error, const std::uint16_t* expert_input,
                    std::int32_t columns, std::int32_t slots, const DispatchScratch& scratch,
                    GateFunction gate, cudaStream_t stream, const std::int32_t* frame_table,
                    const std::int32_t* bank_slots) {
    encode_a16_limbs_slots_kernel<<<static_cast<unsigned>(columns), kLimbThreads, 0, stream>>>(
        expert_input, expert0.gate.k, scratch.x_limbs, scratch.x_exponent);
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid(static_cast<unsigned>(expert0.gate.rows / kTileRows),
                    static_cast<unsigned>(columns * slots));
    const auto launch = [&]<int Bits, GateFunction Gate>() {
        dispatch_gate_up_mma_kernel<Bits, Gate, 4><<<grid, 64 * 4, 0, stream>>>(
            expert0, bank0, record_stride, experts, resident_begin, ids, column_error, slots,
            scratch.x_limbs, scratch.x_exponent, scratch.middle, nullptr, nullptr, frame_table,
            bank_slots);
    };
    const auto by_gate = [&]<int Bits>() {
        switch (gate) {
        case GateFunction::kGegluTanh:
            launch.template operator()<Bits, GateFunction::kGegluTanh>();
            break;
        case GateFunction::kGegluTanhTwoRound:
            launch.template operator()<Bits, GateFunction::kGegluTanhTwoRound>();
            break;
        case GateFunction::kSwiglu:
            launch.template operator()<Bits, GateFunction::kSwiglu>();
            break;
        }
    };
    if (expert0.gate.bits == 4) {
        by_gate.template operator()<4>();
    } else {
        by_gate.template operator()<5>();
    }
    CUDA_CHECK(cudaGetLastError());
}

// The down projection's activation limb encode: one CTA per (column, slot) pair, replacing the stock
// int32 middle encode. `count` is down.k (704 on the 26B bank) and `pairs` is columns * slots.
void encode_middle_limbs_launch(const std::uint16_t* middle, std::int32_t count, std::int32_t pairs,
                                std::uint8_t* limbs, std::int32_t* exponent, cudaStream_t stream) {
    encode_a16_limbs_slots_kernel<<<static_cast<unsigned>(pairs), kLimbThreads, 0, stream>>>(
        middle, count, limbs, exponent);
    CUDA_CHECK(cudaGetLastError());
}

// One down projection over already limb-encoded pair columns. The bounded schedule set measured on the
// real layer bank selected KSplit 2 for Q4 and 4 for Q5: the Q4 bank is narrower per row, so two warps
// per CTA keep more CTAs resident and beat four at widths 3 and 8 (ks2 median 16.19/33.90 us vs
// 16.95/38.25), while Q5's wider rows favor four (18.74 us at width 3 vs 20.40). k = 11 groups is
// covered as 3/3/3/2 (or 6/5); the ordered shared fold is independent of the split, so every KSplit
// is bit-identical.
void down_launch(const Expert& expert0, const Expert& bank0, std::uint64_t record_stride,
                 std::uint32_t experts, std::uint32_t resident_begin, const std::uint32_t* ids,
                 std::int32_t* column_error, std::int32_t columns, std::int32_t slots,
                 const std::uint8_t* middle_limbs, const std::int32_t* middle_exponent,
                 std::uint16_t* outputs, cudaStream_t stream,
                 const std::int32_t* frame_table, const std::int32_t* bank_slots) {
    const dim3 grid(static_cast<unsigned>(expert0.down.rows / kTileRows),
                    static_cast<unsigned>(columns * slots));
    if (expert0.down.bits == 4) {
        dispatch_down_mma_kernel<4, 2><<<grid, 64 * 2, 0, stream>>>(
            expert0, bank0, record_stride, experts, resident_begin, ids, column_error, slots,
            middle_limbs, middle_exponent, outputs, frame_table, bank_slots);
    } else {
        dispatch_down_mma_kernel<5, 4><<<grid, 64 * 4, 0, stream>>>(
            expert0, bank0, record_stride, experts, resident_begin, ids, column_error, slots,
            middle_limbs, middle_exponent, outputs, frame_table, bank_slots);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::gemma4_moe::mma_candidate

static_assert(infernix::ops::gemma4_moe::mma_candidate::kMaxGroups ==
              infernix::ops::gemma4_moe::mma_candidate::kDecodeMmaMaxGroups);
static_assert(infernix::ops::gemma4_moe::mma_candidate::kTileRows ==
              infernix::ops::gemma4_moe::mma_candidate::kDecodeMmaTileRows);
