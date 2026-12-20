#include "ops/launcher/gemma4_attention.h"

#include "core/device.h"
#include "core/graph_timing.h"
#include "core/temporary_switches.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/gemma4_fp8_kv.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/launcher/gemma4_attention_tile.cuh"
#include "ops/softmax_attention/common/causal_tile_io.cuh"

#include <cuda_bf16.h>

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

// One CTA per (KV head, context chunk) covers every query head of the group and every query column
// of the call: rows are (token, head_in_group) pairs. K and V are staged once for all rows, and the
// score / PV products run on BF16 tensor cores. 128 output columns per warp; the four column-group
// warps of a row group also own one 128-dim quarter of the QK contraction each, so the score split
// (quarters 0,1,2,3 added in order) is independent of the call width.
constexpr int kD                = 512;
constexpr int kBc               = 16;
constexpr int kColGroups        = 4;
constexpr int kCols             = kD / kColGroups; // 128
constexpr int kRowTile          = 16;
constexpr int kMaxRows          = 4 * kRowTile;
constexpr int kRowsPerCta       = 2 * kRowTile; // widest local row set a CTA carries
constexpr int kMinChunkKeys     = 128;
constexpr int kCombineThreads   = 128;
constexpr int kCombineBatch     = 8;
constexpr int kMaxChunks        = 128;
constexpr int kQkNt             = kBc / 8;
constexpr int kQkKsPerGroup     = (kD / kColGroups) / 16; // 8 k16 steps per QK quarter
constexpr int kPvNt             = kCols / 8;              // 16 n8 tiles per output group
constexpr int kPvHalf           = kPvNt / 2;
constexpr int kPvKs             = kBc / 16;              // one k16 step per key tile

static_assert(kColGroups * kRowTile == 64);
static_assert(kPvKs == 1);
static_assert(kPagedKVPageSize % kBc == 0);

template <int RowGroups>
constexpr std::size_t packed_shared_bytes() {
    constexpr std::size_t rows = kRowTile * RowGroups;
    return sizeof(__nv_bfloat16) * (rows + 2 * kBc) * kD +
           sizeof(float) * RowGroups * kColGroups * 32 * 8;
}

// Natural-unit online softmax state of one row in one lane's register slice. The wide D512
// tensor-core kernel uses a log2 row; the stock narrow decode kernel and its combine use natural
// units, so the merge is the existing gemma4_decode_d512_combine arithmetic.
struct PackedSoftmaxRow {
    float maximum;
    float sum;

    __device__ PackedSoftmaxRow() : maximum(-INFINITY), sum(0.0f) {}
};

__device__ __forceinline__ float exp_weight(float score, float next_maximum) {
    return score == -INFINITY ? 0.0f : expf(score - next_maximum);
}

// One query row's [begin, end) slice of the pinned chunk plan, identical to the stock narrow
// kernel's formula. `begin` may exceed `end` (empty chunk).
__device__ __forceinline__ void packed_row_range(int position, int chunk, int chunks, int window,
                                                 int& begin, int& end) {
    const int first   = window == 0 ? 0 : max(0, position + 1 - window);
    const int visible = max(position + 1 - first, 0);
    int span          = (visible + chunks - 1) / chunks;
    span              = (max(span, kMinChunkKeys) + 7) / 8 * 8;
    begin             = first + chunk * span;
    end               = min(position + 1, begin + span);
}

// grid (kv heads, chunks, row splits); block = 4 * RowGroups warps. A call wider than 32 rows is
// split into ceil(rows/32) CTAs that each carry at most 32 rows: the per-row arithmetic (QK
// quarter split, 16-key tiles, 128-column groups) is identical in every split, only more CTAs
// stage the same K/V tile.
//
// Warp w of row group g = w / 4 and column group c = w % 4:
//   * stages its share of the K/V tile (all warps join staging),
//   * contracts dimensions [128 c, 128 c + 128) of QK for rows [16 g, 16 g + 16) and publishes the
//     partial score fragment to shared; after a barrier every warp forms the score by adding the
//     four quarters in order c = 0,1,2,3,
//   * owns output columns [128 c, 128 c + 128) for its rows and runs PV on those columns.
// Rows are token * group + head_in_group; `row_offset` is this split's first row, and the padding
// rows of the last 16-row group are zeroed and never written. Keys are masked per row with the
// row's own [begin, end) and mapped page; a fully masked tile updates nothing.
template <Gemma4KvFormat Fmt, int RowGroups>
__global__ void __launch_bounds__(128 * RowGroups, (RowGroups <= 2 ? 2 : 1))
    gemma4_decode_d512_packed_kernel(
        const __nv_bfloat16* __restrict__ q, const void* __restrict__ k_pages,
        const void* __restrict__ v_pages, const __half* __restrict__ k_scales,
        const __half* __restrict__ v_scales, const std::int32_t* __restrict__ block_table,
        const std::int32_t* __restrict__ positions, __nv_bfloat16* __restrict__ out,
        float* __restrict__ partial, float* __restrict__ partial_stats, std::int32_t q_heads,
        std::int32_t kv_heads, std::int32_t group, std::int32_t chunks, std::int32_t window,
        float scale, std::int32_t logical_pages, std::int32_t physical_pages, std::int32_t rows) {
    constexpr bool kQuantKv = Fmt != Gemma4KvFormat::BFloat16;
    constexpr int QRows     = kRowTile * RowGroups;
    constexpr int Threads   = 128 * RowGroups;
    constexpr unsigned FullMask = 0xffffffffu;
    static_assert(QRows <= kMaxRows);

    extern __shared__ __align__(16) __nv_bfloat16 packed_smem[];
    __nv_bfloat16* q_s = packed_smem;
    __nv_bfloat16* k_s = q_s + QRows * kD;
    __nv_bfloat16* v_s = k_s + kBc * kD;
    float* score_s     = reinterpret_cast<float*>(v_s + kBc * kD); // [RowGroups][4][32][8]

    __shared__ int segment[2]; // first union key (inclusive), last union key (exclusive)

    const int kvh   = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int rg    = warp / kColGroups;
    const int cg    = warp - rg * kColGroups;
    const int row_base = rg * kRowTile;          // local row inside this split
    const int row_offset = static_cast<int>(blockIdx.z) * (kRowTile * RowGroups);
    const int row_start = row_offset + row_base; // global row

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    const unsigned q_lane_base =
        smem_addr(q_s) + static_cast<unsigned>((row_base + a_rowoff) * (kD * 2));
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);
    const unsigned k_lane_base = smem_addr(k_s) + static_cast<unsigned>(b_rin * (kD * 2)) +
                                 (static_cast<unsigned>(lane >> 4) * (8 * kD * 2));
    const unsigned k_as        = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r         = static_cast<unsigned>(b_rin << 4);
    const unsigned v_lane_base = smem_addr(v_s) +
                                 static_cast<unsigned>(((lane >> 3) & 1) * (8 * kD * 2)) +
                                 static_cast<unsigned>(b_rin * (kD * 2));
    const unsigned v_as = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r  = static_cast<unsigned>(b_rin << 4);

    const int local_rows = min(kRowTile * RowGroups, rows - row_offset);
    if (tid == 0) {
        segment[0] = INT_MAX;
        segment[1] = 0;
    }
    __syncthreads();
    if (tid < local_rows) {
        const int row      = row_offset + tid;
        const int position = __ldg(positions + row / static_cast<int>(group));
        int begin = 0;
        int end   = 0;
        packed_row_range(position, chunk, static_cast<int>(chunks), static_cast<int>(window), begin,
                         end);
        if (begin < end) {
            atomicMin(&segment[0], begin);
            atomicMax(&segment[1], end);
        }
    }
    __syncthreads();

    // Stage every Q row of the call. A padded row of the final 16-row group stages zeros and is
    // masked throughout, and its output is never written.
    {
        constexpr int VecPerRow = kD / 8;
        for (int chunk_index = tid; chunk_index < QRows * VecPerRow; chunk_index += Threads) {
            const int local  = chunk_index / VecPerRow;
            const int d      = (chunk_index % VecPerRow) * 8;
            __nv_bfloat16* p = &q_s[local * kD + causal_swizzle(local, d)];
            if (row_offset + local < rows) {
                const int row   = row_offset + local;
                const int token = row / static_cast<int>(group);
                const int h     = row - token * static_cast<int>(group);
                const std::int64_t qh =
                    static_cast<std::int64_t>(kvh) * group + h;
                cp_async<16, Cache::cg>(
                    p, q + (static_cast<std::int64_t>(token) * q_heads + qh) * kD + d);
            } else {
                store_vec(p, make_int4(0, 0, 0, 0));
            }
        }
    }
    cp_commit();

    const int block_begin = segment[0] < segment[1] ? segment[0] / kBc : 0;
    const int block_end   = segment[0] < segment[1] ? (segment[1] + kBc - 1) / kBc : 0;
    const int last_key    = segment[1] - 1; // union end (exclusive) minus one
    const auto physical_of = [&](int block) {
        const int page = (block * kBc) >> kPagedKVPageShift;
        if (page >= logical_pages) { return -1; }
        const int physical = block_table[page];
        return physical >= 0 && physical < physical_pages ? physical : -1;
    };

    const auto stage_tile = [&](void* dst, const void* pages, const __half* scales, int mapped,
                                int k0) {
        if constexpr (kQuantKv) {
            gemma4_stage_quant_codes<kD, kBc, Threads>(
                static_cast<__nv_bfloat16*>(dst), static_cast<const std::uint8_t*>(pages), kv_heads,
                kvh, mapped, k0, last_key, tid);
        } else {
            gemma4_stage_keys<kD, kD, kBc, Threads>(static_cast<__nv_bfloat16*>(dst),
                                                    static_cast<const __nv_bfloat16*>(pages),
                                                    kv_heads, kvh, mapped, k0, last_key, 0, tid);
        }
    };
    const auto expand_tile = [&](__nv_bfloat16* dst, const __half* scales, int mapped, int k0) {
        Gemma4QuantStage<kD, kBc, Threads> staged;
        gemma4_load_quant_stage<kD, kBc, Threads, kGemma4KvFp8Group, 2>(
            staged, dst, scales, kv_heads, kvh, mapped, k0, last_key, tid);
        __syncthreads();
        gemma4_expand_quant_stage<kD, kBc, Threads, std::uint8_t>(staged, dst, 0, tid);
    };

    int physical = block_begin < block_end ? physical_of(block_begin) : -1;
    if (block_begin < block_end) { stage_tile(k_s, k_pages, k_scales, physical, block_begin * kBc); }
    cp_commit();

    // A row's own [begin, end) of this chunk (row0 = row_base + gid, row1 = row0 + 8). Computed
    // once: it depends only on the row's position and the pinned chunk count.
    int begin0 = 0, end0 = 0, begin1 = 0, end1 = 0;
    if (row_start + gid < rows) {
        const int row      = row_start + gid;
        const int position = __ldg(positions + row / static_cast<int>(group));
        packed_row_range(position, chunk, static_cast<int>(chunks), static_cast<int>(window), begin0,
                         end0);
    }
    if (row_start + gid + 8 < rows) {
        const int row      = row_start + gid + 8;
        const int position = __ldg(positions + row / static_cast<int>(group));
        packed_row_range(position, chunk, static_cast<int>(chunks), static_cast<int>(window), begin1,
                         end1);
    }
    const bool active_rows = row_start < rows;

    float acc[kPvNt][4];
#pragma unroll
    for (int n = 0; n < kPvNt; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }
    PackedSoftmaxRow state0, state1;

    for (int block = block_begin; block < block_end; ++block) {
        const int k0            = block * kBc;
        const bool mapped       = physical >= 0;
        const int next_physical = block + 1 < block_end ? physical_of(block + 1) : physical;

        cp_wait<0>();
        __syncthreads();
        if constexpr (kQuantKv) {
            expand_tile(k_s, k_scales, physical, k0);
            __syncthreads();
        }
        stage_tile(v_s, v_pages, v_scales, physical, k0);
        cp_commit();

        // QK: this warp contracts its own 128-dim quarter of every row of its 16-row group.
        __align__(16) float score[kQkNt][4];
        if (active_rows) {
#pragma unroll
            for (int nt = 0; nt < kQkNt; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
            }
            unsigned af[2][4];
            unsigned bf[2][kQkNt][2];
            const auto load = [&](unsigned (&a)[4], unsigned (&b)[kQkNt][2], int k) {
                const unsigned ck = static_cast<unsigned>(k << 5);
                ldmatrix_x4(a[0], a[1], a[2], a[3],
                            causal_swizzle_address(q_lane_base, ck, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < kQkNt; nt2 += 2) {
                    ldmatrix_x4(
                        b[nt2][0], b[nt2][1], b[nt2 + 1][0], b[nt2 + 1][1],
                        causal_swizzle_address(k_lane_base + static_cast<unsigned>(nt2 * (8 * kD * 2)),
                                               ck, k_as, k_r));
                }
            };
            const int k_lo = cg * kQkKsPerGroup;
            load(af[0], bf[0], k_lo);
#pragma unroll
            for (int i = 0; i < kQkKsPerGroup; ++i) {
                const int cur = i & 1;
                if (i + 1 < kQkKsPerGroup) { load(af[cur ^ 1], bf[cur ^ 1], k_lo + i + 1); }
#pragma unroll
                for (int nt = 0; nt < kQkNt; ++nt) {
                    mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[cur][0],
                             af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0], bf[cur][nt][1]);
                }
            }
            float* slot = score_s + (rg * kColGroups + cg) * 256 + lane * 8;
            *reinterpret_cast<float4*>(slot)     = *reinterpret_cast<const float4*>(&score[0][0]);
            *reinterpret_cast<float4*>(slot + 4) = *reinterpret_cast<const float4*>(&score[1][0]);
        }

        cp_wait<0>();
        __syncthreads();

        // Add the four quarters in the fixed order 0,1,2,3. Identical operands and order in every
        // column-group warp, so all four hold bit-identical scores.
        if (active_rows) {
            const float* base = score_s + (rg * kColGroups) * 256 + lane * 8;
#pragma unroll
            for (int part = 0; part < kColGroups; ++part) {
                const float4 lo = *reinterpret_cast<const float4*>(base + part * 256);
                const float4 hi = *reinterpret_cast<const float4*>(base + part * 256 + 4);
                if (part == 0) {
                    score[0][0] = lo.x;
                    score[0][1] = lo.y;
                    score[0][2] = lo.z;
                    score[0][3] = lo.w;
                    score[1][0] = hi.x;
                    score[1][1] = hi.y;
                    score[1][2] = hi.z;
                    score[1][3] = hi.w;
                } else {
                    score[0][0] += lo.x;
                    score[0][1] += lo.y;
                    score[0][2] += lo.z;
                    score[0][3] += lo.w;
                    score[1][0] += hi.x;
                    score[1][1] += hi.y;
                    score[1][2] += hi.z;
                    score[1][3] += hi.w;
                }
            }
            // The tensor-core dot is the raw BF16 contraction; the attention scale is one FP32
            // multiply afterwards (the wide D512 kernel's placement).
            if (scale != 1.0f) {
#pragma unroll
                for (int nt = 0; nt < kQkNt; ++nt) {
                    score[nt][0] *= scale;
                    score[nt][1] *= scale;
                    score[nt][2] *= scale;
                    score[nt][3] *= scale;
                }
            }
        }

        if constexpr (kQuantKv) {
            expand_tile(v_s, v_scales, physical, k0);
            __syncthreads();
        }
        if (block + 1 < block_end) {
            physical = next_physical;
            stage_tile(k_s, k_pages, k_scales, physical, (block + 1) * kBc);
            cp_commit();
        }

        if (active_rows) {
            __align__(16) float masked[kQkNt][4];
#pragma unroll
            for (int nt = 0; nt < kQkNt; ++nt) {
                const int key = k0 + nt * 8 + 2 * lid;
                const bool v00 = mapped && key >= begin0 && key < end0;
                const bool v01 = mapped && key + 1 >= begin0 && key + 1 < end0;
                const bool v10 = mapped && key >= begin1 && key < end1;
                const bool v11 = mapped && key + 1 >= begin1 && key + 1 < end1;
                masked[nt][0] = score[nt][0];
                masked[nt][1] = score[nt][1];
                masked[nt][2] = score[nt][2];
                masked[nt][3] = score[nt][3];
                if (!v00) { masked[nt][0] = -INFINITY; }
                if (!v01) { masked[nt][1] = -INFINITY; }
                if (!v10) { masked[nt][2] = -INFINITY; }
                if (!v11) { masked[nt][3] = -INFINITY; }
            }
            float m0 = -INFINITY;
            float m1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < kQkNt; ++nt) {
                m0 = fmaxf(m0, fmaxf(masked[nt][0], masked[nt][1]));
                m1 = fmaxf(m1, fmaxf(masked[nt][2], masked[nt][3]));
            }
            m0 = warp_max<4>(m0, FullMask);
            m1 = warp_max<4>(m1, FullMask);
            // The two rows are updated with their own maxima; the PV fragment carries both rows'
            // P values, so the rescale is applied per row.
            const float next0 = m0 == -INFINITY ? state0.maximum : fmaxf(state0.maximum, m0);
            const float next1 = m1 == -INFINITY ? state1.maximum : fmaxf(state1.maximum, m1);
            const float alpha0 = (m0 == -INFINITY || state0.maximum == -INFINITY)
                                     ? (m0 == -INFINITY ? 1.0f : 0.0f)
                                     : expf(state0.maximum - next0);
            const float alpha1 = (m1 == -INFINITY || state1.maximum == -INFINITY)
                                     ? (m1 == -INFINITY ? 1.0f : 0.0f)
                                     : expf(state1.maximum - next1);
            float p0sum = 0.0f;
            float p1sum = 0.0f;
            float p[kQkNt][4];
            unsigned p_frag[kPvKs][4];
            unsigned p_low[kPvKs][4];
            const auto split = [](float a, float b, unsigned& high, unsigned& low) {
                const __nv_bfloat162 rounded = __floats2bfloat162_rn(a, b);
                const float2 back            = __bfloat1622float2(rounded);
                high                         = *reinterpret_cast<const unsigned*>(&rounded);
                low                          = pack_bf16x2(a - back.x, b - back.y);
            };
#pragma unroll
            for (int nt = 0; nt < kQkNt; ++nt) {
                p[nt][0] = m0 == -INFINITY ? 0.0f : exp_weight(masked[nt][0], next0);
                p[nt][1] = m0 == -INFINITY ? 0.0f : exp_weight(masked[nt][1], next0);
                p[nt][2] = m1 == -INFINITY ? 0.0f : exp_weight(masked[nt][2], next1);
                p[nt][3] = m1 == -INFINITY ? 0.0f : exp_weight(masked[nt][3], next1);
                p0sum += p[nt][0] + p[nt][1];
                p1sum += p[nt][2] + p[nt][3];
                const int pk   = nt >> 1;
                const int slot = (nt & 1) * 2;
                split(p[nt][0], p[nt][1], p_frag[pk][slot], p_low[pk][slot]);
                split(p[nt][2], p[nt][3], p_frag[pk][slot + 1], p_low[pk][slot + 1]);
            }
            if (m0 != -INFINITY) {
                state0.sum = fmaf(state0.sum, alpha0, p0sum);
                state0.maximum = next0;
#pragma unroll
                for (int n = 0; n < kPvNt; ++n) { acc[n][0] *= alpha0; acc[n][1] *= alpha0; }
            }
            if (m1 != -INFINITY) {
                state1.sum = fmaf(state1.sum, alpha1, p1sum);
                state1.maximum = next1;
#pragma unroll
                for (int n = 0; n < kPvNt; ++n) { acc[n][2] *= alpha1; acc[n][3] *= alpha1; }
            }

            const auto load_values = [&](unsigned (&dst)[4], int li) {
                const int n2 = (li % kPvHalf) * 2;
                ldmatrix_x4_t(
                    dst[0], dst[1], dst[2], dst[3],
                    causal_swizzle_address(
                        v_lane_base,
                        static_cast<unsigned>((cg * (kCols / 8) + n2) << 4), v_as, v_r));
            };
            unsigned vf[2][4];
            load_values(vf[0], 0);
#pragma unroll
            for (int li = 0; li < kPvHalf; ++li) {
                const int n2  = (li % kPvHalf) * 2;
                const int cur = li & 1;
                if (li + 1 < kPvHalf) { load_values(vf[cur ^ 1], li + 1); }
                mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_low[0][0], p_low[0][1],
                         p_low[0][2], p_low[0][3], vf[cur][0], vf[cur][1]);
                mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                         p_low[0][0], p_low[0][1], p_low[0][2], p_low[0][3], vf[cur][2],
                         vf[cur][3]);
                mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[0][0],
                         p_frag[0][1], p_frag[0][2], p_frag[0][3], vf[cur][0], vf[cur][1]);
                mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                         p_frag[0][0], p_frag[0][1], p_frag[0][2], p_frag[0][3], vf[cur][2],
                         vf[cur][3]);
            }
        }
    }
    cp_wait<0>();

    if (!active_rows) { return; }
    state0.sum = warp_sum<4>(state0.sum, FullMask);
    state1.sum = warp_sum<4>(state1.sum, FullMask);
    const bool contributes0 = state0.maximum != -INFINITY && state0.sum > 0.0f;
    const bool contributes1 = state1.maximum != -INFINITY && state1.sum > 0.0f;
    const float factor0     = contributes0 ? 1.0f / state0.sum : 0.0f;
    const float factor1     = contributes1 ? 1.0f / state1.sum : 0.0f;
    const int row0          = row_start + gid;
    const int row1          = row0 + 8;
    const int column        = cg * kCols;
    const int group_i       = static_cast<int>(group);
    const int heads         = static_cast<int>(q_heads);
    const int base_col      = column + 2 * lid;

    if (chunks == 1) {
#pragma unroll
        for (int n = 0; n < kPvNt; ++n) {
            const int d = base_col + n * 8;
            if (row0 < rows) {
                const int token = row0 / group_i;
                const std::int64_t head = static_cast<std::int64_t>(token) * heads + kvh * group_i +
                                          (row0 - token * group_i);
                *reinterpret_cast<unsigned*>(out + head * kD + d) =
                    pack_bf16x2(acc[n][0] * factor0, acc[n][1] * factor0);
            }
            if (row1 < rows) {
                const int token = row1 / group_i;
                const std::int64_t head = static_cast<std::int64_t>(token) * heads + kvh * group_i +
                                          (row1 - token * group_i);
                *reinterpret_cast<unsigned*>(out + head * kD + d) =
                    pack_bf16x2(acc[n][2] * factor1, acc[n][3] * factor1);
            }
        }
        return;
    }

    if (cg == 0 && lid == 0) {
        if (row0 < rows) {
            const int token = row0 / group_i;
            const std::int64_t head =
                static_cast<std::int64_t>(token) * heads + kvh * group_i + (row0 - token * group_i);
            float* stats = partial_stats + (head * chunks + chunk) * 2;
            stats[0]     = contributes0 ? state0.maximum : -INFINITY;
            stats[1]     = contributes0 ? state0.sum : 0.0f;
        }
        if (row1 < rows) {
            const int token = row1 / group_i;
            const std::int64_t head =
                static_cast<std::int64_t>(token) * heads + kvh * group_i + (row1 - token * group_i);
            float* stats = partial_stats + (head * chunks + chunk) * 2;
            stats[0]     = contributes1 ? state1.maximum : -INFINITY;
            stats[1]     = contributes1 ? state1.sum : 0.0f;
        }
    }
#pragma unroll
    for (int n = 0; n < kPvNt; ++n) {
        const int d = base_col + n * 8;
        if (row0 < rows) {
            const int token = row0 / group_i;
            const std::int64_t head =
                static_cast<std::int64_t>(token) * heads + kvh * group_i + (row0 - token * group_i);
            *reinterpret_cast<float2*>(partial + (head * chunks + chunk) * kD + d) =
                make_float2(acc[n][0] * factor0, acc[n][1] * factor0);
        }
        if (row1 < rows) {
            const int token = row1 / group_i;
            const std::int64_t head =
                static_cast<std::int64_t>(token) * heads + kvh * group_i + (row1 - token * group_i);
            *reinterpret_cast<float2*>(partial + (head * chunks + chunk) * kD + d) =
                make_float2(acc[n][2] * factor1, acc[n][3] * factor1);
        }
    }
}

// The stock narrow merge, verbatim: natural-unit maxima, chunk-ascending, batched loads. The
// packed split publishes the same (normalized partial, max, sum) contract as the stock kernel.
__global__ void __launch_bounds__(kCombineThreads) gemma4_decode_d512_packed_combine_kernel(
    const float* __restrict__ partial, const float* __restrict__ partial_stats,
    __nv_bfloat16* __restrict__ out, int chunks) {
    constexpr int E = kD / kCombineThreads;
    __shared__ float chunk_max[kMaxChunks];
    __shared__ float chunk_weight[kMaxChunks];
    const std::int64_t head = blockIdx.x;
    const float* head_stats = partial_stats + head * chunks * 2;
    for (int chunk = threadIdx.x; chunk < chunks; chunk += kCombineThreads) {
        chunk_max[chunk]    = head_stats[chunk * 2];
        chunk_weight[chunk] = head_stats[chunk * 2 + 1];
    }
    __syncthreads();
    float head_max = -INFINITY;
    for (int chunk = 0; chunk < chunks; ++chunk) { head_max = fmaxf(head_max, chunk_max[chunk]); }
    for (int chunk = threadIdx.x; chunk < chunks; chunk += kCombineThreads) {
        const float max_value = chunk_max[chunk];
        chunk_weight[chunk] =
            max_value == -INFINITY ? -1.0f : chunk_weight[chunk] * expf(max_value - head_max);
    }
    __syncthreads();
    float total = 0.0f;
    float acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e) { acc[e] = 0.0f; }
    for (int base = 0; base < chunks; base += kCombineBatch) {
        float weight[kCombineBatch];
        float row[kCombineBatch][E];
#pragma unroll
        for (int u = 0; u < kCombineBatch; ++u) {
            const int chunk = base + u;
            weight[u]       = chunk < chunks ? chunk_weight[chunk] : -1.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) { row[u][e] = 0.0f; }
            if (weight[u] >= 0.0f) {
                const float* source = partial + (head * chunks + chunk) * kD + threadIdx.x;
#pragma unroll
                for (int e = 0; e < E; ++e) { row[u][e] = source[e * kCombineThreads]; }
            }
        }
#pragma unroll
        for (int u = 0; u < kCombineBatch; ++u) {
            if (weight[u] >= 0.0f) {
                total += weight[u];
#pragma unroll
                for (int e = 0; e < E; ++e) { acc[e] = fmaf(weight[u], row[u][e], acc[e]); }
            }
        }
    }
    const float inverse = total > 0.0f ? 1.0f / total : 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        out[head * kD + threadIdx.x + e * kCombineThreads] = __float2bfloat16_rn(acc[e] * inverse);
    }
}

std::atomic<std::uint64_t> packed_launches{0};

template <int RowGroups>
void configure_shared() {
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(
            gemma4_decode_d512_packed_kernel<Gemma4KvFormat::Fp8E4m3Row256, RowGroups>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(packed_shared_bytes<RowGroups>())));
        CUDA_CHECK(cudaFuncSetAttribute(
            gemma4_decode_d512_packed_kernel<Gemma4KvFormat::BFloat16, RowGroups>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(packed_shared_bytes<RowGroups>())));
        return true;
    }();
    (void)configured;
}

template <Gemma4KvFormat Fmt, int RowGroups>
void launch_rows(const Tensor& q, const Gemma4CacheView& cache, const Tensor& positions,
                 int window, float scale, Tensor& out, float* partial, float* partial_stats,
                 cudaStream_t stream, int chunks, int splits, int rows) {
    constexpr bool Quantized = Fmt != Gemma4KvFormat::BFloat16;
    const Tensor& k_pages        = *cache.k_pages;
    const Tensor& block_table    = *cache.block_table;
    const int group              = q.ne[1] / k_pages.ne[2];
    const int threads            = 128 * RowGroups;
    const dim3 grid(static_cast<unsigned>(k_pages.ne[2]), static_cast<unsigned>(chunks),
                    static_cast<unsigned>(splits));
    core::graph_timing_mark_custom(core::GraphPhase::kAttnD512Split, true, stream);
    packed_launches.fetch_add(1, std::memory_order_relaxed);
    gemma4_decode_d512_packed_kernel<Fmt, RowGroups>
        <<<grid, threads, packed_shared_bytes<RowGroups>(), stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), k_pages.data,
            cache.v_pages != nullptr ? cache.v_pages->data : nullptr,
            Quantized ? static_cast<const __half*>(cache.k_scales->data) : nullptr,
            Quantized ? static_cast<const __half*>(cache.v_scales->data) : nullptr,
            static_cast<const std::int32_t*>(block_table.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<__nv_bfloat16*>(out.data), partial, partial_stats, q.ne[1], k_pages.ne[2],
            group, chunks, window, scale, block_table.ne[0], k_pages.ne[3], rows);
    core::graph_timing_mark_custom(core::GraphPhase::kAttnD512Split, false, stream);
    CUDA_CHECK(cudaGetLastError());
    if (chunks == 1) { return; }
    core::graph_timing_mark_custom(core::GraphPhase::kAttnD512Combine, true, stream);
    gemma4_decode_d512_packed_combine_kernel<<<static_cast<unsigned>(q.ne[1] * q.ne[2]),
                                               kCombineThreads, 0, stream>>>(
        partial, partial_stats, static_cast<__nv_bfloat16*>(out.data), chunks);
    core::graph_timing_mark_custom(core::GraphPhase::kAttnD512Combine, false, stream);
    CUDA_CHECK(cudaGetLastError());
}

template <Gemma4KvFormat Fmt>
void launch_packed(const Tensor& q, const Gemma4CacheView& cache, const Tensor& positions,
                   int window, float scale, Tensor& out, float* partial, float* partial_stats,
                   cudaStream_t stream, int chunks) {
    // A CTA carries at most 32 rows (72 KiB of staged Q/K/V/score); wider calls use more row
    // splits. Every split uses the same two-row-group arithmetic, so a row's bits do not depend
    // on how many splits the call has.
    const int group = q.ne[1] / cache.k_pages->ne[2];
    const int rows  = group * q.ne[2];
    // A 16-row CTA for widths 1..2 keeps the short call from wasting half its warps; the per-row
    // arithmetic (four-way QK split, 128-column groups, 16-key tiles) is the same as the 32-row
    // tile, so the bits are still width-independent.
    if (rows <= kRowTile) {
        configure_shared<1>();
        launch_rows<Fmt, 1>(q, cache, positions, window, scale, out, partial, partial_stats,
                            stream, chunks, 1, rows);
        return;
    }
    const int splits = (rows + kRowsPerCta - 1) / kRowsPerCta;
    configure_shared<2>();
    launch_rows<Fmt, 2>(q, cache, positions, window, scale, out, partial, partial_stats, stream,
                        chunks, splits, rows);
}

} // namespace

std::uint64_t gemma4_attention_packed_launches() {
    return packed_launches.load(std::memory_order_relaxed);
}

bool gemma4_decode_d512_packed_supported(const Gemma4CacheView& cache, std::int32_t q_heads,
                                         std::int32_t kv_heads, std::int32_t tokens) {
    // Development-only selection: the arm is not the production default (its width-1 path is
    // slower than the stock kernel and its sampled acceptance shift offsets the width-3 kernel
    // win). Set INFERNIX_TMP_GEMMA4_ATTN_PACKED=1 in an isolated experiment to select it.
    static const bool enabled = [] {
        const std::optional<std::string> text = temporary_switches::value("INFERNIX_TMP_GEMMA4_ATTN_PACKED");
        return text && *text == "1";
    }();
    if (!enabled) { return false; }
    if (tokens < 1 || tokens > kGemma4InvariantMaxColumns || kv_heads <= 0 || q_heads <= 0 ||
        q_heads % kv_heads != 0) {
        return false;
    }
    const std::int32_t group = q_heads / kv_heads;
    if (group < 1 || group > kGemma4DecodeD512MaxGroup || group * tokens > kMaxRows) {
        return false;
    }
    if (cache.value_source == Gemma4ValueSource::Key) { return false; }
    return cache.format == Gemma4KvFormat::BFloat16 ||
           cache.format == Gemma4KvFormat::Fp8E4m3Row256;
}

void gemma4_attention_decode_d512_packed_launch(const Tensor& q, const Gemma4CacheView& cache,
                                                const Tensor& positions, int window, float scale,
                                                Tensor& out, float* partial,
                                                float* partial_stats, cudaStream_t stream,
                                                int plan_chunks) {
    const int tokens   = q.ne[2];
    const int q_heads  = q.ne[1];
    const int kv_heads = cache.k_pages->ne[2];
    int chunks         = plan_chunks > 0 ? plan_chunks : gemma4_decode_d512_chunks(tokens, kv_heads);
    int splits_unused  = 0;
    gemma4_attention_diagnostic_plan(kD, q_heads, kv_heads, tokens, chunks, splits_unused);
    if (chunks > 1 && (partial == nullptr || partial_stats == nullptr)) {
        throw std::invalid_argument("gemma4_attention: split keys need workspace");
    }
    if (gemma4_attention_diagnostic_trace()) {
        const int group  = q_heads / kv_heads;
        const int rows   = group * tokens;
        const int rowgroups = rows <= kRowTile ? 1 : 2;
        const int splits    = (rows + rowgroups * kRowTile - 1) / (rowgroups * kRowTile);
        std::fprintf(stderr,
                     "G4ATTN path=d512-packed D=%d qh=%d kv=%d group=%d tokens=%d rows=%d "
                     "window=%d chunks=%d rowgroups=%d splits=%d threads=%d grid=%dx%dx%d "
                     "merge=%s\n",
                     kD, q_heads, kv_heads, group, tokens, rows, window, chunks, rowgroups, splits,
                     128 * rowgroups, kv_heads, chunks, splits,
                     chunks == 1 ? "direct-bf16" : "partial-fp32+combine-chunk-ascending");
    }
    if (cache.format == Gemma4KvFormat::BFloat16) {
        launch_packed<Gemma4KvFormat::BFloat16>(q, cache, positions, window, scale, out, partial,
                                                partial_stats, stream, chunks);
    } else {
        launch_packed<Gemma4KvFormat::Fp8E4m3Row256>(q, cache, positions, window, scale, out,
                                                     partial, partial_stats, stream, chunks);
    }
}

} // namespace infernix::ops::detail
