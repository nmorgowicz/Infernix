// GPU RowSplit A16 expert kernels (see rowsplit_a16_expert.h for the pinned contract and the
// representation/reuse boundary). Self-contained in the non-RDC Gemma archive: the host launchers
// below call no device code defined in another translation unit.
#include "ops/gemma4_moe/rowsplit_a16_expert.h"

#include "core/device.h"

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
__device__ __forceinline__ int decode_lane(const std::uint8_t* base, const std::uint8_t* high,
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
// non-finite activation column returns the canonical A16 NaN without reading the planes.
template <int G, int Bits, Traversal Tr>
__device__ __forceinline__ std::uint16_t project_row(const RowSplitMatrix& matrix, int row,
                                                     const std::int32_t* __restrict__ x,
                                                     int emax) {
    if (emax < 0) { return 0x7FC0U; }
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int groups = matrix.k / G;
    constexpr int kTileElements = Tr == Traversal::k64 ? 64 : 128;
    constexpr int kGroupsPerTile = kTileElements / G;
    float acc = 0.0F;
    for (int tile = 0; tile * kGroupsPerTile < groups; ++tile) {
        const int first = tile * kGroupsPerTile;
        const int last  = min(first + kGroupsPerTile, groups);
        for (int group = first; group < last; ++group) {
            const std::uint8_t* base =
                matrix.codes + static_cast<std::size_t>(row) * matrix.base_row_bytes +
                static_cast<std::size_t>(group) * (G * 4 / 8);
            const std::uint8_t* high = nullptr;
            if constexpr (Bits == 5) {
                high = matrix.high + static_cast<std::size_t>(row) * matrix.high_row_bytes +
                       static_cast<std::size_t>(group) * (G / 8);
            }
            long long sum = 0;
            if constexpr (G == 64) {
                // 64-lane group over a 32-lane warp: lane l owns lanes 2l and 2l+1, which share one
                // code byte, so the warp reads its 32 code bytes coalesced.
                const std::uint8_t packed = base[lane];
                unsigned low_code  = packed & 0x0FU;
                unsigned high_code = packed >> 4;
                if constexpr (Bits == 5) {
                    const std::uint8_t high_byte = high[lane >> 2];
                    const int shift = 2 * (lane & 3);
                    low_code |= static_cast<unsigned>((high_byte >> shift) & 1U) << 4;
                    high_code |= static_cast<unsigned>((high_byte >> (shift + 1)) & 1U) << 4;
                }
                constexpr int kSign = 1 << (Bits - 1);
                constexpr int kSpan = 1 << Bits;
                const int c0 = static_cast<int>(low_code) >= kSign
                                   ? static_cast<int>(low_code) - kSpan
                                   : static_cast<int>(low_code);
                const int c1 = static_cast<int>(high_code) >= kSign
                                   ? static_cast<int>(high_code) - kSpan
                                   : static_cast<int>(high_code);
                const std::int32_t* xg = x + static_cast<std::size_t>(group) * G;
                imad_wide(sum, c0, xg[2 * lane]);
                imad_wide(sum, c1, xg[2 * lane + 1]);
            } else {
                const int code = decode_lane<Bits>(base, high, lane);
                imad_wide(sum, code, x[static_cast<std::size_t>(group) * G + lane]);
            }
            sum = warp_sum(sum);
            if (lane == 0) {
                const std::uint16_t scale_word = *reinterpret_cast<const std::uint16_t*>(
                    matrix.scales + static_cast<std::size_t>(row) * matrix.scale_row_bytes +
                    static_cast<std::size_t>(group) * 2);
                const float scale = __half2float(__ushort_as_half(scale_word));
                acc = canon::add_rn(acc, group_contribution(sum, emax, scale));
            }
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

void require_plan(const RowSplitMatrix& matrix, const std::string& name, bool require_pointers) {
    if (matrix.rows <= 0 || matrix.k <= 0) { reject(name + ": zero dimension"); }
    if (matrix.group_size != 32 && matrix.group_size != 64) {
        reject(name + ": group size is neither 32 nor 64");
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
        expert.gate.group_size != expert.down.group_size ||
        expert.gate.bits != expert.up.bits || expert.gate.bits != expert.down.bits) {
        reject("the three matrices disagree on group size or code width");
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
        } else if (expert.gate.bits == 4) {
            gate_up_dispatch<Gate, Tr, 32, 4>(expert, workspace, stream);
        } else {
            gate_up_dispatch<Gate, Tr, 32, 5>(expert, workspace, stream);
        }
    };
    if (gate == GateFunction::kGegluTanh) { launch.template operator()<GateFunction::kGegluTanh>(); }
    else { launch.template operator()<GateFunction::kSwiglu>(); }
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

} // namespace infernix::ops::gemma4_moe
