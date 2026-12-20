#include "ops/launcher/gemma4_attention.h"

#include "core/device.h"
#include "ops/kernel/gemma4_fp8_kv.cuh"
#include "ops/launcher/gemma4_attention_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <climits>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

constexpr int kShadowD     = 512;
constexpr int kShadowPage  = 64;
constexpr int kShadowWarps = 8;
constexpr int kShadowThreads = kShadowWarps * 32;

// One fixed CTA reduces the active query positions' maximum to a device scalar. The fill kernel reads
// it instead of a host-computed key frontier, so a captured graph never depends on live positions.
__global__ __launch_bounds__(kShadowThreads) void value_shadow_last_key_kernel(
    const std::int32_t* __restrict__ positions, int tokens, std::int32_t* __restrict__ last_key) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    std::int32_t best = -1;
    for (int index = tid; index < tokens; index += kShadowThreads) {
        best = max(best, positions[index]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        best = max(best, __shfl_xor_sync(0xffffffffu, best, offset));
    }
    __shared__ std::int32_t warp_best[kShadowWarps];
    if (lane == 0) { warp_best[warp] = best; }
    __syncthreads();
    if (warp == 0) {
        best = tid < kShadowWarps ? warp_best[tid] : -1;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            best = max(best, __shfl_xor_sync(0xffffffffu, best, offset));
        }
        if (tid == 0) { *last_key = best; }
    }
}

// One CTA per logical page. Only pages holding a key at or below the device-reduced last key are
// written, and only the keys at or below it: the attention staging zero-fills keys past the last
// key and never reads them from the plane, so stale or poisoned tail slots stay dead. Each mapped
// key at or below the last key is the exactly represented BF16 value the pinned in-tile expansion
// would have produced. Aliased logical pages (the same physical page mapped several times) race
// on one physical row, so only the lowest mapping writes and no row ever receives conflicting
// stores, not even equal ones.
__global__ __launch_bounds__(kShadowThreads) void value_shadow_expand_kernel(
    const std::uint8_t* __restrict__ codes, const __half* __restrict__ scales,
    const std::int32_t* __restrict__ block_table, const std::int32_t* __restrict__ last_key,
    __nv_bfloat16* __restrict__ shadow, int logical_pages, int physical_pages, int kv_heads) {
    const int page = static_cast<int>(blockIdx.x);
    if (page >= logical_pages) { return; }
    const int last = *last_key;
    if (last < 0 || page * kShadowPage > last) { return; }
    const int physical = block_table[page];
    if (physical < 0 || physical >= physical_pages) { return; }
    for (int earlier = 0; earlier < page; ++earlier) {
        if (block_table[earlier] == physical) { return; }
    }

    constexpr int kChunksPerRow = kShadowD / 8;
    const int total_chunks      = kv_heads * kShadowPage * kChunksPerRow;
    for (int chunk = static_cast<int>(threadIdx.x); chunk < total_chunks;
         chunk += kShadowThreads) {
        const int row_in_page = chunk / kChunksPerRow;
        const int d           = (chunk % kChunksPerRow) * 8;
        const int head        = row_in_page / kShadowPage;
        const int slot        = row_in_page % kShadowPage;
        const int key         = page * kShadowPage + slot;
        const std::int64_t row = gemma4_kv_row(physical, kv_heads, head, slot);
        if (key > last) { continue; }
        __nv_bfloat16* dst     = shadow + row * kShadowD + d;
        const __half scale = scales[row * 2 + (d >> 8)];
        const uint2 packed =
            *reinterpret_cast<const uint2*>(codes + row * kShadowD + d);
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(&packed);
        alignas(16) __nv_bfloat16 out[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { out[j] = gemma4_fp8_expand(bytes[j], scale); }
        *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(out);
    }
}

} // namespace

std::size_t gemma4_attention_value_shadow_workspace_bytes() { return 256; }

void gemma4_attention_value_shadow_launch(const Tensor& v_codes, const Tensor& v_scales,
                                          const Tensor& block_table, const Tensor& positions,
                                          Tensor& shadow, std::int32_t* last_key,
                                          cudaStream_t stream) {
    if (last_key == nullptr) {
        throw std::invalid_argument("gemma4_attention: value shadow needs a last-key scalar");
    }
    if (v_codes.dtype != DType::U8 || v_codes.ne[0] != kShadowD || v_codes.ne[1] != kShadowPage ||
        v_codes.ne[2] <= 0 || v_codes.ne[3] <= 0) {
        throw std::invalid_argument("gemma4_attention: value shadow needs D512 FP8 code pages");
    }
    if (v_scales.dtype != DType::FP16 || v_scales.ne[0] != 2 ||
        v_scales.ne[1] != kShadowPage || v_scales.ne[2] != v_codes.ne[2] ||
        v_scales.ne[3] != v_codes.ne[3]) {
        throw std::invalid_argument("gemma4_attention: value shadow needs two FP16 scales per row");
    }
    if (block_table.dtype != DType::I32 || block_table.ne[0] <= 0 ||
        positions.dtype != DType::I32 || positions.ne[0] <= 0 ||
        shadow.dtype != DType::BF16 || shadow.ne[0] != kShadowD ||
        shadow.ne[1] != kShadowPage || shadow.ne[2] != v_codes.ne[2] ||
        shadow.ne[3] != v_codes.ne[3]) {
        throw std::invalid_argument(
            "gemma4_attention: value shadow layout must be [512,64,Hkv,physical_pages]");
    }
    const int tokens         = positions.ne[0];
    const int logical_pages  = block_table.ne[0];
    const int physical_pages = v_codes.ne[3];
    const int kv_heads       = v_codes.ne[2];
    value_shadow_last_key_kernel<<<1, kShadowThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data), tokens, last_key);
    value_shadow_expand_kernel<<<static_cast<unsigned>(logical_pages), kShadowThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(v_codes.data),
        static_cast<const __half*>(v_scales.data),
        static_cast<const std::int32_t*>(block_table.data), last_key,
        static_cast<__nv_bfloat16*>(shadow.data), logical_pages, physical_pages, kv_heads);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
