#include "ops/launcher/gemma4_vision_tokens_to_heads.h"

#include <cuda_bf16.h>

namespace infernix::ops::detail {

constexpr int kThreads = 256;

__global__ void gemma4_vision_tokens_to_heads_kernel(const __nv_bfloat16* __restrict__ token_major,
                                                     __nv_bfloat16* __restrict__ head_major,
                                                     int hidden, int tokens) {
    // One thread strides one (h, t-block) column: reads are coalesced across the block's t run.
    const int h = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < tokens) { head_major[static_cast<std::int64_t>(h) * tokens + t] = token_major[static_cast<std::int64_t>(t) * hidden + h]; }
}

void gemma4_vision_tokens_to_heads_launch(const void* token_major, void* head_major, int hidden,
                                          int tokens, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>((tokens + kThreads - 1) / kThreads),
                    static_cast<unsigned>(hidden));
    gemma4_vision_tokens_to_heads_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(token_major), static_cast<__nv_bfloat16*>(head_major),
        hidden, tokens);
}

} // namespace infernix::ops::detail
