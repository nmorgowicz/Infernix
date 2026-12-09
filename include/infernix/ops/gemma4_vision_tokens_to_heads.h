#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * Layout move for the Gemma 4 vision encoder's attention output: the attention kernel writes the
 * token-major [tokens][hidden] plane (per token: 16 heads of head_dim), while the encoder's
 * projections (ops::linear, fp8_row_cublas) read a head-major contiguous [hidden, tokens] matrix.
 * head_major[h,t] = bf16(token_major[t,h]) for h < hidden, t < tokens.
 *
 * Both tensors are BF16; `token_major` is the [tokens, hidden] tensor (its bytes are the plane) and
 * `head_major` the [hidden, tokens] one. The op is a gather with no arithmetic; no workspace.
 */
void gemma4_vision_tokens_to_heads(const Tensor& token_major, Tensor& head_major,
                                   cudaStream_t stream);

} // namespace infernix::ops
