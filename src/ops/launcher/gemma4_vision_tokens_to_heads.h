#pragma once

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void gemma4_vision_tokens_to_heads_launch(const void* token_major, void* head_major, int hidden,
                                          int tokens, cudaStream_t stream);

} // namespace infernix::ops::detail
