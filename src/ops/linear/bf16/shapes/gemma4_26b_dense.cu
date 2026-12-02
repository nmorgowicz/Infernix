#include "ops/linear/bf16/bf16_shapes.h"

namespace infernix::ops::detail {

// Gemma 4 26B-A4B's dense GeGLU branch (docs/maintainer/gemma4-model.md): gate/up [2112,2816] and
// down [2816,2112], BF16 weights, BF16 activation and BF16 output. These two problems are admitted
// by the runtime-shape BF16 route: the skinny GEMV at 8 or fewer columns, the chain kernel to 64
// and the tiled SIMT GEMM above. That route is a production reduction (independent FP32 partial
// sums), not the exact ascending one-thread fold the block's diagnostic arm uses; the block's
// production entry selects it and the callers rely on the declared FP32 summation envelope.
//
// The problems are registered explicitly so a future change to the fallback cannot silently drop
// them, and so an operator test can name the admitted shape rather than the fallback.
Bf16Launch select_bf16_n2112_k2816(std::int32_t tokens) {
    return select_bf16_general_launch(tokens);
}

Bf16Launch select_bf16_n2816_k2112(std::int32_t tokens) {
    return select_bf16_general_launch(tokens);
}

} // namespace infernix::ops::detail
