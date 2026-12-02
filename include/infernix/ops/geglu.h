#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * The two evaluation forms of the same tanh-GELU activation. The mathematical function is
 * identical; the binary32 evaluation order differs.
 *
 *  - `kTanh`: `0.5*z*(1 + tanh(sqrt(2/pi)*(z + 0.044715*z^3)))` (the long-standing default).
 *  - `kCanonical`: `z * sigmoid(2*sqrt(2/pi)*(z + 0.044715*z^3))`, the canonical_math.h
 *    `gelu_tanh_c`/`geglu_bf16` form and the resident 26B routed-expert/dense boundary. Operands
 *    are promoted, the product is rounded to BF16 once.
 *  - `kHfTwoRound`: the pinned HF `gelu_pytorch_tanh` expression (the ATen scalar kernel form)
 *    rounded to BF16, then multiplied by `up` and rounded to BF16 again. This is the HF module's
 *    actual boundary; the 26B diagnostic selects it explicitly and it is never a default.
 *
 * `kTanh` is the default, so no existing caller's bits change. Only an explicit selector uses
 * `kCanonical` or `kHfTwoRound`.
 */
enum class GegluVariant { kTanh, kCanonical, kHfTwoRound };

/**
 * GeGLU with the tanh GELU approximation:
 *
 *   ideal[i] = gelu_tanh(gate[i]) * up[i]
 *   gelu_tanh(z) = 0.5*z*(1 + tanh(sqrt(2/pi)*(z + 0.044715*z^3))).
 *
 * `gate`, `up`, and `out` are same-shaped BF16 tensors. out is contiguous; gate and up may use
 * arbitrary valid Tensor strides. out must not overlap either input (the two read-only inputs may
 * overlap one another). The oracle evaluates `ideal` in FP64 from the represented inputs. The BF16
 * output is promoted and compared directly with that result; output storage rounding belongs to
 * the Op's numerical criterion, not the oracle. The Op writes all of out and uses no workspace.
 */
// fp8_codes and fp8_scales, when both set, receive the per-token E4M3 row quantize of `out`
// (scale = absmax/448) from the same BF16 values this call stores. Both are null, or both are
// set to one column of `out.ne[0]` codes and one float scale per column.
void geglu(const Tensor& gate, const Tensor& up, Tensor& out, cudaStream_t stream,
           std::uint8_t* fp8_codes = nullptr, float* fp8_scales = nullptr,
           GegluVariant variant = GegluVariant::kTanh);

} // namespace infernix::ops
