#pragma once

// The pinned Hugging Face / PyTorch `gelu_pytorch_tanh` expression, used only by the Gemma 4 26B
// HF-boundary diagnostic (`canon::GateFunction::kGegluTanhTwoRound`). It is deliberately NOT part
// of canonical_math.h's bit-defined host/device contract: it calls the platform tanhf and mirrors
// the ATen scalar kernel's operand dtypes and evaluation order instead. The caller owns rounding.
//
// ATen's GELU approximate="tanh" computes, in binary32 for a reduced-precision input:
//   x_cube = x * x * x
//   inner  = sqrt(2/pi) * (x + 0.044715 * x_cube)
//   y      = x * 0.5 * (1 + tanh(inner))
// then converts y to the input dtype. The constant below is the binary32 value of
// M_SQRT2 * M_2_SQRTPI * 0.5 (ATen's kGeluBeta).

#include <cmath>

#if defined(__CUDACC__)
#    define INFERNIX_HF_BOUNDARY_HD __host__ __device__ __forceinline__
#else
#    define INFERNIX_HF_BOUNDARY_HD inline
#endif

namespace infernix::ops::canon {

INFERNIX_HF_BOUNDARY_HD float hf_gelu_tanh_f32(float x) {
    const float x_cube = x * x * x;
    const float inner  = 0.7978845608028654f * (x + 0.044715f * x_cube);
    return x * 0.5f * (1.0f + tanhf(inner));
}

} // namespace infernix::ops::canon
