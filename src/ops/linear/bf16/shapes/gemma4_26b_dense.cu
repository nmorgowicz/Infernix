#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_launch.cuh"
#include "ops/linear/bf16/bf16_shapes.h"

namespace infernix::ops::detail {
namespace {

// Gemma 4 26B-A4B's dense GeGLU branch (docs/maintainer/gemma4-model.md): gate/up [2112,2816] and
// down [2816,2112], BF16 weights, BF16 activation and BF16 output.
//
// Both problems are tile-exact for the tensor-core schedules: 2112 = 33 x 64 and 2816 = 44 x 64,
// so no row or K predicate is needed and the compact weight matrix is read as stored (no padding,
// no conversion). The narrow widths keep the routes the block already used: the skinny GEMV at 8 or
// fewer columns and the chain kernel to 64 (the block's declared column-invariant boundary). Above
// 64 columns the TMA MMA routes below replace the tiled SIMT GEMM.
//
// Arithmetic: the MMA routes accumulate the complete dot product in FP32 like the SIMT route, but
// the reduction order differs, so their outputs are inside the block's declared FP32 summation
// envelope and are NOT bit-identical to the SIMT fallback. The exact-ascending arm remains the
// block's serial diagnostic route (DenseRoute::kSerialDiagnostic), untouched here.
using WideT64S3  = Bf16A16TmaMmaSchedule<64, 64, 64, 32, 32, 3>;
using WideT128S2 = Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 1, Bf16MmaRaster::RowFast>;

} // namespace

Bf16Launch select_bf16_n2112_k2816(std::int32_t tokens) {
    if (tokens <= 64) { return select_bf16_general_launch(tokens); }
    if (tokens <= 256) { return launch_bf16_tma_mma<Bf16ScheduleInstance<WideT64S3, 2816>>; }
    return launch_bf16_tma_mma<Bf16ScheduleInstance<WideT128S2, 2816>>;
}

Bf16Launch select_bf16_n2816_k2112(std::int32_t tokens) {
    if (tokens <= 64) { return select_bf16_general_launch(tokens); }
    if (tokens <= 256) { return launch_bf16_tma_mma<Bf16ScheduleInstance<WideT64S3, 2112>>; }
    return launch_bf16_tma_mma<Bf16ScheduleInstance<WideT128S2, 2112>>;
}

} // namespace infernix::ops::detail
