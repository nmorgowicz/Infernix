// Gemma 4 31B projections and output heads in the row-scaled FP8 profile. The trunk projections
// take their own A16 routes for 17..32 tokens (gemma4_a16.h) and admit A8 from 33 tokens
// (gemma4_a8.h). Both vocabulary heads and the drafter run the dense A16 routes.
#include "ops/linear/fp8/fp8_dense_a16.cuh"
#include "ops/linear/fp8/shapes/gemma4_a16.h"
#include "ops/linear/fp8/shapes/gemma4_a8.h"

namespace infernix::ops::detail {
namespace {
template <int N, int K>
constexpr Fp8LinearShape trunk() {
    Fp8LinearShape shape         = fp8_dense::shape<N, K>();
    shape.a16                    = gemma4_fp8::launch_a16<N, K>;
    shape.a16_no_ksplit          = gemma4_fp8::launch_a16_no_ksplit<N, K>;
    shape.a8                     = gemma4_fp8::launch_a8<N, K>;
    shape.uses_a8                = gemma4_fp8::uses_a8;
    shape.partial_capacity_bytes = gemma4_fp8::partial_capacity_bytes;
    return shape;
}

// --gemma4-decode-invariant (Gemma4DecodeInvariant): the dense A16 route of a 26B-A4B text
// projection or head with a registered column-invariant route (fp8_dense::launch_invariant).
template <int N, int K>
constexpr Fp8LinearShape dense_invariant() {
    Fp8LinearShape shape = fp8_dense::shape<N, K>();
    shape.invariant      = fp8_dense::launch_invariant<Fp8Geometry<N, K>>;
    return shape;
}

// The same option on a dense shape whose one-column decode is the T=1 GEMV (the 31B's
// [262144,5376] head): the GEMV's own accumulation for 2..8 columns, so plain decode's bits do not
// move and a verify column reproduces them (fp8_dense::launch_gemv_multi).
template <int N, int K>
constexpr Fp8LinearShape dense_gemv_invariant() {
    Fp8LinearShape shape = fp8_dense::shape<N, K>();
    shape.invariant      = fp8_dense::launch_gemv_multi<Fp8Geometry<N, K>>;
    return shape;
}
} // namespace

const Fp8LinearShape kFp8N16384K5376  = trunk<16384, 5376>();
const Fp8LinearShape kFp8N18432K5376  = trunk<18432, 5376>();
const Fp8LinearShape kFp8N43008K5376  = trunk<43008, 5376>();
const Fp8LinearShape kFp8N5376K8192   = trunk<5376, 8192>();
const Fp8LinearShape kFp8N5376K16384  = trunk<5376, 16384>();
const Fp8LinearShape kFp8N5376K21504  = trunk<5376, 21504>();
const Fp8LinearShape kFp8N262144K5376 = dense_gemv_invariant<262144, 5376>();
const Fp8LinearShape kFp8N262144K1024 = fp8_dense::shape<262144, 1024>();
const Fp8LinearShape kFp8N1024K10752  = fp8_dense::shape<1024, 10752>();
const Fp8LinearShape kFp8N5376K1024   = fp8_dense::shape<5376, 1024>();
const Fp8LinearShape kFp8N8192K1024   = fp8_dense::shape<8192, 1024>();
const Fp8LinearShape kFp8N16384K1024  = fp8_dense::shape<16384, 1024>();
const Fp8LinearShape kFp8N1024K8192   = fp8_dense::shape<1024, 8192>();
const Fp8LinearShape kFp8N1024K16384  = fp8_dense::shape<1024, 16384>();
// 26B-A4B assistant: the two shapes the 31B drafter does not have (hidden 1,024, sliding head
// 16 x 256 = 4,096). Query and output are the same projection transposed.
const Fp8LinearShape kFp8N4096K1024   = fp8_dense::shape<4096, 1024>();
const Fp8LinearShape kFp8N1024K4096   = fp8_dense::shape<1024, 4096>();
// 26B-A4B text attention and head: the fused sliding q/k/v, the fused global q/k, the
// attention outputs and the vocabulary head. These five register the decode/verification
// column-invariant route (--gemma4-decode-invariant); the drafter does not. The 31B registers its
// vocabulary head above (kFp8N262144K5376) and its Q4 trunk projections (q4_g32_column_invariant_route:
// the 31B trunk is stored Q4/Q5, so its q4 half needs the route and its q5 half is already
// column-invariant, q5_shapes.h).
const Fp8LinearShape kFp8N8192K2816   = dense_invariant<8192, 2816>();
const Fp8LinearShape kFp8N9216K2816   = dense_invariant<9216, 2816>();
const Fp8LinearShape kFp8N2816K4096   = dense_invariant<2816, 4096>();
const Fp8LinearShape kFp8N2816K8192   = dense_invariant<2816, 8192>();
const Fp8LinearShape kFp8N262144K2816 = dense_invariant<262144, 2816>();
} // namespace infernix::ops::detail
