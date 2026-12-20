#pragma once

// GPU execution of one routed Gemma 4 26B expert over the registered gemma4_expert_rs_k64_v1 bank
// planes (`row_split_k128_v1` codes, Q5 high plane, one FP16 scale per logical group). The numeric
// contract is pinned by docs/maintainer/gemma4-model.md and addendum §9.10/§9.12, and this route
// reproduces it bit for bit:
//
//   emax      = canonical A16 column exponent of the BF16 activation (canon::a16_column_exponent)
//   X_j       = canon::a16_value(v_j, emax), |X_j| < 2^21
//   P_g       = sum_{lane in logical group g} signed_code * X_j              (exact int64)
//   c_g       = fl32(P_g) * 2^(emax - 147) * scale_g
//   acc       = (((c_0 + c_1) + c_2) + ...), ascending logical group, every add binary32 RN
//   output    = bf16_rn(acc)
//
// A logical group is the accumulation unit (G = 32 or 64); physical K padding to 128 and every
// padding group are never read. The two traversals (Traversal::k64 and Traversal::k128) walk the
// same encoded planes with 64- or 128-element tiles and fold whole logical groups in ascending
// order, so they are bit-identical by construction and are both exercised by the qualification
// test. Physical padding is not a second encoding: comparing k64 with an explicitly zero-padded
// k128 traversal is a traversal check on the same codes and scales, not a g64/g128 requantization.
//
// Representation reuse: the planes are read with q4_rowsplit_storage's nibble pairing (byte j low
// nibble = lane 2j, high nibble = lane 2j+1; Q5 high bit l%8 of high byte l/8), and the row's exact
// integer product uses the same mad.wide.s32 primitive as the wide A16 route (a16_limbs.cuh). The
// wide route's record layout (144-byte NVFP4 units with E4M3 block scales) and its GEMM
// accumulation are NOT reused: they cannot represent a per-logical-group FP16 scale followed by an
// ascending binary32 group fold, and decoding codes to BF16 weights before an MMA would change the
// bits. Only canonical_math.h and the integer multiply-add instruction are shared.
//
// Steady state allocates and copies nothing: every buffer is caller-owned device memory in
// Workspace, and a call only enqueues kernels on `stream`. The bank must have passed
// artifact::verify_gemma4_expert_bank (finite nonnegative scales, zero padding groups and record
// tail) before it reaches here; this layer does not re-scan scales on the host.

#include "ops/common/canonical_math.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::gemma4_moe {

using GateFunction = canon::GateFunction;

// One RowSplit matrix's three device planes. `codes`/`high`/`scales` are the payload plane starts
// of ONE expert's matrix (codes at payload offset 0, high at plan.high_offset, scales at
// plan.scale_offset); the row/group strides are the registered plan fields.
struct RowSplitMatrix {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* high   = nullptr; // Q5 only, null for Q4
    const std::uint8_t* scales = nullptr; // FP16 words, one per logical group
    std::int32_t rows               = 0;
    std::int32_t k                  = 0; // logical K
    std::int32_t padded_columns     = 0; // physical K, a multiple of 128
    std::int32_t groups_per_row     = 0;
    std::int32_t base_row_bytes     = 0;
    std::int32_t high_row_bytes     = 0;
    std::int32_t scale_row_bytes    = 0;
    std::int32_t group_size         = 0; // 32 or 64
    std::int32_t bits               = 0; // 4 or 5
};

struct Expert {
    RowSplitMatrix gate; // [intermediate, hidden]
    RowSplitMatrix up;   // [intermediate, hidden]
    RowSplitMatrix down; // [hidden, intermediate]
};

// The two contract-preserving tilings of the same logical groups.
enum class Traversal : std::uint8_t { k64, k128 };

// Caller-owned device scratch for one prepared bank geometry. The caller sizes it from the bound
// geometry (hidden/intermediate) and keeps it alive across every selected expert and call.
struct Workspace {
    std::int32_t* x_encoded       = nullptr; // [hidden]
    std::int32_t* x_exponent      = nullptr; // [1]
    std::int32_t* middle_encoded  = nullptr; // [intermediate]
    std::int32_t* middle_exponent = nullptr; // [1]
    std::uint16_t* middle         = nullptr; // [intermediate]
    std::uint16_t* gate_values    = nullptr; // [intermediate] or null
    std::uint16_t* up_values      = nullptr; // [intermediate] or null
};

[[nodiscard]] bool same_plan(const RowSplitMatrix& a, const RowSplitMatrix& b) noexcept;
[[nodiscard]] bool same_expert(const Expert& a, const Expert& b) noexcept;

// Validate the plan arithmetic and the [I,H]/[H,I] relation. `require_geometry` ignores the device
// pointers (used once by the runtime workspace's prepare); `require_expert` additionally requires
// the planes and the workspace pointers. Both throw std::invalid_argument naming the field/rule.
void require_geometry(const Expert& expert);
void require_expert(const Expert& expert, const Workspace& workspace);

// Exact A16 encoding of one BF16 column into caller-owned device storage: exponent_out receives
// canon::kA16NonFinite for a non-finite column and encoded is zeroed. One CTA; no allocation.
void encode_a16_launch(const std::uint16_t* values, std::int32_t count, std::int32_t* encoded,
                       std::int32_t* exponent_out, cudaStream_t stream);

// One matrix's BF16 rows over an already encoded column. rows == matrix.rows; out is [rows].
void project_launch(const RowSplitMatrix& matrix, const std::int32_t* encoded,
                    const std::int32_t* exponent, std::uint16_t* out, Traversal traversal,
                    cudaStream_t stream);

// Encode `x` then run gate/up -> GeGLU -> middle -> down. `x` is BF16 [hidden], `y` BF16 [hidden].
// Writes gate_values/up_values only when the workspace carries them.
void expert_forward_launch(const Expert& expert, const std::uint16_t* x, std::uint16_t* y,
                           const Workspace& workspace, GateFunction gate, Traversal traversal,
                           cudaStream_t stream);

// The same, reusing an already encoded column (workspace.x_encoded/x_exponent).
void expert_forward_encoded_launch(const Expert& expert, std::uint16_t* y,
                                   const Workspace& workspace, GateFunction gate,
                                   Traversal traversal, cudaStream_t stream);

// m[h] = bf16_rn(sum_slot fl32(weights[slot] * fl32(y[slot][h]))) in ascending slot order, one BF16
// rounding. `outputs` is [count][stride] device BF16, `weights` device binary32 [count].
void combine_launch(const std::uint16_t* outputs, std::uint64_t stride, const float* weights,
                    std::int32_t count, std::uint16_t* out, std::int32_t hidden,
                    cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// Device-ID dispatch over a bound bank, with a real independent-column axis
//
// The router leaves its selected ids and combine weights in DEVICE memory; these launches consume
// them directly, so no device->host copy or host synchronization is needed to choose the launched
// experts, and there is no host per-selected-expert launch loop. `columns` is the number of
// independent activation columns (token/verify columns), each with its own routing ids; every
// (column, slot) pair owns its own encoded intermediate and BF16 expert output.
//
// `expert0` is the plan of expert 0 with its three plane pointers at that expert's record; every
// other expert's planes are found by adding id * record_stride to each matrix pointer (the record
// layout is fixed-stride). `ids` is device [columns][slots], `column_error` device [columns]; a
// nonzero column error, or an id outside [0, experts), makes that column's expert outputs the
// canonical NaN instead of reading outside the bank.
//
// The activation encode, gate/up projection, middle encode, down projection and the caller's
// combine are separate kernel launches; the whole path allocates and copies nothing.

// The activation scale and integer code sum of one (column/pair, logical group): the code sum lets the
// unsigned-code tensor-core dot be corrected back to the signed-code sum exactly (w = w_u - sign).
struct A8Meta {
    float scale = 0.0F;
    std::int32_t sum = 0;
};

struct DispatchScratch {
    std::int32_t* x_encoded       = nullptr; // [columns][hidden]
    std::int32_t* x_exponent      = nullptr; // [columns]
    // Decode tensor-core gate/up (decode_mma): the activation limb planes, 4 bytes per element, laid out
    // per (column, 64-group). Aliases the x_encoded region (same byte size); null keeps the stock kernel.
    std::uint8_t* x_limbs         = nullptr; // [columns][hidden * 4 bytes]
    std::int32_t* middle_encoded  = nullptr; // [columns][slots][intermediate]
    // Decode tensor-core down (decode_mma): the per-pair middle limb planes, 4 bytes per element over
    // down.k. Aliases the middle_encoded region (same byte size); null keeps the stock down kernel.
    std::uint8_t* middle_limbs   = nullptr; // [columns][slots][intermediate * 4 bytes]
    std::int32_t* middle_exponent = nullptr; // [columns][slots]
    std::uint16_t* middle         = nullptr; // [columns][slots][intermediate]
    std::uint16_t* expert_outputs = nullptr; // [columns][slots][hidden]
    // --gemma4-moe-prefill (wide calls only): INT8 activations on exact stored codes. `*_a8_codes` is
    // [columns or pairs][k] signed bytes, `*_a8_meta` is one A8Meta per logical group. They alias the
    // x_encoded/middle_encoded regions (both are 4x the bytes the A16 encoding needs), so a workspace
    // that only ran A16 is unchanged.
    std::int8_t* x_a8_codes       = nullptr;
    struct A8Meta* x_a8_meta      = nullptr;
    std::int8_t* middle_a8_codes  = nullptr;
    struct A8Meta* middle_a8_meta = nullptr;
};

// --gemma4-moe-prefill: the wide-call routed-expert activation precision. A16 is the exact opt-out;
// Int8G32/Int8G64 quantize the activation per 32/64 K values and run the grouped s8 tensor-core GEMM.
enum class ExpertPrefill : std::uint8_t { A16, Int8G32, Int8G64 };

// The streamed prefill layer bank, read only beside a `frame_table`: `slots[id]` is the record index
// in `expert0` (`record_stride` apart) that holds expert `id`, or negative. An id first resolves
// through the frame table, then through this bank; an id in neither is a CPU host-tier slot (NaN
// without a column error), as a negative frame table entry is. A banked record is read exactly as a
// framed one, so the route is bit-identical to the resident bank.
struct StreamedBank {
    const Expert* expert0 = nullptr;     // record 0 of the bank (same record layout, same pitch)
    const std::int32_t* slots = nullptr; // device I32 [experts]
};

void require_dispatch(const Expert& expert0, std::uint64_t record_stride, std::uint32_t experts,
                      std::int32_t columns, std::int32_t slots);

// Encode one BF16 column per (column, slot) pair into caller-owned device storage: the gate/up
// projection uses the column's activation encoding, the down projection the slot's middle.
void encode_a16_slots_launch(const std::uint16_t* values, std::int32_t count, std::int32_t slots,
                             std::int32_t* encoded, std::int32_t* exponent, cudaStream_t stream);

// Writes each (column, slot) expert's final BF16 output into `scratch.expert_outputs`. Caller then
// combines; see combine_bf16_launch in ops/gemma4_moe/moe_block.h for the block's combine order.
// `resident_begin` is the first expert id the device bank holds: ids below it are host-tier experts.
// Their slots receive canonical NaN without setting the column error (the CPU fills them before the
// combine); ids at or above it address the compact device bank at id - resident_begin. 0 is the
// resident route, unchanged.
//
// `frame_table` (optional, device I32 [experts]) is the dynamic expert-frame route: entry id is the
// frame index holding that expert's full record, or negative when the CPU host tier executes it.
// `expert0` must then be the plan of record 0 over the frame arena, and `record_stride` its pitch;
// resident_begin is unused. A framed id reads exactly the bytes a resident record read, so the two
// routes are bit-identical. The table is read per routed slot; the caller publishes a coherent
// snapshot (frame tables change only at round boundaries, never while a round is in flight).
//
// `bank` (optional, only with `frame_table`) is the streamed prefill layer bank: an id whose frame
// entry is negative resolves through `bank->slots` instead of falling to the CPU host tier. The
// prefill turn's resident experts keep their frames; its non-resident experts are read from the
// bank, so the whole call runs on the device with no per-call handoff.
void dispatch_launch(const Expert& expert0, std::uint64_t record_stride, std::uint32_t experts,
                     const std::uint32_t* ids, std::int32_t* column_error,
                     const std::uint16_t* expert_input, std::int32_t columns, std::int32_t slots,
                     const DispatchScratch& scratch, GateFunction gate, Traversal traversal,
                     cudaStream_t stream, std::uint32_t resident_begin = 0,
                     const std::int32_t* frame_table = nullptr, const StreamedBank* bank = nullptr,
                     bool decode_mma = false);
// `decode_mma` (narrow calls only, 1..8 columns): run the gate/up and down projections on the int8
// tensor cores (rowsplit_a16_expert_mma.cuh) when the relevant layout is group 64, Q4/Q5, aligned and
// its limb scratch is set (`scratch.x_limbs` for gate/up, `scratch.middle_limbs` for down), over every
// record the call can resolve (frames, resident bank, streamed bank). Each projection falls back
// independently; output bits are identical to the stock kernel for either route. Down additionally
// requires rows a multiple of 16 and K a multiple of 64 within the shared contribution table.

// ---------------------------------------------------------------------------------------------
// Route-grouped resident dispatch (prefill)
//
// The stock dispatch above launches one CTA per (column, slot, row tile), so one expert's bank
// planes are streamed once per routed column. At prefill widths the same expert is usually routed
// by several columns; this route counts the routed ids on the device, sorts the (column, slot)
// pairs by expert id into the caller's GroupScratch, and computes each expert's whole bucket with
// one tiled exact-integer GEMM per row tile: a warp owns one pair, its 32 lanes own 32 matrix
// rows, and the expert's code bytes are decoded once per (row, logical group) and reused for every
// pair in the bucket. The activation column is staged in shared memory per logical group and read
// as a broadcast. The arithmetic is the same contract as project_row, per output element:
//
//   X_j     = canon::a16_value(v_j, emax) (already encoded per column/pair)
//   P_g     = sum_{j in group g} signed_code_j * X_j, exact int64 (an integer sum is
//             order-independent; |code| <= 16 and |X| < 2^21 bound every partial and every group
//             sum by 2^31, so no int64 accumulation can overflow)
//   c_g     = fl32(P_g) * 2^(emax - 147) * scale_g (group_contribution, unchanged)
//   acc     = (((c_0 + c_1) + ...)) ascending logical group, add_rn, one bf16_rn at the end
//
// so every expert output is byte-identical to the stock dispatch. Padding groups, per-column emax,
// the GeGLU boundary, the canonical NaN of a non-finite column, and a nonzero column error (the
// whole column's slots are canonical NaN) are preserved. Bucket order is not observable: each pair
// writes its own destination.
//
// This route is the resident bank (resident_begin == 0) and, with `frame_table` and/or `bank`, the
// dynamic frame tier's prefill call: every routed id resolves to a frame, a streamed-bank record, or
// (the old CPU handoff) nothing, exactly as dispatch_launch resolves it. Callers select it for wide
// calls; a narrow call (decode) stays on the stock per-column dispatch so no launch or scratch
// traffic is added there.
struct GroupScratch {
    std::int32_t* offsets = nullptr; // [experts + 1] device: bucket starts, offsets[experts] = routed pairs
    std::int32_t* pairs   = nullptr; // [columns * slots] device: pair index (column * slots + slot)
    // The wide gate/up kernel's schedule (--gemma4-moe-prefill-kernel wide): `chunks` is the
    // exclusive prefix of per-expert 32-pair chunk counts, chunks[experts] the chunk total (the
    // wide kernel multiplies it by its row-slice group count for the item total), and `work` a
    // one-slot counter the route kernel zeroes each call.
    std::int32_t* chunks  = nullptr; // [experts + 1] device
    std::int32_t* work    = nullptr; // [1] device
};

// The bucketing kernel counts into shared memory; a bank wider than this keeps the stock dispatch.
inline constexpr std::uint32_t kGroupedDispatchMaxExperts = 12288;

void require_group(const Expert& expert0, std::uint64_t record_stride, std::uint32_t experts,
                   std::int32_t columns, std::int32_t slots, const GroupScratch& group);

// Equivalent output to dispatch_launch(..., resident_begin = 0, frame_table, bank) on the same
// inputs. `traversal` is accepted for call compatibility: both stock tilings walk the same logical
// groups in ascending order, so this route's per-group fold is identical for either value.
void dispatch_grouped_launch(const Expert& expert0, std::uint64_t record_stride,
                             std::uint32_t experts, const std::uint32_t* ids,
                             std::int32_t* column_error, const std::uint16_t* expert_input,
                             std::int32_t columns, std::int32_t slots,
                             const DispatchScratch& scratch, const GroupScratch& group,
                             GateFunction gate, Traversal traversal, cudaStream_t stream,
                             const std::int32_t* frame_table = nullptr,
                             const StreamedBank* bank = nullptr);

// Route-grouped wide-call dispatch with INT8 activations (--gemma4-moe-prefill int8-g32|int8-g64).
// The weights are the stored signed 4/5-bit codes exactly (held as unsigned u8 and corrected by the
// per-group activation code sum, so the integer dot is exact); only the activation is lossy: one
// INT8 code per value with an FP32 scale per `group` values of K, and one BF16 rounding at the end.
// The bucket selection, destination layout, padding groups, canonical NaN and invalid-id handling are
// the grouped A16 route's; `prefill` picks the activation group (32 or 64) and must equal the bank's
// gate/up group size (down is quantized at its own group size). Requires the A8 scratch pointers.
// Whether `mode`'s activation group matches this bank and both roles are a supported code width
// (4/5-bit, group 32 or 64). A false result means the caller keeps the exact A16 route.
[[nodiscard]] bool expert_a8_supported(const Expert& expert0, ExpertPrefill mode) noexcept;

void dispatch_grouped_a8_launch(const Expert& expert0, std::uint64_t record_stride,
                                std::uint32_t experts, const std::uint32_t* ids,
                                std::int32_t* column_error, const std::uint16_t* expert_input,
                                std::int32_t columns, std::int32_t slots,
                                const DispatchScratch& scratch, const GroupScratch& group,
                                GateFunction gate, ExpertPrefill prefill, cudaStream_t stream,
                                const std::int32_t* frame_table = nullptr,
                                const StreamedBank* bank = nullptr,
                                bool wide_kernel = false);

} // namespace infernix::ops::gemma4_moe
