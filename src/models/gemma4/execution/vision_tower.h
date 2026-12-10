#pragma once

// The Gemma 4 vision tower's 27-layer forward (docs/plans/20261209-gemma4-vision-design.md §1.1,
// §4.4). It turns one or more images' patch payloads into the soft-token embeddings the LM
// consumes, in image order:
//
//   x = linear(2 * (patch - 0.5)) + x-table[x] + y-table[y]
//   per layer:  x += post_attn_norm(o_proj(attn(q/k/v norms, axial 2-D RoPE)))
//               x += post_ffn_norm(down(geglu(gate(h), up(h))))
//   rows = standardize(pool(x)) -> weightless norm -> embedding_projection
//
// All arithmetic uses the tree's existing Ops: ops::gemma4_vision_scale_patches,
// ops::gemma4_vision_axial_rope, ops::gemma4_vision_attention, ops::gemma4_vision_pool,
// ops::gemma4_vision_rmsnorm, ops::rmsnorm, ops::linear (or ops::fp8_row_cublas for an FP8 row
// matrix), ops::geglu, ops::residual_add and ops::vision_pos_embed_add.
//
// Program-free: the caller owns the workspace and the output tensor. Images run one at a time over
// the largest image's buffers, so an image's rows are the same alone or beside other images.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/fp8_row_cublas.h"
#include "models/gemma4/config.h"
#include "models/gemma4/execution/vision_weights.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::models::gemma4::execution {

class VisionOffloadedTower;  // vision_offload.h: the pinned-RAM streamed tower (§5)

// interface: owned by V3 (src/models/gemma4/frontend/image.h VisionImage). One image exactly as the
// tower consumes it, with no padding:
//   patches   BF16 [cols * rows][3 * patch_size^2], row i = (py * cols + px) in the processor's
//             (py, px, c) patch order, rescaled by 1/255 (2 * (x - 0.5) is the tower's first Op);
//   positions int32 [cols * rows][2], (x, y) 0-based.
// V3's VisionImage maps onto this: patches/positions are its vectors and plan.cols/plan.rows are
// the axes. Both axes are multiples of 3, so soft tokens = cols * rows / 9.
struct VisionInput {
    std::span<const std::uint16_t> patches;
    std::span<const std::int32_t> positions;
    std::int32_t cols = 0;
    std::int32_t rows = 0;

    [[nodiscard]] std::size_t patch_count() const noexcept {
        return static_cast<std::size_t>(cols) * static_cast<std::size_t>(rows);
    }
    [[nodiscard]] std::size_t soft_tokens() const noexcept { return patch_count() / 9; }
};

// One encode's device layout, sized for the largest image and the sum of the images' soft tokens.
// 1120 soft tokens = 10,080 patches on one image.
struct VisionWorkspace {
    std::size_t bytes        = 0;
    std::size_t patches      = 0; // BF16 [patch_pixels, max_patches], scaled in place
    std::size_t positions    = 0; // I32 [max_patches, 2]
    std::size_t pos_indices  = 0; // I32 [4, max_patches]
    std::size_t pos_weights  = 0; // FP32 [4, max_patches]
    std::size_t rope         = 0; // FP32 [head_dim, max_patches]
    std::size_t x            = 0; // BF16 [hidden, max_patches]
    std::size_t norm         = 0; // BF16 [hidden, max_patches]
    std::size_t attention    = 0; // BF16 [hidden, max_patches]
    std::size_t qkv          = 0; // BF16 [3 * hidden, max_patches], the fused projection's output
    std::size_t heads        = 0; // BF16 [3 * hidden, max_patches], q/k/v planes copied row-major
    std::size_t gate_up      = 0; // BF16 [2 * intermediate, max_patches], the fused gate/up bank
    std::size_t product      = 0; // BF16 [intermediate, max_patches], the GeGLU result
    std::size_t attended     = 0; // BF16 [hidden, max_patches], the attention output
    std::size_t projected    = 0; // BF16 [hidden, max_patches], a projection's [hidden] output
    std::size_t pool_offsets = 0; // I32 [max_soft_tokens + 1]
    std::size_t pool_members = 0; // I32 [max_patches]
    std::size_t pooled       = 0; // BF16 [hidden, total_soft_tokens]
    std::size_t pooled_norm  = 0; // BF16 [hidden, total_soft_tokens]
    std::size_t linear_scratch = 0;
    std::int32_t max_patches       = 0;
    std::int32_t max_soft_tokens   = 0;
    std::int32_t total_soft_tokens = 0;
};

// Sizes and lays out one encode over `items`. The same plan must be passed to vision_encode.
// Throws std::invalid_argument for an empty list, a non-positive axis, an axis that is not a
// multiple of the pool size, or a patch payload whose length disagrees with the axes.
[[nodiscard]] VisionWorkspace plan_vision_workspace(const VisionConfig& config,
                                                    const VisionTowerGeometry& geometry,
                                                    std::span<const VisionInput> items);

// The patch count of one image at `soft_tokens` (70/140/280/560/1120): the sizing a Program
// reserves for one encode window before the frontend's aspect plan is known.
[[nodiscard]] std::int32_t vision_patches_for_soft_tokens(const VisionConfig& config,
                                                          std::uint32_t soft_tokens);

// Encodes every item into `output`, contiguous BF16 [text_hidden_size, total_soft_tokens], rows in
// item order. `arena` holds `plan.bytes`; `gemm` is the caller's cuBLAS resource (it runs an FP8
// row projection; a BF16/Q8 tower never touches it). `layer_taps`, when non-empty, holds one entry
// per encoder layer and requires exactly one item: a non-null tap receives that layer's residual
// x, BF16 [hidden, patches], for parity harnesses.
// Optional per-stage taps for the parity harness (layer 0 only). Each pointer, when non-null,
// receives a copy of that stage's device tensor (BF16). Q/K/V planes are the contiguous
// [head_dim, heads, patches] views the tower itself uses.
struct VisionDebugTaps {
    Tensor* patch_scaled = nullptr;      // [patch_pixels, patches] after 2*(x-0.5)
    Tensor* patch_proj = nullptr;        // [hidden, patches] before the position add
    Tensor* pos_added = nullptr;         // [hidden, patches]
    Tensor* input_norm = nullptr;        // layer 0's input_layernorm output
    Tensor* q = nullptr;                 // q_proj output, [head_dim, heads, patches]
    Tensor* k = nullptr;
    Tensor* v = nullptr;
    Tensor* q_normed = nullptr;          // after q_norm
    Tensor* k_normed = nullptr;
    Tensor* v_normed = nullptr;
    Tensor* q_rotated = nullptr;         // after axial RoPE
    Tensor* k_rotated = nullptr;
    Tensor* attended = nullptr;          // attention output, [head_dim, heads, patches]
    Tensor* o_projected = nullptr;       // [hidden, patches]
    Tensor* post_attn_normed = nullptr;  // post_attention_layernorm output
    Tensor* attn_residual = nullptr;     // x after the attention residual add
    Tensor* mlp_out = nullptr;           // down projection output, pre post-FF norm
    Tensor* layer_out = nullptr;         // x after the FF residual add
};

void vision_encode(DeviceExecutionView execution, const VisionConfig& config,
                   const VisionParameters& parameters, std::span<const VisionInput> items,
                   Tensor& output, const VisionWorkspace& plan, DeviceSpan arena,
                   ops::Fp8RowCublasContext& gemm, cudaStream_t stream,
                   std::span<Tensor> layer_taps = {},
                   VisionOffloadedTower* offload = nullptr,
                   VisionDebugTaps* debug = nullptr);

} // namespace infernix::models::gemma4::execution
