#pragma once

// Gemma 4's image processor (transformers' Gemma4ImageProcessor; design
// docs/plans/20261209-gemma4-vision-design.md §1.2/§1.6): the aspect-ratio-preserving plan from the soft-token cap,
// FFmpeg decode, torchvision/Pillow bicubic resize, patchify in (py, px, c) order and the patch position ids.
//
// The plan is a cap, not a count: max_patches = max_soft_tokens * pooling_kernel_size^2 (9), both sides floored to a
// multiple of pooling_kernel_size * patch_size (48), so an image yields cols * rows / 9 <= max_soft_tokens soft
// tokens. Unlike HF's batched processor the payload holds only the real patches: no padding to max_patches (the tower
// masks pad patches and the pooler drops their bins, so an exact-size payload produces the same rows without the
// padding compute; design §1.2).
//
// Values are the processor's: the resized RGB rescaled by 1/255 in FP32 (transformers' rescale), then BF16. The
// model's own 2 * (x - 0.5) patch scale is the tower's first op, not this payload's.

#include "infernix/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace infernix::models::gemma4 {

inline constexpr std::uint32_t kVisionPatchSize    = 16;
inline constexpr std::uint32_t kVisionPoolingKernel = 3;
// pooling_kernel_size * patch_size: both resized sides are multiples of it, and one soft token is its square.
inline constexpr std::uint32_t kVisionTokenEdge   = kVisionPatchSize * kVisionPoolingKernel;
inline constexpr std::uint32_t kVisionTokensPerAxis = kVisionPoolingKernel * kVisionPoolingKernel;

// The budgets the checkpoint's processor declares (Gemma4ImageProcessor._SUPPORTED_SOFT_TOKENS), and its default.
inline constexpr std::uint32_t kVisionDefaultSoftTokens = 280;
[[nodiscard]] constexpr bool supported_soft_tokens(std::uint32_t value) noexcept {
    return value == 70 || value == 140 || value == 280 || value == 560 || value == 1120;
}

// The patch cap the processor derives from a soft-token budget: max_soft_tokens * pooling_kernel_size^2.
[[nodiscard]] constexpr std::uint64_t vision_max_patches(std::uint32_t max_soft_tokens) noexcept {
    return static_cast<std::uint64_t>(max_soft_tokens) * kVisionTokensPerAxis;
}

// One image's geometry: the decoded (source) size, the resized size, the patch grid and the soft tokens it yields.
// `soft_tokens` is cols * rows / 9 (an integer: both patch counts are multiples of 3).
struct VisionImagePlan {
    std::int32_t source_width  = 0;
    std::int32_t source_height = 0;
    std::int32_t width         = 0;
    std::int32_t height        = 0;
    std::int32_t cols          = 0;
    std::int32_t rows          = 0;
    std::uint32_t soft_tokens  = 0;

    [[nodiscard]] friend constexpr bool operator==(const VisionImagePlan&,
                                                   const VisionImagePlan&) noexcept = default;
};

// get_aspect_ratio_preserving_size for a decoded size, without decoding pixels. Throws RequestError InvalidMedia for
// an empty image or a budget outside (70, 140, 280, 560, 1120), and RequestError MediaBudgetExceeded for the
// processor's own "exceeds max_patches" refusal (which its arithmetic cannot produce below 1120; the check is kept
// because the reference has it).
[[nodiscard]] VisionImagePlan vision_image_plan(std::int32_t width, std::int32_t height,
                                                std::uint32_t max_soft_tokens);

// The display geometry of encoded image bytes without decoding their pixels (RequestError InvalidMedia on a
// non-image or an undecodable one).
[[nodiscard]] MediaGeometry vision_image_geometry(std::span<const std::uint8_t> bytes);

// One image as the vision tower consumes it. patches/positions hold only the real patches (rows * cols entries):
//   patches:   BF16 [rows * cols][3 * 16 * 16], patch row (py, px, c): the processor's (c, ph, 16, pw, 16) ->
//              permute(1, 3, 2, 4, 0) order, rescaled by 1/255 (the 2 * (x - 0.5) scale is the tower's first op).
//   positions: int32 [rows * cols][2] (x, y): HF's meshgrid(arange(cols), arange(rows), indexing="xy") reshaped, i.e.
//              entry i = (py * cols + px) holds (px, py). Positions are 0-based; a padded HF payload uses -1, which
//              an exact-size payload never has.
struct VisionImage {
    VisionImagePlan plan;
    std::vector<std::uint16_t> patches;
    std::vector<std::int32_t> positions;
    // The resized RGB (width * height * 3, row-major) when the caller asked to keep it (the parity harness dumps the
    // prepared RGB, design §6.2); empty otherwise. The media cache never keeps it.
    std::vector<std::uint8_t> rgb;

    [[nodiscard]] std::size_t patch_count() const noexcept {
        return static_cast<std::size_t>(plan.rows) * static_cast<std::size_t>(plan.cols);
    }
    // The retained bytes this payload accounts for (patches and positions; not the struct or rgb).
    [[nodiscard]] std::size_t payload_bytes() const noexcept {
        return patches.size() * sizeof(std::uint16_t) + positions.size() * sizeof(std::int32_t);
    }
};

// Decodes, plans, resizes and patchifies one image. RequestError InvalidMedia for an undecodable or empty image,
// MediaBudgetExceeded for one the decoder's byte/pixel policy refuses. `checkpoint` runs between stages.
[[nodiscard]] VisionImage prepare_vision_image(std::span<const std::uint8_t> bytes,
                                               std::uint32_t max_soft_tokens,
                                               const std::function<void()>& checkpoint = {},
                                               bool keep_rgb = false);

// The image's content identity for prefix-cache keys: its grid and every word of its processed patches (the tower's
// whole input), so two images with the same placeholder ids never share a cached block.
[[nodiscard]] std::uint64_t vision_image_key(const VisionImage& image) noexcept;
} // namespace infernix::models::gemma4
