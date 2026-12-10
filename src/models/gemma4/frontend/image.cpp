#include "models/gemma4/frontend/image.h"

#include "core/content_hash.h"
#include "media/decode/decode.h"
#include "media/decode/resize.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <string>

namespace infernix::models::gemma4 {
namespace {

std::uint16_t to_bf16(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    // Round to nearest even: add 0x7FFF + the retained bit.
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

// The processor's rescale: a uint8 sample times 1/255 in FP32, then BF16. transformers multiplies by the FP32 value of
// 1/255 (rescale_factor), so the multiplication and not a division is what this reproduces.
const std::array<std::uint16_t, 256>& rescaled() {
    static const std::array<std::uint16_t, 256> table = [] {
        std::array<std::uint16_t, 256> out{};
        constexpr float scale = 1.0F / 255.0F;
        for (int value = 0; value < 256; ++value) {
            out[static_cast<std::size_t>(value)] = to_bf16(static_cast<float>(value) * scale);
        }
        return out;
    }();
    return table;
}

media::decode::Policy decode_policy(const std::function<void()>& checkpoint) {
    media::decode::Policy policy;
    // No keep_alpha: Gemma's do_convert_rgb is Pillow's convert("RGB"), which drops the alpha plane (measured against
    // Gemma4ImageProcessor; there is no compositing).
    policy.keep_alpha = false;
    policy.checkpoint = checkpoint;
    return policy;
}

[[noreturn]] void refuse(const media::decode::Error& error) {
    throw RequestError(error.kind() == media::decode::ErrorKind::BudgetExceeded ? RequestErrorKind::MediaBudgetExceeded
                                                                                 : RequestErrorKind::InvalidMedia,
                       std::string("Gemma 4 image: ") + error.what());
}

void check_budget(std::uint32_t max_soft_tokens) {
    if (!supported_soft_tokens(max_soft_tokens)) {
        throw RequestError(RequestErrorKind::InvalidMedia,
                           "Gemma 4 image: the soft-token budget must be one of 70, 140, 280, 560 or 1120, not " +
                               std::to_string(max_soft_tokens));
    }
}

} // namespace

VisionImagePlan vision_image_plan(std::int32_t width, std::int32_t height, std::uint32_t max_soft_tokens) {
    check_budget(max_soft_tokens);
    if (width <= 0 || height <= 0) {
        throw RequestError(RequestErrorKind::InvalidMedia, "Gemma 4 image: an empty image");
    }
    const auto side = static_cast<std::int64_t>(kVisionTokenEdge);
    // Gemma4ImageProcessor._preprocess: max_patches = max_soft_tokens * pooling_kernel_size**2, then
    // get_aspect_ratio_preserving_size's arithmetic, in double as the reference does it.
    const auto max_patches        = static_cast<std::int64_t>(vision_max_patches(max_soft_tokens));
    const double target_px        = static_cast<double>(max_patches) *
                             static_cast<double>(kVisionPatchSize) * static_cast<double>(kVisionPatchSize);
    const double factor           = std::sqrt(target_px / (static_cast<double>(width) * static_cast<double>(height)));
    const double ideal_height     = factor * static_cast<double>(height);
    const double ideal_width      = factor * static_cast<double>(width);
    std::int64_t target_height    = static_cast<std::int64_t>(std::floor(ideal_height / static_cast<double>(side))) * side;
    std::int64_t target_width     = static_cast<std::int64_t>(std::floor(ideal_width / static_cast<double>(side))) * side;
    if (target_height == 0 && target_width == 0) {
        throw RequestError(RequestErrorKind::InvalidMedia,
                           "Gemma 4 image: resizing " + std::to_string(width) + " x " + std::to_string(height) +
                               " to a 0 x 0 image");
    }
    const std::int64_t max_side_length = (max_patches / kVisionTokensPerAxis) * side;
    if (target_height == 0) {
        target_height = side;
        target_width  = std::min(static_cast<std::int64_t>(std::floor(static_cast<double>(width) /
                                                                     static_cast<double>(height))) * side,
                                max_side_length);
    } else if (target_width == 0) {
        target_width  = side;
        target_height = std::min(static_cast<std::int64_t>(std::floor(static_cast<double>(height) /
                                                                     static_cast<double>(width))) * side,
                                max_side_length);
    }
    if (static_cast<double>(target_height) * static_cast<double>(target_width) > target_px) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "Gemma 4 image: resizing " + std::to_string(width) + " x " + std::to_string(height) +
                               " to " + std::to_string(target_height) + " x " + std::to_string(target_width) +
                               " exceeds " + std::to_string(max_patches) + " patches");
    }
    VisionImagePlan plan;
    plan.source_width  = width;
    plan.source_height = height;
    plan.height        = static_cast<std::int32_t>(target_height);
    plan.width         = static_cast<std::int32_t>(target_width);
    plan.rows          = static_cast<std::int32_t>(target_height / kVisionPatchSize);
    plan.cols          = static_cast<std::int32_t>(target_width / kVisionPatchSize);
    plan.soft_tokens   = static_cast<std::uint32_t>(static_cast<std::int64_t>(plan.rows) * plan.cols /
                                                 static_cast<std::int64_t>(kVisionTokensPerAxis));
    return plan;
}

MediaGeometry vision_image_geometry(std::span<const std::uint8_t> bytes) {
    try {
        const media::decode::ImageInfo info = media::decode::inspect_image(bytes, decode_policy({}));
        return {info.width, info.height};
    } catch (const media::decode::Error& error) {
        refuse(error);
    }
}

VisionImage prepare_vision_image(std::span<const std::uint8_t> bytes, std::uint32_t max_soft_tokens,
                                 const std::function<void()>& checkpoint, bool keep_rgb) {
    check_budget(max_soft_tokens);
    media::decode::Image image;
    try {
        image = media::decode::decode_image(bytes, decode_policy(checkpoint));
    } catch (const media::decode::Error& error) {
        refuse(error);
    }
    const VisionImagePlan plan = vision_image_plan(image.width, image.height, max_soft_tokens);
    if (plan.width != image.width || plan.height != image.height) {
        image = media::decode::resize_bicubic(image, plan.width, plan.height, checkpoint);
    }
    if (checkpoint) { checkpoint(); }

    VisionImage out;
    out.plan = plan;
    const std::size_t patches  = out.patch_count();
    constexpr std::size_t kPatchValues = static_cast<std::size_t>(kVisionPatchSize) * kVisionPatchSize * 3;
    out.patches.resize(patches * kPatchValues);
    out.positions.resize(patches * 2);
    const auto& lut = rescaled();
    const std::uint8_t* rgb = image.rgb.data();
    std::uint16_t* patch = out.patches.data();
    std::int32_t* position = out.positions.data();
    for (std::int32_t py = 0; py < plan.rows; ++py) {
        if (checkpoint && (py % 16) == 0) { checkpoint(); }
        for (std::int32_t px = 0; px < plan.cols; ++px) {
            for (std::uint32_t ky = 0; ky < kVisionPatchSize; ++ky) {
                const std::size_t row = static_cast<std::size_t>(py * static_cast<std::int32_t>(kVisionPatchSize) +
                                                                 static_cast<std::int32_t>(ky)) *
                                        static_cast<std::size_t>(image.width);
                for (std::uint32_t kx = 0; kx < kVisionPatchSize; ++kx) {
                    const std::uint8_t* source =
                        rgb + (row + static_cast<std::size_t>(px * static_cast<std::int32_t>(kVisionPatchSize) +
                                                              static_cast<std::int32_t>(kx))) * 3;
                    *patch++ = lut[source[0]];
                    *patch++ = lut[source[1]];
                    *patch++ = lut[source[2]];
                }
            }
            *position++ = px;
            *position++ = py;
        }
    }
    if (keep_rgb) { out.rgb = std::move(image.rgb); }
    return out;
}

std::uint64_t vision_image_key(const VisionImage& image) noexcept {
    std::uint64_t key = 0x67656d6d6134696dULL;
    key = key * 0x9e3779b97f4a7c15ULL + static_cast<std::uint32_t>(image.plan.rows);
    key = key * 0x9e3779b97f4a7c15ULL + static_cast<std::uint32_t>(image.plan.cols);
    key = key * 0x9e3779b97f4a7c15ULL +
          content_hash(reinterpret_cast<const std::byte*>(image.patches.data()),
                       image.patches.size() * sizeof(std::uint16_t));
    return key * 0x9e3779b97f4a7c15ULL + image.patches.size();
}
} // namespace infernix::models::gemma4
