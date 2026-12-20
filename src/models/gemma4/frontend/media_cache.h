#pragma once

// Gemma 4's prepared-image cache (design §2.2: the media cache and single-flight policy transfer from Qwen3.5,
// the payload does not). One build per (image bytes, soft-token budget), shared by every request that asks for it
// while it is in flight; retained payloads are evicted least-recently-used past the byte capacity. A payload larger
// than the whole capacity is prepared and returned but not retained.

#include "models/gemma4/frontend/image.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

namespace infernix::models::gemma4 {

struct VisionMediaRequestStats {
    std::size_t hits               = 0;
    std::size_t misses             = 0;
    std::size_t singleflight_waits = 0;
    std::size_t built_patch_bytes  = 0;
    std::size_t reused_patch_bytes = 0;
};

class VisionMediaCache {
public:
    explicit VisionMediaCache(std::size_t capacity_bytes);
    ~VisionMediaCache();

    VisionMediaCache(const VisionMediaCache&)            = delete;
    VisionMediaCache& operator=(const VisionMediaCache&) = delete;

    // The prepared image for these bytes at this budget, from the cache, a build another caller is running
    // (single-flight), or a build this call runs. `checkpoint` runs between build stages and while waiting.
    [[nodiscard]] std::shared_ptr<const VisionImage>
    get_or_prepare(std::span<const std::uint8_t> bytes, std::uint32_t max_soft_tokens,
                   const std::function<void()>& checkpoint, VisionMediaRequestStats& stats);

    [[nodiscard]] MediaCacheSummary summary() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::gemma4
