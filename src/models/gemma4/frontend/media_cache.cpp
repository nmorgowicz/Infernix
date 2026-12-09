#include "models/gemma4/frontend/media_cache.h"

#include "core/content_hash.h"

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace infernix::models::gemma4 {
namespace {

struct MediaCacheKey {
    std::uint64_t content      = 0;
    std::size_t bytes          = 0;
    std::uint32_t soft_tokens  = 0;

    [[nodiscard]] friend bool operator<(const MediaCacheKey& left, const MediaCacheKey& right) noexcept {
        if (left.content != right.content) { return left.content < right.content; }
        if (left.bytes != right.bytes) { return left.bytes < right.bytes; }
        return left.soft_tokens < right.soft_tokens;
    }
};

struct Build {
    std::shared_ptr<const VisionImage> value;
    std::exception_ptr error;
    bool ready     = false;
    bool abandoned = false;
};

struct Retained {
    std::shared_ptr<const VisionImage> value;
    std::list<MediaCacheKey>::iterator lru;
    std::size_t bytes = 0;
};

} // namespace

struct VisionMediaCache::Impl {
    explicit Impl(std::size_t capacity_bytes_) : capacity(capacity_bytes_) {}

    mutable std::mutex mutex;
    std::condition_variable changed;
    const std::size_t capacity;
    std::map<MediaCacheKey, Retained> retained;
    std::list<MediaCacheKey> lru; // front: most recently used
    std::map<MediaCacheKey, std::shared_ptr<Build>> active;
    std::size_t retained_bytes = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions = 0;
    std::uint64_t oversize_bypasses = 0;

    void touch(std::map<MediaCacheKey, Retained>::iterator entry) {
        lru.splice(lru.begin(), lru, entry->second.lru);
    }

    void retain(const MediaCacheKey& key, std::shared_ptr<const VisionImage> value, std::size_t bytes) {
        if (bytes > capacity) {
            ++oversize_bypasses;
            return;
        }
        while (!lru.empty() && retained_bytes + bytes > capacity) {
            const MediaCacheKey& victim = lru.back();
            auto at = retained.find(victim);
            if (at == retained.end()) {
                lru.pop_back();
                continue;
            }
            retained_bytes -= at->second.bytes;
            retained.erase(at);
            lru.pop_back();
            ++evictions;
        }
        lru.push_front(key);
        retained.emplace(key, Retained{.value = std::move(value), .lru = lru.begin(), .bytes = bytes});
        retained_bytes += bytes;
    }
};

VisionMediaCache::VisionMediaCache(std::size_t capacity_bytes) : impl_(std::make_unique<Impl>(capacity_bytes)) {}
VisionMediaCache::~VisionMediaCache() = default;

std::shared_ptr<const VisionImage>
VisionMediaCache::get_or_prepare(std::span<const std::uint8_t> bytes, std::uint32_t max_soft_tokens,
                                 const std::function<void()>& checkpoint, VisionMediaRequestStats& stats) {
    const MediaCacheKey key{.content = content_hash(reinterpret_cast<const std::byte*>(bytes.data()), bytes.size()),
                            .bytes = bytes.size(),
                            .soft_tokens = max_soft_tokens};
    // A waiter whose producer's build was abandoned for the producer's own control (cancellation or expiry)
    // prepares again under its own control instead of inheriting that error. A content error is shared.
    for (int attempt = 0; attempt < 4; ++attempt) {
        std::shared_ptr<Build> build;
        bool producer = false;
        {
            std::lock_guard lock(impl_->mutex);
            if (const auto hit = impl_->retained.find(key); hit != impl_->retained.end()) {
                impl_->touch(hit);
                ++impl_->hits;
                ++stats.hits;
                stats.reused_patch_bytes += hit->second.bytes;
                return hit->second.value;
            }
            const auto flight = impl_->active.find(key);
            if (flight == impl_->active.end()) {
                build = std::make_shared<Build>();
                impl_->active.emplace(key, build);
                producer = true;
                ++impl_->misses;
                ++stats.misses;
            } else {
                build = flight->second;
                ++impl_->singleflight_waits;
                ++stats.singleflight_waits;
            }
        }

        if (!producer) {
            while (true) {
                {
                    std::unique_lock lock(impl_->mutex);
                    if (build->ready) { break; }
                    impl_->changed.wait_for(lock, std::chrono::milliseconds(50));
                }
                if (checkpoint) { checkpoint(); }
            }
            if (build->error) {
                if (build->abandoned) { continue; }
                std::rethrow_exception(build->error);
            }
            stats.reused_patch_bytes += build->value ? build->value->payload_bytes() : 0;
            return build->value;
        }

        std::shared_ptr<const VisionImage> value;
        std::exception_ptr error;
        bool abandoned = false;
        try {
            auto prepared = std::make_shared<VisionImage>(
                prepare_vision_image(bytes, max_soft_tokens, checkpoint, false));
            stats.built_patch_bytes += prepared->payload_bytes();
            value = std::move(prepared);
        } catch (...) {
            error = std::current_exception();
            try {
                std::rethrow_exception(error);
            } catch (const RequestError& failure) {
                abandoned = failure.kind() == RequestErrorKind::Cancelled ||
                            failure.kind() == RequestErrorKind::QueueTimeout;
            } catch (...) {
            }
        }
        {
            std::lock_guard lock(impl_->mutex);
            impl_->active.erase(key);
            build->value = value;
            build->error = error;
            build->abandoned = abandoned;
            build->ready = true;
            if (value) { impl_->retain(key, value, value->payload_bytes()); }
        }
        impl_->changed.notify_all();
        if (error) { std::rethrow_exception(error); }
        return value;
    }
    throw std::runtime_error("gemma4 vision media cache: too many abandoned builds");
}

MediaCacheSummary VisionMediaCache::summary() const {
    std::lock_guard lock(impl_->mutex);
    MediaCacheSummary out;
    out.capacity_bytes      = impl_->capacity;
    out.retained_bytes      = impl_->retained_bytes;
    out.entries             = impl_->retained.size();
    out.inflight            = impl_->active.size();
    out.preprocess_threads  = 1;
    out.hits                = impl_->hits;
    out.misses              = impl_->misses;
    out.singleflight_waits  = impl_->singleflight_waits;
    out.evictions           = impl_->evictions;
    out.oversize_bypasses   = impl_->oversize_bypasses;
    return out;
}

} // namespace infernix::models::gemma4
