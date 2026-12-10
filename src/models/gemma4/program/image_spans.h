#pragma once

// Image spans and the prefill schedule (Gemma 4 vision, design §1.5/§4.5, slice V4). Host-only arithmetic over a prompt's
// PromptMedia: where a prefill call may end so no span straddles two calls, and which prefix of one request's state
// another request may reuse when images are involved. The sliding layers' bidirectional attention covers a span only
// inside one call, and a cached prefix is a state computed from whole images, so both rules are about spans.

#include "infernix/ops/gemma4_attention.h"
#include "models/gemma4/frontend/prompt.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models::gemma4 {

// One image as a cached state remembers it: where its soft tokens sit and its content identity.
struct ImageIdentity {
    std::size_t begin = 0;
    std::size_t count = 0;
    std::uint64_t key = 0;
    [[nodiscard]] friend bool operator==(const ImageIdentity&, const ImageIdentity&) noexcept = default;
    [[nodiscard]] std::size_t end() const noexcept { return begin + count; }
};

[[nodiscard]] inline std::vector<ImageIdentity> image_identities(const PromptMedia& media, std::size_t through) {
    std::vector<ImageIdentity> out;
    for (const PromptImageSpan& image : media.images) {
        if (image.token_end() <= through) { out.push_back({image.token_begin, image.soft_tokens, image.key}); }
    }
    return out;
}

// The end of the prefill call that starts at `first` and would end at `end`, moved so that no image span straddles
// the call's end: an image whose soft tokens the end would split is left to the next call (the end moves back to its
// first soft token); a call that starts at the first soft token extends to the span's end (a span is a whole call's
// worth of rows at most, `chunk`). A call never holds more than ops::kGemma4AttentionMaxSpans spans. Throws
// std::logic_error for a call that starts inside a span (a restore or cut that splits one) or a span wider than a
// call: both are refused earlier (frontend budget check, prefix filters), so reaching them is a bug.
[[nodiscard]] inline std::uint32_t whole_span_call_end(const PromptMedia& media, std::uint32_t first, std::uint32_t end,
                                                       std::uint32_t chunk) {
    std::int32_t inside = 0;
    for (const PromptImageSpan& image : media.images) {
        const auto begin = static_cast<std::uint32_t>(image.token_begin);
        const auto stop  = static_cast<std::uint32_t>(image.token_end());
        if (stop <= first) { continue; }
        if (begin >= end) { break; }
        if (first > begin) {
            throw std::logic_error("Gemma4 prefill call starts inside an image span");
        }
        if (stop <= end) {
            if (++inside > ops::kGemma4AttentionMaxSpans) { return begin; }
            continue;
        }
        // begin < end < stop: the end splits the span.
        if (begin > first) { return begin; }
        if (stop - first > chunk) { throw std::logic_error("Gemma4 image span is wider than a prefill call"); }
        end = stop;
        ++inside;
    }
    return end;
}

// Whether `frontier` lies strictly inside an image span of `media`: a state cut there holds half of a bidirectionally
// attended span.
[[nodiscard]] inline bool inside_image_span(const PromptMedia& media, std::uint32_t frontier) noexcept {
    for (const PromptImageSpan& image : media.images) {
        if (image.token_begin < frontier && frontier < image.token_end()) { return true; }
    }
    return false;
}

// How many leading positions of a state computed over `cached` images (and `common` equal leading token ids) a prompt
// with `wanted` images can reuse: the tokens agree up to `common`; an image that differs (or exists in only one of
// them) ends the agreement at its first soft token, and the prefix never ends inside a shared span.
[[nodiscard]] inline std::uint32_t common_image_prefix(std::span<const ImageIdentity> cached,
                                                       std::span<const ImageIdentity> wanted,
                                                       std::uint32_t common) noexcept {
    std::uint32_t limit = common;
    const std::size_t shared = std::min(cached.size(), wanted.size());
    std::size_t same = 0;
    while (same < shared && cached[same] == wanted[same]) { ++same; }
    if (same < cached.size() || same < wanted.size()) {
        std::size_t begin = SIZE_MAX;
        if (same < cached.size()) { begin = std::min(begin, cached[same].begin); }
        if (same < wanted.size()) { begin = std::min(begin, wanted[same].begin); }
        limit = std::min<std::uint32_t>(limit, static_cast<std::uint32_t>(begin));
    }
    for (std::size_t i = 0; i < same; ++i) {
        if (cached[i].begin < limit && limit < cached[i].end()) { limit = static_cast<std::uint32_t>(cached[i].begin); }
    }
    return limit;
}

} // namespace infernix::models::gemma4
