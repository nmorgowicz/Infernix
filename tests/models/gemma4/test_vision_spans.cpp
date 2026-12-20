// Gemma 4 image spans in the prefill schedule and the prefix identity (design §1.5/§4.5/§6.6/§6.7, slice V4).
// Host only: no GPU, no artifact.
#include "models/gemma4/program/image_spans.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace g4 = infernix::models::gemma4;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

g4::PromptMedia media_of(std::initializer_list<std::pair<std::size_t, std::size_t>> spans, std::uint64_t key = 1) {
    g4::PromptMedia media;
    for (const auto& [begin, count] : spans) {
        g4::PromptImageSpan span;
        span.boi_token   = begin - 1;
        span.token_begin = begin;
        span.soft_tokens = count;
        span.key         = key++;
        media.images.push_back(span);
    }
    return media;
}

bool throws_logic(const g4::PromptMedia& media, std::uint32_t first, std::uint32_t end, std::uint32_t chunk) {
    try {
        (void)g4::whole_span_call_end(media, first, end, chunk, 1U << 20);
    } catch (const std::logic_error&) {
        return true;
    }
    return false;
}

void call_ends() {
    constexpr std::uint32_t kFar = 1U << 20; // a plan end that never binds
    // Chunk 512, one 280-token span at [400, 680): the grid call [0, 512) would split it, so it ends on the 64-row tile
    // boundary before the span (384) and the next call starts there.
    const g4::PromptMedia one = media_of({{400, 280}});
    check(g4::whole_span_call_end(one, 0, 512, 512, kFar) == 384, "a call that would split a span ends on the tile before it");
    check(g4::whole_span_call_end(one, 384, 896, 512, kFar) == 896, "the call that starts before the span and holds it keeps its end");
    check(g4::whole_span_call_end(one, 384, 450, 512, kFar) == 704, "a call that must hold the span extends over it, to the next tile boundary");
    check(g4::whole_span_call_end(one, 400, 450, 512, kFar) == 704, "a call that starts at the span extends to the next tile boundary");
    check(g4::whole_span_call_end(one, 400, 450, 512, 690) == 690, "the extension stops at the plan's end");
    check(g4::whole_span_call_end(one, 400, 450, 512, 760) == 760, "less than a tile left after the boundary: run to the plan's end");
    check(g4::whole_span_call_end(one, 400, 450, 512, 767) == 767, "a tail of 63 rows is absorbed");
    check(g4::whole_span_call_end(one, 400, 450, 512, 768) == 704, "a tail of a whole tile stays a call of its own");
    check(g4::whole_span_call_end(one, 400, 450, 330, 760) == 730, "the tail is absorbed only as far as the chunk allows");
    check(g4::whole_span_call_end(one, 400, 450, 512, 680) == 680, "the extension never stops short of the span");
    check(g4::whole_span_call_end(one, 400, 450, 300, kFar) == 700, "the extension stops at the chunk");
    check(g4::whole_span_call_end(one, 400, 450, 280, kFar) == 680, "a span as wide as the chunk ends exactly at its end");
    check(g4::whole_span_call_end(one, 0, 300, 512, kFar) == 300, "a call that ends before the span is untouched");
    check(g4::whole_span_call_end(one, 680, 1192, 512, kFar) == 1192, "a call after the span is untouched");
    check(g4::whole_span_call_end(one, 0, 400, 512, kFar) == 400, "a call that ends exactly at the span begin is untouched");
    check(g4::whole_span_call_end(one, 0, 680, 1024, kFar) == 680, "a call that holds the span whole is untouched");
    check(throws_logic(one, 500, 700, 512), "a call that starts inside a span is a bug");
    // The span begins inside the call's first tile: the call cannot end on a boundary past its start, so it extends.
    const g4::PromptMedia early = media_of({{30, 280}});
    check(g4::whole_span_call_end(early, 0, 512, 512, kFar) == 512, "a span inside the first tile is held by the call");
    check(g4::whole_span_call_end(early, 0, 100, 512, kFar) == 320, "a short call over an early span extends to the tile boundary");
    // A span wider than a call can never run.
    check(throws_logic(media_of({{10, 600}}), 10, 20, 512), "a span wider than the chunk is refused");
    check(g4::whole_span_call_end(media_of({{30, 530}}), 0, 100, 512, kFar) == 30, "a span that no call from the first row could hold cuts at the span");

    // Two spans: the first fits the call, the second is split by the end.
    const g4::PromptMedia two = media_of({{70, 280}, {400, 280}});
    check(g4::whole_span_call_end(two, 0, 512, 512, kFar) == 384, "the second span is left to the next call");
    check(g4::whole_span_call_end(two, 0, 1024, 1024, kFar) == 1024, "both whole spans fit one call");
    // The tile boundary before the second span would split the first: cut at the span itself.
    const g4::PromptMedia tight = media_of({{10, 330}, {350, 280}});
    check(g4::whole_span_call_end(tight, 0, 400, 512, kFar) == 350, "no tile boundary between two spans cuts at the second");
    // Extending over a span whose end then splits the next one.
    const g4::PromptMedia chained = media_of({{100, 300}, {410, 300}});
    check(g4::whole_span_call_end(chained, 100, 150, 512, kFar) == 410, "extension over the first span never splits a second");
    // Many spans in one call stop at the span table's capacity.
    g4::PromptMedia many;
    for (std::size_t i = 0; i < 70; ++i) {
        g4::PromptImageSpan span;
        span.token_begin = 100 + i * 80;
        span.soft_tokens = 70;
        many.images.push_back(span);
    }
    const std::uint32_t capped = g4::whole_span_call_end(many, 0, 8192, 8192, kFar);
    check(capped == 100 + 64 * 80, "a call holds at most 64 spans");
    // No media: the end is the plan's.
    check(g4::whole_span_call_end(g4::PromptMedia{}, 5, 99, 128, kFar) == 99, "text calls are untouched");
}

void inside() {
    const g4::PromptMedia one = media_of({{400, 280}});
    check(!g4::inside_image_span(one, 400), "the span's first soft token is a boundary");
    check(g4::inside_image_span(one, 401), "one past the first soft token is inside");
    check(g4::inside_image_span(one, 679), "the last soft token is inside");
    check(!g4::inside_image_span(one, 680), "the span's end is a boundary");
    check(!g4::inside_image_span(g4::PromptMedia{}, 100), "no span, no inside");
}

void reuse() {
    using I = g4::ImageIdentity;
    const std::vector<I> cached = {{400, 280, 7}};
    // Same image, tokens agree far past it: the whole common prefix.
    check(g4::common_image_prefix(cached, std::vector<I>{{400, 280, 7}}, 900) == 900, "the same image shares its prefix");
    // A different image with the same placeholder ids: the prefix ends where the image begins.
    check(g4::common_image_prefix(cached, std::vector<I>{{400, 280, 8}}, 900) == 400, "a different image ends the prefix at its start");
    // No image in the new prompt but equal ids (a literal placeholder run): same.
    check(g4::common_image_prefix(cached, std::vector<I>{}, 900) == 400, "a missing image ends the prefix at its start");
    // An image only the new prompt has, past the shared tokens: nothing to cut.
    check(g4::common_image_prefix(std::vector<I>{}, std::vector<I>{{800, 280, 9}}, 500) == 500,
          "a later image leaves an earlier prefix whole");
    // The shared tokens end inside the shared span: pulled back to the span's start.
    check(g4::common_image_prefix(cached, std::vector<I>{{400, 280, 7}}, 500) == 400,
          "a prefix never ends inside a shared span");
    // The first image equal, the second different.
    const std::vector<I> two = {{100, 70, 1}, {400, 280, 2}};
    check(g4::common_image_prefix(two, std::vector<I>{{100, 70, 1}, {400, 280, 3}}, 900) == 400,
          "the second image decides");
    // Same image at a different position is a different state.
    check(g4::common_image_prefix(cached, std::vector<I>{{410, 280, 7}}, 900) == 400, "a moved image ends the prefix");
}

void keys() {
    const g4::PromptMedia a = media_of({{100, 70}}, 11);
    const g4::PromptMedia b = media_of({{100, 70}}, 12);
    check(a.block_extra(0) == 0, "a block before the image carries no key");
    check(a.block_extra(1) != 0 && a.block_extra(1) == a.block_extra(2),
          "blocks from the image's on carry its key");
    check(a.block_extra(1) != b.block_extra(1), "different images key differently");
    check(a.block_extras(4).size() == 4 && g4::PromptMedia{}.block_extras(4).empty(),
          "a text prompt has no extra keys");
    const g4::PromptMedia c = media_of({{100, 70}, {300, 70}}, 11);
    check(c.block_extra(1) == a.block_extra(1) && c.block_extra(4) != a.block_extra(4),
          "a second image changes the keys from its block on");
    const auto ids = g4::image_identities(c, 300);
    check(ids.size() == 1 && ids[0].begin == 100, "a state cut before the second image remembers only the first");
}

} // namespace

int main() {
    call_ends();
    inside();
    reuse();
    keys();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "gemma4 vision spans: ok\n";
    return 0;
}
