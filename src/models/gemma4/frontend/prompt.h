#pragma once

#include "infernix/types.h"
#include "models/gemma4/frontend/image.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/tap_planner.h"
#include "models/gemma4/ngram.h"
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::gemma4 {

// One image inside a prepared prompt, in the exact token layout the text forward receives (design §1.3/§7 V3):
//   token_ids[boi_token]     = <|image>   (255999)
//   token_ids[token_begin .. token_begin + soft_tokens) = <|image|> (258880), one per soft token
//   token_ids[token_end()]   = <image|>   (258882)
// The image's embeddings replace those soft-token ids as they are (not scaled); the tower input is `image`.
struct PromptImageSpan {
    std::size_t boi_token   = 0;
    std::size_t token_begin = 0; // first soft token
    std::size_t soft_tokens = 0;
    std::shared_ptr<const VisionImage> image;

    [[nodiscard]] std::size_t token_end() const noexcept { return token_begin + soft_tokens; }
};

// The prompt's media in prompt order; empty for a text-only prompt.
struct PromptMedia {
    std::vector<PromptImageSpan> images;

    [[nodiscard]] bool empty() const noexcept { return images.empty(); }
    [[nodiscard]] std::size_t soft_tokens() const noexcept {
        std::size_t total = 0;
        for (const PromptImageSpan& image : images) { total += image.soft_tokens; }
        return total;
    }
};

class PreparedPrompt {
public:
    PreparedPrompt() noexcept = default;
    PreparedPrompt(PreparedPrompt&&) noexcept = default;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept = default;
    PreparedPrompt(const PreparedPrompt&) = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const noexcept { return summary_; }
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept { return stats_; }
    [[nodiscard]] explicit operator bool() const noexcept { return !tokens_.empty(); }
    [[nodiscard]] const std::vector<TokenId>& tokens() const noexcept { return tokens_; }
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept { return tokens_; }
    // The prompt's images and their soft-token spans (empty for a text-only prompt). The images' rows replace the
    // <|image|> ids in place during the first prefill forward (V4).
    [[nodiscard]] const PromptMedia& media() const noexcept { return media_; }
    // Prefix-cache lookup keys over the tokens (docs/maintainer/hybrid-prefix-cache-spec.md §5.1): one
    // chained hash per full 64-token block, and one extra key per block (empty: a text-only prompt
    // carries none, so every block's extra is zero). Recomputed whenever the tokens change.
    [[nodiscard]] const std::vector<std::uint64_t>& block_hashes() const noexcept { return block_hashes_; }
    [[nodiscard]] const std::vector<std::uint64_t>& block_extras() const noexcept { return block_extras_; }
    // Prompt boundary facts for tap placement (§7.1): exact token positions.
    [[nodiscard]] const std::vector<runtime::prefix_cache::TapHint>& tap_hints() const noexcept { return tap_hints_; }
    [[nodiscard]] std::unique_ptr<NgramArchive::Request>
    bind_ngram(NgramArchive&, const NgramSessionHints& hints) {
        if (!hints.key.empty() || hints.reset || !hints.parent.empty() || hints.parent_generation) {
            throw std::invalid_argument("gemma4 P4 does not support ngram archives");
        }
        return {};
    }

private:
    PreparedPrompt(std::vector<TokenId> tokens, PromptSummary summary)
        : tokens_(std::move(tokens)), summary_(summary) { refresh_block_keys(); }

    void refresh_block_keys() {
        block_hashes_ = runtime::prefix_cache::block_lookup_hashes(tokens_, block_extras_);
    }

    // A declared tool's name ("" for none) and the tokens of "call:<name>", which follow
    // `<|tool_call>` when a tool choice forces the call.
    struct ToolOpener {
        std::string name;
        std::vector<TokenId> tokens;
    };

    std::vector<TokenId> tokens_;
    PromptMedia media_;
    std::vector<std::uint64_t> block_hashes_;
    std::vector<std::uint64_t> block_extras_;
    std::vector<runtime::prefix_cache::TapHint> tap_hints_;
    PromptSummary summary_{};
    PromptPreparationStats stats_{};
    std::vector<ToolOpener> tool_openers_;
    std::vector<std::string> tool_jsons_;
    std::string continuation_content_;
    TokenId tool_call_open_ = -1;
    TokenId channel_close_  = -1;
    // "call:" or "call:<name>" once a tool choice has forced the call into the prompt.
    std::optional<std::string> forced_call_;
    friend class Frontend;
    friend class Program;
};

} // namespace infernix::models::gemma4
