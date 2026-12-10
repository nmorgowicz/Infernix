#pragma once

#include "models/gemma4/frontend/output_session.h"
#include "models/gemma4/frontend/prompt.h"
#include "models/gemma4/frontend/text_resources.h"
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::gemma4 {

struct VisionFrontendOptions {
    // Vision is opt-in (design §0.2.3): a text-only start refuses image input exactly as before. The loader sets
    // this from --vision when the artifact carries the vision component.
    bool enabled = false;
    // The artifact's declared budget cap (70, 140, 280, 560 or 1120; default 280) and the profile's choice. An
    // image yields at most this many soft tokens; a request may not exceed it.
    std::uint32_t max_soft_tokens = kVisionDefaultSoftTokens;
    // The prefill chunk the server runs: a picture must lie whole in one chunk, so a budget whose span (soft tokens
    // plus boi/eoi) does not fit is refused at construction rather than silently downscaled (design §4.5).
    // 0 disables the check.
    std::uint32_t prefill_chunk = 0;
    // Prepared-image cache capacity; 0 disables retaining payloads (single-flight still applies).
    std::size_t media_cache_bytes = kDefaultMediaCacheBytes;
    // This build can execute image spans (the LM side, slice V4). A build without it refuses a media request by
    // name rather than running the prompt as if the images were absent.
    bool execution_ready = true;
};

struct FrontendOptions {
    std::uint32_t max_context = 2048;
    std::filesystem::path chat_template_path;
    std::size_t grammar_cache_bytes = 256ULL * 1024 * 1024;
    // End-of-thinking message committed when a request hits its thinking budget (or the reasoning-loop
    // guard concludes). Empty keeps the built-in message; a message that does not end with the
    // canonical close ("\n<channel|>") gets it appended at startup.
    std::string thinking_budget_message;
    VisionFrontendOptions vision;
};

class Frontend {
public:
    Frontend(const TextResources& resources, FrontendOptions options);
    Frontend(const Frontend&) noexcept = default;
    Frontend& operator=(const Frontend&) noexcept = default;
    Frontend(Frontend&&) noexcept = default;
    Frontend& operator=(Frontend&&) noexcept = default;
    ~Frontend();
    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
        const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
        const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
        bool allow_prefix_identity = true) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string detokenize(std::span<const TokenId> token_ids) const;
    [[nodiscard]] std::string detokenize_bytes(std::span<const TokenId> token_ids) const;
    [[nodiscard]] std::string render(const PromptInput& input) const;
    [[nodiscard]] ChatTokens tokenize_chat(PromptInput input) const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const noexcept;
    // The image sizing for callers that render images themselves (PDF pages): zero without vision, else the
    // soft-token cap as pixels at the 48-pixel token edge (design §4.5/§5).
    [[nodiscard]] VisionImageBudget vision_image_budget() const noexcept;
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt,
        const StopPolicy& caller_stop, const OutputOptions& output = {},
        const ThinkingControlOptions& thinking = {},
        const std::optional<OutputConstraint>& constraint = {},
        const ToolChoice& tool_choice = {}) const;
    void warm_constraints() const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    // The output positions a thinking budget needs past itself (PromptSummary::thinking_close_tokens): the budget
    // message, which ends with the close, and one model token after it.
    [[nodiscard]] std::uint32_t thinking_close_tokens() const noexcept;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;
    [[nodiscard]] ChatTemplateRoleSupport chat_template_role_support() const noexcept;
    // A required tool choice opens the call in the prompt (`<|tool_call>call:NAME`), so Engine::submit
    // applies it to the prepared prompt before the output session is built.
    static void apply_tool_choice(PreparedPrompt& prompt, const ToolChoice& tool_choice);
private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

} // namespace infernix::models::gemma4
