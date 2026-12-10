#include "models/gemma4/frontend/frontend.h"

#include "models/gemma4/frontend/image.h"
#include "models/gemma4/frontend/media_cache.h"
#include "models/gemma4/frontend/tool_grammar.h"
#include "text/grammar.h"
#include "text/jinja.h"
#include "text/json_input.h"
#include "text/unicode.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace infernix::models::gemma4 {
namespace {
using Json = nlohmann::ordered_json;
constexpr std::string_view kReasoningStart = "<|channel>thought\n";
// The chat template's generation suffix: a reply generated from here opens its own thought channel
// when it thinks (the embedded template has no pre-seeded opener for it to continue).
constexpr std::string_view kGenerationOpener = "<|turn>model\n";
constexpr std::string_view kCallPrefix = "call:";
constexpr std::string_view kTurnEnd = "<turn|>\n";
// A reply's thinking ends with a line break and the close token, as the chat template renders a reply's
// reasoning in history; a reply that reaches its thinking budget is closed the same way.
constexpr std::string_view kThoughtClose = "<channel|>";
constexpr std::string_view kCanonicalThoughtClose = "\n<channel|>";
// What the model reads when its thinking budget ends its thinking: part of the thinking, in the first
// person like it, then the close. `--thinking-budget-message` replaces the text before the close.
constexpr std::string_view kDefaultThinkingControl =
    "\n\nConsidering the limited thinking time, I have to give my answer now, based on my thinking so far.\n<channel|>";
static_assert(kDefaultThinkingControl.ends_with(kCanonicalThoughtClose));
// Gemma 4 serves the whole 64-candidate sampler range; Qwen stays 20.
constexpr std::int32_t kMaxTopK = 64;

void checkpoint(const PreparationControl& control) {
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled, "gemma4 prompt preparation cancelled");
    }
    if (control.deadline != std::chrono::steady_clock::time_point{} &&
        std::chrono::steady_clock::now() >= control.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout, "gemma4 prompt preparation expired");
    }
}

Json parse_object(std::string_view source, const char* name) {
    if (text::json_text_nesting(source) > text::kMaxJsonNesting) { throw text::JsonNestingError(); }
    Json value = Json::parse(source);
    if (!value.is_object()) { throw std::invalid_argument(std::string(name) + " must be an object"); }
    return value;
}

TokenId single_token(const Tokenizer& tokenizer, std::string_view spelling) {
    const auto tokens = tokenizer.encode(spelling);
    if (tokens.size() != 1 || tokenizer.token_bytes(tokens[0]) != spelling) {
        throw std::invalid_argument("gemma4 tokenizer is missing control token " + std::string(spelling));
    }
    return tokens[0];
}

// A history tool call's arguments as the template reads them: an object (empty arguments are
// none). A client's string that is not one fails the request as invalid input (HTTP 400
// invalid_prompt) rather than escaping as a parse or template error. The nesting is bounded before
// the parse, which and the template's walk recurse once per level.
Json history_arguments(const ToolCall& call) {
    if (call.arguments_json.empty()) { return Json::object(); }
    const std::string subject = "the arguments of history tool call '" + call.name + "'";
    if (text::json_text_nesting(call.arguments_json) > text::kMaxJsonNesting) {
        throw std::invalid_argument(subject + " nest arrays or objects deeper than " +
            std::to_string(text::kMaxJsonNesting) + " levels");
    }
    Json arguments;
    try { arguments = Json::parse(call.arguments_json); }
    catch (const Json::parse_error& error) {
        throw std::invalid_argument(subject + " are not valid JSON (byte " + std::to_string(error.byte) + ")");
    }
    if (!arguments.is_object()) { throw std::invalid_argument(subject + " are not a JSON object"); }
    return arguments;
}

Json history_tool_call(const ToolCall& call) {
    return Json{{"id", call.id}, {"type", "function"},
        {"function", {{"name", call.name}, {"arguments", history_arguments(call)}}}};
}

// A declared tool in the OpenAI shape the template reads: {"type":"function","function":{...}}.
Json tool_declaration(const std::string& source) {
    Json tool = parse_object(source, "tool");
    if (tool.contains("function")) { return tool; }
    return Json{{"type", "function"}, {"function", std::move(tool)}};
}

// The function name of each declared tool, in declaration order.
std::vector<std::string> tool_names(const std::vector<std::string>& tool_jsons) {
    std::vector<std::string> names;
    for (const auto& source : tool_jsons) {
        const Json tool = tool_declaration(source);
        const Json& function = tool.at("function");
        if (function.is_object() && function.contains("name") && function.at("name").is_string()) {
            names.push_back(function.at("name").get<std::string>());
        }
    }
    return names;
}

const char* role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System: return "system";
    case ChatRole::Developer: return "developer";
    case ChatRole::User: return "user";
    case ChatRole::Assistant: return "assistant";
    case ChatRole::Tool: return "tool";
    }
    throw std::invalid_argument("gemma4 chat role is unknown");
}

struct TemplateContext {
    Json context;
    std::vector<const OwnedMedia*> media;
};

TemplateContext template_context(const PromptInput& input, ChatTemplateRoleSupport support,
                                 bool vision_enabled) {
    const auto& options = input.options;
    if (!options.deferred_tool_jsons.empty() || options.open_tool_names ||
        options.declared_parameter_names) {
        throw std::invalid_argument(
            "gemma4 does not support deferred tools, open tool names or declared parameter names");
    }
    if (options.add_vision_id) { throw std::invalid_argument("gemma4 does not support add_vision_id"); }
    if (options.continuation == PromptContinuationMode::NextTurnHistory) {
        throw std::invalid_argument("gemma4 P4 does not support next-turn cache preparation");
    }
    if (input.messages.empty()) { throw std::invalid_argument("gemma4 prompt has no messages"); }
    if (options.continuation == PromptContinuationMode::ContinueFinalAssistant &&
        input.messages.back().role != ChatRole::Assistant) {
        throw std::invalid_argument("continuing a reply needs a final assistant message");
    }
    Json context = options.chat_template_kwargs_json.empty() ? Json::object()
        : parse_object(options.chat_template_kwargs_json, "chat_template_kwargs");
    for (const char* reserved : {"messages", "tools", "add_generation_prompt", "bos_token"}) {
        if (context.contains(reserved)) {
            throw std::invalid_argument(std::string("chat_template_kwargs cannot override ") + reserved);
        }
    }
    // Typed enable_thinking wins over kwargs; kwargs wins over reasoning_effort. An absent
    // setting stays absent, preserving the embedded/override template's own default.
    if (options.enable_thinking) { context["enable_thinking"] = *options.enable_thinking; }
    else if (options.reasoning_effort && !context.contains("enable_thinking")) {
        context["enable_thinking"] = *options.reasoning_effort != ReasoningEffort::None;
    }
    if (options.preserve_thinking) { context["preserve_thinking"] = *options.preserve_thinking; }
    Json messages = Json::array();
    std::vector<const OwnedMedia*> media;
    const ChatMessage* tool_parent = nullptr;
    for (std::size_t i = 0; i < input.messages.size(); ++i) {
        const auto& message = input.messages[i];
        if (message.role == ChatRole::Tool) {
            // Gemma's template renders results only while scanning the preceding assistant's
            // calls, and skips standalone tool messages. Refuse an orphan instead of losing it.
            if (message.tool_call_id.empty() || !tool_parent ||
                tool_parent->role != ChatRole::Assistant ||
                std::none_of(tool_parent->tool_calls.begin(), tool_parent->tool_calls.end(),
                    [&](const ToolCall& call) { return call.id == message.tool_call_id; })) {
                throw std::invalid_argument("gemma4 tool result '" + message.tool_call_id +
                    "' does not match a call in the preceding assistant turn");
            }
        } else { tool_parent = &message; }
        ChatRole role = message.role;
        if (role == ChatRole::Developer) {
            if (i == 0 && !support.leading_developer) {
                role = support.leading_system ? ChatRole::System : ChatRole::User;
            } else if (i != 0 && !support.late_developer) { role = ChatRole::User; }
        } else if (i != 0 && role == ChatRole::System && support.lowers_late_system()) {
            role = ChatRole::User;
        }
        const bool has_media = std::any_of(message.parts.begin(), message.parts.end(),
            [](const MessagePart& part) { return part.kind == MessagePartKind::Media; });
        Json content;
        std::vector<const OwnedMedia*> message_media;
        if (!has_media) {
            std::string text;
            for (const auto& part : message.parts) {
                if (part.kind != MessagePartKind::Text) {
                    throw std::invalid_argument("gemma4 does not support this message part");
                }
                text += part.text;
            }
            content = std::move(text);
        } else {
            // The template emits one `<|image|>` per image part, in part order (chat_template.jinja:338), so the
            // content must be a parts array and the parts keep their order. The text-only path above stays a string:
            // its rendering and tokenization are unchanged.
            if (!vision_enabled) {
                throw std::invalid_argument("gemma4 does not support image, video or audio input without --vision");
            }
            content = Json::array();
            for (const auto& part : message.parts) {
                if (part.kind == MessagePartKind::Text) {
                    content.push_back(Json{{"type", "text"}, {"text", part.text}});
                } else if (part.kind == MessagePartKind::Media) {
                    if (part.media.kind != MediaKind::Image) {
                        throw std::invalid_argument("gemma4 vision supports images; video is not supported");
                    }
                    message_media.push_back(&part.media);
                    content.push_back(Json{{"type", "image"}});
                } else {
                    throw std::invalid_argument("gemma4 does not support this message part");
                }
            }
        }
        Json item{{"role", role_name(role)}, {"content", std::move(content)}};
        if (!message.reasoning_content.empty()) { item["reasoning_content"] = message.reasoning_content; }
        if (!message.tool_calls.empty()) {
            Json calls = Json::array();
            for (const auto& call : message.tool_calls) { calls.push_back(history_tool_call(call)); }
            item["tool_calls"] = std::move(calls);
        }
        if (!message.tool_call_id.empty()) { item["tool_call_id"] = message.tool_call_id; }
        messages.push_back(std::move(item));
        media.insert(media.end(), message_media.begin(), message_media.end());
    }
    context["messages"] = std::move(messages);
    context["bos_token"] = "<bos>";
    context["add_generation_prompt"] = options.continuation == PromptContinuationMode::NewAssistantTurn;
    if (!options.tool_jsons.empty()) {
        Json tools = Json::array();
        for (const auto& source : options.tool_jsons) { tools.push_back(tool_declaration(source)); }
        context["tools"] = std::move(tools);
    }
    return {std::move(context), std::move(media)};
}

ChatTemplateRoleSupport probe_roles(const text::JinjaTemplate& chat) {
    const auto renders = [&](std::initializer_list<const char*> roles) {
        Json context{{"bos_token", "<bos>"}, {"add_generation_prompt", true}};
        context["messages"] = Json::array();
        for (const char* role : roles) {
            context["messages"].push_back(Json{{"role", role}, {"content", "probe"}});
        }
        try { (void)chat.render(context); return true; }
        catch (const std::exception&) { return false; }
    };
    ChatTemplateRoleSupport support;
    if (!renders({"user"})) { return support; }
    support.leading_system = renders({"system", "user"});
    support.late_system = renders({"user", "assistant", "system"});
    support.leading_developer = renders({"developer", "user"});
    support.late_developer = renders({"user", "assistant", "developer"});
    return support;
}

std::string template_source(const TextResources& resources, const FrontendOptions& options) {
    if (options.chat_template_path.empty()) { return std::string(resources.chat_template_jinja); }
    std::ifstream file(options.chat_template_path, std::ios::binary);
    if (!file) { throw std::invalid_argument("cannot open gemma4 chat template override"); }
    std::string source{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (file.bad()) { throw std::runtime_error("cannot read gemma4 chat template override"); }
    return source;
}

SamplingPreset sampling_preset(const Json& values, SamplingPreset preset) {
    for (const char* key : {"temperature", "top_p", "min_p", "presence_penalty", "frequency_penalty",
                            "repetition_penalty"}) {
        if (!values.contains(key)) { continue; }
        if (std::string_view(key) == "repetition_penalty") {
            const double value = values.at(key).get<double>();
            if (!values.at(key).is_number() || !std::isfinite(value) ||
                value < kMinRepetitionPenalty || value > kMaxRepetitionPenalty) {
                throw std::invalid_argument("gemma4 repetition_penalty must be in [0.01,100]");
            }
        }
        const auto value = values.at(key).get<float>();
        if (!std::isfinite(value)) { throw std::invalid_argument("gemma4 sampling value is not finite"); }
        if (std::string_view(key) == "temperature") { preset.temperature = value; }
        else if (std::string_view(key) == "top_p") { preset.top_p = value; }
        else if (std::string_view(key) == "min_p") { preset.min_p = value; }
        else if (std::string_view(key) == "presence_penalty") { preset.presence_penalty = value; }
        else if (std::string_view(key) == "repetition_penalty") { preset.repetition_penalty = value; }
        else { preset.frequency_penalty = value; }
    }
    if (values.contains("top_k")) {
        const auto value = values.at("top_k").get<std::int32_t>();
        if (value < 0) { throw std::invalid_argument("gemma4 sampling top_k is negative"); }
        // The checkpoint's profile is top 64, the model's whole candidate range.
        preset.top_k = std::min<std::int32_t>(value, kMaxTopK);
    }
    if (preset.temperature < 0 || preset.temperature > kMaxSamplingTemperature || preset.top_p <= 0 ||
        preset.top_p > 1 || preset.min_p < 0 || preset.min_p > 1 ||
        std::abs(preset.presence_penalty) > kMaxSamplingPenalty ||
        std::abs(preset.frequency_penalty) > kMaxSamplingPenalty ||
        preset.repetition_penalty < static_cast<float>(kMinRepetitionPenalty) ||
        preset.repetition_penalty > static_cast<float>(kMaxRepetitionPenalty)) {
        throw std::invalid_argument("gemma4 sampling preset is outside supported bounds");
    }
    return preset;
}

// The tokens a reached thinking budget (or the reasoning-loop guard's conclude) commits: the message, a line
// break and the thought-close token, tokenized once at startup. The span must read back as written and close the
// thought exactly once, at its end: a terminal token would end the reply, and any other control token (a
// channel or tool marker, a turn boundary) would reopen or leave the thinking some other way.
std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens(
    const Tokenizer& tokenizer, std::string_view message, TokenId close, const std::vector<TokenId>& terminals) {
    std::string suffix(kDefaultThinkingControl);
    std::string subject = "canonical thinking control suffix";
    if (!message.empty()) {
        subject = "thinking budget message";
        suffix = message;
        if (!suffix.ends_with(kCanonicalThoughtClose)) { suffix += kCanonicalThoughtClose; }
    }
    std::vector<TokenId> tokens = tokenizer.encode(suffix);
    if (tokens.empty() || tokens.back() != close || tokenizer.decode(tokens, false) != suffix) {
        throw std::invalid_argument("gemma4 tokenizer cannot present the " + subject);
    }
    for (const TokenId token : tokens) {
        if (std::find(terminals.begin(), terminals.end(), token) != terminals.end()) {
            throw std::invalid_argument(subject + " contains a default terminal token");
        }
    }
    for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
        if (tokens[i] == close) {
            throw std::invalid_argument(subject + " may contain " + std::string(kThoughtClose) +
                " only as its final close");
        }
        if (tokenizer.is_special(tokens[i])) {
            throw std::invalid_argument(subject + " contains a control token");
        }
    }
    return std::make_shared<const std::vector<TokenId>>(std::move(tokens));
}
} // namespace

struct Frontend::Impl {
    std::shared_ptr<const Tokenizer> tokenizer;
    text::JinjaTemplate chat;
    std::uint32_t max_context;
    StopPolicy stop;
    ModelSamplingDefaults sampling;
    ChatTemplateRoleSupport roles;
    TokenId channel_open;
    TokenId channel_close;
    TokenId tool_call_open;
    TokenId tool_call_close;
    TokenId turn_open;
    TokenId turn_close;
    std::shared_ptr<const std::vector<TokenId>> thinking_control;
    std::size_t grammar_cache_bytes;
    VisionFrontendOptions vision;
    TokenId boi_token   = -1;
    TokenId image_token = -1;
    TokenId eoi_token   = -1;
    std::shared_ptr<VisionMediaCache> media_cache;
    mutable std::once_flag grammar_once;
    mutable std::unique_ptr<text::GrammarCompiler> grammar_compiler;

    text::GrammarCompiler& grammars() const {
        std::call_once(grammar_once, [&] {
            std::vector<std::string> vocabulary(tokenizer->vocab_size());
            for (TokenId id = 0; id < tokenizer->vocab_size(); ++id) {
                // xgrammar classifies empty entries as unconditionally forbidden special IDs,
                // even for Token terminals. Keep real bytes for the model-owned framing tokens.
                if (!tokenizer->is_special(id) || id == channel_close || id == tool_call_open ||
                    id == tool_call_close || tokenizer->token_bytes(id) == "<|\"|>") {
                    vocabulary[id] = tokenizer->token_bytes(id);
                }
            }
            grammar_compiler = std::make_unique<text::GrammarCompiler>(
                std::move(vocabulary), stop.token_ids, grammar_cache_bytes);
        });
        return *grammar_compiler;
    }

    // The image budget this prompt runs at: its own vision_max_soft_tokens when set (validated here for callers
    // outside the serving layer), clamped to the profile's --vision-max-soft-tokens cap.
    std::uint32_t image_budget(const PromptOptions& options) const {
        if (!options.vision_max_soft_tokens) { return vision.max_soft_tokens; }
        const std::uint32_t requested = *options.vision_max_soft_tokens;
        if (!supported_soft_tokens(requested)) {
            throw RequestError(RequestErrorKind::InvalidMedia,
                               "vision_max_soft_tokens must be one of 70, 140, 280, 560 or 1120, not " +
                                   std::to_string(requested));
        }
        return std::min(requested, vision.max_soft_tokens);
    }

    void require_vision_execution() const {
        if (vision.enabled && !vision.execution_ready) {
            throw RequestError(RequestErrorKind::VisionNotImplemented,
                               "Gemma 4 image execution is not implemented in this build: the artifact's vision "
                               "tower and --vision are accepted, but the LM side that consumes image spans is not "
                               "present, so this request was refused rather than run without its images");
        }
    }

    Impl(const TextResources& resources, const FrontendOptions& options)
        : tokenizer(std::make_shared<const Tokenizer>(resources.tokenizer_json)),
          chat(template_source(resources, options), "gemma4-chat"), max_context(options.max_context),
          roles(probe_roles(chat)), channel_open(single_token(*tokenizer, "<|channel>")),
          channel_close(single_token(*tokenizer, "<channel|>")),
          tool_call_open(single_token(*tokenizer, "<|tool_call>")),
          tool_call_close(single_token(*tokenizer, "<tool_call|>")),
          turn_open(single_token(*tokenizer, "<|turn>")), turn_close(single_token(*tokenizer, "<turn|>")),
          grammar_cache_bytes(options.grammar_cache_bytes), vision(options.vision) {
        if (max_context == 0) { throw std::invalid_argument("gemma4 max_context must be positive"); }
        if (vision.enabled) {
            if (!supported_soft_tokens(vision.max_soft_tokens)) {
                throw std::invalid_argument(
                    "gemma4 vision soft-token budget must be one of 70, 140, 280, 560 or 1120, not " +
                    std::to_string(vision.max_soft_tokens));
            }
            // A picture must lie whole in one prefill chunk: its span is the soft tokens plus boi/eoi, and it is
            // refused here, at start, rather than silently downscaled later (design §4.5).
            if (vision.prefill_chunk != 0 &&
                static_cast<std::uint64_t>(vision.max_soft_tokens) + 2U > vision.prefill_chunk) {
                throw std::invalid_argument(
                    "gemma4 vision soft-token budget " + std::to_string(vision.max_soft_tokens) +
                    " (plus boi/eoi) does not fit the " + std::to_string(vision.prefill_chunk) +
                    "-token prefill chunk");
            }
            boi_token   = single_token(*tokenizer, "<|image>");
            image_token = single_token(*tokenizer, "<|image|>");
            eoi_token   = single_token(*tokenizer, "<image|>");
        }
        media_cache = std::make_shared<VisionMediaCache>(vision.enabled ? vision.media_cache_bytes : 0);
        const Json generation = resources.generation_config_json.empty() ? Json::object()
            : parse_object(resources.generation_config_json, "generation_config.json");
        Json eos;
        if (generation.contains("eos_token_id")) { eos = generation.at("eos_token_id"); }
        else if (!resources.tokenizer_config_json.empty()) {
            const Json config = parse_object(resources.tokenizer_config_json, "tokenizer_config.json");
            if (config.contains("eos_token")) {
                const auto& token = config.at("eos_token");
                const std::string spelling = token.is_string() ? token.get<std::string>()
                    : token.at("content").get<std::string>();
                eos = single_token(*tokenizer, spelling);
            }
        }
        if (eos.is_null()) { throw std::invalid_argument("gemma4 resources do not declare EOS"); }
        const auto add_eos = [&](const Json& value) {
            if (!value.is_number_integer()) { throw std::invalid_argument("gemma4 EOS must be an integer"); }
            const auto id = value.get<std::int64_t>();
            if (id < 0 || id >= tokenizer->vocab_size()) { throw std::invalid_argument("gemma4 EOS outside vocabulary"); }
            const auto token = static_cast<TokenId>(id);
            if (std::find(stop.token_ids.begin(), stop.token_ids.end(), token) == stop.token_ids.end()) {
                stop.token_ids.push_back(token);
            }
        };
        if (eos.is_array()) { for (const auto& id : eos) { add_eos(id); } }
        else { add_eos(eos); }
        if (stop.token_ids.empty()) { throw std::invalid_argument("gemma4 EOS array is empty"); }
        // Gemma 4's recommended sampling: temperature 1.0, top_p 0.95, top_k 64, in thinking and not.
        SamplingPreset preset{.temperature = 1.0F, .top_k = kMaxTopK, .top_p = 0.95F};
        preset = sampling_preset(generation, preset);
        sampling.thinking = sampling.non_thinking = preset;
        sampling.max_top_k = kMaxTopK;
        sampling.supports_repetition_penalty = true;
        if (!resources.sampling_json.empty()) {
            const Json presets = parse_object(resources.sampling_json, "sampling.json");
            sampling.thinking = sampling_preset(presets.at("thinking"), preset);
            sampling.non_thinking = sampling_preset(presets.at("non_thinking"), preset);
        }
        thinking_control = thinking_control_tokens(*tokenizer, options.thinking_budget_message, channel_close,
                                                   stop.token_ids);
    }

    void check_length(std::size_t size) const {
        if (size > max_context) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                "gemma4 prepared prompt has " + std::to_string(size) +
                " tokens, beyond Engine max_context " + std::to_string(max_context));
        }
    }

    std::string render(const PromptInput& input, const PreparationControl& control,
                       std::vector<const OwnedMedia*>* media = nullptr) const {
        checkpoint(control);
        TemplateContext built = template_context(input, roles, vision.enabled);
        if (media != nullptr) { *media = std::move(built.media); }
        std::string rendered = chat.render(built.context, {.checkpoint = [&] { checkpoint(control); }}).text;
        if (input.options.continuation == PromptContinuationMode::ContinueFinalAssistant &&
            rendered.ends_with(kTurnEnd)) { rendered.resize(rendered.size() - kTurnEnd.size()); }
        checkpoint(control);
        return rendered;
    }

    // The role of the turn whose `<|turn>` token is at `at`: the header text up to its newline.
    std::string turn_role(std::span<const TokenId> tokens, std::size_t at) const {
        std::string header;
        for (std::size_t i = at + 1; i < tokens.size() && header.size() <= 64; ++i) {
            header += tokenizer->token_bytes(tokens[i]);
            if (const auto newline = header.find('\n'); newline != std::string::npos) {
                header.resize(newline);
                return header;
            }
        }
        return header;
    }

    // Where a later prompt is expected to diverge or share (hybrid-prefix-cache-spec §7.1), read off
    // the rendered turns: every turn start is a message boundary; the open model turn at the end is
    // the generation opener; the end of a leading system/developer turn (which holds the tools'
    // declarations) is structural. The automatic last-message boundary is where the next turn of this
    // conversation diverges. Frontends that add system turns around the history (post-history
    // instructions after the last message, notes and lore entries a few messages back) re-render
    // them for every request, and each one shifts relative to the history: the next prompt shares
    // this one only up to the earliest of them. Only that turn is hinted (a snapshot there serves the
    // next turn; one at a later turn would lie past its divergence and cost a ring image of Host
    // memory for nothing): the first system turn among the last kRecentTurns turns before the last
    // conversational message, else the start of the run of system turns after it. Without such turns
    // the boundary is the last turn, and the generation opener is the end the next turn resumes at.
    std::vector<runtime::prefix_cache::TapHint> tap_hints(std::span<const TokenId> tokens) const {
        using runtime::prefix_cache::TapHint;
        using runtime::prefix_cache::TapHintKind;
        constexpr std::size_t kRecentTurns = 12;
        std::vector<std::uint32_t> starts;
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] == turn_open) { starts.push_back(static_cast<std::uint32_t>(i)); }
        }
        std::vector<TapHint> hints;
        if (starts.empty()) { return hints; }
        for (const std::uint32_t start : starts) {
            if (start != 0) { hints.push_back({start, TapHintKind::MessageBoundary}); }
        }
        const std::uint32_t last = starts.back();
        const bool open = std::find(tokens.begin() + last, tokens.end(), turn_close) == tokens.end();
        const bool opener = open && turn_role(tokens, last) == "model";

        const std::size_t turns = opener ? starts.size() - 1 : starts.size(); // complete turns
        std::vector<bool> system(turns);
        for (std::size_t i = 0; i < turns; ++i) {
            const std::string role = turn_role(tokens, starts[i]);
            system[i] = role == "system" || role == "developer";
        }
        std::size_t conversation = turns; // turns up to and including the last user, model or tool turn
        while (conversation > 0 && system[conversation - 1]) { --conversation; }
        const std::size_t first_conversation =
            static_cast<std::size_t>(std::find(system.begin(), system.end(), false) - system.begin());
        // The earliest re-rendered system turn: inside the history, else the trailing run's first.
        std::optional<std::size_t> moved;
        for (std::size_t i = std::max(first_conversation + 1, conversation > kRecentTurns ? conversation - kRecentTurns : 0);
             i < conversation; ++i) {
            if (system[i]) {
                moved = i;
                break;
            }
        }
        if (!moved && conversation != 0 && conversation < turns) { moved = conversation; }
        if (opener && last != 0 && !moved) { hints.push_back({last, TapHintKind::GenerationOpener}); }
        if (moved) {
            if (starts[*moved] != 0) { hints.push_back({starts[*moved], TapHintKind::Automatic}); }
        } else if (turns != 0 && starts[turns - 1] != 0) {
            hints.push_back({starts[turns - 1], TapHintKind::Automatic});
        }
        if (starts.size() >= 2) {
            const std::string role = turn_role(tokens, starts.front());
            if (role == "system" || role == "developer") { hints.push_back({starts[1], TapHintKind::Structural}); }
        }
        return hints;
    }
};

Frontend::Frontend(const TextResources& resources, FrontendOptions options)
    : impl_(std::make_shared<const Impl>(resources, options)) {}
Frontend::~Frontend() = default;

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids, bool) const {
    if (token_ids.empty()) { throw std::invalid_argument("gemma4 prompt is empty"); }
    impl_->check_length(token_ids.size());
    for (const TokenId token : token_ids) {
        if (token < 0 || token >= impl_->tokenizer->vocab_size()) {
            throw std::invalid_argument("gemma4 prompt token outside vocabulary");
        }
    }
    PromptSummary summary;
    summary.prompt_tokens = static_cast<std::uint32_t>(token_ids.size());
    auto prompt = PreparedPrompt(std::move(token_ids), summary);
    prompt.tap_hints_ = impl_->tap_hints(prompt.tokens_);
    return prompt;
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    std::vector<const OwnedMedia*> media;
    const std::string rendered = impl_->render(input, control, &media);
    auto tokens = impl_->tokenizer->encode(rendered, &control);
    checkpoint(control);

    std::vector<TokenId> ids;
    PromptMedia prompt_media;
    VisionMediaRequestStats cache_stats;
    const auto media_start = std::chrono::steady_clock::now();
    if (impl_->vision.enabled) {
        if (!media.empty()) { impl_->require_vision_execution(); }
        const std::uint32_t image_budget = impl_->image_budget(input.options);
        ids.reserve(tokens.size());
        std::size_t next_media = 0;
        for (const TokenId token : tokens) {
            if (token != impl_->image_token) {
                ids.push_back(token);
                continue;
            }
            // One `<|image|>` placeholder per media item, in prompt order (HF's processor splices each in turn;
            // processing_gemma4.py:169-171). A literal `<|image|>` with no media is a layout error.
            if (next_media >= media.size()) {
                throw std::invalid_argument("gemma4 prompt has more <|image|> placeholders than media items");
            }
            const OwnedMedia& source = *media[next_media++];
            if (source.kind != MediaKind::Image) {
                throw std::invalid_argument("gemma4 vision supports images; video is not supported");
            }
            checkpoint(control);
            std::shared_ptr<const VisionImage> image = impl_->media_cache->get_or_prepare(
                source.bytes, image_budget, [&] { checkpoint(control); }, cache_stats);
            PromptImageSpan span;
            span.boi_token   = ids.size();
            ids.push_back(impl_->boi_token);
            span.token_begin = ids.size();
            span.soft_tokens = image->plan.soft_tokens;
            ids.insert(ids.end(), span.soft_tokens, impl_->image_token);
            ids.push_back(impl_->eoi_token);
            span.image = std::move(image);
            prompt_media.images.push_back(std::move(span));
        }
        if (next_media != media.size()) {
            throw std::invalid_argument("gemma4 prompt has fewer <|image|> placeholders than media items");
        }
    } else {
        ids = std::move(tokens);
    }
    const double media_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - media_start).count();

    auto prompt = prepare_tokens(std::move(ids));
    prompt.media_ = std::move(prompt_media);
    prompt.summary_.has_media = !prompt.media_.images.empty();
    prompt.summary_.media.reserve(prompt.media_.images.size());
    for (const PromptImageSpan& span : prompt.media_.images) {
        const VisionImagePlan& plan = span.image->plan;
        prompt.summary_.media.push_back({plan.source_width, plan.source_height});
        prompt.stats_.raw_patches += static_cast<std::uint64_t>(plan.cols) * static_cast<std::uint64_t>(plan.rows);
        prompt.stats_.vision_tokens += span.soft_tokens;
        prompt.stats_.patch_bytes += span.image->patches.size() * sizeof(std::uint16_t);
    }
    prompt.stats_.media_items              = media.size();
    prompt.stats_.media_cache_hits         = cache_stats.hits;
    prompt.stats_.media_cache_misses       = cache_stats.misses;
    prompt.stats_.media_singleflight_waits = cache_stats.singleflight_waits;
    prompt.stats_.built_patch_bytes        = cache_stats.built_patch_bytes;
    prompt.stats_.reused_patch_bytes       = cache_stats.reused_patch_bytes;
    prompt.stats_.media_preprocess_seconds = media_seconds;
    for (const OwnedMedia* item : media) { prompt.stats_.media_bytes += item->bytes.size(); }
    prompt.summary_.starts_in_reasoning = rendered.ends_with(kReasoningStart);
    // A prompt that ends at the model-turn opener generates a reply the model itself may open inside
    // its thought channel (PromptSummary::opens_reasoning): the thinking controls apply to it even
    // though it does not start in reasoning. A prompt that continues a reply, or one whose template
    // pre-seeds (or suppresses) the channel, ends elsewhere and keeps the controls off.
    prompt.summary_.opens_reasoning = rendered.ends_with(kGenerationOpener);
    if (input.options.continuation == PromptContinuationMode::ContinueFinalAssistant) {
        for (const auto& part : input.messages.back().parts) { prompt.continuation_content_ += part.text; }
    }
    prompt.tool_jsons_ = input.options.tool_jsons;
    if (!input.options.tool_jsons.empty()) {
        prompt.tool_call_open_ = impl_->tool_call_open;
        prompt.channel_close_ = impl_->channel_close;
        prompt.tool_openers_.push_back({"", impl_->tokenizer->encode(kCallPrefix)});
        for (auto& name : tool_names(input.options.tool_jsons)) {
            auto opener = impl_->tokenizer->encode(std::string(kCallPrefix) + name);
            prompt.tool_openers_.push_back({std::move(name), std::move(opener)});
        }
    }
    return prompt;
}
std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    // The exact count without decoding pixels or patchifying: each `<|image|>` placeholder becomes
    // boi + n + eoi, so the count grows by n + 1 per image, and n follows from the decoded geometry alone.
    std::vector<const OwnedMedia*> media;
    const std::string rendered = impl_->render(input, control, &media);
    auto ids = impl_->tokenizer->encode(rendered, &control);
    checkpoint(control);
    std::size_t total = ids.size();
    if (impl_->vision.enabled) {
        if (!media.empty()) { impl_->require_vision_execution(); }
        const std::uint32_t image_budget = impl_->image_budget(input.options);
        const auto placeholders = static_cast<std::size_t>(
            std::count(ids.begin(), ids.end(), impl_->image_token));
        if (placeholders != media.size()) {
            throw std::invalid_argument("gemma4 prompt has " + std::to_string(placeholders) +
                " <|image|> placeholders but " + std::to_string(media.size()) + " media items");
        }
        for (const OwnedMedia* source : media) {
            if (source->kind != MediaKind::Image) {
                throw std::invalid_argument("gemma4 vision supports images; video is not supported");
            }
            checkpoint(control);
            const MediaGeometry geometry = vision_image_geometry(source->bytes);
            const VisionImagePlan plan =
                vision_image_plan(geometry.width, geometry.height, image_budget);
            // Total already holds the one placeholder token that the expansion replaces.
            total += static_cast<std::size_t>(plan.soft_tokens) + 1U;
        }
    }
    impl_->check_length(total);
    return static_cast<std::uint32_t>(total);
}
std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    return impl_->tokenizer->encode(text);
}
std::string Frontend::detokenize_bytes(std::span<const TokenId> token_ids) const {
    return impl_->tokenizer->decode(token_ids, false);
}
std::string Frontend::detokenize(std::span<const TokenId> token_ids) const {
    auto bytes = detokenize_bytes(token_ids);
    for (std::size_t at = 0; at < bytes.size();) {
        at += text::unicode_internal::utf8_codepoint_at(bytes, at, "gemma4 detokenize").length;
    }
    return bytes;
}
std::string Frontend::render(const PromptInput& input) const { return impl_->render(input, {}); }

ChatTokens Frontend::tokenize_chat(PromptInput input) const {
    ChatTokens result;
    // prepare() is the rendition the Engine runs, image expansion included; a text-only prompt's ids equal
    // tokenize_text(render(input)).
    const PreparedPrompt prompt = prepare(std::move(input));
    result.ids.assign(prompt.tokens().begin(), prompt.tokens().end());
    result.generated.assign(result.ids.size(), 0);
    // Gemma turns are <|turn>ROLE\nBODY<turn|>. Only a completed model turn's body and
    // closing token are generated; the appended next-assistant opener is prompt text.
    for (std::size_t i = 0; i < result.ids.size();) {
        if (result.ids[i++] != impl_->turn_open) { continue; }
        std::string header;
        std::size_t body = i;
        for (; body < result.ids.size(); ++body) {
            header += impl_->tokenizer->token_bytes(result.ids[body]);
            if (header.find('\n') != std::string::npos) { ++body; break; }
            if (header.size() > 64) { break; }
        }
        std::size_t end = body;
        while (end < result.ids.size() && result.ids[end] != impl_->turn_close &&
               result.ids[end] != impl_->turn_open) { ++end; }
        if (header == "model\n" && end < result.ids.size() && result.ids[end] == impl_->turn_close) {
            std::fill(result.generated.begin() + body, result.generated.begin() + end + 1, 1);
        }
        i = end;
    }
    return result;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller,
    const OutputOptions& output, const ThinkingControlOptions& thinking,
    const std::optional<OutputConstraint>& constraint, const ToolChoice& choice) const {
    if (!prompt) { throw std::invalid_argument("gemma4 output needs a prepared prompt"); }
    if (choice.mode == ToolChoiceMode::Required && !prompt.forced_call_) {
        throw std::invalid_argument("gemma4 required tool choice was not applied to the prompt");
    }
    if (output.tolerant_tool_calls) {
        throw std::invalid_argument("gemma4 does not support tolerant tool calls");
    }
    OutputSession::Setup setup;
    setup.stop_ids = caller.token_ids;
    if (caller.include_model_defaults) {
        for (const auto token : impl_->stop.token_ids) {
            if (std::find(setup.stop_ids.begin(), setup.stop_ids.end(), token) == setup.stop_ids.end()) {
                setup.stop_ids.push_back(token);
            }
        }
    }
    for (const auto token : setup.stop_ids) {
        if (token < 0 || token >= impl_->tokenizer->vocab_size()) {
            throw std::invalid_argument("gemma4 stop token outside vocabulary");
        }
    }
    setup.stop_strings = caller.strings;
    setup.publish_stop = caller.publish_stop_token;
    setup.starts_in_reasoning = prompt.summary().starts_in_reasoning;
    setup.model_opens_reasoning = prompt.summary().opens_reasoning;
    setup.thinking = thinking;
    setup.thinking_control = impl_->thinking_control;
    setup.output = output;
    setup.channel_open = impl_->channel_open;
    setup.channel_close = impl_->channel_close;
    setup.tool_call_open = impl_->tool_call_open;
    setup.tool_call_close = impl_->tool_call_close;
    setup.forced_call = prompt.forced_call_;
    if (choice.mode != ToolChoiceMode::None) {
        for (const auto& opener : prompt.tool_openers_) {
            if (!opener.name.empty()) { setup.callable_tools.push_back(opener.name); }
        }
        setup.allowed_names = choice.allowed_names;
    }
    std::vector<GrammarTool> tools;
    bool strict = false;
    if (choice.allowed_names) {
        for (const auto& name : *choice.allowed_names) {
            if (std::find(setup.callable_tools.begin(), setup.callable_tools.end(), name) ==
                setup.callable_tools.end()) {
                throw RequestError(RequestErrorKind::InvalidToolConstraint,
                    "Gemma tool choice names an undeclared tool: " + name);
            }
        }
    }
    if (choice.mode != ToolChoiceMode::None) {
        for (const auto& source : prompt.tool_jsons_) {
            const auto function = tool_declaration(source).at("function");
            const auto name = function.at("name").get<std::string>();
            if (choice.allowed_names && std::find(choice.allowed_names->begin(),
                choice.allowed_names->end(), name) == choice.allowed_names->end()) { continue; }
            if (name.empty() || name.size() > output.tool_name_max_length ||
                !std::all_of(name.begin(), name.end(), [](unsigned char c) {
                    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
                })) {
                throw RequestError(RequestErrorKind::InvalidToolConstraint, "invalid Gemma tool name");
            }
            if (std::any_of(tools.begin(), tools.end(),
                [&](const GrammarTool& tool) { return tool.name == name; })) {
                throw RequestError(RequestErrorKind::InvalidToolConstraint, "duplicate Gemma tool name: " + name);
            }
            const bool tool_strict = function.value("strict", false);
            strict |= tool_strict;
            tools.push_back({name, function.value("parameters", Json{{"type", "object"}}).dump(), tool_strict});
        }
    }
    const bool tool_constraint = !tools.empty() && (constraint || strict ||
        choice.constraints == ToolConstraintMode::Basic || choice.mode == ToolChoiceMode::Required ||
        choice.allowed_names || !choice.parallel);
    if (choice.mode == ToolChoiceMode::Required && tools.empty()) {
        throw RequestError(RequestErrorKind::InvalidToolConstraint, "required Gemma tool choice has no tools");
    }
    if (constraint || tool_constraint) {
        if (!caller.token_ids.empty() || !caller.strings.empty() || !caller.include_model_defaults ||
            caller.publish_stop_token || output.raw || output.preserve_special_tokens) {
            throw RequestError(tool_constraint ? RequestErrorKind::InvalidToolConstraint
                : text::constraint_error_kind(constraint->kind),
                "constraints require default EOS, text output and no custom stops");
        }
        const text::ReasoningFraming framing{
            .close_token = setup.starts_in_reasoning ? std::optional<TokenId>(impl_->channel_close) : std::nullopt,
            .separator = "", .withheld_token = impl_->tool_call_open};
        if (tool_constraint) {
            std::vector<TokenId> continuation;
            if (prompt.forced_call_) {
                continuation.push_back(impl_->tool_call_open);
                const auto prefix = impl_->tokenizer->encode(*prompt.forced_call_);
                continuation.insert(continuation.end(), prefix.begin(), prefix.end());
            } else if (!prompt.continuation_content_.empty()) {
                continuation = impl_->tokenizer->encode(prompt.continuation_content_);
            }
            setup.grammar = compile_tool_grammar(impl_->grammars(), tools, choice,
                impl_->tool_call_open, impl_->tool_call_close, framing, continuation, constraint);
        } else {
            setup.grammar = impl_->grammars().compile(*constraint, framing,
                prompt.continuation_content_, text::GrammarCompiler::Compile::Deferred);
        }
        setup.stream_tools = tool_constraint;
        setup.combined_json = tool_constraint && constraint && choice.mode != ToolChoiceMode::Required;
    }
    return OutputSession(impl_->tokenizer, std::move(setup));
}
// Required tool choice opens the call in the prompt: `<|tool_call>call:` (plus the name when one
// tool is allowed), closing an open thought first. The model continues inside the call.
void Frontend::apply_tool_choice(PreparedPrompt& prompt, const ToolChoice& choice) {
    if (choice.mode != ToolChoiceMode::Required || prompt.forced_call_) { return; }
    if (prompt.tool_openers_.empty()) {
        throw std::invalid_argument("gemma4 required tool choice needs declared tools");
    }
    std::string name;
    if (choice.allowed_names && choice.allowed_names->size() == 1) { name = choice.allowed_names->front(); }
    const auto opener = std::find_if(prompt.tool_openers_.begin(), prompt.tool_openers_.end(),
        [&](const PreparedPrompt::ToolOpener& item) { return item.name == name; });
    if (opener == prompt.tool_openers_.end()) {
        throw std::invalid_argument("gemma4 tool choice names an undeclared tool: " + name);
    }
    if (prompt.summary_.starts_in_reasoning) {
        prompt.tokens_.push_back(prompt.channel_close_);
        prompt.summary_.starts_in_reasoning = false;
    }
    prompt.tokens_.push_back(prompt.tool_call_open_);
    prompt.tokens_.insert(prompt.tokens_.end(), opener->tokens.begin(), opener->tokens.end());
    prompt.summary_.prompt_tokens = static_cast<std::uint32_t>(prompt.tokens_.size());
    prompt.refresh_block_keys();
    prompt.forced_call_ = std::string(kCallPrefix) + name;
}
void Frontend::warm_constraints() const { (void)impl_->grammars(); }
const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->stop; }
std::uint32_t Frontend::thinking_close_tokens() const noexcept {
    return static_cast<std::uint32_t>(impl_->thinking_control->size() + 1U);
}
const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept { return impl_->sampling; }
ChatTemplateRoleSupport Frontend::chat_template_role_support() const noexcept { return impl_->roles; }
MediaCacheSummary Frontend::media_cache_summary() const noexcept { return impl_->media_cache->summary(); }
VisionImageBudget Frontend::vision_image_budget() const noexcept {
    if (!impl_->vision.enabled) { return {}; }
    const auto edge = static_cast<std::uint64_t>(kVisionTokenEdge);
    return {.prompt_tokens = impl_->max_context,
            .token_edge    = kVisionTokenEdge,
            .min_pixels    = edge * edge,
            .max_pixels    = static_cast<std::uint64_t>(impl_->vision.max_soft_tokens) * edge * edge};
}

} // namespace infernix::models::gemma4
