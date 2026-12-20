// Gemma 4 vision frontend against the real checkpoint vocabulary and chat template, CPU only.
//
//   INFERNIX_GEMMA4_HF  a Hugging Face Gemma 4 directory holding tokenizer.json, tokenizer_config.json,
//                       chat_template.jinja and generation_config.json; absent means skip (77).
//
// The image bytes come from the committed vision fixture. Covered: the `<|image|>` layout rule (one
// placeholder per image part, in part order), expansion to boi + n x <|image|> + eoi with the soft-token
// span it records for the text forward, prompt/count agreement, two images in one prompt, the budget and
// prefill-chunk refusals, vision-off refusal, the image budget exposed to the document route and the
// prepared-image cache hit.

#include "models/gemma4/frontend/frontend.h"
#include "models/gemma4/frontend/image.h"
#include "models/gemma4/frontend/tokenizer.h"
#include "vision_png.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace g4 = infernix::models::gemma4;
namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

int failures = 0;

void check(bool ok, const std::string& label) {
    if (ok) { return; }
    std::cerr << "FAIL " << label << '\n';
    ++failures;
}

std::string read_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot read " + path.string()); }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

std::vector<std::uint8_t> read_bytes(const fs::path& path) {
    const std::string text = read_file(path);
    return std::vector<std::uint8_t>(text.begin(), text.end());
}

struct Fixture {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template;
    std::string generation_config;
};

g4::Frontend make_frontend(const Fixture& fixture, std::uint32_t max_soft_tokens = 280,
                           std::uint32_t prefill_chunk = 0, bool vision = true) {
    g4::TextResources resources;
    resources.tokenizer_json = fixture.tokenizer_json;
    resources.tokenizer_config_json = fixture.tokenizer_config_json;
    resources.chat_template_jinja = fixture.chat_template;
    resources.generation_config_json = fixture.generation_config;
    g4::FrontendOptions options;
    options.max_context = 4096;
    options.vision.enabled = vision;
    options.vision.max_soft_tokens = max_soft_tokens;
    options.vision.prefill_chunk = prefill_chunk;
    return g4::Frontend(resources, options);
}

infernix::MessagePart text_part(std::string text) {
    infernix::MessagePart part;
    part.kind = infernix::MessagePartKind::Text;
    part.text = std::move(text);
    return part;
}

infernix::MessagePart image_part(std::vector<std::uint8_t> bytes) {
    infernix::MessagePart part;
    part.kind = infernix::MessagePartKind::Media;
    part.media.kind = infernix::MediaKind::Image;
    part.media.media_type = "image/png";
    part.media.bytes = std::move(bytes);
    return part;
}

infernix::PromptInput image_prompt(std::vector<std::uint8_t> bytes, std::size_t images = 1) {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(text_part("Describe this image.\n"));
    for (std::size_t index = 0; index < images; ++index) { message.parts.push_back(image_part(bytes)); }
    message.parts.push_back(text_part("\nAnswer briefly.\n"));
    input.messages.push_back(std::move(message));
    return input;
}

void expect_invalid_argument(const std::function<void()>& body, const std::string& needle,
                             const std::string& label) {
    try {
        body();
        check(false, label + " did not throw");
    } catch (const std::invalid_argument& error) {
        check(std::string(error.what()).find(needle) != std::string::npos,
              label + " message: " + error.what());
    }
}

infernix::ChatRole role_of(const std::string& name) {
    if (name == "system") { return infernix::ChatRole::System; }
    if (name == "developer") { return infernix::ChatRole::Developer; }
    if (name == "user") { return infernix::ChatRole::User; }
    if (name == "assistant") { return infernix::ChatRole::Assistant; }
    if (name == "tool") { return infernix::ChatRole::Tool; }
    throw std::runtime_error("unknown role " + name);
}

// The committed HF chat fixtures (tests/models/gemma4/fixtures/chat_fixtures20.json) as a PromptInput.
infernix::PromptInput fixture_prompt(const Json& item) {
    infernix::PromptInput input;
    for (const Json& source : item.at("messages")) {
        infernix::ChatMessage message;
        message.role = role_of(source.at("role").get<std::string>());
        infernix::MessagePart part;
        part.kind = infernix::MessagePartKind::Text;
        part.text = source.value("content", std::string());
        message.parts.push_back(std::move(part));
        message.reasoning_content = source.value("reasoning_content", std::string());
        message.tool_call_id = source.value("tool_call_id", std::string());
        for (const Json& entry : source.value("tool_calls", Json::array())) {
            message.tool_calls.push_back({entry.value("id", std::string()),
                                          entry.at("function").at("name").get<std::string>(),
                                          entry.at("function").at("arguments").dump()});
        }
        input.messages.push_back(std::move(message));
    }
    for (const Json& tool : item.value("tools", Json::array())) {
        input.options.tool_jsons.push_back(tool.dump());
    }
    input.options.enable_thinking = item.value("enable_thinking", false);
    if (item.value("continue_final", false)) {
        input.options.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant;
    }
    return input;
}

// Text-only prompts must keep the token sequence of the text-only (gemma4) frontend: a message without a media
// part still renders as a plain string through the chat template, so its ids are exactly the committed HF
// fixture ids (the same ones test_frontend_fixtures.cpp asserts against the text-only path). Stated the other
// way: enabling --vision adds no token and no rendering change when the prompt carries no media.
void text_only_prompt_bytes(const fs::path& fixtures, const g4::Frontend& frontend) {
    const Json chats = Json::parse(read_file(fixtures / "chat_fixtures20.json"));
    int mismatches = 0;
    for (const Json& item : chats) {
        const std::string name = item.at("name").get<std::string>();
        const auto want = item.at("ids").get<std::vector<infernix::TokenId>>();
        const auto prompt = frontend.prepare(fixture_prompt(item));
        if (prompt.tokens() != want) {
            if (++mismatches <= 5) { std::cerr << "FAIL text-only " << name << " ids differ\n"; }
        }
        check(!prompt.summary().has_media && prompt.media().empty(), "text-only " + name + " has no media");
    }
    check(mismatches == 0, "text-only prompts keep the committed token ids (" + std::to_string(chats.size()) +
                               " conversations)");
}

} // namespace

int main() {
    const char* source = std::getenv("INFERNIX_GEMMA4_HF");
    if (source == nullptr || *source == '\0') {
        std::cout << "SKIP: INFERNIX_GEMMA4_HF is not set\n";
        return 77;
    }
    try {
        const fs::path dir = source;
        Fixture fixture;
        fixture.tokenizer_json = read_file(dir / "tokenizer.json");
        fixture.tokenizer_config_json = read_file(dir / "tokenizer_config.json");
        fixture.chat_template = read_file(dir / "chat_template.jinja");
        fixture.generation_config = read_file(dir / "generation_config.json");
        const fs::path fixtures = INFERNIX_GEMMA4_VISION_FIXTURE_DIR;
        const std::vector<std::uint8_t> bytes = read_bytes(fixtures / "images" / "03_bars_640x480.png");

        g4::Frontend frontend = make_frontend(fixture);
        const std::vector<infernix::TokenId> boi_tokens = frontend.tokenize_text("<|image>");
        const std::vector<infernix::TokenId> image_tokens = frontend.tokenize_text("<|image|>");
        const std::vector<infernix::TokenId> eoi_tokens = frontend.tokenize_text("<image|>");
        check(boi_tokens.size() == 1 && image_tokens.size() == 1 && eoi_tokens.size() == 1,
              "vision control tokens are single tokens");

        const auto prompt = frontend.prepare(image_prompt(bytes));
        const std::span<const infernix::TokenId> ids = prompt.token_ids();
        check(prompt.summary().has_media, "summary reports media");
        check(prompt.summary().media.size() == 1, "one media geometry");
        check(prompt.summary().media[0].width == 640 && prompt.summary().media[0].height == 480,
              "media geometry is the source size");
        check(prompt.media().images.size() == 1, "one prompt image span");
        const g4::PromptImageSpan& span = prompt.media().images[0];
        check(span.soft_tokens > 0 && span.soft_tokens <= 280, "soft tokens within the budget");
        check(span.boi_token + 2 + span.soft_tokens <= ids.size(), "span lies inside the prompt");
        check(ids[span.boi_token] == boi_tokens[0], "boi token");
        check(ids[span.token_end()] == eoi_tokens[0], "eoi token");
        bool all_image_tokens = true;
        for (std::size_t index = span.token_begin; index < span.token_end(); ++index) {
            all_image_tokens &= ids[index] == image_tokens[0];
        }
        check(all_image_tokens, "the span is n x <|image|>");
        check(span.token_end() - span.token_begin == span.soft_tokens, "span length is the soft-token count");
        check(ids.size() == prompt.summary().prompt_tokens, "summary prompt_tokens matches the ids");
        check(prompt.preparation_stats().vision_tokens == span.soft_tokens, "stats vision tokens");
        check(prompt.preparation_stats().media_cache_misses == 1 &&
              prompt.preparation_stats().media_cache_hits == 0, "first image build is a miss");

        check(frontend.count_tokens(image_prompt(bytes)) == ids.size(), "count_tokens equals the prepared length");

        // The same image again is served from the media cache.
        const auto cached = frontend.prepare(image_prompt(bytes));
        check(cached.preparation_stats().media_cache_hits == 1, "second image is a cache hit");
        check(cached.media().images[0].image == prompt.media().images[0].image,
              "cache hit returns the same payload");
        check(frontend.media_cache_summary().hits == 1 && frontend.media_cache_summary().misses == 1,
              "media cache summary");

        // Two images: spans in prompt order, each its own soft-token run.
        const auto pair = frontend.prepare(image_prompt(bytes, 2));
        check(pair.media().images.size() == 2, "two image spans");
        if (pair.media().images.size() == 2) {
            const auto& first = pair.media().images[0];
            const auto& second = pair.media().images[1];
            check(first.token_end() < second.boi_token, "spans are ordered and disjoint");
            check(pair.token_ids()[first.token_end()] == eoi_tokens[0], "first eoi");
            check(pair.token_ids()[second.boi_token] == boi_tokens[0], "second boi");
            check(pair.preparation_stats().vision_tokens == first.soft_tokens + second.soft_tokens,
                  "two-image token count");
        }

        // Budget exposed to the page-image route (design §4.5): 48-pixel token edge, 280-token cap.
        const infernix::VisionImageBudget budget = frontend.vision_image_budget();
        check(budget.prompt_tokens == 4096 && budget.token_edge == 48 && budget.min_pixels == 48ULL * 48ULL &&
              budget.max_pixels == 280ULL * 48ULL * 48ULL, "vision_image_budget");

        // A literal placeholder with no media is a layout error.
        expect_invalid_argument([&] {
            infernix::PromptInput input;
            infernix::ChatMessage message;
            message.role = infernix::ChatRole::User;
            message.parts.push_back(text_part("What is <|image|> here?\n"));
            input.messages.push_back(std::move(message));
            (void)frontend.prepare(input);
        }, "more <|image|> placeholders", "placeholder without media");

        // Vision off keeps the text-only refusal.
        g4::Frontend text_only = make_frontend(fixture, 280, 0, false);
        check(text_only.vision_image_budget().prompt_tokens == 0, "text-only budget is zero");
        expect_invalid_argument([&] { (void)text_only.prepare(image_prompt(bytes)); },
                                "without --vision", "vision disabled");
        expect_invalid_argument([&] { (void)make_frontend(fixture, 300); },
                                "must be one of 70, 140, 280, 560 or 1120", "unsupported budget");
        expect_invalid_argument([&] { (void)make_frontend(fixture, 560, 512); },
                                "512-token prefill chunk", "budget larger than the prefill chunk");
        // 280 fits a 512-token chunk (the 24/16 GB tiers' allowed budget).
        g4::Frontend chunked = make_frontend(fixture, 280, 512);
        check(chunked.vision_image_budget().max_pixels == 280ULL * 48ULL * 48ULL, "280 fits chunk 512");

        // A request's vision_max_soft_tokens (design §4.5): a smaller budget is honoured, a larger one is clamped
        // to the profile cap, and a value outside the processor's set is refused.
        {
            infernix::PromptInput small = image_prompt(bytes);
            small.options.vision_max_soft_tokens = 70;
            const auto small_prompt = frontend.prepare(small);
            check(small_prompt.media().images[0].soft_tokens <= 70, "the request's 70-token budget applies");
            infernix::PromptInput large = image_prompt(bytes);
            large.options.vision_max_soft_tokens = 1120;
            const auto large_prompt = frontend.prepare(large);
            check(large_prompt.media().images[0].soft_tokens <= 280,
                  "a request budget above the profile cap is clamped");
            infernix::PromptInput bad = image_prompt(bytes);
            bad.options.vision_max_soft_tokens = 300;
            expect_invalid_argument([&] { (void)frontend.prepare(bad); },
                                    "vision_max_soft_tokens must be one of", "unsupported request budget");
        }
        infernix::PromptInput text_only_prompt;
        infernix::ChatMessage text_message;
        text_message.role = infernix::ChatRole::User;
        text_message.parts.push_back(text_part("Hello.\n"));
        text_only_prompt.messages.push_back(std::move(text_message));
        const auto text_prompt = frontend.prepare(text_only_prompt);
        check(!text_prompt.tokens().empty() && text_prompt.block_extras().empty(),
              "a text-only prompt carries no image prefix keys");

        // Prefix keys (design §6.7): the same image keys identically; two images with the same placeholder ids key
        // differently from the block that holds the first soft token on, and a shared text prefix before it still
        // keys alike.
        {
            const auto first_a = frontend.prepare(image_prompt(solid_png(96, 96, 200, 30, 30)));
            const auto first_b = frontend.prepare(image_prompt(solid_png(96, 96, 30, 30, 200)));
            const auto again_a = frontend.prepare(image_prompt(solid_png(96, 96, 200, 30, 30)));
            check(std::equal(first_a.token_ids().begin(), first_a.token_ids().end(), first_b.token_ids().begin(),
                             first_b.token_ids().end()),
                  "two images of one geometry have identical prompt ids");
            check(first_a.block_hashes() == again_a.block_hashes() && first_a.block_extras() == again_a.block_extras(),
                  "the same image keys identically");
            const std::size_t begin_block = first_a.media().images[0].token_begin / 64;
            const auto& ha = first_a.block_hashes();
            const auto& hb = first_b.block_hashes();
            check(ha.size() == hb.size() && ha.size() > begin_block, "keyed blocks cover the image");
            bool prefix_alike = true, image_differs = true;
            for (std::size_t block = 0; block < ha.size(); ++block) {
                if (block < begin_block) { prefix_alike &= ha[block] == hb[block]; }
                else { image_differs &= ha[block] != hb[block]; }
            }
            check(prefix_alike, "blocks before the image key alike");
            check(image_differs, "blocks from the image on key differently for different images");
            check(first_a.block_extras().size() == ha.size() && first_a.block_extras().back() != 0 &&
                      first_a.block_extras().back() != first_b.block_extras().back(),
                  "the extra key carries the image identity");
            const auto two = frontend.prepare(image_prompt(solid_png(96, 96, 200, 30, 30), 2));
            check(!two.block_extras().empty() && two.block_extras().back() != first_a.block_extras().back(),
                  "two images key differently from one");
        }

        // No media: the prompt bytes and ids are those of the text-only gemma4 frontend, unchanged by --vision.
        text_only_prompt_bytes(fixtures.parent_path(), frontend);
    } catch (const std::exception& error) {
        std::cerr << "FAIL exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "gemma4 vision frontend: ok\n";
    return 0;
}
