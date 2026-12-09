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
