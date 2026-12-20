// Gemma 4 images through the language model on a real artifact with the `vision` component (design §1.3/§1.5/§6,
// slice V4). Explicit artifact (INFERNIX_GEMMA4_ARTIFACT); skips (77) without one. Phases (argv[1], default all):
//
//   score   an image prompt scored through the public Engine (BF16 or FP8 sliding ring, any chunk): logits of the answer
//           positions are finite, repeat bit-identically, and are written for the HF reference when
//           INFERNIX_VISION_OUT names a directory (ids.bin int32, logits.bin float32 [positions, vocab], meta.json).
//           With --text-only the same answer follows the same user text without the image (the quantization control).
//   prefix  the prefix cache never serves one image's state to a prompt with another image of the same placeholder ids,
//           and does serve it to the same image.
//   trace   (26B-A4B) the per-layer router ids/weights/logits, post-attention residual and layer output of every column of
//           the `score` prompt as float32 files under INFERNIX_VISION_OUT, for gemma4_vision_logit_reference.py --route-trace.
//   mtp     greedy generation on an image prompt with MTP (1 and 2 drafts) equals plain decode.
//   timings the vision-phase accounting: one/two images report a positive vision window inside the prefill
//           device wait and state it nested (vision_in_prefill), text-only reports exactly zero and no
//           nesting, a repeated request re-reports its own window, the same prompt's token accounting is
//           exact (span insertion, not a different-text comparison), the red/blue contrast changes the
//           greedy ids (the encoded rows reach the language model), and an offloaded tower reports its
//           window the same way.
//
// Options after the phase: --ring bf16|fp8, --chunk N, --budget N, --text-only, --max-new N.
#include "infernix/engine.h"

#include "vision_png.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace infernix;

namespace {

struct Options {
    std::string phase = "all";
    KvCacheStorage ring = KvCacheStorage::BFloat16;
    std::uint32_t chunk = 512;
    std::uint32_t budget = 280;
    bool text_only = false;
    std::string image_file = "03_bars_640x480.png";
    std::string answer = "The image shows several vertical bars of different colours.";
    std::string label; // names the output files; the image file's stem when empty
    std::uint32_t max_new = 24;
    std::uint32_t context = 4096;
    std::uint32_t chunk2 = 2048; // straddle: the second chunk size
    std::uint32_t begin = 350;   // diffstage: the image's first token
    bool bit_identical = false;  // straddle: require bit-identical logits across the two chunk sizes (the 26B)
};

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

std::vector<std::uint8_t> read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    require(in.good(), "cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

MessagePart text_part(std::string text) {
    MessagePart part;
    part.kind = MessagePartKind::Text;
    part.text = std::move(text);
    return part;
}

MessagePart image_part(std::vector<std::uint8_t> bytes) {
    MessagePart part;
    part.kind = MessagePartKind::Media;
    part.media.kind = MediaKind::Image;
    part.media.media_type = "image/png";
    part.media.bytes = std::move(bytes);
    return part;
}

PromptInput user_prompt(const std::vector<std::uint8_t>* image, const std::string& question) {
    PromptInput input;
    ChatMessage user;
    user.role = ChatRole::User;
    if (image != nullptr) { user.parts.push_back(image_part(*image)); }
    user.parts.push_back(text_part(question));
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = false;
    return input;
}

EngineOptions engine_options(const char* artifact, const Options& o, EnginePurpose purpose, bool cache) {
    EngineOptions out;
    out.artifact_path = artifact;
    out.purpose = purpose;
    out.max_context = o.context;
    out.kv_capacity = KvCapacityPolicy::explicit_capacity(o.context);
    out.prefill_chunk = o.chunk;
    out.context_cache.enabled = cache;
    if (cache) { out.context_cache.host_capacity_bytes = 1ULL << 30; }
    out.kv_cache = KvCacheStorage::Fp8E4M3Row256;
    out.gemma4_sliding_kv = o.ring;
    out.logits_dtype = LogitsDtype::BF16;
    out.enable_vision = true;
    out.vision_max_soft_tokens = o.budget;
    out.speculative.backend_auto = false;
    out.speculative.backend = SpeculativeBackend::None;
    return out;
}

void write_file(const fs::path& path, const void* data, std::size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

// ---- score ----------------------------------------------------------------------------------------------------------

void phase_score(const char* artifact, const fs::path& fixtures, const Options& o) {
    const std::vector<std::uint8_t> image = read_bytes(fixtures / "images" / o.image_file);
    const std::string question = "Describe this image in one sentence.";
    const std::string answer = o.answer;
    Engine scorer(engine_options(artifact, o, EnginePurpose::CausalScoring, false));
    const PromptInput lead = user_prompt(o.text_only ? nullptr : &image, question);
    PromptInput full = lead;
    ChatMessage assistant;
    assistant.role = ChatRole::Assistant;
    assistant.parts.push_back(text_part(answer));
    full.messages.push_back(std::move(assistant));
    const auto lead_prompt = scorer.prepare(lead);
    auto full_prompt = scorer.prepare(full);
    const std::span<const TokenId> lead_ids = lead_prompt.token_ids();
    const std::span<const TokenId> full_ids = full_prompt.token_ids();
    std::size_t common = 0;
    while (common < lead_ids.size() && common < full_ids.size() && lead_ids[common] == full_ids[common]) { ++common; }
    require(common > 0 && common < full_ids.size(), "the answer must extend the prompt");
    const std::uint32_t first_target = static_cast<std::uint32_t>(common);
    const std::size_t positions = std::min<std::size_t>(o.max_new, full_ids.size() - first_target);
    std::vector<std::uint32_t> wanted(positions);
    for (std::size_t i = 0; i < positions; ++i) { wanted[i] = static_cast<std::uint32_t>(i); }
    const std::vector<TokenId> ids(full_ids.begin(), full_ids.end());
    std::cout << "score: " << (o.text_only ? "text-only" : "image") << " prompt tokens " << lead_ids.size()
              << ", total " << ids.size() << ", first_target " << first_target << ", images "
              << full_prompt.media_items().size() << ", vision tokens "
              << full_prompt.preparation_stats().vision_tokens << '\n';
    ScoreOptions request;
    request.top_k = 1;
    request.logits_positions = wanted;
    // Score the prepared prompt twice through the same Engine (the images are re-encoded each time).
    const ScoreResult first = scorer.score_prompt(scorer.prepare(full), first_target, request);
    const ScoreResult second = scorer.score_prompt(scorer.prepare(full), first_target, request);
    require(first.logits.size() == positions * (first.logits.size() / positions) && !first.logits.empty(),
            "the logits rows are missing");
    for (const float value : first.logits) { require(std::isfinite(value), "a logit is not finite"); }
    require(first.logits == second.logits && first.logprobs == second.logprobs,
            "scoring the same image prompt twice is not bit-identical");
    std::size_t at_top = 0;
    for (std::size_t i = 0; i < positions; ++i) {
        at_top += first.top_ids[i] == ids[first_target + i] ? 1 : 0;
    }
    double nll = 0;
    for (const float value : first.logprobs) { nll -= value; }
    std::printf("METRIC score ring=%s chunk=%u mode=%s answer_tokens=%zu argmax_equals_answer=%zu mean_nll=%.4f\n",
                o.ring == KvCacheStorage::Fp8E4M3Row256 ? "fp8" : "bf16", o.chunk, o.text_only ? "text" : "image",
                positions, at_top, nll / static_cast<double>(first.logprobs.size()));
    if (const char* out_dir = std::getenv("INFERNIX_VISION_OUT"); out_dir != nullptr && *out_dir != '\0') {
        const fs::path dir = out_dir;
        fs::create_directories(dir);
        const std::string tag = std::string(o.text_only ? "text" : "image") + "_" +
                                (o.label.empty() ? fs::path(o.image_file).stem().string() : o.label) + "_" +
                                (o.ring == KvCacheStorage::Fp8E4M3Row256 ? "fp8" : "bf16") + "_c" +
                                std::to_string(o.chunk);
        write_file(dir / (tag + ".ids.bin"), ids.data(), ids.size() * sizeof(TokenId));
        write_file(dir / (tag + ".logits.bin"), first.logits.data(), first.logits.size() * sizeof(float));
        std::ofstream meta(dir / (tag + ".meta.json"));
        meta << "{\"image\":\"" << (fixtures / "images" / o.image_file).generic_string() << "\",\"first_target\":"
             << first_target << ",\"positions\":" << positions << ",\"tokens\":" << ids.size()
             << ",\"vocab\":" << first.logits.size() / positions << ",\"text_only\":" << (o.text_only ? "true" : "false")
             << ",\"vision_tokens\":" << full_prompt.preparation_stats().vision_tokens << "}\n";
    }
}

// ---- trace ----------------------------------------------------------------------------------------------------------

// The 26B router and residual trace of the same prompt `score` builds, for the HF reference
// (tools/eval/gemma4_vision_route_trace.py): with INFERNIX_VISION_OUT set, every layer's post-attention residual, router
// logits, top-8 ids and weights, and layer output at every column the (single) call processes, as float32
// <tag>.trace.<stage>.f32 laid out [layer][column][rows], plus <tag>.trace.json.
void phase_trace(const char* artifact, const fs::path& fixtures, const Options& o) {
    const char* out_dir = std::getenv("INFERNIX_VISION_OUT");
    require(out_dir != nullptr && *out_dir != '\0', "trace needs INFERNIX_VISION_OUT");
    const std::vector<std::uint8_t> image = read_bytes(fixtures / "images" / o.image_file);
    Engine scorer(engine_options(artifact, o, EnginePurpose::CausalScoring, false));
    const PromptInput lead = user_prompt(o.text_only ? nullptr : &image, "Describe this image in one sentence.");
    PromptInput full = lead;
    ChatMessage assistant;
    assistant.role = ChatRole::Assistant;
    assistant.parts.push_back(text_part(o.answer));
    full.messages.push_back(std::move(assistant));
    const auto lead_prompt = scorer.prepare(lead);
    const auto full_prompt = scorer.prepare(full);
    const std::span<const TokenId> lead_ids = lead_prompt.token_ids();
    const std::span<const TokenId> full_ids = full_prompt.token_ids();
    std::size_t common = 0;
    while (common < lead_ids.size() && common < full_ids.size() && lead_ids[common] == full_ids[common]) { ++common; }
    require(common > 0 && common < full_ids.size(), "the answer must extend the prompt");
    const auto first_target = static_cast<std::uint32_t>(common);
    const std::size_t columns = full_ids.size() - 1; // the call processes tokens[0, n-1)
    require(columns <= o.chunk, "trace needs the whole prompt in one prefill call (raise --chunk)");
    std::map<std::string, std::vector<float>> stages;
    std::uint32_t layers = 0;
    ScoreOptions request;
    request.stage_full_columns = true;
    request.stage_observer = [&](std::uint32_t layer, std::string_view stage, std::span<const float> values) {
        if (stage != "post_attention_residual" && stage != "router_logits" && stage != "router_ids" &&
            stage != "router_weights" && stage != "output") {
            return;
        }
        auto& sink = stages[std::string(stage)];
        sink.insert(sink.end(), values.begin(), values.end());
        layers = std::max(layers, layer + 1);
    };
    (void)scorer.score_prompt(scorer.prepare(full), first_target, request);
    const std::string tag = std::string(o.text_only ? "text" : "image") + "_" +
                            (o.label.empty() ? fs::path(o.image_file).stem().string() : o.label) + "_" +
                            (o.ring == KvCacheStorage::Fp8E4M3Row256 ? "fp8" : "bf16") + "_c" + std::to_string(o.chunk);
    const fs::path dir = out_dir;
    fs::create_directories(dir);
    std::ofstream meta(dir / (tag + ".trace.json"));
    meta << "{\"first_target\":" << first_target << ",\"columns\":" << columns << ",\"layers\":" << layers
         << ",\"text_only\":" << (o.text_only ? "true" : "false") << ",\"stages\":{";
    bool first_stage = true;
    for (const auto& [name, values] : stages) {
        require(values.size() % (static_cast<std::size_t>(layers) * columns) == 0, "stage " + name + " size");
        write_file(dir / (tag + ".trace." + name + ".f32"), values.data(), values.size() * sizeof(float));
        meta << (first_stage ? "" : ",") << '"' << name << "\":" << values.size() / (static_cast<std::size_t>(layers) * columns);
        first_stage = false;
    }
    meta << "}}\n";
    std::printf("trace %s: layers %u columns %zu first_target %u\n", tag.c_str(), layers, columns, first_target);
}

// ---- prefix ---------------------------------------------------------------------------------------------------------

GenerationResult generate(Engine& engine, PromptInput input, std::uint32_t tokens) {
    RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature = 0.0F;
    request.execution.sampling.top_k = 1;
    request.stop.include_model_defaults = true;
    return engine.generate(engine.prepare(std::move(input)), request);
}

void phase_prefix(const char* artifact, const Options& o) {
    // 96 x 96 pixels is 4 soft tokens; a larger solid image fills several 64-token blocks of span.
    const auto red = solid_png(480, 480, 200, 30, 30);
    const auto blue = solid_png(480, 480, 30, 30, 200);
    Engine engine(engine_options(artifact, o, EnginePurpose::Generation, true));
    const std::string question = "What colour is this image? Answer in one word.";
    const auto probe = engine.prepare(user_prompt(&red, question));
    const auto items = probe.media_items();
    require(items.size() == 1, "the probe prompt has one image");
    const std::uint32_t span_begin = items[0].first_token;
    const std::uint32_t span_end = span_begin + static_cast<std::uint32_t>(probe.preparation_stats().vision_tokens);
    std::cout << "prefix: image span [" << span_begin << ", " << span_end << "), prompt " << probe.token_ids().size()
              << " tokens\n";
    const GenerationResult cold = generate(engine, user_prompt(&red, question), 8);
    require(cold.reused_prompt_tokens == 0, "the first request reuses nothing");
    const GenerationResult same = generate(engine, user_prompt(&red, question), 8);
    std::printf("METRIC prefix same_image reused=%u cold=%u\n", same.reused_prompt_tokens, cold.reused_prompt_tokens);
    require(same.reused_prompt_tokens > span_end - 64, "the same image's cached state is reused through its span");
    require(same.generated_token_ids == cold.generated_token_ids, "a reused image prefix changed the greedy ids");
    const GenerationResult other = generate(engine, user_prompt(&blue, question), 8);
    std::printf("METRIC prefix other_image reused=%u span_begin=%u\n", other.reused_prompt_tokens, span_begin);
    require(other.reused_prompt_tokens <= span_begin,
            "a different image of the same placeholder ids reused cached state from inside or past its span");
    // The first generated answers may agree (both are one colour word) but the reused count is the proof; also run the
    // other image cold in a second Engine and compare ids.
    const GenerationResult again = generate(engine, user_prompt(&red, question), 8);
    require(again.generated_token_ids == cold.generated_token_ids, "the original image's answer changed after another image");
    // Two images against one: the state of positions before the second image depends on the first alone, so reuse
    // may reach up to where the two prompts' ids diverge and never past it.
    PromptInput two = user_prompt(&red, question);
    two.messages[0].parts.push_back(image_part(blue));
    const auto two_prompt = engine.prepare(two);
    std::size_t diverge = 0;
    while (diverge < probe.token_ids().size() && diverge < two_prompt.token_ids().size() &&
           probe.token_ids()[diverge] == two_prompt.token_ids()[diverge]) {
        ++diverge;
    }
    const GenerationResult both = generate(engine, std::move(two), 8);
    std::printf("METRIC prefix two_images reused=%u diverge=%zu\n", both.reused_prompt_tokens, diverge);
    require(both.reused_prompt_tokens <= diverge, "a two-image prompt reused state past where it differs from one image");
    std::cout << "PASS prefix\n";
}

// ---- mtp ------------------------------------------------------------------------------------------------------------

void phase_mtp(const char* artifact, const fs::path& fixtures, const Options& o) {
    const std::vector<std::uint8_t> image = read_bytes(fixtures / "images" / "03_bars_640x480.png");
    const std::string question = "Describe this image.";
    std::vector<TokenId> plain;
    {
        Engine engine(engine_options(artifact, o, EnginePurpose::Generation, false));
        const GenerationResult result = generate(engine, user_prompt(&image, question), o.max_new);
        plain = result.generated_token_ids;
        std::cout << "mtp: plain decode: " << result.content << '\n';
        require(!plain.empty(), "plain decode generated nothing");
    }
    for (const std::uint32_t drafts : {1U, 2U}) {
        EngineOptions config = engine_options(artifact, o, EnginePurpose::Generation, false);
        config.speculative.backend_auto = false;
        config.speculative.backend = SpeculativeBackend::Mtp;
        config.speculative.draft_tokens = drafts;
        Engine engine(config);
        const GenerationResult result = generate(engine, user_prompt(&image, question), o.max_new);
        std::printf("METRIC mtp drafts=%u equal=%d tokens=%zu\n", drafts, result.generated_token_ids == plain ? 1 : 0,
                    result.generated_token_ids.size());
        require(result.generated_token_ids == plain, "MTP with " + std::to_string(drafts) +
                                                          " draft(s) differs from plain decode on an image prompt");
    }
    std::cout << "PASS mtp\n";
}
// ---- edge cases (V8) ------------------------------------------------------------------------------------------------

// Deterministic, varied English-like filler (no repetition a model could collapse into), n words.
std::string filler_text(std::size_t words, std::uint32_t seed) {
    static const char* const lex[] = {"river", "stone", "market", "winter", "copper", "letter", "garden", "harbor",
                                      "engine", "valley", "bridge", "candle", "forest", "window", "silver", "meadow",
                                      "castle", "pocket", "island", "orchard", "ladder", "violin", "thunder", "ribbon"};
    std::string out;
    std::uint64_t s = 0x9E3779B97F4A7C15ULL ^ seed;
    for (std::size_t i = 0; i < words; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        out += lex[(s >> 33) % 24];
        out += (i % 11 == 10) ? ". " : " ";
    }
    return out;
}

PromptInput filler_prompt(std::size_t words, const std::vector<std::uint8_t>& image, const std::string& question,
                            bool with_image = true) {
    PromptInput input;
    ChatMessage user;
    user.role = ChatRole::User;
    user.parts.push_back(text_part(filler_text(words, 7)));
    if (with_image) { user.parts.push_back(image_part(image)); }
    user.parts.push_back(text_part(question));
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = false;
    return input;
}

// Words of filler that put the image's first token at `begin` (within a few tokens).
std::size_t words_for_begin(Engine& engine, const std::vector<std::uint8_t>& image, std::uint32_t begin) {
    std::size_t words = begin / 2; // undershoots (a word is at least one token): prepare refuses beyond max_context
    std::size_t last = 0;
    for (int round = 0; round < 12; ++round) {
        const auto probe = engine.prepare(filler_prompt(words, image, "q"));
        const auto items = probe.media_items();
        require(items.size() == 1, "filler probe has one image");
        const std::int64_t diff = static_cast<std::int64_t>(begin) - static_cast<std::int64_t>(items[0].first_token);
        if (diff == 0) { return words; }
        const double ratio = static_cast<double>(words) / static_cast<double>(items[0].first_token);
        words = static_cast<std::size_t>(static_cast<double>(words) + ratio * static_cast<double>(diff));
        if (round > 0 && words == last) { words += diff > 0 ? 1 : -1; }
        last = words;
    }
    return words;
}

// deep: an image after a long text; the answer is sensible and MTP == plain greedy.
void phase_deep(const char* artifact, const fs::path& fixtures, const Options& o) {
    const std::vector<std::uint8_t> image = read_bytes(fixtures / "images" / "03_bars_640x480.png");
    Options big = o;
    big.context = o.context > 4096 ? o.context : 65536;
    const std::string question = "Describe the image in one sentence.";
    std::vector<TokenId> plain;
    for (const std::uint32_t drafts : {0U, 2U}) {
        EngineOptions config = engine_options(artifact, big, EnginePurpose::Generation, false);
        if (drafts > 0) {
            config.speculative.backend = SpeculativeBackend::Mtp;
            config.speculative.draft_tokens = drafts;
        }
        Engine engine(config);
        const std::size_t words = words_for_begin(engine, image, 60000);
        PromptInput prompt = filler_prompt(words, image, question);
        const auto prepared = engine.prepare(prompt);
        std::cout << "deep: drafts " << drafts << " words " << words << " prompt tokens " << prepared.token_ids().size()
                  << " image first_token " << prepared.media_items()[0].first_token << '\n';
        const GenerationResult result = generate(engine, std::move(prompt), o.max_new);
        std::cout << "deep: output: " << result.content << '\n';
        require(!result.generated_token_ids.empty(), "deep generation produced nothing");
        if (drafts == 0) {
            plain = result.generated_token_ids;
            std::string lower = result.content;
            for (char& c : lower) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }
            const bool sensible = lower.find("bar") != std::string::npos || lower.find("colo") != std::string::npos ||
                                  lower.find("stripe") != std::string::npos || lower.find("chart") != std::string::npos ||
                                  lower.find("graph") != std::string::npos;
            std::printf("METRIC deep sensible=%d prompt_tokens=%zu\n", sensible ? 1 : 0, prepared.token_ids().size());
            require(sensible, "the answer after a long text does not describe the image");
        } else {
            std::printf("METRIC deep mtp_equal=%d\n", result.generated_token_ids == plain ? 1 : 0);
            require(result.generated_token_ids == plain, "MTP differs from plain decode after a long text");
        }
    }
    std::cout << "PASS deep\n";
}

// straddle: the image span placed across a prefill-chunk / sliding-ring boundary; the answer's argmax must agree for
// chunk 512 and 2048, and `--bit-identical` enforces exact logits on the default no-K-split route.
void phase_straddle(const char* artifact, const fs::path& fixtures, const Options& o) {
    const std::vector<std::uint8_t> image = read_bytes(fixtures / "images" / "03_bars_640x480.png");
    const std::string question = "Describe this image in one sentence.";
    const std::uint32_t begins[] = {350, 880, 1000, 1500, 1908, 1990};
    std::vector<std::vector<float>> logits[2];
    std::vector<std::vector<float>> logprobs[2];
    std::vector<std::vector<TokenId>> tops[2];
    const std::uint32_t chunks[2] = {o.chunk, o.chunk2};
    std::vector<std::size_t> words;
    for (int c = 0; c < 2; ++c) {
        Options co = o;
        co.chunk = chunks[c];
        Engine scorer(engine_options(artifact, co, EnginePurpose::CausalScoring, false));
        for (std::size_t k = 0; k < std::size(begins); ++k) {
            if (c == 0) { words.push_back(words_for_begin(scorer, image, begins[k])); }
            PromptInput lead = filler_prompt(words[k], image, question, !o.text_only);
            PromptInput full = lead;
            ChatMessage assistant;
            assistant.role = ChatRole::Assistant;
            assistant.parts.push_back(text_part(o.answer));
            full.messages.push_back(std::move(assistant));
            const std::size_t first_target = scorer.prepare(lead).token_ids().size();
            const auto prepared = scorer.prepare(full);
            const std::uint32_t span_begin = o.text_only ? 0 : prepared.media_items()[0].first_token;
            const std::uint32_t span_end = span_begin + static_cast<std::uint32_t>(prepared.preparation_stats().vision_tokens);
            std::vector<std::uint32_t> wanted(8);
            for (std::size_t i = 0; i < wanted.size(); ++i) { wanted[i] = static_cast<std::uint32_t>(i); }
            ScoreOptions request;
            request.top_k = 1;
            request.logits_positions = wanted;
            const ScoreResult result = scorer.score_prompt(scorer.prepare(full), static_cast<std::uint32_t>(first_target), request);
            for (const float value : result.logits) { require(std::isfinite(value), "a logit is not finite"); }
            std::printf("straddle chunk=%u span=[%u,%u) first_target=%zu nll_pos0_top=%d\n", chunks[c], span_begin, span_end,
                        first_target, static_cast<int>(result.top_ids[0]));
            if (const char* out_dir = std::getenv("INFERNIX_VISION_OUT"); out_dir != nullptr && *out_dir != '\0') {
                // The raw logits of every case, for byte comparison across builds (INFERNIX_VISION_OUT=<dir>).
                const fs::path dir = out_dir;
                fs::create_directories(dir);
                write_file(dir / (std::string("straddle_") + (o.text_only ? "text" : "image") + "_c" + std::to_string(chunks[c]) +
                                  "_b" + std::to_string(begins[k]) + ".logits.bin"),
                           result.logits.data(), result.logits.size() * sizeof(float));
            }
            logits[c].push_back(result.logits);
            logprobs[c].push_back(result.logprobs);
            tops[c].emplace_back(result.top_ids.begin(), result.top_ids.end());
        }
    }
    std::size_t mismatched = 0;
    std::size_t top_total = 0;
    std::size_t top_count = 0;
    for (std::size_t k = 0; k < std::size(begins); ++k) {
        const bool same = logits[0][k] == logits[1][k];
        double max_abs = 0;
        double sum_abs = 0;
        for (std::size_t i = 0; i < logits[0][k].size(); ++i) {
            const double d = std::fabs(logits[0][k][i] - logits[1][k][i]);
            max_abs = std::max(max_abs, d);
            sum_abs += d;
        }
        double max_lp = 0;
        for (std::size_t i = 0; i < logprobs[0][k].size(); ++i) {
            max_lp = std::max(max_lp, static_cast<double>(std::fabs(logprobs[0][k][i] - logprobs[1][k][i])));
        }
        std::size_t top_same = 0;
        for (std::size_t i = 0; i < tops[0][k].size(); ++i) { top_same += tops[0][k][i] == tops[1][k][i] ? 1 : 0; }
        std::printf("METRIC straddle begin=%u identical=%d max_abs_diff=%.6g mean_abs_diff=%.6g max_logprob_diff=%.6g top1_same=%zu/%zu\n",
                    begins[k], same ? 1 : 0, max_abs, sum_abs / static_cast<double>(logits[0][k].size()), max_lp, top_same,
                    tops[0][k].size());
        top_total += top_same;
        top_count += tops[0][k].size();
        mismatched += same ? 0 : 1;
    }
    // Prefill calls start and end on the 64-row tile grid around a span (image_spans.h) and the sliding kernel's rows
    // do not depend on their tile mates. On 26B the default FP8 dense route disables K splitting, making the logits
    // bit-identical whichever way the image is split; on the 31B, whose text path is not chunk-invariant, the answer's
    // top-1 must agree at (nearly) every position.
    std::printf("METRIC straddle bit_identical_cases=%zu/%zu top1_same=%zu/%zu\n", std::size(begins) - mismatched,
                std::size(begins), top_total, top_count);
    require(top_total * 10 >= top_count * 9, "the answer's argmax differs between chunk sizes for an image near a chunk boundary");
    if (o.bit_identical) { require(mismatched == 0, "the logits differ between chunk sizes for an image near a chunk boundary"); }
    std::cout << "PASS straddle\n";
}

// diffstage: where two chunk sizes first part ways. Scores the straddle prompt at `--begin` under both chunk sizes with the
// stage observer (the call holding the last input position hands over every column of every layer's stages) and prints,
// in emission order, the stages whose columns differ between the two runs over the positions both calls hold.
void phase_diffstage(const char* artifact, const fs::path& fixtures, const Options& o) {
    const std::vector<std::uint8_t> image = read_bytes(fixtures / "images" / "03_bars_640x480.png");
    const std::uint32_t chunks[2] = {o.chunk, o.chunk2};
    struct Stage { std::uint32_t layer; std::string name; std::vector<std::uint64_t> columns; };
    std::vector<Stage> stages[2];
    std::size_t last_input[2] = {0, 0};
    std::size_t words = 0;
    for (int c = 0; c < 2; ++c) {
        Options co = o;
        co.chunk = chunks[c];
        Engine scorer(engine_options(artifact, co, EnginePurpose::CausalScoring, false));
        if (c == 0) { words = words_for_begin(scorer, image, o.begin); }
        PromptInput lead = filler_prompt(words, image, "Describe this image in one sentence.", !o.text_only);
        PromptInput full = lead;
        ChatMessage assistant;
        assistant.role = ChatRole::Assistant;
        assistant.parts.push_back(text_part(o.answer));
        full.messages.push_back(std::move(assistant));
        const std::size_t first_target = scorer.prepare(lead).token_ids().size();
        const auto prepared = scorer.prepare(full);
        last_input[c] = prepared.token_ids().size() - 1;
        std::size_t columns = 0;
        std::vector<std::pair<std::uint32_t, std::pair<std::string, std::vector<float>>>> pending;
        const auto flush = [&](std::uint32_t layer, const std::string& name, const std::vector<float>& values) {
            const std::size_t rows = values.size() / columns;
            std::vector<std::uint64_t> hashes(columns, 1469598103934665603ULL);
            for (std::size_t col = 0; col < columns; ++col) {
                for (std::size_t r = 0; r < rows; ++r) {
                    std::uint32_t bits;
                    std::memcpy(&bits, &values[col * rows + r], sizeof(bits));
                    hashes[col] = (hashes[col] ^ bits) * 1099511628211ULL;
                }
            }
            stages[c].push_back({layer, name, std::move(hashes)});
        };
        ScoreOptions request;
        request.stage_full_columns = true;
        request.stage_observer = [&](std::uint32_t layer, std::string_view stage, std::span<const float> values) {
            const std::string name(stage);
            if (columns == 0) {
                if (name != "router_ids") {
                    pending.push_back({layer, {name, std::vector<float>(values.begin(), values.end())}});
                    return;
                }
                columns = values.size() / 8;
                for (auto& item : pending) { flush(item.first, item.second.first, item.second.second); }
                pending.clear();
            }
            flush(layer, name, std::vector<float>(values.begin(), values.end()));
        };
        (void)scorer.score_prompt(scorer.prepare(full), static_cast<std::uint32_t>(first_target), request);
        std::printf("diffstage chunk=%u prompt %zu tokens, last call holds %zu columns, %zu stage tensors\n", chunks[c],
                    prepared.token_ids().size(), columns, stages[c].size());
    }
    require(last_input[0] == last_input[1], "the prompts differ");
    require(stages[0].size() == stages[1].size(), "the stage lists differ");
    std::size_t shown = 0, differing = 0;
    for (std::size_t i = 0; i < stages[0].size(); ++i) {
        const Stage& a = stages[0][i];
        const Stage& b = stages[1][i];
        // Both calls end at the last input position (exclusive), so columns align from the end.
        const std::size_t common = std::min(a.columns.size(), b.columns.size());
        std::size_t bad = 0;
        std::size_t first_bad = 0;
        for (std::size_t k = 0; k < common; ++k) {
            const std::size_t ia = a.columns.size() - common + k;
            const std::size_t ib = b.columns.size() - common + k;
            if (a.columns[ia] != b.columns[ib]) {
                if (bad == 0) { first_bad = last_input[0] - common + k; }
                ++bad;
            }
        }
        if (bad == 0) { continue; }
        ++differing;
        if (shown++ < 60) {
            std::printf("diffstage layer %u %s: %zu of %zu common columns differ, first at position %zu\n", a.layer,
                        a.name.c_str(), bad, common, first_bad);
        }
    }
    std::printf("METRIC diffstage begin=%u differing_stage_tensors=%zu of %zu\n", o.begin, differing, stages[0].size());
    std::cout << "PASS diffstage\n";
}

// prefix2: two images in the prompt; same images reuse, a swapped or different image misses, every result equals a
// cold (cache-off) run.
void phase_prefix2(const char* artifact, const Options& o) {
    const auto red = solid_png(480, 480, 200, 30, 30);
    const auto blue = solid_png(480, 480, 30, 30, 200);
    const auto green = solid_png(480, 480, 30, 200, 30);
    const std::string question = "Reply in exactly this format: first=<colour of the first image>, second=<colour of the second image>.";
    const auto two = [&](const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
        PromptInput input = user_prompt(&a, question);
        input.messages[0].parts.insert(input.messages[0].parts.begin() + 1, image_part(b));
        return input;
    };
    // Cold references first, in an Engine with no prefix cache, released before the cached Engine is built (both do not
    // fit the device together). The same Engine prepares the probe that gives the spans.
    struct Case { const char* name; const std::vector<std::uint8_t>* a; const std::vector<std::uint8_t>* b; std::uint32_t max_reuse; std::uint32_t min_reuse; };
    std::uint32_t begin1 = 0;
    std::uint32_t begin2 = 0;
    std::uint32_t end2 = 0;
    std::vector<std::vector<TokenId>> refs;
    const std::vector<std::uint8_t>* const order[][2] = {{&red, &blue}, {&red, &blue}, {&red, &green},
                                                        {&blue, &red}, {&green, &blue}, {&red, &blue}};
    {
        Engine cold(engine_options(artifact, o, EnginePurpose::Generation, false));
        const auto probe = cold.prepare(two(red, blue));
        const auto items = probe.media_items();
        require(items.size() == 2, "the probe has two images");
        begin1 = items[0].first_token;
        begin2 = items[1].first_token;
        end2 = begin2 + static_cast<std::uint32_t>(probe.preparation_stats().vision_tokens / 2);
        std::printf("prefix2: spans begin %u and %u, prompt %zu tokens\n", begin1, begin2, probe.token_ids().size());
        for (const auto& pair : order) { refs.push_back(generate(cold, two(*pair[0], *pair[1]), 16).generated_token_ids); }
    }
    Engine cached(engine_options(artifact, o, EnginePurpose::Generation, true));
    const Case cases[] = {
        {"first", &red, &blue, 0, 0},
        {"same", &red, &blue, UINT32_MAX, end2 > 64 ? end2 - 64 : 0},
        {"second_changed", &red, &green, begin2, begin1},
        {"swapped", &blue, &red, begin1, 0},
        {"first_changed", &green, &blue, begin1, 0},
        {"same_again", &red, &blue, UINT32_MAX, 0}, // an older entry may or may not still be cached (state size)
    };
    std::size_t index = 0;
    for (const Case& c : cases) {
        const GenerationResult hit = generate(cached, two(*c.a, *c.b), 16);
        const GenerationResult ref{.generated_token_ids = refs[index++]};
        std::printf("METRIC prefix2 %s reused=%u equal_cold=%d\n", c.name, hit.reused_prompt_tokens,
                    hit.generated_token_ids == ref.generated_token_ids ? 1 : 0);
        if (hit.generated_token_ids != ref.generated_token_ids) {
            std::printf("prefix2 %s ids cached:", c.name);
            for (const TokenId id : hit.generated_token_ids) { std::printf(" %d", static_cast<int>(id)); }
            std::printf("\nprefix2 %s ids cold:  ", c.name);
            for (const TokenId id : ref.generated_token_ids) { std::printf(" %d", static_cast<int>(id)); }
            std::printf("\nprefix2 %s text cached: %s\n", c.name, hit.content.c_str());
        }
        require(hit.reused_prompt_tokens <= c.max_reuse, std::string(c.name) + ": reuse reached past a differing image");
        require(hit.reused_prompt_tokens >= c.min_reuse, std::string(c.name) + ": expected cache reuse is missing");
        require(hit.generated_token_ids == ref.generated_token_ids, std::string(c.name) + ": result differs from a cold run");
    }
    std::cout << "PASS prefix2\n";
}

// ---- timings --------------------------------------------------------------------------------------------------------
// The vision-phase accounting of GenerationTimings on real image prompts: the tower's GPU window is
// reported as vision_seconds (positive, one and two images), text-only prompts report exactly zero, a
// repeated request re-reports its own window (the tower re-encodes every request), and the window is a
// strict subset of the prefill call's device wait, stated as such by the request itself
// (vision_in_prefill): the encode runs inside prefill_timer's interval, so prefill keeps its existing
// whole-call meaning and consumers that total the phases must not add the window twice. The token
// accounting is exact against the frontend's real span layout (boi + soft_tokens x <|image|> + eoi at
// the media slot: the image prompt's ids are the text-only prompt's ids with that span inserted, prefix
// and suffix equal token for token), and the red/blue contrast changes the greedy ids (the encoded rows
// reach the language model, not just the timer). An offloaded tower (vision_offload on) reports its
// window the same way.
void phase_timings(const char* artifact, const Options& o) {
    const auto red   = solid_png(480, 480, 200, 30, 30);
    const auto blue  = solid_png(480, 480, 30, 30, 200);
    const std::string question = "What colour is this image? Answer in one word.";
    Engine engine(engine_options(artifact, o, EnginePurpose::Generation, false));
    // Exact token accounting on the same prompt: the image prompt's ids are the text-only prompt's ids
    // with the image's span (boi + soft_tokens x <|image|> + eoi, frontend.cpp's expansion) inserted at
    // its media slot -- the difference is computed, not compared across different texts (the 32,751 vs
    // 32,768 fallacy: two different prompt files are not a same-prompt comparison). media_items'
    // first_token is the span's first soft token, so boi sits at first_token - 1 and eoi at first_token
    // + soft (prompt.h's layout comment).
    const auto text_prompt = engine.prepare(user_prompt(nullptr, question));
    const auto image_prompt = engine.prepare(user_prompt(&red, question));
    const auto items = image_prompt.media_items();
    require(items.size() == 1, "timings: the image prompt has one image");
    const std::size_t soft = static_cast<std::size_t>(image_prompt.preparation_stats().vision_tokens);
    require(soft > 0, "timings: the image yields no soft tokens");
    require(image_prompt.token_ids().size() == text_prompt.token_ids().size() + soft + 2,
            "timings: the image prompt's token count is not the text prompt's plus the span");
    const std::span<const TokenId> text_ids = text_prompt.token_ids();
    const std::span<const TokenId> image_ids = image_prompt.token_ids();
    const std::size_t begin = items[0].first_token; // the first soft token; boi is at begin - 1
    require(begin >= 1 && begin + soft + 1 < image_ids.size(), "timings: the span is out of range");
    for (std::size_t i = 0; i < begin - 1; ++i) {
        require(image_ids[i] == text_ids[i], "timings: the prefix before the image span changed");
    }
    require(image_ids[begin - 1] != text_ids[begin - 1], "timings: the boi token is not the span's first");
    for (std::size_t i = begin; i < begin + soft; ++i) {
        require(image_ids[i] == image_ids[begin], "timings: the soft tokens are not one repeated id");
    }
    require(image_ids[begin + soft] != text_ids[begin + soft], "timings: the eoi token is not the span's last");
    for (std::size_t i = begin + soft + 1; i < image_ids.size(); ++i) {
        require(image_ids[i] == text_ids[i - soft - 2], "timings: the suffix after the image span changed");
    }
    std::printf("METRIC timings token_accounting text=%zu image=%zu soft=%zu delta=%zu\n",
                text_ids.size(), image_ids.size(), soft, image_ids.size() - text_ids.size());
    // One image: the window is positive and inside the prefill device wait.
    const GenerationResult one = generate(engine, user_prompt(&red, question), 4);
    require(!one.generated_token_ids.empty(), "timings: the image prompt generated nothing");
    require(one.timings.vision_seconds > 0.0, "timings: one image reports no vision seconds");
    require(one.timings.prefill_seconds >= one.timings.vision_seconds,
            "timings: the vision window is not inside the prefill call");
    require(one.timings.vision_in_prefill, "timings: the request does not state the vision nesting");
    std::printf("METRIC timings one_image vision_s=%.6f prefill_s=%.6f nested=%d\n",
                one.timings.vision_seconds, one.timings.prefill_seconds,
                one.timings.vision_in_prefill ? 1 : 0);
    // Two images: the window covers both encodes and stays inside the prefill device wait.
    PromptInput two = user_prompt(&red, question);
    two.messages[0].parts.insert(two.messages[0].parts.begin() + 1, image_part(blue));
    const GenerationResult pair = generate(engine, std::move(two), 4);
    require(pair.timings.vision_seconds > 0.0 && pair.timings.vision_in_prefill,
            "timings: the two-image window is not positive and nested");
    require(pair.timings.prefill_seconds >= pair.timings.vision_seconds,
            "timings: the two-image vision window is not inside the prefill call");
    // Both windows are positive; which is larger is GPU noise, not asserted (the two-image prompt also
    // prefills more, so its prefill window grows with it).
    std::printf("METRIC timings two_images vision_s=%.6f prefill_s=%.6f\n", pair.timings.vision_seconds,
                pair.timings.prefill_seconds);
    // Text only: exactly zero, the negative control.
    const GenerationResult text = generate(engine, user_prompt(nullptr, question), 4);
    require(text.timings.vision_seconds == 0.0 && !text.timings.vision_in_prefill,
            "timings: a text-only prompt reports vision seconds or a nesting");
    std::printf("METRIC timings text_only vision_s=%.6f nested=%d\n", text.timings.vision_seconds,
                text.timings.vision_in_prefill ? 1 : 0);
    // Repeated request: the same prompt re-encodes and re-reports its own window (no cache in this Engine).
    const GenerationResult again = generate(engine, user_prompt(&red, question), 4);
    require(again.timings.vision_seconds > 0.0 && again.timings.vision_in_prefill,
            "timings: a repeated image request reports no positive nested vision window");
    require(again.generated_token_ids == one.generated_token_ids,
            "timings: a repeated image request changed the greedy ids");
    std::printf("METRIC timings repeated vision_s=%.6f ids_equal=%d\n", again.timings.vision_seconds,
                again.generated_token_ids == one.generated_token_ids ? 1 : 0);
    // Red vs blue: the same prompt with a different image must produce a different greedy answer (the
    // encoded rows differ, so the model's next token differs) -- the tower's output really reaches the
    // language model, not just the timer.
    const GenerationResult other = generate(engine, user_prompt(&blue, question), 4);
    require(other.generated_token_ids != one.generated_token_ids,
            "timings: the red and blue images produced the same greedy ids");
    std::printf("METRIC timings contrast red_ids=%d blue_ids=%d\n",
                static_cast<int>(one.generated_token_ids.front()),
                static_cast<int>(other.generated_token_ids.front()));
    // An offloaded tower (vision_offload on) reports its window the same way: positive, inside the
    // prefill device wait, zero for text.
    EngineOptions offloaded_options = engine_options(artifact, o, EnginePurpose::Generation, false);
    // The offloaded tower streams its weights from pinned host RAM, so the device keeps only the encode
    // workspace; on a card that cannot also hold the full KV reservation the startup spills the runtime
    // into shared memory (--allow-shared-memory), the same placement the CLI uses for tight cards.
    offloaded_options.vision_offload      = VisionOffload::On;
    offloaded_options.allow_shared_memory = true;
    Engine offloaded(std::move(offloaded_options));
    const GenerationResult streamed = generate(offloaded, user_prompt(&red, question), 4);
    require(streamed.timings.vision_seconds > 0.0 && streamed.timings.vision_in_prefill,
            "timings: an offloaded tower reports no positive nested vision window");
    require(streamed.timings.prefill_seconds >= streamed.timings.vision_seconds,
            "timings: the offloaded vision window is not inside the prefill call");
    const GenerationResult streamed_text = generate(offloaded, user_prompt(nullptr, question), 4);
    require(streamed_text.timings.vision_seconds == 0.0 && !streamed_text.timings.vision_in_prefill,
            "timings: an offloaded tower reports vision seconds or a nesting for text");
    std::printf("METRIC timings offloaded vision_s=%.6f prefill_s=%.6f text_vision_s=%.6f\n",
                streamed.timings.vision_seconds, streamed.timings.prefill_seconds,
                streamed_text.timings.vision_seconds);
    std::cout << "PASS timings\n";
}
} // namespace

int main(int argc, char** argv) {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: INFERNIX_GEMMA4_ARTIFACT is not set\n";
        return 77;
    }
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&]() -> std::string {
            require(i + 1 < argc, arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--ring") { options.ring = next() == "fp8" ? KvCacheStorage::Fp8E4M3Row256 : KvCacheStorage::BFloat16; }
        else if (arg == "--chunk") { options.chunk = static_cast<std::uint32_t>(std::stoul(next())); }
        else if (arg == "--budget") { options.budget = static_cast<std::uint32_t>(std::stoul(next())); }
        else if (arg == "--max-new") { options.max_new = static_cast<std::uint32_t>(std::stoul(next())); }
        else if (arg == "--text-only") { options.text_only = true; }
        else if (arg == "--image") { options.image_file = next(); }
        else if (arg == "--answer") { options.answer = next(); }
        else if (arg == "--label") { options.label = next(); }
        else if (arg == "--begin") { options.begin = static_cast<std::uint32_t>(std::stoul(next())); }
        else if (arg == "--bit-identical") { options.bit_identical = true; }
        else if (arg == "--chunk2") { options.chunk2 = static_cast<std::uint32_t>(std::stoul(next())); }
        else if (arg == "--context") { options.context = static_cast<std::uint32_t>(std::stoul(next())); }
        else if (arg.rfind("--", 0) != 0) { options.phase = arg; }
        else { std::cerr << "unknown option " << arg << '\n'; return 2; }
    }
    try {
        const fs::path fixtures = INFERNIX_GEMMA4_VISION_FIXTURE_DIR;
        if (options.phase == "score" || options.phase == "all") { phase_score(artifact, fixtures, options); }
        if (options.phase == "trace") { phase_trace(artifact, fixtures, options); }
        if (options.phase == "prefix" || options.phase == "all") { phase_prefix(artifact, options); }
        if (options.phase == "prefix2" || options.phase == "all") { phase_prefix2(artifact, options); }
        if (options.phase == "straddle" || options.phase == "all") { phase_straddle(artifact, fixtures, options); }
        if (options.phase == "diffstage") { phase_diffstage(artifact, fixtures, options); }
        if (options.phase == "deep") { phase_deep(artifact, fixtures, options); }
        if (options.phase == "mtp" || options.phase == "all") { phase_mtp(artifact, fixtures, options); }
        if (options.phase == "timings") { phase_timings(artifact, options); }
        std::cout << "OK gemma4 vision prefill\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
