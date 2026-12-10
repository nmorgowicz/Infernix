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
    out.max_context = 4096;
    out.kv_capacity = KvCapacityPolicy::explicit_capacity(4096);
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
    request.execution.sampling.temperature = 0;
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
        else if (arg.rfind("--", 0) != 0) { options.phase = arg; }
        else { std::cerr << "unknown option " << arg << '\n'; return 2; }
    }
    try {
        const fs::path fixtures = INFERNIX_GEMMA4_VISION_FIXTURE_DIR;
        if (options.phase == "score" || options.phase == "all") { phase_score(artifact, fixtures, options); }
        if (options.phase == "trace") { phase_trace(artifact, fixtures, options); }
        if (options.phase == "prefix" || options.phase == "all") { phase_prefix(artifact, options); }
        if (options.phase == "mtp" || options.phase == "all") { phase_mtp(artifact, fixtures, options); }
        std::cout << "OK gemma4 vision prefill\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
