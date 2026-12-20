// Gemma 26B adaptive MTP drafting on a real artifact: whole-Engine sampled generations of one fixed history under
// plain decoding, two independent plain seed sets (the null control), explicit fixed d2, the adaptive default (MTP
// with no depth or floor, resolved by the Engine) and the explicit adaptive pair. Writes every trial's tokens as JSON
// for tests' analysis (analyze_law.py: the sampled output law must equal plain decoding's at every position after
// the first, which prefill alone samples) and checks in-process what needs no statistics: the first token is the same
// for every arm and seed (one prefill law), and a seeded adaptive trial repeats exactly. No downloads; an absent
// artifact or history skips (77).
//
// INFERNIX_GEMMA4_ARTIFACT   the 26B-A4B artifact (with its MTP assistant)
// INFERNIX_LAW_TEXT          UTF-8 file: the history (raw text, no chat template)
// INFERNIX_LAW_OUT           output JSON path (never overwritten)
// INFERNIX_LAW_TRIALS        trials per arm (default 2000)
// INFERNIX_LAW_TOKENS        generated tokens per trial (default 8)
#include "prefix_real_support.h"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace {
using namespace prefix_real;

struct Arm {
    const char* name;
    infernix::SpeculativeBackend backend;
    std::uint32_t draft_tokens;
    std::optional<float> floor;
    std::uint64_t seed_base;
};

struct Trial { Tokens tokens; std::vector<std::uint64_t> by_length; };

std::vector<Trial> run_arm(const Arm& arm, const char* artifact, const Tokens& prompt, std::uint32_t trials,
                           std::uint32_t outputs, std::uint32_t max_context, bool repeat_check) {
    auto options = engine_options(artifact, 512, 0, max_context);
    options.kv_cache = infernix::KvCacheStorage::Fp8E4M3Row256;
    options.gemma4_qk = infernix::ops::Gemma4QkMode::Fp8;
    options.gemma4_sliding_kv = infernix::KvCacheStorage::BFloat16;
    options.fast_path_exclusions.clear();
    options.speculative.backend = arm.backend;
    options.speculative.draft_tokens = arm.draft_tokens;
    options.speculative.draft_min_p = arm.floor;
    auto engine = start_engine(options);
    const auto& resolved = engine.options().speculative;
    if (std::string(arm.name) == "adaptive-default") {
        require(resolved.draft_tokens == 6 && resolved.draft_min_p == 0.9F,
                "the Engine did not resolve the omitted depth and floor to the adaptive default");
    }
    const auto one = [&](std::uint64_t seed) {
        auto request = greedy(outputs, false);
        request.execution.sampling.temperature = 1.0F;
        request.execution.sampling.top_k = 64;
        request.execution.sampling.top_p = 0.95F;
        request.execution.sampling.min_p = 0.0F;
        request.execution.sampling.seed = seed;
        request.stop.include_model_defaults = false;
        auto result = engine.generate(engine.prepare_tokens(prompt), request);
        require(result.generated_token_ids.size() == outputs, "a trial ended before its token count");
        Trial trial{result.generated_token_ids, result.speculative.rounds_by_draft_length};
        return trial;
    };
    std::vector<Trial> out;
    out.reserve(trials);
    for (std::uint32_t i = 0; i < trials; ++i) { out.push_back(one(arm.seed_base + i)); }
    if (repeat_check) {
        for (std::uint32_t i = 0; i < 64 && i < trials; ++i) {
            require(one(arm.seed_base + i).tokens == out[i].tokens, "a seeded trial did not repeat exactly");
        }
    }
    return out;
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_ARTIFACT");
    const char* text_path = std::getenv("INFERNIX_LAW_TEXT");
    const char* out_path = std::getenv("INFERNIX_LAW_OUT");
    if (artifact == nullptr || *artifact == '\0' || text_path == nullptr || *text_path == '\0' ||
        out_path == nullptr || *out_path == '\0') {
        std::puts("skip: INFERNIX_GEMMA4_ARTIFACT, INFERNIX_LAW_TEXT and INFERNIX_LAW_OUT are required");
        return 77;
    }
    try {
        require(!std::filesystem::exists(out_path), "the output file exists; choose a fresh path");
        const auto number = [](const char* name, std::uint32_t fallback) {
            const char* value = std::getenv(name);
            return value != nullptr && *value != '\0' ? static_cast<std::uint32_t>(std::stoul(value)) : fallback;
        };
        const auto trials = number("INFERNIX_LAW_TRIALS", 2000);
        const auto outputs = number("INFERNIX_LAW_TOKENS", 8);
        std::ifstream in(text_path, std::ios::binary);
        std::ostringstream buffer;
        buffer << in.rdbuf();
        Tokens prompt;
        {
            // The tokenizer is the artifact's; one throwaway Engine tokenizes the history, then frees the GPU.
            auto options = engine_options(artifact, 512, 0, 2048);
            auto engine = start_engine(options);
            prompt = engine.tokenize_text(buffer.str());
        }
        require(prompt.size() >= 64 && prompt.size() <= 1800, "the history must be 64..1800 tokens");
        const std::uint32_t max_context = static_cast<std::uint32_t>(prompt.size()) + outputs + 64;
        const std::array<Arm, 5> arms{{
            {"plain", infernix::SpeculativeBackend::None, 0, std::nullopt, 1000000},
            {"plain-b", infernix::SpeculativeBackend::None, 0, std::nullopt, 2000000},
            {"d2", infernix::SpeculativeBackend::Mtp, 2, std::nullopt, 1000000},
            {"adaptive-default", infernix::SpeculativeBackend::Mtp, 0, std::nullopt, 1000000},
            {"adaptive-explicit", infernix::SpeculativeBackend::Mtp, 6, 0.9F, 1000000},
        }};
        std::ofstream json(out_path, std::ios::binary);
        json << "{\"prompt_tokens\":" << prompt.size() << ",\"outputs\":" << outputs << ",\"arms\":{";
        std::vector<std::vector<Trial>> all;
        for (std::size_t a = 0; a < arms.size(); ++a) {
            std::printf("arm %s: %u trials\n", arms[a].name, trials);
            std::fflush(stdout);
            all.push_back(run_arm(arms[a], artifact, prompt, trials, outputs, max_context,
                                  std::string(arms[a].name).starts_with("adaptive")));
            json << (a ? "," : "") << "\"" << arms[a].name << "\":{\"seed_base\":" << arms[a].seed_base << ",\"tokens\":[";
            for (std::size_t i = 0; i < all[a].size(); ++i) {
                json << (i ? "," : "") << "[";
                for (std::size_t j = 0; j < all[a][i].tokens.size(); ++j) {
                    json << (j ? "," : "") << all[a][i].tokens[j];
                }
                json << "]";
            }
            std::vector<std::uint64_t> lengths;
            for (const auto& trial : all[a]) {
                if (lengths.size() < trial.by_length.size()) { lengths.resize(trial.by_length.size(), 0); }
                for (std::size_t k = 0; k < trial.by_length.size(); ++k) { lengths[k] += trial.by_length[k]; }
            }
            json << "],\"rounds_by_draft_length\":[";
            for (std::size_t k = 0; k < lengths.size(); ++k) { json << (k ? "," : "") << lengths[k]; }
            json << "]}";
        }
        json << "}}\n";
        // One prefill law: the first token comes from prefill for every arm, so seeds 1000000+i give the same first token
        // under plain, d2 and both adaptive spellings.
        for (const std::size_t arm : {std::size_t{2}, std::size_t{3}, std::size_t{4}}) {
            for (std::uint32_t i = 0; i < trials; ++i) {
                require(all[arm][i].tokens.front() == all[0][i].tokens.front(),
                        "an arm's first (prefill-sampled) token differs from plain decoding's for the same seed");
            }
        }
        require(all[3].size() == all[4].size(), "the adaptive default and the explicit pair ran different trials");
        for (std::uint32_t i = 0; i < trials; ++i) {
            require(all[3][i].tokens == all[4][i].tokens,
                    "the adaptive default and the explicit adaptive pair generated different tokens for one seed");
        }
        std::puts("adaptive MTP law checks passed (analysis of the JSON follows)");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    return 0;
}
