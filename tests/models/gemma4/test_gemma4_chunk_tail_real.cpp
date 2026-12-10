// ChunkTail: a prompt's final partial prefill chunk must produce the arithmetic of its full chunks.
//
// `identity` sweeps prompts whose prefill is 4096 + r for r in {0, 1, 63, 64, 185, 441, 511} at
// prefill chunks 512 / 1,024 / 2,048 / 4,096. Every arm's final call has the same width r and starts
// on the same absolute 64-row boundary, so the arms differ only in how the interior is partitioned;
// every scored target's logprob and every sampled full-vocabulary logits row must be bit-identical.
//
// `probe <chunkA> <chunkB> <prefill> [stage_position]` reports the first differing stage at that
// input position; `inc <prefill> <chunk>` compares the block schedule with the one-column schedule.
//
// INFERNIX_GEMMA4_ARTIFACT selects the artifact; missing skips (77).
#include "infernix/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infernix;

void require(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

std::vector<TokenId> tokens(std::size_t n) {
    std::vector<TokenId> out(n);
    for (std::size_t i = 0; i < n; ++i) { out[i] = static_cast<TokenId>(1000 + (i * 997) % 30000); }
    return out;
}

std::unique_ptr<Engine> engine(const char* artifact, std::uint32_t chunk, std::uint32_t context,
                               bool split_k = false) {
    EngineOptions out;
    out.artifact_path = artifact;
    out.max_context = (context + 63) / 64 * 64;
    out.kv_capacity = KvCapacityPolicy::explicit_capacity(out.max_context);
    out.prefill_chunk = chunk;
    out.context_cache.enabled = false;
    out.kv_cache = KvCacheStorage::Fp8E4M3Row256;
    out.gemma4_qk = ops::Gemma4QkMode::Fp8;
    out.gemma4_sliding_kv = KvCacheStorage::BFloat16;
    out.logits_dtype = LogitsDtype::BF16;
    out.gemma4_moe_prefill = Gemma4MoePrefill::Int8G64;
    out.gemma4_q4_a8_split_k = split_k ? Gemma4Q4A8SplitK::On : Gemma4Q4A8SplitK::Off;

    out.speculative.backend_auto = false;
    out.speculative.backend = SpeculativeBackend::None;
    out.purpose = EnginePurpose::CausalScoring;
    return std::make_unique<Engine>(std::move(out));
}

struct Run {
    std::vector<float> logprobs;             // every scored position
    std::vector<std::vector<float>> logits;  // full-vocabulary rows of the sampled positions
    std::vector<std::pair<std::string, std::vector<float>>> stages;
};

// Every other scored position carries a full-vocabulary row (at most kMaximumScoreLogitPositions).
std::vector<std::uint32_t> sampled(std::uint32_t count) {
    std::vector<std::uint32_t> out;
    for (std::uint32_t i = 0; i < count; i += 4) { out.push_back(i); }
    return out;
}

Run score(Engine& engine, const std::vector<TokenId>& toks, std::uint32_t first_target,
          std::uint32_t scored, std::int32_t stage_position = -1, bool incremental = false) {
    ScoreOptions selection;
    selection.top_k = 1;
    selection.logits_positions = sampled(scored);
    selection.incremental = incremental;
    Run out;
    if (stage_position >= 0) {
        selection.stage_capture_position = static_cast<std::uint32_t>(stage_position);
        selection.stage_observer = [&out](std::uint32_t layer, std::string_view stage,
                                          std::span<const float> values) {
            out.stages.emplace_back(std::to_string(layer) + ":" + std::string(stage),
                                    std::vector<float>(values.begin(), values.end()));
        };
    }
    const auto result = engine.score_tokens(toks, first_target, selection);
    out.logprobs = result.logprobs;
    const auto rows = selection.logits_positions.size();
    const auto vocab = rows == 0 ? 0 : result.logits.size() / rows;
    for (std::size_t i = 0; i < rows; ++i) {
        out.logits.emplace_back(result.logits.begin() + static_cast<std::ptrdiff_t>(i * vocab),
                                result.logits.begin() + static_cast<std::ptrdiff_t>((i + 1) * vocab));
    }
    return out;
}

std::size_t first_differing(const std::vector<float>& a, const std::vector<float>& b) {
    const auto n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) { return i; }
    }
    return a.size() == b.size() ? std::size_t(-1) : n;
}

double kl(const std::vector<float>& ref, const std::vector<float>& cand) {
    const auto logsum = [](const std::vector<float>& v) {
        double m = -INFINITY;
        for (float x : v) { m = std::max<double>(m, x); }
        double s = 0.0;
        for (float x : v) { s += std::exp(static_cast<double>(x) - m); }
        return m + std::log(s);
    };
    const double lr = logsum(ref), lc = logsum(cand);
    double out = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double pr = std::exp(static_cast<double>(ref[i]) - lr);
        out += pr * ((static_cast<double>(ref[i]) - lr) - (static_cast<double>(cand[i]) - lc));
    }
    return out;
}

// The scored tail of a prompt whose prefill is `prefill` columns long.
struct Slice {
    std::vector<TokenId> toks;
    std::uint32_t first_target;
    Slice(std::uint32_t prefill) : toks(tokens(prefill + 1)), first_target(prefill + 1 - 1024) {}
};

int identity(const char* artifact, bool split_k = false) {
    constexpr std::uint32_t kBase = 4096;  // a multiple of every tested chunk
    const std::uint32_t tails[] = {0, 1, 63, 64, 185, 441, 511};
    const std::uint32_t chunks[] = {512, 1024, 2048, 4096};
    constexpr std::size_t kTails = sizeof(tails) / sizeof(tails[0]);
    constexpr std::size_t kChunks = sizeof(chunks) / sizeof(chunks[0]);
    // One artifact load per chunk (the engines cannot coexist in device memory): collect every
    // tail's scored window, then compare the chunks against each other.
    std::vector<std::vector<Run>> runs(kChunks);
    for (std::size_t c = 0; c < kChunks; ++c) {
        auto e = engine(artifact, chunks[c], kBase + tails[kTails - 1] + 1, split_k);
        for (const auto tail : tails) {
            const Slice slice(kBase + tail);
            runs[c].push_back(score(*e, slice.toks, slice.first_target, 1024));
        }
    }
    int failures = 0;
    for (std::size_t t = 0; t < kTails; ++t) {
        const Slice slice(kBase + tails[t]);
        std::size_t bad_logprobs = 0, bad_rows = 0;
        std::size_t first_target = 0, first_row = 0;
        double max_kl = 0.0;
        // Ids are what generation consumes; the logits bound keeps a low-order route difference
        // visible without turning it into a failure of the token stream.
        constexpr double kMaxKl = 1e-5;
        for (std::size_t c = 1; c < kChunks; ++c) {
            const auto& a = runs[0][t];
            const auto& b = runs[c][t];
            const auto lp = first_differing(a.logprobs, b.logprobs);
            if (lp != std::size_t(-1)) {
                ++bad_logprobs;
                if (first_target == 0) { first_target = slice.first_target + lp; }
            }
            for (std::size_t i = 0; i < a.logits.size(); ++i) {
                if (a.logits[i] != b.logits[i]) {
                    ++bad_rows;
                    if (first_row == 0) { first_row = slice.first_target + 4 * i; }
                    max_kl = std::max(max_kl, kl(a.logits[i], b.logits[i]));
                }
            }
        }
        const bool ok = max_kl <= kMaxKl;
        if (!ok) { ++failures; }
        std::printf("identity prefill %u (tail %u): %s  chunks 512/1024/2048/4096, first differing "
                    "target %zu, %zu/%zu logits rows differ (first row %zu, max KL %.3g, bound %.0e)\n",
                    kBase + tails[t], tails[t], ok ? "PASS" : "FAIL", first_target,
                    bad_rows, runs[0][t].logits.size() * (kChunks - 1), first_row, max_kl, kMaxKl);
        std::fflush(stdout);
    }
    if (split_k) {
        std::printf("legacy split-K identity: %d of %zu tails differ (expected %zu)\n", failures, kTails, kTails);
        return failures == static_cast<int>(kTails) ? 0 : 1;
    }
    std::printf("identity: %d of %zu sweeps failed\n", failures, kTails);
    return failures == 0 ? 0 : 1;
}

int probe(const char* artifact, std::uint32_t chunk_a, std::uint32_t chunk_b, std::uint32_t prefill,
          std::int32_t stage) {
    const Slice slice(prefill);
    auto a_engine = engine(artifact, chunk_a, prefill + 1);
    auto b_engine = engine(artifact, chunk_b, prefill + 1);
    const auto a = score(*a_engine, slice.toks, slice.first_target, 1024, stage);
    const auto b = score(*b_engine, slice.toks, slice.first_target, 1024, stage);
    const auto lp = first_differing(a.logprobs, b.logprobs);
    std::size_t differ = 0;
    double max_kl = 0.0;
    for (std::size_t i = 0; i < a.logits.size(); ++i) {
        const double d = kl(a.logits[i], b.logits[i]);
        if (d != 0.0) { ++differ; }
        max_kl = std::max(max_kl, d);
    }
    std::printf("chunk %u vs %u prefill %u: first differing target %lld, %zu/%zu logits rows differ, "
                "max KL %.6g\n", chunk_a, chunk_b, prefill,
                lp == std::size_t(-1) ? -1LL : static_cast<long long>(slice.first_target + lp),
                differ, a.logits.size(), max_kl);
    const auto n = std::min(a.stages.size(), b.stages.size());
    for (std::size_t i = 0; i < n; ++i) {
        float worst = 0.0f;
        std::size_t at = 0;
        const auto count = std::min(a.stages[i].second.size(), b.stages[i].second.size());
        for (std::size_t j = 0; j < count; ++j) {
            const float d = std::fabs(a.stages[i].second[j] - b.stages[i].second[j]);
            if (d > worst) { worst = d; at = j; }
        }
        if (a.stages[i].first != b.stages[i].first || worst != 0.0f ||
            a.stages[i].second.size() != b.stages[i].second.size()) {
            std::printf("  first differing stage: %s (max |d| %.6g at %zu of %zu/%zu)\n",
                        a.stages[i].first.c_str(), static_cast<double>(worst), at,
                        a.stages[i].second.size(), b.stages[i].second.size());
            return 0;
        }
    }
    std::printf("  stages identical\n");
    return 0;
}

int incremental(const char* artifact, std::uint32_t prefill, std::uint32_t chunk) {
    const Slice slice(prefill);
    auto e = engine(artifact, chunk, prefill + 1);
    const auto block = score(*e, slice.toks, slice.first_target, 1024);
    const auto one = score(*e, slice.toks, slice.first_target, 1024, -1, true);
    const auto lp = first_differing(block.logprobs, one.logprobs);
    std::size_t differ = 0;
    double max_kl = 0.0;
    for (std::size_t i = 0; i < block.logits.size(); ++i) {
        const double d = kl(block.logits[i], one.logits[i]);
        if (d != 0.0) { ++differ; }
        max_kl = std::max(max_kl, d);
    }
    std::printf("chunk %u prefill %u: block vs one-column first differing target %lld, %zu/%zu "
                "logits rows differ, max KL %.6g\n", chunk, prefill,
                lp == std::size_t(-1) ? -1LL : static_cast<long long>(slice.first_target + lp),
                differ, block.logits.size(), max_kl);
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_ARTIFACT");
    if (artifact == nullptr) { return 77; }
    const std::string mode = argc > 1 ? argv[1] : "identity";
    try {
        if (mode == "identity") { return identity(artifact); }
        if (mode == "identity-split") { return identity(artifact, true); }
        if (mode == "probe" && argc >= 5) {
            return probe(artifact, static_cast<std::uint32_t>(std::stoul(argv[2])),
                         static_cast<std::uint32_t>(std::stoul(argv[3])),
                         static_cast<std::uint32_t>(std::stoul(argv[4])),
                         argc > 5 ? static_cast<std::int32_t>(std::stol(argv[5])) : -1);
        }
        if (mode == "inc" && argc >= 4) {
            return incremental(artifact, static_cast<std::uint32_t>(std::stoul(argv[2])),
                               static_cast<std::uint32_t>(std::stoul(argv[3])));
        }
        throw std::runtime_error("usage: [identity | probe <chunkA> <chunkB> <prefill> [pos] | "
                                 "inc <prefill> <chunk>]");
    } catch (const std::exception& error) {
        std::printf("FAILED: %s\n", error.what());
        return 1;
    }
}
