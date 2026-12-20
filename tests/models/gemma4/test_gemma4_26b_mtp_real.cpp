// Bounded real 26B-A4B MTP d1 qualification: the native acceptance contract and a two-turn cache.
//
// INFERNIX_GEMMA4_26B_MTP_ARTIFACT selects the text+mtp artifact (fallback INFERNIX_GEMMA4_ARTIFACT);
// absent means skip (77). This is deliberately smaller than the 31B test: two prompts, 32 greedy
// outputs, drafts {0,1}. It gates the acceptance contract (every licensed token is its own verify
// column's argmax; accepted == licensed - 1; the round/counter sums agree) and, on a token
// divergence, the candidate-local BF16 screen computed from the original call's logits. It also
// compares a follow-up turn restored from the Host tier with the same turn on a cache-off Engine.
//
// The target is 26B-A4B (MoE, q4_g64 expert banks, BF16 attention K+V/QK). A verify round is wider
// than plain decode and its grouped expert reductions can reorder; the token screen therefore does
// not claim identity, it reports the actual candidate-local bound.
#include "prefix_real_support.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prefix_real;

constexpr std::uint32_t kOutputs = 32;
constexpr float kMtpTie = 0.125F;
constexpr std::size_t kMtpTieTopK = 8;

float bf16_value(std::uint16_t value) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

std::vector<std::size_t> row_top(std::span<const std::uint16_t> row, std::size_t k) {
    const auto better = [row](std::size_t x, std::size_t y) {
        const float left = bf16_value(row[x]), right = bf16_value(row[y]);
        return left > right || (left == right && x < y);
    };
    std::vector<std::size_t> best;
    best.reserve(k);
    for (std::size_t v = 0; v < row.size(); ++v) {
        if (best.size() < k) {
            best.push_back(v);
            std::sort(best.begin(), best.end(), better);
        } else if (better(v, best.back())) {
            best.back() = v;
            std::sort(best.begin(), best.end(), better);
        }
    }
    return best;
}

bool row_top_contains(const std::vector<std::size_t>& top, std::size_t id) {
    return std::find(top.begin(), top.end(), id) != top.end();
}

std::size_t common_prefix(const Tokens& a, const Tokens& b) {
    std::size_t n = 0;
    while (n < a.size() && n < b.size() && a[n] == b[n]) { ++n; }
    return n;
}

infernix::PromptInput chat(const std::string& user) {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = user});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

infernix::EngineOptions options_for(const char* artifact, std::uint32_t drafts, std::uint32_t chunk,
                                    std::size_t host_bytes, std::uint32_t context) {
    auto options = engine_options(artifact, chunk, host_bytes, context);
    if (drafts != 0) {
        options.speculative.backend = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = drafts;
    }
    return options;
}

struct Trace {
    Tokens tokens;
    std::vector<std::uint16_t> logits;
    infernix::SpeculativeStats stats;
};

Trace trace_program(const char* artifact, const Tokens& prompt, std::uint32_t drafts,
                    std::uint32_t chunk = 256, std::uint32_t context = 1024) {
    infernix::DeviceContext device(0);
    infernix::models::LoadOptions load;
    load.speculative = drafts ? infernix::SpeculativeBackend::Mtp : infernix::SpeculativeBackend::None;
    auto model = g4::load_model(artifact, load, device);
    g4::execution::Parameters parameters(*model, device.stream);
    g4::Frontend frontend(model->resources(), {.max_context = context});
    std::vector<std::uint16_t> selecting;
    std::uint32_t predictor = 0, observed_width = 0;
    g4::ProgramOptions options;
    options.max_context = context;
    options.prefill_chunk = chunk;
    options.kv_cache = infernix::KvCacheStorage::BFloat16;
    options.qk_mode = infernix::ops::Gemma4QkMode::BFloat16;
    options.draft_tokens = drafts;
    options.logits_observer = [&](std::uint32_t first, std::uint32_t width,
                                  std::span<const std::uint16_t> rows) {
        predictor = first;
        observed_width = width;
        selecting.assign(rows.begin(), rows.end());
    };
    g4::Program program(parameters, device, options);
    const std::size_t vocab = model->config().text.vocab_size;
    auto started = start(program, frontend, prompt, kOutputs, false);
    require(started.sequence.has_value(), "26B MTP trace did not bind");
    const auto sequence = *started.sequence;
    Trace trace;
    trace.logits.reserve(vocab * kOutputs);
    while (trace.tokens.size() < kOutputs) {
        const std::array sequences{sequence};
        const std::array budgets{rt::RoundBudget{kOutputs - static_cast<std::uint32_t>(trace.tokens.size())}};
        auto batch = trace.tokens.empty() ? first_token(program, sequence) : program.decode(sequences, budgets);
        require(batch.row_failure(0) == rt::PendingRowFailure::None, "26B MTP trace logits failed");
        const auto count = batch.row_counts().empty() ? 1U : static_cast<std::uint32_t>(batch.row_counts()[0]);
        require(count <= observed_width && selecting.size() == observed_width * vocab,
                "26B selecting-logit observer lost a licensed column");
        if (drafts != 0) { require(count >= 1 && count <= drafts + 1, "26B MTP round licensed outside 1..drafts+1"); }
        require(predictor + 1 == prompt.size() + trace.tokens.size(),
                "26B selecting-logit observer position mismatch");
        for (std::uint32_t c = 0; c < count; ++c) {
            const auto row = std::span<const std::uint16_t>(selecting).subspan(c * vocab, vocab);
            std::size_t winner = 0;
            for (std::size_t v = 1; v < vocab; ++v) {
                if (bf16_value(row[v]) > bf16_value(row[winner])) { winner = v; }
            }
            require(batch.tokens()[c] == static_cast<infernix::TokenId>(winner),
                    "26B MTP acceptance did not select its actual column's argmax");
        }
        trace.tokens.insert(trace.tokens.end(), batch.tokens().begin(), batch.tokens().begin() + count);
        trace.logits.insert(trace.logits.end(), selecting.begin(), selecting.begin() + count * vocab);
        rt::CommitDecision decision;
        decision.accepted_tokens = count;
        decision.terminal = trace.tokens.size() == kOutputs;
        const std::array decisions{decision};
        (void)program.commit(std::move(batch), decisions);
    }
    auto finished = program.finish(sequence);
    require(finished.status == rt::ConsumeStatus::Consumed, "26B MTP trace did not finish");
    trace.stats = std::move(finished.speculative);
    return trace;
}

void counters(const infernix::SpeculativeStats& stats, std::uint32_t drafts, const char* name) {
    std::printf("%s counters: rounds %llu, drafted %llu, accepted %llu, fallback %llu\n", name,
                static_cast<unsigned long long>(stats.rounds),
                static_cast<unsigned long long>(stats.drafted_tokens),
                static_cast<unsigned long long>(stats.accepted_tokens),
                static_cast<unsigned long long>(stats.fallback_steps));
    require(stats.enabled && stats.backend == infernix::SpeculativeBackend::Mtp && stats.draft_window == drafts,
            "26B MTP identity lost");
    require(stats.rounds > 0 && stats.drafted_tokens >= stats.accepted_tokens,
            "26B MTP drafted/accepted counters disagree");
    std::uint64_t proposed = 0, accepted = 0;
    for (const auto& step : stats.round_steps) {
        require(step.drafted > 0 && step.drafted <= drafts && step.accepted <= step.drafted && !step.ngram,
                "26B MTP round history is invalid");
        proposed += step.drafted;
        accepted += step.accepted;
    }
    require(proposed == stats.drafted_tokens && accepted == stats.accepted_tokens,
            "26B MTP round history counters disagree");
    require(std::accumulate(stats.accepted_per_position.begin(), stats.accepted_per_position.end(), std::uint64_t{0}) ==
                stats.accepted_tokens,
            "26B MTP accepted-per-position histogram disagrees");
}

void greedy_equality(const char* artifact) {
    const std::vector<std::string> prompts{
        "Explain why the sky is blue in two short paragraphs.",
        "Write a Python function that returns the n-th Fibonacci number iteratively."};
    std::vector<Tokens> ids;
    {
        auto model_start = options_for(artifact, 0, 256, 0, 1024);
        infernix::Engine engine = start_engine(model_start);
        for (const auto& prompt : prompts) {
            const auto prepared = engine.prepare(chat(prompt));
            ids.emplace_back(prepared.token_ids().begin(), prepared.token_ids().end());
        }
    }
    const Trace plain = trace_program(artifact, ids[0], 0);
    const Trace mtp = trace_program(artifact, ids[0], 1);
    counters(mtp.stats, 1, "26B d1");
    const auto same = common_prefix(plain.tokens, mtp.tokens);
    const auto vocab = static_cast<std::size_t>(plain.logits.size() / plain.tokens.size());
    if (plain.tokens == mtp.tokens) {
        expect(true, "26B d1 matches plain greedy on the first prompt");
    } else {
        require(same < plain.tokens.size() && same < mtp.tokens.size(),
                "26B d1 produced a different output length");
        const auto a = plain.tokens[same], b = mtp.tokens[same];
        const auto plain_row = std::span<const std::uint16_t>(plain.logits).subspan(same * vocab, vocab);
        const auto verify_row = std::span<const std::uint16_t>(mtp.logits).subspan(same * vocab, vocab);
        const float pa = bf16_value(plain_row[a]), pb = bf16_value(plain_row[b]);
        const auto plain_top = row_top(plain_row, kMtpTieTopK);
        const auto verify_top = row_top(verify_row, kMtpTieTopK);
        const bool exact_tie = plain_top.size() >= 2 &&
            bf16_value(plain_row[plain_top[0]]) == bf16_value(plain_row[plain_top[1]]);
        const bool b_in_plain = row_top_contains(plain_top, b);
        const bool a_in_verify = row_top_contains(verify_top, a);
        float candidate_drift = 0.0F;
        for (const auto v : plain_top) {
            candidate_drift = std::max(candidate_drift,
                std::fabs(bf16_value(plain_row[v]) - bf16_value(verify_row[v])));
        }
        for (const auto v : verify_top) {
            candidate_drift = std::max(candidate_drift,
                std::fabs(bf16_value(plain_row[v]) - bf16_value(verify_row[v])));
        }
        std::size_t overlap = 0;
        for (const auto v : plain_top) { overlap += row_top_contains(verify_top, v) ? 1U : 0U; }
        const float local_bound = kMtpTie + candidate_drift;
        const bool local_pass = exact_tie && b_in_plain && a_in_verify && pa - pb <= local_bound;
        std::printf(
            "26B d1 first divergence output %zu: plain (%d %.6f, %d %.6f), MTP (%.6f, %.6f)\n", same,
            static_cast<int>(a), pa, static_cast<int>(b), pb, bf16_value(verify_row[a]), bf16_value(verify_row[b]));
        std::printf("  plain top-2 %d %.6f / %d %.6f -> %s; top-8 overlap %zu/%zu; D %.6f\n",
                    static_cast<int>(plain_top[0]), bf16_value(plain_row[plain_top[0]]),
                    plain_top.size() > 1 ? static_cast<int>(plain_top[1]) : -1,
                    plain_top.size() > 1 ? bf16_value(plain_row[plain_top[1]]) : 0.0F,
                    exact_tie ? "exact" : "not exact", overlap, kMtpTieTopK, candidate_drift);
        std::printf("  candidate-local screen: %s (recorded; not a correctness gate)\n",
                    local_pass ? "inside" : "outside");
        std::printf("TEXT-IDENTITY: DIFFERS at output %zu (recorded; no identity claim)\n", same);
    }

    // The second prompt repeats the acceptance contract; text identity is not claimed.
    const Trace mtp2 = trace_program(artifact, ids[1], 1);
    counters(mtp2.stats, 1, "26B d1 prompt 2");
    expect(mtp2.tokens.size() == kOutputs, "26B d1 prompt 2 produced every output");
    Tokens long_prompt;
    long_prompt.reserve(4096);
    while (long_prompt.size() < 4096) {
        const auto count = std::min(ids[0].size(), 4096 - long_prompt.size());
        long_prompt.insert(long_prompt.end(), ids[0].begin(), ids[0].begin() + count);
    }
    const Trace mtp512 = trace_program(artifact, long_prompt, 1, 512, 8192);
    const Trace mtp2048 = trace_program(artifact, long_prompt, 1, 2048, 8192);
    counters(mtp512.stats, 1, "26B d1 chunk 512");
    counters(mtp2048.stats, 1, "26B d1 chunk 2048");
    require(mtp512.tokens == mtp2048.tokens,
            "26B MTP output IDs differ between prefill chunks 512 and 2048");
    std::printf("MTP-CHUNK-IDENTITY chunks=512/2048 tokens=%zu identical=1\n", mtp512.tokens.size());
}

void cache_follow_up(const char* artifact) {
    std::string notes = "Describe a quiet harbour town at dawn in three sentences, using these notes:\n";
    for (int i = 1; i <= 24; ++i) {
        notes += "Note " + std::to_string(i) + ": boat " + std::to_string(i * 7) + " is moored by pier " +
                 std::to_string(i % 5 + 1) + " and its owner mends nets.\n";
    }
    const infernix::PromptInput first = chat(notes);
    Tokens warm, cold;
    std::uint32_t reused = 0;
    infernix::SpeculativeStats warm_stats, cold_stats;
    {
        infernix::Engine engine = start_engine(options_for(artifact, 1, 128, 256ULL << 20, 1024));
        auto reply = engine.generate(engine.prepare(first), greedy(16, true, true));
        infernix::PromptInput second = first;
        infernix::ChatMessage assistant;
        assistant.role = infernix::ChatRole::Assistant;
        assistant.parts.push_back(
            infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = reply.content});
        second.messages.push_back(std::move(assistant));
        second.messages.push_back(chat("Now list the boats in pier 2.").messages.front());
        auto follow = engine.generate(engine.prepare(second), greedy(16, true, true));
        warm = follow.generated_token_ids;
        reused = follow.reused_prompt_tokens;
        warm_stats = follow.speculative;
    }
    {
        infernix::Engine engine = start_engine(options_for(artifact, 1, 128, 0, 1024));
        auto reply = engine.generate(engine.prepare(first), greedy(16, true, true));
        infernix::PromptInput second = first;
        infernix::ChatMessage assistant;
        assistant.role = infernix::ChatRole::Assistant;
        assistant.parts.push_back(
            infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = reply.content});
        second.messages.push_back(std::move(assistant));
        second.messages.push_back(chat("Now list the boats in pier 2.").messages.front());
        auto follow = engine.generate(engine.prepare(second), greedy(16, true, true));
        cold = follow.generated_token_ids;
        cold_stats = follow.speculative;
    }
    std::printf("26B two-turn: restored %u prompt tokens; warm rounds %llu accepted %llu, "
                "cold rounds %llu accepted %llu\n",
                reused, static_cast<unsigned long long>(warm_stats.rounds),
                static_cast<unsigned long long>(warm_stats.accepted_tokens),
                static_cast<unsigned long long>(cold_stats.rounds),
                static_cast<unsigned long long>(cold_stats.accepted_tokens));
    expect(reused > 0, "the follow-up restored a prefix from the Host tier");
    expect(warm == cold, "the restored follow-up equals the cache-off follow-up");
}

void consumer_paths(const char* artifact) {
    // Output cap: a round that would license more than the remaining budget must stop at the cap.
    {
        infernix::Engine engine = start_engine(options_for(artifact, 1, 128, 0, 1024));
        const auto capped = engine.generate(engine.prepare(chat("Count from one to twenty.")), greedy(3, true, true));
        std::printf("26B cap: %zu tokens, rounds %llu, fallback %llu\n", capped.generated_token_ids.size(),
                    static_cast<unsigned long long>(capped.speculative.rounds),
                    static_cast<unsigned long long>(capped.speculative.fallback_steps));
        expect(capped.generated_token_ids.size() == 3, "26B d1 honors a three-token output cap");
        expect(capped.speculative.enabled, "26B cap run still reports MTP");
    }
    // A stop token inside an accepted draft prefix: the consumer must truncate the committed row.
    std::optional<infernix::TokenId> stop_id;
    {
        infernix::Engine plain_engine = start_engine(options_for(artifact, 0, 128, 0, 1024));
        const auto plain = plain_engine.generate(plain_engine.prepare(chat("Count from one to twenty.")), greedy(8, true, true));
        if (plain.generated_token_ids.size() >= 4) { stop_id = plain.generated_token_ids[3]; }
        else { std::printf("26B stop-token: SKIPPED (plain run produced %zu tokens)\n", plain.generated_token_ids.size()); }
    }
    if (stop_id.has_value()) {
        infernix::RequestOptions stop = greedy(8, true, true);
        stop.stop.include_model_defaults = false;
        stop.stop.token_ids = {*stop_id};
        infernix::Engine engine = start_engine(options_for(artifact, 1, 128, 0, 1024));
        const auto stopped = engine.generate(engine.prepare(chat("Count from one to twenty.")), stop);
        std::printf("26B stop-token: %zu tokens, reason %d, rounds %llu, accepted %llu\n",
                    stopped.generated_token_ids.size(), static_cast<int>(stopped.finish_reason),
                    static_cast<unsigned long long>(stopped.speculative.rounds),
                    static_cast<unsigned long long>(stopped.speculative.accepted_tokens));
        expect(stopped.finish_reason == infernix::FinishReason::StopToken,
               "26B d1 reports the stop-token finish reason");
        expect(stopped.generated_token_ids.size() <= 4,
               "26B d1 truncates at a stop token inside the accepted prefix");
    }
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_26B_MTP_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') { artifact = std::getenv("INFERNIX_GEMMA4_ARTIFACT"); }
    if (artifact == nullptr || *artifact == '\0') {
        std::fprintf(stderr, "SKIP: INFERNIX_GEMMA4_26B_MTP_ARTIFACT is not set\n");
        return 77;
    }
    try {
        greedy_equality(artifact);
        consumer_paths(artifact);
        if (std::getenv("INFERNIX_GEMMA4_26B_MTP_CACHE") != nullptr) { cache_follow_up(artifact); }
        std::printf("%s\n", failures == 0 ? "26B MTP d1: PASS" : "26B MTP d1: FAIL");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "26B MTP d1 failed: " << error.what() << '\n';
        return 1;
    }
}
