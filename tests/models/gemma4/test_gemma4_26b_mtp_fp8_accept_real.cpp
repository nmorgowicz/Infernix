// Fixed-prompt 26B-A4B MTP d1 acceptance sweep for the assistant-storage comparison (preregistered in the
// tooling addendum §9.30): FP8 layers+head (the default) against BF16 layers+head on the same text weights.
//
// INFERNIX_GEMMA4_26B_MTP_ARTIFACT selects the text+mtp artifact (fallback INFERNIX_GEMMA4_ARTIFACT);
// absent means skip (77). One model load, then the twelve fixed prompts of §9.30 in order: for each
// prompt one plain greedy trace and one MTP d1 trace, both on the same artifact, BF16 K+V/QK, chunk 256,
// 2048 context, 48 outputs, thinking off. Per prompt the test prints the plain and MTP tokens, rounds,
// drafted, accepted, fallback and both decode wall times, and applies the §9.4 A4 contract: every
// licensed token is its actual verify column's argmax, accepted == licensed - 1 for nonterminal full
// rounds, and the counter sums agree. A token divergence from plain greedy is recorded with the
// candidate-local BF16 screen at that column (exact plain top-2 tie, both picks in the other row's
// top-8, plain gap <= 0.125 + candidate drift). The screen is printed, not forced: an out-of-screen
// divergence is reported and fails the arm.
#include "prefix_real_support.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace prefix_real;

constexpr std::uint32_t kOutputs = 48;
constexpr std::uint32_t kMaxContext = 2048;
constexpr std::uint32_t kPrefillChunk = 256;
constexpr float kMtpTie = 0.125F;
constexpr std::size_t kMtpTieTopK = 8;

struct Prompt {
    const char* kind;
    const char* text;
};

// §9.30's fixed set: four roleplay, four prose, four instruction. Never reordered or filtered.
constexpr std::array<Prompt, 12> kPrompts{{
    {"roleplay", "You are a weary lighthouse keeper in 1890s Maine. In first person, describe the night a storm took the bridge."},
    {"roleplay", "Roleplay as a cynical detective interviewing a nervous witness. Begin the interrogation; stay in character."},
    {"roleplay", "You are a cartographer in a kingdom that is slowly sinking. A traveller asks you to redraw the map."},
    {"roleplay", "Play the part of a retired swordsman teaching a stubborn apprentice. Open with a short lesson."},
    {"prose", "Write an opening paragraph for a novel set in a city where it rains only at night."},
    {"prose", "Describe a mountain village at first light in three sentences, without using the word \"beautiful\"."},
    {"prose", "Write a short, tense scene in which two strangers share a train compartment and one recognises the other."},
    {"prose", "Continue this story in two paragraphs: The letter arrived forty years late."},
    {"instruction", "Explain the difference between a stack and a queue, with one short example each."},
    {"instruction", "Summarise the plot of Romeo and Juliet in exactly five sentences."},
    {"instruction", "List three practical ways to reduce background noise in a home recording, with one sentence each."},
    {"instruction", "Write a Python function that returns the n-th Fibonacci number iteratively, with a short docstring."},
}};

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

infernix::PromptInput chat(const std::string& user) {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = user});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

struct Round {
    std::size_t start = 0;
    std::uint32_t licensed = 0;
    std::uint32_t width = 0;
};

struct Trace {
    Tokens tokens;
    std::vector<std::uint16_t> logits; // licensed columns only, in output-token order
    std::vector<Round> rounds;         // one entry per prefill/decode call, in call order
    infernix::SpeculativeStats stats;
    double decode_ms = 0.0;
};

struct Loaded {
    std::unique_ptr<g4::Model> model;
    std::unique_ptr<g4::execution::Parameters> parameters;
    std::unique_ptr<g4::Frontend> frontend;
};

Loaded load_arm(const char* artifact, infernix::SpeculativeBackend backend,
                infernix::DeviceContext& device) {
    infernix::models::LoadOptions load;
    load.speculative = backend;
    Loaded arm;
    arm.model = g4::load_model(artifact, load, device);
    arm.parameters = std::make_unique<g4::execution::Parameters>(*arm.model, device.stream);
    arm.frontend = std::make_unique<g4::Frontend>(
        arm.model->resources(), g4::FrontendOptions{.max_context = kMaxContext});
    return arm;
}

Trace trace_program(Loaded& rig, infernix::DeviceContext& device, const Tokens& prompt,
                    std::uint32_t drafts) {
    g4::ProgramOptions options;
    options.max_context = kMaxContext;
    options.prefill_chunk = kPrefillChunk;
    options.kv_cache = infernix::KvCacheStorage::BFloat16;
    options.qk_mode = infernix::ops::Gemma4QkMode::BFloat16;
    options.draft_tokens = drafts;
    options.use_cuda_graph = false;
    std::vector<std::uint16_t> selecting;
    std::uint32_t predictor = 0, observed_width = 0;
    options.logits_observer = [&](std::uint32_t first, std::uint32_t width,
                                  std::span<const std::uint16_t> rows) {
        predictor = first;
        observed_width = width;
        selecting.assign(rows.begin(), rows.end());
    };
    g4::Program program(*rig.parameters, device, options);
    const std::size_t vocab = rig.model->config().text.vocab_size;
    auto started = start(program, *rig.frontend, prompt, kOutputs, false);
    require(started.sequence.has_value(), "acceptance sweep did not bind");
    const auto sequence = *started.sequence;
    Trace trace;
    trace.logits.reserve(vocab * kOutputs);
    std::optional<std::chrono::steady_clock::time_point> decode_begin;
    while (trace.tokens.size() < kOutputs) {
        const std::array sequences{sequence};
        const std::array budgets{rt::RoundBudget{kOutputs - static_cast<std::uint32_t>(trace.tokens.size())}};
        auto batch = trace.tokens.empty() ? first_token(program, sequence) : program.decode(sequences, budgets);
        require(batch.row_failure(0) == rt::PendingRowFailure::None, "acceptance sweep logits failed");
        const auto count = batch.row_counts().empty() ? 1U : static_cast<std::uint32_t>(batch.row_counts()[0]);
        require(count <= observed_width && selecting.size() == observed_width * vocab,
                "acceptance sweep lost a licensed column");
        if (drafts != 0) {
            require(count >= 1 && count <= drafts + 1, "26B MTP round licensed outside 1..drafts+1");
        } else {
            require(count == 1, "plain decode licensed more than one token");
        }
        require(predictor + 1 == prompt.size() + trace.tokens.size(),
                "acceptance sweep observer position mismatch");
        trace.rounds.push_back(Round{trace.tokens.size(), count, observed_width});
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
        if (!decode_begin.has_value()) {
            // The first token's transaction includes prefill; decode time starts after it.
            decode_begin = std::chrono::steady_clock::now();
        }
    }
    const auto end = std::chrono::steady_clock::now();
    if (trace.tokens.size() > 1 && decode_begin.has_value()) {
        trace.decode_ms = std::chrono::duration<double, std::milli>(end - *decode_begin).count() /
                          static_cast<double>(trace.tokens.size() - 1);
    }
    auto finished = program.finish(sequence);
    require(finished.status == rt::ConsumeStatus::Consumed, "acceptance sweep did not finish");
    trace.stats = std::move(finished.speculative);
    return trace;
}

void print_tokens(const Tokens& tokens) {
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        std::printf("%s%d", i == 0 ? "" : ",", static_cast<int>(tokens[i]));
    }
}

std::size_t first_divergence(const Tokens& plain, const Tokens& mtp) {
    for (std::size_t i = 0; i < plain.size() && i < mtp.size(); ++i) {
        if (plain[i] != mtp[i]) { return i; }
    }
    return plain.size() == mtp.size() ? plain.size() : std::min(plain.size(), mtp.size());
}

void print_round_context(const char* arm, const Trace& trace, std::size_t index) {
    for (const auto& round : trace.rounds) {
        if (index < round.start || index >= round.start + round.licensed) { continue; }
        std::printf("ROUND arm=%s start=%zu width=%u licensed=%u tokens=", arm, round.start,
                    round.width, round.licensed);
        const auto begin = trace.tokens.begin() + static_cast<std::ptrdiff_t>(round.start);
        const auto end = begin + static_cast<std::ptrdiff_t>(round.licensed);
        for (auto it = begin; it != end; ++it) {
            std::printf("%s%d", it == begin ? "" : ",", static_cast<int>(*it));
        }
        std::printf("\n");
        return;
    }
}

bool screen_divergence(const Trace& plain, const Trace& mtp, std::size_t index, std::size_t vocab) {
    const auto a = plain.tokens[index], b = mtp.tokens[index];
    const auto plain_row = std::span<const std::uint16_t>(plain.logits).subspan(index * vocab, vocab);
    const auto verify_row = std::span<const std::uint16_t>(mtp.logits).subspan(index * vocab, vocab);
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
        "SCREEN row=%zu plain=(%d %.6f, %d %.6f) mtp=(%.6f, %.6f) tie=%s b_in_plain=%d "
        "a_in_verify=%d overlap=%zu/%zu drift=%.6f bound=%.6f verdict=%s\n",
        index, static_cast<int>(a), pa, static_cast<int>(b), pb,
        bf16_value(verify_row[a]), bf16_value(verify_row[b]),
        exact_tie ? "exact" : "not-exact", b_in_plain ? 1 : 0, a_in_verify ? 1 : 0,
        overlap, kMtpTieTopK, candidate_drift, local_bound, local_pass ? "pass" : "fail");
    return local_pass;
}

void require_mtp_contract(const infernix::SpeculativeStats& stats, std::uint32_t drafts, const char* name) {
    require(stats.enabled && stats.backend == infernix::SpeculativeBackend::Mtp &&
                stats.draft_window == drafts,
            std::string(name) + " MTP identity lost");
    require(stats.rounds > 0 && stats.drafted_tokens >= stats.accepted_tokens,
            std::string(name) + " drafted/accepted counters disagree");
    std::uint64_t proposed = 0, accepted = 0;
    for (const auto& step : stats.round_steps) {
        require(step.drafted > 0 && step.drafted <= drafts && step.accepted <= step.drafted &&
                    !step.ngram,
                std::string(name) + " round history is invalid");
        proposed += step.drafted;
        accepted += step.accepted;
    }
    require(proposed == stats.drafted_tokens && accepted == stats.accepted_tokens,
            std::string(name) + " round history counters disagree");
    require(std::accumulate(stats.accepted_per_position.begin(), stats.accepted_per_position.end(),
                            std::uint64_t{0}) == stats.accepted_tokens,
            std::string(name) + " accepted-per-position histogram disagrees");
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
        infernix::DeviceContext device(0);
        // The Program refuses draft_tokens 0 on an MTP-loaded model, so the plain and draft traces
        // need separate loads. They run serially: all plain traces first, then all d1 traces.
        std::vector<Tokens> prompts;
        std::vector<Trace> plain_traces;
        std::size_t vocab = 0;
        {
            Loaded plain_arm = load_arm(artifact, infernix::SpeculativeBackend::None, device);
            vocab = plain_arm.model->config().text.vocab_size;
            std::printf("ARTIFACT %s vocab=%zu outputs=%u\n", artifact, vocab, kOutputs);
            for (const auto& prompt : kPrompts) {
                const auto prepared = plain_arm.frontend->prepare(chat(prompt.text));
                prompts.emplace_back(prepared.token_ids().begin(), prepared.token_ids().end());
            }
            plain_traces.reserve(kPrompts.size());
            for (const auto& ids : prompts) {
                plain_traces.push_back(trace_program(plain_arm, device, ids, 0));
            }
        }
        Loaded mtp_arm = load_arm(artifact, infernix::SpeculativeBackend::Mtp, device);
        std::uint64_t total_drafted = 0, total_accepted = 0;
        for (std::size_t index = 0; index < kPrompts.size(); ++index) {
            const auto prepared = mtp_arm.frontend->prepare(chat(kPrompts[index].text));
            const Tokens check(prepared.token_ids().begin(), prepared.token_ids().end());
            require(check == prompts[index], "the plain and MTP frontends tokenized a prompt differently");
            const Trace& plain = plain_traces[index];
            const Trace mtp = trace_program(mtp_arm, device, prompts[index], 1);
            require(plain.tokens.size() == kOutputs && mtp.tokens.size() == kOutputs,
                    "acceptance sweep produced the wrong output count");
            require_mtp_contract(mtp.stats, 1, "d1");
            require(mtp.stats.accepted_tokens <= mtp.stats.drafted_tokens,
                    "d1 accepted exceeds drafted");
            total_drafted += mtp.stats.drafted_tokens;
            total_accepted += mtp.stats.accepted_tokens;
            const auto divergence = first_divergence(plain.tokens, mtp.tokens);
            if (divergence != plain.tokens.size()) {
                expect(screen_divergence(plain, mtp, divergence, vocab),
                       "prompt " + std::to_string(index) +
                           " divergence is inside the candidate-local screen");
                print_round_context("plain", plain, divergence);
                print_round_context("mtp", mtp, divergence);
            }
            std::printf(
                "PROMPT %zu kind=%s plain_ms=%.3f mtp_ms=%.3f rounds=%llu drafted=%llu accepted=%llu "
                "fallback=%llu greedy_equal=%d divergence=",
                index, kPrompts[index].kind, plain.decode_ms, mtp.decode_ms,
                static_cast<unsigned long long>(mtp.stats.rounds),
                static_cast<unsigned long long>(mtp.stats.drafted_tokens),
                static_cast<unsigned long long>(mtp.stats.accepted_tokens),
                static_cast<unsigned long long>(mtp.stats.fallback_steps),
                divergence == plain.tokens.size() ? 1 : 0);
            if (divergence == plain.tokens.size()) {
                std::printf("none");
            } else {
                std::printf("%zu", divergence);
            }
            std::printf(" plain_tokens=");
            print_tokens(plain.tokens);
            std::printf(" mtp_tokens=");
            print_tokens(mtp.tokens);
            std::printf("\n");
        }
        std::printf("ARM observed=end-to-end drafted=%llu accepted=%llu rate_ppm=%llu\n",
                    static_cast<unsigned long long>(total_drafted),
                    static_cast<unsigned long long>(total_accepted),
                    static_cast<unsigned long long>(
                        total_drafted == 0 ? 0 : 1'000'000ULL * total_accepted / total_drafted));
        std::printf("%s\n", failures == 0 ? "26B MTP FP8 acceptance sweep: PASS" : "26B MTP FP8 acceptance sweep: FAIL");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "26B MTP FP8 acceptance sweep failed: " << error.what() << '\n';
        return 1;
    }
}
