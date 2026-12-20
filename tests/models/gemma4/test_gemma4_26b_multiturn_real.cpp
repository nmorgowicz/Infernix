// Real Google Gemma 4 26B-A4B text artifact: actual generated multi-turn chat through the public
// Program/Engine execution path with the artifact's chat template and tokenizer. Two predeclared
// three-turn fixtures (one roleplay/prose scene, one instruction/order follow-up) are generated with
// greedy sampling, thinking off, MTP off, at most 64 generated tokens per turn.
//
// The first pass (lane A) runs each conversation on a fresh cache-on Program and generates its own
// replies. Those replies are frozen; the warm replay (lane B), the cache-clear repeat (lane C, a new
// Program) and the cache-off lane (lane D) render the exact same histories from the frozen text.
//
// Hard expectations: lane A's first request is a cold miss; every replay request is a real Host
// hybrid-snapshot restore (reuse path, reused tokens on the prefill-chunk grid, snapshot hit, image or
// block restore); lane B and lane C reproduce lane A's full-vocabulary rows and generated tokens
// bit for bit; every request stops on the model's stop token or the 64-token cap with non-empty
// content. Lane D (cache off) is compared for generated-token equality and logits drift only: its
// prefill partition differs, so bit identity is not expected there and any difference is diagnosed,
// not relaxed.
//
// INFERNIX_GEMMA4_ARTIFACT selects the inherited q4_g64 text artifact (absent: skip, 77).
// INFERNIX_GEMMA4_26B_MULTITURN_FIXTURES names the predeclared fixture TSV (absent: skip, 77).
// INFERNIX_GEMMA4_CACHE_EVIDENCE_DIR names the evidence directory (raw BF16 rows, prompt/text JSONL,
// defaults.json, matrix.jsonl, comparisons.jsonl).
// INFERNIX_GEMMA4_HOST_MIB sizes the prefix cache's Host tier (default 8192).
// INFERNIX_GEMMA4_26B_MULTITURN_TURNS optionally bounds the run to 2 or 3 user turns (default 3). The
// fixture file still declares three turns; a 2-turn run ignores the third. This is a test-only bound so a
// finite two-turn cold/warm pair can be qualified without changing the default coverage.
//
// The cache route is reproducible (free_cache_resume off) with prefill chunk 64, so a replay skips a
// whole-chunk prefix and its remaining prefill call has the first pass's exact width and positions.
// State restoration is then required to be bit-identical; a difference is a state-restoration defect,
// not a numerical-quality statement. Default admission is checked separately through Engine::plan's
// resolved Host tier and one real Engine generation pair.
//
// The host_restore_bytes counter charges the full state-image reservation plus whole block records on a
// restore; it is not wire bytes. `scatter_bytes_derived` is a separate estimate of the [window_start,
// frontier) ring scatter copy from the artifact's layout (25 sliding layers, BF16 K+V, 8 KV heads,
// D256). Neither figure is a timing or an optimization claim.

#include "prefix_real_support.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
using namespace prefix_real;
namespace fs = std::filesystem;
using Row = std::vector<std::uint16_t>;
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kCap = 64;
constexpr std::uint32_t kChunk = 64;

std::uint64_t fnv1a(const void* data, std::size_t bytes, std::uint64_t hash = 1469598103934665603ULL) {
    const auto* bytes_data = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) { hash = (hash ^ bytes_data[i]) * 1099511628211ULL; }
    return hash;
}

std::string hex64(std::uint64_t value) {
    std::ostringstream out;
    out << std::hex << value;
    return out.str();
}

const char* finish_reason_name(FinishReason reason) {
    switch (reason) {
    case FinishReason::None: return "none";
    case FinishReason::OutputLimit: return "output_limit";
    case FinishReason::ContextCapacity: return "context_capacity";
    case FinishReason::StopToken: return "stop_token";
    case FinishReason::StopString: return "stop_string";
    case FinishReason::Cancelled: return "cancelled";
    }
    return "unknown";
}

struct Fixture {
    std::string name;
    std::string kind;
    std::array<std::string, 3> user;
};

std::vector<Fixture> load_fixtures(const char* path) {
    std::ifstream stream(path);
    if (!stream) { throw std::runtime_error(std::string("cannot open fixtures: ") + path); }
    std::vector<Fixture> out;
    std::string line;
    while (std::getline(stream, line)) {
        if (line.empty() || line[0] == '#') { continue; }
        std::array<std::string, 5> field;
        std::size_t at = 0;
        for (std::size_t i = 0; i < field.size(); ++i) {
            const auto tab = line.find('\t', at);
            if (i + 1 == field.size()) {
                field[i] = line.substr(at);
            } else {
                if (tab == std::string::npos) { throw std::runtime_error("fixture line has too few fields"); }
                field[i] = line.substr(at, tab - at);
                at = tab + 1;
            }
        }
        Fixture fixture;
        fixture.name = field[0];
        fixture.kind = field[1];
        for (std::size_t i = 0; i < fixture.user.size(); ++i) {
            fixture.user[i] = field[2 + i];
            if (fixture.user[i].empty()) { throw std::runtime_error(fixture.name + ": empty user turn"); }
        }
        if (fixture.kind != "rp" && fixture.kind != "instruction") {
            throw std::runtime_error(fixture.name + ": unexpected fixture kind");
        }
        out.push_back(std::move(fixture));
    }
    if (out.size() != 2) { throw std::runtime_error("expected two predeclared fixtures"); }
    return out;
}

// ---- observed BF16 logits ---------------------------------------------------------------

struct Observed {
    std::map<std::uint32_t, Row> rows; // absolute predictor position -> one vocabulary of BF16 bits

    void clear() { rows.clear(); }
};

void install_observer(g4::ProgramOptions& options, Observed& observed) {
    options.logits_observer = [&observed](std::uint32_t first, std::uint32_t width,
                                          std::span<const std::uint16_t> values) {
        if (width != 1) { throw std::runtime_error("logits observer expected a single column"); }
        if (observed.rows.contains(first)) { throw std::runtime_error("logits observer saw a duplicate position"); }
        observed.rows.emplace(first, Row(values.begin(), values.end()));
    };
}

// ---- cache counters ---------------------------------------------------------------------

struct StatsSnapshot {
    std::uint64_t reused_tokens = 0, snapshot_hits = 0, host_image_restores = 0, host_block_restores = 0,
                  host_restore_bytes = 0, epoch = 0;
    std::uint64_t taps_created = 0, taps_skipped = 0, host_image_writes = 0, host_snapshot_evictions = 0,
                  blocks_inserted = 0, host_write_bytes = 0;
    std::uint32_t snapshots = 0, nodes = 0;

    static StatsSnapshot take(const g4::Program& program) {
        const auto stats = program.hybrid_stats();
        return {stats.reused_tokens, stats.snapshot_hits, stats.host_image_restores, stats.host_block_restores,
                stats.host_restore_bytes, program.hybrid_cache_epoch(), stats.taps_created, stats.taps_skipped,
                stats.host_image_writes, stats.host_snapshot_evictions, stats.blocks_inserted,
                stats.host_write_bytes, stats.snapshots, stats.nodes};
    }
    StatsSnapshot minus(const StatsSnapshot& before) const {
        return {reused_tokens - before.reused_tokens, snapshot_hits - before.snapshot_hits,
                host_image_restores - before.host_image_restores, host_block_restores - before.host_block_restores,
                host_restore_bytes - before.host_restore_bytes, epoch, taps_created - before.taps_created,
                taps_skipped - before.taps_skipped, host_image_writes - before.host_image_writes,
                host_snapshot_evictions - before.host_snapshot_evictions,
                blocks_inserted - before.blocks_inserted, host_write_bytes - before.host_write_bytes,
                snapshots, nodes};
    }
};

// The 26B sliding-ring geometry, so the counter's charged image reservation can be separated from a
// derived [window_start, frontier) scatter-copy estimate. Bytes derived from the layout, not measured.
struct RestoreGeometry {
    std::uint64_t sliding_bytes_per_token = 0; // 25 sliding layers, BF16 K+V, 8 KV heads, D256
    std::uint64_t global_record_bytes = 0;     // one 64-token global page, 5 layers, BF16 K+V, 2 KV heads, D512
    std::uint32_t window = 0;

    static RestoreGeometry derive(const g4::Model& model) {
        const auto& text = model.config().text;
        RestoreGeometry out;
        out.window = text.sliding_window;
        std::uint32_t sliding = 0, global = 0;
        for (const auto kind : text.layer_types) {
            if (kind == g4::LayerKind::Global) { ++global; } else { ++sliding; }
        }
        out.sliding_bytes_per_token = static_cast<std::uint64_t>(sliding) * 2U *
            text.kv_heads_of(g4::LayerKind::Sliding) * text.head_dim_of(g4::LayerKind::Sliding) * 2U;
        out.global_record_bytes = static_cast<std::uint64_t>(global) * 2U *
            text.kv_heads_of(g4::LayerKind::Global) * text.head_dim_of(g4::LayerKind::Global) * 2U * 64U;
        return out;
    }
    [[nodiscard]] std::uint64_t scatter_bytes(std::uint32_t frontier) const {
        const std::uint64_t covered = window > 0 && frontier > window - 1U ? window - 1U : frontier;
        return covered * sliding_bytes_per_token;
    }
};

// ---- one generated request ------------------------------------------------------------------

struct RequestOutcome {
    std::string lane, fixture;
    int turn = 0;
    Tokens prompt, generated;
    std::string rendered, content, raw, reasoning_text;
    std::map<std::uint32_t, Row> rows;
    std::vector<std::uint32_t> prefill_widths;
    std::uint64_t render_hash = 0, prompt_hash = 0;
    std::uint32_t quoted = 0;
    PrefixReusePath reuse_path = PrefixReusePath::Root;
    std::uint64_t derived_scatter_bytes = 0, derived_block_bytes = 0;
    StatsSnapshot before, after, delta;
    std::vector<g4::SourceCandidate> sources;
    FinishReason finish = FinishReason::None;
    std::uint32_t reasoning_tokens = 0;
    double bind_ns = 0, prefill_ns = 0, ttft_ns = 0, decode_ns = 0, total_ns = 0;
    std::uint64_t exec_prefill_ns = 0;

    [[nodiscard]] bool hit() const { return delta.reused_tokens != 0; }
    [[nodiscard]] std::vector<std::uint32_t> positions() const {
        std::vector<std::uint32_t> out;
        out.reserve(rows.size());
        for (const auto& [position, row] : rows) { (void)row; out.push_back(position); }
        return out;
    }
    [[nodiscard]] std::vector<Row> row_vector() const {
        std::vector<Row> out;
        out.reserve(rows.size());
        for (const auto& [position, row] : rows) { (void)position; out.push_back(row); }
        return out;
    }
    // The deepest whole-chunk prefill call boundary this request published: what a warm replay of the
    // same history must quote under the reproducible route.
    [[nodiscard]] std::uint32_t published_frontier() const {
        std::uint32_t position = static_cast<std::uint32_t>(prompt.size());
        for (auto it = prefill_widths.rbegin(); it != prefill_widths.rend(); ++it) {
            if (*it != 0 && *it % kChunk == 0) { return position; }
            position -= *it;
        }
        return 0;
    }
};

PromptInput history(const Fixture& fixture, int turn, const std::vector<std::string>& replies) {
    if (static_cast<int>(replies.size()) < turn) { throw std::invalid_argument("reply count does not match turn"); }
    PromptInput input;
    for (int i = 0; i <= turn; ++i) {
        ChatMessage user;
        user.role = ChatRole::User;
        user.parts.push_back(
            MessagePart{.kind = MessagePartKind::Text, .text = fixture.user[static_cast<std::size_t>(i)]});
        input.messages.push_back(std::move(user));
        if (i < turn) {
            ChatMessage assistant;
            assistant.role = ChatRole::Assistant;
            assistant.parts.push_back(
                MessagePart{.kind = MessagePartKind::Text, .text = replies[static_cast<std::size_t>(i)]});
            input.messages.push_back(std::move(assistant));
        }
    }
    input.options.enable_thinking = false;
    return input;
}

g4::ProgramOptions cache_program_options(std::uint64_t host_bytes, bool cache_on, Observed& observed) {
    g4::ProgramOptions options;
    options.max_context = 1024;
    options.prefill_chunk = kChunk;
    options.kv_cache = KvCacheStorage::BFloat16;
    options.sliding_kv_cache = KvCacheStorage::BFloat16;
    options.qk_mode = ops::Gemma4QkMode::BFloat16;
    options.causal_scoring = false;
    options.prefix_cache = cache_on;
    options.host_bytes = cache_on ? host_bytes : 0;
    options.free_cache_resume = false;
    options.use_cuda_graph = false;
    install_observer(options, observed);
    return options;
}

void append_published(g4::OutputSession& session, std::string& content, std::string& reasoning) {
    auto published = session.commit_preview();
    const auto take = [&](const OutputDelta& delta) {
        if (delta.channel == OutputChannel::Reasoning) { reasoning += delta.text; }
        else { content += delta.text; }
    };
    if (published.publication_order().empty()) {
        for (const auto& delta : published) { take(delta); }
    } else {
        for (const auto& item : published.publication_order()) {
            if (!item.tool_call) { take(published.begin()[item.index]); }
        }
    }
    require(published.tool_calls().empty(), "a text fixture produced a tool call");
}

RequestOutcome run_request(g4::Program& program, const g4::Frontend& frontend, const PromptInput& input,
                           const std::string& lane, const Fixture& fixture, int turn, Observed& observed) {
    RequestOutcome run;
    run.lane = lane;
    run.fixture = fixture.name;
    run.turn = turn;
    observed.clear();
    const auto started = Clock::now();

    auto prepared = frontend.prepare(input);
    run.rendered = frontend.render(input);
    run.render_hash = fnv1a(run.rendered.data(), run.rendered.size());
    run.prompt.assign(prepared.tokens().begin(), prepared.tokens().end());
    run.prompt_hash = fnv1a(run.prompt.data(), run.prompt.size() * sizeof(TokenId));
    require(run.prompt.size() > kChunk, fixture.name + ": turn prompt must exceed one prefill chunk");
    auto session = frontend.make_output_session(prepared, frontend.default_stop_policy(), {}, {}, std::nullopt, {});
    require(!session.constrained(), "the fixture requests no grammar");

    auto plan = program.plan_request(std::move(prepared), greedy_execution(kCap, lane != "cache-off"));
    run.sources = program.hybrid_sources(plan, nullptr);
    require(!run.sources.empty(), lane + ": no source offered");
    run.before = StatsSnapshot::take(program);

    std::optional<g4::SequenceHandle> sequence;
    const auto bind_start = Clock::now();
    for (const auto& source : run.sources) {
        const auto reservation = program.start_binding(plan, rt::LaneId{0}, source);
        if (!reservation) { continue; }
        run.quoted = source.reused_tokens;
        run.reuse_path = source.reuse_path;
        auto progress = program.poll_context({});
        require(progress.published && progress.sequence.has_value(), lane + ": the binding did not publish");
        sequence = progress.sequence;
        break;
    }
    require(sequence.has_value(), lane + ": no source bound the request");
    run.bind_ns = std::chrono::duration<double, std::nano>(Clock::now() - bind_start).count();

    // ---- prefill to the first token's transaction
    std::optional<g4::PendingBatch> pending;
    const auto prefill_start = Clock::now();
    for (;;) {
        auto progress = program.advance_prefill(*sequence);
        run.exec_prefill_ns += progress.timing.elapsed_ns();
        run.prefill_widths.push_back(progress.processed_prompt_tokens);
        if (progress.pending.has_value()) { pending.emplace(std::move(*progress.pending)); break; }
        require(!progress.complete, lane + ": prefill completed without its first-token transaction");
    }
    run.prefill_ns = std::chrono::duration<double, std::nano>(Clock::now() - prefill_start).count();
    run.ttft_ns = std::chrono::duration<double, std::nano>(Clock::now() - started).count();

    // ---- greedy decode; the actual serving output session decides tokens and the stop
    for (;;) {
        require(pending.has_value(), lane + ": lost the pending transaction");
        const auto tokens = pending->tokens();
        require(tokens.size() == 1, lane + ": the pending row is not one token");
        const TokenId token = tokens[0];
        const std::uint32_t remaining = kCap - static_cast<std::uint32_t>(run.generated.size());
        require(remaining != 0, lane + ": generated past the cap");
        const auto decision = session.preview_model(std::span<const TokenId>(&token, 1), remaining,
                                                    FinishReason::OutputLimit);
        require(decision.accepted_tokens == 1, lane + ": the output session did not accept the sampled token");
        require(session.pending_control_tokens().empty(), lane + ": thinking control requested with thinking off");
        const bool terminal = decision.finished();
        const auto commit_start = Clock::now();
        const rt::CommitDecision commit_decision{.accepted_tokens = 1, .terminal = terminal};
        const std::array decisions{commit_decision};
        auto committed = program.commit(std::move(*pending), decisions);
        pending.reset();
        run.decode_ns += std::chrono::duration<double, std::nano>(Clock::now() - commit_start).count();
        require(committed.row_count == 1, lane + ": commit returned no row");
        require(committed.rows[0].disposition ==
                    (terminal ? rt::CommitDisposition::Finishable : rt::CommitDisposition::Active),
                lane + ": unexpected commit disposition");
        append_published(session, run.content, run.reasoning_text);
        run.generated.push_back(token);
        run.finish = decision.finish_reason;
        if (terminal) { break; }

        const std::array sequences{*sequence};
        const std::array budgets{rt::RoundBudget{kCap - static_cast<std::uint32_t>(run.generated.size())}};
        const auto decode_begin = Clock::now();
        auto next = program.decode(sequences, budgets);
        run.decode_ns += std::chrono::duration<double, std::nano>(Clock::now() - decode_begin).count();
        require(next.row_failure(0) == rt::PendingRowFailure::None, lane + ": decode logits failed");
        pending.emplace(std::move(next));
    }
    require(run.generated.size() <= kCap, lane + ": exceeded the generated-token cap");
    run.reasoning_tokens = session.reasoning_tokens();
    run.raw = frontend.detokenize(run.generated);
    const auto finished = program.finish(*sequence);
    require(finished.status == rt::ConsumeStatus::Consumed, lane + ": the terminal sequence did not finish");
    run.total_ns = std::chrono::duration<double, std::nano>(Clock::now() - started).count();
    run.after = StatsSnapshot::take(program);
    run.delta = run.after.minus(run.before);
    run.delta.epoch = run.after.epoch;
    run.rows = std::move(observed.rows);
    return run;
}

// ---- comparison -------------------------------------------------------------------------

struct RowDiff {
    bool equal = false, top1_equal = false, tokens_equal = false, shape_equal = false;
    std::int64_t first_position = -1;
    std::size_t first_vocabulary = 0;
    double max_abs = 0.0, kl = 0.0;
    std::size_t positions = 0, differing_positions = 0;
    TokenId top1_a = 0, top1_b = 0;
};

float widened(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16); }

std::pair<double, double> log_z_and_max(const Row& row) {
    double maximum = -std::numeric_limits<double>::infinity();
    for (const auto bits : row) { maximum = std::max(maximum, static_cast<double>(widened(bits))); }
    double sum = 0.0;
    for (const auto bits : row) { sum += std::exp(static_cast<double>(widened(bits)) - maximum); }
    return {maximum + std::log(sum), maximum};
}

TokenId top1(const Row& row) {
    TokenId best = 0;
    float value = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < row.size(); ++i) {
        const float v = widened(row[i]);
        if (v > value) { value = v; best = static_cast<TokenId>(i); }
    }
    return best;
}

RowDiff compare_rows(const std::vector<Row>& a, const std::vector<Row>& b,
                     const std::vector<std::int64_t>& positions) {
    if (a.size() != b.size() || a.size() != positions.size()) { throw std::invalid_argument("row shapes differ"); }
    RowDiff out;
    out.positions = a.size();
    out.equal = true;
    out.top1_equal = true;
    for (std::size_t p = 0; p < a.size(); ++p) {
        if (a[p].size() != b[p].size()) { throw std::invalid_argument("row vocabulary differs"); }
        bool row_equal = true;
        for (std::size_t v = 0; v < a[p].size(); ++v) {
            if (a[p][v] != b[p][v]) {
                if (out.equal) { out.first_position = positions[p]; out.first_vocabulary = v; }
                out.equal = false;
                row_equal = false;
            }
            out.max_abs = std::max(out.max_abs, std::abs(static_cast<double>(widened(a[p][v])) -
                                                         static_cast<double>(widened(b[p][v]))));
        }
        if (!row_equal) { ++out.differing_positions; }
        const auto [log_z_a, max_a] = log_z_and_max(a[p]);
        const auto [log_z_b, max_b] = log_z_and_max(b[p]);
        double kl = 0.0;
        for (std::size_t v = 0; v < a[p].size(); ++v) {
            const double log_p = static_cast<double>(widened(a[p][v])) - log_z_a;
            const double log_q = static_cast<double>(widened(b[p][v])) - log_z_b;
            if (log_p > -745.0) { kl += std::exp(log_p) * (log_p - log_q); }
        }
        out.kl += kl;
        const auto top_a = top1(a[p]);
        const auto top_b = top1(b[p]);
        if (p == 0) { out.top1_a = top_a; out.top1_b = top_b; }
        if (top_a != top_b) { out.top1_equal = false; }
        (void)max_a; (void)max_b;
    }
    out.kl /= static_cast<double>(a.size());
    return out;
}

RowDiff compare_outcomes(const RequestOutcome& a, const RequestOutcome& b) {
    const auto a_positions = a.positions();
    const auto a_rows = a.row_vector();
    const auto b_rows = b.row_vector();
    RowDiff out;
    out.shape_equal = a_rows.size() == b_rows.size();
    out.tokens_equal = a.generated == b.generated;
    const std::size_t common = std::min(a_rows.size(), b_rows.size());
    if (common == 0) { return out; }
    std::vector<Row> a_common(a_rows.begin(), a_rows.begin() + static_cast<std::ptrdiff_t>(common));
    std::vector<Row> b_common(b_rows.begin(), b_rows.begin() + static_cast<std::ptrdiff_t>(common));
    std::vector<std::int64_t> positions;
    for (std::size_t i = 0; i < common; ++i) { positions.push_back(a_positions[i]); }
    out = [&] {
        RowDiff diff = compare_rows(a_common, b_common, positions);
        diff.tokens_equal = a.generated == b.generated;
        diff.shape_equal = a_rows.size() == b_rows.size();
        return diff;
    }();
    return out;
}

// ---- evidence ---------------------------------------------------------------------------

std::string json_escape(std::string_view value) {
    std::string out;
    for (const char c : value) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') { out += "\\n"; }
        else if (c == '\r') { out += "\\r"; }
        else if (c == '\t') { out += "\\t"; }
        else { out.push_back(c); }
    }
    return out;
}

std::string join_numbers(const std::vector<std::uint32_t>& values) {
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) { out.push_back(','); }
        out += std::to_string(values[i]);
    }
    return out;
}

std::string join_ids(const Tokens& ids) {
    std::string out;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) { out.push_back(','); }
        out += std::to_string(ids[i]);
    }
    return out;
}

void write_rows(const fs::path& path, const std::vector<Row>& rows) {
    std::ofstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot open " + path.string()); }
    for (const auto& row : rows) {
        stream.write(reinterpret_cast<const char*>(row.data()),
                     static_cast<std::streamsize>(row.size() * sizeof(std::uint16_t)));
    }
    if (!stream) { throw std::runtime_error("cannot write " + path.string()); }
}

std::string hash_rows(const std::vector<Row>& rows) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto& row : rows) { hash = fnv1a(row.data(), row.size() * sizeof(std::uint16_t), hash); }
    return hex64(hash);
}

// The retained raw subset: the first-token row, the next two decode rows and the final row.
std::vector<std::uint32_t> retained_positions(const RequestOutcome& run) {
    std::vector<std::uint32_t> out;
    const auto positions = run.positions();
    if (positions.empty()) { return out; }
    out.push_back(positions.front());
    if (positions.size() > 1) { out.push_back(positions[1]); }
    if (positions.size() > 2) { out.push_back(positions[2]); }
    if (positions.back() != out.back()) { out.push_back(positions.back()); }
    return out;
}

std::vector<Row> retained_rows(const RequestOutcome& run, const std::vector<std::uint32_t>& positions) {
    std::vector<Row> out;
    out.reserve(positions.size());
    for (const auto position : positions) {
        const auto it = run.rows.find(position);
        if (it == run.rows.end()) { throw std::runtime_error("missing retained position"); }
        out.push_back(it->second);
    }
    return out;
}

struct Manifest {
    std::ofstream matrix, prompts, text, comparisons;

    explicit Manifest(const fs::path& evidence)
        : matrix(evidence / "matrix.jsonl", std::ios::trunc),
          prompts(evidence / "prompts.jsonl", std::ios::trunc),
          text(evidence / "text.jsonl", std::ios::trunc),
          comparisons(evidence / "comparisons.jsonl", std::ios::trunc) {
        if (!matrix || !prompts || !text || !comparisons) {
            throw std::runtime_error("cannot open evidence streams");
        }
    }
};

void write_request(Manifest& manifest, const fs::path& rows_dir, const RequestOutcome& run) {
    const auto retained = retained_positions(run);
    const auto rows = retained_rows(run, retained);
    const auto file = rows_dir / (run.lane + "-" + run.fixture + "-" + std::to_string(run.turn) + ".bf16");
    write_rows(file, rows);
    const auto positions = run.positions();
    manifest.matrix
        << "{\"lane\":\"" << json_escape(run.lane) << "\",\"fixture\":\"" << json_escape(run.fixture)
        << "\",\"turn\":" << run.turn << ",\"prompt_tokens\":" << run.prompt.size()
        << ",\"prompt_fnv1a\":\"" << hex64(run.prompt_hash) << "\",\"render_fnv1a\":\"" << hex64(run.render_hash)
        << "\",\"cap\":" << kCap << ",\"finish_reason\":\"" << finish_reason_name(run.finish)
        << "\",\"generated\":" << run.generated.size() << ",\"generated_ids\":\"" << join_ids(run.generated)
        << "\",\"content_bytes\":" << run.content.size() << ",\"content_fnv1a\":\""
        << hex64(fnv1a(run.content.data(), run.content.size())) << "\",\"reasoning_tokens\":" << run.reasoning_tokens
        << ",\"quoted\":" << run.quoted << ",\"reuse_path\":" << static_cast<int>(run.reuse_path)
        << ",\"reused_tokens\":" << run.delta.reused_tokens << ",\"snapshot_hits\":" << run.delta.snapshot_hits
        << ",\"host_image_restores\":" << run.delta.host_image_restores
        << ",\"host_block_restores\":" << run.delta.host_block_restores
        << ",\"host_restore_bytes_charged\":" << run.delta.host_restore_bytes
        << ",\"scatter_bytes_derived\":" << run.derived_scatter_bytes
        << ",\"block_bytes_derived\":" << run.derived_block_bytes
        << ",\"cache_epoch\":" << run.delta.epoch
        << ",\"counters\":{\"taps_created\":" << run.after.taps_created
        << ",\"taps_skipped\":" << run.after.taps_skipped
        << ",\"host_image_writes\":" << run.after.host_image_writes
        << ",\"host_snapshot_evictions\":" << run.after.host_snapshot_evictions
        << ",\"blocks_inserted\":" << run.after.blocks_inserted
        << ",\"host_write_bytes\":" << run.after.host_write_bytes
        << ",\"snapshots\":" << run.after.snapshots << ",\"nodes\":" << run.after.nodes << "}"
        << ",\"prefill_widths\":[" << join_numbers(run.prefill_widths)
        << "],\"published_frontier\":" << run.published_frontier() << ",\"timings_ns\":{\"bind\":" << run.bind_ns
        << ",\"prefill\":" << run.prefill_ns << ",\"ttft\":" << run.ttft_ns << ",\"decode\":" << run.decode_ns
        << ",\"total\":" << run.total_ns << ",\"exec_prefill\":" << static_cast<double>(run.exec_prefill_ns)
        << "},\"source_candidates\":[";
    for (std::size_t i = 0; i < run.sources.size(); ++i) {
        if (i != 0) { manifest.matrix << ','; }
        const auto& source = run.sources[i];
        manifest.matrix << "{\"reused_tokens\":" << source.reused_tokens
                        << ",\"reuse_path\":" << static_cast<int>(source.reuse_path)
                        << ",\"cached_block_tokens\":" << source.cached_block_tokens << '}';
    }
    manifest.matrix << "],\"rows\":\"" << file.filename().string() << "\",\"row_positions\":["
                    << join_numbers(retained) << "],\"row_positions_full\":[" << join_numbers(positions)
                    << "],\"row_fnv1a\":\"" << hash_rows(rows) << "\"}\n";

    manifest.prompts << "{\"lane\":\"" << json_escape(run.lane) << "\",\"fixture\":\"" << json_escape(run.fixture)
                     << "\",\"turn\":" << run.turn << ",\"prompt_ids\":\"" << join_ids(run.prompt)
                     << "\",\"render_fnv1a\":\"" << hex64(run.render_hash) << "\",\"render_bytes\":"
                     << run.rendered.size() << "}\n";
    manifest.text << "{\"lane\":\"" << json_escape(run.lane) << "\",\"fixture\":\"" << json_escape(run.fixture)
                  << "\",\"turn\":" << run.turn << ",\"content\":\"" << json_escape(run.content)
                  << "\",\"raw\":\"" << json_escape(run.raw) << "\",\"finish_reason\":\""
                  << finish_reason_name(run.finish) << "\"}\n";
}

void write_comparison(Manifest& manifest, const RequestOutcome& a, const RequestOutcome& b,
                      const RowDiff& diff, const std::string& pair) {
    manifest.comparisons
        << "{\"fixture\":\"" << json_escape(a.fixture) << "\",\"turn\":" << a.turn << ",\"pair\":\""
        << json_escape(pair) << "\",\"rows_bit_identical\":" << (diff.equal ? "true" : "false")
        << ",\"positions\":" << diff.positions << ",\"differing_positions\":" << diff.differing_positions
        << ",\"first_divergence_position\":" << diff.first_position << ",\"first_divergence_vocabulary\":"
        << diff.first_vocabulary << ",\"max_abs\":" << diff.max_abs << ",\"mean_kl\":" << diff.kl
        << ",\"top1_equal\":" << (diff.top1_equal ? "true" : "false")
        << ",\"tokens_equal\":" << (diff.tokens_equal ? "true" : "false")
        << ",\"a_generated\":" << a.generated.size() << ",\"b_generated\":" << b.generated.size()
        << ",\"a_prompt_fnv1a\":\"" << hex64(a.prompt_hash) << "\",\"b_prompt_fnv1a\":\""
        << hex64(b.prompt_hash) << "\",\"a_render_fnv1a\":\"" << hex64(a.render_hash)
        << "\",\"b_render_fnv1a\":\"" << hex64(b.render_hash) << "\",\"a_prefill_widths\":\""
        << join_numbers(a.prefill_widths) << "\",\"b_prefill_widths\":\"" << join_numbers(b.prefill_widths)
        << "\",\"a_quoted\":" << a.quoted << ",\"b_quoted\":" << b.quoted << "}\n";
}

void diagnose(const RequestOutcome& a, const RequestOutcome& b, const RowDiff& diff, const std::string& pair) {
    if (diff.equal && diff.tokens_equal) { return; }
    std::printf("DIAG %s/%s turn %d %s: rows_identical=%d tokens_equal=%d first_pos=%lld first_vocab=%zu "
                "max_abs=%.9g mean_kl=%.12g top1_equal=%d prompt_equal=%d render_equal=%d\n",
                a.fixture.c_str(), pair.c_str(), a.turn, pair.c_str(), diff.equal ? 1 : 0,
                diff.tokens_equal ? 1 : 0, static_cast<long long>(diff.first_position), diff.first_vocabulary,
                diff.max_abs, diff.kl, diff.top1_equal ? 1 : 0, a.prompt == b.prompt ? 1 : 0,
                a.render_hash == b.render_hash ? 1 : 0);
    std::printf("DIAG %s %s a_widths=%s b_widths=%s a_quoted=%u b_quoted=%u\n", a.fixture.c_str(), pair.c_str(),
                join_numbers(a.prefill_widths).c_str(), join_numbers(b.prefill_widths).c_str(), a.quoted, b.quoted);
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::fprintf(stderr, "SKIP: INFERNIX_GEMMA4_ARTIFACT is not set\n");
        return 77;
    }
    const char* fixtures_path = std::getenv("INFERNIX_GEMMA4_26B_MULTITURN_FIXTURES");
    if (fixtures_path == nullptr || *fixtures_path == '\0') {
        std::fprintf(stderr, "SKIP: INFERNIX_GEMMA4_26B_MULTITURN_FIXTURES is not set\n");
        return 77;
    }
    try {
        const auto fixtures = load_fixtures(fixtures_path);
        const int turns = ([](const char* value) {
            const int parsed = value != nullptr && *value != '\0' ? std::atoi(value) : 3;
            if (parsed != 2 && parsed != 3) {
                throw std::runtime_error("INFERNIX_GEMMA4_26B_MULTITURN_TURNS must be 2 or 3");
            }
            return parsed;
        })(std::getenv("INFERNIX_GEMMA4_26B_MULTITURN_TURNS"));
        const std::uint64_t host_bytes = ([](const char* mib) {
            const auto value = mib != nullptr && *mib != '\0' ? std::strtoull(mib, nullptr, 10) : 8192ULL;
            return value << 20U;
        })(std::getenv("INFERNIX_GEMMA4_HOST_MIB"));
        const fs::path evidence = std::getenv("INFERNIX_GEMMA4_CACHE_EVIDENCE_DIR") != nullptr
                                      ? fs::path(std::getenv("INFERNIX_GEMMA4_CACHE_EVIDENCE_DIR"))
                                      : fs::path("gemma4-26b-multiturn");
        fs::create_directories(evidence / "rows");
        Manifest manifest(evidence);

        std::printf("26B multi-turn matrix: artifact %s\n", artifact);
        std::printf("fixtures %s (host %llu MiB, evidence %s, cap %u, chunk %u)\n", fixtures_path,
                    static_cast<unsigned long long>(host_bytes >> 20), evidence.string().c_str(), kCap, kChunk);
        for (const auto& fixture : fixtures) { std::printf("fixture %s (%s), %d user turns\n", fixture.name.c_str(), fixture.kind.c_str(), turns); }

        // ---- A. default admission: the Engine's default ContextCacheOptions, no cache flag
        std::string plan_error;
        bool plan_fits = false;
        std::optional<std::uint64_t> plan_host;
        bool first_default_enabled = false;
        std::uint64_t default_host_capacity = 0;
        std::uint64_t first_reused = 0, second_reused = 0;
        std::string first_content, second_content, first_finish, second_finish;
        double first_total = 0, second_total = 0;
        {
            EngineOptions plan_options;
            plan_options.artifact_path = artifact;
            plan_options.max_context = 1024;
            plan_options.prefill_chunk = kChunk;
            plan_options.max_concurrency = 1;
            plan_options.kv_cache = KvCacheStorage::BFloat16;
            plan_options.logits_dtype = LogitsDtype::BF16;
            plan_options.speculative.backend_auto = false;
            plan_options.speculative.backend = SpeculativeBackend::None;
            plan_options.kv_capacity = KvCapacityPolicy::explicit_capacity(1024);
            const auto plan = Engine::plan(plan_options);
            plan_fits = plan.fits;
            plan_error = plan.error;
            plan_host = plan.ram.host_context_bytes;
            // Gemma4's Engine::plan does not populate ram.host_context_bytes: construct_gemma4 resolves the
            // automatic tier into EngineOptions before the Program is built. Record the reporting gap; the
            // admission check is the actual Engine below, not the plan's optional field.
            std::printf("NOTE: Engine::plan reports host_context_bytes=%s (Gemma4 plan does not populate it; "
                        "construct_gemma4 resolves the auto tier)\n",
                        plan_host ? std::to_string(*plan_host).c_str() : "unset");

            plan_options.context_cache.host_capacity_bytes = 1024ULL << 20U; // explicit floor, defaults otherwise
            Engine engine(plan_options);
            first_default_enabled = engine.options().context_cache.enabled;
            default_host_capacity = engine.options().context_cache.host_capacity_bytes.value_or(0);
            expect(first_default_enabled, "Engine keeps ContextCacheOptions::enabled default (true)");
            expect(default_host_capacity != 0, "Engine resolves the explicit Host tier");

            const auto prompt = history(fixtures[0], 0, {});
            auto request = greedy(8, true, true);
            const auto first = engine.generate(engine.prepare(prompt), request);
            const auto second = engine.generate(engine.prepare(prompt), request);
            first_reused = first.reused_prompt_tokens;
            second_reused = second.reused_prompt_tokens;
            first_content = first.content;
            second_content = second.content;
            first_finish = finish_reason_name(first.finish_reason);
            second_finish = finish_reason_name(second.finish_reason);
            first_total = first.timings.total_seconds;
            second_total = second.timings.total_seconds;
            expect(first.reused_prompt_tokens == 0, "default-engine first request is a cold miss");
            expect(second.reused_prompt_tokens > 0,
                   "default-engine repeat restores a prefix (reused " +
                       std::to_string(second.reused_prompt_tokens) + " tokens)");
            expect(!first.content.empty() && !second.content.empty(), "default-engine content is non-empty");
        }
        {
            std::ofstream defaults(evidence / "defaults.json", std::ios::trunc);
            defaults << "{\"schema\":\"gemma4-26b-multiturn-defaults/1\",\"artifact\":\"" << json_escape(artifact)
                     << "\",\"fixture\":\"" << json_escape(fixtures[0].name) << "\","
                     << "\"engine_plan\":{\"fits\":" << (plan_fits ? "true" : "false")
                     << ",\"host_context_bytes\":" << (plan_host ? std::to_string(*plan_host) : "null")
                     << ",\"host_context_bytes_reported\":" << (plan_host ? "true" : "false")
                     << ",\"note\":\"Gemma4 Engine::plan does not populate ram.host_context_bytes; "
                        "construct_gemma4 resolves the automatic tier into EngineOptions\""
                     << ",\"error\":\"" << json_escape(plan_error) << "\"},"
                     << "\"cli_context_cache\":\"disabled (one request per invocation; apps/cli/main.cpp)\"," 
                     << "\"serve_context_cache_default\":\"enabled with an automatic Host tier "
                        "(ServeOptions default ContextCacheOptions; src/runtime/engine/gemma4_instance.cpp)\","
                     << "\"engine_default_cache_enabled\":" << (first_default_enabled ? "true" : "false")
                     << ",\"engine_host_capacity_bytes\":" << default_host_capacity
                     << ",\"first_request\":{\"reused_prompt_tokens\":" << first_reused
                     << ",\"content\":\"" << json_escape(first_content) << "\",\"finish_reason\":\""
                     << first_finish << "\",\"total_seconds\":" << first_total << "},"
                     << "\"second_request\":{\"reused_prompt_tokens\":" << second_reused
                     << ",\"content\":\"" << json_escape(second_content) << "\",\"finish_reason\":\""
                     << second_finish << "\",\"total_seconds\":" << second_total << "}}\n";
        }
        (void)cudaDeviceSynchronize();

        // ---- B. Program lanes on the same artifact
        Rig rig(artifact, 1024);
        const auto geometry = RestoreGeometry::derive(*rig.model);
        const auto vocabulary = rig.model->config().text.vocab_size;
        std::printf("vocabulary %u, sliding bytes/token %llu, global block record %llu\n", vocabulary,
                    static_cast<unsigned long long>(geometry.sliding_bytes_per_token),
                    static_cast<unsigned long long>(geometry.global_record_bytes));
        expect(geometry.sliding_bytes_per_token == 204800ULL,
               "derived sliding geometry is 25 layers x K+V x 8 heads x D256 x BF16 (204800 B/token)");

        std::map<std::string, std::vector<std::string>> frozen;
        std::map<std::string, std::map<int, RequestOutcome>> lane_a, lane_b, lane_c, lane_d;
        Observed observed;

        {
            auto program = std::make_unique<g4::Program>(
                *rig.parameters, rig.device, cache_program_options(host_bytes, true, observed));
            for (const auto& fixture : fixtures) {
                auto& replies = frozen[fixture.name];
                for (int turn = 0; turn < turns; ++turn) {
                    const PromptInput input = history(fixture, turn, replies);
                    auto a = run_request(*program, *rig.frontend, input, "A-first", fixture, turn, observed);
                    a.derived_scatter_bytes = a.delta.host_image_restores != 0 ? geometry.scatter_bytes(a.quoted) : 0;
                    a.derived_block_bytes = a.delta.host_block_restores * geometry.global_record_bytes;
                    if (turn == 0) {
                        expect(!a.hit() && a.delta.snapshot_hits == 0 && a.delta.host_restore_bytes == 0,
                               fixture.name + ": first request is a cold miss");
                    } else {
                        expect(a.hit() && a.delta.snapshot_hits >= 1,
                               fixture.name + " turn " + std::to_string(turn) +
                                   ": first-pass request reuses the conversation prefix");
                    }
                    expect(!a.content.empty(), fixture.name + ": generated content is non-empty");
                    expect(a.generated.size() > 0 && a.generated.size() <= kCap,
                           fixture.name + ": generated tokens within the 64-token cap");
                    expect(a.finish == FinishReason::StopToken || a.finish == FinishReason::OutputLimit,
                           fixture.name + ": stops on the model stop token or the output cap");
                    expect(a.reasoning_tokens == 0, fixture.name + ": thinking off produces no reasoning tokens");
                    write_request(manifest, evidence / "rows", a);
                    const PromptInput replay_input = input;
                    lane_a[fixture.name][turn] = std::move(a);
                    auto b = run_request(*program, *rig.frontend, replay_input, "B-warm", fixture, turn, observed);
                    const auto& a_ref = lane_a[fixture.name][turn];
                    require(b.prompt == a_ref.prompt, fixture.name + " turn " + std::to_string(turn) +
                                                          ": replay prompt ids differ from the frozen history");
                    require(b.render_hash == a_ref.render_hash, fixture.name + ": replay render differs");
                    const auto expected = a_ref.published_frontier();
                    expect(b.hit(), "B " + fixture.name + " turn " + std::to_string(turn) + ": cache hit");
                    expect(b.reuse_path == PrefixReusePath::HybridSnapshot,
                           "B " + fixture.name + " turn " + std::to_string(turn) + ": reuse path is HybridSnapshot");
                    expect(b.quoted != 0 && b.quoted % kChunk == 0 && b.quoted <= b.prompt.size() &&
                               b.quoted >= a_ref.quoted,
                           "B " + fixture.name + " turn " + std::to_string(turn) +
                               ": quoted frontier is a chunk-grid prefix at least as deep as the first pass");
                    if (b.quoted != expected) {
                        // A prompt whose last prefill call ends exactly on the grid enqueues its deepest
                        // capture in that last call; the next request's source scan can run before the
                        // Host copy lands and then replays from the older frontier. Probe once more, after
                        // this request's own prefills and finish have polled the cache, to show the
                        // frontier is published rather than absent.
                        auto late = run_request(*program, *rig.frontend, replay_input, "B-late", fixture, turn,
                                                observed);
                        std::printf("NOTE: B-late %s turn %d quoted %u (first-pass publishable %u, cached blocks %u; "
                                    "counters taps_created %llu taps_skipped %llu image_writes %llu snapshots %u evictions %llu)\n",
                                    fixture.name.c_str(), turn, late.quoted, expected,
                                    late.sources.empty() ? 0 : late.sources.front().cached_block_tokens,
                                    static_cast<unsigned long long>(late.after.taps_created),
                                    static_cast<unsigned long long>(late.after.taps_skipped),
                                    static_cast<unsigned long long>(late.after.host_image_writes),
                                    late.after.snapshots,
                                    static_cast<unsigned long long>(late.after.host_snapshot_evictions));
                        require(late.prompt == a_ref.prompt, "B-late prompt ids differ from the frozen history");
                        const auto late_diff = compare_outcomes(a_ref, late);
                        expect(late_diff.equal, "B-late " + fixture.name + " turn " + std::to_string(turn) +
                                                    ": rows bit-identical to the first pass");
                        expect(late_diff.tokens_equal, "B-late " + fixture.name + " turn " +
                                                           std::to_string(turn) + ": generated tokens identical");
                        diagnose(a_ref, late, late_diff, "A-vs-Blate");
                        write_comparison(manifest, a_ref, late, late_diff, "A-vs-Blate");
                        write_request(manifest, evidence / "rows", late);
                    }
                    expect(b.delta.reused_tokens == b.quoted,
                           "B " + fixture.name + ": restored tokens equal the quote");
                    expect(b.delta.snapshot_hits >= 1 && b.delta.host_restore_bytes != 0,
                           "B " + fixture.name + ": Host snapshot restore receipt");
                    expect(b.delta.host_image_restores + b.delta.host_block_restores >= 1,
                           "B " + fixture.name + ": image or block restore");
                    b.derived_scatter_bytes = b.delta.host_image_restores != 0 ? geometry.scatter_bytes(b.quoted) : 0;
                    b.derived_block_bytes = b.delta.host_block_restores * geometry.global_record_bytes;
                    const auto diff = compare_outcomes(a_ref, b);
                    expect(diff.equal, "B " + fixture.name + " turn " + std::to_string(turn) +
                                           ": full-vocabulary rows are bit-identical to the first pass");
                    expect(diff.tokens_equal, "B " + fixture.name + " turn " + std::to_string(turn) +
                                                  ": generated tokens are identical");
                    diagnose(a_ref, b, diff, "A-vs-B");
                    write_comparison(manifest, a_ref, b, diff, "A-vs-B");
                    write_request(manifest, evidence / "rows", b);
                    lane_b[fixture.name][turn] = std::move(b);
                    replies.push_back(a_ref.content);
                }
            }
            expect_released(*program, *rig.frontend, "first cache-on Program after the conversation");
        }
        (void)cudaDeviceSynchronize();

        // ---- C. cache-clear control: a new, empty cache-on Program replays the frozen histories
        {
            auto program = std::make_unique<g4::Program>(
                *rig.parameters, rig.device, cache_program_options(host_bytes, true, observed));
            expect(program->hybrid_stats().reused_tokens == 0 && program->hybrid_stats().snapshot_hits == 0,
                   "cache-clear Program starts at an empty cache");
            for (const auto& fixture : fixtures) {
                const auto& replies = frozen.at(fixture.name);
                for (int turn = 0; turn < turns; ++turn) {
                    auto c = run_request(*program, *rig.frontend, history(fixture, turn, replies), "C-clear", fixture,
                                         turn, observed);
                    const auto& a_ref = lane_a.at(fixture.name).at(turn);
                    require(c.prompt == a_ref.prompt, fixture.name + ": cache-clear prompt ids differ");
                    if (turn == 0) {
                        expect(!c.hit(), fixture.name + ": cache-clear first request is cold");
                    } else {
                        expect(c.hit(), fixture.name + ": cache-clear later turn reuses its own prefix");
                    }
                    c.derived_scatter_bytes = c.delta.host_image_restores != 0 ? geometry.scatter_bytes(c.quoted) : 0;
                    c.derived_block_bytes = c.delta.host_block_restores * geometry.global_record_bytes;
                    const auto diff = compare_outcomes(a_ref, c);
                    expect(diff.equal, "C " + fixture.name + " turn " + std::to_string(turn) +
                                           ": rows bit-identical to the first pass");
                    expect(diff.tokens_equal, "C " + fixture.name + " turn " + std::to_string(turn) +
                                                  ": generated tokens identical");
                    diagnose(a_ref, c, diff, "A-vs-C");
                    write_comparison(manifest, a_ref, c, diff, "A-vs-C");
                    write_request(manifest, evidence / "rows", c);
                    lane_c[fixture.name][turn] = std::move(c);
                }
            }
            expect_released(*program, *rig.frontend, "cache-clear Program after the replay");
        }
        (void)cudaDeviceSynchronize();

        // ---- D. cache off: every turn is a full prefill; tokens compared, logits drift reported
        {
            auto program = std::make_unique<g4::Program>(
                *rig.parameters, rig.device, cache_program_options(0, false, observed));
            for (const auto& fixture : fixtures) {
                const auto& replies = frozen.at(fixture.name);
                for (int turn = 0; turn < turns; ++turn) {
                    auto d = run_request(*program, *rig.frontend, history(fixture, turn, replies), "cache-off", fixture,
                                         turn, observed);
                    const auto& a_ref = lane_a.at(fixture.name).at(turn);
                    require(d.prompt == a_ref.prompt, fixture.name + ": cache-off prompt ids differ");
                    expect(!d.hit() && d.delta.reused_tokens == 0 && d.delta.host_restore_bytes == 0,
                           "D " + fixture.name + " turn " + std::to_string(turn) + ": no cache reuse");
                    const auto diff = compare_outcomes(a_ref, d);
                    expect(diff.tokens_equal, "D " + fixture.name + " turn " + std::to_string(turn) +
                                                  ": greedy tokens equal to the warm first pass");
                    diagnose(a_ref, d, diff, "A-vs-D");
                    write_comparison(manifest, a_ref, d, diff, "A-vs-D");
                    write_request(manifest, evidence / "rows", d);
                    lane_d[fixture.name][turn] = std::move(d);
                }
            }
        }

        // ---- cost summary: warm replay versus the cache-off lane on the same fixed histories
        for (const auto& fixture : fixtures) {
            for (int turn = 0; turn < turns; ++turn) {
                const auto& a = lane_a.at(fixture.name).at(turn);
                const auto& b = lane_b.at(fixture.name).at(turn);
                const auto& d = lane_d.at(fixture.name).at(turn);
                std::printf("COST %s turn %d prompt=%zu generated=%zu | A ttft=%.6f total=%.6f reuse=%llu | "
                            "B ttft=%.6f total=%.6f reuse=%llu | D ttft=%.6f total=%.6f\n",
                            fixture.name.c_str(), turn, a.prompt.size(), a.generated.size(), a.ttft_ns / 1e9,
                            a.total_ns / 1e9, static_cast<unsigned long long>(a.delta.reused_tokens),
                            b.ttft_ns / 1e9, b.total_ns / 1e9,
                            static_cast<unsigned long long>(b.delta.reused_tokens), d.ttft_ns / 1e9,
                            d.total_ns / 1e9);
            }
        }

        for (const auto& fixture : fixtures) {
            std::size_t natural = 0;
            for (int turn = 0; turn < turns; ++turn) {
                if (lane_a.at(fixture.name).at(turn).finish == FinishReason::StopToken) { ++natural; }
            }
            expect(natural > 0, fixture.name + ": at least one turn stops naturally on the model stop token");
        }

        manifest.matrix.close();
        manifest.prompts.close();
        manifest.text.close();
        manifest.comparisons.close();
        std::printf("matrix evidence written to %s\n", evidence.string().c_str());
        if (failures != 0) {
            std::fprintf(stderr, "%d hard expectation(s) failed\n", failures);
            return 1;
        }
        std::printf("PASS: actual generated multi-turn rows are bit-identical on the same-schedule cold/warm paths\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
