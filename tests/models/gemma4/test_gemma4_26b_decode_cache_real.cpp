// Real Google Gemma 4 26B-A4B text artifact: incremental decode and prefix-cache reuse on the four
// frozen representative-fidelity pilot windows, plus a derived sliding-boundary control.
//
// INFERNIX_GEMMA4_ARTIFACT selects the inherited q4_g64 text artifact (absent: skip, 77).
// INFERNIX_GEMMA4_26B_CACHE_INPUTS names the matrix TSV produced from the frozen pilot windows
// (name, comma-separated 32 ids, first_target, comma-separated targets); absent: skip, 77.
// INFERNIX_GEMMA4_CACHE_EVIDENCE_DIR names the directory for the raw BF16 rows and matrix JSONL.
// INFERNIX_GEMMA4_HOST_MIB sizes the prefix cache's Host tier (default 4096).
//
// The schedules under test, per frozen window (ids[0..32), first target 24):
//   batched       causal_score, one prefill of tokens[0..31), eight scored columns (the pilot route)
//   incremental   causal_score, prefill tokens[0..24), then one-teacher-forced-token forwards
//   cache-cold    serving Program, prompt ids[0..24), forced single-token decode of ids[24..32)
//   cache-warm    the same request again: the cache must restore a shared prefix, then continue
//   cache-fresh   the same request on a new Program (empty cache): the cache-clear repeat
//   negative      one prompt token changed inside the shared prefix: no hit, cold arithmetic
//
// The cache Program runs with prefill_chunk 16 and the reproducible (no free-cache-resume) route so a
// restored request's remaining calls have the exact width and positions of the cold prefill's calls.
// Under that schedule cold/warm rows must be bit-identical; a difference is a state-restoration
// defect, not a numerical-quality statement. Batched/incremental rows are compared as distributions
// and are never required to be bit-identical: their GEMM trees differ.
//
// The boundary cells use a deterministic derived sequence (the four frozen id vectors repeated) at
// lengths 1023/1024/1025, explicitly labelled synthetic; no HF corpus/target claim is made there.
// The boundary Program uses prefill_chunk 128, where cold and restored calls again share width and
// positions (restore 896 for 1023/1024, 1024 for 1025).

#include "prefix_real_support.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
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

struct Window {
    std::string name;
    Tokens ids;
    std::uint32_t first_target = 0;
    Tokens targets;
};

struct Inputs {
    std::vector<Window> windows;
    std::uint32_t vocabulary = 0;
};

Tokens parse_ids(std::string_view text) {
    Tokens out;
    while (!text.empty()) {
        const auto comma = text.find(',');
        const auto part = text.substr(0, comma);
        if (part.empty()) { throw std::runtime_error("empty token id in matrix inputs"); }
        out.push_back(static_cast<TokenId>(std::stoul(std::string(part))));
        if (comma == std::string_view::npos) { break; }
        text.remove_prefix(comma + 1);
    }
    return out;
}

Inputs load_inputs(const char* path) {
    std::ifstream stream(path);
    if (!stream) { throw std::runtime_error(std::string("cannot open matrix inputs: ") + path); }
    Inputs out;
    std::string line;
    while (std::getline(stream, line)) {
        if (line.empty() || line[0] == '#') { continue; }
        std::array<std::string, 4> field;
        std::size_t at = 0;
        for (std::size_t i = 0; i < field.size(); ++i) {
            const auto tab = line.find('\t', at);
            if (i + 1 == field.size()) {
                field[i] = line.substr(at);
            } else {
                if (tab == std::string::npos) { throw std::runtime_error("matrix input has too few fields"); }
                field[i] = line.substr(at, tab - at);
                at = tab + 1;
            }
        }
        Window window;
        window.name = field[0];
        window.ids = parse_ids(field[1]);
        if (window.ids.size() != 32) { throw std::runtime_error(window.name + ": input window is not 32 tokens"); }
        window.first_target = static_cast<std::uint32_t>(std::stoul(field[2]));
        if (window.first_target != 24) {
            throw std::runtime_error(window.name + ": unexpected first_target (not the frozen 24)");
        }
        window.targets = parse_ids(field[3]);
        if (window.targets.size() != 8) { throw std::runtime_error(window.name + ": expected eight frozen targets"); }
        for (std::size_t i = 0; i < window.targets.size(); ++i) {
            if (window.targets[i] != window.ids[window.first_target + i]) {
                throw std::runtime_error(window.name + ": target does not equal its input token");
            }
        }
        out.windows.push_back(std::move(window));
    }
    if (out.windows.size() != 4) { throw std::runtime_error("matrix inputs must hold four pilot windows"); }
    return out;
}

// ---- observed BF16 logits ---------------------------------------------------------------

struct Observed {
    std::map<std::uint32_t, Row> rows; // absolute predictor position -> one vocabulary of BF16 bits
    std::uint32_t vocabulary = 0;

    void clear() { rows.clear(); }
};

void install_observer(g4::ProgramOptions& options, Observed& observed) {
    options.logits_observer = [&observed](std::uint32_t first, std::uint32_t width,
                                          std::span<const std::uint16_t> values) {
        if (width != 1) { throw std::runtime_error("logits observer expected a single column"); }
        if (observed.vocabulary == 0) { observed.vocabulary = static_cast<std::uint32_t>(values.size()); }
        if (values.size() != observed.vocabulary) { throw std::runtime_error("logits observer vocabulary changed"); }
        if (observed.rows.contains(first)) { throw std::runtime_error("logits observer saw a duplicate position"); }
        observed.rows.emplace(first, Row(values.begin(), values.end()));
    };
}

// Forced single-token continuation through the public sampler mask: exactly one legal token.
struct Forced final : rt::TokenMaskProvider {
    TokenId token = 0;

    [[nodiscard]] bool constrained(std::size_t row) const noexcept override { return row == 0; }
    [[nodiscard]] rt::MaskFill fill(std::size_t, std::span<const TokenId>, std::span<std::uint32_t> words,
                                     std::span<const std::uint32_t*>) override {
        std::fill(words.begin(), words.end(), 0U);
        const auto index = static_cast<std::size_t>(token);
        if (index / 32 >= words.size()) { return {.dead = 1}; } // the forced token is outside the mask
        words[index / 32] |= (1U << (index % 32));
        return {};
    }
    void uploaded(std::size_t, std::size_t) noexcept override {}
};

// ---- cache run --------------------------------------------------------------------------

struct StatsSnapshot {
    std::uint64_t reused_tokens = 0;
    std::uint64_t snapshot_hits = 0;
    std::uint64_t host_image_restores = 0;
    std::uint64_t host_block_restores = 0;
    std::uint64_t host_restore_bytes = 0;
    std::uint64_t epoch = 0;

    static StatsSnapshot take(const g4::Program& program) {
        const auto stats = program.hybrid_stats();
        return {stats.reused_tokens, stats.snapshot_hits, stats.host_image_restores,
                stats.host_block_restores, stats.host_restore_bytes, program.hybrid_cache_epoch()};
    }
    StatsSnapshot minus(const StatsSnapshot& before) const {
        return {reused_tokens - before.reused_tokens, snapshot_hits - before.snapshot_hits,
                host_image_restores - before.host_image_restores,
                host_block_restores - before.host_block_restores,
                host_restore_bytes - before.host_restore_bytes, epoch};
    }
};

struct CacheRun {
    std::string cell;
    Tokens sampled;
    std::map<std::uint32_t, Row> rows;
    std::vector<g4::SourceCandidate> sources;
    std::uint32_t quoted = 0;
    StatsSnapshot before, after, delta;
    bool hit = false;

    // Rows in observed-position order (the map's order is ascending).
    [[nodiscard]] std::vector<Row> rows_to_vector() const {
        std::vector<Row> out;
        out.reserve(rows.size());
        for (const auto& [position, row] : rows) { (void)position; out.push_back(row); }
        return out;
    }
};

g4::ProgramOptions cache_program_options(std::uint32_t max_context, std::uint32_t chunk,
                                         std::uint64_t host_bytes, bool free_cache_resume,
                                         Observed& observed) {
    g4::ProgramOptions options;
    options.max_context = max_context;
    options.prefill_chunk = chunk;
    options.kv_cache = KvCacheStorage::BFloat16;
    options.sliding_kv_cache = KvCacheStorage::BFloat16;
    options.qk_mode = ops::Gemma4QkMode::BFloat16;
    options.causal_scoring = false;
    options.prefix_cache = host_bytes != 0;
    options.host_bytes = host_bytes;
    options.free_cache_resume = free_cache_resume;
    options.use_cuda_graph = false;
    install_observer(options, observed);
    return options;
}

g4::ProgramOptions causal_program_options(std::uint32_t max_context, std::uint32_t chunk) {
    g4::ProgramOptions options;
    options.max_context = max_context;
    options.prefill_chunk = chunk;
    options.kv_cache = KvCacheStorage::BFloat16;
    options.sliding_kv_cache = KvCacheStorage::BFloat16;
    options.qk_mode = ops::Gemma4QkMode::BFloat16;
    options.causal_scoring = true;
    options.prefix_cache = false;
    options.host_bytes = 0;
    options.use_cuda_graph = false;
    return options;
}

void commit_one(g4::Program& program, g4::PendingBatch&& pending, bool terminal) {
    const std::array decisions{decision(terminal)};
    const auto result = program.commit(std::move(pending), decisions);
    require(result.row_count == 1, "commit returned no row");
    require(result.rows[0].disposition != rt::CommitDisposition::FailedReleased, "commit failed a row");
}

CacheRun run_cache_decode(g4::Program& program, const g4::Frontend& frontend, const Tokens& prompt,
                          const Tokens& continuation, const std::string& cell, Observed& observed) {
    if (continuation.empty()) { throw std::invalid_argument("the continuation is empty"); }
    CacheRun run;
    run.cell = cell;
    observed.clear();
    run.before = StatsSnapshot::take(program);

    auto plan = program.plan_request(frontend.prepare_tokens(prompt),
                                     greedy_execution(static_cast<std::uint32_t>(continuation.size()), true));
    run.sources = program.hybrid_sources(plan, nullptr);
    require(!run.sources.empty(), cell + ": the cache offered no source");

    std::optional<g4::SequenceHandle> sequence;
    for (const g4::SourceCandidate& source : run.sources) {
        const auto reservation = program.start_binding(plan, rt::LaneId{0}, source);
        if (!reservation) { continue; }
        run.quoted = source.reused_tokens;
        auto progress = program.poll_context({});
        require(progress.published && progress.sequence.has_value(), cell + ": the binding did not publish");
        sequence = progress.sequence;
        run.after = StatsSnapshot::take(program);
        run.delta = run.after.minus(run.before);
        run.hit = run.delta.reused_tokens != 0;
        break;
    }
    require(sequence.has_value(), cell + ": no source bound the request");

    Forced mask;
    mask.token = continuation[0];
    std::optional<g4::PendingBatch> first_pending;
    for (;;) {
        auto progress = program.advance_prefill(*sequence, nullptr, &mask);
        require(!progress.complete || progress.pending.has_value(), cell + ": prefill omitted its first token");
        if (progress.pending.has_value()) { first_pending.emplace(std::move(*progress.pending)); break; }
    }
    require(first_pending->tokens().size() == 1, cell + ": the first pending row is not one token");
    require(first_pending->tokens()[0] == continuation[0], cell + ": the forced first token was not selected");
    run.sampled.push_back(first_pending->tokens()[0]);
    commit_one(program, std::move(*first_pending), continuation.size() == 1);

    for (std::size_t i = 1; i < continuation.size(); ++i) {
        mask.token = continuation[i];
        const std::array sequences{*sequence};
        const std::array budgets{rt::RoundBudget{static_cast<std::uint32_t>(continuation.size() - i)}};
        auto pending = program.decode(sequences, budgets, nullptr, &mask);
        require(pending.row_failure(0) == rt::PendingRowFailure::None, cell + ": decode logits failed");
        require(pending.tokens().size() == 1, cell + ": the decode row is not one token");
        require(pending.tokens()[0] == continuation[i], cell + ": the forced decode token was not selected");
        run.sampled.push_back(pending.tokens()[0]);
        commit_one(program, std::move(pending), i + 1 == continuation.size());
    }

    const auto finished = program.finish(*sequence);
    require(finished.status == rt::ConsumeStatus::Consumed, cell + ": the terminal sequence did not finish");
    run.rows = observed.rows;
    run.after = StatsSnapshot::take(program);
    run.delta = run.after.minus(run.before);
    run.delta.epoch = run.after.epoch;
    return run;
}

// ---- causal scoring arms ----------------------------------------------------------------

struct ScoreRun {
    std::string cell;
    std::vector<Row> rows;
    std::uint32_t first_target = 0;
};

ScoreRun run_causal_score(g4::Program& program, const g4::Frontend& frontend, const Tokens& tokens,
                          std::uint32_t first_target, std::uint32_t count, bool incremental,
                          const std::string& cell, std::uint32_t expected_vocabulary) {
    ScoreRun run;
    run.cell = cell;
    run.first_target = first_target;
    ScoreOptions options;
    options.incremental = incremental;
    for (std::uint32_t i = 0; i < count; ++i) { options.logits_positions.push_back(i); }
    auto result = program.causal_score(frontend.prepare_tokens(tokens), first_target, options);
    const auto vocabulary = result.logits.size() / count;
    require(vocabulary == expected_vocabulary,
            cell + ": unexpected vocabulary " + std::to_string(vocabulary) + " (expected " +
                std::to_string(expected_vocabulary) + ")");
    run.rows.resize(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        run.rows[i].resize(vocabulary);
        for (std::size_t v = 0; v < vocabulary; ++v) {
            const float value = result.logits[static_cast<std::size_t>(i) * vocabulary + v];
            if (!std::isfinite(value)) { throw std::runtime_error(cell + ": non-finite logit"); }
            run.rows[i][v] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
        }
    }
    return run;
}

// ---- row comparison ---------------------------------------------------------------------

struct RowDiff {
    bool equal = false;
    std::int64_t first_position = -1;
    std::size_t first_vocabulary = 0;
    double max_abs = 0.0;
    double kl = 0.0;
    TokenId top1_a = 0, top1_b = 0;
    bool top1_equal = false;
    std::size_t positions = 0;
    std::size_t differing_positions = 0;
    std::size_t vocabulary = 0;
};

float widened(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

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
    out.vocabulary = a.empty() ? 0 : a[0].size();
    out.equal = true;
    out.top1_equal = true;
    for (std::size_t p = 0; p < a.size(); ++p) {
        if (a[p].size() != b[p].size()) { throw std::invalid_argument("row vocabulary differs"); }
        bool row_equal = true;
        for (std::size_t v = 0; v < a[p].size(); ++v) {
            if (a[p][v] != b[p][v]) {
                if (out.equal) {
                    out.first_position = positions[p];
                    out.first_vocabulary = v;
                }
                out.equal = false;
                row_equal = false;
            }
            out.max_abs = std::max(out.max_abs,
                                   std::abs(static_cast<double>(widened(a[p][v])) -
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

// ---- evidence ---------------------------------------------------------------------------

std::string json_escape(std::string_view value) {
    std::string out;
    for (const char c : value) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') { out += "\\n"; }
        else { out.push_back(c); }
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

std::uint64_t fnv1a(const void* data, std::size_t bytes, std::uint64_t hash = 1469598103934665603ULL) {
    const auto* bytes_data = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) { hash = (hash ^ bytes_data[i]) * 1099511628211ULL; }
    return hash;
}

std::string hash_rows(const std::vector<Row>& rows) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto& row : rows) {
        hash = fnv1a(row.data(), row.size() * sizeof(std::uint16_t), hash);
    }
    std::ostringstream out;
    out << std::hex << hash;
    return out.str();
}

void write_cell(std::ofstream& manifest, const std::string& group, const std::string& window,
                const std::string& cell, const std::vector<Row>& rows,
                const std::vector<std::int64_t>& positions, const Tokens& targets,
                const fs::path& rows_path, const CacheRun* cache) {
    manifest << "{\"group\":\"" << json_escape(group) << "\",\"window\":\"" << json_escape(window)
             << "\",\"cell\":\"" << json_escape(cell) << "\",\"rows\":\"" << rows_path.filename().string()
             << "\",\"vocabulary\":" << (rows.empty() ? 0 : rows[0].size())
             << ",\"positions\":[";
    for (std::size_t i = 0; i < positions.size(); ++i) {
        if (i != 0) { manifest << ','; }
        manifest << positions[i];
    }
    manifest << "],\"target_ids\":[";
    for (std::size_t i = 0; i < targets.size(); ++i) {
        if (i != 0) { manifest << ','; }
        manifest << targets[i];
    }
    manifest << "],\"rows_fnv1a\":\"" << hash_rows(rows) << "\"";
    if (cache != nullptr) {
        manifest << ",\"quoted\":" << cache->quoted << ",\"sampled\":\"" << join_ids(cache->sampled)
                 << "\",\"reused_tokens\":" << cache->delta.reused_tokens
                 << ",\"snapshot_hits\":" << cache->delta.snapshot_hits
                 << ",\"host_image_restores\":" << cache->delta.host_image_restores
                 << ",\"host_block_restores\":" << cache->delta.host_block_restores
                 << ",\"host_restore_bytes\":" << cache->delta.host_restore_bytes
                 << ",\"cache_epoch\":" << cache->delta.epoch << ",\"sources\":[";
        for (std::size_t i = 0; i < cache->sources.size(); ++i) {
            if (i != 0) { manifest << ','; }
            const auto& source = cache->sources[i];
            manifest << "{\"reused_tokens\":" << source.reused_tokens
                     << ",\"reuse_path\":" << static_cast<int>(source.reuse_path)
                     << ",\"cached_block_tokens\":" << source.cached_block_tokens << '}';
        }
        manifest << ']';
    }
    manifest << "}\n";
}

void metric(const std::string& group, const std::string& window, const std::string& pair,
            const RowDiff& diff) {
    std::printf("METRIC %s %s %s equal=%d positions=%zu differing=%zu first_pos=%lld first_vocab=%zu "
                "max_abs=%.9g mean_kl=%.12g top1_equal=%d top1_a=%u top1_b=%u\n",
                group.c_str(), window.c_str(), pair.c_str(), diff.equal ? 1 : 0, diff.positions,
                diff.differing_positions, static_cast<long long>(diff.first_position), diff.first_vocabulary,
                diff.max_abs, diff.kl, diff.top1_equal ? 1 : 0,
                static_cast<unsigned>(diff.top1_a), static_cast<unsigned>(diff.top1_b));
}

void expect_bit_equal(const std::string& cell, const RowDiff& diff) {
    expect(diff.equal, cell + ": bit-identical (" + std::to_string(diff.differing_positions) + "/" +
                            std::to_string(diff.positions) + " rows differ, first " +
                            std::to_string(diff.first_position) + "/" + std::to_string(diff.first_vocabulary) +
                            ", max abs " + std::to_string(diff.max_abs) + ")");
}

// ---- derived boundary sequence ----------------------------------------------------------

Tokens repeat_body(const std::vector<Window>& windows, std::size_t length) {
    Tokens body;
    body.reserve(128);
    for (const auto& window : windows) { body.insert(body.end(), window.ids.begin(), window.ids.end()); }
    require(body.size() == 128, "the boundary body is not four windows");
    Tokens out;
    out.reserve(length);
    while (out.size() < length) {
        const auto take = std::min(body.size(), length - out.size());
        out.insert(out.end(), body.begin(), body.begin() + static_cast<std::ptrdiff_t>(take));
    }
    return out;
}

std::vector<Row> rows_from_map(const std::map<std::uint32_t, Row>& rows,
                               const std::vector<std::uint32_t>& positions) {
    std::vector<Row> out;
    out.reserve(positions.size());
    for (const auto position : positions) {
        const auto it = rows.find(position);
        if (it == rows.end()) { throw std::runtime_error("missing observed position " + std::to_string(position)); }
        out.push_back(it->second);
    }
    return out;
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::fprintf(stderr, "SKIP: INFERNIX_GEMMA4_ARTIFACT is not set\n");
        return 77;
    }
    const char* inputs_path = std::getenv("INFERNIX_GEMMA4_26B_CACHE_INPUTS");
    if (inputs_path == nullptr || *inputs_path == '\0') {
        std::fprintf(stderr, "SKIP: INFERNIX_GEMMA4_26B_CACHE_INPUTS is not set\n");
        return 77;
    }
    try {
        const Inputs inputs = load_inputs(inputs_path);
        const std::uint64_t host_bytes = ([](const char* mib) {
            const auto value = mib != nullptr && *mib != '\0' ? std::strtoull(mib, nullptr, 10) : 4096ULL;
            return value << 20U;
        })(std::getenv("INFERNIX_GEMMA4_HOST_MIB"));
        fs::path evidence = std::getenv("INFERNIX_GEMMA4_CACHE_EVIDENCE_DIR") != nullptr
                                ? fs::path(std::getenv("INFERNIX_GEMMA4_CACHE_EVIDENCE_DIR"))
                                : fs::path("gemma4-26b-decode-cache");
        fs::create_directories(evidence / "rows");
        std::ofstream manifest(evidence / "matrix.jsonl", std::ios::trunc);
        if (!manifest) { throw std::runtime_error("cannot open the matrix manifest"); }

        printf("26B decode/cache matrix: artifact %s\n", artifact);
        printf("inputs %s (host %llu MiB, evidence %s)\n", inputs_path,
               static_cast<unsigned long long>(host_bytes >> 20), evidence.string().c_str());

        // The model is loaded once; Programs share its Parameters and device.
        Rig rig(artifact, 2048);
        const auto vocabulary = rig.model->config().text.vocab_size;
        printf("vocabulary %u\n", vocabulary);

        // ---- short windows: the actual pilot scoring route, batched and incremental ----
        std::map<std::string, ScoreRun> batched;
        std::map<std::string, ScoreRun> incremental;
        {
            auto program = std::make_unique<g4::Program>(
                *rig.parameters, rig.device, causal_program_options(64, 1024));
            for (const auto& window : inputs.windows) {
                batched.emplace(window.name,
                    run_causal_score(*program, *rig.frontend, window.ids, window.first_target, 8, false,
                                     "short/" + window.name + "/batched", vocabulary));
                incremental.emplace(window.name,
                    run_causal_score(*program, *rig.frontend, window.ids, window.first_target, 8, true,
                                     "short/" + window.name + "/incremental", vocabulary));
            }
        }

        // ---- short windows: cache cold / warm / fresh, forced single-token decode ----
        std::map<std::string, CacheRun> cold, warm, fresh;
        {
            Observed observed;
            auto program = std::make_unique<g4::Program>(
                *rig.parameters, rig.device, cache_program_options(64, 16, host_bytes, false, observed));
            // The 26B prefix cache has no persisted tier. This is an absent capability by contract, not a
            // silent fallback: the call must refuse without creating state.
            bool persistence_refused = false;
            try {
                (void)program->attach_prefix_cache_file(evidence / "absent-prefix-cache.bin", "gemma4-26b", {});
            } catch (const std::invalid_argument& error) {
                persistence_refused = std::strstr(error.what(), "not persisted") != nullptr;
            }
            expect(persistence_refused, "26B prefix-cache persistence is refused (absent by contract)");
            for (const auto& window : inputs.windows) {
                const Tokens prompt(window.ids.begin(), window.ids.begin() + 24);
                const Tokens continuation(window.ids.begin() + 24, window.ids.end());
                auto first = run_cache_decode(*program, *rig.frontend, prompt, continuation,
                                              "short/" + window.name + "/cache-cold", observed);
                require(!first.hit && first.delta.reused_tokens == 0,
                        window.name + ": the first cache run was not a cold miss");
                auto second = run_cache_decode(*program, *rig.frontend, prompt, continuation,
                                               "short/" + window.name + "/cache-warm", observed);
                require(second.hit, window.name + ": the repeated request did not hit the cache");
                require(second.quoted == 16, window.name + ": the warm request quoted " +
                        std::to_string(second.quoted) + ", expected the 16-token grid prefix");
                require(second.delta.reused_tokens == 16, window.name + ": the warm request restored " +
                        std::to_string(second.delta.reused_tokens) + " tokens, expected 16");
                require(second.delta.snapshot_hits >= 1, window.name + ": the warm run recorded no snapshot hit");
                require(second.delta.host_image_restores + second.delta.host_block_restores >= 1,
                        window.name + ": the warm run copied no Host image or block");
                require(second.delta.host_restore_bytes != 0, window.name + ": the warm run restored no bytes");
                cold.emplace(window.name, std::move(first));
                warm.emplace(window.name, std::move(second));
            }
        }
        {
            Observed observed;
            auto program = std::make_unique<g4::Program>(
                *rig.parameters, rig.device, cache_program_options(64, 16, host_bytes, false, observed));
            for (const auto& window : inputs.windows) {
                const Tokens prompt(window.ids.begin(), window.ids.begin() + 24);
                const Tokens continuation(window.ids.begin() + 24, window.ids.end());
                auto run = run_cache_decode(*program, *rig.frontend, prompt, continuation,
                                            "short/" + window.name + "/cache-fresh", observed);
                require(!run.hit && run.delta.reused_tokens == 0,
                        window.name + ": the cache-clear repeat was not cold");
                fresh.emplace(window.name, std::move(run));
            }
        }

        // ---- same prefill partition as the incremental scoring arm (chunk 1024) ----
        // The state test above deliberately uses chunk 16 so a restored request's calls have the cold
        // prefill's exact widths. This control uses the incremental arm's widths (one 24-token prefill
        // call, then single-token forwards) to isolate the remaining serving-vs-scoring decode path.
        std::map<std::string, CacheRun> aligned;
        {
            Observed observed;
            auto program = std::make_unique<g4::Program>(
                *rig.parameters, rig.device, cache_program_options(64, 1024, 0, true, observed));
            for (const auto& window : inputs.windows) {
                const Tokens prompt(window.ids.begin(), window.ids.begin() + 24);
                const Tokens continuation(window.ids.begin() + 24, window.ids.end());
                auto run = run_cache_decode(*program, *rig.frontend, prompt, continuation,
                                            "short/" + window.name + "/aligned-batch", observed);
                require(!run.hit, window.name + ": the aligned-batch control used a cache");
                aligned.emplace(window.name, std::move(run));
            }
        }

        // ---- negative control: one prompt token changed inside the shared prefix ----
        const std::vector<std::int64_t> short_positions{23, 24, 25, 26, 27, 28, 29, 30};
        CacheRun negative_variant;
        {
            Observed observed;
            auto program = std::make_unique<g4::Program>(
                *rig.parameters, rig.device, cache_program_options(64, 16, host_bytes, false, observed));
            // Prime the cache with rp-a's first 24 tokens.
            const Tokens prompt(inputs.windows[0].ids.begin(), inputs.windows[0].ids.begin() + 24);
            const Tokens continuation(inputs.windows[0].ids.begin() + 24, inputs.windows[0].ids.end());
            (void)run_cache_decode(*program, *rig.frontend, prompt, continuation,
                                   "short/rp-a/negative-prime", observed);
            Tokens changed = prompt;
            changed[3] = static_cast<TokenId>((static_cast<std::uint64_t>(changed[3]) + 1) % vocabulary);
            auto cold_variant = run_cache_decode(*program, *rig.frontend, changed, continuation,
                                                 "short/rp-a/negative-cold", observed);
            require(!cold_variant.hit,
                    "the changed-prefix control restored a snapshot its changed token does not match");
            auto repeat_variant = run_cache_decode(*program, *rig.frontend, changed, continuation,
                                                   "short/rp-a/negative-repeat", observed);
            require(repeat_variant.hit, "the changed prefix's own snapshot did not restore");
            require(repeat_variant.quoted == 16, "the changed prefix's snapshot did not quote 16");
            const auto diff = compare_rows(cold_variant.rows_to_vector(), repeat_variant.rows_to_vector(),
                                            {23, 24, 25, 26, 27, 28, 29, 30});
            expect_bit_equal("short/rp-a/negative changed-prefix repeat", diff);
            metric("short", "rp-a", "negative-cold-vs-repeat", diff);
            write_cell(manifest, "short", "rp-a", "negative-cold", cold_variant.rows_to_vector(),
                       short_positions, std::vector<TokenId>(continuation.begin(), continuation.end()),
                       evidence / "rows" / "short-rp-a-negative-cold.bf16", &cold_variant);
            write_cell(manifest, "short", "rp-a", "negative-repeat", repeat_variant.rows_to_vector(),
                       short_positions, std::vector<TokenId>(continuation.begin(), continuation.end()),
                       evidence / "rows" / "short-rp-a-negative-repeat.bf16", &repeat_variant);
            write_rows(evidence / "rows" / "short-rp-a-negative-cold.bf16", cold_variant.rows_to_vector());
            negative_variant = std::move(repeat_variant);
        }

        // ---- compare short cells ----
        for (const auto& window : inputs.windows) {
            const auto& c = cold.at(window.name);
            const auto& w = warm.at(window.name);
            const auto& f = fresh.at(window.name);
            require(c.rows.size() == 8 && w.rows.size() == 8 && f.rows.size() == 8,
                    window.name + ": expected eight observed positions per cache cell");
            for (const auto& position : short_positions) {
                require(c.rows.contains(static_cast<std::uint32_t>(position)) &&
                            w.rows.contains(static_cast<std::uint32_t>(position)) &&
                            f.rows.contains(static_cast<std::uint32_t>(position)),
                        window.name + ": missing an observed position");
            }
            const auto c_rows = c.rows_to_vector();
            const auto w_rows = w.rows_to_vector();
            const auto f_rows = f.rows_to_vector();
            const auto cold_warm = compare_rows(c_rows, w_rows, short_positions);
            const auto cold_fresh = compare_rows(c_rows, f_rows, short_positions);
            const auto cold_batched = compare_rows(c_rows, batched.at(window.name).rows, short_positions);
            const auto cold_incremental = compare_rows(c_rows, incremental.at(window.name).rows, short_positions);
            const auto batched_incremental =
                compare_rows(batched.at(window.name).rows, incremental.at(window.name).rows, short_positions);
            const auto aligned_incremental = compare_rows(aligned.at(window.name).rows_to_vector(),
                                                          incremental.at(window.name).rows, short_positions);
            const auto aligned_batched = compare_rows(aligned.at(window.name).rows_to_vector(),
                                                      batched.at(window.name).rows, short_positions);
            expect_bit_equal("short/" + window.name + " cold vs warm", cold_warm);
            expect_bit_equal("short/" + window.name + " cold vs cache-clear", cold_fresh);
            metric("short", window.name, "cold-vs-warm", cold_warm);
            metric("short", window.name, "cold-vs-fresh", cold_fresh);
            metric("short", window.name, "batched-vs-incremental", batched_incremental);
            metric("short", window.name, "cold-vs-batched", cold_batched);
            metric("short", window.name, "cold-vs-incremental", cold_incremental);
            metric("short", window.name, "aligned-batch-vs-incremental", aligned_incremental);
            metric("short", window.name, "aligned-batch-vs-batched", aligned_batched);

            write_rows(evidence / "rows" / ("short-" + window.name + "-batched.bf16"), batched.at(window.name).rows);
            write_rows(evidence / "rows" / ("short-" + window.name + "-incremental.bf16"),
                       incremental.at(window.name).rows);
            write_rows(evidence / "rows" / ("short-" + window.name + "-cold.bf16"), c_rows);
            write_rows(evidence / "rows" / ("short-" + window.name + "-warm.bf16"), w_rows);
            write_rows(evidence / "rows" / ("short-" + window.name + "-fresh.bf16"), f_rows);
            write_rows(evidence / "rows" / ("short-" + window.name + "-aligned-batch.bf16"),
                       aligned.at(window.name).rows_to_vector());
            write_cell(manifest, "short", window.name, "batched", batched.at(window.name).rows,
                       short_positions, window.targets,
                       evidence / "rows" / ("short-" + window.name + "-batched.bf16"), nullptr);
            write_cell(manifest, "short", window.name, "incremental", incremental.at(window.name).rows,
                       short_positions, window.targets,
                       evidence / "rows" / ("short-" + window.name + "-incremental.bf16"), nullptr);
            write_cell(manifest, "short", window.name, "cache-cold", c_rows, short_positions, window.targets,
                       evidence / "rows" / ("short-" + window.name + "-cold.bf16"), &c);
            write_cell(manifest, "short", window.name, "cache-warm", w_rows, short_positions, window.targets,
                       evidence / "rows" / ("short-" + window.name + "-warm.bf16"), &w);
            write_cell(manifest, "short", window.name, "cache-fresh", f_rows, short_positions, window.targets,
                       evidence / "rows" / ("short-" + window.name + "-fresh.bf16"), &f);
            write_cell(manifest, "short", window.name, "aligned-batch", aligned.at(window.name).rows_to_vector(),
                       short_positions, window.targets,
                       evidence / "rows" / ("short-" + window.name + "-aligned-batch.bf16"),
                       &aligned.at(window.name));
        }
        write_rows(evidence / "rows" / "short-rp-a-negative-repeat.bf16",
                   negative_variant.rows_to_vector());

        // ---- sliding boundary: derived, synthetic (not the HF corpus) ----
        const std::array<std::uint32_t, 3> boundary_lengths{1023, 1024, 1025};
        for (const auto length : boundary_lengths) {
            const Tokens body = repeat_body(inputs.windows, length + 4);
            const Tokens prompt(body.begin(), body.begin() + length);
            const Tokens continuation(body.begin() + length, body.begin() + length + 4);
            const std::vector<std::int64_t> boundary_positions{
                static_cast<std::int64_t>(length) - 1, static_cast<std::int64_t>(length),
                static_cast<std::int64_t>(length) + 1, static_cast<std::int64_t>(length) + 2};
            const Tokens boundary_targets(continuation.begin(), continuation.end());
            const auto expected_restore = length == 1025 ? 1024U : 896U;
            const std::string label = "boundary/" + std::to_string(length);

            CacheRun c, w, f;
            {
                Observed observed;
                auto program = std::make_unique<g4::Program>(
                    *rig.parameters, rig.device, cache_program_options(2048, 128, host_bytes, false, observed));
                c = run_cache_decode(*program, *rig.frontend, prompt, continuation, label + "/cold", observed);
                require(!c.hit && c.delta.reused_tokens == 0, label + ": first run was not cold");
                w = run_cache_decode(*program, *rig.frontend, prompt, continuation, label + "/warm", observed);
                require(w.hit, label + ": repeat did not hit the cache");
                require(w.quoted == expected_restore, label + ": warm quoted " + std::to_string(w.quoted) +
                        ", expected " + std::to_string(expected_restore));
                require(w.delta.reused_tokens == expected_restore, label + ": warm restored " +
                        std::to_string(w.delta.reused_tokens) + ", expected " +
                        std::to_string(expected_restore));
                require(w.delta.snapshot_hits >= 1 && w.delta.host_restore_bytes != 0,
                        label + ": warm recorded no Host snapshot restore");
            }
            {
                Observed observed;
                auto program = std::make_unique<g4::Program>(
                    *rig.parameters, rig.device, cache_program_options(2048, 128, host_bytes, false, observed));
                f = run_cache_decode(*program, *rig.frontend, prompt, continuation, label + "/fresh", observed);
                require(!f.hit && f.delta.reused_tokens == 0, label + ": cache-clear run was not cold");
            }

            const auto c_rows = c.rows_to_vector();
            const auto w_rows = w.rows_to_vector();
            const auto f_rows = f.rows_to_vector();
            const auto cold_warm = compare_rows(c_rows, w_rows, boundary_positions);
            const auto cold_fresh = compare_rows(c_rows, f_rows, boundary_positions);
            expect_bit_equal(label + " cold vs warm", cold_warm);
            expect_bit_equal(label + " cold vs cache-clear", cold_fresh);
            metric("boundary", std::to_string(length), "cold-vs-warm", cold_warm);
            metric("boundary", std::to_string(length), "cold-vs-fresh", cold_fresh);

            write_rows(evidence / "rows" / ("boundary-" + std::to_string(length) + "-cold.bf16"), c_rows);
            write_rows(evidence / "rows" / ("boundary-" + std::to_string(length) + "-warm.bf16"), w_rows);
            write_rows(evidence / "rows" / ("boundary-" + std::to_string(length) + "-fresh.bf16"), f_rows);
            write_cell(manifest, "boundary", std::to_string(length), "cold", c_rows, boundary_positions,
                       boundary_targets, evidence / "rows" / ("boundary-" + std::to_string(length) + "-cold.bf16"), &c);
            write_cell(manifest, "boundary", std::to_string(length), "warm", w_rows, boundary_positions,
                       boundary_targets, evidence / "rows" / ("boundary-" + std::to_string(length) + "-warm.bf16"), &w);
            write_cell(manifest, "boundary", std::to_string(length), "fresh", f_rows, boundary_positions,
                       boundary_targets, evidence / "rows" / ("boundary-" + std::to_string(length) + "-fresh.bf16"), &f);

            // Batched and incremental scoring at the same derived boundary (distributions, not bits).
            {
                auto program = std::make_unique<g4::Program>(
                    *rig.parameters, rig.device, causal_program_options(2048, 128));
                const auto b = run_causal_score(*program, *rig.frontend, body, length, 4, false,
                                                label + "/batched", vocabulary);
                const auto i = run_causal_score(*program, *rig.frontend, body, length, 4, true,
                                                label + "/incremental", vocabulary);
                const auto b_vs_i = compare_rows(b.rows, i.rows, boundary_positions);
                const auto b_vs_c = compare_rows(b.rows, c_rows, boundary_positions);
                const auto i_vs_c = compare_rows(i.rows, c_rows, boundary_positions);
                metric("boundary", std::to_string(length), "batched-vs-incremental", b_vs_i);
                metric("boundary", std::to_string(length), "batched-vs-cold", b_vs_c);
                metric("boundary", std::to_string(length), "incremental-vs-cold", i_vs_c);
                write_rows(evidence / "rows" / ("boundary-" + std::to_string(length) + "-batched.bf16"), b.rows);
                write_rows(evidence / "rows" / ("boundary-" + std::to_string(length) + "-incremental.bf16"), i.rows);
                write_cell(manifest, "boundary", std::to_string(length), "batched", b.rows, boundary_positions,
                           boundary_targets,
                           evidence / "rows" / ("boundary-" + std::to_string(length) + "-batched.bf16"), nullptr);
                write_cell(manifest, "boundary", std::to_string(length), "incremental", i.rows,
                           boundary_positions, boundary_targets,
                           evidence / "rows" / ("boundary-" + std::to_string(length) + "-incremental.bf16"), nullptr);
            }
        }

        manifest.close();
        printf("matrix evidence written to %s\n", evidence.string().c_str());
        if (failures != 0) {
            std::fprintf(stderr, "%d hard expectation(s) failed\n", failures);
            return 1;
        }
        std::printf("PASS: cache state restoration is bit-identical on the aligned schedules; %d failed expectation(s)\n",
                    failures);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
