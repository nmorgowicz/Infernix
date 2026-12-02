// Real Google Gemma 4 26B-A4B text artifact: per-layer stage capture of the batched (wide prefill)
// and incremental (one-token) causal-score schedules at the same frozen positions. This is the
// diagnostic for the schedule pair whose full-vocabulary rows differ by up to mean KL 0.300 in the
// decode/cache packet (addendum §9.26, §9.29).
//
// INFERNIX_GEMMA4_ARTIFACT selects the q4_g64 text artifact (absent: skip, 77).
// INFERNIX_GEMMA4_26B_CACHE_INPUTS names the matrix TSV (name, 32 ids, first_target, targets);
// absent: skip, 77. INFERNIX_GEMMA4_SCHEDULE_EVIDENCE_DIR names the output directory.
// INFERNIX_GEMMA4_SCHEDULE_WINDOWS / _POSITIONS override the default windows (rp-a,rp-b,instruction)
// and capture positions (23,30).
//
// Schedules per window (the frozen ids[0,32), first target 24):
//   batched-32          causal_score, incremental=false, chunk 1024: one 32-wide call
//   batched-24          causal_score, incremental=false, chunk 24: one 24-wide call then 8
//                       (the same-width control: identical to incremental at position 23)
//   incremental         causal_score, incremental=true: one 24-wide call then one column per call
//   batched-32-repeat   the batched-32 capture again (determinism)
//
// Every run dumps the eight full-vocabulary rows (BF16) and the per-layer stage tensors of the
// capture column. The stage observer is a test-only seam: it forces an eager prefill and is not on
// a production path. No engine arithmetic changes here.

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
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace infernix;
using namespace prefix_real;
namespace fs = std::filesystem;
using Row = std::vector<std::uint16_t>;

struct Window {
    std::string name;
    Tokens ids;
    Tokens targets;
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

std::vector<Window> load_inputs(const char* path) {
    std::ifstream stream(path);
    if (!stream) { throw std::runtime_error(std::string("cannot open matrix inputs: ") + path); }
    std::vector<Window> out;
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
        if (std::stoul(field[2]) != 24) { throw std::runtime_error(window.name + ": unexpected first_target"); }
        window.targets = parse_ids(field[3]);
        if (window.targets.size() != 8) { throw std::runtime_error(window.name + ": expected eight targets"); }
        for (std::size_t i = 0; i < window.targets.size(); ++i) {
            if (window.targets[i] != window.ids[24 + i]) {
                throw std::runtime_error(window.name + ": target does not equal its input token");
            }
        }
        out.push_back(std::move(window));
    }
    if (out.empty()) { throw std::runtime_error("matrix inputs hold no windows"); }
    return out;
}

std::vector<std::string> split_list(const char* text, const std::vector<std::string>& fallback) {
    if (text == nullptr || *text == '\0') { return fallback; }
    std::vector<std::string> out;
    std::string_view view(text);
    while (!view.empty()) {
        const auto comma = view.find(',');
        out.emplace_back(view.substr(0, comma));
        if (comma == std::string_view::npos) { break; }
        view.remove_prefix(comma + 1);
    }
    return out;
}

g4::ProgramOptions score_options(std::uint32_t chunk) {
    g4::ProgramOptions options;
    options.max_context = 64;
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

// A stage trace: [layer, stage_index, count, values...] as little-endian float32, with the stage
// name list kept in emission order.
struct Trace {
    std::vector<float> records;
    std::vector<std::string> names;
    std::map<std::string, std::uint32_t> index;

    void observe(std::uint32_t layer, std::string_view name, std::span<const float> values) {
        auto found = index.find(std::string(name));
        std::uint32_t slot;
        if (found == index.end()) {
            slot = static_cast<std::uint32_t>(names.size());
            index.emplace(std::string(name), slot);
            names.emplace_back(name);
        } else {
            slot = found->second;
        }
        records.push_back(static_cast<float>(layer));
        records.push_back(static_cast<float>(slot));
        records.push_back(static_cast<float>(values.size()));
        records.insert(records.end(), values.begin(), values.end());
    }
};

struct Run {
    std::string window;
    std::string schedule;
    std::uint32_t chunk = 0;
    bool incremental = false;
    std::uint32_t position = 0;
    std::vector<Row> rows;
    Trace trace;
    double elapsed_ms = 0.0;
};

Run run_schedule(g4::Program& program, const g4::Frontend& frontend, const Window& window,
                 const std::string& schedule, std::uint32_t chunk, bool incremental,
                 std::uint32_t position, std::uint32_t vocabulary) {
    Run run;
    run.window = window.name;
    run.schedule = schedule;
    run.chunk = chunk;
    run.incremental = incremental;
    run.position = position;

    ScoreOptions options;
    options.incremental = incremental;
    for (std::uint32_t i = 0; i < 8; ++i) { options.logits_positions.push_back(i); }
    options.stage_capture_position = position;
    options.stage_observer = [&run](std::uint32_t layer, std::string_view name,
                                    std::span<const float> values) {
        run.trace.observe(layer, name, values);
    };

    const auto started = std::chrono::steady_clock::now();
    auto result = program.causal_score(frontend.prepare_tokens(window.ids), 24, options);
    run.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();

    if (result.logits.size() != 8ULL * vocabulary) {
        throw std::runtime_error(schedule + ": unexpected logits size");
    }
    run.rows.resize(8);
    for (std::size_t i = 0; i < 8; ++i) {
        run.rows[i].resize(vocabulary);
        for (std::size_t v = 0; v < vocabulary; ++v) {
            const float value = result.logits[i * vocabulary + v];
            if (!std::isfinite(value)) { throw std::runtime_error(schedule + ": non-finite logit"); }
            run.rows[i][v] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
        }
    }
    if (run.trace.records.empty()) { throw std::runtime_error(schedule + ": the stage observer saw no stage"); }
    return run;
}

void write_rows(const fs::path& path, const std::vector<Row>& rows) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) { throw std::runtime_error("cannot open " + path.string()); }
    for (const auto& row : rows) {
        stream.write(reinterpret_cast<const char*>(row.data()),
                     static_cast<std::streamsize>(row.size() * sizeof(std::uint16_t)));
    }
    if (!stream) { throw std::runtime_error("cannot write " + path.string()); }
}

void write_trace(const fs::path& path, const Run& run) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) { throw std::runtime_error("cannot open " + path.string()); }
    stream.write("G4STG001", 8);
    stream.write(reinterpret_cast<const char*>(run.trace.records.data()),
                 static_cast<std::streamsize>(run.trace.records.size() * sizeof(float)));
    if (!stream) { throw std::runtime_error("cannot write " + path.string()); }

    std::ofstream index(fs::path(path).replace_extension(".json"), std::ios::trunc);
    if (!index) { throw std::runtime_error("cannot open the trace index"); }
    index << "{\"format\":\"G4STG001\",\"window\":\"" << run.window << "\",\"schedule\":\""
          << run.schedule << "\",\"chunk\":" << run.chunk << ",\"incremental\":"
          << (run.incremental ? "true" : "false") << ",\"position\":" << run.position
          << ",\"float_count\":" << run.trace.records.size() << ",\"stages\":[";
    for (std::size_t i = 0; i < run.trace.names.size(); ++i) {
        if (i != 0) { index << ','; }
        index << '"' << run.trace.names[i] << '"';
    }
    index << "]}\n";
    if (!index) { throw std::runtime_error("cannot write the trace index"); }
}

std::string stem(const Run& run) {
    return run.window + "-" + run.schedule + "-p" + std::to_string(run.position);
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_ARTIFACT");
    const char* inputs = std::getenv("INFERNIX_GEMMA4_26B_CACHE_INPUTS");
    const char* evidence = std::getenv("INFERNIX_GEMMA4_SCHEDULE_EVIDENCE_DIR");
    if (artifact == nullptr || *artifact == '\0' || inputs == nullptr || *inputs == '\0' ||
        evidence == nullptr || *evidence == '\0') {
        std::printf("skip: INFERNIX_GEMMA4_ARTIFACT, INFERNIX_GEMMA4_26B_CACHE_INPUTS and "
                    "INFERNIX_GEMMA4_SCHEDULE_EVIDENCE_DIR are required\n");
        return 77;
    }
    try {
        const auto windows = load_inputs(inputs);
        const auto wanted_windows =
            split_list(std::getenv("INFERNIX_GEMMA4_SCHEDULE_WINDOWS"), {"rp-a", "rp-b", "instruction"});
        const auto wanted_positions_text =
            split_list(std::getenv("INFERNIX_GEMMA4_SCHEDULE_POSITIONS"), {"23", "30"});
        std::vector<std::uint32_t> positions;
        for (const auto& text : wanted_positions_text) { positions.push_back(std::stoul(text)); }

        const fs::path out(evidence);
        fs::create_directories(out / "run" / "rows");
        fs::create_directories(out / "run" / "stages");
        std::ofstream manifest(out / "run" / "schedule.jsonl", std::ios::trunc);
        if (!manifest) { throw std::runtime_error("cannot open schedule.jsonl"); }

        Rig rig(artifact, 64);
        auto program_wide = std::make_unique<g4::Program>(*rig.parameters, rig.device, score_options(1024));
        auto program_24 = std::make_unique<g4::Program>(*rig.parameters, rig.device, score_options(24));
        const auto vocabulary = static_cast<std::uint32_t>(rig.model->config().text.vocab_size);
        std::printf("26B decode schedule: artifact %s, vocabulary %u\n", artifact, vocabulary);

        for (const auto& window : windows) {
            if (std::find(wanted_windows.begin(), wanted_windows.end(), window.name) == wanted_windows.end()) {
                continue;
            }
            for (const auto position : positions) {
                if (position >= 31) { throw std::runtime_error("capture position is not an input position"); }
                std::vector<Run> runs;
                runs.push_back(run_schedule(*program_wide, *rig.frontend, window, "batched-32", 1024,
                                            false, position, vocabulary));
                runs.push_back(run_schedule(*program_24, *rig.frontend, window, "batched-24", 24,
                                            false, position, vocabulary));
                runs.push_back(run_schedule(*program_wide, *rig.frontend, window, "incremental", 1024,
                                            true, position, vocabulary));
                if (position == 30) {
                    runs.push_back(run_schedule(*program_wide, *rig.frontend, window, "batched-32-repeat",
                                                1024, false, position, vocabulary));
                }
                for (const auto& run : runs) {
                    write_rows(out / "run" / "rows" / (stem(run) + ".bf16"), run.rows);
                    write_trace(out / "run" / "stages" / (stem(run) + ".bin"), run);
                    manifest << "{\"window\":\"" << run.window << "\",\"schedule\":\"" << run.schedule
                             << "\",\"chunk\":" << run.chunk << ",\"incremental\":"
                             << (run.incremental ? "true" : "false") << ",\"position\":" << run.position
                             << ",\"rows\":8,\"vocabulary\":" << vocabulary
                             << ",\"stage_floats\":" << run.trace.records.size()
                             << ",\"elapsed_ms\":" << run.elapsed_ms << "}\n";
                    std::printf("  %-28s p%u rows 8 stages %zu floats %.1f ms\n",
                                stem(run).c_str(), run.position, run.trace.records.size(),
                                run.elapsed_ms);
                }
                manifest.flush();
            }
        }
        if (!manifest) { throw std::runtime_error("cannot write schedule.jsonl"); }
        std::printf("26B decode schedule: done\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "26B decode schedule failed: %s\n", error.what());
        return 1;
    }
}
