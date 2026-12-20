// 31B column-invariance diagnostic for the MTP verification forward (tooling 2026-12-09).
//
// Greedy decode with MTP drafts verifies K+1 columns in one forward; plain decode runs one column.
// On the 31B (Wicked-Stuff diode s15 t005 Q4_G32, Q4/Q5 trunk, FP8 head, FP8 MTP) the two schedules
// disagree at near ties, so the verify forward's column 0 does not compute plain decode's logits from
// the same KV state. This test localises the first op that differs.
//
// The 31B dispatch surface at these widths, all of which this test separates:
//   - the Q4 trunk projections: q4_g32_route.h:34 takes Q4Route::Gemv at T=1 (q4g32_gemv_t1) and
//     Q4Route::TensorCore at T=2..8 (q4g32_tc8, two 8-token passes);
//   - the Q5 trunk projections: q5_shapes.h promises one accumulation order at every token count;
//   - the FP8 vocabulary head [262144,5376]: the one-column GEMV against launch_ksplit<8>;
//   - attention: D256 sliding and D512 global, chunk count from the call width
//     (gemma4_attention_chunks / gemma4_decode_d512_chunks).
//
// Layout: one 510-token synthetic window (fixed seed), prefill chunk 510, so position 510 is the
// first column of the next call. `Program::causal_score` (incremental off) then runs:
//   wN      ids[0,511+N): position 510 = column 0 of an N-column call, for every N in 1..8
//   w2-alt  as w2 with a different ids[512]: column-1 dependence (cross-column contamination)
//   w7/w8   columns 0 and 1 unchanged, width 7 against 8.
// Every column is the same input token at the same position, so any stage difference at column 0
// is a kernel/route difference, not a data difference. The stage observer is a test-only seam
// (ScoreOptions::stage_observer); it forces an eager prefill and changes no arithmetic.
//
// INFERNIX_GEMMA4_ARTIFACT (or INFERNIX_GEMMA4_31B_MTP_ARTIFACT) selects the artifact; absent skips (77).
// INFERNIX_GEMMA4_DECODE_INVARIANT=on|mtp|off selects the --gemma4-decode-invariant mode; on makes the
// width checks assertions (a gate), unset or off leaves the diagnostic record.
// KV is BF16 K+V and BF16 QK.

#include "prefix_real_support.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
using namespace prefix_real;

constexpr std::uint32_t kChunk = 510;
constexpr std::uint32_t kPosition = 510; // the capture column
constexpr std::uint32_t kFirstTarget = 511;
constexpr std::uint32_t kPrefixTokens = kPosition + 1; // ids[0,kPrefixTokens) precede the capture rows

struct Stage {
    std::uint32_t layer = 0;
    std::string name;
    std::vector<float> values;
};

struct Run {
    std::string label;
    std::vector<Stage> stages;
    std::vector<float> logits; // column 0's full-vocabulary row, FP32 as scoring returned it
    double milliseconds = 0.0;
};

g4::ProgramOptions score_options() {
    g4::ProgramOptions options;
    options.max_context = 1024;
    options.prefill_chunk = kChunk;
    options.kv_cache = KvCacheStorage::BFloat16;
    options.sliding_kv_cache = KvCacheStorage::BFloat16;
    options.qk_mode = ops::Gemma4QkMode::BFloat16;
    options.causal_scoring = true;
    options.prefix_cache = false;
    options.host_bytes = 0;
    options.use_cuda_graph = false;
    return options;
}

Run run_columns(g4::Program& program, g4::Frontend& frontend, const Tokens& ids, const std::string& label) {
    Run run;
    run.label = label;
    ScoreOptions options;
    options.logits_positions = {0};
    options.stage_capture_position = kPosition;
    options.stage_observer = [&run](std::uint32_t layer, std::string_view name,
                                    std::span<const float> values) {
        run.stages.push_back(Stage{layer, std::string(name), std::vector<float>(values.begin(), values.end())});
    };
    const auto started = std::chrono::steady_clock::now();
    auto result = program.causal_score(frontend.prepare_tokens(ids), kFirstTarget, options);
    run.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    run.logits = std::move(result.logits);
    if (run.stages.empty()) { throw std::runtime_error(label + ": the stage observer saw no stage"); }
    return run;
}

struct Difference {
    std::size_t differing = 0;
    double max_abs = 0.0;
    double scale = 0.0; // max |value| of the reference, for a relative reading

    [[nodiscard]] bool any() const noexcept { return differing != 0; }
};

Difference compare(const std::vector<float>& reference, const std::vector<float>& other) {
    Difference out;
    if (reference.size() != other.size()) {
        out.differing = std::max(reference.size(), other.size());
        out.max_abs = std::numeric_limits<double>::infinity();
        return out;
    }
    for (std::size_t i = 0; i < reference.size(); ++i) {
        out.scale = std::max(out.scale, std::fabs(static_cast<double>(reference[i])));
        if (std::memcmp(&reference[i], &other[i], sizeof(float)) == 0) { continue; }
        ++out.differing;
        out.max_abs = std::max(out.max_abs, std::fabs(static_cast<double>(reference[i]) - other[i]));
    }
    return out;
}

// The BF16 rounding of a stage's own value, so a difference can be read in output ulps.
double bf16_ulp(double value) {
    if (value == 0.0) { return 0.0; }
    const auto bits = std::bit_cast<std::uint32_t>(static_cast<float>(value));
    const int exponent = static_cast<int>((bits >> 23) & 0xFFU) - 127;
    return std::ldexp(1.0, exponent - 7);
}

// The first observed stage at which column 0 differs, and whether the logits row differs.
struct WidthDifference {
    std::size_t stage = std::numeric_limits<std::size_t>::max();
    bool logits = false;
};

WidthDifference first_difference(const Run& reference, const Run& other) {
    WidthDifference out;
    const auto shared = std::min(reference.stages.size(), other.stages.size());
    if (reference.stages.size() != other.stages.size()) { out.stage = shared; }
    for (std::size_t i = 0; i < shared && out.stage == std::numeric_limits<std::size_t>::max(); ++i) {
        if (compare(reference.stages[i].values, other.stages[i].values).any()) { out.stage = i; }
    }
    out.logits = compare(reference.logits, other.logits).any();
    return out;
}

void report(const Run& reference, const Run& other, bool verbose_stages) {
    std::printf("\n== %s vs %s ==\n", other.label.c_str(), reference.label.c_str());
    if (reference.stages.size() != other.stages.size()) {
        std::printf("  stage count differs: %zu vs %zu\n", reference.stages.size(), other.stages.size());
    }
    const auto shared = std::min(reference.stages.size(), other.stages.size());
    std::size_t first = shared;
    std::size_t divergent_layers = 0;
    std::uint32_t last_layer = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < shared; ++i) {
        const auto& left = reference.stages[i];
        const auto& right = other.stages[i];
        if (left.layer != right.layer || left.name != right.name) {
            std::printf("  stage %zu is not the same stage (%u %s vs %u %s)\n", i, left.layer,
                        left.name.c_str(), right.layer, right.name.c_str());
            break;
        }
        const auto difference = compare(left.values, right.values);
        if (!difference.any()) { continue; }
        if (first == shared) { first = i; }
        if (left.layer != last_layer) {
            ++divergent_layers;
            last_layer = left.layer;
        }
        if (verbose_stages) {
            std::printf("  L%-2u %-22s diffs %5zu/%-5zu max %.6g (%.2f bf16 ulp of %.4g)\n",
                        left.layer, left.name.c_str(), difference.differing, left.values.size(),
                        difference.max_abs, bf16_ulp(difference.scale) > 0.0 ? difference.max_abs / bf16_ulp(difference.scale) : 0.0,
                        difference.scale);
        }
    }
    if (first == shared) {
        std::printf("  every observed stage is bit-identical (%zu stages)\n", shared);
    } else {
        const auto& left = reference.stages[first];
        const auto& right = other.stages[first];
        const auto difference = compare(left.values, right.values);
        std::printf("  FIRST DIVERGENT STAGE: layer %u '%s' (%zu/%zu elements, max %.6g, %.2f bf16 ulp)\n",
                    left.layer, left.name.c_str(), difference.differing, left.values.size(),
                    difference.max_abs, bf16_ulp(difference.scale) > 0.0 ? difference.max_abs / bf16_ulp(difference.scale) : 0.0);
        std::printf("  divergent layers: %zu of %u\n", divergent_layers, reference.stages.back().layer + 1);
    }
    const auto logits = compare(reference.logits, other.logits);
    if (logits.any()) {
        std::size_t reference_argmax = 0, other_argmax = 0;
        for (std::size_t v = 1; v < reference.logits.size(); ++v) {
            if (reference.logits[v] > reference.logits[reference_argmax]) { reference_argmax = v; }
            if (other.logits[v] > other.logits[other_argmax]) { other_argmax = v; }
        }
        std::printf("  logits row: %zu/%zu differ, max %.6g; argmax %zu (%.4f) vs %zu (%.4f)\n",
                    logits.differing, reference.logits.size(), logits.max_abs, reference_argmax,
                    reference.logits[reference_argmax], other_argmax, other.logits[other_argmax]);
    } else {
        std::printf("  logits row: bit-identical\n");
    }
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') { artifact = std::getenv("INFERNIX_GEMMA4_31B_MTP_ARTIFACT"); }
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("skip: INFERNIX_GEMMA4_ARTIFACT (or INFERNIX_GEMMA4_31B_MTP_ARTIFACT) is required\n");
        return 77;
    }
    try {
        // INFERNIX_GEMMA4_DECODE_INVARIANT=on turns the width-invariant decode/verification routes on
        // and makes this test the gate: a column must then be bit-identical across widths, so any
        // stage or logits difference fails. Unset or off leaves the diagnostic record only.
        infernix::models::LoadOptions load;
        bool strict = false;
        if (const char* mode = std::getenv("INFERNIX_GEMMA4_DECODE_INVARIANT");
            mode != nullptr && *mode != '\0') {
            load.gemma4_decode_invariant = infernix::parse_gemma4_decode_invariant(mode);
            strict = load.gemma4_decode_invariant != infernix::Gemma4DecodeInvariant::Off;
        }
        std::printf("  decode invariant: %s (%s)\n",
                    infernix::gemma4_decode_invariant_name(load.gemma4_decode_invariant),
                    strict ? "asserting bit-identity" : "diagnostic only");
        Rig rig(artifact, 1024, load);
        const auto vocabulary = static_cast<std::uint32_t>(rig.model->config().text.vocab_size);
        auto program = std::make_unique<g4::Program>(*rig.parameters, rig.device, score_options());
        std::printf("31B column invariance: artifact %s, vocabulary %u, chunk %u, capture position %u\n",
                    artifact, vocabulary, kChunk, kPosition);

        const Tokens prefix = tokens(kPrefixTokens, 20261208U);
        const std::uint32_t column1 = prefix.back();
        Tokens w1 = prefix;
        w1.push_back(static_cast<TokenId>((column1 * 7U + 11U) % 30000U + 1000U));
        Tokens w2 = w1;
        w2.push_back(static_cast<TokenId>((column1 * 13U + 5U) % 30000U + 1000U));
        Tokens w2_alt = w1;
        w2_alt.push_back(static_cast<TokenId>((column1 * 29U + 997U) % 30000U + 1000U));
        Tokens w3 = w2;
        w3.push_back(static_cast<TokenId>((column1 * 17U + 23U) % 30000U + 1000U));
        Tokens w4 = w3;
        w4.push_back(static_cast<TokenId>((column1 * 19U + 41U) % 30000U + 1000U));
        Tokens w5 = w4;
        w5.push_back(static_cast<TokenId>((column1 * 23U + 59U) % 30000U + 1000U));
        Tokens w6 = w5;
        w6.push_back(static_cast<TokenId>((column1 * 31U + 77U) % 30000U + 1000U));
        // Width 7 against width 8: both take the same FP8 route for every projection and the head
        // (launch_ksplit<8> masks the unused columns), so column 0 can differ only where the call's
        // width reaches something else -- the attention context split.
        Tokens w7 = w6;
        w7.push_back(static_cast<TokenId>((column1 * 37U + 101U) % 30000U + 1000U));
        Tokens w8 = w7;
        w8.push_back(static_cast<TokenId>((column1 * 41U + 211U) % 30000U + 1000U));
        if (w2[512] == w2_alt[512]) { throw std::runtime_error("the column-1 probe tokens are equal"); }

        const Run one = run_columns(*program, *rig.frontend, w1, "w1");
        std::printf("  w1 %.1f ms\n", one.milliseconds);
        const Run two = run_columns(*program, *rig.frontend, w2, "w2");
        std::printf("  w2 %.1f ms\n", two.milliseconds);
        const Run two_alt = run_columns(*program, *rig.frontend, w2_alt, "w2-alt");
        std::printf("  w2-alt %.1f ms\n", two_alt.milliseconds);
        const Run three = run_columns(*program, *rig.frontend, w3, "w3");
        std::printf("  w3 %.1f ms\n", three.milliseconds);
        const Run four = run_columns(*program, *rig.frontend, w4, "w4");
        std::printf("  w4 %.1f ms\n", four.milliseconds);
        const Run five = run_columns(*program, *rig.frontend, w5, "w5");
        std::printf("  w5 %.1f ms\n", five.milliseconds);
        const Run six = run_columns(*program, *rig.frontend, w6, "w6");
        std::printf("  w6 %.1f ms\n", six.milliseconds);
        const Run seven = run_columns(*program, *rig.frontend, w7, "w7");
        std::printf("  w7 %.1f ms\n", seven.milliseconds);
        const Run eight = run_columns(*program, *rig.frontend, w8, "w8");
        std::printf("  w8 %.1f ms\n", eight.milliseconds);
        for (const Run* run : {&one, &two, &two_alt, &three, &four, &five, &six, &seven, &eight}) {
            if (run->logits.size() != vocabulary) {
                throw std::runtime_error(run->label + ": unexpected logits size");
            }
        }

        report(one, two, true);
        report(one, three, false);
        report(one, four, false);
        report(one, five, false);
        report(one, two_alt, false);
        report(two, two_alt, false);  // class (ii): column 0 must not move with column 1
        report(two, six, false);      // width dependence at fixed columns 0 and 1
        report(one, six, true);
        report(seven, eight, true);   // attention-split isolation: same projection route at 7 and 8

        // The gate (strict) and the always-required class (ii) check: column 0 is a function of its
        // own input and the prefix alone.
        int failures = 0;
        const auto require_identical = [&](const Run& reference, const Run& other, const char* what) {
            const auto difference = first_difference(reference, other);
            if (difference.stage == std::numeric_limits<std::size_t>::max() && !difference.logits) {
                std::printf("  ok  %s: every stage and the logits row bit-identical\n", what);
                return;
            }
            std::printf("  FAIL %s: ", what);
            if (difference.stage != std::numeric_limits<std::size_t>::max()) {
                std::printf("stage %zu (%s)\n", difference.stage,
                            difference.stage < reference.stages.size()
                                ? reference.stages[difference.stage].name.c_str()
                                : "<stage count differs>");
            }
            if (difference.logits) { std::printf(" logits row differs\n"); }
            ++failures;
        };
        require_identical(two, two_alt, "w2 vs w2-alt (cross-column contamination)");
        if (strict) {
            require_identical(one, two, "w1 vs w2, column 0");
            require_identical(one, three, "w1 vs w3, column 0");
            require_identical(one, four, "w1 vs w4, column 0");
            require_identical(one, five, "w1 vs w5, column 0");
            require_identical(one, six, "w1 vs w6, column 0");
            require_identical(one, seven, "w1 vs w7, column 0");
            require_identical(one, eight, "w1 vs w8, column 0");
            require_identical(seven, eight, "w7 vs w8, column 0");
        }
        if (failures != 0) {
            throw std::runtime_error(std::to_string(failures) +
                                     " column-invariance checks failed");
        }

        std::printf("\n31B column invariance: done\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "31B column invariance failed: %s\n", error.what());
        return 1;
    }
}
