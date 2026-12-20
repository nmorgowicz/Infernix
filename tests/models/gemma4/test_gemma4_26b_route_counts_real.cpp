// Real 26B-A4B route-count seam: the per-layer top-8 router ids a Program reports for every
// processed column must equal an independent stage capture of the same layer's router_ids, sum to
// eight ids per column, stay distinct and legal, and change no log-probability bit. The route
// observer is the diagnostic that feeds tools/route statistics; the stage observer is the separate
// §9.29 capture. INFERNIX_GEMMA4_ARTIFACT selects the q4_g64 text artifact (absent: skip, 77).

#include "prefix_real_support.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace prefix_real;

constexpr std::uint32_t kLayers = 30;
constexpr std::uint32_t kExperts = 128;
constexpr std::uint32_t kTopK = 8;

g4::ProgramOptions program_options(std::uint32_t chunk) {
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

struct Counts {
    std::array<std::array<std::uint64_t, kExperts>, kLayers> counts{};
    std::array<std::uint64_t, kLayers> columns{};
};

void require_layer(bool ok, std::uint32_t layer, const std::string& what) {
    if (!ok) {
        throw std::runtime_error("layer " + std::to_string(layer) + ": " + what);
    }
}

std::uint64_t sum_layer(const Counts& counts, std::uint32_t layer) {
    std::uint64_t total = 0;
    for (const auto value : counts.counts[layer]) { total += value; }
    return total;
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("skip: INFERNIX_GEMMA4_ARTIFACT is required\n");
        return 77;
    }
    try {
        Rig rig(artifact, 64);
        auto program = std::make_unique<g4::Program>(*rig.parameters, rig.device, program_options(64));
        const Tokens ids = tokens(16, 20261202);

        Counts observed;
        ScoreOptions observed_options;
        observed_options.route_observer = [&observed](std::uint32_t layer, std::uint32_t experts,
                                                      std::span<const std::uint32_t> route,
                                                      std::uint32_t columns) {
            require_layer(experts == kExperts && layer < kLayers && columns != 0,
                          layer, "unexpected route geometry");
            require_layer(route.size() == std::size_t{columns} * kTopK,
                          layer, "the id array is not eight ids per column");
            std::array<std::uint32_t, kTopK> seen{};
            for (std::uint32_t column = 0; column < columns; ++column) {
                for (std::uint32_t slot = 0; slot < kTopK; ++slot) {
                    const std::uint32_t id = route[std::size_t{column} * kTopK + slot];
                    require_layer(id < kExperts, layer, "an id is outside the expert bank");
                    for (std::uint32_t prior = 0; prior < slot; ++prior) {
                        require_layer(seen[prior] != id, layer, "an expert is routed twice in a column");
                    }
                    seen[slot] = id;
                    ++observed.counts[layer][id];
                }
            }
            observed.columns[layer] += columns;
        };
        const auto observed_result = program->causal_score(rig.frontend->prepare_tokens(ids), 1,
                                                           observed_options);

        Counts staged;
        ScoreOptions staged_options;
        staged_options.stage_full_columns = true;
        staged_options.stage_observer = [&staged](std::uint32_t layer, std::string_view name,
                                                  std::span<const float> values) {
            if (name != "router_ids") { return; }
            require_layer(layer < kLayers && values.size() % kTopK == 0, layer,
                          "the stage capture is not a whole number of top-8 columns");
            for (std::size_t slot = 0; slot < values.size(); ++slot) {
                const auto id = static_cast<std::uint32_t>(values[slot]);
                require_layer(id < kExperts, layer, "a staged id is outside the expert bank");
                ++staged.counts[layer][id];
            }
            staged.columns[layer] += values.size() / kTopK;
        };
        const auto staged_result = program->causal_score(rig.frontend->prepare_tokens(ids), 1,
                                                         staged_options);

        ScoreOptions plain_options;
        const auto plain_result = program->causal_score(rig.frontend->prepare_tokens(ids), 1,
                                                        plain_options);

        if (observed_result.logprobs != plain_result.logprobs) {
            throw std::runtime_error("the route observer changed the log-probabilities");
        }
        if (staged_result.logprobs != plain_result.logprobs) {
            throw std::runtime_error("the stage observer changed the log-probabilities");
        }
        if (observed_result.logprobs.size() != ids.size() - 1) {
            throw std::runtime_error("unexpected scored-column count");
        }
        const std::uint64_t expected_columns = ids.size() - 1;
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            require_layer(observed.columns[layer] == expected_columns, layer,
                          "the route observer missed processed columns");
            require_layer(staged.columns[layer] == expected_columns, layer,
                          "the stage capture missed processed columns");
            require_layer(sum_layer(observed, layer) == expected_columns * kTopK, layer,
                          "observed counts do not sum to top_k per column");
            require_layer(sum_layer(staged, layer) == expected_columns * kTopK, layer,
                          "staged counts do not sum to top_k per column");
            require_layer(observed.counts[layer] == staged.counts[layer], layer,
                          "route counts differ from the stage capture");
        }
        std::printf("route counts: %u layers x %u experts, %llu processed columns, %.0f routed slots; "
                    "stage capture identical; observers score-neutral\n",
                    kLayers, kExperts, static_cast<unsigned long long>(expected_columns),
                    static_cast<double>(expected_columns) * kTopK / 1.0);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "26B route counts failed: %s\n", error.what());
        return 1;
    }
}
