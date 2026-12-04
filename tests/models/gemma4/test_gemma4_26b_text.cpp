// Real Google Gemma 4 26B-A4B text artifact: structural bank verification, resident load through the
// production loader, and teacher-forced BF16 logits/hidden states from actual attention-produced
// residuals. INFERNIX_GEMMA4_26B_TEXT selects the artifact; absent means skip (77).
//
// INFERNIX_GEMMA4_26B_TOKENS is a comma-separated token-id prefix (default: the eight-token fixture
// below). INFERNIX_GEMMA4_26B_OUT names a directory for the exact evidence: logits.f32 (one
// vocabulary row per scored position, FP32 widened from the engine's BF16), hidden.f32 ([layers]
// [hidden] at the last prompt token), and manifest.json. The HF comparison consumes those files.

#include "artifact/gemma4_expert_bank.h"
#include "artifact/reader.h"
#include "artifact/schema.h"
#include "infernix/engine.h"
#include "infernix/types.h"
#include "models/gemma4/load.h"
#include "models/gemma4/execution/parameters.h"
#include "models/gemma4/program/program.h"
#include "models/load_options.h"
#include "models/registry.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <span>
#include <string_view>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;

std::vector<TokenId> parse_tokens(const char* text) {
    std::vector<TokenId> out;
    const std::string value = text == nullptr ? "" : text;
    std::size_t begin = 0;
    while (begin < value.size()) {
        const auto end = value.find(',', begin);
        const auto part = value.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
        if (part.empty()) { throw std::runtime_error("empty token id"); }
        out.push_back(static_cast<TokenId>(std::stoul(part)));
        if (end == std::string::npos) { break; }
        begin = end + 1;
    }
    if (out.empty()) { throw std::runtime_error("no tokens supplied"); }
    return out;
}

void write_file(const std::filesystem::path& path, const void* data, std::size_t bytes) {
    std::ofstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot open " + path.string()); }
    stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!stream) { throw std::runtime_error("cannot write " + path.string()); }
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_26B_TEXT");
    if (artifact == nullptr || *artifact == '\0') {
        std::fprintf(stderr, "SKIP: INFERNIX_GEMMA4_26B_TEXT is not set\n");
        return 77;
    }
    try {
        // 1. Structural verification of every bank in the artifact, before any device allocation.
        artifact::Reader reader(artifact);
        std::size_t banks = 0;
        std::uint64_t bank_bytes = 0;
        for (std::size_t index = 0; index < reader.directory().objects.size(); ++index) {
            const auto& object = reader.directory().objects[index];
            if (!std::holds_alternative<artifact::TensorObject>(object)) { continue; }
            const artifact::ObjectHandle handle{index};
            const auto& geometry = reader.geometry(handle);
            if (geometry.layout != QuantLayout::Gemma4ExpertRsK64) { continue; }
            const auto bank = gemma4_expert_bank_geometry(geometry.format, geometry.shape);
            const auto bytes = reader.read_object(handle);
            const auto receipt = artifact::verify_gemma4_expert_bank(bank, bytes);
            if (receipt.experts != 128 || receipt.matrices != 3 * 128) {
                throw std::runtime_error("expert bank has the wrong expert/matrix count");
            }
            ++banks;
            bank_bytes += receipt.layer_bytes;
            std::printf("bank %zu: %s %llu bytes, %llu experts, %llu padding groups, verified\n", banks,
                        artifact::object_id(object).c_str(),
                        static_cast<unsigned long long>(receipt.layer_bytes),
                        static_cast<unsigned long long>(receipt.experts),
                        static_cast<unsigned long long>(receipt.padding_groups));
        }
        if (banks != 30) { throw std::runtime_error("expected 30 expert banks, found " + std::to_string(banks)); }
        std::printf("banks: %zu verified, %llu bytes\n", banks, static_cast<unsigned long long>(bank_bytes));

        const auto tokens = parse_tokens(std::getenv("INFERNIX_GEMMA4_26B_TOKENS"));
        EngineOptions options;
        options.artifact_path = artifact;
        options.purpose = EnginePurpose::CausalScoring;
        options.max_context = 512;
        options.prefill_chunk = 128;
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(512);
        options.use_cuda_graph = false;
        if (const char* host_experts = std::getenv("INFERNIX_GEMMA4_26B_HOST_EXPERTS");
            host_experts != nullptr && *host_experts != '\0') {
            const long count = std::strtol(host_experts, nullptr, 10);
            if (count < 0 || count >= 128) {
                throw std::runtime_error("INFERNIX_GEMMA4_26B_HOST_EXPERTS must be in [0,128)");
            }
            options.gemma4_host_experts = static_cast<std::uint32_t>(count);
        }
        // The prefill-bank profile is applied only to the arms that ask for it (the refusal checks
        // below keep the exact resident options).
        std::filesystem::path cold_profile;
        if (const char* profile = std::getenv("INFERNIX_GEMMA4_26B_COLD_PROFILE");
            profile != nullptr && *profile != '\0') {
            cold_profile = std::filesystem::path(profile);
        }
        std::uint32_t requested_offload_frames = 0;
        if (const char* offload = std::getenv("INFERNIX_GEMMA4_26B_OFFLOAD_FRAMES");
            offload != nullptr && *offload != '\0') {
            const long frames = std::strtol(offload, nullptr, 10);
            if (frames <= 0 || frames > 30L * 127L) {
                throw std::runtime_error("INFERNIX_GEMMA4_26B_OFFLOAD_FRAMES must be positive");
            }
            requested_offload_frames = static_cast<std::uint32_t>(frames);
        }
        // The Gemma4 head is BF16; scoring's FP32 mode is unsupported for this model.
        options.logits_dtype = LogitsDtype::BF16;
        // Capability admission: every unsupported cache/draft/logits combination must refuse during
        // plan_device, before the resident weights or KV are allocated.
        const auto expect_refused = [&](auto mutate, const char* needle) {
            std::fprintf(stderr, "check refusal: %s\n", needle); std::fflush(stderr);
            EngineOptions bad = options;
            mutate(bad);
            try {
                Engine rejected(bad);
                (void)rejected;
            } catch (const std::exception& error) {
                if (std::strstr(error.what(), needle) == nullptr) {
                    throw std::runtime_error(std::string("26B refusal does not name ") + needle +
                                             ": " + error.what());
                }
                return;
            }
            throw std::runtime_error(std::string("26B admission accepted a route without ") + needle);
        };
        expect_refused([](EngineOptions& bad) {
            bad.gemma4_key_only_kv = true;
            bad.kv_cache = KvCacheStorage::Fp8E4M3Row256;
        }, "26B MoE");
        expect_refused([](EngineOptions& bad) {
            bad.gemma4_sliding_kv = KvCacheStorage::Fp8E4M3Row256;
            bad.kv_cache = KvCacheStorage::Fp8E4M3Row256;
        }, "26B MoE");
        expect_refused([](EngineOptions& bad) {
            bad.purpose = EnginePurpose::Generation;
            bad.speculative.backend = SpeculativeBackend::Mtp;
            bad.speculative.draft_tokens = 1;
            bad.gemma4_host_experts = 32;
        }, "host-experts");
        expect_refused([](EngineOptions& bad) {
            bad.gemma4_host_experts = 32;
            bad.gemma4_offload_frames = 31;
        }, "mutually exclusive");
        expect_refused([](EngineOptions& bad) {
            // Scoring forces the eager path, so exercise the graph refusal on the generation route.
            bad.purpose = EnginePurpose::Generation;
            bad.use_cuda_graph = true;
            bad.gemma4_offload_frames = 30;
        }, "--no-cuda-graph");
        expect_refused([](EngineOptions& bad) { bad.gemma4_offload_frames = 1; }, "one frame per routed layer");
        // A text-only artifact has no assistant and refuses the resident route at config parse; a
        // text+mtp artifact (the MTP qualification build) admits it, so only assert the refusal when
        // the component is actually absent.
        if (!reader.directory().components.contains("mtp")) {
            expect_refused([](EngineOptions& bad) {
                bad.purpose = EnginePurpose::Generation;
                bad.speculative.backend = SpeculativeBackend::Mtp;
                bad.speculative.draft_tokens = 1;
                bad.gemma4_offload_frames = 0; // the absent-assistant refusal, not the offload+MTP one
            }, "MTP component");
        }
        expect_refused([](EngineOptions& bad) { bad.logits_dtype = LogitsDtype::FP32; }, "BF16");
        // Behavioral accounting: the static CPU prefix must add exactly its compact resident-bank
        // bytes to prepared device weights and to the fixed device total, while the MoE workspace
        // stays the same. This planning path needs no GPU.
        {
            auto base = models::load_options(options, models::Architecture::Gemma4);
            base.gemma4_host_experts = 0;
            auto host = base;
            host.gemma4_host_experts = 32;
            artifact::Reader accounting_reader(artifact);
            auto model_0 = models::gemma4::plan_model(models::gemma4::plan_load(accounting_reader, base));
            auto model_32 = models::gemma4::plan_model(models::gemma4::plan_load(accounting_reader, host));
            models::gemma4::ProgramOptions accounting;
            accounting.max_context = 2048;
            accounting.prefill_chunk = 128;
            accounting.kv_capacity_tokens = 2048;
            accounting.kv_cache = KvCacheStorage::BFloat16;
            accounting.sliding_kv_cache = KvCacheStorage::BFloat16;
            const auto plan_0 = models::gemma4::Program::plan_device(
                *model_0, accounting, model_0->config().text.vocab_size);
            const auto plan_32 = models::gemma4::Program::plan_device(
                *model_32, accounting, model_32->config().text.vocab_size);
            constexpr std::uint64_t kExpectedBank = 30ULL * 96ULL * 3'256'320ULL;
            constexpr std::uint64_t kFullBank = 30ULL * 128ULL * 3'256'320ULL;
            constexpr std::uint64_t kExpectedHost = 3'126'067'200ULL;
            const std::uint64_t storage_0 = model_0->storage_stats().device_capacity_bytes;
            const std::uint64_t storage_32 = model_32->storage_stats().device_capacity_bytes;
            const std::uint64_t derived_0 =
                models::gemma4::execution::Parameters::geometry(*model_0).derived_device_bytes;
            const std::uint64_t derived_32 =
                models::gemma4::execution::Parameters::geometry(*model_32).derived_device_bytes;
            const std::uint64_t row_scales = derived_0; // zero for this bank plan
            const std::uint64_t total_0 = storage_0 + plan_0.fixed_bytes();
            const std::uint64_t total_32 = storage_32 + plan_32.fixed_bytes();
            std::printf("accounting raw: storage0 %llu storage32 %llu derived0 %llu derived32 %llu "
                        "plan0 fixed %llu plan32 fixed %llu total0 %llu total32 %llu\n",
                        static_cast<unsigned long long>(storage_0),
                        static_cast<unsigned long long>(storage_32),
                        static_cast<unsigned long long>(derived_0),
                        static_cast<unsigned long long>(derived_32),
                        static_cast<unsigned long long>(plan_0.fixed_bytes()),
                        static_cast<unsigned long long>(plan_32.fixed_bytes()),
                        static_cast<unsigned long long>(total_0),
                        static_cast<unsigned long long>(total_32));
            if (plan_32.prepared_row_scales - plan_0.prepared_row_scales != kExpectedBank) {
                throw std::runtime_error("the static CPU prefix did not price exactly its compact resident bank");
            }
            if (plan_32.fixed_bytes() - plan_0.fixed_bytes() != kExpectedBank) {
                throw std::runtime_error("the static CPU prefix changed the fixed device total by another amount");
            }
            // Removing the 30 Streamed-bank objects also removes their arena alignment/packing:
            // 78,080 B measured on this artifact's plan. The bank bytes are exact below; this is not
            // a row-scale term (derived row scales are zero for this q4_g64/BF16 bank plan).
            constexpr std::uint64_t kRemovedArenaAlignment = 78'080ULL;
            if (storage_0 - storage_32 != kFullBank + kRemovedArenaAlignment) {
                throw std::runtime_error("the Streamed bank did not remove exactly the full bank plus its arena alignment");
            }
            if (static_cast<std::int64_t>(total_32) - static_cast<std::int64_t>(total_0) !=
                -static_cast<std::int64_t>(kExpectedHost + kRemovedArenaAlignment)) {
                throw std::runtime_error("the whole storage+fixed delta is not host prefix plus removed arena alignment");
            }
            if (derived_0 != 0 || derived_32 != kExpectedBank) {
                throw std::runtime_error("derived weights are not exactly the compact bank (row scales zero)");
            }
            if (plan_32.moe_workspace != plan_0.moe_workspace) {
                throw std::runtime_error("the static CPU prefix changed the MoE device workspace price");
            }
            std::printf("accounting exact: storage N0 %llu N32 %llu (delta -%llu); derived N0 %llu "
                        "N32 %llu; row scales/other %llu; compact bank %llu; host mmap %llu; fixed N0 "
                        "%llu N32 %llu; kv N0 %llu N32 %llu; workspace %llu; io %llu; state %llu; moe %llu; "
                        "storage+fixed N0 %llu N32 %llu (delta %+lld)\n",
                        static_cast<unsigned long long>(storage_0),
                        static_cast<unsigned long long>(storage_32),
                        static_cast<unsigned long long>(storage_0 - storage_32),
                        static_cast<unsigned long long>(derived_0),
                        static_cast<unsigned long long>(derived_32),
                        static_cast<unsigned long long>(row_scales),
                        static_cast<unsigned long long>(kExpectedBank),
                        static_cast<unsigned long long>(kExpectedHost),
                        static_cast<unsigned long long>(plan_0.fixed_bytes()),
                        static_cast<unsigned long long>(plan_32.fixed_bytes()),
                        static_cast<unsigned long long>(plan_0.kv),
                        static_cast<unsigned long long>(plan_32.kv),
                        static_cast<unsigned long long>(plan_0.workspace),
                        static_cast<unsigned long long>(plan_0.io),
                        static_cast<unsigned long long>(plan_0.state),
                        static_cast<unsigned long long>(plan_0.moe_workspace),
                        static_cast<unsigned long long>(total_0),
                        static_cast<unsigned long long>(total_32),
                        static_cast<long long>(static_cast<std::int64_t>(total_32) - static_cast<std::int64_t>(total_0)));
            if (std::getenv("INFERNIX_GEMMA4_ACCOUNTING_ONLY") != nullptr) { return 0; }
        }
        // One-process resident-vs-offload equality (the preregistered primary gate): two independent
        // Engine instances/openings, the same tokens, the same BF16 scoring options. The offload arm
        // scores the identical prefix three times so a later pass reuses the frames the earlier
        // policy promoted; the resident arm scores once. No tolerance is applied to the comparison.
        if (const char* compare = std::getenv("INFERNIX_GEMMA4_26B_COMPARE");
            compare != nullptr && std::strcmp(compare, "1") == 0) {
            const std::uint32_t frames = requested_offload_frames == 0
                                             ? 120U : requested_offload_frames;
            auto make_score = [&] {
                ScoreOptions out;
                out.top_k = 8;
                out.prompt_hidden_states = true;
                // One call returns at most kMaximumScoreLogitPositions logits; the score covers the
                // last positions of a 512-token prefix (every hidden state is still compared).
                const std::uint32_t scored = static_cast<std::uint32_t>(tokens.size()) - 1;
                const std::uint32_t first = scored > kMaximumScoreLogitPositions
                                                ? scored - kMaximumScoreLogitPositions : 0;
                for (std::uint32_t position = first; position + 1 < tokens.size(); ++position) {
                    out.logits_positions.push_back(position);
                }
                return out;
            };
            const auto run = [&](std::uint32_t offload_frames, int passes, ScoreOptions arm_score) {
                EngineOptions arm_options = options;
                arm_options.gemma4_offload_frames = offload_frames;
                if (offload_frames != 0) { arm_options.gemma4_prefill_cold = cold_profile; }
                Engine arm(arm_options);
                ScoreResult last;
                for (int pass = 0; pass < passes; ++pass) {
                    last = arm.score_tokens(tokens, 1, arm_score);
                }
                const auto host = arm.memory_summary().gemma4_host_experts;
                if (offload_frames != 0) {
                    if (!host || !host->offload) {
                        throw std::runtime_error("the offload arm reported no frame-tier counters");
                    }
                    if (arm_options.gemma4_prefill_cold.empty()) {
                        if (host->hits == 0 || host->host_slots == 0) {
                            throw std::runtime_error("the offload arm did not show mixed frame/CPU traffic");
                        }
                    } else {
                        if (host->prefill_device_calls == 0 || host->bank_copies == 0 ||
                            host->bank_copy_bytes == 0) {
                            throw std::runtime_error("the prefill bank arm ran no device-only block call");
                        }
                        std::printf("prefill bank arm: %u cold/layer, %llu device calls, %llu copies, "
                                    "%llu bytes, %llu us copy, %llu us exposed wait, %llu pinned B\n",
                                    host->bank_cold,
                                    static_cast<unsigned long long>(host->prefill_device_calls),
                                    static_cast<unsigned long long>(host->bank_copies),
                                    static_cast<unsigned long long>(host->bank_copy_bytes),
                                    static_cast<unsigned long long>(host->bank_copy_us),
                                    static_cast<unsigned long long>(host->bank_exposed_wait_us),
                                    static_cast<unsigned long long>(host->bank_pinned_bytes));
                    }
                    std::printf("offload arm: frames %u/%u, routed %llu, hits %llu, promotions %llu "
                                "(%llu B), CPU slots %llu, device slots %llu, D2H %llu B, H2D %llu B, "
                                "route %llu B, %llu syncs\n",
                                host->frames_backed, host->frames_requested,
                                static_cast<unsigned long long>(host->routed),
                                static_cast<unsigned long long>(host->hits),
                                static_cast<unsigned long long>(host->promotions),
                                static_cast<unsigned long long>(host->promotion_bytes),
                                static_cast<unsigned long long>(host->host_slots),
                                static_cast<unsigned long long>(host->resident_slots),
                                static_cast<unsigned long long>(host->d2h_bytes),
                                static_cast<unsigned long long>(host->h2d_bytes),
                                static_cast<unsigned long long>(host->route_upload_bytes),
                                static_cast<unsigned long long>(host->host_syncs));
                }
                return last;
            };
            std::fprintf(stderr, "compare: resident arm\n"); std::fflush(stderr);
            const auto resident = run(0, 1, make_score());
            std::fprintf(stderr, "compare: offload arm (%u frames)\n", frames); std::fflush(stderr);
            const auto offloaded = run(frames, cold_profile.empty() ? 3 : 1, make_score());
            std::fprintf(stderr, "compare: comparing\n"); std::fflush(stderr);
            const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
                return a.size() == b.size() &&
                       std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
            };
            if (!same(resident.logits, offloaded.logits)) {
                throw std::runtime_error("resident and streamed logits are not bit-identical");
            }
            if (!same(resident.hidden_states, offloaded.hidden_states)) {
                throw std::runtime_error("resident and streamed hidden states are not bit-identical");
            }
            if (resident.top_ids != offloaded.top_ids) {
                throw std::runtime_error("resident and streamed top-k ids differ");
            }
            std::printf("compare: resident and streamed logits/hidden/top-k bit-identical "
                        "(%zu logits, %zu hidden values, %zu top ids; 3 offload passes)\n",
                        resident.logits.size(), resident.hidden_states.size(),
                        resident.top_ids.size());
            return 0;
        }
        // The env-selected offload arm (non-compare runs); all refusal and accounting checks above
        // ran on the exact resident options, so they keep testing their own combinations.
        options.gemma4_offload_frames = requested_offload_frames;
        if (requested_offload_frames != 0) { options.gemma4_prefill_cold = cold_profile; }
        Engine engine(options);
        ScoreOptions score;
        score.top_k = 8;
        score.prompt_hidden_states = true;
        const char* geglu = std::getenv("INFERNIX_GEMMA4_26B_GEGLU");
        if (geglu != nullptr && std::strcmp(geglu, "two_round") == 0) {
            score.gemma4_hf_two_round_geglu = true;
        } else if (geglu != nullptr && *geglu != '\0' && std::strcmp(geglu, "one_round") != 0) {
            throw std::runtime_error("INFERNIX_GEMMA4_26B_GEGLU must be one_round or two_round");
        }
        for (std::uint32_t position = 0; position + 1 < tokens.size(); ++position) {
            score.logits_positions.push_back(position);
        }
        const char* stages = std::getenv("INFERNIX_GEMMA4_26B_STAGES");
        if (stages != nullptr && *stages != '\0') {
            const std::filesystem::path directory(stages);
            std::filesystem::create_directories(directory);
            const char* full = std::getenv("INFERNIX_GEMMA4_26B_STAGES_FULL");
            score.stage_full_columns = full != nullptr && std::strcmp(full, "1") == 0;
            const bool full_columns = score.stage_full_columns;
            score.stage_observer = [directory, full_columns](std::uint32_t layer,
                                                             std::string_view stage,
                                                             std::span<const float> values) {
                const auto name = "native_layer" + std::to_string(layer) + "_" +
                                  std::string(stage) + (full_columns ? "_full.f32" : ".f32");
                std::ofstream stream(directory / name, std::ios::binary);
                if (!stream) { throw std::runtime_error("cannot open stage " + name); }
                stream.write(reinterpret_cast<const char*>(values.data()),
                             static_cast<std::streamsize>(values.size() * sizeof(float)));
                if (!stream) { throw std::runtime_error("cannot write stage " + name); }
            };
        }
        const auto result = engine.score_tokens(tokens, 1, score);
        if (score.logits_positions.empty() ||
            result.logits.size() % score.logits_positions.size() != 0) {
            throw std::runtime_error("scoring returned a malformed logits matrix");
        }
        const auto vocabulary = result.logits.size() / score.logits_positions.size();
        std::printf("scored %zu positions, vocab %zu, hidden rows %u\n", result.logprobs.size(),
                    vocabulary, result.hidden_state_layers);
        for (std::size_t row = 0; row < score.logits_positions.size(); ++row) {
            const auto begin = row * (result.logits.size() / score.logits_positions.size());
            const auto end = begin + (result.logits.size() / score.logits_positions.size());
            const auto best = std::max_element(result.logits.begin() + static_cast<std::ptrdiff_t>(begin),
                                               result.logits.begin() + static_cast<std::ptrdiff_t>(end));
            std::printf("logits position %u: argmax %zu value %.9g\n", score.logits_positions[row],
                        static_cast<std::size_t>(best - (result.logits.begin() + static_cast<std::ptrdiff_t>(begin))),
                        *best);
        }
        if (const auto host = engine.memory_summary().gemma4_host_experts) {
            std::size_t covered = 0;
            for (std::uint32_t layer = 0; layer < 30 && layer < host->layers.size(); ++layer) {
                if (host->layers[layer].host_slots != 0 && host->layers[layer].resident_slots != 0) {
                    ++covered;
                }
            }
            std::printf("host experts: %u CPU / %u resident; slots %llu CPU, %llu resident; "
                        "%zu/30 layers both; D2H %llu B, H2D %llu B, %llu syncs\n",
                        host->host_experts, host->resident_experts,
                        static_cast<unsigned long long>(host->host_slots),
                        static_cast<unsigned long long>(host->resident_slots), covered,
                        static_cast<unsigned long long>(host->d2h_bytes),
                        static_cast<unsigned long long>(host->h2d_bytes),
                        static_cast<unsigned long long>(host->host_syncs));
        }
        const char* out = std::getenv("INFERNIX_GEMMA4_26B_OUT");
        if (out != nullptr && *out != '\0') {
            const std::filesystem::path directory(out);
            std::filesystem::create_directories(directory);
            write_file(directory / "logits.f32", result.logits.data(), result.logits.size() * sizeof(float));
            write_file(directory / "hidden.f32", result.hidden_states.data(),
                       result.hidden_states.size() * sizeof(float));
            std::ofstream manifest(directory / "manifest.json");
            manifest << "{\n";
            manifest << "  \"tokens\": [";
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                manifest << (i == 0 ? "" : ",") << tokens[i];
            }
            manifest << "],\n  \"first_target\": 1,\n";
            manifest << "  \"scored_positions\": " << result.logprobs.size() << ",\n";
            manifest << "  \"logit_positions\": [";
            for (std::size_t i = 0; i < score.logits_positions.size(); ++i) {
                manifest << (i == 0 ? "" : ",") << score.logits_positions[i];
            }
            manifest << "],\n";
            manifest << "  \"hidden_state_layers\": " << result.hidden_state_layers << ",\n";
            manifest << "  \"vocab\": " << (result.logits.size() / std::max<std::size_t>(1, score.logits_positions.size()))
                     << "\n}\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "26B text: %s\n", error.what());
        std::fflush(stderr);
        return 1;
    }
}
