#include "models/load_options.h"
#include "core/temporary_switches.h"
#include "runtime/engine/gemma4_instance.h"
#include "models/gemma4/execution/layer_bank.h"
#include "core/vram_budget.h"
#include "runtime/engine/engine_plan.h"
#include "runtime/engine/kv_capacity.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <vector>
#include "runtime/engine/model_instance.h"

#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {

using infernix::EngineOptions;
using infernix::SpeculativeBackend;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

EngineOptions mtp_options() {
    EngineOptions options;
    options.logits_dtype = infernix::LogitsDtype::BF16;
    options.speculative.backend = SpeculativeBackend::Mtp;
    options.speculative.draft_tokens = 1;
    return options;
}

// Follow the Engine's artifact-independent Gemma option path. No model, device or artifact is opened.
EngineOptions normalize(EngineOptions options) {
    options = infernix::runtime::normalize_engine_options(
        std::move(options), infernix::models::Architecture::Gemma4);
    infernix::runtime::validate_gemma4_options(options);
    return options;
}

int refuses(EngineOptions options, const char* message) {
    try {
        (void)normalize(std::move(options));
    } catch (const std::invalid_argument&) {
        return 0;
    }
    return check(false, message);
}

int run() {
    int failures = 0;
    {
        using infernix::runtime::require_gemma4_resident_readings;
        infernix::VramSnapshot valid;
        valid.cuda_free = 0;
        valid.physical_free = 0;
        valid.has_budget = true;
        valid.has_local_usage = true;
        require_gemma4_resident_readings(valid); // Exhausted is a reading, not a missing reading.
        const auto missing_refused = [&](const infernix::VramSnapshot& reading) {
            try { require_gemma4_resident_readings(reading); }
            catch (const std::runtime_error&) { return true; }
            return false;
        };
        auto missing = valid;
        missing.cuda_free.reset();
        failures += check(missing_refused(missing), "resident admission accepted missing CUDA free");
        missing = valid;
        missing.physical_free.reset();
        failures += check(missing_refused(missing), "resident admission accepted missing physical free");
        missing = valid;
        missing.has_budget = false;
#ifdef _WIN32
        failures += check(missing_refused(missing), "resident admission accepted missing Windows budget");
        missing = valid;
        missing.has_local_usage = false;
        failures += check(missing_refused(missing), "resident admission accepted missing Windows usage");
#else
        failures += check(!missing_refused(missing), "resident admission required DXGI off Windows");
#endif
    }
    {
        // The report keeps vision separate, while native capacity owns the complete reservation.
        infernix::runtime::SequenceCapacityCurve native;
        native.main_page_tokens = 64;
        native.minimum_main_page_groups = 1;
        native.maximum_main_page_groups = 1;
        native.minimum_device_reservation_bytes = 5000;
        native.bytes_per_additional_main_page_group = 100;
        constexpr std::uint64_t vision = 2000, weights = 3000, headroom = 64;
        auto report_curve = native;
        report_curve.minimum_device_reservation_bytes -= vision;
        for (const auto delta : {0ULL, 1ULL}) {
            infernix::EnginePlan report;
            report.vram.weights_bytes = weights;
            report.vram.vision_bytes = vision;
            const auto fitted = infernix::runtime::plan_capacity(
                report, infernix::KvCapacityPolicy::automatic(), report_curve,
                native.minimum_device_reservation_bytes + headroom - vision - delta, headroom);
            bool native_fits = true;
            try {
                (void)infernix::runtime::resolve_kv_capacity(
                    infernix::KvCapacityPolicy::automatic(), native,
                    native.minimum_device_reservation_bytes + headroom - delta, headroom);
            } catch (const std::invalid_argument&) { native_fits = false; }
            failures += check(native_fits == fitted.has_value(),
                              "report and native complete reservation disagree at the vision boundary");
            failures += check(fitted.has_value() == (delta == 0), "vision plan boundary differs from native admission");
            failures += check(report.vram.planned_bytes == weights + native.minimum_device_reservation_bytes,
                              "vision plan report omitted or double charged vision");
        }
    }

    failures += check(!EngineOptions{}.max_context_auto && !EngineOptions{}.gemma4_key_only_kv,
                      "Gemma4 memory choices must remain opt-in");
    {
        bool removed = false;
        try { (void)infernix::temporary_switches::flag("INFERNIX_TMP_GEMMA4_KEY_ONLY_KV"); }
        catch (const std::logic_error&) { removed = true; }
        failures += check(removed, "the obsolete key-only environment switch is still registered");
    }
    {
        auto options = mtp_options();
        options.gemma4_key_only_kv = true;
        failures += refuses(options, "key-only KV accepted BF16 globals");
        options.kv_cache = infernix::KvCacheStorage::Fp8E4M3Row256;
        failures += check(normalize(options).gemma4_key_only_kv, "normalization dropped explicit key-only KV");
        options.max_context_auto = true;
        options.max_context = 131072;
        failures += refuses(options, "automatic context accepted an explicit KV capacity");
        options.kv_capacity = infernix::KvCapacityPolicy::automatic();
        failures += check(normalize(options).max_context_auto, "normalization dropped automatic context");
        options.vram_past_budget = true;
        failures += refuses(options, "automatic context allowed pageable past-budget startup");
    }
    for (const auto architecture : {infernix::models::Architecture::Qwen3_5,
                                    infernix::models::Architecture::Qwen4}) {
        for (const bool automatic : {false, true}) {
            auto options = mtp_options();
            options.artifact_path = "unused.infernix";
            options.max_context = 131072; // validate_engine_options requires a nonzero context
            options.purpose = infernix::EnginePurpose::Generation; // automatic context sizes a generation server
            options.gemma4_sliding_kv = infernix::KvCacheStorage::BFloat16; // a Qwen request carries no Gemma KV
            options.kv_capacity = infernix::KvCapacityPolicy::automatic(); // automatic context sizes the KV itself
            options.max_context_auto = automatic;
            options.gemma4_key_only_kv = !automatic;
            bool refused = false;
            std::string reason;
            try { infernix::runtime::validate_engine_options(options, architecture); }
            catch (const std::invalid_argument& error) { refused = true; reason = error.what(); }
            // Qwen4-35B-A3B with resident experts accepts automatic context (upstream), Qwen3.5 dense too.
            const bool expected = !automatic || (architecture != infernix::models::Architecture::Qwen3_5 &&
                                                 architecture != infernix::models::Architecture::Qwen4);
            if (refused != expected) {
                std::cerr << "automatic=" << automatic << " expected_refused=" << expected << " reason=" << reason
                          << '\n';
            }
            failures += check(refused == expected, "automatic Qwen context or Gemma-only key storage was misclassified");
        }
    }
    for (const auto architecture : {infernix::models::Architecture::Qwen3_5,
                                    infernix::models::Architecture::Qwen4}) {
        auto options = mtp_options();
        options.artifact_path = "unused.infernix";
        options.allow_shared_memory = true;
        bool refused = false;
        try { infernix::runtime::validate_engine_options(options, architecture); }
        catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "a non-Gemma family accepted shared GPU memory spill");
    }
    {
        auto options = mtp_options();
        options.media_preprocess_threads = 4;
        failures += refuses(options, "Gemma accepted --media-preprocess-threads, which nothing reads there");
        options = mtp_options();
        failures += check(normalize(options).media_preprocess_threads == 0,
                          "the media-preprocess-threads default changed on Gemma");
        // A Qwen family still accepts a nonzero count (the option matrix probes it per kind).
        options = mtp_options();
        options.artifact_path   = "unused.infernix";
        options.max_context     = 131072;
        options.purpose         = infernix::EnginePurpose::Generation;
        options.gemma4_sliding_kv = infernix::KvCacheStorage::BFloat16;
        options.kv_capacity     = infernix::KvCapacityPolicy::automatic();
        options.gemma4_key_only_kv = false;
        options.max_context_auto = false;
        options.media_preprocess_threads = 4;
        bool refused = false;
        try { (void)infernix::runtime::validate_engine_options(options, infernix::models::Architecture::Qwen3_5); }
        catch (const std::invalid_argument&) { refused = true; }
        failures += check(!refused, "Qwen3.5 refused --media-preprocess-threads");
    }
    {
        auto options = mtp_options();
        options.ablate_sidecar_path = "sidecar.json";
        failures += refuses(options, "Gemma silently accepted a Qwen ablation sidecar");
        options.ablate_sidecar_path.clear();
        options.lora_path = "adapter";
        failures += refuses(options, "Gemma silently accepted a dense Qwen LoRA adapter");
    }
    // The Q5-prefill opt-ins are valid options for every artifact (the native-Q5 trunk requirement is
    // the artifact-dependent Engine refusal, which the incremental-score fixture skips on); an unknown
    // mode is still refused here, and the parser names exactly the four modes.
    for (const auto mode : {infernix::Gemma4Q5Prefill::A16, infernix::Gemma4Q5Prefill::Fp8,
                            infernix::Gemma4Q5Prefill::Int8G32, infernix::Gemma4Q5Prefill::Int8G64}) {
        auto options = mtp_options();
        options.gemma4_q5_prefill = mode;
        failures += check(normalize(options).gemma4_q5_prefill == mode, "normalization dropped a Q5-prefill mode");
    }
    {
        auto options = mtp_options();
        options.gemma4_q5_prefill = static_cast<infernix::Gemma4Q5Prefill>(99);
        failures += refuses(options, "an unknown Q5-prefill mode validated");
        bool parser_refused = false;
        try { (void)infernix::parse_gemma4_q5_prefill("int4"); }
        catch (const std::invalid_argument&) { parser_refused = true; }
        failures += check(parser_refused, "the Q5-prefill parser accepted an unknown mode");
    }
    for (const auto mode : {infernix::Gemma4Fp8PrefillSplitK::Off, infernix::Gemma4Fp8PrefillSplitK::On}) {
        auto options = mtp_options();
        options.gemma4_fp8_prefill_split_k = mode;
        const auto normalized = normalize(options);
        failures += check(normalized.gemma4_fp8_prefill_split_k == mode,
                          "normalization dropped a FP8 prefill split-K mode");
        failures += check(infernix::models::load_options(normalized, infernix::models::Architecture::Gemma4)
                                  .gemma4_fp8_prefill_split_k == mode,
                          "Gemma4 load options dropped a FP8 prefill split-K mode");
        failures += check(infernix::models::load_options(normalized, infernix::models::Architecture::Qwen3_5)
                                  .gemma4_fp8_prefill_split_k == infernix::Gemma4Fp8PrefillSplitK::Off,
                          "non-Gemma load options retained FP8 prefill split-K");
    }
    {
        auto options = mtp_options();
        options.gemma4_fp8_prefill_split_k = static_cast<infernix::Gemma4Fp8PrefillSplitK>(99);
        failures += refuses(options, "an unknown FP8 prefill split-K mode validated");
        bool parser_refused = false;
        try { (void)infernix::parse_gemma4_fp8_prefill_split_k("maybe"); }
        catch (const std::invalid_argument&) { parser_refused = true; }
        failures += check(parser_refused, "the FP8 prefill split-K parser accepted an unknown mode");
    }
    {
        auto options = mtp_options();
        options.artifact_path = "unused.infernix";
        options.gemma4_q5_prefill = infernix::Gemma4Q5Prefill::Int8G32;
        bool refused = false;
        try { infernix::runtime::validate_engine_options(options, infernix::models::Architecture::Qwen3_5); }
        catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "a non-Gemma family accepted a Q5-prefill opt-in");
    }
    {
        auto options = mtp_options();
        options.artifact_path = "unused.infernix";
        options.gemma4_fp8_prefill_split_k = infernix::Gemma4Fp8PrefillSplitK::On;
        bool refused = false;
        try { infernix::runtime::validate_engine_options(options, infernix::models::Architecture::Qwen3_5); }
        catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "a non-Gemma family accepted FP8 prefill split-K");
    }
    // Non-affine context-dependent reservation: workspace/table steps belong to each candidate,
    // not to one high-ceiling curve reused with a smaller KV count.
    const auto reservation = [](std::uint32_t context) {
        return std::size_t{2000} + context * 3ULL + ((context + 4095U) / 4096U) * 700ULL;
    };
    for (const auto boundary : {9216U, 12288U, 12352U, 32768U, 131072U}) {
        std::uint32_t calls = 0;
        const auto resolved = infernix::runtime::resolve_gemma4_auto_context(
            262144, reservation(boundary) + 1000, 1000,
            [&](std::uint32_t candidate) {
                ++calls;
                failures += check(candidate >= 9216 && candidate <= 131072 && candidate % 64 == 0,
                                  "auto context planned outside the page-aligned usable range");
                return reservation(candidate);
            });
        failures += check(resolved == boundary && calls <= 15,
                          "auto context did not find the exact bounded-search resident fit");
    }
    failures += check(infernix::runtime::resolve_gemma4_auto_context(
                          12345, reservation(131072), 0, reservation) == 12288,
                      "native/explicit upper ceiling must round down to a page");
    for (const auto available : {std::size_t{999}, static_cast<std::size_t>(reservation(9216) + 999)}) {
        bool refused = false;
        try { (void)infernix::runtime::resolve_gemma4_auto_context(131072, available, 1000, reservation); }
        catch (const std::runtime_error&) { refused = true; }
        failures += check(refused, "auto context shrank below 9216 or consumed required headroom");
    }
    {
        bool refused = false;
        try { (void)infernix::runtime::resolve_gemma4_auto_context(9215, reservation(131072), 0, reservation); }
        catch (const std::runtime_error&) { refused = true; }
        failures += check(refused, "auto context accepted an artifact ceiling below the usable minimum");
    }

    // --allow-shared-memory: a start that cannot fit resident takes the usable minimum instead of refusing,
    // while anything that does fit keeps its exact resident size and a ceiling below the minimum still refuses.
    for (const auto available : {std::size_t{999}, static_cast<std::size_t>(reservation(9216) + 999)}) {
        failures += check(infernix::runtime::resolve_gemma4_auto_context(131072, available, 1000, reservation, true) == 9216,
                          "shared-memory auto context did not fall back to the usable minimum");
    }
    failures += check(infernix::runtime::resolve_gemma4_auto_context(
                          262144, reservation(32768) + 1000, 1000, reservation, true) == 32768,
                      "shared-memory auto context shrank a context that fits resident");
    {
        bool refused = false;
        try { (void)infernix::runtime::resolve_gemma4_auto_context(9215, 0, 0, reservation, true); }
        catch (const std::runtime_error&) { refused = true; }
        failures += check(refused, "shared-memory auto context accepted a ceiling below the usable minimum");
    }
    {
        infernix::runtime::SequenceCapacityCurve curve;
        curve.main_page_tokens = 64;
        curve.minimum_main_page_groups = 1;
        curve.maximum_main_page_groups = 4096;
        curve.minimum_device_reservation_bytes = 5000;
        curve.bytes_per_additional_main_page_group = 100;
        const auto needed = curve.reservation_bytes(144) + 77;
        failures += check(infernix::runtime::gemma4_shared_memory_room(curve, 10, 9216, 77) == needed,
                          "shared-memory room did not count the reservation of the context plus headroom");
        failures += check(infernix::runtime::gemma4_shared_memory_room(curve, needed + 1, 9216, 77) == needed + 1,
                          "shared-memory room reduced free memory that already fits");
        failures += check(infernix::runtime::gemma4_shared_memory_room(curve, 0, 1U << 30, 0) ==
                              curve.reservation_bytes(4096),
                          "shared-memory room did not clamp to the curve's maximum");
    }

    // The optional V shadow: admission resolves the pinned plan with the ordinary policy, applies the
    // full automatic reserve only to the shadow candidate (including explicit KV, which ignores
    // headroom), and never stacks the automatic-context and auto-cold margins. Exact byte/token
    // thresholds on synthetic curves.
    {
        using infernix::runtime::SequenceCapacityCurve;
        constexpr std::size_t mib = 1ULL << 20;
        const auto make_curve = [](std::size_t base, std::uint32_t maximum_groups) {
            SequenceCapacityCurve out;
            out.main_page_tokens = 64;
            out.minimum_main_page_groups = 1;
            out.maximum_main_page_groups = maximum_groups;
            out.minimum_device_reservation_bytes = base;
            out.bytes_per_additional_main_page_group = 8 * mib;
            return out;
        };
        const infernix::KvCapacityPolicy automatic = infernix::KvCapacityPolicy::automatic();
        const infernix::KvCapacityPolicy explicit_512 =
            infernix::KvCapacityPolicy::explicit_capacity(512);

        using infernix::runtime::gemma4_shadow_reserve_headroom;
        constexpr std::uint64_t auto_9216 = 160ULL * mib + 4096ULL * 9216ULL;   // 196 MiB
        constexpr std::uint64_t auto_131k = 160ULL * mib + 4096ULL * 131072ULL; // 672 MiB
        failures += check(gemma4_shadow_reserve_headroom(1000, 0, 0) == 1000,
                          "shadow admission added a reserve without an automatic choice");
        failures += check(gemma4_shadow_reserve_headroom(1000, 0, 500 * mib) == 1000 + 500 * mib,
                          "shadow admission dropped the auto-cold margin");
        failures += check(gemma4_shadow_reserve_headroom(1000, 9216, 0) == 1000 + auto_9216,
                          "shadow admission dropped the per-token automatic-context allowance at 9216 tokens");
        failures += check(gemma4_shadow_reserve_headroom(1000, 131072, 0) == 1000 + auto_131k,
                          "shadow admission dropped the per-token automatic-context allowance at 131072 tokens");
        failures += check(gemma4_shadow_reserve_headroom(1000, 131072, 500 * mib) == 1000 + auto_131k,
                          "shadow admission stacked the automatic-context allowance on the auto-cold margin");
        failures += check(gemma4_shadow_reserve_headroom(1000, 131072, 1024 * mib) == 1000 + 1024 * mib,
                          "shadow admission dropped the larger auto-cold margin");
        failures += check(gemma4_shadow_reserve_headroom(1000, 131072, auto_131k) == 1000 + auto_131k,
                          "shadow admission stacked equal automatic reserves");

        // Issue 1: the pinned fit uses ordinary headroom; the reserve applies only to the shadow.
        const auto plain_small = make_curve(256 * mib, 16);
        const auto shadow_small = make_curve(256 * mib + 128 * mib, 16);
        const std::size_t plain_room = 1 * mib + 256 * mib + 8 * mib; // 2 pages = 128 tokens
        const std::size_t shadow_room = 1 * mib + 500 * mib + 384 * mib + 8 * mib;
        const auto admitted = infernix::runtime::admit_gemma4_value_shadow(
            automatic, plain_small, plain_room, shadow_small, shadow_room, 1 * mib, 0, 500 * mib);
        failures += check(admitted.admitted && admitted.plain_tokens == 128 && admitted.shadow_tokens == 128,
                          "the reserve headroom changed the pinned resolution or admitted shadow");
        const auto shadow_short = infernix::runtime::admit_gemma4_value_shadow(
            automatic, plain_small, plain_room, shadow_small, shadow_room - 1, 1 * mib, 0, 500 * mib);
        failures += check(!shadow_short.admitted && shadow_short.plain_tokens == 128 && shadow_short.shadow_tokens == 64,
                          "shadow admission let the shadow consume the auto-cold reserve or charged the pinned fit");

        // Issue 2: automatic context at 131072 keeps its full 672 MiB allowance in admission.
        const auto plain_wide = make_curve(256 * mib, 64);
        const auto shadow_wide = make_curve(256 * mib + 128 * mib, 64);
        const std::size_t plain_wide_room = 1 * mib + 256 * mib + 56 * mib; // 8 pages = 512 tokens
        const std::size_t shadow_wide_exact =
            1 * mib + auto_131k + 384 * mib + 56 * mib;
        const auto wide_ok = infernix::runtime::admit_gemma4_value_shadow(
            automatic, plain_wide, plain_wide_room, shadow_wide, shadow_wide_exact,
            1 * mib, 131072, 0);
        failures += check(wide_ok.admitted && wide_ok.plain_tokens == 512 && wide_ok.shadow_tokens == 512,
                          "admission refused a shadow that fit beside the full 131k automatic reserve");
        const auto wide_short = infernix::runtime::admit_gemma4_value_shadow(
            automatic, plain_wide, plain_wide_room, shadow_wide, shadow_wide_exact - 1,
            1 * mib, 131072, 0);
        failures += check(!wide_short.admitted && wide_short.plain_tokens == 512 && wide_short.shadow_tokens == 448,
                          "admission ignored one byte of the 131k per-token automatic reserve");
        const auto wide_old = infernix::runtime::admit_gemma4_value_shadow(
            automatic, plain_wide, plain_wide_room, shadow_wide,
            1 * mib + 160 * mib + 384 * mib + 56 * mib, 1 * mib, 131072, 0);
        failures += check(!wide_old.admitted && wide_old.plain_tokens == 512 && wide_old.shadow_tokens == 0,
                          "admission kept the fixed 160 MiB margin and dropped the per-token reserve");

        // Issue 3: explicit KV ignores headroom, so the candidate deducts the reserve itself and the
        // pinned explicit fit stays on the ordinary policy.
        const std::size_t explicit_plain_room = 256 * mib + 56 * mib; // 8 pages = 512 tokens
        const std::size_t explicit_shadow_reservation = 384 * mib + 56 * mib;
        const auto explicit_ok = infernix::runtime::admit_gemma4_value_shadow(
            explicit_512, plain_small, explicit_plain_room, shadow_small,
            500 * mib + explicit_shadow_reservation, 1 * mib, 0, 500 * mib);
        failures += check(explicit_ok.admitted && explicit_ok.plain_tokens == 512 &&
                              explicit_ok.shadow_tokens == 512,
                          "explicit admission charged ordinary headroom or refused a reserve-protected shadow");
        const auto explicit_short = infernix::runtime::admit_gemma4_value_shadow(
            explicit_512, plain_small, explicit_plain_room, shadow_small,
            500 * mib + explicit_shadow_reservation - 1, 1 * mib, 0, 500 * mib);
        failures += check(!explicit_short.admitted && explicit_short.plain_tokens == 512 &&
                              explicit_short.shadow_tokens == 0,
                          "explicit admission let the shadow consume the auto-cold reserve");
        const auto explicit_wide = infernix::runtime::admit_gemma4_value_shadow(
            explicit_512, plain_small, explicit_plain_room, shadow_small,
            auto_131k + explicit_shadow_reservation, 1 * mib, 131072, 0);
        failures += check(explicit_wide.admitted && explicit_wide.shadow_tokens == 512,
                          "explicit admission did not protect the full 131k automatic reserve");
        const auto explicit_wide_old = infernix::runtime::admit_gemma4_value_shadow(
            explicit_512, plain_small, explicit_plain_room, shadow_small,
            160 * mib + explicit_shadow_reservation, 1 * mib, 131072, 0);
        failures += check(!explicit_wide_old.admitted && explicit_wide_old.plain_tokens == 512 &&
                              explicit_wide_old.shadow_tokens == 0,
                          "explicit admission dropped the per-token automatic reserve");

        // The final real budget: the admitted shadow is fit once more beside the reserves; every
        // fit stays exact at the threshold in both directions, and the pinned curve never sees the
        // shadow reserve.
        using infernix::runtime::fit_gemma4_value_shadow_final;
        const auto final_wide = make_curve(256 * mib, 64);
        const std::size_t final_reservation = 256 * mib + 32 * mib; // 5 pages = 320 tokens
        failures += check(fit_gemma4_value_shadow_final(automatic, final_wide,
                                                        1 * mib + auto_131k + final_reservation,
                                                        1 * mib, 131072, 0) == 320,
                          "the final fit refused the exact 131k reserve boundary");
        failures += check(fit_gemma4_value_shadow_final(automatic, final_wide,
                                                        1 * mib + auto_131k + final_reservation - 1,
                                                        1 * mib, 131072, 0) == 256,
                          "the final fit did not clamp one byte past the 131k reserve");
        failures += check(fit_gemma4_value_shadow_final(automatic, final_wide,
                                                        1 * mib + 500 * mib + final_reservation,
                                                        1 * mib, 0, 500 * mib) == 320,
                          "the final fit refused the exact auto-cold boundary");
        failures += check(fit_gemma4_value_shadow_final(automatic, final_wide,
                                                        1 * mib + 500 * mib + final_reservation - 1,
                                                        1 * mib, 0, 500 * mib) == 256,
                          "the final fit did not clamp one byte past the auto-cold reserve");
        failures += check(fit_gemma4_value_shadow_final(automatic, final_wide,
                                                        1 * mib + 500 * mib + final_reservation,
                                                        1 * mib, 9216, 500 * mib) == 320,
                          "the final fit stacked the 9216-token allowance on a larger cold margin");
        failures += check(fit_gemma4_value_shadow_final(automatic, final_wide,
                                                        1 * mib + 1024 * mib + final_reservation,
                                                        1 * mib, 131072, 1024 * mib) == 320,
                          "the final fit stacked a larger auto-cold margin on the 131k allowance");
        failures += check(fit_gemma4_value_shadow_final(explicit_512, plain_small,
                                                        500 * mib + 312 * mib,
                                                        1 * mib, 0, 500 * mib) == 512,
                          "the final explicit fit charged ordinary headroom or dropped the reserve");
        failures += check(fit_gemma4_value_shadow_final(explicit_512, plain_small,
                                                        500 * mib + 312 * mib - 1,
                                                        1 * mib, 0, 500 * mib) == 0,
                          "the final explicit fit let the shadow consume the cold reserve");
        failures += check(fit_gemma4_value_shadow_final(explicit_512, plain_small,
                                                        auto_131k + 312 * mib,
                                                        1 * mib, 131072, 0) == 512,
                          "the final explicit fit did not protect the 131k automatic reserve");
        failures += check(fit_gemma4_value_shadow_final(explicit_512, plain_small,
                                                        auto_131k + 312 * mib - 1,
                                                        1 * mib, 131072, 0) == 0,
                          "the final explicit fit ignored the per-token automatic reserve");
        failures += check(fit_gemma4_value_shadow_final(automatic, final_wide,
                                                        final_reservation,
                                                        0, 0, 0) == 320,
                          "the final fit with no automatic choice changed ordinary policy");
    }

    // --gemma4-prefill-cold auto: the margin rule, the picker over fake per-rung room, and the option refusals.
    {
        constexpr std::uint64_t mib = 1ULL << 20;
        using infernix::runtime::gemma4_auto_cold_margin;
        failures += check(gemma4_auto_cold_margin(262144, 2048) == 1024 * mib &&
                              gemma4_auto_cold_margin(131073, 2048) == 1024 * mib,
                          "auto cold margin above 131k at chunk 2048 must be 1 GiB");
        failures += check(gemma4_auto_cold_margin(131072, 2048) == 500 * mib &&
                              gemma4_auto_cold_margin(262144, 512) == 500 * mib,
                          "auto cold margin otherwise must be the 500 MiB floor");
        using Room = std::vector<std::optional<std::uint64_t>>;
        const auto pick = [&](const Room& room, std::uint64_t margin) {
            return infernix::runtime::pick_gemma4_auto_cold(
                room.size(), [&](std::size_t i) { return room[i]; }, margin);
        };
        auto result = pick({2000 * mib, 3000 * mib, 4000 * mib}, 1024 * mib);
        failures += check(result.index == 0 && result.margin_met && result.left_bytes == 2000 * mib,
                          "auto cold did not take the lightest rung that leaves the margin");
        result = pick({345 * mib, 1058 * mib, 1833 * mib}, 1024 * mib);
        failures += check(result.index == 1 && result.margin_met, "auto cold did not step to the second rung");
        result = pick({std::nullopt, 900 * mib, 1833 * mib}, 1024 * mib);
        failures += check(result.index == 2 && result.margin_met && result.left_bytes == 1833 * mib,
                          "auto cold did not step to the deepest rung");
        result = pick({100 * mib, 400 * mib, 700 * mib}, 1024 * mib);
        failures += check(result.index == 2 && !result.margin_met && result.floor_met && result.left_bytes == 700 * mib,
                          "auto cold did not fall back to the deepest rung with the floor held");
        result = pick({std::nullopt, std::nullopt, 300 * mib}, 500 * mib);
        failures += check(result.index == 2 && !result.margin_met && !result.floor_met,
                          "auto cold must flag a deepest rung below the floor");
        result = pick({std::nullopt, std::nullopt, std::nullopt}, 500 * mib);
        failures += check(result.index == 2 && !result.floor_met && result.left_bytes == 0,
                          "auto cold must fall to the deepest rung when nothing fits");
        bool refused = false;
        try { (void)infernix::runtime::pick_gemma4_auto_cold(0, [](std::size_t) { return std::nullopt; }, 0); }
        catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "auto cold picked from an empty ladder");

        auto options = mtp_options();
        options.gemma4_prefill_cold_auto = "profiles";
        failures += check(normalize(options).gemma4_prefill_cold_auto == "profiles",
                          "auto cold alone must be accepted");
        auto with_file = options;
        with_file.gemma4_prefill_cold = "cold-64.txt";
        failures += refuses(with_file, "auto cold accepted an explicit cold file");
        auto with_frames = options;
        with_frames.gemma4_offload_frames = 1920;
        failures += refuses(with_frames, "auto cold accepted explicit offload frames");
        auto with_host = options;
        with_host.gemma4_host_experts = 8;
        failures += refuses(with_host, "auto cold accepted host experts");

        // The ladder: a directory's cold-64/72/80 lists (a cold-56 list there is explicit-only), or a file list.
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / "infernix-auto-cold-ladder-test";
        fs::remove_all(dir);
        fs::create_directories(dir);
        const auto write_profile = [&](const char* name, int cold) {
            std::ofstream out(dir / name);
            out << "# test\ngemma4-prefill-cold 1\n";
            for (int layer = 0; layer < 2; ++layer) {
                out << "layer " << layer << ' ' << cold;
                for (int e = 0; e < cold; ++e) { out << ' ' << e; }
                out << '\n';
            }
        };
        write_profile("dc26b-cold-80.txt", 5);
        write_profile("dc26b-cold-64.txt", 3);
        write_profile("dc26b-cold-72.txt", 4);
        write_profile("dc26b-cold-56.txt", 2);
        using infernix::models::gemma4::execution::resolve_cold_candidates;
        const auto ladder = resolve_cold_candidates(dir.string());
        failures += check(ladder.size() == 3 && ladder[0].cold == 3 && ladder[1].cold == 4 && ladder[2].cold == 5 &&
                              ladder[0].layers == 2 && ladder[0].path.filename() == "dc26b-cold-64.txt",
                          "the auto ladder is not the directory's cold-64/72/80 lists, lightest first");
        const auto listed = resolve_cold_candidates((dir / "dc26b-cold-80.txt").string() + "," +
                                                    (dir / "dc26b-cold-56.txt").string());
        failures += check(listed.size() == 2 && listed[0].cold == 2 && listed[1].cold == 5,
                          "an auto file list must be ordered by its cold counts");
        for (const auto& bad : {(dir / "missing").string(), dir.string() + "-empty",
                                (dir / "dc26b-cold-64.txt").string() + "," + (dir / "dc26b-cold-64.txt").string()}) {
            bool rejected = false;
            try { (void)resolve_cold_candidates(bad); }
            catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "an unusable auto ladder was accepted");
        }
        fs::remove_all(dir);
    }

    for (std::uint32_t width = 1; width <= 7; ++width) {
        auto options = mtp_options();
        options.speculative.draft_tokens = width;
        const auto out = normalize(options);
        failures += check(out.speculative.backend == SpeculativeBackend::Mtp &&
                              out.speculative.draft_tokens == width && !out.speculative.draft_tokens_auto,
                          "fixed Gemma4 MTP width was changed");
    }
    {
        auto options = mtp_options();
        options.speculative.backend = SpeculativeBackend::None;
        options.speculative.draft_tokens = 0;
        const auto out = normalize(options);
        failures += check(out.speculative.backend == SpeculativeBackend::None && out.speculative.draft_tokens == 0,
                          "plain Gemma4 decoding was not preserved");
    }
    {
        auto options = mtp_options();
        options.speculative.draft_tokens = 0;
        options.speculative.draft_tokens_auto = true;
        const auto out = normalize(options);
        failures += check(out.speculative.backend == SpeculativeBackend::Mtp &&
                              out.speculative.draft_tokens == 6 && !out.speculative.draft_tokens_auto,
                          "Gemma4 automatic MTP length did not resolve to fixed six");
        for (std::uint32_t ceiling = 1; ceiling <= 7; ++ceiling) {
            options.speculative.draft_tokens = ceiling;
            const auto capped = normalize(options);
            failures += check(capped.speculative.draft_tokens == ceiling && !capped.speculative.draft_tokens_auto,
                              "Gemma4 automatic MTP lost an explicit ceiling");
        }
    }
    for (const auto width : {0U, 8U}) {
        auto options = mtp_options();
        options.speculative.draft_tokens = width;
        failures += refuses(options, "Gemma4 accepted an invalid fixed MTP width");
    }
    {
        auto options = mtp_options();
        options.speculative.draft_tokens = 8;
        options.speculative.draft_tokens_auto = true;
        failures += refuses(options, "Gemma4 accepted an invalid automatic MTP ceiling");
    }
    for (const auto backend : {SpeculativeBackend::DFlash, SpeculativeBackend::DFlash2}) {
        auto options = mtp_options();
        options.speculative.backend = backend;
        failures += refuses(options, "Gemma4 accepted an unsupported backend");
    }
    {
        auto options = mtp_options();
        options.speculative.backend_auto = true;
        failures += refuses(options, "normalization accepted an unresolved automatic backend");
    }
    {
        auto options = mtp_options();
        options.speculative.proposal_head = infernix::ProposalHead::Optimized;
        failures += refuses(options, "Gemma4 accepted an unsupported proposal head");
    }
    // Adaptive MTP drafting (--spec-min-p): only the measured pairs, 0.9 beside six drafts (26B-A4B) or three (dense
    // 31B), resident on CUDA graphs. Any other floor (zero included, and the float next to 0.9), depth, placement, or a
    // floor under auto is refused, never ignored or rounded onto a qualified route. The family-blind validation admits
    // either depth; the family's own depth is checked where the family is known (apply_gemma4_mtp_default, Program).
    {
        auto adaptive = mtp_options();
        adaptive.speculative.draft_tokens = 6;
        adaptive.speculative.draft_min_p = 0.9F;
        const auto out = normalize(adaptive);
        failures += check(out.speculative.draft_tokens == 6 && out.speculative.draft_min_p == 0.9F &&
                              !out.speculative.draft_tokens_auto,
                          "the qualified adaptive pair did not survive normalization");
        for (const float floor : {0.0F, 0.5F, 0.89F, std::nextafter(0.9F, 1.0F), std::nextafter(0.9F, 0.0F), 1.0F}) {
            auto options = adaptive;
            options.speculative.draft_min_p = floor;
            failures += refuses(options, "Gemma4 accepted an unqualified adaptive floor");
        }
        for (const std::uint32_t depth : {1U, 2U, 4U, 5U, 7U}) {
            auto options = adaptive;
            options.speculative.draft_tokens = depth;
            failures += refuses(options, "Gemma4 accepted the adaptive floor beside an unqualified depth");
        }
        auto automatic = adaptive;
        automatic.speculative.draft_tokens = 0;
        automatic.speculative.draft_tokens_auto = true;
        failures += refuses(automatic, "Gemma4 let --draft-tokens auto carry the adaptive floor onto its fixed six");
        auto eager = adaptive;
        eager.use_cuda_graph = false;
        failures += refuses(eager, "Gemma4 accepted adaptive drafting without CUDA graphs");
        auto frames = adaptive;
        frames.gemma4_offload_frames = 1920;
        failures += refuses(frames, "Gemma4 accepted adaptive drafting with offload frames");
        auto host_experts = adaptive;
        host_experts.gemma4_host_experts = 8;
        failures += refuses(host_experts, "Gemma4 accepted adaptive drafting with host experts");
        auto cold_auto = adaptive;
        cold_auto.gemma4_prefill_cold_auto = "cold-profiles";
        failures += refuses(cold_auto, "Gemma4 accepted adaptive drafting with an automatic cold list");
        auto off = adaptive;
        off.speculative.backend = SpeculativeBackend::None;
        off.speculative.draft_tokens = 0;
        failures += refuses(off, "a floor without MTP drafting was accepted");
    }
    // The dense 31B's adaptive pair, --draft-tokens 3 --spec-min-p 0.9: the same floor, placement and auto rules.
    {
        auto dense = mtp_options();
        dense.speculative.draft_tokens = 3;
        dense.speculative.draft_min_p = 0.9F;
        const auto out = normalize(dense);
        failures += check(out.speculative.draft_tokens == 3 && out.speculative.draft_min_p == 0.9F &&
                              !out.speculative.draft_tokens_auto && out.use_cuda_graph,
                          "the dense adaptive pair did not survive normalization");
        const auto again = normalize(dense);
        failures += check(again.speculative.draft_tokens == out.speculative.draft_tokens &&
                              again.speculative.draft_min_p == out.speculative.draft_min_p,
                          "normalizing the dense adaptive pair twice differs");
        for (const float floor : {0.0F, 0.5F, 0.89F, std::nextafter(0.9F, 1.0F), std::nextafter(0.9F, 0.0F), 1.0F}) {
            auto options = dense;
            options.speculative.draft_min_p = floor;
            failures += refuses(options, "Gemma4 accepted an unqualified floor beside the dense depth");
        }
        auto automatic = dense;
        automatic.speculative.draft_tokens = 0;
        automatic.speculative.draft_tokens_auto = true;
        failures += refuses(automatic, "the dense 31B let --draft-tokens auto carry the adaptive floor");
        auto eager = dense;
        eager.use_cuda_graph = false;
        failures += refuses(eager, "the dense adaptive pair was accepted without CUDA graphs");
        auto frames = dense;
        frames.gemma4_offload_frames = 1920;
        failures += refuses(frames, "the dense adaptive pair was accepted with offload frames");
        auto host_experts = dense;
        host_experts.gemma4_host_experts = 8;
        failures += refuses(host_experts, "the dense adaptive pair was accepted with host experts");
        auto cold_auto = dense;
        cold_auto.gemma4_prefill_cold_auto = "cold-profiles";
        failures += refuses(cold_auto, "the dense adaptive pair was accepted with an automatic cold list");
        auto off = dense;
        off.speculative.backend = SpeculativeBackend::None;
        off.speculative.draft_tokens = 0;
        failures += refuses(off, "the dense floor without MTP drafting was accepted");
        auto fixed = mtp_options();
        fixed.speculative.draft_tokens = 3;
        failures += check(!normalize(fixed).speculative.draft_min_p, "a fixed d3 was given the dense floor");
    }
    // The default of an MTP start without --draft-tokens, as the Engine resolves it before validation.
    {
        using infernix::runtime::apply_gemma4_mtp_default;
        using infernix::runtime::Gemma4MtpDefault;
        const auto omitted = [] {
            auto options = mtp_options();
            options.speculative.draft_tokens = 0;
            return options;
        };
        // The resident 26B on CUDA graphs drafts adaptively by default (6, floor 0.9); anywhere else it keeps two fixed
        // drafts. The dense 31B keeps one fixed draft (its adaptive pair is explicit only).
        auto resident = omitted();
        failures += check(apply_gemma4_mtp_default(resident, true) == Gemma4MtpDefault::Adaptive &&
                              resident.speculative.draft_tokens == 6 && resident.speculative.draft_min_p == 0.9F &&
                              !resident.speculative.draft_tokens_auto,
                          "the resident 26B did not default to adaptive drafting");
        (void)normalize(resident);
        for (int placement = 0; placement < 4; ++placement) {
            auto options = omitted();
            if (placement == 0) { options.gemma4_offload_frames = 1920; }
            if (placement == 1) { options.gemma4_host_experts = 8; }
            if (placement == 2) { options.use_cuda_graph = false; }
            if (placement == 3) { options.gemma4_prefill_cold_auto = "cold-profiles"; }
            failures += check(apply_gemma4_mtp_default(options, true) == Gemma4MtpDefault::Fixed &&
                                  options.speculative.draft_tokens == 2 && !options.speculative.draft_min_p &&
                                  !options.speculative.draft_tokens_auto,
                              "a 26B start off the resident CUDA-graph route lost its fixed d2 default");
        }
        auto dense = omitted();
        failures += check(apply_gemma4_mtp_default(dense, false) == Gemma4MtpDefault::Fixed &&
                              dense.speculative.draft_tokens == 1 && !dense.speculative.draft_min_p,
                          "the dense 31B default is not one fixed draft");
        for (const std::uint32_t depth : {1U, 2U, 3U, 6U, 7U}) {
            auto options = mtp_options();
            options.speculative.draft_tokens = depth;
            failures += check(apply_gemma4_mtp_default(options, true) == Gemma4MtpDefault::Explicit &&
                                  options.speculative.draft_tokens == depth && !options.speculative.draft_min_p,
                              "an explicit depth was changed or given a floor");
        }
        auto automatic = omitted();
        automatic.speculative.draft_tokens_auto = true;
        failures += check(apply_gemma4_mtp_default(automatic, true) == Gemma4MtpDefault::Explicit &&
                              automatic.speculative.draft_tokens == 0 && !automatic.speculative.draft_min_p,
                          "an automatic depth was resolved by the default");
        auto floor_only = omitted();
        floor_only.speculative.draft_min_p = 0.9F;
        bool refused_floor_only = false;
        try { (void)apply_gemma4_mtp_default(floor_only, true); } catch (const std::invalid_argument&) { refused_floor_only = true; }
        failures += check(refused_floor_only, "a floor without a depth was taken as a choice");
        auto dense_floor = mtp_options();
        dense_floor.speculative.draft_tokens = 6;
        dense_floor.speculative.draft_min_p = 0.9F;
        bool refused_dense = false;
        try { (void)apply_gemma4_mtp_default(dense_floor, false); } catch (const std::invalid_argument&) { refused_dense = true; }
        failures += check(refused_dense, "the dense 31B accepted the adaptive floor");
        // The family's depth: the 26B takes six, the dense 31B three, never the other's or any other count.
        const auto family_accepts = [](std::uint32_t depth, bool moe) {
            auto options = mtp_options();
            options.speculative.draft_tokens = depth;
            options.speculative.draft_min_p = 0.9F;
            try {
                const auto chosen = apply_gemma4_mtp_default(options, moe);
                return chosen == Gemma4MtpDefault::Explicit && options.speculative.draft_tokens == depth &&
                       options.speculative.draft_min_p == 0.9F;
            } catch (const std::invalid_argument&) { return false; }
        };
        for (std::uint32_t depth = 1; depth <= 7; ++depth) {
            failures += check(family_accepts(depth, false) == (depth == 3), "the dense 31B adaptive depth is not exactly 3");
            failures += check(family_accepts(depth, true) == (depth == 6), "the 26B adaptive depth is not exactly 6");
        }
        auto dense_floor_only = omitted();
        dense_floor_only.speculative.draft_min_p = 0.9F;
        bool refused_dense_floor_only = false;
        try { (void)apply_gemma4_mtp_default(dense_floor_only, false); } catch (const std::invalid_argument&) { refused_dense_floor_only = true; }
        failures += check(refused_dense_floor_only, "the dense 31B took a floor without a depth as a choice");
        // The dense adaptive pair never becomes a default: bare MTP stays one fixed draft, at any placement.
        auto dense_eager = omitted();
        dense_eager.use_cuda_graph = false;
        failures += check(apply_gemma4_mtp_default(dense_eager, false) == Gemma4MtpDefault::Fixed &&
                              dense_eager.speculative.draft_tokens == 1 && !dense_eager.speculative.draft_min_p,
                          "the dense 31B default changed off CUDA graphs");
        auto plain = omitted();
        plain.speculative.backend = SpeculativeBackend::None;
        failures += check(apply_gemma4_mtp_default(plain, true) == Gemma4MtpDefault::Explicit &&
                              plain.speculative.draft_tokens == 0 && !plain.speculative.draft_min_p,
                          "a start without MTP was given a draft default");
    }
    {
        auto options = mtp_options();
        options.speculative.draft_tree_auto = true;
        failures += refuses(options, "Gemma4 accepted automatic draft trees");
        options = mtp_options();
        options.speculative.draft_tree_nodes.front() = 8;
        failures += refuses(options, "Gemma4 accepted explicit draft trees");
        options = mtp_options();
        options.speculative.draft_tree_nodes.back() = 8;
        failures += refuses(options, "Gemma4 ignored a draft tree for an inactive batch size");
    }
    {
        auto options = mtp_options();
        options.speculative.ngram_draft_tokens = 4;
        failures += refuses(options, "Gemma4 accepted ngram drafting");
        options = mtp_options();
        options.speculative.ngram_draft_tokens_auto = true;
        failures += refuses(options, "Gemma4 accepted automatic ngram drafting");
        options = mtp_options();
        options.speculative.draft_model = "unsupported-companion.safetensors";
        failures += refuses(options, "Gemma4 accepted a companion drafter");
    }
    {
        auto options = mtp_options();
        options.max_concurrency = 2;
        failures += refuses(options, "Gemma4 MTP accepted multiple lanes");
    }
    {
        auto options = mtp_options();
        options.fast_paths = false;
        failures += refuses(options, "Gemma4 MTP accepted reproducible mode");
        options = mtp_options();
        options.lossless = true;
        failures += refuses(options, "Gemma4 MTP accepted lossless mode");
        options = mtp_options();
        options.reference = true;
        failures += refuses(options, "Gemma4 MTP accepted reference mode");
    }
    return failures == 0 ? 0 : 1;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::cerr << "Gemma4 MTP option test failed: " << error.what() << '\n';
        return 1;
    }
}
