#include "runtime/contract/sampling.h"

#include "models/qwen3_5/frontend/frontend.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

bool same_preset(const infernix::SamplingPreset& actual, const infernix::SamplingPreset& expected) {
    return actual.temperature == expected.temperature && actual.top_k == expected.top_k &&
           actual.top_p == expected.top_p && actual.min_p == expected.min_p &&
           actual.presence_penalty == expected.presence_penalty &&
           actual.frequency_penalty == expected.frequency_penalty &&
           actual.repetition_penalty == expected.repetition_penalty;
}

bool throws_invalid(const auto& operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}


} // namespace

int main() {
    using infernix::models::Architecture;
    using infernix::models::qwen3_5::default_sampling;
    int failures     = 0;
    const auto dense = default_sampling(Architecture::Qwen3_5);
    const auto moe   = default_sampling(Architecture::Qwen3_5Moe);

    const infernix::SamplingPreset dense_thinking{
        .temperature = 1.0F, .top_k = 20, .top_p = 0.95F, .min_p = 0.0F};
    const infernix::SamplingPreset dense_non_thinking{
        .temperature      = 0.7F,
        .top_k            = 20,
        .top_p            = 0.8F,
        .min_p            = 0.0F,
        .presence_penalty = 1.5F,
    };
    const infernix::SamplingPreset moe_thinking{
        .temperature      = 1.0F,
        .top_k            = 20,
        .top_p            = 0.95F,
        .min_p            = 0.0F,
        .presence_penalty = 1.5F,
    };

    failures +=
        check(same_preset(dense.thinking, dense_thinking), "Dense thinking defaults mismatch");
    failures += check(same_preset(dense.non_thinking, dense_non_thinking),
                      "Dense non-thinking defaults mismatch");
    failures += check(same_preset(moe.thinking, moe_thinking) &&
                          same_preset(moe.non_thinking, dense_non_thinking),
                      "MoE mode defaults mismatch");

    const infernix::ResolvedSamplingParameters thinking = infernix::runtime::resolve_sampling(
        dense, infernix::SamplingMode::Thinking, infernix::SamplingOverrides{}, false);
    const infernix::ResolvedSamplingParameters non_thinking = infernix::runtime::resolve_sampling(
        dense, infernix::SamplingMode::NonThinking, infernix::SamplingOverrides{}, false);
    failures += check(thinking.temperature == 1.0F && thinking.top_p == 0.95F &&
                          thinking.presence_penalty == 0.0F && thinking.seed == 0,
                      "omitted overrides did not select Dense thinking defaults");
    failures += check(non_thinking.temperature == 0.7F && non_thinking.top_p == 0.8F &&
                          non_thinking.presence_penalty == 1.5F,
                      "omitted overrides did not select Dense non-thinking defaults");

    // A content constraint drops the preset penalties (they would steer sampling to legal tokens
    // that alter the content); every other preset field and an explicit penalty still apply.
    const infernix::ResolvedSamplingParameters constrained = infernix::runtime::resolve_sampling(
        moe, infernix::SamplingMode::Thinking, infernix::SamplingOverrides{}, true);
    failures += check(constrained.temperature == 1.0F && constrained.top_p == 0.95F &&
                          constrained.presence_penalty == 0.0F && constrained.frequency_penalty == 0.0F,
                      "a content constraint kept the preset penalties");
    infernix::SamplingOverrides penalized;
    penalized.presence_penalty = 1.25F;
    failures += check(infernix::runtime::resolve_sampling(dense, infernix::SamplingMode::NonThinking, penalized,
                                                          true)
                              .presence_penalty == 1.25F,
                      "a content constraint dropped an explicit presence penalty");

    infernix::SamplingOverrides overrides;
    overrides.temperature       = 0.0F;
    overrides.top_k             = 0;
    overrides.top_p             = 0.0F;
    overrides.min_p             = 0.0F;
    overrides.presence_penalty  = 0.0F;
    overrides.frequency_penalty = -1.0F;
    overrides.seed              = 123;
    const infernix::ResolvedSamplingParameters overridden =
        infernix::runtime::resolve_sampling(dense, infernix::SamplingMode::NonThinking, overrides, false);
    failures += check(overridden.temperature == 0.0F && overridden.top_k == 20 &&
                          overridden.top_p == 0.0F && overridden.presence_penalty == 0.0F &&
                          overridden.frequency_penalty == -1.0F && overridden.seed == 123,
                      "explicit zero sampling overrides were not normalized to the target cap");

    // A top_k above the model's ceiling is clamped to it, never refused (the operator-approved S17 request bounds,
    // 2026-11-28); an in-range value and the zero default are untouched; a negative value is still refused.
    infernix::ModelSamplingDefaults wide;
    wide.thinking = wide.non_thinking = {.temperature = 1.0F, .top_k = 64, .top_p = 0.95F};
    wide.max_top_k                    = 64;
    const auto resolved_top_k         = [](const infernix::ModelSamplingDefaults& model, int top_k) {
        infernix::SamplingOverrides request;
        request.top_k = top_k;
        return infernix::runtime::resolve_sampling(model, infernix::SamplingMode::Thinking, request, false)
            .top_k;
    };
    failures += check(resolved_top_k(dense, 1) == 1 && resolved_top_k(dense, 20) == 20 &&
                          resolved_top_k(dense, 21) == 20 && resolved_top_k(dense, 100) == 20,
                      "a Qwen top_k was not passed through in range and clamped to 20 above it");
    failures += check(resolved_top_k(wide, 1) == 1 && resolved_top_k(wide, 40) == 40 &&
                          resolved_top_k(wide, 64) == 64 && resolved_top_k(wide, 65) == 64 &&
                          resolved_top_k(wide, 100) == 64 && resolved_top_k(wide, 500) == 64 &&
                          resolved_top_k(wide, std::numeric_limits<std::int32_t>::max()) == 64,
                      "a Gemma top_k was not passed through in range and clamped to 64 above it");
    failures += check(resolved_top_k(wide, 0) == 64 && resolved_top_k(dense, 0) == 20,
                      "top_k 0 no longer resolves to the model's default candidate width");
    // -1 is the "disabled" value of vLLM and SillyTavern's slider: the same as 0. Below it is refused.
    failures += check(resolved_top_k(wide, -1) == 64 && resolved_top_k(dense, -1) == 20,
                      "top_k -1 did not resolve like 0 to the model's default candidate width");
    failures += check(throws_invalid([&] { (void)resolved_top_k(wide, -2); }) &&
                          throws_invalid([&] { (void)resolved_top_k(dense, -100); }),
                      "a top_k below -1 was accepted");
    // A family whose sampler takes the whole vocabulary (ModelSamplingDefaults::full_vocabulary, Inkling 2) keeps
    // zero: no limit. Its optional ceiling still clamps a larger explicit top_k (S17).
    infernix::ModelSamplingDefaults whole = dense;
    whole.full_vocabulary                 = true;
    failures += check(resolved_top_k(whole, 0) == 0 && resolved_top_k(whole, -1) == 0,
                      "a full-vocabulary family's top_k 0 was capped");
    failures += check(resolved_top_k(whole, 21) == 20,
                      "a full-vocabulary family did not clamp top_k to its executable candidate domain");
    overrides.top_k = 0;

    // Temperature and the presence/frequency penalties accept their documented bounds exactly and
    // refuse anything beyond them; the sampler takes the same values for every model.
    const auto resolved_with = [&](infernix::SamplingOverrides request) {
        return infernix::runtime::resolve_sampling(wide, infernix::SamplingMode::Thinking, request, false);
    };
    for (const float temperature : {0.0F, 1.0F, 2.0F, 2.5F, 5.0F, infernix::kMaxSamplingTemperature}) {
        infernix::SamplingOverrides request;
        request.temperature = temperature;
        failures += check(resolved_with(request).temperature == temperature,
                          "a temperature inside [0, kMaxSamplingTemperature] was not preserved");
    }
    for (const float temperature : {-0.01F, 10.01F, 100.0F}) {
        infernix::SamplingOverrides request;
        request.temperature = temperature;
        failures += check(throws_invalid([&] { (void)resolved_with(request); }),
                          "a temperature outside [0, kMaxSamplingTemperature] was accepted");
    }
    for (const float penalty : {-infernix::kMaxSamplingPenalty, -2.5F, 0.0F, 3.0F, infernix::kMaxSamplingPenalty}) {
        infernix::SamplingOverrides request;
        request.presence_penalty  = penalty;
        request.frequency_penalty = -penalty;
        const auto resolved       = resolved_with(request);
        failures += check(resolved.presence_penalty == penalty && resolved.frequency_penalty == -penalty,
                          "a penalty inside +-kMaxSamplingPenalty was not preserved");
    }
    for (const float penalty : {-5.01F, 5.01F, 50.0F}) {
        infernix::SamplingOverrides presence;
        presence.presence_penalty = penalty;
        infernix::SamplingOverrides frequency;
        frequency.frequency_penalty = penalty;
        failures += check(throws_invalid([&] { (void)resolved_with(presence); }) &&
                              throws_invalid([&] { (void)resolved_with(frequency); }),
                          "a penalty outside +-kMaxSamplingPenalty was accepted");
    }

    // Repetition has an independent reciprocal-symmetric domain, a per-model capability, and
    // neutral default. A constraint drops the preset value, but not an explicit override.
    {
        infernix::ModelSamplingDefaults gemma_like = wide;
        gemma_like.supports_repetition_penalty    = true;
        infernix::SamplingOverrides on;
        on.repetition_penalty = 1.1F;
        failures += check(infernix::runtime::resolve_sampling(gemma_like, infernix::SamplingMode::Thinking,
                                                              on, false)
                              .repetition_penalty == 1.1F,
                          "a repetition penalty override was not resolved on a capable model");
        failures += check(throws_invalid([&] { (void)resolved_with(on); }),
                          "a non-neutral repetition penalty was accepted for a model without the capability");
        failures += check(infernix::runtime::resolve_sampling(gemma_like, infernix::SamplingMode::Thinking,
                                                              infernix::SamplingOverrides{}, false)
                              .repetition_penalty == 1.0F,
                          "an omitted repetition penalty did not resolve neutral");
        for (const float penalty : {0.0F, -1.0F, 0.009F, 100.01F,
                                    std::numeric_limits<float>::infinity(),
                                    -std::numeric_limits<float>::infinity(),
                                    std::numeric_limits<float>::quiet_NaN()}) {
            infernix::SamplingOverrides request;
            request.repetition_penalty = penalty;
            failures += check(throws_invalid([&] { (void)resolved_with(request); }) &&
                                  throws_invalid([&] {
                                      (void)infernix::runtime::resolve_sampling(
                                          gemma_like, infernix::SamplingMode::Thinking, request, false);
                                  }),
                              "a repetition penalty outside finite [0.01,100] was accepted");
        }
        for (const float penalty : {0.01F, 0.5F, 1.0F, 2.0F, 5.01F, 100.0F}) {
            infernix::SamplingOverrides request;
            request.repetition_penalty = penalty;
            failures += check(infernix::runtime::resolve_sampling(gemma_like, infernix::SamplingMode::Thinking,
                                                                  request, false)
                                  .repetition_penalty == penalty,
                              "a repetition penalty inside [0.01,100] was not preserved");
        }
        gemma_like.thinking.repetition_penalty = 1.2F;
        const infernix::ResolvedSamplingParameters constrained_repetition =
            infernix::runtime::resolve_sampling(gemma_like, infernix::SamplingMode::Thinking,
                                                infernix::SamplingOverrides{}, true);
        failures += check(constrained_repetition.repetition_penalty == 1.0F,
                          "a content constraint kept the preset repetition penalty");
        infernix::SamplingOverrides explicit_repetition;
        explicit_repetition.repetition_penalty = 1.15F;
        failures += check(infernix::runtime::resolve_sampling(gemma_like, infernix::SamplingMode::Thinking,
                                                              explicit_repetition, true)
                              .repetition_penalty == 1.15F,
                          "a content constraint dropped an explicit repetition penalty");
    }

    overrides.temperature = std::numeric_limits<float>::quiet_NaN();
    failures += check(throws_invalid([&] {
                          (void)infernix::runtime::resolve_sampling(
                              dense, infernix::SamplingMode::Thinking, overrides, false);
                      }),
                      "non-finite sampling override was accepted");

    // An artifact's sampling.json (the converter's --resource sampling.json=PATH, e.g. Ornith-1.5-122B's
    // card set for both modes) replaces the architecture's presets; a malformed one is refused.
    {
        using infernix::models::qwen3_5::sampling_presets;
        const char* card = R"({"source": "card",
            "thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                         "presence_penalty": 1.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0},
            "non_thinking": {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                             "presence_penalty": 0.0, "frequency_penalty": 0.0}})";
        const auto presets = sampling_presets(card);
        failures += check(same_preset(presets.thinking, moe_thinking), "sampling.json thinking preset mismatch");
        failures += check(same_preset(presets.non_thinking, {.temperature = 0.6F, .top_k = 20, .top_p = 0.95F}),
                          "sampling.json non-thinking preset mismatch");
        const auto resolved = infernix::runtime::resolve_sampling(presets, infernix::SamplingMode::NonThinking,
                                                                  infernix::SamplingOverrides{}, false);
        failures += check(resolved.temperature == 0.6F && resolved.presence_penalty == 0.0F,
                          "sampling.json presets did not resolve as request defaults");
        const char* missing    = R"({"thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0}})";
        const char* wide_k     = R"({"thinking": {"temperature": 1.0, "top_k": 21, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0},
                                     "non_thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0}})";
        const char* repetition = R"({"thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0, "repetition_penalty": 1.1},
                                     "non_thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0}})";
        const char* unknown    = R"({"thinking": {}, "non_thinking": {}, "greedy": true})";
        // RX-519: a repeated member (a field, or a whole preset) is refused, not resolved to its last value.
        const char* repeated_field = R"({"thinking": {"temperature": 0, "temperature": 0.7, "top_k": 20, "top_p": 0.95,
                                     "min_p": 0.0, "presence_penalty": 1.5, "frequency_penalty": 0.0},
                                     "non_thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0}})";
        const char* repeated_preset = R"({"thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0},
                                     "thinking": {"temperature": 0.5, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0},
                                     "non_thinking": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                                     "presence_penalty": 1.5, "frequency_penalty": 0.0}})";
        for (const char* bad : {missing, wide_k, repetition, unknown, repeated_field, repeated_preset}) {
            failures += check(throws_invalid([&] { (void)sampling_presets(bad); }),
                              "a malformed sampling.json was accepted");
        }
        // RX-467: a positive temperature that narrows to float zero would select greedy decoding silently.
        const auto with_temperature = [](const char* temperature) {
            return std::string(R"({"thinking": {"temperature": )") + temperature +
                   R"(, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0},
                      "non_thinking": {"temperature": 0.7, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                      "presence_penalty": 0.0, "frequency_penalty": 0.0}})";
        };
        failures += check(throws_invalid([&] { (void)sampling_presets(with_temperature("1e-50")); }),
                          "a positive temperature that rounds to zero was accepted");
        try {
            (void)sampling_presets(with_temperature("1e-50"));
        } catch (const std::invalid_argument& error) {
            const std::string message = error.what();
            failures += check(message.find("sampling.json") != std::string::npos &&
                                  message.find("thinking.temperature") != std::string::npos &&
                                  message.find("1e-50") != std::string::npos,
                              ("the refusal does not name the file, the field and the value: " + message).c_str());
        }
        failures += check(sampling_presets(with_temperature("0")).thinking.temperature == 0.0F,
                          "an explicit zero temperature (greedy) was refused");
        failures += check(sampling_presets(with_temperature("1e-30")).thinking.temperature > 0.0F,
                          "a small representable positive temperature was refused");
        failures += check(sampling_presets(with_temperature("1.4e-45")).thinking.temperature > 0.0F,
                          "the smallest representable positive temperature was refused");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
