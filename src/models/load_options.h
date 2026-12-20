#pragma once

#include "models/registry.h"
#include "infernix/types.h"

#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>

namespace infernix::models {

struct LoadOptions {
    EnginePurpose purpose                  = EnginePurpose::Generation;
    bool vision                            = false;
    bool vision_offload                    = false;
    std::uint32_t vision_max_merged_tokens = 32768;
    SpeculativeBackend speculative         = SpeculativeBackend::None;
    ProposalHead proposal_head             = ProposalHead::Full;
    float rope_yarn_factor                 = 1.0F;
    // The lossless route (EngineOptions::lossless): every Use binds A16Only; the model runs its lossless
    // route.
    bool lossless = false;
    // The design reference (EngineOptions::reference, with lossless): every Use keeps its declared
    // activation permission, which the lossless route applies as the design (lossless-route.md §3b), and
    // K and V cross the KV format reference_kv's codec (bf16 without the reference).
    bool reference              = false;
    KvCacheStorage reference_kv = KvCacheStorage::BFloat16;
    // Qwen4: routed expert banks whose 4-bit activations are optional run them (W4A4).
    bool expert_a4_activations = false;
    // Qwen4: banks that are W4A4 by their checkpoint run 16-bit activations instead
    // (EngineOptions::expert_a16_activations, or a8_activations, whose 8-bit route runs on the 16-bit banks).
    bool expert_a16_activations = false;
    // Qwen3.5: every Use binds A16Only (EngineOptions::expert_a16_activations, --a16-activations): projections
    // the artifact permits 4- or 8-bit activations (NVIDIA's NVFP4 and FP8 27B layers) run 16-bit instead.
    bool a16_activations = false;
    // Qwen3.5 `--a8-activations` on an artifact whose 4- and 8-bit text Uses are all NVFP4 or row-scaled FP8 parents
    // (NVIDIA's NVFP4 artifacts; the Engine decides it from the directory): those Uses bind A8Only, 8-bit
    // activations at every width.
    bool a8_dense = false;
    // Offloaded routed expert banks (Qwen4, Qwen3.5 with offloaded experts) stay in the artifact
    // and are read in place by the SSD expert tier (Flash-Next design §19.3.7) instead of being
    // pinned in host memory.
    bool stream_experts = false;
    // Qwen4 whose routed expert banks fit the device beside everything else (Qwen4-35B-A3B; the Engine decides it):
    // the banks are bound device-resident, every expert read in place from VRAM, with no expert cache, host bank, CPU
    // engine or SSD tier (the Program's resident expert mode).
    bool resident_experts = false;
    // EngineOptions::expert_csf: the pinned NVFP4 routed banks' records become CSF records at load
    // (runtime/expert_offload/expert_bank.h compress_banks); the SSD tier's slots likewise (its Program).
    bool expert_csf = false;
    // Qwen4 DFlash2: the companion artifact of the drafter (SpeculativeOptions::draft_model).
    std::filesystem::path draft_model;
    // Qwen3.5 dense and Inkling 2: the LoRA adapter applied at runtime (EngineOptions::lora_path), empty for none.
    std::filesystem::path lora;
    // Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B: the loop adapter applied at runtime and its pass count (EngineOptions::loop_adapter_path,
    // loop_passes), empty for none.
    std::filesystem::path loop_adapter;
    std::uint32_t loop_passes = 0;
    float loop_cd_omega       = 0; // EngineOptions::loop_cd_omega
    std::uint32_t loop_default_passes = 0; // EngineOptions::loop_default_passes
    bool loop_prompt_split            = false; // EngineOptions::loop_prompt_split
    // Every model: the ablation sidecar applied at runtime (EngineOptions::ablate_sidecar_path), empty for none.
    std::filesystem::path ablate;
    // Qwen4: the artifact's 2-bit screens (--screen-heads), each bound when present for its consumer (an
    // artifact without them loads as before): the MTP or DSpine2 drafter's proposal head (Generation with
    // --lm-head-draft; a DFlash2 companion leaves it unbound) and the LM head (Generation with fast paths, where
    // screened-lm-head may be selected; the Qwen4 instance clears it with a KV format where the path is qualified in
    // no configuration).
    // screened_lm_head (the fast path asked for as a candidate) needs the LM head's screen: an artifact
    // without it is refused.
    bool proposal_head_screen = false;
    bool lm_head_screen       = false;
    bool screened_lm_head     = false;
    // Qwen4: the LM head's screen is fitted at load (ops::screened_head_fit) where the artifact stores none and the head
    // is a row-split q8_g32_fp16 one (models::qwen4::fits_head_screen): set by the Qwen4 instance only where
    // screened-lm-head will run (asked for, or qualified in the configuration), so no unused screen takes VRAM.
    bool fit_lm_head_screen = false;
    // EngineOptions::head_screens: false binds and fits no head screen (Qwen4's above, and the Qwen3.5 drafter's
    // screened full head).
    bool head_screens = true;
    // Qwen3.5 and Inkling 2 (EngineOptions::embedding_host): the token embedding stays in pinned host memory,
    // gathered zero-copy, as an artifact with offloaded experts already keeps it.
    bool embedding_host = false;
    // --spec mtp generation off the lossless route (candidates §22 VM-01 variant B): the MTP drafter's routed experts
    // stay in pinned host memory and its draft steps route among the experts a pool of device slots holds
    // (runtime/expert_offload/drafter_pool.h), where the model can pool them: Qwen4, and Qwen3.5 with offloaded
    // experts, each with its measured slot count (Config::mtp_expert_slots). False: the bank is device-resident.
    bool mtp_expert_pool = false;
    // Qwen4 and Inkling 2 off the lossless route: BF16 weights whose every reader takes bf16_p12 are packed
    // losslessly at load (core/weight.h), and their BF16 copies freed (Inkling 2: the head only, the set measured
    // faster; nothing under q8_weights).
    bool pack_bf16 = false;
    // Qwen4 --a8-activations with fast paths: a GGUF import's hyper-connection matrices are repacked to Q8 at load
    // (execution::Parameters' hc_q8), so its mixers stay BF16 for that repack; every other artifact's mixers pack.
    bool hc_q8_repack = false;
    // Gemma4 (EngineOptions::gemma4_q5_prefill): the native Q5 trunk projections' compute at 64 or more columns.
    Gemma4Q5Prefill gemma4_q5_prefill = Gemma4Q5Prefill::A16;
    // Gemma4 (EngineOptions::gemma4_fp8_prefill_split_k): clustered K-split on dense FP8 prefill.
    Gemma4Fp8PrefillSplitK gemma4_fp8_prefill_split_k = Gemma4Fp8PrefillSplitK::Off;
    // Gemma4 26B-A4B (EngineOptions::gemma4_moe_prefill): the routed experts' wide-call activation precision.
    Gemma4MoePrefill gemma4_moe_prefill = Gemma4MoePrefill::Int8G64;
    // Gemma4 26B-A4B (--gemma4-moe-prefill-kernel): the INT8 gate/up prefill schedule. At the
    // 32-pair tile the grid tiling keeps more CTAs resident than the persistent wave, so grouped is
    // the default; wide remains selectable and bit-identical (evidence 2026-12-13).
    Gemma4MoeKernel gemma4_moe_kernel = Gemma4MoeKernel::Grouped;
    // Gemma4 (EngineOptions::gemma4_decode_invariant): width-invariant decode and verification routes.
    // mtp resolves at load to on for a Gemma 4 text artifact at hidden 2,816 (26B-A4B) or 5,376 (31B)
    // that carries an MTP assistant, whether or not this run enables --spec, so plain decode and the
    // verify round share it.
    Gemma4DecodeInvariant gemma4_decode_invariant = Gemma4DecodeInvariant::Mtp;
    Gemma4Q4A8SplitK gemma4_q4_a8_split_k = Gemma4Q4A8SplitK::Off;
    Gemma4DecodeExpert gemma4_decode_expert = Gemma4DecodeExpert::Mma;

    // Gemma4 26B-A4B only (EngineOptions::gemma4_host_experts): experts [0, N) of every routed bank are
    // executed by the CPU host tier from the artifact's bank bytes (read-only mapping), and the device
    // keeps only the resident [N, 128) records in a compact bank. 0 is the resident route, unchanged.
    std::uint32_t gemma4_host_experts = 0;
    // Gemma4 26B-A4B only (EngineOptions::gemma4_offload_frames): N device expert frames in the shared
    // ExpertResidency tier, dynamic promotions from the artifact's host records, unframed experts on the
    // CPU host tier. 0 keeps both existing routes unchanged.
    std::uint32_t gemma4_offload_frames = 0;
    // Gemma4 26B-A4B only (EngineOptions::gemma4_prefill_cold): the prefill layer bank's cold-expert
    // profile; empty keeps the per-call host handoff.
    std::filesystem::path gemma4_prefill_cold;
    // Gemma4 26B-A4B only (EngineOptions::gemma4_decode_assist): the frame tier's decode/verify miss
    // assist; its staging records, CPU team size, split override and between-token promotion switch.
    bool gemma4_decode_assist = true;
    std::uint32_t gemma4_decode_stage = 16;
    std::uint32_t gemma4_decode_threads = 0;
    std::string gemma4_decode_share = "auto";
    bool gemma4_decode_promote = true;
    // Qwen4 --a8-activations or --expert-a4-activations with fast paths: the attention blocks' BF16 parents of an
    // artifact with Q8 dense projections get a Q8 copy (execution::Parameters' parent_q8).
    bool parent_q8 = false;
    // Inkling 2 --q8-weights (EngineOptions::q8_weights): the fused attention input projections and the head become
    // Q8 at load (models/q8_weights.h), and the head is not packed.
    bool q8_weights = false;

    bool operator==(const LoadOptions&) const = default;

    // Vision offload keeps the vision tower in pinned system RAM and streams it through borrowed
    // device memory per encode window; requires vision plus an evictable weight ladder.
    [[nodiscard]] bool overlay_vision() const noexcept { return vision && vision_offload; }

    [[nodiscard]] bool speculative_enabled() const noexcept {
        return speculative != SpeculativeBackend::None;
    }

    [[nodiscard]] bool mtp() const noexcept { return speculative == SpeculativeBackend::Mtp; }

    [[nodiscard]] bool dflash() const noexcept { return speculative == SpeculativeBackend::DFlash; }

    [[nodiscard]] bool dflash2() const noexcept {
        return speculative == SpeculativeBackend::DFlash2;
    }

    [[nodiscard]] bool dspine() const noexcept { return speculative == SpeculativeBackend::DSpine; }

    [[nodiscard]] bool masked_draft() const noexcept { return dflash() || dflash2() || dspine(); }

    [[nodiscard]] bool proposal_enabled() const noexcept {
        return purpose == EnginePurpose::Generation && speculative != SpeculativeBackend::None &&
               proposal_head == ProposalHead::Optimized;
    }

    [[nodiscard]] std::string_view speculative_component() const noexcept {
        switch (speculative) {
        case SpeculativeBackend::None:
            return {};
        case SpeculativeBackend::Mtp:
            return "mtp";
        case SpeculativeBackend::DFlash:
            return "dflash";
        case SpeculativeBackend::DFlash2:
            return "dflash2";
        case SpeculativeBackend::DSpark:
            return "dspark";
        case SpeculativeBackend::DSpine:
            return "dspine";
        }
        return {};
    }
};

[[nodiscard]] constexpr bool is_masked_draft_backend(SpeculativeBackend backend) noexcept {
    return backend == SpeculativeBackend::DFlash || backend == SpeculativeBackend::DFlash2 ||
           backend == SpeculativeBackend::DSpine;
}

// A masked drafter whose chain rounds verify a sparse law of 16 candidates a draft (DFlash2's
// frame): DFlash2, and DSpine, whose refinement records the same law.
[[nodiscard]] constexpr bool is_sparse_draft_backend(SpeculativeBackend backend) noexcept {
    return backend == SpeculativeBackend::DFlash2 || backend == SpeculativeBackend::DSpine;
}

// --vision-offload auto: on for Qwen4, whose expert cache lends the encode window's device
// memory (design §19.3.2); off for Qwen3.5, which borrows it from an evictable weight ladder. Gemma 4's auto is
// the upstream rule generalized (gemma4 vision design §5): overlay only when the resident plan does not fit, which
// only the planner can tell, so it passes `vision_resident_fits`.
[[nodiscard]] constexpr bool resolve_vision_offload(VisionOffload mode, Architecture architecture,
                                                    bool vision_resident_fits = true) noexcept {
    return mode == VisionOffload::On ||
           (mode == VisionOffload::Auto &&
            (architecture == Architecture::Qwen4 ||
             (architecture == Architecture::Gemma4 && !vision_resident_fits)));
}

[[nodiscard]] inline LoadOptions load_options(const EngineOptions& options, Architecture architecture,
                                             bool vision_resident_fits = true) {
    return {.purpose                  = options.purpose,
            .vision                   = options.enable_vision,
            .vision_offload           = resolve_vision_offload(options.vision_offload, architecture,
                                                               vision_resident_fits),
            .vision_max_merged_tokens = options.vision_max_merged_tokens,
            .speculative              = options.speculative.backend,
            .proposal_head            = options.speculative.proposal_head,
            .rope_yarn_factor         = options.rope_yarn_factor,
            .lossless                 = options.lossless,
            .reference                = options.reference,
            .reference_kv             = options.reference ? options.kv_cache : KvCacheStorage::BFloat16,
            .expert_a4_activations    = options.expert_a4_activations,
            .expert_a16_activations   = architecture == Architecture::Qwen4 &&
                                      (options.expert_a16_activations || options.a8_activations),
            .a16_activations          = architecture != Architecture::Qwen4 && options.expert_a16_activations,
            .expert_csf               = options.expert_csf,
            .draft_model              = options.speculative.draft_model,
            .lora                     = options.lora_path,
            .loop_adapter             = options.loop_adapter_path,
            .loop_passes              = options.loop_passes,
            .loop_cd_omega            = options.loop_cd_omega,
            .loop_default_passes      = options.loop_default_passes,
            .loop_prompt_split        = options.loop_prompt_split,
            .ablate                   = options.ablate_sidecar_path,
            // The screens are Qwen4's (a Qwen3.5 Program compares these options with its loaded ones).
            .proposal_head_screen     = architecture == Architecture::Qwen4 &&
                                    options.purpose == EnginePurpose::Generation &&
                                    (options.speculative.backend == SpeculativeBackend::Mtp ||
                                     !options.speculative.draft_model.empty()) &&
                                    options.speculative.proposal_head == ProposalHead::Optimized && options.head_screens,
            .lm_head_screen           = architecture == Architecture::Qwen4 &&
                                    options.purpose == EnginePurpose::Generation && options.fast_paths &&
                                    !options.lossless && options.head_screens,
            .screened_lm_head         = std::find(options.fast_path_candidates.begin(), options.fast_path_candidates.end(),
                                                  FastPath::ScreenedLmHead) != options.fast_path_candidates.end(),
            .head_screens             = options.head_screens,
            .embedding_host           = options.embedding_host,
            // The pool follows every request's drafts, so drafts depend on the other requests; outputs do not where
            // verification decides alone (the fast route, and the reproducible route, whose verification is
            // width-invariant and sampling Gumbel-max). No speculation is lossless.
            .mtp_expert_pool = !options.lossless && options.purpose == EnginePurpose::Generation &&
                               options.speculative.backend == SpeculativeBackend::Mtp,
            .pack_bf16 = (architecture == Architecture::Qwen4 || architecture == Architecture::Inkling2Loop) &&
                         !options.lossless,
            .hc_q8_repack    = architecture == Architecture::Qwen4 && options.a8_activations && !options.lossless &&
                            options.fast_paths,
            .gemma4_q5_prefill = architecture == Architecture::Gemma4 ? options.gemma4_q5_prefill : Gemma4Q5Prefill::A16,
            .gemma4_fp8_prefill_split_k =
                architecture == Architecture::Gemma4 ? options.gemma4_fp8_prefill_split_k
                                                     : Gemma4Fp8PrefillSplitK::Off,
            .gemma4_moe_prefill =
                architecture == Architecture::Gemma4 ? options.gemma4_moe_prefill : Gemma4MoePrefill::A16,
            .gemma4_moe_kernel =
                architecture == Architecture::Gemma4 ? options.gemma4_moe_kernel : Gemma4MoeKernel::Grouped,
            .gemma4_decode_invariant =
                architecture == Architecture::Gemma4 ? options.gemma4_decode_invariant : Gemma4DecodeInvariant::Off,
            .gemma4_q4_a8_split_k =
                architecture == Architecture::Gemma4 ? options.gemma4_q4_a8_split_k : Gemma4Q4A8SplitK::Off,
            .gemma4_decode_expert =
                architecture == Architecture::Gemma4 ? options.gemma4_decode_expert : Gemma4DecodeExpert::Stock,
            .gemma4_host_experts = architecture == Architecture::Gemma4 ? options.gemma4_host_experts : 0,
            .gemma4_offload_frames = architecture == Architecture::Gemma4 ? options.gemma4_offload_frames : 0,
            .gemma4_prefill_cold =
                architecture == Architecture::Gemma4 ? options.gemma4_prefill_cold : std::filesystem::path{},
            .gemma4_decode_assist =
                architecture == Architecture::Gemma4 ? options.gemma4_decode_assist : false,
            .gemma4_decode_stage = architecture == Architecture::Gemma4 ? options.gemma4_decode_stage : 0,
            .gemma4_decode_threads = architecture == Architecture::Gemma4 ? options.gemma4_decode_threads : 0,
            .gemma4_decode_share =
                architecture == Architecture::Gemma4 ? options.gemma4_decode_share : std::string{"auto"},
            .gemma4_decode_promote =
                architecture == Architecture::Gemma4 ? options.gemma4_decode_promote : false,
            .parent_q8       = architecture == Architecture::Qwen4 &&
                         (options.a8_activations || options.expert_a4_activations) && !options.lossless &&
                         options.fast_paths,
            .q8_weights = architecture == Architecture::Inkling2Loop && options.q8_weights && !options.lossless &&
                          options.fast_paths};
}

} // namespace infernix::models
