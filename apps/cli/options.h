#pragma once

#include "infernix/types.h"
#include "product/logging/logging.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace infernix::cli {

struct Options {
    bool help_requested = false;

    std::filesystem::path artifact_path;
    std::filesystem::path lora_path; // --lora: EngineOptions::lora_path
    std::filesystem::path loop_adapter_path; // --loop-adapter: EngineOptions::loop_adapter_path
    std::uint32_t loop_passes = 0;           // --loop-passes: EngineOptions::loop_passes
    float loop_cd_omega       = 0;           // --loop-cd-omega: EngineOptions::loop_cd_omega
    std::uint32_t loop_default_passes = 0;   // --loop-default-passes: EngineOptions::loop_default_passes
    bool loop_prompt_split            = false; // --loop-prompt-split: EngineOptions::loop_prompt_split
    std::filesystem::path ablate_sidecar_path; // --ablate: EngineOptions::ablate_sidecar_path
    bool dynamic_ablation = false;             // --dynamic-ablation on: EngineOptions::dynamic_ablation
    std::filesystem::path chat_template_path;
    std::filesystem::path ngram_volume_path;
    NgramResidency ngram_residency = NgramResidency::Auto;
    // --expert-state FILE|off: absent uses the artifact path + .expert-state, "off" disables.
    std::optional<std::filesystem::path> expert_state;
    // --expert-stripe FILE: the experts' record tails on a second drive (EngineOptions::expert_stripe_path).
    std::filesystem::path expert_stripe_path;
    std::uint64_t ram_free_bytes = kDefaultRamFreeBytes;
    std::optional<std::uint64_t> expert_ram_bytes; // --expert-ram-mib; empty: the RAM ledger's share
    std::optional<ExpertRamLayout> expert_ram_layout; // --expert-ram-layout (empty: the model's default)
    bool expert_csf = false;                          // --expert-csf
    std::optional<std::uint64_t> expert_pin_bytes; // --expert-pin-mib; empty: what the OS lets it pin
    std::filesystem::path grammar_path;
    std::filesystem::path json_schema_path;
    std::optional<std::string> regex;
    std::vector<std::string> choices;
    bool json_object = false;
    std::string prompt;
    std::filesystem::path messages_path;

    std::uint32_t max_new        = 128;
    float rope_yarn_factor       = 1.0F;
    std::uint32_t max_context    = 2048;
    bool max_context_auto = false; // Engine sizes the context at startup; Gemma4 caps at 131072/native
    bool gemma4_key_only_kv = false;
    KvCacheStorage gemma4_sliding_kv = KvCacheStorage::BFloat16; // Gemma4 only: the sliding rings' format
    Gemma4Q5Prefill gemma4_q5_prefill = Gemma4Q5Prefill::A16; // Gemma4 native Q5: artifact policy or FP8/INT8 prefill
    Gemma4Fp8PrefillSplitK gemma4_fp8_prefill_split_k = Gemma4Fp8PrefillSplitK::Off;
    Gemma4MoePrefill gemma4_moe_prefill = Gemma4MoePrefill::Int8G64; // Gemma4 26B routed experts: A16 or INT8 activation prefill
    Gemma4DecodeInvariant gemma4_decode_invariant = Gemma4DecodeInvariant::Mtp; // Gemma4: width-invariant decode/verify
    Gemma4Q4A8SplitK gemma4_q4_a8_split_k = Gemma4Q4A8SplitK::Off;
    Gemma4DecodeExpert gemma4_decode_expert = Gemma4DecodeExpert::Mma; // Gemma4 26B narrow-call expert gate/up+down kernel

    std::uint32_t gemma4_host_experts = 0; // experimental 26B-A4B CPU host tier; 0 = resident route
    std::uint32_t gemma4_offload_frames = 0; // experimental 26B-A4B dynamic frame tier; 0 = off
    std::filesystem::path gemma4_prefill_cold; // experimental 26B-A4B prefill layer bank; empty = off
    std::string gemma4_prefill_cold_auto;      // --gemma4-prefill-cold auto:<spec>; empty = off
    bool gemma4_decode_assist = true;          // experimental 26B-A4B decode/verify miss assist
    std::uint32_t gemma4_decode_stage = 16;    // assist staging records (shared device buffer)
    std::uint32_t gemma4_decode_threads = 0;   // assist CPU workers; 0 = physical cores - 1, max 16
    std::string gemma4_decode_share = "auto";  // assist split: auto | cpu | device | [0,1]
    bool gemma4_decode_promote = true;         // between-token LFRU promotion (existing policy)
    bool allow_shared_memory = false; // Gemma4 only: start with the shortfall in shared GPU memory
    SharedMemoryPlacement shared_memory_placement = SharedMemoryPlacement::RuntimeResident;
    KvCapacityPolicy kv_capacity = KvCapacityPolicy::explicit_capacity(2048);
    bool kv_capacity_explicit    = false; // --kv-capacity given (else the parser's default above)
    std::optional<std::size_t> vram_headroom_bytes; // empty: the model's automatic headroom
    bool vram_past_budget = false;
    std::uint32_t expert_tail_skip = 0; // EngineOptions::expert_tail_skip
    bool expert_a4_activations     = false; // EngineOptions::expert_a4_activations
    bool expert_a16_activations    = false; // EngineOptions::expert_a16_activations (--a16-activations)
    bool a8_activations            = false; // EngineOptions::a8_activations
    bool q8_weights                = false; // EngineOptions::q8_weights
    bool embedding_host            = false; // EngineOptions::embedding_host
    bool head_screens              = true;  // EngineOptions::head_screens (--no-head-screens)
    std::uint32_t prefill_chunk  = 0; // 0: the model's default (EngineOptions)
    bool prefill_chunk_auto = false; // Gemma4 only; 0 remains the model's default
    int device                   = 0;

    KvCacheStorage kv_cache = KvCacheStorage::BFloat16;
    ops::Gemma4QkMode gemma4_qk = ops::Gemma4QkMode::BFloat16;
    std::optional<KvCacheStorage> kv_window_cache; // EngineOptions::kv_window_cache (--kv-window-dtype; empty: auto)
    LogitsDtype logits_dtype = LogitsDtype::FP32;
    // INT8 KV prefills with the fast prompt kernel unless the original kernel is selected.
    bool original_int8_prefill_kernel = false;
    std::uint32_t prefill_split_workspace_mib = kDefaultPrefillSplitWorkspaceMiB;
    bool original_nvfp4_prefill_kernel = false;
    // Off with --reproducible or --lossless (EngineOptions::fast_paths).
    bool fast_paths = true;
    // --lossless (EngineOptions::lossless).
    bool lossless = false;
    // --fast-path NAME (repeatable): also run these, qualified or not (qualification runs;
    // EngineOptions::fast_path_candidates).
    std::vector<FastPath> fast_path_candidates;
    // --no-fast-path NAME (repeatable): leave these selected paths out (EngineOptions::fast_path_exclusions).
    std::vector<FastPath> fast_path_exclusions;
    SpeculativeOptions speculative;
    bool enable_vision                     = false;
    VisionOffload vision_offload                    = VisionOffload::Auto;
    std::uint32_t vision_max_merged_tokens = 32768;
    // Gemma 4 (--vision-max-soft-tokens): 70/140/280/560/1120; 0 uses the artifact's default (280).
    std::uint32_t vision_max_soft_tokens = 0;
    bool use_cuda_graph                    = true;

    bool raw_output      = false;
    bool print_token_ids = false;
    std::optional<bool> log_colours; // --log-colours on|off (unset = on when stderr is a terminal)
    std::optional<bool> enable_thinking;
    std::optional<std::uint32_t> thinking_budget;
    infernix::ReasoningLoopAction reasoning_loop = infernix::ReasoningLoopAction::Off;
    std::optional<ReasoningEffort> reasoning_effort;

    std::vector<TokenId> stop_token_ids;
    std::vector<StopString> stop_strings;

    // Omitted fields are resolved from the loaded model and rendered prompt mode by Engine.
    SamplingOverrides sampling;
    bool greedy                 = false;
    product::LogLevel log_level = product::LogLevel::Info;

    // --config FILE and the options it gave (provenance for the startup log).
    std::optional<std::string> config_path;
    std::vector<std::string> config_arguments;
};

// argv[1] is the model path and the rest are options. `--config FILE` reads further options, and the
// model path when the command line has none, from a TOML file (product/config/config_file.h);
// options on the command line override the file.
[[nodiscard]] Options parse_options(int argc, char** argv);
[[nodiscard]] std::string usage_text(const char* argv0);

} // namespace infernix::cli
