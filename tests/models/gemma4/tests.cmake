infernix_add_test(infernix_gemma4_loading_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading.cpp"
  LIBRARIES infernix_model_loading)

# The device reservation Program::plan_device plans per route on a geometry-only model with the real FP8 head
# dimensions: the FP8 ring's first-launch allowance with and without CUDA graphs, none on a BF16 ring. CPU only.
infernix_add_test(infernix_gemma4_program_plan_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_program_plan.cpp"
  LIBRARIES infernix_model_loading infernix_model_runtime)

# Projections stored as GGUF blocks (a llama.cpp GGUF import) through the execution layer's project(): fused
# segments of mixed ggml formats and the global output projection's input permutation, against a binary64
# oracle over independently decoded blocks in source order; the permutation table on the real 31B geometry.
infernix_add_test(infernix_gemma4_gguf_projection_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_projection.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_gemma4_gguf_projection_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")

# Native Q5 through model project(): explicit A8 prefill vs A16Only/narrow, independently
# encoded operands and original packed-weight FP64 oracles, eager and changed-input graphs.
infernix_add_test(infernix_gemma4_q5_projection_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q5_projection.cpp"
  LIBRARIES infernix_model_runtime infernix_linear_test_support)
infernix_op_oracle_options(infernix_gemma4_q5_projection_test)
set_tests_properties(infernix_gemma4_q5_projection_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")

# A real Gemma 4 text(+mtp) artifact by explicit path (--artifact); skips (77) without one. Host only.
infernix_add_test(infernix_gemma4_loading_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_real.cpp"
  LIBRARIES infernix_model_loading)

# Explicit real artifact, no downloads. Exercises real partial-ring writes, public queued recovery and
# the FP8 KV / FP8-QK Program (graphs on/off, accounting, refusals).
infernix_add_test(infernix_gemma4_program_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_program_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_program_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 900)

# Teacher-forced one-token scoring matches real generation and preserves shared-prefix A16 arithmetic.
infernix_add_test(infernix_gemma4_incremental_score_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_incremental_score_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_incremental_score_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 300)

# Final-layer early exit on an explicit MTP artifact. Direct native full/KV-only calls compare
# every layer's cache bytes; EVIDENCE fingerprints can be compared with retained baseline runs.
infernix_add_test(infernix_gemma4_prefill_earlyexit_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_earlyexit_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_prefill_earlyexit_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The experimental key-only global KV cache on an explicit MTP artifact: refusals, writer bytes equal
# to the K==V FP8 cache through the first global layer, K-planes-only accounting, deterministic
# generation, root replay and Host snapshot restore equal to the cold key-only run with MTP off/on.
# METRIC lines report V, logits, token and causal-score differences against K==V FP8 and BF16 K/V.
infernix_add_test(infernix_gemma4_key_only_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_key_only_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_key_only_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The opt-in FP8 sliding ring on an explicit MTP artifact: refusal with BF16 globals, the first sliding
# layer's FP8 rows equal to the row codec of the BF16 ring's, FP8-ring accounting, deterministic
# generation, root replay and Host snapshot restore equal to the cold FP8-ring run (stored and key-only
# globals, MTP off/on). METRIC lines report scale-granularity error, logits, token and causal-score
# differences against the BF16 ring.
infernix_add_test(infernix_gemma4_fp8_ring_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_ring_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_fp8_ring_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The staged sliding ring (24 pages per layer plus one shared staging ring that wide prompt calls run on, from a
# prefill chunk of 1,024) against the full-size ring on an explicit artifact (MTP for --phase mtp|all): the plan's
# exact saving, and a scripted conversation (cold, regenerate, edit, return, branch, cancelled prefill) and greedy MTP
# with 1/3/7 drafts whose tokens, speculative counters and every logits tile are bit-identical to the full-size ring.
infernix_add_test(infernix_gemma4_staging_ring_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_staging_ring_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_staging_ring_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 7200)

# Tool-call body grammar (`call:NAME{k:v}`, `<|"|>` strings); CPU only, no model.
infernix_add_test(infernix_gemma4_tool_parser_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tool_parser.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/frontend/tool_parser.cpp"
  LIBRARIES infernix::json)

# P7 C.0: prefix-cache byte geometry (31B-like and 26B-A4B-like descriptors), the cache/restore
# identity's fingerprint stability and field sensitivity, and the value-only storage flag's carry
# and refusal. Pure headers, CPU only: no GPU, no artifact, no model.
infernix_add_test(infernix_gemma4_prefix_geometry_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_geometry.cpp")

# P7 store mechanics on the pure helpers, over the 31B-like and 26B-A4B-like descriptors: image and
# block layouts equal the geometry, header round trip and refusal of foreign/value-only identities,
# window runs across the ring wrap, gather/scatter round trips on a host ring emulation, copy
# planning, the Host floor refusal text, the tap ladder and call planning. CPU only: no GPU, no
# artifact (PrefixCache itself pins Host memory with the driver, so its scenarios are the real tests').
infernix_add_test(infernix_gemma4_prefix_store_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_store.cpp"
  LIBRARIES infernix_model_runtime)

# P7 scenarios on a real artifact (INFERNIX_GEMMA4_ARTIFACT; INFERNIX_GEMMA4_HOST_MIB sizes the Host tier):
# frontiers around pages and the ring wrap, displaced/branch/return conversations, three layout identities,
# chat turns through the Engine and a cache-off Engine. Every resume equals a cache-off lane's output.
infernix_add_test(infernix_gemma4_prefix_scenarios_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_scenarios_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_prefix_scenarios_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# P7 recovery on a real artifact: cancel mid-prefill/decode, non-finite withdrawal, abort during restore,
# capture then cancel, a memory fault after a restore, and the Engine's cancel/heal paths; each leaves the
# lane and cache at baseline and the next request equal to a cache-off lane's.
infernix_add_test(infernix_gemma4_prefix_recovery_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_recovery_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_prefix_recovery_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# P8 MTP on a real artifact with its assistant (INFERNIX_GEMMA4_ARTIFACT; INFERNIX_GEMMA4_KV/QK=fp8 select the
# FP8 KV and QK routes): greedy MTP at 1 and 5 drafts equals plain decode up to a scored near tie, sampled MTP
# keeps plain decode's opening distribution and seed determinism, and a restored turn equals a cache-off turn.
infernix_add_test(infernix_gemma4_mtp_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_mtp_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# Bounded 26B-A4B MTP d1: two prompts/32 outputs, acceptance contract and candidate-local screen on
# the actual verify columns, then (INFERNIX_GEMMA4_26B_MTP_CACHE) a restored follow-up against a
# cache-off lane. Explicit artifact; skips (77) without one.
infernix_add_test(infernix_gemma4_26b_mtp_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_26b_mtp_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_26b_mtp_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 1800)

# Fixed twelve-prompt d1 storage sweep (tooling addendum §9.30): plain and MTP traces on one artifact,
# per-prompt drafted/accepted/rounds/fallback, greedy equality with the candidate-local screen, and
# informational same-width decode milliseconds. One model load per arm; explicit artifact, skips (77).
infernix_add_test(infernix_gemma4_26b_mtp_fp8_accept_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_26b_mtp_fp8_accept_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_26b_mtp_fp8_accept_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 1800)

# Native assistant stage evidence on the real 26B text+mtp artifact: target gather, final-normed
# carry, layers 28/29 BF16 K/V and one native draft step. gemma4_26b_assistant_stage_oracle.py
# consumes the directory with the pinned HF assistant.
infernix_add_test(infernix_gemma4_26b_mtp_stage_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_26b_mtp_stage.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_26b_mtp_stage_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 900)

infernix_add_test(infernix_gemma4_mtp_options_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_options.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# CPU-only admission: the resident 26B-A4B route now parses its plain assistant (KV sources are the
# target's last layer of each kind); the host-expert placement, other purposes and foreign/mismatched
# assistants are refused before any allocation.
infernix_add_test(infernix_gemma4_mtp_config_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_config.cpp"
  LIBRARIES infernix_model_loading)

# --repetition-only: bounded d1/r=1.15 target-logit oracle, root replay/interleaving,
# forced-token history rebuilding and accepted/rejected pending exits (same schedules only).
infernix_add_test(infernix_gemma4_mtp_transactions_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_transactions_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_mtp_transactions_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

add_test(NAME infernix_gemma4_repetition_transactions_real_test
  COMMAND infernix_gemma4_mtp_transactions_real_test --repetition-only)
set_tests_properties(infernix_gemma4_repetition_transactions_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 300)

# Gemma 26B adaptive MTP drafting, whole-Engine sampled trials of one history under plain, d2 and adaptive decoding;
# writes the tokens for the output-law analysis (INFERNIX_GEMMA4_ARTIFACT, INFERNIX_LAW_TEXT, INFERNIX_LAW_OUT).
infernix_add_test(infernix_gemma4_adaptive_mtp_law_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_adaptive_mtp_law_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_adaptive_mtp_law_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 14400)


# Original HF-template fixture byte identity, plus fixed-template override behavior, tool calls
# through the output session, required tool choice, EOS arrays and thinking precedence. CPU only. Skips (77)
# without INFERNIX_GEMMA4_HF (a Hugging Face Gemma 4 directory with tokenizer.json and chat_template.jinja);
# INFERNIX_GEMMA4_FIXTURES optionally replaces the fixture directory.
infernix_add_test(infernix_gemma4_frontend_fixtures_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend_fixtures.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES infernix_engine infernix_core infernix::json)
target_compile_definitions(infernix_gemma4_frontend_fixtures_test PRIVATE
  INFERNIX_GEMMA4_FIXTURE_DIR="${CMAKE_CURRENT_LIST_DIR}/fixtures")
set_tests_properties(infernix_gemma4_frontend_fixtures_test PROPERTIES SKIP_RETURN_CODE 77)

# Vision preprocessing parity against transformers' Gemma4ImageProcessor: synthetic fixture PNGs at every
# supported soft-token budget, the aspect plan, the resized RGB, the patch rows (BF16) and the position ids
# compared by SHA-256, plus the budget arithmetic and the media cache's hit / single-flight behaviour. CPU
# only, no tokenizer: the fixture is committed (generate_vision_fixtures.py regenerates it).
infernix_add_test(infernix_gemma4_vision_image_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_image.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/frontend/image.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/frontend/media_cache.cpp"
          "${PROJECT_SOURCE_DIR}/src/core/content_hash.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/digest.cpp"
  LIBRARIES infernix_media_decode infernix::json)
target_compile_definitions(infernix_gemma4_vision_image_test PRIVATE
  INFERNIX_GEMMA4_VISION_FIXTURE_DIR="${CMAKE_CURRENT_LIST_DIR}/fixtures/vision")

# Vision in the prompt: the `<|image|>` layout rule and placeholder expansion (boi + n x <|image|> + eoi),
# soft-token spans and media payload, count_tokens agreement, two images, the budget/prefill-chunk refusals
# and the image budget. A real tokenizer and chat template are required; skips (77) without
# INFERNIX_GEMMA4_HF (a Hugging Face Gemma 4 directory). Compiled from the frontend's own sources (as
# test_tool_parser.cpp is), so it needs no model runtime or device.
infernix_add_test(infernix_gemma4_vision_frontend_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_frontend.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/frontend/frontend.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/frontend/image.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/frontend/media_cache.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/frontend/output_session.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/frontend/tokenizer.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/frontend/tool_grammar.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/frontend/tool_parser.cpp"
          "${PROJECT_SOURCE_DIR}/src/core/content_hash.cpp"
          "${PROJECT_SOURCE_DIR}/src/runtime/prefix_cache/block_hash.cpp"
          # CancellationView::requested (PreparationControl's checkpoint); pure types.h code.
          "${PROJECT_SOURCE_DIR}/src/runtime/engine/public_types.cpp"
  LIBRARIES infernix_text infernix_grammar infernix_xgrammar infernix_jinja infernix_media_decode
            infernix::json)
target_include_directories(infernix_gemma4_vision_frontend_test PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp
  # output_session.cpp includes runtime/contract/execution.h, whose DeviceMemoryExhausted lives beside
  # cuda_runtime.h in core/device.h. The test compiles that header only; no CUDA code is built or linked.
  ${CUDAToolkit_INCLUDE_DIRS})
target_include_directories(infernix_gemma4_vision_frontend_test SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)
target_compile_definitions(infernix_gemma4_vision_frontend_test PRIVATE
  INFERNIX_GEMMA4_VISION_FIXTURE_DIR="${CMAKE_CURRENT_LIST_DIR}/fixtures/vision")
set_tests_properties(infernix_gemma4_vision_frontend_test PROPERTIES SKIP_RETURN_CODE 77)

# Isolated behavioral constraints against the real 262144-token vocabulary: JSON-schema, GBNF,
# regex, choice, Gemma-style tool arguments, transactional masks, split streams and multi-EOS.
infernix_add_test(infernix_gemma4_grammar_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_grammar.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_gemma4_grammar_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

# Thinking control against the real vocabulary: the budget's round license, the control span committed at the cap and
# the answer after it, the budget message, the capacity check, the reasoning-loop guard, grammar-constrained replies and
# that an unreached budget changes nothing. CPU only. Skips (77) without INFERNIX_GEMMA4_HF.
infernix_add_test(infernix_gemma4_thinking_budget_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_thinking_budget.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_gemma4_thinking_budget_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

# The thinking budget through the public Engine on a real artifact (INFERNIX_GEMMA4_ARTIFACT): the control span is
# committed to the resident sequence at the cap with plain and MTP decoding (no round past the cap, the speculative
# counters consistent around it), a reply whose budget is not reached equals one with none, and a follow-up turn that
# resumes from the capped reply's cached state equals a cache-off turn.
infernix_add_test(infernix_gemma4_thinking_budget_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_thinking_budget_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# CPU reference execution of one Gemma 4 26B-A4B MoE block over a packed gemma4_expert_rs_k64_v1
# bank: the A16 expert arithmetic, the Gemma router/combine and the block composition, plus a
# NumPy FP64 oracle interop at the real [128,2816,704] geometry. Reference module only: compiled
# into this test, not into a production library, and no loader/recipe/registry change.
infernix_add_test(infernix_gemma4_moe_reference_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_reference.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/reference/moe_reference.cpp"
  LIBRARIES infernix_artifact)
infernix_op_oracle_options(infernix_gemma4_moe_reference_test)
if(MSVC)
  target_compile_options(infernix_gemma4_moe_reference_test PRIVATE /fp:precise)
endif()

add_test(NAME infernix_gemma4_moe_reference_oracle_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/moe_reference_oracle.py"
    $<TARGET_FILE:infernix_gemma4_moe_reference_test>)
set_tests_properties(infernix_gemma4_moe_reference_oracle_test PROPERTIES SKIP_RETURN_CODE 77 LABELS cpu)

# The experiment-grade MoE open/binder: contract arithmetic and refusals, the production config's
# enable_moe_block refusal, and the Python packer's tiny two-layer/four-expert artifact opened and
# compared object by object. The binder is not called by production loading; 26B stays refused.
infernix_add_test(infernix_gemma4_moe_bind_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_bind.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/registry.cpp"
  LIBRARIES infernix_artifact)
add_test(NAME infernix_gemma4_moe_bind_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/moe_bind_interop.py"
    $<TARGET_FILE:infernix_gemma4_moe_bind_test>)
set_tests_properties(infernix_gemma4_moe_bind_interop_test PROPERTIES SKIP_RETURN_CODE 77 LABELS cpu)

# Host-tier CPU execution of one routed expert directly from a bound gemma4_expert_rs_k64_v1 bank:
# an independent RowSplit A16 route (K64 limb tiles, GeGLU axis) compared bit-for-bit against the
# untouched test-only reference at real [128,2816,704] geometry for q4_g32/q4_g64/q5_g64, with
# exhaustive 128-expert tiny coverage, padding mutation, a native tiny artifact through the binder,
# negative bindings and bounded CPU timing. CPU only: no loader, recipe, registry, gate admission,
# GPU execution or 26B enablement.
infernix_add_test(infernix_gemma4_host_expert_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_host_expert.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/execution/host_expert.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/reference/moe_reference.cpp"
  LIBRARIES infernix_artifact)
infernix_op_oracle_options(infernix_gemma4_host_expert_test)
if(MSVC)
  target_compile_options(infernix_gemma4_host_expert_test PRIVATE /fp:precise)
endif()

# GPU RowSplit A16 GeGLU expert operator over a bound gemma4_expert_rs_k64_v1 bank: the real
# [128,2816,704] q4_g32/q4_g64/q5_g64 banks, tiny exhaustive coverage, selected-expert pipeline
# widths/placement/combine, matrix-boundary fixtures (K64 vs explicitly zero-padded K128, terminal
# pulses, padding lanes, guards) and refusals, all bit-identical to the untouched CPU reference and
# the independent host route. Kernel modules are real; no loader, recipe, registry, gate admission
# or 26B enablement change is part of the target.
infernix_add_test(infernix_gemma4_gpu_expert_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gpu_expert.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/reference/moe_reference.cpp"
  LIBRARIES infernix_model_runtime infernix_artifact)
infernix_op_oracle_options(infernix_gemma4_gpu_expert_test)
if(MSVC)
  target_compile_options(infernix_gemma4_gpu_expert_test PRIVATE /fp:precise)
endif()
set_tests_properties(infernix_gemma4_gpu_expert_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu" TIMEOUT 900)

# Op-level qualification of the wide-call INT8 activation expert route (--gemma4-moe-prefill
# int8-g32|int8-g64): synthetic q4_g64/q4_g32/q5_g64 banks and a per-role q5/q4 mix, the exact
# grouped A16 route as the reference within the activation-quantization tolerance, and the route
# contract (zero activation bit-identical and zero, non-finite column and out-of-range id canonical
# NaN). GPU only; skips (77) without a device.
infernix_add_test(infernix_gemma4_gpu_expert_a8_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gpu_expert_a8.cpp"
  LIBRARIES infernix_model_runtime infernix_artifact)
infernix_op_oracle_options(infernix_gemma4_gpu_expert_a8_test)
if(MSVC)
  target_compile_options(infernix_gemma4_gpu_expert_a8_test PRIVATE /fp:precise)
endif()
set_tests_properties(infernix_gemma4_gpu_expert_a8_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu" TIMEOUT 900)

# One device-routed 26B MoE block: GPU router ids consumed by device-ID expert dispatch, the dense
# GeGLU branch, the five block norms, the ascending-slot combine and the final layer scalar, for
# independent columns 1/2/4/8/16 (plus 17/32 tiny), the three registered bank formats, a near-tie
# diagnostic, padding/terminal independence and fail-closed corrupt metadata. GPU=CPU reference
# bit-exact; the test-local FP64 arm is within one BF16 ulp; no loader/registry/admission change.
infernix_add_test(infernix_gemma4_gpu_moe_block_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gpu_moe_block.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/reference/moe_reference.cpp"
  LIBRARIES infernix_model_runtime infernix_artifact)
infernix_op_oracle_options(infernix_gemma4_gpu_moe_block_test)
if(MSVC)
  target_compile_options(infernix_gemma4_gpu_moe_block_test PRIVATE /fp:precise)
endif()
set_tests_properties(infernix_gemma4_gpu_moe_block_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu" TIMEOUT 900)

# Dev-only norm candidate gate: stock vs shared-staged RMSNorm on identical inputs at the real
# hidden width, widths 1 and 128, BF16 and FP32, random/zero/subnormal/max-finite/nan-inf. Byte
# comparison of every output word plus same-stream CUDA-event timing. Not a production route.
infernix_add_test(infernix_gemma4_norm_candidate_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_norm_candidate.cu"
  LIBRARIES infernix_core)
infernix_op_oracle_options(infernix_gemma4_norm_candidate_test)
set_tests_properties(infernix_gemma4_norm_candidate_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu" TIMEOUT 900)

# DecodeExpertMMA dev harness (docs/plans/20261207-dc-26b-speed-work.md, SpeedDecode-2, gates G0/G1): the
# stock rowsplit dispatch gate/up kernel as the oracle against an exact int8 tensor-core evaluation of
# the per-group integer sum, byte-compared on real f5-d/f64-d layer banks and extremal synthetic banks,
# plus paired same-process CUDA-graph timing. The stock translation unit is included, not linked.
# No arguments = skip. Not a production route.
infernix_add_test(infernix_gemma4_expert_mma_candidate_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_mma_candidate.cu"
          "${CMAKE_CURRENT_LIST_DIR}/expert_mma_bank_loader.cpp"
  LIBRARIES infernix_core infernix_artifact infernix_gemma4_ops)
infernix_op_oracle_options(infernix_gemma4_expert_mma_candidate_test)
set_tests_properties(infernix_gemma4_expert_mma_candidate_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu" TIMEOUT 3600)

# Candidate A dev harness for the 26B router: real router-input capture through the scoring stage
# observer, per-position full-precision model hashes, old/new byte replay of every router output,
# deterministic boundary/non-finite/tie fixtures, and CUDA-event kernel spans. No arguments = skip.
infernix_add_test(infernix_gemma4_router_candidate_a_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_router_candidate_a.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/reference/moe_reference.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
infernix_op_oracle_options(infernix_gemma4_router_candidate_a_test)
if(MSVC)
  target_compile_options(infernix_gemma4_router_candidate_a_test PRIVATE /fp:precise)
endif()
set_tests_properties(infernix_gemma4_router_candidate_a_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;real" TIMEOUT 7200)

# Test-only fixed-weight read-ahead probe (2026-12-14): the real 30-layer FP8 output projection at
# the captured MTP d2 verify width 3, cold and after an L2 read-ahead of the same immutable payload,
# with the read-ahead kernel timed. No production route, option or arithmetic change; no arguments =
# skip (77).
infernix_add_test(infernix_gemma4_fixed_weight_readahead_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_fixed_weight_readahead.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_fixed_weight_readahead.cu"
  LIBRARIES infernix_engine infernix_model_runtime)
infernix_op_oracle_options(infernix_gemma4_fixed_weight_readahead_test)
set_tests_properties(infernix_gemma4_fixed_weight_readahead_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;real" TIMEOUT 1800)

# Test-only router latency probe (2026-12-14): captured-graph split of the production narrow router
# into projection and selection on the archived real 30-layer banks, plus a warp top-8 candidate
# that reduces the final divided probabilities and is installed only by replacing the captured
# selection node's function pointer. No production route is linked differently or changed; no
# arguments = skip.
infernix_add_test(infernix_gemma4_router_latency_probe_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_router_latency_probe.cu"
  LIBRARIES infernix_gemma4_ops infernix_core)
infernix_op_oracle_options(infernix_gemma4_router_latency_probe_test)
set_tests_properties(infernix_gemma4_router_latency_probe_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;real" TIMEOUT 3600)

# Candidate B dev harness for the 26B routed expert prefill: real expert-dispatch capture through
# the scoring stage/route observers, stock-vs-route-grouped byte replay over the captured routes,
# and CUDA-event kernel spans. No arguments = skip.
infernix_add_test(infernix_gemma4_expert_candidate_b_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_candidate_b.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
infernix_op_oracle_options(infernix_gemma4_expert_candidate_b_test)
if(MSVC)
  target_compile_options(infernix_gemma4_expert_candidate_b_test PRIVATE /fp:precise)
endif()
set_tests_properties(infernix_gemma4_expert_candidate_b_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;real" TIMEOUT 7200)

# Real-weight qualification of the production 26B-A4B block on the retained Google layer-0 trace
# (INFERNIX_GEMMA4_26B_TRACE; skips 77 without it). The production dense branch runs the registered
# [2112,2816]/[2816,2112] BF16 problems and the canonical GeGLU variant; the expert path must be
# bit-identical to the CPU reference on the same represented bank, dense projections must satisfy
# the FP32 FMA-summation bound, and the explicitly selected serial diagnostic arm must still be
# bit-identical to the CPU reference. No loader/registry/admission change; 26B stays unloadable.
infernix_add_test(infernix_gemma4_gpu_moe_real_block_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gpu_moe_real_block.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/gemma4/reference/moe_reference.cpp"
  LIBRARIES infernix_model_runtime infernix_artifact)
infernix_op_oracle_options(infernix_gemma4_gpu_moe_real_block_test)
if(MSVC)
  target_compile_options(infernix_gemma4_gpu_moe_real_block_test PRIVATE /fp:precise)
endif()
set_tests_properties(infernix_gemma4_gpu_moe_real_block_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 900)

# The first end-to-end official Google 26B-A4B text artifact (INFERNIX_GEMMA4_26B_TEXT; skips 77
# without it). Verifies all 30 gemma4_expert_rs_k64_v1 banks structurally, loads through the
# production loader, and runs teacher-forced scoring on a bounded token prefix, writing exact BF16
# logits and per-layer hidden states for the independent HF comparison.
infernix_add_test(infernix_gemma4_26b_text_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_26b_text.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_artifact)
set_tests_properties(infernix_gemma4_26b_text_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 900)

# Real 26B incremental decode and prefix-cache reuse on the four frozen fidelity-pilot windows
# (INFERNIX_GEMMA4_ARTIFACT and INFERNIX_GEMMA4_26B_CACHE_INPUTS; skips 77 without either). Cold,
# restored and cache-clear requests are scored through the public Program decode path with forced
# single-token continuation and an actual cache-hit receipt; a derived 1023/1024/1025 sliding
# boundary is separate. Bit identity is required only for the same-arithmetic cold/restore schedules.
infernix_add_test(infernix_gemma4_26b_decode_cache_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_26b_decode_cache_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_26b_decode_cache_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 900)

# Per-layer stage capture of the batched vs incremental 26B causal-score schedules at the frozen pilot
# positions (INFERNIX_GEMMA4_ARTIFACT, INFERNIX_GEMMA4_26B_CACHE_INPUTS and
# INFERNIX_GEMMA4_SCHEDULE_EVIDENCE_DIR; skips 77 without them). Diagnostic only: the stage observer
# forces an eager prefill, dumps the eight full-vocabulary rows and every named stage of the capture
# column, and changes no arithmetic. Addendum §9.29.
# Real 26B-A4B route counts: the per-layer top-8 ids the route observer reports for every processed
# column equal an independent full-column stage capture of router_ids, sum to eight distinct legal
# ids per column, and change no log-probability bit.
infernix_add_test(infernix_gemma4_26b_route_counts_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_26b_route_counts_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_26b_route_counts_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 900)

infernix_add_test(infernix_gemma4_26b_decode_schedule_stage_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_26b_decode_schedule_stage_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_26b_decode_schedule_stage_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 900)

# Column invariance of the MTP verification forward: the same token as a one-column call and as
# column 0 of a 2- and 6-column call from the same KV state, with the per-layer stage tensors of
# that column in each. Reports the first op whose column 0 moves and whether column 1's value
# moves it (cross-column contamination). Diagnostic by default (prints, never fails on a width
# difference); with INFERNIX_GEMMA4_DECODE_INVARIANT=on the width-invariant routes are selected and
# a stage or logits difference fails (the --gemma4-decode-invariant gate).
infernix_add_test(infernix_gemma4_26b_mtp_width_columns_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_26b_mtp_width_columns_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_26b_mtp_width_columns_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 900)

# The same column-invariance gate for the 31B dense text model (Q4/Q5 trunk, FP8 head, D256 sliding
# and D512 global attention). Diagnostic by default; INFERNIX_GEMMA4_DECODE_INVARIANT=on asserts
# bit-identity of column 0 across widths 1/2/6/7/8 (the --gemma4-decode-invariant gate).
infernix_add_test(infernix_gemma4_31b_mtp_width_columns_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_31b_mtp_width_columns_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_31b_mtp_width_columns_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 900)

# Actual generated multi-turn 26B chat through the public Program/Engine path and the real artifact chat
# template/tokenizer (INFERNIX_GEMMA4_ARTIFACT and INFERNIX_GEMMA4_26B_MULTITURN_FIXTURES; skips 77
# without either). Two predeclared three-turn fixtures (roleplay/prose, instruction/order follow-up),
# greedy, thinking off, MTP off, at most 64 generated tokens per turn. The first pass freezes its own
# replies; a warm replay and a cache-clear repeat must reproduce its rows and tokens bit for bit on the
# same prefill partition, with a real Host snapshot restore receipt. A cache-off lane is compared for
# tokens and logits drift only. Default cache admission is checked through Engine::plan and one Engine
# generation pair.
infernix_add_test(infernix_gemma4_26b_multiturn_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_26b_multiturn_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_26b_multiturn_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 900)

# ChunkTail: the final partial prefill chunk at other chunk widths.
infernix_add_test(infernix_gemma4_chunk_tail_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_chunk_tail_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_gemma4_chunk_tail_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The explicit `on` arm restores legacy token-count-dependent split-K and passes only if all seven
# identity sweeps show the expected width dependence.
add_test(NAME infernix_gemma4_chunk_tail_q4_split_k_real_test
  COMMAND infernix_gemma4_chunk_tail_real_test identity-split)
set_tests_properties(infernix_gemma4_chunk_tail_q4_split_k_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The vision tower on a real artifact with the `vision` component (design §7 V2): HF's per-layer
# taps and projected rows for synthetic images, and the §4.4 quantized-tower gate against a BF16
# artifact. INFERNIX_GEMMA4_VISION_ARTIFACT selects it, INFERNIX_GEMMA4_VISION_CASES (semicolon
# separated) the case files, INFERNIX_GEMMA4_VISION_BF16 the reference artifact; missing skips (77).
infernix_add_test(infernix_gemma4_vision_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_vision_real.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_gemma4_vision_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 1800)

# The vision component's binding, config arithmetic and workspace sizing on a synthetic artifact; host
# only (no device, no real weights).
infernix_add_test(infernix_gemma4_vision_loading_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_vision_loading.cpp"
  LIBRARIES infernix_model_loading infernix_model_runtime)

# Image spans in the prefill schedule and the prefix identity (design §1.5/§4.5/§6.6/§6.7, slice V4): where a prefill
# call may end beside a span, which cached prefix an image state may serve, and the image block keys. Pure headers,
# CPU only.
infernix_add_test(infernix_gemma4_vision_spans_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_spans.cpp"
  LIBRARIES infernix_model_runtime)

# Images through the language model on a real artifact with the `vision` component (INFERNIX_GEMMA4_ARTIFACT; phases
# score|prefix|mtp as argv): scored logits (BF16 and FP8 sliding rings, any chunk) for the HF parity instrument, the
# prefix cache's image identity and greedy MTP equality on an image prompt. Skips (77) without an artifact.
infernix_add_test(infernix_gemma4_vision_prefill_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_prefill_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
target_compile_definitions(infernix_gemma4_vision_prefill_real_test PRIVATE
  INFERNIX_GEMMA4_VISION_FIXTURE_DIR="${CMAKE_CURRENT_LIST_DIR}/fixtures/vision")
set_tests_properties(infernix_gemma4_vision_prefill_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)
