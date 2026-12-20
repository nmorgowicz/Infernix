# Infernix tools

`tools/` contains artifact conversion and inspection, benchmark orchestration, and serving smoke
checks. To download and run an existing artifact, start with the [project README](../README.md).
To build your own weights, use the [weight conversion guide](../docs/weight-conversion.md).

Run commands from the repository root with a Python environment containing the dependencies
for the selected tool. The maintained environment uses Python 3.11.

Python tools are independent of CMake; there is no `INFERNIX_BUILD_TOOLS` option.

## Task index

| Task | Location |
|---|---|
| Fetch PDFium (PDF documents) at the pinned release, checked against its SHA-256, for `PDFIUM_ROOT` | `python -I tools/deps/fetch_pdfium.py [--platform win-x64\|linux-x64] [--dest DIR] [--archive FILE]`; [`deps/`](deps/fetch_pdfium.py) |
| Convert weights with an official or custom recipe | [`convert/`](convert/); [user guide](../docs/weight-conversion.md) |
| Inspect artifact metadata and objects | [`artifact/inspect.py`](artifact/inspect.py) |
| One-time upgrade of official v2 artifacts | [`upgrade_ninfer_v2_to_v3.py`](upgrade_ninfer_v2_to_v3.py), with positional `INPUT OUTPUT` paths |
| Run benchmark matrices | [`bench/`](bench/README.md) |
| Compare engines' output quality against the exact model with llama.cpp's KL statistics: list, run (resumable) and report one weight set's reference, honest-rounding twin, Infernix arms and other engines | `python -m tools.quality.engine_compare plan\|run\|report CONFIG`; engine adapters in `tools/quality/engines/`; [method](../docs/quality.md) |
| Certify the engine against the numerical acceptance policy (IQS-2): plan and run the regime, decide stored runs, run the end-to-end checks and the reference conformance | `python -m tools.quality.certify plan\|run\|certificate`, `tools.quality.iqs decide\|disclose\|certificate`, `tools.quality.iqs_e2e`, `tools.quality.shadow`; [policy](../docs/maintainer/model-quality.md#6-numerical-acceptance-policy-and-fast-paths) |
| Build the IQS-2 certification corpus from its public sources | `python -I tools/quality/iqs_corpus.py --sources DIR --existing eval/corpora --out eval/corpora/iqs-1` |
| Rebuild the held-out roleplay-forum KL corpus from its pinned public dataset revision, check it against calibration and earlier evaluation texts and compare its published SHA-256 (evaluation only) | `python -m tools.eval.roleplay_heldout fetch\|build\|check`; [`eval/roleplay_heldout/`](eval/roleplay_heldout/); [guide](../docs/roleplay-heldout.md) |
| Select thread-disjoint roleplay-forum calibration text for importance matrices from the same pinned dataset (a camp only, never committed), check it against every evaluation and calibration text and join two rendered chunk files | `python -m tools.eval.roleplay_calibration build\|check\|mix`; [`eval/roleplay_calibration/`](eval/roleplay_calibration/); [guide](../docs/roleplay-heldout.md#calibration-text) |
| Measure external Serve TTFT | [`bench/ttft/`](bench/ttft/README.md) |
| Exercise a resident HTTP server | [`smoke/serve_contract.py`](smoke/serve_contract.py) |
| Exercise thinking preservation through a managed server | [`smoke/serve_thinking_preservation.py`](smoke/serve_thinking_preservation.py) |
| Check the launcher's features (model listing for coding tools, the opt-in llama.cpp endpoints, configurations, routing, keep-alive while loading, the hold after a failed load, Responses compaction and cancel forwarding, fit plans, usage, API keys, chats, idle unload), attaching to a server it did not start, and its watchdog (crash, lock-up, stall, restart limit, loads that do not fit), event log and request log against the stand-in server, without a GPU | `python -I tools/launcher/launcher_check.py --launcher EXE --fake EXE --models DIR [--groups features,watchdog]`; [`launcher/`](launcher/launcher_check.py); the stand-in is the CMake target `infernix_launcher_fake_serve` (built with the tests) |
| Check that no CUDA kernel's per-thread stack or local memory (register spills, local arrays) grew past the platform's recorded allow-list (`cuda_stack_allowlist.json` on Windows, `cuda_stack_allowlist_linux.json` on Linux); record a reviewed change | `python tools/cuda_stack/check_cuda_stack.py check\|update BINARY`; [`cuda_stack/`](cuda_stack/check_cuda_stack.py); CTest `infernix_cuda_stack_check` |
| Check that no traced hot kernel's register allocation changed from the platform's record (`cuda_register_record.json` on Windows, `cuda_register_record_linux.json` on Linux; op-development.md rule 8); record a reviewed change | `python tools/cuda_stack/check_cuda_registers.py check\|update BINARY [--add FILE] [--drop]`; [`check_cuda_registers.py`](cuda_stack/check_cuda_registers.py); CTest `infernix_cuda_register_check` |
| Prove a pure refactor changed no GPU instruction: every kernel's SASS of two builds compared, addresses and encodings removed | `python tools/cuda_stack/sass_identity.py BEFORE AFTER`; [`sass_identity.py`](cuda_stack/sass_identity.py) |
| Measure the physical HBM read/copy ceiling | [`hbm_bandwidth_probe.cu`](hbm_bandwidth_probe.cu); [build command](#standalone-hbm-probe) |
| Replay decode routing through VRAM expert-cache policies: Flash-Next's FreeToken traces or engine route traces of any offloaded model (geometry from the header); `--headroom` puts the engine's policy against Belady MIN with and without bypass per layer group and applies the 3-point policy-work rule (needs numpy) | `python -m tools.expert_cache_replay.replay TRACE_DIR\|TRACE... [--headroom]`; [`expert_cache_replay/`](expert_cache_replay/replay.py) |
| Replay engine-captured route traces through the VRAM / RAM / SSD expert tiers: RAM policies, modes, priors, demotion allowance, prefill reserve, prompt seeding (`--prompt-seeds`; needs numpy) | `python tools/expert_cache_replay/host_tier.py TRACE [--validate]`; [`expert_cache_replay/host_tier.py`](expert_cache_replay/host_tier.py); traces from `infernix_qwen4_route_trace_real_test`, `infernix-serve --route-trace FILE` or `infernix_decode_quality_gen ... route-trace=FILE` |
| Measure the Flash-Next memory-track facts: DXGI/NVML/D3DKMT VRAM sources, VMM map/unmap cost and stalls, query cost; expert-record reads from the artifact in place, pinned-allocation time | CMake targets `infernix_vram_probe` and `infernix_expert_read_probe ARTIFACT` (built with the tests); [`flash_next_probe/`](flash_next_probe/) |
| Record Qwen3.8-Flash-Next checkpoint facts for design M0 (scale shapes, gate/up `input_scale` sharing, MTP and n-gram forms, bytes per class) | `python -m tools.flash_next.inspect_checkpoint CHECKPOINT [--json FILE]`; [`flash_next/`](flash_next/inspect_checkpoint.py) |
| Compare the Flash-Next A4 activation quantizer with ModelOpt's (runs ModelOpt's kernel when CUDA and `nvidia-modelopt` are present) | `python -m tools.flash_next.a4_reference [--activations FILE...]`; [`flash_next/`](flash_next/a4_reference.py) |
| Measure the Flash-Next M0 machine facts: copy engines, PCIe, PDL chains, mapped-memory mailbox, DRAM contention, CPU expert kernel rates, NVMe random reads | `BUILD_DIR=build tools/flash_next_probe/run_m0.sh CHECKPOINT NVME_FILE` (Linux, a tree with `BUILD_TESTING=ON`); [`flash_next_probe/`](flash_next_probe/) (build commands in each source header) |
| Regenerate or check the VQ2 KV-cache codebook (needs numpy) | `python -m tools.kv_codebook.make_vq2_codebook [--check]`; [`kv_codebook/`](kv_codebook/make_vq2_codebook.py) |

## Standalone HBM probe

This maintainer probe has an explicit standalone CUDA build, independent of the CMake benchmark
targets. Build it with the project's CUDA toolkit and run it from the repository root:

```bash
mkdir -p build
nvcc -O3 -std=c++17 -arch=sm_120a tools/hbm_bandwidth_probe.cu \
  -o build/hbm_bandwidth_probe
./build/hbm_bandwidth_probe
```

## Artifact workflow

The common converter reads selected local sources and writes a `.ninfer` artifact plus its
`.conversion.json` report. These examples include the optional weights used by the official
artifacts. The input paths are placeholders for local checkpoint checkouts:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe qwen3_6_27b --components text,vision,mtp --proposal \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --name qwen3.6-27b \
  --out out/qwen3_6_27b.ninfer

python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b --components text,vision,mtp,dflash2 --proposal \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --name qwen3.8-27b \
  --out out/qwen3_8_27b.ninfer

python3 -m tools.convert \
  --model /path/to/Qwen3.6-35B-A3B-base \
  --recipe qwen3_6_35b_a3b --components text,vision,mtp,dflash --proposal \
  --source dflash=/path/to/Qwen3.6-35B-A3B-DFlash \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --name qwen3.6-35b-a3b \
  --out out/qwen3_6_35b_a3b.ninfer
```

Inspect a result:

```bash
python3 -m tools.artifact.inspect out/qwen3_6_27b.ninfer --objects
```

Recipes, mixed sources, custom methods, resources and sharding are described in the
[conversion guide](../docs/weight-conversion.md). Numeric formats, layouts and framing are defined
by the references linked from the [documentation map](../docs/README.md).

### Gemma sliding-ring memory policy

The `python -m tools.convert.gemma4_build` build and `launcher` commands accept
`--gemma4-sliding-kv bf16|fp8`. Compatible global-FP8 roleplay routes default to FP8 rings, including general and
`q5-long-context`; `q5-quality` pins the BF16 ring regardless of global KV (below), except that a launcher generated
for a mixed Q4/Q5 artifact (mixed-A) with `--profile` omitted keeps the ring following global KV. Explicit BF16 ring
wins; global BF16 resolves an omitted ring to BF16. BF16 QK changes compute only, not storage.
Native Engine/CLI defaults remain BF16. For an existing artifact, generate a BF16-storage opt-out:

```text
py -3.11 -m tools.convert.gemma4_build launcher --artifact <model.ninfer> --serve <absolute-infernix-serve-path> --out <new-launcher.cmd> --gemma4-sliding-kv bf16
```

FP8 rings need a compatible server and global `--kv-dtype fp8`; key-only globals are a separate explicit
choice. Add `--profile memory-16gb` only for its supported IQ3_XXS/key-only contract (adaptive MTP, up to 3 drafts, with an MTP-off fallback; the vision-capable compact `forum-iq3-16gb-compact` file is simulated on 16 GB only, see [the small-card guide](../docs/gemma4-on-16gb-or-24gb.md)); the separate 26B 24/16 GB
launcher profiles also add key-only by default (operator, 2026-12-07; `--no-gemma4-key-only-kv` reverts).
Every planning/fallback stage preserves the ring option, and `serve-check` records it in its effective profile.
The tooling checkout's thin `infernix_gemma.py` frontend forwards the same flag unchanged.
Current staged-ring savings are ~587 MiB reservation /620 MiB process at chunk2048 and ~563 /596 MiB
at chunk512. Current BF16/FP8 speed is near parity, not the historical old-kernel penalty; numerical
fidelity still changes. See [measurements and remaining-evidence registration](../docs/maintainer/gemma4-benchmarks.md#fp8-sliding-ring).

`--gemma4-q5-prefill a16|fp8|int8-g32|int8-g64` is independent of stored weights. Q5 builds and
existing native-Q5 launcher generation select `q5-quality` when `--profile` is omitted: **INT8 g64**
prefill, BF16 sliding ring pinned regardless of global KV (2026-11-28 fidelity follow-up), auto context,
chunk2048, top-k64, no implicit key-only KV. The pin costs plain-Q5 capacity: no measured Q5 MTP d1 start on a 32 GB
card reached 131k with either ring, and measured auto starts resolved 98,688 tokens with the BF16 ring against
101,632-104,128 with the FP8 ring (87,616-89,216 BF16-ring in the same-session adoption starts).
A launcher for a mixed Q4/Q5 artifact keeps the FP8 ring: at class B mixed-A resolves 64,256 tokens with it versus
51,264 with BF16 (1.9 GiB desktop overhead, `--plan`, chunk 512).
`q5-long-context` keeps the compatible FP8-ring policy. Explicit compute/ring choices win; explicit
`--profile default` and other tiers retain A16 artifact policy. Narrow decode/MTP stays A16.
FP8 QK remains the roleplay/prose choice, measurably less faithful than BF16; maximum-fidelity/coding/tools
launchers can explicitly select `--gemma4-qk bf16 --gemma4-q5-prefill a16` (the BF16 ring is already
`q5-quality`'s pinned default), and `--gemma4-sliding-kv fp8` restores the smaller FP8 ring.
`--profile cm2-32gb|cm2-24gb` are the **opt-in** profiles of the mixed `q4q5-cm2` artifact (never selected by detection; `launcher`
refuses a non-mixed artifact; `--preset q4q5-cm2` builds default to `cm2-32gb`). Both use INT8-g64 Q5 prefill, FP8 QK, FP8 global
KV, adaptive MTP (3 / 0.9 by default; the measured numbers here were d1 or d2 runs), auto context, top-k 64 and no key-only KV, and carry the roleplay thinking defaults `--default-thinking-budget 8192`
and `--default-max-tokens 16384` (per-request overridable; the answer room lowers the budget where the output limit leaves less).
`cm2-32gb` **pins the BF16 ring** (it costs C-M2 no context at 32 GB: 131,072
measured with the generated command; the FP8 ring costs +2.1 % to +6.7 % KL on this recipe), chunk 2048, headroom 1,024 MiB;
`cm2-24gb` follows global KV (FP8 ring), chunk 512, headroom 64 MiB (ballast-emulated 24 GB starts: 30,656-42,496 tokens, never
65,536; key-only 56,320-78,016 and the only route to 65k). 16 GB cannot hold the weights. Details:
[`q4q5-cm2`](../docs/weight-conversion.md#builder-preset-q4q5-cm2-opt-in-not-the-default-and-its-launcher-profiles).
`--profile dc26b-general|dc26b-rp-quality|dc26b-24gb|dc26b-16gb` are launcher-only profiles of a Gemma 4 26B-A4B routed
artifact (an omitted `--profile` there selects `dc26b-general`; `build` refuses them because the 26B route has no preset).
All four use FP8 global KV and FP8 QK; MTP is adaptive 6 / 0.9 on `dc26b-general`, `dc26b-rp-quality` and `dc26b-24gb` (the engine default for a resident CUDA-graph 26B) and fixed d2 on `dc26b-16gb`, whose expert frames were never qualified with adaptive drafting (fixed d2: operator 2026-12-11; explicit `--draft-tokens 1` is the d1
control); `dc26b-general`, `dc26b-rp-quality` and `dc26b-24gb` keep the BF16
sliding ring (the FP8 ring saves only ~70-150 MiB on the 26B and no prompt speed at 131k); `dc26b-16gb` keeps FP8.
The 26B profiles use chunk 2048; `dc26b-24gb` also emits `--embedding-host` above 131,072 and for auto context
(operator, 2026-12-10). `dc26b-rp-quality` keeps 131,072 context (262,144 via
`--context`); `dc26b-general` asks for 262,144; `dc26b-24gb` (262,144, ballast-emulated) and `dc26b-16gb`
(auto-fitted context) store key-only global KV.
`dc26b-16gb` additionally runs the dynamic expert-frame tier: it emits `--no-cuda-graph
--gemma4-prefill-cold auto:<tools/convert/gemma4-cold-profiles>`, and the engine picks the fewest offloaded experts
at startup (cold 64, else 72, else 80 of the shipped `dc26b-cold-{64,72,80}.txt` lists; frames 1,920 / 1,680 / 1,440
are derived, not emitted) that leave the free-VRAM margin at the requested context and vision setting (1 GiB at chunk
2048 above 131,072 tokens, else 500 MiB); `--plan` and the startup log report the pick. A plain
`--gemma4-prefill-cold <profile>` (with its frames, e.g. cold 56 → 2,160) replaces auto; the launcher also emits
`--embedding-host`, because the routed experts alone exceed a 16 GB card; `--gemma4-prefill-cold` and
`--embedding-host` on the launcher CLI override the default. Measured short KL general/RP/fresh: FP8
0.0034/0.0033/0.0033, key-only 0.0039/0.0032/0.0033, FP8 ring
0.0096/0.0065/0.0066. Details:
[gemma4-model.md](../docs/maintainer/gemma4-model.md#context-capacity-and-kv-options-fp8v30-artifacts-2026-12-07).
See the [Q5 defaults and lower-VRAM ladder](../docs/weight-conversion.md#native-gptq5-group64-explicit-a16a8-permissions)
for exact commands, measured costs and quality limits. Q5 is not resident-fit on a 16 GB card.


## Benchmark orchestration

`tools/bench/run_infernix_bench_matrix.py` builds and runs the public-Engine benchmark matrix and
writes ignored local reports below `profiles/bench/`:

```bash
python3 tools/bench/run_infernix_bench_matrix.py --preset core --dry-run
python3 tools/bench/run_infernix_bench_matrix.py --preset core
```

See [`tools/bench/README.md`](bench/README.md) and [`bench/README.md`](../bench/README.md) for the
orchestrator and executable contracts.

For request-arrival latency, use the managed Qwen3.8-27B NVFP4/FP8 TTFT campaign. Its measurement
runner remains an external-only HTTP client; the separate controller owns Serve lifecycle and
artifacts. See [`tools/bench/ttft/README.md`](bench/ttft/README.md).

## Serving smoke

After starting `infernix-serve` in another terminal:

```bash
python3 -m tools.smoke.serve_contract \
  --base-url http://127.0.0.1:18080 \
  --model qwen3.6-27b
```

The client exercises OpenAI, Anthropic, streaming, usage, multimodal, and tool-call response
surfaces against the resident process.

For typed rewrite-checkpoint and thinking-history behavior, the managed smoke script launches a
real server and consumes the repository fixture:

```bash
python3 tools/smoke/serve_thinking_preservation.py \
  --artifact out/qwen3_6_27b.ninfer --backend mtp
```
