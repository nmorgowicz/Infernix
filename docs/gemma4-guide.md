# Gemma 4: serving, conversion and selection — a beginner guide

Status: 2026-12-19. This guide is the plain-language entry point for both supported Gemma 4
sizes — the 31B dense and the 26B-A4B MoE — from a ready `.ninfer` to first text, then to a
self-built file. It deliberately avoids detail: the owning documents are
[weight conversion](weight-conversion.md) (presets, commands, costs), the
[selection guide](gemma4-selection-guide.md) (profiles, card classes, qualification boundaries),
[image input](gemma4-vision.md) (vision), the [cross-engine comparison
tables](performance/gemma4.md) (26B/31B speed and quality against Basalt, ninfer-all and
llama.cpp) and the [native model reference](maintainer/gemma4-model.md) (architecture and
numerics). Facts measured outside this repository were recorded in a private research repository and
are summarized here with their numbers and how they were measured; nothing here re-measures anything,
and no reader needs that repository to use this guide.

## From a ready `.ninfer` to first text (Windows)

If you already hold a built `.ninfer` for either model, serving needs no converter and no GPTQ
environment: an NVIDIA GPU driver plus the prebuilt `infernix-serve.exe` from a
[supported Blackwell server build](../README.md). The steps below plan capacity, start the server
and send one bounded request.

**Prerequisites.** `infernix-serve.exe` from the release zip (or a `build*/apps/Release` of the
checkout, see [build from source](../README.md#build-from-source)), an RTX 50-series GPU with
NVIDIA driver 580 or later, and your artifact. The building steps below additionally need the
checkout's converter interpreter (Python 3.11 with torch/numpy/safetensors) and, for the GPTQ
routes, the separate GPTQ environment
([`tools/gptq/README.md`](../tools/gptq/README.md)); serving itself needs neither.

In Windows PowerShell, name the executable and artifact once (26B: set `$Artifact` to the 26B
`.ninfer` instead):

```powershell
$Serve = "C:\infernix\infernix-serve.exe"   # your path to the serving executable
$Artifact = "C:\models\gemma4-31b.ninfer"   # your built artifact
```

**1. Plan the start** (`--plan` runs the engine's sizing without loading the model and writes a
JSON plan, exit 0 when the start fits, 3 when it does not:
[sizing a start](serving.md#sizing-a-start-without-loading)):

```powershell
& $Serve $Artifact --host 127.0.0.1 --port 8001 --model-id gemma4 --max-context 4096 --plan plan.json
```

Read `plan.json`'s verdict first: `fits: true` means a start with these options passes this machine's
memory checks now; `fits: false` exits `3` and names the refusal in `error` (exit `1` means no plan
could be made). Then `max_context`, the largest context a start accepts with these options — but it is
`null` for a Gemma plan whose options ask an explicit `--max-context` (this one does): that value is
yours, not a measurement, and only `--max-context auto` plans get a figure. The plan is a current
estimate under the machine state it read, not a guarantee. Raise `--max-context` in steps and re-plan
with the desired options; do not extrapolate. The 31B's measured 32 GB capacity reaches 131,072
([selection guide](gemma4-selection-guide.md#decide-by-usable-memory-not-the-box-label) owns the
per-card numbers). This first run assumes the artifact and its 4,096-token context are resident; a
16 GB card serving the 26B needs the `dc26b-16gb` generated launcher's frame profile instead.

**2. Start the server** (foreground terminal; Ctrl+C twice to stop):

```powershell
& $Serve $Artifact --host 127.0.0.1 --port 8001 --model-id gemma4 --max-context 4096
```

The startup log prints the resolved context and fit. **3. Send one bounded request** from a
second terminal (`gemma4` is the `--model-id` above; `enable_thinking: false` keeps the reply
direct):

```powershell
$Body = @{
  model = "gemma4"
  messages = @(@{ role = "user"; content = "Say hello in one short sentence." })
  max_tokens = 64
  enable_thinking = $false
} | ConvertTo-Json -Depth 5

$Response = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8001/v1/chat/completions" `
  -ContentType "application/json" -Body $Body
$Response.choices[0].message.content
```

A reply from the model proves the route end to end; `GET http://127.0.0.1:8001/v1/models` lists
the same `--model-id`. Without `--model-id` the server advertises the artifact's stored name, and
a request must use whatever it reports ([serving API](serving.md)).

**The generated launchers are a convenience, not the only route.** The builders write a
`serve-<name>.cmd` beside the artifact; run that file in a terminal, or generate one by hand for
an existing artifact — reusing the `$Serve` and `$Artifact` variables above and passing
`--host 127.0.0.1` for a loopback-only start:

```powershell
python -m tools.convert.gemma4_build launcher `
  --artifact $Artifact --serve $Serve --out "C:\models\serve-gemma4-loopback.cmd" --host 127.0.0.1
```

Generating a launcher runs the converter's Python module, so it needs the checkout's converter
interpreter (Python 3.11 with torch/numpy/safetensors) and the checkout as the current
directory; running the ready model again needs neither. A generated launcher with `--host`
omitted binds **all interfaces on port 8001** (`--host 0.0.0.0` in its flags), unlike the
loopback `infernix-serve` start above; on Windows that needs an inbound firewall rule for the
executable's path. `--port` and `--alias` customize a generated launcher the same way.
`python -m tools.convert.gemma4_build serve-check --launcher
"C:\models\serve-gemma4-loopback.cmd"` is the scripted smoke of the same steps. The
angle-bracketed names used throughout this guide — `<BF16-dir>`, `<assistant-dir>`,
`<infernix>`, `<camp>`, `<name>.ninfer` — are placeholders: replace each with your own path.

**Flags, GPU boundaries.** The serving executable's GPU flag is `--device N` (the CUDA device
ordinal, default 0, [cli reference](cli.md)); the converter's is `--device cuda|cpu` and the
calibrated 26B solver's is `--solver-device cuda|cpu`. They are different flags on different
programs and must not be copied between them. A GPU is required for serving and for the
calibrated build: the 26B solver defaults to `--solver-device cuda`, which fails without a CUDA
device and never falls back. The converter's default device is likewise `cuda` (pass
`--device cpu` for the converter itself, a slower exact route), `--rtn` skips the 26B capture,
GPU solve and postcheck, and the 31B GPTQ and IQ3 routes run their measurement stages on a GPU.

## Continuing turns: what reuses the prefix and what recomputes it

A chat that appends each new turn to the same history resumes from the state the lane still
holds, copying nothing, or else from a snapshot in the server's RAM cache: a short follow-up
at a long context reaches its first token in a fraction of a second.
`--no-fast-path free-cache-resume` turns this off and resumes only at whole prefill chunks:
bit-identical to a cold prefill, but each turn recomputes up to one chunk.

A frontend that re-renders text around the history on every request breaks this chain at the
earliest re-rendered token. A system prompt added after the last message (post-history
instructions, an author's note) or an entry injected at a depth inside the history makes the
next prompt diverge there: the server snapshots exactly at that point and recomputes from it —
cheap when the injected text trails the history, expensive when an entry is injected deep,
because the whole history behind it is recomputed and no cache avoids that. A macro that
changes text in front of the history (a `{{roll}}` or `{{random}}` in the system block) makes
every turn a full prefill. The cache is host-memory only and not persisted across server
restarts ([serving](serving.md)).

## Supported sources and matching assistants

Every supported recipe starts from a read-only BF16 Hugging Face checkpoint tree whose
`config.json` declares the architecture (the 26B additionally needs `text_config.enable_moe_block`):

| Model | BF16 source | Matching MTP assistant |
| --- | --- | --- |
| 31B dense | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) (measured at revision `842da3794eaa0b77d5f08bae87a17459d91ff475`) | [google/gemma-4-31B-it-assistant](https://huggingface.co/google/gemma-4-31B-it-assistant) |
| 26B-A4B | [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) (builder provenance pin `4d7ae4984b7d…`) | [google/gemma-4-26B-A4B-it-assistant](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant) (pin `6e5aaaf4c42b…`) |

Both builders take exactly this shape: `--model <checkpoint dir>` plus either the matching
`--assistant <dir>` or `--no-mtp`; the assistant is the separate `Gemma4AssistantForCausalLM`
tree, and a trunk GGUF cannot reconstruct it. The converter accepts any instruction
fine-tune in the same checkpoint shape (`config.json`, tokenizer, safetensors); the fine-tunes
this documentation measures are third-party and not linked here — measure your own. Fine-tune
sources are not interchangeable with the Google checkpoints in any table.

**Local layout.** The source tree is read-only input. Point `--out-dir` and `--work-dir` at
fresh directories outside the source tree and outside the checkout; the builders refuse a work
directory inside a source or the output directory, and never overwrite an existing artifact.
The 26B builder additionally refuses a calibration text that overlaps its capture bundle.

**Prerequisites.** Both builders run in the checkout's converter interpreter (Python 3.11
with torch/numpy/safetensors). The 31B GPTQ presets and the calibrated 26B build additionally
need a separate GPTQ environment (Python 3.13, pinned by `tools/gptq/requirements.txt`:
compressed-tensors 0.18.0 / LLM Compressor 0.13.0), never the converter's interpreter. The IQ3
presets need GPU-enabled `llama-imatrix`/`llama-quantize` binaries and llama.cpp source with
`convert_hf_to_gguf.py` ([IQ3 path](weight-conversion.md#create-the-smaller-iq3-files-from-hf-bf16)).

Creating the GPTQ environment is documented in
[`tools/gptq/README.md`](../tools/gptq/README.md) (the `setup-gptq` command in the quick path
below does the same); serving a ready artifact needs neither environment.

## Who this is for, and the 3-command quick path

You have a Hugging Face BF16 Gemma 4 checkpoint (31B dense or 26B-A4B MoE) and want a
serving-ready `.ninfer`. You do not need to understand GPTQ or KL to follow the quick path. If you
want a specific size, speed or quality tier, read [Pick a preset](#pick-a-preset-or-format) first.

Run everything from the infernix checkout. Source files are read-only; use fresh output and
scratch directories outside the source tree. The checkpoint must contain `config.json`. Both
31B and 26B builders accept exactly one of `--assistant <dir>` (the matching Google assistant
tree) or `--no-mtp`.

**One-time prerequisite** (both models; calibration and GPTQ routes only): create the GPTQ
interpreter once. It is a separate environment pinned by `tools/gptq/requirements.txt` and is
never the converter's interpreter.

```text
python -m tools.convert.gemma4_build setup-gptq --venv .venv-gptq
```

### 31B dense: quick path (preset `best-medium`)

```text
# 1. Build the preset and (with --serve) write the launcher. Add --check or --dry-run first if you want.
python -m tools.convert.gemma4_build --preset best-medium --model "<BF16-dir>" --assistant "<assistant-dir>" --gptq-python "<infernix>/.venv-gptq/Scripts/python.exe" --out-dir "<camp>/best-medium" --work-dir "<scratch>/best-medium" --serve "<absolute-infernix-serve.exe>" --yes

# 2. Check the file is well formed.
python -m tools.convert.gemma4_q4 verify --artifact "<camp>/best-medium/<name>.ninfer"

# 3. Start the generated launcher once and probe it (needs the GPU and a free port).
python -m tools.convert.gemma4_build serve-check --launcher "<camp>/best-medium/serve-<name>.cmd"
```

Change `--preset` to choose another tier (see the preset table below). To build without generating
a launcher, omit `--serve`; generate it later with
`python -m tools.convert.gemma4_build launcher --artifact <file.ninfer> --serve <serve> --out <cmd>`.
`best-medium` is the existing general medium conversion default; `best-small` is the recommended
smaller Q4.

### 26B-A4B MoE: quick path (calibrated `q4_g64`)

```text
# 1. One command chains calibration, capture, GPU solve, conversion, postcheck, verify and (with --serve) launcher.
python -m tools.convert.gemma4_26b_build --model "<26B-tree>" --out-dir "<camp>/dc26b" --assistant "<assistant-dir>" --calibration-text "<calibration.txt>" --gptq-python "<infernix>/.venv-gptq/Scripts/python.exe" --serve "<absolute-infernix-serve.exe>" --yes

# 2. Check the file is well formed (the builder also runs its own verify and postcheck).
python -m tools.convert.gemma4_q4 verify --artifact "<camp>/dc26b/<name>.ninfer"

# 3. Probe the generated 26B launcher.
python -m tools.convert.gemma4_build serve-check --launcher "<camp>/dc26b/serve-<name>.cmd"
```

`--calibration-text` is your own UTF-8 calibration source for a fresh 320-window capture; pass
`--rtn` instead to skip calibration — no capture, GPU solve or postcheck (bring-up quality, no
quality claim), or `--capture-dir <dir> --capture-results <dir>` to reuse a verified capture.
The 26B builder defaults
to the GPU solver (`--solver-device cuda`); `cpu` is the explicit slower exact route. The generated
launcher for a 26B artifact defaults to the `dc26b-general` profile; choose `dc26b-rp-quality`,
`dc26b-24gb` or `dc26b-16gb` with `--profile`.

### Pick a preset or format

| Model | Name | What it stores | Notes |
| --- | --- | --- | --- |
| 31B | `best-small` | Q4 g256 GPTQ + g32 global output projections | Recommended smaller Q4 |
| 31B | `best-medium` | Q4 g32 GPTQ | General medium baseline; measured 18.41 GB on the Google checkpoint |
| 31B | `q5-g64` | Q5 g64 GPTQ, A16Only | Higher-fidelity weight tier; launcher selects `q5-quality` |
| 31B | `q4q5-mixed-a` | Q4 g32 + Q5 g64 `o` and `down` | Supported option, not the default |
| 31B | `q4q5-cm2` | Mixed-A plus Q5 `qkv`/`gate_up` layers 20–39 | Opt-in roleplay tier; needs 32 GB |
| 31B | `iq3-xs`, `iq3-xxs` | IQ3 GGUF blocks via own-model imatrix | Supported; need llama.cpp binaries/source |
| 31B | `draft` | Uncalibrated absmax Q4 g32 | Conversion smoke only, not a calibrated tier |
| 26B | default `q4_g64_fp16` (`--format`) | q4_g64 routed-expert GPTQ banks + FP8 head/attention, BF16 trunk | Deployable size; `q5_g64_fp16` is larger/higher fidelity |
| 26B | `--rtn` | RTN expert banks, no calibration | CPU minutes, bring-up quality |

Research-only presets (`q4q5-mixed-b`, `forum-iq3-16gb`, `forum-iq3-16gb-quality`,
`iq3-xxs-feedback`) are measured on one fine-tune, never defaults, and are documented in
[weight conversion](weight-conversion.md#gemma-4-31b-builder-presets-and-the-self-contained-workflow).

## What conversion does, in plain words

A BF16 checkpoint stores every weight as a 16-bit float: about 62 GB for the 31B source (measured in the companion tooling repo). Conversion **quantizes** the weights into a smaller set of formats (for example 4-bit or 5-bit
signed codes plus a scale per group of weights) and **repacks** them into the `.ninfer` container
together with the model configuration, tokenizer/template resources, and any optional component you
asked for (MTP assistant, vision tower). It also **verifies** the written file: every object's
headers, lengths and encodings, that the text component is `Gemma4ForCausalLM`, and the file
SHA-256. Verification proves the file is **well formed**; it says nothing about quality or serving.

Tensors that are not target projections keep their own policy: norms, frontend resources, the
vocabulary and optional components come from the BF16 source (or the separate assistant source).
Vision is optional: an ordinary build is text-only; `--with-vision` embeds a vision tower (Q8
default, FP8 or BF16 alternatives), or you can graft a tower onto an existing text file without
touching its text objects — see [image input](gemma4-vision.md). For the 26B, the trunk and routed
experts are separate pieces: conversion assembles the text trunk plus either RTN banks or solved
GPTQ expert banks, and postcheck asserts the calibrated file differs from the RTN stock build only
in the 30 expert banks.

The 31B and 26B are separate workstreams: the 31B uses `tools.convert.gemma4_build` / `gemma4_q4`;
the 26B uses `tools.convert.gemma4_26b` / `gemma4_26b_build` and its own launcher profiles. They
share the container and the serving engine, not the converter logic.

## Static conversion versus calibrated (GPTQ) conversion

**Static conversion** (also called round-to-nearest, RTN) quantizes each weight without looking at
model activations: pick a scale per group from the weight values and round. It needs no calibration
data; for the 26B converter it takes minutes of CPU (measured 183.67 s for
`q4_g64_fp16` and 238.71 s for `q5_g64_fp16` — see
[weight conversion](weight-conversion.md)). `--rtn` is the 26B converter's own no-calibration
mode; the 31B `draft` preset is uncalibrated absmax, and plain 26B
conversion is `gemma4_26b` without expert banks or `gemma4_26b_build --rtn`. Static conversion is a
fast, reproducible bring-up route; the docs make no quality claim for it, and the companion
tooling repo measured a q4 RTN accuracy gap on roleplay.

**Calibrated conversion** measures what the model's own activations look like on sample text and
uses that to choose the quantized representation:

- **31B Q4/Q5 GPTQ presets** (via `tools/gptq/`, a separate Python environment) accumulate Hessians
  from your model while quantizing layer by layer, and the scale search weighs the activations seen
  at each projection. GPTQ also compensates rounding error as it proceeds through a matrix. No
  GGUF, Q8_0 or `llama-imatrix` is involved, and another fine-tune's Hessians must never be reused.
- **31B IQ3 presets** instead build an own-model Q8_0 GGUF and collect an importance matrix with
  `llama-imatrix` over 400 chat-prefixed 512-token chunks, then quantize GGUF IQ blocks and import
  the projection blocks verbatim. The default placement is llama.cpp's `fit`; the old full-offload
  argv is `--imatrix-placement legacy` and reproduces old bytes.
- **26B routed experts** use a 30-layer BF16 text tree, a 320-window activation capture
  (windows 0–319 calibrate, 320–399 held out), and a whole-model GPTQ solve per layer. There is
  also a cheaper activation-weighted RTN tier (scale search only, no solver) and plain RTN.

**Calibration text: general versus roleplay.** The text you calibrate on changes the rounding
choices. The 31B GPTQ/IQ3 default public English corpus is `eaddario/imatrix-calibration`
revision `e87ed55dcba9d9c3a3e41539f3e728e981b1daa4`. The roleplay presets instead require the
pinned forum corpus `lemonilia/roleplaying-forums-raw` (six parquet files, 305 MB, CC-BY-4.0);
they refuse `--calibration-text`, and evaluation/held-out texts are kept disjoint from calibration.
What calibration changes is which scales/codes are chosen, not the weights. In the companion
tooling repo, a roleplay-forum-calibrated 31B `best-medium` scored lower roleplay KL at equal
bytes while the general-English effect was unresolved, and the 26B combined general+roleplay
capture is the operator's calibration standard since 2026-12-07.

Calibration is **not** a quality guarantee, not transferable between models, and its text must
never overlap evaluation text.

## Calibration is not training or reinforcement learning

Calibration does not learn new weights and does not use a reward. It is a **measurement plus a
rounding decision**:

1. Run the BF16 model on a sample of calibrated text and record activations / Hessians at the
   target projections (or, for `llama-imatrix`, per-input-channel importance statistics).
2. Choose quantized scales and signed codes for the fixed set of weights so that the quantized
   output reconstructs the original activations with as little error as possible on that sample.
   GPTQ does this layer by layer with error compensation; weighted RTN only searches scales; plain
   RTN does neither.
3. Store those codes and scales. The model's full-precision weights are not updated, no optimizer
   is trained toward a reward or preference, and no reinforcement-learning loop exists. The
   resulting artifact is a smaller storage encoding of the same model, not a different model.

Two consequences follow. First, calibration can only choose which rounding error you get; it
cannot add knowledge or fix a model behaviour. Second, the calibration objective is reconstruction
error (and, in evaluations, KL against a reference), which is not the same as "good roleplay
prose" or "correct answers" — a quantizer can be numerically closer and still be unmeasured on
human quality.

## How quality is measured, and what the numbers cannot tell you

Native infernix scoring (`infernix-perplexity`) reports mean KL, percentile KL, top-1 disagreement
and target-NLL cost from full-vocabulary log-probabilities, comparing the candidate's distribution
with a reference distribution, with paired bootstrap intervals. What it measures and what it does
not:

- **It measures numerical fidelity to the chosen reference, not human quality.** KL against the
  model's own Q8 measures numerical fidelity, not human roleplay quality.
- **The reference is itself quantized and engine-dependent.** Numbers from different engines,
  artifacts, reference caches, scorer builds or contexts are not directly comparable. The
  companion tooling repo records a case where one 31B artifact circulated with three different KL
  values from three references — none wrong, but not interchangeable.
- **Context matters.** Short instruments and long-context instruments are different instruments;
  do not average them or infer one from the other. On 26B image prompts, router sensitivity
  produces a few large single-position KL outliers (see [image limits](gemma4-vision.md#known-limits)),
  so judge by mean KL/NLL over many positions, never the worst position.
- **Absolute KL is not cross-model.** Within-model ratios are the cautious comparison.
- **Intervals have resolution.** An interval that includes 0 says the difference is unresolved,
  not that the arms are equivalent.

Perplexity is derived from per-token NLL on a fixed corpus; the metrics need not move together
(lower KL with higher top-1 disagreement is possible). To reproduce historical Q4 scores, check
whether the run used `INFERNIX_TMP_Q4_EXACT=1` for W4A8 prefill. It isn't required for serving.
See [Gemma 4 benchmark tools](maintainer/gemma4-benchmarks.md) for the commands and scoring protocol. Prose quality is a
separate instrument:
the companion tooling repo's blinded judges are documented with their sensitivity and null gates
there; no human-rated roleplay quality exists in the
record yet. Before comparing two numbers, the tooling repo's validation checklist lists
four checks (identity/provenance, coverage, instrument health, resolution); fields that were not
recorded are unevaluated, not passed.

## Measured costs

Times are wall time on the measured machine class (RTX 5090 32 GB, AM4/DDR4/PCIe 4.0 x16, NVMe,
Windows 11) unless a row says otherwise. Rows measured and documented inside this repository:

| Step | Time | Source |
| --- | --- | --- |
| 26B plain RTN convert `q4_g64_fp16` | 183.67 s, converter peak RSS 12.21 GiB, artifact 18,803,392,770 B | [weight conversion](weight-conversion.md) |
| 26B plain RTN convert `q5_g64_fp16` | 238.71 s, peak RSS 15.10 GiB, artifact 21,744,648,450 B | [weight conversion](weight-conversion.md) |
| 31B IQ3 prep steps (`gguf-bf16` 6.8 min, own Q8_0 2.2 min, imatrix `fit` ~11 min, `legacy` ~31 min, quantize ~45 min, `.ninfer` import 4.1 min) and the full `iq3-xxs-feedback` build (317 min, 102.3 GB peak scratch) | see the table | [weight conversion, "What it costs"](weight-conversion.md#what-it-costs) |

Rows measured in the **companion tooling repo** (same machine class; each row is documented there with
its full report):

| Step | Time |
| --- | --- |
| 26B activation capture, 320 windows | 1,476.89 s, 26.1 GiB payload |
| 26B GPU GPTQ solve, 30 layers q4_g64 | 1,975.7 s, 9.20 GiB VRAM |
| 26B full GPU calibrated build (capture + solve + convert) | 5,484 s (q4) / 6,187 s (q5) |
| 31B `best-medium` GPTQ build, Google checkpoint | 47.7 min |
| 31B q5-g64 build steps (cal 26 s, tree 92 s, GPTQ 1,093 s, check 189 s, convert 561 s) | ~32.7 min |

31B plan-level scratch estimates (from `--check`/`--dry-run`; the builder's preflight governs):
Q4 75 GB minimum / 103 GB comfortable, Q5 85 / 115 GB, mixed-A 102 / 132 GB, IQ3 at least 100 /
120 GB — excluding the source; see
[weight conversion](weight-conversion.md#gemma-4-31b-builder-presets-and-the-self-contained-workflow).

Not measured anywhere in the record: peak VRAM/RAM for the 31B GPTQ builds, a measured per-step
table for the Google `best-medium` build, the 26B roleplay-capture peak RAM, and the cause of one
anomalous 120.4 min imatrix build (same argv later took 18.7 s/pass).

**Draft depth (engines versus generated launchers).** These artifacts use MTP: the model carries
its own MTP assistant, and every generation round drafts with it and verifies the drafts against
the target. In the serving engine the defaults are not each other's: `--spec auto` **never drafts
on Gemma** (it decodes plainly; `--spec mtp` is what drafts with the assistant); `--spec mtp` with an
**omitted** count and no `--spec-min-p` takes the artifact's qualified default
([cli reference](cli.md)) — **adaptive on a resident CUDA-graph 26B-A4B** (up to 6 drafts, stopping
after the first draft whose probability is at or below 0.9), **fixed two** on the 26B-A4B with expert
expert frames, cold lists or `--no-cuda-graph` (static `--gemma4-host-experts` refuses every speculative depth, so MTP must be off there), and **fixed one on the 31B dense**; `--draft-tokens auto` is
the engine's **fixed six**, not an adaptive policy. The generated launchers differ from the bare engine:
every 31B profile, including `memory-16gb`, `cm2-24gb` and the 16 and 24 GB ones, defaults to **adaptive
up to 3 drafts, floor 0.9**; `dc26b-general`, `dc26b-rp-quality` and `dc26b-24gb` leave both to the engine
(adaptive 6 / 0.9); and `dc26b-16gb` keeps **fixed d2**, because its expert frames were never qualified
with adaptive drafting. An explicit `--draft-tokens N` or `--spec-min-p` always wins, and a number alone is
a fixed depth (`--draft-tokens 1` is the d1 control, `2` the old fixed 26B default). Fixed d2 was an
operator decision of 2026-12-11 for the 26B (the 31B equivalent came from the same measured screen); a d2 round can commit
three outputs (two accepted drafts plus a bonus).

**What the measurements show.** The [six-seed comparison](performance/gemma4.md#six-seed-paired-re-run-2026-12-18)
on a single RTX 5090 found a clear generation speed advantage over two fixed drafts only at 2k:
5.1% on 26B and 8.0% on 31B. Longer prompts were inconclusive, including the 26B 32k gain in
the [earlier three-seed run](performance/gemma4.md#adaptive-mtp-versus-fixed-d2-pr-build-32-gb-card).
At 131k the 26B estimate was 3.1% slower, but the interval also includes a speedup. We found
no clear change in prompt processing. The intervals capture seed variation, not session drift.
For sustained 131k use, compare the adaptive launcher with `--draft-tokens 2` and no probability
floor. The speed comparison used a 32 GB card without a simulated memory limit.

For correctness, adaptive drafting passed the sampled-distribution test for the 26B
on this build: no detected change in what the model writes, at that test's resolution (a total-variation error of about
0.05-0.15; a pass is not a proof of equality). The
[selection guide's depth closeout](gemma4-selection-guide.md#draft-depth-guidance-closeout-2026-12-01)
owns the measured depth screens.

## Hardware tiers and what fits

Plan over 1.5–2.1 GiB desktop overhead and accept the actual free budget; read startup and
`/v1/models` — auto context is fitted from free VRAM at start, not a promise. Only one Windows
RTX 5090 desktop was measured (the 32 GB rows); 16 and 24 GB rows are **ballast-emulated**, not
physical cards or laptops. The full evidence lives in the [selection guide](gemma4-selection-guide.md#decide-by-usable-memory-not-the-box-label).

**In one sentence per card.** 32 GB is the measured card: both models run there with their default launcher profiles.
24 GB runs both models too, but only in simulation. 16 GB runs the 26B-A4B with some experts in system RAM
(slower), and the 31B only as the small *compact* roleplay-calibrated file — also only in simulation. A simulated
result means a 5090 made to look smaller with a memory ballast; it is not a measurement of a real 16 GB or 24 GB card.
The [small-card guide](gemma4-on-16gb-or-24gb.md) has the plain tables, the build and start commands, and what to do
when a start refuses.

Compact 31B on 16 GB (**simulated**, A16 = 14,357 MiB free, a heavier desktop; C16 = 15,518 MiB free, a lighter one),
measured on this branch's build with its generated `memory-16gb` launcher (adaptive MTP, up to 3 drafts):

| Setting | A16 context | A16 tok/s | C16 context | C16 tok/s |
| --- | ---: | ---: | ---: | ---: |
| MTP on | 22,656 | 125.4 | 76,928 | 125.6 |
| MTP off | 34,176 | 81.7 | 88,448 | 81.5 |
| MTP on + vision | 16,832 | 153.4 | 71,104 | 151.6 |
| MTP off + vision | 28,352 | 83.6 | 82,560 | 83.6 |

Vision on 16 GB keeps the image tower's weights in system RAM and streams them while an image is encoded, which saves
about 0.5 GiB of video memory. If you ask for a fixed context the card cannot hold, the server refuses at startup
instead of running into shared memory (at A16, a fixed 33,792 tokens with MTP on is refused; with MTP off it runs). The
vision rows use a short image prompt, so their speed is not comparable with the text rows. An earlier run on the
development branch gave the same class of speeds (127.4 tok/s at A16 and C16 with MTP on); the
[small-card guide](gemma4-on-16gb-or-24gb.md#31b-on-a-16-gb-card-the-compact-recipe-simulated) has both runs and the
simulation limits.

| Class | 31B dense | 26B-A4B |
| --- | --- | --- |
| **16 GB** | The compact `forum-iq3-16gb-compact` file (**simulated**; see the [small-card guide](gemma4-on-16gb-or-24gb.md)), or the public fallback `iq3-xxs` + `memory-16gb`; research-only forum IQ3 labels. `memory-16gb` uses key-only global FP8 KV, FP8 ring, chunk 128, adaptive MTP (up to 3 drafts) with an MTP-off fallback; it is not a physical-16 GB or 32k guarantee | `dc26b-16gb`: eager expert-frame tier, embedding in pinned RAM, automatic cold 64/72/80 selection, FP8 key-only global KV, FP8 ring. The whole resident model plus runtime buffers and KV does not fit a 16 GB budget, so experts are placed in system RAM; auto context fits at startup |
| **24 GB** | 31B dense: `best-medium` balanced (`--context 65536`) or `best-small` context-first (131072), generated `default` launcher with **explicit** `--gemma4-key-only-kv`, FP8 global KV / sliding ring / QK, BF16 logits, chunk 512, 1,024 MiB headroom, adaptive MTP (3 / 0.9) — [plan-and-reduce detail](#31b-dense-on-24-gb-simulated-2026-12-19); simulated only. The historical tier rows used ordinary FP8 K+V at fixed d1/d2; Q5 does not reach 64k | `dc26b-24gb`: FP8 key-only global KV, BF16 ring, chunk 2048, `--embedding-host` for auto context or above 131,072 tokens (ballast-emulated, not a physical card) |
| **32 GB** | `best-medium`, FP8 global KV/FP8 ring, chunk 2048, adaptive MTP (up to 3 drafts; the published speed and fit numbers were measured at fixed d2); starts resolved 131,072 for Q4/IQ3/mixed-A; Q5 auto starts resolved 98,688 (BF16 ring) to 104,128 (FP8 ring) | `dc26b-general` (262,144) and `dc26b-rp-quality` (131,072, 262,144 opt-in): FP8 global KV, BF16 ring, chunk 2048, adaptive MTP (up to 6 drafts; published numbers measured at fixed d2), nothing offloaded; 262,144 measured on the 32 GB card |

### 31B dense on 24 GB (simulated, 2026-12-19)

On a simulated 24 GB budget (23,170 MiB free after ballast on the measured 5090; not a physical card or
laptop), the qualified dense form on the `best-medium` (balanced) and `best-small` (context-first)
artifacts is the flag set in the 24 GB table row above: a generated `default` launcher whose key-only
KV, FP8 global KV / sliding ring / QK, chunk 512 and MTP settings are **explicit overrides** — key-only
is not a profile default on these artifacts and the engine flag is an enable switch, so the generated
command is the qualification, not a default. Key-only activation was read
from the engine's `global kv dtype` line, not the flag label, and every start's seen `kv_capacity` equaled
the request (32,768 / 65,536 / 131,072; longest exercised prompt 130,554 input tokens plus 256 greedy
generated tokens, `output-limit` finish — no full-output guarantee).

**Plan, then reduce.** Take the exact serve command, append only `--plan FILE`, and start only when the
plan exits 0 with `fits: true` and `vram.kv_tokens` covers the real prompt plus the generation budget.
The reductions that make the tier hold are concrete: on `best-medium`, chunk 2048 with explicit
key-only planned only 35,200 tokens against a 65,536 request (`fits: false`), and ordinary FP8 K+V at
chunk 512 planned 44,800 — also refused. Dropping the chunk to 512 **and** adding explicit key-only is
what let the 65,536 and 131,072 starts hold; reduce in that order, re-planning after each step, and do
not shrink the requested context to force a fit. No key-only fidelity claim is made for these dense
artifacts. Decode throughput at the 64k/131k prompts collapses with MTP acceptance (about 0.59–0.63
against 0.92 at 32k prompts), so no speed ranking is quoted from these cells; everything here is
ballast-emulated timing, not real-card speed. The tier table above and the
[selection guide](gemma4-selection-guide.md#decide-by-usable-memory-not-the-box-label) keep the older
(pre-2026-12-19, ordinary-KV, fixed d1/d2) 24 GB rows as history, attributed as such. The
[small-card guide](gemma4-on-16gb-or-24gb.md) has the plain start commands.

The 26B cold levels are not a guess about fit: the launcher takes the shallowest level
(64, else 72, else 80 of 128 experts per layer) that leaves the required headroom at your
context, so decode stays as fast as the VRAM budget safely allows. Each deeper rung trades
VRAM for slower decode on the frame route — prefer the shallowest level that safely fits,
and step up only when vision or a larger desktop needs the VRAM (the
[cross-engine page](performance/gemma4.md)
holds the offload-finding boundary note).

Vision adds about 0.58 GiB stored for the default Q8 tower (FP8 ~0.56 GiB, BF16 ~1.07 GiB); image
token budgets are 70/140/280/560/1120 soft tokens (default 280), and the whole image must fit one
prefill chunk — see [image input](gemma4-vision.md#image-token-budget).

## Cross-engine comparison

The complete cross-engine evidence — 26B speed (PP/TG), the paired default-vs-exact router
measurements, 26B c512 quality, 31B speed, 31B quality (Google references), the exploratory blind
-prose note and the pinned 16 GB host-offload finding — moved to the dedicated page
[Gemma 4 cross-engine comparison](performance/gemma4.md). Every number there is quoted from
committed measurement evidence with its artifact, build, reference and timer boundaries named;
the tables are descriptive cross-engine reductions, not a codec or engine ranking, and no row is
verifier-certified. Conversion costs above are unchanged by the move.

## Open gaps

Items that need measurement, reconciliation or a decision before this guide is final:

1. **Physical 16/24 GB cards.** All 16/24 GB results on both models are ballast-emulated on one
   Windows 5090 — including the compact 31B on 16 GB (A16/C16, simulated); no physical 16/24 GB card,
   laptop or Linux measurement exists. The final fit grid, cold-level/context tables and the 26B-vs-31B
   comparison are pending.
2. **Conversion cost gaps.** 31B GPTQ peak VRAM/RAM are not measured; the 31B q5/mixed-A disk
   figures are planning estimates; the 26B RP capture peak RAM and the one-command build's peak
   VRAM/RAM were not measured; the anomalous 120.4 min imatrix build was not reproduced.
3. **26B solve-time discrepancy.** The tooling repo records solve 46.6 min for the one-command
   `build-26b` run versus 32.9 min in the dedicated solver-speed run; likely different recipes,
   not reconciled yet — do not quote one as the other.
4. **Prose-quality gap.** No human-rated roleplay quality exists; the blinded prose judges in the
   tooling repo failed their sensitivity/null gates and the prepared 15-pair human spot-check pack
   was never judged.
5. **General-use qualification.** No general instruction/chat, structured/tool, coding/factual or
   general long-context fidelity campaign has qualified the 31B/26B presets and profiles in this
   record (see [qualification boundaries](gemma4-selection-guide.md#qualification-boundaries-to-keep-visible)).
6. **26B image and long-context gates.** At least one image-prompt gate (per-pair prefill-loss)
   awaits operator acceptance, and a physical 24 GB image-prompt cell is unmeasured.
7. **31B width identity.** The 26B image span is bit-identical between chunk 512 and 2048, but the
   31B is width-dependent; do not claim lossless width equivalence on the 31B.
