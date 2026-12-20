<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/infernix-logo-dark.svg">
    <img src="docs/assets/infernix-logo-light.svg" alt="Infernix" width="200">
  </picture>
</h1>

<p align="center"><b>Fast local agents on one RTX 5090: leading Qwen models and Inkling 2 Mini, Windows first.</b></p>

Infernix is a C++/CUDA inference engine for running agentic workloads on one NVIDIA RTX 5090. It began as a
fork of [NInfer](https://github.com/Neroued/ninfer) by [Neroued](https://github.com/Neroued) and reads NInfer's
`.ninfer` artifacts as well as its own `.infernix` files.

> **AI disclaimer:** everything added since the fork from NInfer, including most of this README, was
> written with AI (mostly Claude Opus 5.5 and Qwen3.8-27B running on Infernix). It is likely to be
> neither complete nor entirely accurate. This is hobby development.

The headline results and general agent features below describe the Qwen and Inkling routes;
Gemma's scope, limits and profile are listed in its [model section](#gemma-4-31b-dense-and-26b-a4b-moe).

## Headline results

For the Qwen headline comparisons only: one RTX 5090 on PCIe Gen5 x8, 2026-10-30/31. Every engine ran its latest version at the time,
natively on Windows, with its own recommended settings and drafter and the same 84 GiB RAM budget.
**Context**: one request, ~8K to ~250K tokens. **Replay**: an agentic coding workload, two requests
at a time. Full tables and methods: [Benchmarks](#benchmarks).

**Speed without precision shortcuts (the Qwen routes below, not Gemma).** Infernix keeps every activation at the precision the
checkpoint specifies (16 bits where the others round to 8), runs every routed expert (no expert tail
skipping) and computes the full output head (no 2-bit screen). Basalt, which computes with fewer
bits (6-bit dense layers on NVFP4; on IQ3_S 8-bit activations, an 8-bit copy of the hyper-connection
matrices and a 2-bit head screen), has the highest decode tok/s at Infernix's defaults. On NVIDIA's
NVFP4 weights Infernix still reaches the first token 5-8× sooner and finishes the agentic workload
36 % sooner, and with its experts at 8 bits as Basalt runs them it matches or passes Basalt's decode
too. On the IQ3_S GGUF Basalt is ahead overall (4.4 against 5.5 min); with the same 8-bit
activations Infernix matches its first tokens, but Basalt still decodes faster. Measured quality on
IQ3_S, FP4-Local and the 27B, against the exact model: [Quality](#quality) (NVIDIA's NVFP4 weights not
yet).

| Infernix vs | First token | Decode | Replay: mean first token | Replay: wall time |
|---|---|---|---|---|
| **Qwen3.8-Flash-Next, NVIDIA's NVFP4 weights** | | | | |
| [Strata](https://github.com/Niko1221/Strata) v0.2.8 | 1.4-1.6× sooner | +10-15 % to 128K, −4 % at 250K | 3.1 s vs 12.3 s | 5.7 vs 12.9 min |
| [strata-nvfp4](https://github.com/sergqwer/strata-nvfp4) 0.2.0-beta-nvfp4.3 | 1.3× sooner | level to +3 % | 3.1 s vs 10.8 s | 5.7 vs 11.7 min |
| [Basalt](https://github.com/jesdga95/basalt) `c08284cb` | 5-8× sooner¹ | Basalt 7-23 % faster² | 3.1 s vs 7.2 s | 5.7 vs 8.9 min |
| **Qwen3.8-Flash-Next, ISTA-DASLab's IQ3_S GGUF** | | | | |
| Strata v0.2.8³ | 15 % sooner at 8K, level from 128K | +3-12 % | 3.1 s vs 6.9 s | 5.5 vs 8.1 min |
| Basalt `c08284cb` | Basalt 4 % sooner at 8K, 1.3× from 128K⁴ | Basalt 1.4-1.7× faster⁴ | 3.1 s vs 3.7 s | Basalt sooner: 4.4 vs 5.5 min⁴ |
| **Qwen3.8-27B, the same NVFP4 artifact in both** | | | | |
| [NInfer](https://github.com/Neroued/ninfer) `1882c6adb` | 9 % sooner at 8K, 1.6-1.8× from 128K | +11-17 % (own drafters), +2-3 % without | 1.9 s vs 2.5 s | 12.7 vs 16.4 min |

1. Basalt reads its 50.7 GiB n-gram table from the SSD here: it does not fit in the RAM budget beside
   its experts.
2. Basalt runs NVIDIA's BF16 dense layers at **6 bits** (+10 % KL divergence by its own measure) and
   every activation outside the experts at **8 bits**; Infernix keeps 16. With the experts at 8 bits
   as Basalt runs them in decode (`--a8-activations`), Infernix decodes 199 / 185 / 268 tok/s
   against Basalt's 202 / 173 / 216 at ~8K / ~128K / ~250K and 175 against 166 at one request in the
   replay, and still reaches the first token 4-6× sooner.
3. Strata's default route tail skip (it skips some missed experts) was off: it changes which experts
   run.
4. All three hold the GGUF's weights as published, but Strata and Basalt compute **every activation
   at 8 bits**, and Basalt's decode reads the BF16 hyper-connection matrices from an **8-bit copy**
   and takes the logits outside the top 64 from a **2-bit copy** of the output head; Infernix keeps
   16-bit activations, the BF16 matrices and the GGUF's head. At 8 bits (`--a8-activations`) Infernix
   reaches the first token as soon as Basalt, which still decodes 1.2-1.7× as fast.

### Activation precision

For the Qwen/Inkling routes in this table, Infernix computes at the checkpoint's specified activation
precision; options change it. Gemma's approved AllowA8 routes are separate:

| Weights | Default | Options |
|---|---|---|
| NVIDIA NVFP4 Flash-Next (Dense8 and the bit-exact conversion) | Routed experts **4-bit** (W4A4 with NVIDIA's calibrated scales), because NVIDIA's checkpoint specifies it; everything else 16-bit | `--a8-activations`: experts 8-bit. `--a16-activations`: experts 16-bit on the stored 4-bit weights |
| NVIDIA FP4-Local Flash-Next (and Huihui's abliterated FP4-Local) | 16-bit, as NVIDIA serves it | `--expert-a4-activations`: experts 4-bit. `--a8-activations`: experts 8-bit |
| NVIDIA NVFP4-QAD Flash-Next (Dense8 and the bit-exact conversion) | Routed and shared experts **4-bit** (W4A4 with NVIDIA's scales), as NVIDIA serves it; MXFP8 projections and everything else 16-bit | `--a16-activations`: experts 16-bit (perplexity 3.4138 against 3.4422, decode within 1 %). `--a8-activations`: experts 8-bit (3.4139 on the default route, with `expert-a4-residual`) |
| Uncensored NVFP4 Flash-Next | 16-bit (weight-only NVFP4 experts) | `--a8-activations`: experts 8-bit |
| IQ3_S GGUF Flash-Next | 16-bit everywhere | `--a8-activations`: dense projections and experts 8-bit, as Strata and Basalt |
| Qwen3.8-27B NVFP4 | Prompts **4-bit** at the NVFP4 layers and **8-bit** at the FP8 ones, as the artifact specifies (NInfer the same); decode and verification 16-bit (wide rounds of several requests: the MLP two-term 4-bit residual, fast path batched-a4-residual-decode). NVIDIA's NVFP4-QAD bit-exact conversion: the same, with NVIDIA's calibrated input scales (W4A4 and static W8A8, as NVIDIA serves it) | `--a16-activations`: 16-bit everywhere. `--a8-activations`: every NVFP4 and FP8 projection 8-bit at every width, for precision comparisons. On the NVFP4-QAD conversion (RTX 5090, INT8 KV): prompts 3.9x slower than the default and 1.3x faster than `--a16-activations` (pp16384 15.5K / 3.96K / 3.0K tok/s, each with its fast paths), plain decode 5 % slower (85.7 against 90.2 tok/s) |
| Inkling 2 Mini | Routed experts **4-bit** at the NVFP4 layers (the checkpoint's four-over-six rule) and **8-bit** at the MXFP8 layers, as the model was trained; everything else 16-bit | `--a16-activations`: experts 16-bit. `--a8-activations` (approximate, implies `--q8-weights`): the NVFP4 experts, attention projections and head 8-bit; the MXFP8 experts keep their 8-bit arithmetic, the message gates and router 16-bit |

On NVIDIA's NVFP4 weights Strata, strata-nvfp4 and Basalt run the experts at 8 bits in decode and
every other activation at 8 bits. The options on Dense8 (RTX 5090, one request):

| Experts' activations | First token at ~8K / ~128K / ~250K | Decode rounds a second | Agentic replay |
|---|---|---|---|
| 4-bit (default) | 1.9 / 12.2 / 23.9 s | | 5.7 min |
| 8-bit, `--a8-activations` | level / 28 % / 28 % later | 1-7 % more | decode 6 % faster, uncached prompts 16 % slower: 5.7 min |
| 16-bit, `--a16-activations` | level / 38 % / 37 % later | 2-6 % more | not run |

Only the 4-bit route reads prompts on the RTX 5090's FP4 tensor cores, which makes it the fastest
for agents. Both options change the output; their quality is not measured yet.

## Why Infernix

- **Made for one GPU and agentic workloads.** Built and tuned for the RTX 5090 (and the similar RTX PRO 6000
  Blackwell) to run coding and agent workloads on the leading local models: Qwen4-35B-A3B, Qwen3.8-Flash-Next
  (its experts stream from system RAM), Qwen3.8-27B, Qwen3.6, Ornith-1.5-122B, Thinking Machines' Inkling 2 Mini
  and Gemma 4 (31B dense; 26B-A4B MoE, implemented with measured fit and serving evidence and no quality
  qualification).
- **Windows first.** Native Windows builds and a release zip, measured on Windows 11 and designed around
  Windows' GPU memory rules: it can use the VRAM the per-process budget holds back (`--vram-past-budget`),
  pins experts within Windows' page-locking limit and opts out of power throttling. Linux and WSL2 are supported too.
- **A WebUI launcher.** A web interface to download, configure, load and switch models, with one OpenAI- and
  Anthropic-compatible endpoint for all of them and live statistics.
- **A prefix cache that pays off on real work.** In an agentic coding replay it served 84-91 % of the prompt
  tokens, the most or tied for the most in every comparison, and Infernix reached the first token in 1.7-2.6 s on
  average against 2.4-13.3 s for the other engines. In agent work that counts for more than raw tok/s.
- **Fast by default.** `--spec auto` loads the drafter measured fastest for each model (DFlash2, DSpark or
  MTP) and `--draft-tokens auto` sets the draft length round by round; `--max-context auto` sizes the
  context to your GPU, and the launcher starts every model from its recommended settings.
- **Quality maintained.** By default, activations stay at the precision the checkpoint specifies, every routed
  expert runs and every logit is computed. Quality/precision is maintained in-line with reference implementations
  in llama.cpp and SGLang ([quality](#quality)). Users can also opt in to highly optimised alternative precision levels
  for expert activations, for faster vs more accurate prefill, with the launch parameters `--a16-activations`,
  `--a8-activations` and `--expert-a4-activations`. The one exception is Qwen4-35B-A3B Dense8, whose prompts take
  8-bit activation routes by default (23-28 % faster, still numerically closer to Qwen's FP8 model than SGLang, by
  about two standard errors); its `--a16-activations` keeps the 16-bit class.
- **Many KV-cache formats.** Rotated INT8 (recommended), K8V4, FP8, NVFP4, the 2-4-bit VQ2 and K4V2, BF16,
  and **bf16p**: BF16 packed losslessly into about 12 bits a value, so the same memory holds 1.31 times the
  tokens with exactly BF16's output.
- **The APIs agents use.** OpenAI Chat Completions and Responses and Anthropic Messages, streaming, with the
  options Claude Code, Codex, Qwen Code, Zed and GitHub Copilot send; recovery of broken tool calls and
  deferred tools for large MCP catalogues; constrained output (JSON Schema, GBNF, regex, choice);
  [`/v1/decide`](docs/serving.md) for decisions from token probabilities, queued ahead of generating
  requests; images and PDFs; and runtime [LoRA adapters](docs/lora.md), such as Harness Hub's for Pi,
  OpenCode and Hermes on the Qwen3.8-27B.
- **Dynamic ablation (uncensoring).** Removes refusals only in the conversations that meet them, on Inkling 2 Mini and
  Qwen4-35B-A3B, with a ready sidecar in each model's repository. Every conversation starts on the stock model; a small
  gate reads the model's own hidden state at the end of each of your messages and moves the conversation to the
  refusal-cut model only when a message needs it. On Inkling 2 Mini none of 100 ordinary requests and none of the 132
  requests of a coding-agent session were cut, while 84 of 87 harmful test prompts were (and about 40 of 100 harmless
  prompts written to look harmful); the requests it left alone took no measurably longer to the first token
  ([how to use it](#dynamic-ablation)).
- **Loop adapters.** Jason Titus's Looped Qwen3.8-27B, Qwen4-35B-A3B and Qwen3.8-Flash-Next recurrent-depth adapters
  run at runtime beside the unchanged artifact: the model's middle layers run several times per token
  (`--loop-passes`) through small trained entry and mixing weights, trading decode speed for depth
  ([how to use them](#loop-adapters)).
- **Open.** Apache 2.0 and developed in the open. Issues and pull requests are welcome.

## At a glance

For the Qwen rows below: one RTX 5090 under Windows 11, every engine at its latest release with its own recommended settings and
drafter (2026-11-27/28). The **agentic workload** replays coding-agent sessions two requests at a time; the
other columns are one request at about 8K to 250K tokens of context (230K on the 27B).

| Model | Infernix vs | Agentic workload, wall time | Agentic workload, mean first token | Decode, one request |
|---|---|---|---|---|
| Qwen3.8-Flash-Next, NVIDIA NVFP4 | [Strata](https://github.com/Niko1221/Strata) | **5.0** vs 11.6 min | **2.6** vs 12.6 s | Infernix 4-11 % faster |
| | [Basalt](https://github.com/jesdga95/basalt) | **5.0** vs 6.4 min | **2.6** vs 5.7 s | Basalt 16 % faster at 8K, level from 128K |
| Qwen3.8-Flash-Next, IQ3_S GGUF | Strata | **4.8** vs 9.1 min | **2.4** vs 10.1 s | level (−4 to +1 %) |
| | Basalt | 4.8 vs **4.4** min | **2.4** vs 4.2 s | Basalt 1.2-1.6× faster |
| | [llama.cpp](https://github.com/ggml-org/llama.cpp) | **4.8** vs 19.9 min | **2.4** vs 13.3 s | Infernix 4.6-7× faster |
| Qwen3.8-27B NVFP4 | [NInfer](https://github.com/Neroued/ninfer) | **11.3** vs 22.5 min | **1.7** vs 4.6 s | Infernix 14-48 % faster with drafting, level without |
| | [Ignis](https://github.com/gpillon/ignis) | level: 11.3 vs 11.4 min | **1.7** vs 2.4 s | Ignis 3 % faster at 8K, Infernix 2-10 % from 128K |

With one long prompt, Infernix reaches the first token sooner than Strata and Basalt on NVFP4 (1.2-1.5×),
NInfer (1.8-2.5× from 128K) and llama.cpp (5.5-6×); on IQ3_S, Basalt (1.25-1.3×) and Strata (4-6 %) are
sooner from 128K, and Ignis is sooner at every length (1.3× from 128K). On the IQ3_S GGUF, Strata, Basalt and
llama.cpp compute with 8-bit activations and Basalt takes its logits from a 2-bit copy of the output head,
where Infernix keeps 16-bit activations and the GGUF's own head. Ignis ran at its shipped defaults, which compute
the KV cache, prompt attention and some weights with fewer bits. Full tables: [Benchmarks](#benchmarks).

## Get started

### With the launcher (recommended)

<p align="center">
  <img src="docs/assets/launcher-dashboard.png" alt="The launcher's dashboard: the loaded model, its inference gauges and the computer's load" width="720">
</p>

1. Download `infernix-<version>-windows-x64.zip` from the
   [latest release](https://github.com/Wallawalla47/Infernix/releases/latest) and unzip it. You need an
   RTX 50-series GPU with NVIDIA driver 580 or later (no CUDA toolkit), and the Visual C++ redistributable
   if it is not installed already.
2. Run `infernix-launcher.exe`. It opens `http://127.0.0.1:1234` in your browser.
3. On **Discover**, pick a model (the [recommended ones](#models) are a good start) and press **Download**.
   The launcher also suggests the drafter and n-gram volume the model needs. Models you already have: add
   their folder on **Models**.
4. On **Models**, press **Load**. Each model starts from its recommended settings; **Configure** changes any
   option, and **Will it fit?** checks a configuration against your GPU and RAM.
5. On **Connect**, copy the settings for Claude Code, Codex, Zed, Qwen Code or Hermes. Tools use
   `http://127.0.0.1:1234/v1` (OpenAI) or `http://127.0.0.1:1234` (Anthropic), and the launcher loads
   whichever model a request names.

The dashboard shows decode and prefill speed, cache hits and the computer's load; the launcher also has a
chat, token usage by model and client, a watchdog and an Ablation page. Everything else: the
[launcher guide](docs/launcher.md). On Linux, [build](#build-from-source) and run `build/apps/infernix-launcher`.

### From the command line

`infernix-serve.exe`, in the same folder, runs one model and serves the same APIs on `http://127.0.0.1:8080`
(`/v1` for OpenAI clients). Download the model's files from its repository ([Models](#models)), then:

**Qwen4-35B-A3B** (every expert resident in 32 GB of VRAM; with the FP8 n-gram volume, on an NVMe drive):

```bat
infernix-serve.exe Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix.infernix --ngram-volume Qwen4-35B-A3B-NVFP4-Infernix.ngram --max-context auto --kv-dtype int8 --spec dflash2 --draft-tokens auto --lm-head-draft
```

For long agent sessions that mostly send one request at a time, Tencent's
[DSpine2 drafter](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix) decoded 9 % faster in an agentic
replay (prompts of 25K-125K tokens), but 12-23 % slower on short prompts at one to four requests (NVFP4 Dense8): download it and put
`--spec auto --draft-tokens auto --draft-model Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix` in place of
`--spec dflash2 --draft-tokens auto --lm-head-draft`. It needs a build newer than the release windows-2026.12.15.

**Qwen3.8-27B** (fits in 32 GB of VRAM):

```bat
infernix-serve.exe Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix --max-context auto --max-concurrency 2 --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto --kv-dtype int8 --preserve-thinking --tolerant-tool-calls on
```

For long agent and coding sessions, the DSpine drafter in the repository's `drafter` folder decodes 12-17 %
faster on code at one request but 5-6 % slower on short chats: put
`--spec dspine --draft-model drafter\Qwen3.8-27B-DSpine-b16-Infernix.infernix` in place of `--spec dflash2`.

**Qwen3.8-Flash-Next** (experts in system RAM; with the DFlash2 drafter and the FP8 n-gram volume):

```bat
infernix-serve.exe Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix-00001-of-00003.infernix --ngram-volume Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram --kv-dtype int8 --max-context 262144 --spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto --max-concurrency 2 --vram-past-budget
```

Every Flash-Next conversion takes the same options with its own file name; the two FP4-Local conversions
take FP4-Local's n-gram volume. `--vram-past-budget` (Windows) gives the expert cache the ~0.6 GiB of VRAM
the per-process budget withholds; leave it out when another program needs that memory.

**Inkling 2 Mini** (add `--vision` for images, and `--vision-offload on` to keep the vision tower in system RAM,
using VRAM only while it encodes an image):

```bat
infernix-serve.exe Inkling-2-Mini-Infernix.infernix --max-context auto --kv-dtype int8 --spec dspark --draft-tokens auto --lm-head-draft
```

**Ornith-1.5-122B** (experts in about 70 GiB of RAM):

```bat
infernix-serve.exe Ornith-1.5-122B-NVFP4-Infernix-00001-of-00003.infernix --max-context 262144 --max-concurrency 2 --kv-dtype int8 --spec mtp --draft-tokens auto
```

Without `--spec`, Infernix picks the drafter itself (`--spec auto`). `infernix-serve.exe --help` lists every
option, `--config FILE` reads them from a TOML file ([example](infernix.example.toml)) and
`--prefix-cache-file PATH` keeps the prefix cache across restarts. More:
[recommended settings per model](docs/cli.md#recommended-settings-per-model), [serving](docs/serving.md),
and the [Qwen4-35B-A3B](docs/qwen4-35b-a3b.md), [Qwen3.8-Flash-Next](docs/qwen3_8-flash-next.md),
[Inkling 2 Mini](docs/inkling2-mini.md) and [Qwen3.5-122B-A10B](docs/qwen3_5-122b.md) guides.

## Models

Every model below runs on the latest release. Each repository's model card gives its files, requirements, quality and
speed. To convert your own
checkpoints: `python -m tools.convert` ([weight conversion](docs/weight-conversion.md)).

### Qwen4-35B-A3B

The NVFP4 artifacts keep every routed expert resident in VRAM; the FP8 ones keep their experts in RAM behind a VRAM
expert cache. The PLE n-gram table is a volume read from an NVMe drive ([guide](docs/qwen4-35b-a3b.md)). Every
artifact bundles the MTP and DFlash2 drafters, the vision tower and a proposal head for `--lm-head-draft`.

| Repository | From | Notes |
|---|---|---|
| **[Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix)** | [nvidia/Qwen4-35B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-NVFP4) | **Recommended.** NVIDIA's own NVFP4 experts bit-exact, dense projections in 8 bits: plain decode the same as RadixArk's Dense8 on one build, slightly further from Qwen's official model (KL +1.9 % prompts, +2.5 % decode); carries no n-gram volume (NVIDIA's table is RadixArk's FP8 volume byte for byte) |
| **[Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-FP8-Infernix)** | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | **Recommended** for Qwen's official weights: its FP8 checkpoint bit-exact; its 30 GiB of FP8 experts live in RAM behind a VRAM expert cache, as Qwen3.8-Flash-Next's do ([guide](docs/qwen4-35b-a3b.md#experts-in-ram)): about 250 tok/s drafted on sampled real text at one lane; holds its own FP8 n-gram volume |
| [Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix) | [nvidia/Qwen4-35B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-NVFP4) | Every weight exactly as NVIDIA stores it (plain decode the same as RadixArk's bit-exact artifact); uses the same FP8 volume |
| [Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | RadixArk's NVFP4 experts bit-exact, dense projections in 8 bits: 272 tok/s plain and about 980 tok/s drafted on a word problem; holds the FP8 n-gram volume that every NVFP4 artifact uses |
| [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | Every weight exactly as RadixArk stores it (213 and about 845 tok/s); holds the lossless BF16 P12 n-gram volume |
| [Swift-Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/wallawalla47/Swift-Qwen4-35B-A3B-FP8-Infernix) | [ukisai/Swift-Qwen4-35B-A3B-FP8](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) | UkisAI's fine-tune that thinks in fewer tokens, bit-exact and run as the FP8 artifact (experts in RAM); smoke-tested, quality and speed not measured; carries no n-gram volume (Swift's table is Qwen's: use the FP8 artifact's) |

**DSpine2 drafter** (optional, any Qwen4-35B-A3B artifact, 389 MB, for long agent sessions at one request):
[Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix),
Tencent's [DSpine2 drafter](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) in NVFP4 (`--draft-model FILE`; without
it the bundled DFlash2 drafter runs). In the launcher, download it on **Discover** and choose it on the model's
**Configure** page ([measurements](docs/qwen4-35b-a3b.md#tencents-dspine2-drafter)).

### Qwen3.8-Flash-Next

The routed experts (63 GiB at NVFP4, 46.9 GiB at IQ3_S) live in system RAM behind a VRAM cache; an SSD tier
reads what does not fit. With less RAM than that, an expert stripe on a second NVMe drive (`--expert-stripe`)
made agent turns of 3-4K new tokens about a fifth faster at 32 GiB of expert RAM
([SSD expert tier](docs/qwen3_8-flash-next.md#ssd-expert-tier)).

| Repository | From | Notes |
|---|---|---|
| **[Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix)** | [nvidia/Qwen3.8-Flash-Next-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4-QAD) | **Recommended.** NVIDIA's quantization-aware-distilled NVFP4, dense layers in 8 bits |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix) | the same | Every weight exactly as NVIDIA stores it |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix) | [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | NVIDIA's NVFP4, dense layers in 8 bits; the one benchmarked |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix) | the same | Every weight exactly as NVIDIA stores it |
| [Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix) | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`IQ3_S`) | The GGUF bit-exact: the least RAM (46.9 GiB of experts) and the fastest decode, slower long prefill |
| [Qwen3.8-Flash-Next-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix) | [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) | Qwen's FP8: the most accurate and the slowest (its 112.6 GiB of experts need the SSD tier on 96 GB) |
| [Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix) | [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | NVIDIA's quantization-aware-distilled FP4, 16-bit expert activations |
| [Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix) | [orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4) | Abliterated (refusals removed) |
| [Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix) | [edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local](https://huggingface.co/edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local) | FP4-Local with Huihui's abliteration |
| [Swift-1.5-Qwen3.8-Flash-Next-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Swift-1.5-Qwen3.8-Flash-Next-NVFP4-Dense8-Infernix) | [ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4) | UkisAI's fine-tune that thinks in fewer tokens (smoke-tested only) |

**Drafter** (recommended for every conversion, 776 MB):
[Qwen3.8-Flash-Next-DFlash2-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix),
Inco AI's [DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) in 8 bits, 5-17 % faster
than the model's own MTP.

**N-gram volume** (required, on an NVMe drive; any one runs any conversion). The QAD, uncensored, Huihui and
Swift repositories carry none, so download one of these:

| Volume | Format | Size | Use |
|---|---|---:|---|
| [`Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix/blob/main/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram) | FP8 | 52.4 GB | **Recommended** (a copy is in the Dense8 repository) |
| [`Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix/blob/main/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram) | NVFP4 | 29.1 GB | **Recommended for the two FP4-Local conversions** |
| [`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix/blob/main/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.ngram) | IQ4_NL | 29.1 GB | The IQ3_S conversion's own |
| [`Qwen3.8-Flash-Next-BF16.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix/blob/main/Qwen3.8-Flash-Next-BF16.ngram) | BF16 | 109.2 GB | Qwen's own table |
| [`Qwen3.8-Flash-Next-BF16-P12.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix/blob/main/Qwen3.8-Flash-Next-BF16-P12.ngram) | BF16 P12 | 81.9 GB | The BF16 values bit for bit in 12.8 bits each |

### Qwen3.8-27B

Resident in VRAM.

| Repository | From | Notes |
|---|---|---|
| **[Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact)** | [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) | **Recommended.** NVIDIA's quantization-aware-distilled NVFP4, bit-exact, with MTP, a DFlash2 drafter and a proposal head (Infernix only) |
| [Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3) | the same | The same checkpoint in NInfer's form (NInfer and Infernix) |
| [Qwen3.8-27B-NVIDIA-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-NInferV3) | [nvidia/Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) | NVIDIA's NVFP4 |
| [Qwen3.8-27B-Quasar-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-Quasar-NVFP4-NInferV3) | [QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4) | QAT-trained NVFP4 |
| [Qwen3.8-27B-Uncensored-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-Uncensored-NVFP4-NInferV3) | [orcarouter/Qwen3.8-27B-Uncensored-NVFP4](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-NVFP4) | Abliterated (safety alignment largely removed) |
| [Swift-Qwen3.8-27B-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Swift-Qwen3.8-27B-NVFP4-NInferV3) | [ukisai/Swift-Qwen3.8-27B-NVFP4](https://huggingface.co/ukisai/Swift-Qwen3.8-27B-NVFP4) | UkisAI's token-efficient fine-tune (smoke-tested only) |
| [neroued/Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | NInfer's official NVFP4 artifact; the one benchmarked |
| [neroued/Qwen3.8-27B-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | the same | NInfer's official `groupwise-int` artifact |

**DSpine drafter** (any 27B NVFP4 artifact, 1.53 GiB, for long agent and coding sessions):
[`drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix`](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact/tree/main/drafter)
in the QAD-Exact repository, Tencent's [DSpine drafter](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16)
with parts in NVFP4 (`--spec dspine --draft-model FILE`).

### Qwen3.6

| Repository | From | Notes |
|---|---|---|
| [neroued/Qwen3.6-27B-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | NInfer's official `groupwise-int` artifact |
| [neroued/Qwen3.6-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) | the same | NInfer's official NVFP4 artifact |
| [neroued/Qwen3.6-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | NInfer's official `groupwise-int` MoE artifact, with a DFlash drafter |

The `neroued` artifacts are NInfer's, loaded unchanged; every card's source is versioned in
[`model-cards/`](model-cards/).

### Qwen3.5-122B-A10B

The routed experts (60.75 GiB) live in system RAM behind a VRAM cache ([guide](docs/qwen3_5-122b.md)).

| Repository | From | Notes |
|---|---|---|
| **[Ornith-1.5-122B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Ornith-1.5-122B-NVFP4-Infernix)** | [ornith-ai/Ornith-1.5-122B-NVFP4](https://huggingface.co/ornith-ai/Ornith-1.5-122B-NVFP4) | The checkpoint's weights as stored, with its MTP drafter, the [DFlash2 drafter](https://huggingface.co/incoai/Ornith-1.5-122B-DFlash2), vision and a proposal head |
| **[Ornith-1.5-122B-UNCENSORED-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Ornith-1.5-122B-UNCENSORED-NVFP4-Infernix)** | [dealignai/Ornith-1.5-122B-UNCENSORED-NVFP4](https://huggingface.co/dealignai/Ornith-1.5-122B-UNCENSORED-NVFP4) | The refusal-removed export, with the same drafters, vision and proposal head |

### Inkling 2 Mini

Thinking Machines' looped model, resident in VRAM ([guide](docs/inkling2-mini.md)).

| Repository | From | Notes |
|---|---|---|
| **[Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix)** | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | The checkpoint bit-exact, with its DSpark drafter, vision tower and a token ranking for `--lm-head-draft`; one file of about 20.3 GB |

**DFlash2 drafter** (515 MB): incoai's drafter in the repository's
[`drafter`](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix/tree/main/drafter) folder, faster than
DSpark on short prompts and slower on long contexts and in agentic use
([measured](docs/inkling2-mini.md#speed-and-memory-against-dspark)).

### Adapters and sidecars

Each loads at startup beside the unchanged artifact, and the launcher's **Configure** page has a field for each. The
commands below download with `hf` (`pip install -U huggingface_hub`).

#### Dynamic ablation

A refusal-cut sidecar with its gate is in the [Inkling 2 Mini](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix)
repository and in each of the three [Qwen4-35B-A3B](#qwen4-35b-a3b) repositories. Download its folder, then add
`--ablate` and `--dynamic-ablation on` to your usual command. Until the next release, those folders hold the earlier
format (`sidecar.json` with its rows files, as of 2026-12-09), which this `main` no longer reads: convert one with the
launcher's **Convert** (Models, Ablation sidecars), which writes the `.safetensors` file the commands below name.

```bat
hf download wallawalla47/Inkling-2-Mini-Infernix --include "ablation/refusal-cut-v1-inkling2-mini/*" --local-dir .
infernix-serve.exe Inkling-2-Mini-Infernix.infernix --max-context auto --kv-dtype int8 --ablate ablation\refusal-cut-v1-inkling2-mini\refusal-cut-v1-inkling2-mini.safetensors --dynamic-ablation on
```

```bat
hf download wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix --include "ablation/refusal-cut-v1-qwen4-35b-a3b/*" --local-dir .
infernix-serve.exe Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix <your usual options> --ablate ablation\refusal-cut-v1-qwen4-35b-a3b\refusal-cut-v1-qwen4-35b-a3b.safetensors --dynamic-ablation on
```

In the launcher, pick the sidecar under **Configure → Ablation sidecar** and switch **Dynamic ablation** on. Without
`--dynamic-ablation on` the cut applies to every request; that always-on `--ablate` works on every model but Gemma 4
(its startup refuses it; see the [capability guide](docs/gemma4-selection-guide.md)), and the
launcher's **Ablation** page fits a sidecar for yours ([ablation sidecars](docs/ablate.md),
[dynamic ablation](docs/ablate.md#dynamic-ablation)).

#### Loop adapters

Download the adapter into a folder of its own (it must hold one `ckpt_*.safetensors` with its `.json`) and name that
folder with `--loop-adapter`. The three Qwen4-35B-A3B repositories and the Flash-Next NVIDIA NVFP4, Dense8, IQ3_S, FP8
and FP4-Local repositories carry a copy in `loop-adapter/`:

```bat
hf download wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix --include "loop-adapter/*" --local-dir .
infernix-serve.exe Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix <your usual options> --loop-adapter loop-adapter --loop-passes 3
```

The 27B's is in its author's repository (any Qwen3.8-27B artifact):

```bat
hf download sliderforthewin/Looped-Qwen3.8-27B --include "v3.1/ckpt_200.*" --local-dir Looped-Qwen3.8-27B
infernix-serve.exe <Qwen3.8-27B artifact> <your usual options> --loop-adapter Looped-Qwen3.8-27B\v3.1 --loop-passes 3
```

`--loop-passes N` (1-8, 1 being the base model) sets the depth, by default the adapter's own (3; 2 on Flash-Next); each
pass costs KV memory and decode speed. On the 27B a request may ask for a shallower depth with `loop_passes`; elsewhere
every request runs the server's. `--lora` and `--ablate` run beside a loop adapter; `--lossless` and `--reference`
refuse it. In the launcher: **Configure → Loop adapter folder** ([Looped Qwen](docs/looped-qwen.md)).

#### LoRA adapters

`--lora FOLDER` applies a Hugging Face PEFT adapter (`adapter_model.safetensors` and `adapter_config.json`) to the
dense 27B models, Qwen4-35B-A3B (its experts resident or offloaded) and Inkling 2 Mini, such as [Harness Hub](https://huggingface.co/harness-hub)'s adapters for the Pi,
OpenCode and Hermes agent harnesses; the launcher lists them under **Discover → LoRA adapters**
([LoRA adapters](docs/lora.md)).

## Benchmarks

For the Qwen/Inkling sections below: RTX 5090 (32 GB) on **PCIe Gen5 x8**, Core i9-13900K, 96 GB DDR5, Windows 11, 2026-11-27/28 (Inkling 2 Mini
2026-11-29/30). Every engine ran
its latest release natively on Windows with its own recommended settings and drafter and the same 84 GiB RAM
budget; in the agentic replay each engine also had the same system RAM for itself and its prompt cache. Gen5
x16 reads Flash-Next's prompts up to twice as fast. TTFT: time to the first token; bold: best in its row. The
full tables, what each engine computes, Infernix's precision options, drafter comparisons and methods:
[Engine comparisons](docs/performance/engine-comparison.md).

**Gemma 4 31B (separate machine/methods):** on a Ryzen 7 5800XT/64 GiB, PCIe Gen4 x16 RTX5090,
32,681-input/512-output cold requests had median wire TG off/spec of **68.32/118.55**
(best-medium), **61.10/107.14** (mixed-A), **51.75/87.60** (q5-g64), **50.32/81.98**
(Basalt). Infernix fixed d2 versus Basalt adaptive cap7; different weights, arithmetic, caches,
host placement and unproved template/source equality make these directional observations, not a
quality or universal speed ranking. [All four lengths, TTFT, fidelity, capacity and adverse results](docs/performance/engine-comparison.md#gemma-4-31b-infernix-and-basalt).

### Qwen3.8-Flash-Next NVFP4: Infernix vs Strata and Basalt

Infernix runs the Dense8 conversion of NVIDIA's checkpoint with Inco AI's DFlash2 drafter; Strata v0.2.22 and
Basalt v0.5.7 run NVIDIA's checkpoint as their own packs with the model's MTP drafter.

| Context | TTFT: Infernix | Strata | Basalt | Decode tok/s: Infernix | Strata | Basalt |
|---|---:|---:|---:|---:|---:|---:|
| ~8K | **1.91 s** | 2.89 s | 2.68 s | 184 | 176 | **214** |
| ~128K | **12.21 s** | 15.90 s | 15.40 s | 178 | 161 | **179** |
| ~250K | **24.47 s** | 31.30 s | 29.97 s | **204** | 186 | 202 |

| Agentic replay (two at a time, three seeds) | Strata | Basalt | Infernix |
|---|---:|---:|---:|
| Mean TTFT | 12.6 s | 5.7 s | **2.6 s** |
| 90th-percentile TTFT | 27.2 s | 13.4 s | **6.8 s** |
| Prompt tokens from cache | 39.0 % | 83.5 % | **84.6 %** |
| Output tok/s, one request | 117 | **187** | 175 |
| Output tok/s, batched | 67 | 142 | **169** |
| Wall time | 11.6 min | 6.4 min | **5.0 min** |

In decode Strata and Basalt run the experts' activations at 8 bits (the checkpoint specifies 4, as Infernix
runs them), and Basalt every other quantized projection's at 8 bits where Infernix keeps 16. Basalt reads its n-gram
table from the SSD here: in RAM it does not fit beside its experts.

### Qwen3.8-Flash-Next IQ3_S: Infernix vs Strata, Basalt and llama.cpp

All four run ISTA-DASLab's GSQ-RCO `IQ3_S` GGUF: Infernix its bit-exact conversion with the DFlash2 drafter,
Strata and llama.cpp b12810 the GGUF itself, Basalt its IQ3_S pack.

| Context | TTFT: Infernix | Strata | Basalt | llama.cpp | Decode tok/s: Infernix | Strata | Basalt | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ~8K | 1.31 s | 1.67 s | **1.30 s** | 7.15 s | 226 | 224 | **362** | 46 |
| ~128K | 17.86 s | 16.84 s | **13.74 s** | 107.50 s | 193 | 191 | **305** | 42 |
| ~250K | 35.59 s | 34.16 s | **28.50 s** | 217.18 s | 263 | 273 | **326** | 37 |

| Agentic replay (two at a time, three seeds) | Strata | Basalt | llama.cpp | Infernix |
|---|---:|---:|---:|---:|
| Mean TTFT | 10.1 s | 4.2 s | 13.3 s | **2.4 s** |
| 90th-percentile TTFT | 22.2 s | 10.3 s | 37.1 s | **5.5 s** |
| Prompt tokens from cache | 49.7 % | 76.7 % | 83.8 % | **84.4 %** |
| Output tok/s, one request | 171 | **307** | 48 | 190 |
| Output tok/s, batched | 97 | **239** | 41 | 185 |
| Wall time | 9.1 min | **4.4 min** | 19.9 min | 4.8 min |

All four hold the GGUF's weights as published, but Strata, Basalt and llama.cpp compute their matrix multiplies
with **8-bit activations**, and Basalt also reads the hyper-connection matrices from an 8-bit copy and takes its
logits from a 2-bit copy of the output head. Infernix keeps 16-bit activations; with 8-bit ones
(`--a8-activations`, an option) it finishes the replay in 4.1 min, and Basalt still decodes 1.2-1.5× as fast.

### Qwen3.8-27B: Infernix vs NInfer and Ignis

Infernix and NInfer `40dec5ff3` serve NInfer's
[Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer), each with its own
recommended drafter. Ignis\* v0.11.1 reads only NInfer's older container format, so it runs its own conversion.

| Context | TTFT: Infernix | NInfer | Ignis\* | Drafting tok/s: Infernix | NInfer | Ignis\* | No drafting tok/s: Infernix | NInfer | Ignis\* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ~8K | 0.61 s | 0.70 s | **0.56 s** | 220 | 179 | **227** | 76 | 75 | **90** |
| ~128K | 17.90 s | 31.76 s | **14.07 s** | **194** | 170 | 176 | 64 | 63 | **65** |
| ~230K | 46.10 s | 114.52 s | **34.91 s** | **187** | 126 | 184 | **57** | 56 | 53 |

| Agentic replay (two at a time, five seeds) | NInfer | Ignis\* | Infernix |
|---|---:|---:|---:|
| Mean TTFT | 4.6 s | 2.4 s | **1.7 s** |
| 90th-percentile TTFT | 11.2 s | 5.5 s | **4.6 s** |
| Prompt tokens from cache | **91.0 %** | 86.4 % | **91.0 %** |
| Output tok/s, one request | 91 | **196** | 192 |
| Output tok/s, batched | 129 | 239 | **245** |
| Wall time | 22.5 min | 11.4 min | **11.3 min** |

\* Ignis ran at its shipped defaults, which compute below the others: an `hq-e8-2b` KV cache (the others ran
INT8), FP8 weights for the layers its conversion keeps out of NVFP4, and FP8 attention in prompts. Its quality
was not measured.

### Inkling 2 Mini: Infernix vs NInfer, Basalt and llama.cpp

2026-11-29 (agentic replay) and 2026-11-30 (cold prefill and quality). Each engine serves Thinking Machines' release from its own file with its own DSpark
drafter and an 8-bit KV cache, and had 70 GiB of system RAM for itself and its prompt cache: Infernix its bit-exact
artifact with INT8 KV; NInfer `22c225b60` its artifact (the release's expert codes with offline-calibrated static W4A4
multipliers) with FP8 KV, as its Inkling attention has no INT8 profile, and no prompt cache in RAM (its Inkling route
keeps it on the GPU only); Basalt v0.6.0 its pack (the release's NVFP4 experts, its MXFP8 experts and the attention,
gate, convolution and output projections in Q8_0, the head rounded to Q8_0) with INT8 KV; llama.cpp b12844 ggml-org's
NVFP4 GGUF (the release's NVFP4 experts, the rest Q8_0) with Q8_0 KV.

| Each path's speed and quality | NInfer | Basalt | llama.cpp | Infernix |
|---|---:|---:|---:|---:|
| Prefill tok/s, cold 8K / 64K prompt | **24.7K / 20.4K** | 17.4K / 16.3K | 5.1K / 3.3K | 17.3K / 13.4K |
| Prompt path: × honest rounding | 1.12× | 0.72×¹ | 0.99× | 1.01× |
| Decode tok/s, one request | 293 | **387** | 133 | 330 |
| Decode path: × honest rounding | 1.01× | **0.76×** | 0.79× | 1.00× |

× honest rounding: mean KL divergence from the exact model over WikiText-2 (611 chunks) divided by that of an ideal
implementation rounding at every step; lower is closer ([quality](#quality)). NInfer reads prompts fastest and
furthest from the exact model; Basalt and llama.cpp decode closest to it, with the experts' activations at 8 bits
where the checkpoint, and Infernix by default, keep 4 ([detail](docs/performance/engine-comparison.md#speed-and-quality-by-path)).
Prefill and quality 2026-11-30, decode from the replay below.

1. Basalt's prompt path writes no logits: this is the first token after a cold prefill, read through a decode window,
   on every 16th position; on those positions Infernix's prompt path is 0.95×.

| Agentic replay (two at a time, three seeds) | NInfer | Basalt | llama.cpp | Infernix |
|---|---:|---:|---:|---:|
| Mean TTFT | **0.7 s** | 1.3 s | 5.6 s | 0.8 s |
| 90th-percentile TTFT | 1.5 s | 3.4 s | 9.9 s | **1.3 s** |
| Prompt tokens from cache | 89.1 % | 89.2 % | 89.4 % | **89.8 %** |
| Output tok/s, one request | 293 | **387** | 133 | 330 |
| Output tok/s, batched | 319 | **323** | 99 | 307 |
| Wall time | 6.0 min | 5.6 min | 17.0 min | **5.5 min** |

NInfer read uncached prompts 1.5× as fast as Infernix here (18,800 against 12,200 tok/s; Infernix has since become 4 %
faster at it), which gives it the lower mean first-token time. Basalt decodes fastest, with its dense projections at 8
bits where the release keeps them at 16. Wall times overlap: they vary by up to 20 % between seeds, as each engine
samples its own replies.

### Qwen4-35B-A3B: Infernix vs NInfer, Basalt and SGLang

2026-12-07 on the same PC and GPU, Infernix at `d9e97b04c`. Infernix and SGLang serve RadixArk's NVFP4 checkpoint,
NInfer and Basalt their own NVFP4 conversions of Qwen's BF16 release; every engine serves its own file with an 8-bit
KV cache, a 262,144-token context and two request lanes, and had 70 GiB of system RAM for itself and its prompt
cache: Infernix its Dense8 artifact (every expert resident in VRAM) with INT8 KV and DFlash2
drafting, once with the default route then (three-term 4-bit prompt experts, as precise as 16-bit activations; since
2026-12-12 `--a16-activations`, below the table) and once with `--expert-a4-activations` (two-term 4-bit prompt experts); NInfer `8c115d92` its artifact
with FP8 KV and DFlash2; Basalt `7888a922` its pack with INT8 KV and the drafting its server starts with; SGLang
(PR 55182, `b69214f35`, in WSL2, so its timings include WSL) the checkpoint's own NVFP4 with 4-bit weights and 16-bit
activations in the experts (its RTX 5090 recipe), FP8 KV, and no drafting in the replay, as its drafters do not fit
at this context (its MTP drafter fits only 15K).

| Each path's speed and quality | NInfer | Basalt | SGLang | Infernix | Infernix `--expert-a4-activations` |
|---|---:|---:|---:|---:|---:|
| Prefill tok/s, cold 8K / 64K prompt | **42.3K / 37.7K** | 25.0K / 31.5K | 16.9K / 16.0K | 24.8K / 24.3K | 35.3K / 33.5K |
| Prompt path: × SGLang, from Qwen's FP8 | 1.61× | 1.03×¹ | 1.00× | **0.94×** | 1.46× |
| Decode tok/s, one request | 457 | 426 | 108² | 467 | **506** |
| Decode path: × SGLang, from Qwen's FP8 | 1.52× | 1.03× | 1.00× | **0.93×** | 0.99× |

× SGLang, from Qwen's FP8: mean KL divergence from Qwen's official FP8 model, computed losslessly by Infernix (every
operation correctly rounded), over WikiText-2 (200 chunks of 512 tokens), divided by SGLang's on the same path (prompt
0.0706, decode 0.0711); lower is closer to the official model. SGLang runs RadixArk's checkpoint unchanged with 16-bit
activations in its experts; that checkpoint itself, computed exactly, is 0.92× SGLang's prompt figure and 0.91× its
decode figure (0.0647), so engines on it start from there. NInfer and Basalt quantized their own weights from Qwen's
BF16 release, so their figures include their conversions. Against RadixArk's checkpoint's own exact model, Infernix's
default then (the 16-bit class, below the table) sits at honest rounding on both paths (0.99× and 1.00× an ideal implementation rounding at every step,
[quality](#quality)); its `--expert-a4-activations` route reads 4-bit activations in prompts and 16-bit ones in decode.
NInfer reads prompts fastest and furthest from the official model; SGLang is the slowest reader. Prefill and quality are from cold,
one-request runs (prefill: mean of two passes in opposite order); decode speed is the replay's, as above. The decode
path is scored with the text's tokens forced, each engine with its drafting (SGLang without, as in its speed).

1. Basalt's prompt path writes no logits: this is the first token after a cold prefill, read through a decode window,
   on every 16th position, against SGLang on the same positions; there Infernix's default prompt path is 0.96× and
   `--expert-a4-activations` 1.42×.
2. SGLang without drafting, at the replay's long contexts. On short prompts in a one-request run it decodes 190 tok/s,
   and 220 to 380 tok/s with its MTP drafter (15K context at most).

Since 2026-12-12 Dense8's default route reads prompts on 8-bit activation routes (`--a8-activations`). Everywhere in
this section, Infernix's default and its "Infernix" columns are the 16-bit class, which `--a16-activations` gives
since. The 8-bit default was measured on a later build (2026-12-11; cold one-request prompts, the median of three
after a warm-up, the two arms one after the other):
- **Cold prompts:** 23.0K / 32.7K / 30.1K tok/s at 1K / 8K / 64K tokens, against the 16-bit class's 18.4K / 25.6K /
  24.4K.
- **Distance from Qwen's FP8 model:** its prompt path is 0.97× SGLang and its decode path 0.94× (0.0688 and 0.0671,
  margins of 0.0018 and 0.0010 that are each about two standard errors of the difference), against 0.94× and 0.93×
  for the 16-bit class. It has not been scored against RadixArk's exact model, so the honest-rounding figures here
  and under [quality](#quality) are the 16-bit class's.
- **Decode:** plain decode is level. With DFlash2 it was level on code, edit and math prompts but 7.6 % slower on a
  prose prompt, whose drafts were accepted less often.
- **Not rerun:** the agentic replay below ([guide](docs/qwen4-35b-a3b.md#routes-and-precision)).

| Agentic replay (two at a time, three seeds) | NInfer | Basalt | SGLang | Infernix | Infernix `--expert-a4-activations` | Infernix FP8 artifact |
|---|---:|---:|---:|---:|---:|---:|
| Mean TTFT | **0.5 s** | 1.4 s | 2.7 s | 0.6 s | 0.5 s | 1.2 s |
| 90th-percentile TTFT | **1.2 s** | 3.3 s | 8.0 s | 1.7 s | 1.5 s | 2.9 s |
| Prompt tokens from cache | **90.9 %** | 89.9 % | 71.3 % | 89.7 % | 89.4 % | 89.6 % |
| Output tok/s, one request | 457 | 426 | 108 | 467 | **506** | 280 |
| Output tok/s, batched | **547** | 455 | 127 | 533 | 544 | 312 |
| Wall time | **4.7 min** | 5.4 min | 16.8 min | 5.1 min | 5.1 min | 6.8 min |

The FP8 artifact is Qwen's official FP8 weights with the routed experts held in host memory behind a VRAM expert
cache; it had 17 GiB of RAM left for its prompt cache. NInfer leads most rows: it reads uncached prompts faster than
Infernix's default (33.1K against 23.6K tok/s in the replay's requests with no cache hit; Infernix's
`--expert-a4-activations` reads 32.0K) and so has the lowest first-token times: Infernix's default takes 35 % longer to first token on
average, `--expert-a4-activations` 8 % longer. The `--expert-a4-activations` route decodes
one request fastest. SGLang served only 71 % of prompt tokens from its cache, which lives in VRAM only (the others
used host RAM), so it prefilled 2.8 times as many tokens as Infernix and re-prefilled whole prompts on some turns.
Wall times overlap: they vary by up to 60 % between seeds, as each engine samples its own replies (130 requests a
seed, temperature 1.0, seeds 42 to 44).

### Quality

How far each engine's output is from the exact model: mean KL divergence with llama.cpp's statistics on
WikiText-2 (580 chunks of 512 tokens; the same PC, 2026-11-28), against Infernix's lossless route on the same
weights (every operation correctly rounded). **Honest rounding**, an ideal implementation off by at most one unit
in the last place at every rounding, shows how sensitive the model itself is to rounding; × is the multiple of
it, and lower is closer. Full results with 95 % intervals: [Quality](docs/quality.md).

| Weights | Engine | Prompt: mean KLD | Decode: mean KLD | Decode: perplexity vs exact |
|---|---|---:|---:|---:|
| **Qwen3.8-27B NVFP4** (honest rounding 0.00160) | Infernix | 0.01690 (10.5×) | 0.00437 (2.73×) | −0.12 % |
| | NInfer `40dec5ff3` | 0.01660 (10.4×) | 0.00436 (2.72×) | −0.02 % |
| | vLLM 0.34.0² | 0.01788 (11.2×) | 0.01770 (11.0×) | +0.85 % |
| **Qwen3.8-Flash-Next IQ3_S** (honest rounding 0.01601) | Infernix | 0.01465 (0.91×) | 0.01443 (0.90×) | −0.04 % |
| | llama.cpp b12810 | 0.01526 (0.95×) | 0.01531 (0.96×) | −0.01 % |
| | Strata v0.2.22 | | 0.01517 (0.95×) | −0.03 % |
| | Basalt v0.5.7 | | 0.01922 (1.20×) | +0.47 % |
| **Qwen3.8-Flash-Next FP4-Local**¹ (honest rounding 0.01475) | Infernix | 0.01354 (0.92×) | 0.01335 (0.90×) | +0.08 % |
| **Inkling 2 Mini**³ (honest rounding 0.01381) | Infernix | 0.01370 (0.99×) | 0.01376 (1.00×) | +0.04 % |
| | NInfer `22c225b60` | 0.01479 (1.07×) | 0.01309 (0.95×) | +0.03 % |
| **Qwen4-35B-A3B NVFP4**⁴ (honest rounding 0.02868) | Infernix `--a16-activations` | 0.02847 (0.99×) | 0.02872 (1.00×) | +0.11 % |
| | Infernix `--expert-a4-activations` | 0.07278 (2.54×) | 0.03409 (1.19×) | +0.15 % |
| | NInfer `8c115d92` | 0.10475 (3.65×) | 0.09813 (3.42×) | +1.15 % |
| | Basalt `7888a922` | 0.08157 (2.85×)¹ | 0.07669 (2.67×) | −0.17 % |
| | SGLang PR 55182 | 0.03363 (1.17×) | 0.03410 (1.19×) | +0.02 % |

- **27B**: every engine's prompt path is about 10× honest rounding, because the artifact specifies 4-bit and
  8-bit activations there. Decoding with 16-bit activations, Infernix and NInfer come down to 2.7×; vLLM stays
  at 11×.
- **Flash-Next**: Infernix, llama.cpp and Strata sit at or slightly below honest rounding. Basalt is at 1.20×
  and the only one there whose perplexity rises measurably.
- **Inkling 2 Mini**: Infernix sits at honest rounding on both paths. NInfer's prompt path is the further (1.07×,
  8 % above Infernix's); its decode path is the closer (0.95×, 5 % below Infernix's). With INT8 KV (Infernix's
  recommendation) Infernix's rows rise by at most 0.0003. With 8-bit KV, llama.cpp's and Basalt's decode paths are
  about 20 % closer (0.79× and 0.76×), with the experts' activations at 8 bits where the checkpoint gives them 4:
  Infernix's `--a16-activations` reaches 0.74× and decodes 6 % slower.
- **Not measured yet**: NVIDIA's NVFP4 weights of Flash-Next, and Ignis. Strata and Basalt compute no prompt
  logits, so they have decode rows only.

1. FP4-Local was measured on 200 chunks, so its intervals are wider.
2. vLLM cannot load NInfer's artifact, so it ran Unsloth's checkpoint of the same model with the artifact's
   embedding. KV cache: BF16 on the 27B, 8-bit on Flash-Next (INT8; llama.cpp Q8_0).
3. Inkling 2 Mini: all 611 chunks, 2026-11-29, each engine its own artifact of the checkpoint's weights, BF16 KV
   and BF16 logits. With each engine's replay KV (2026-11-30), prompt / decode: Infernix (INT8) 0.01398 / 0.01377,
   NInfer (FP8, its sliding windows too) 0.01552 / 0.01399, llama.cpp (Q8_0) 0.01370 / 0.01092, Basalt (INT8;
   prompt: the first token after a cold prefill) 0.00998 / 0.01048.
4. Qwen4-35B-A3B: 200 chunks of 512 tokens, 2026-12-07, against Infernix's lossless route on RadixArk's NVFP4
   weights (the floor is the mean of five noise seeds); INT8 KV (NInfer and SGLang: FP8), BF16 logits. NInfer and
   Basalt quantized their own weights from Qwen's BF16 release, so their rows here include their weights'
   difference from RadixArk's; their distance from Qwen's official FP8 model is in
   [the comparison above](#qwen4-35b-a3b-infernix-vs-ninfer-basalt-and-sglang). Basalt's prompt row is the first token
   after a cold prefill on every 16th position, where Infernix's 16-bit class is 0.98×. SGLang's decode path ran without
   drafting (2026-12-08). Infernix's first row is the 16-bit class, Dense8's default when measured and
   `--a16-activations` since 2026-12-12. Dense8's default 8-bit prompt routes have not been scored on this table;
   against Qwen's FP8 model their prompt path reads 1.03× the 16-bit class's
   ([the comparison above](#qwen4-35b-a3b-infernix-vs-ninfer-basalt-and-sglang)).

## Build from source

### Windows

Prerequisites: Visual Studio 2026 (or 2022, MSVC 14.44) with its C++ CMake tools (they bring Ninja); the CUDA
13.4 toolkit (CMake refuses an older one; later ones are untested: [build system](docs/maintainer/build-system.md)); FFmpeg, libjpeg-turbo and curl from vcpkg
(`x64-windows`, at `C:\vcpkg`; adjust the paths at the top of `build_native.bat`); and Python 3.11 or later
for the PDFium download.

```bat
py -3 -I tools\deps\fetch_pdfium.py
build_native.bat configure
build_native.bat build
```

The server and launcher are in `build-windows\apps\Release`, with their DLLs beside them. Without PDFium the
build succeeds and PDF documents are refused; `fetch_pdfium.py --archive FILE` unpacks a copy you already
downloaded, and `PDFIUM_ROOT` names a tree elsewhere (run `build_native.bat configure` again after adding it).

To run on another PC, copy the DLLs beside the executables; it needs an RTX 50-series GPU, NVIDIA driver 580
or later and the Visual C++ redistributable. `packaging\windows\package_release.ps1` packs the server, launcher,
DLLs and licences into a release zip ([third-party notices](packaging/windows/THIRD_PARTY_NOTICES.md)); it
needs a clean build from a git checkout (or with `INFERNIX_BUILD_ID` set) whose executables carry that exact
revision, with PDFium, and the FFmpeg source and port record of the installed vcpkg tree. It checks them all, and
publishes the release zip and the FFmpeg source zip together or not at all.

<a name="quick-start-linux"></a>

### Linux and WSL2

Tested on Ubuntu 24.04 with CUDA 13.4 and GCC 13.3. Prerequisites: CUDA 13.4 (CMake refuses an older toolkit:
CUDA 13.2 miscompiles sm_120a code), CMake 3.28+, a C++20 compiler, Ninja, `pkg-config`, the FFmpeg,
libjpeg-turbo and curl development packages, and Python 3.11 or later for the PDFium download:

```bash
sudo apt-get install -y build-essential cmake ninja-build pkg-config libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libjpeg-turbo8-dev libcurl4-openssl-dev
python3 -I tools/deps/fetch_pdfium.py   # PDF documents (PDFium); prints the tree for PDFIUM_ROOT
cmake --preset release -DPDFIUM_ROOT="$PWD/build-deps/pdfium/chromium-8152/linux-x64"
cmake --build build -j
```

The server is `build/apps/infernix-serve` and the launcher `build/apps/infernix-launcher`. The server loads
`libpdfium.so` from the PDFium tree, so keep it in place or put the library on the loader path. Ubuntu 24.04's
FFmpeg (6.1) refuses animated WebP images, which need FFmpeg 8.

Under WSL2, use the Windows NVIDIA driver (install none inside WSL) and keep models in the Linux filesystem
(`/mnt/` reads are slow). Infernix plans RAM against the VM's memory (`.wslconfig`'s `memory=`), which Windows
cannot see it use: keep that limit below what Windows can spare, or set `--host-context-mib`.

### Docker

The [`Dockerfile`](Dockerfile) builds the server in a CUDA 13.4 image, for Docker or Podman with the NVIDIA
Container Toolkit on the host. The build context holds only the tracked sources the build compiles (the
[`.dockerignore`](.dockerignore) is an allowlist) and has no `.git`, so pass the revision the binaries record
(`git describe`, with `--dirty` marking uncommitted changes); the build fails without it, and the image carries it
as its `org.opencontainers.image.revision` label. Mount the model's folder and publish the port:

```bash
docker build --build-arg INFERNIX_BUILD_ID="$(git describe --always --tags --dirty)" -t infernix .
```

```bash
docker run --rm --gpus device=0 -v /models:/models -p 8080:8080 infernix infernix-serve /models/<artifact>.infernix --host 0.0.0.0 --port 8080
```

Podman takes the same commands, with `--device nvidia.com/gpu=0` in place of `--gpus device=0`.

## Models

Each repository's model card gives its files, requirements, recommended command, quality and speed.
`python -m tools.convert` converts your own Qwen checkpoints of the architectures below
([weight conversion](docs/weight-conversion.md)); Gemma 4 31B and 26B-A4B have their own builders, below.

### Gemma 4 (31B dense and 26B-A4B MoE)

Both sizes are served. **Start here:** the [beginner guide](docs/gemma4-guide.md) (a ready `.ninfer` to
your first text, then building your own), the [selection guide](docs/gemma4-selection-guide.md)
(card classes, presets, serving policy and qualification boundaries), [image input](docs/gemma4-vision.md)
(opt-in vision on both sizes) and the [cross-engine comparison](docs/performance/gemma4.md) (26B and 31B
serving and fidelity rows against Basalt, NInfer and llama.cpp; descriptive observations, not a
precision-matched engine ranking).

The 31B dense is the measured, supported route; the build commands below are the 31B ones. The
26B-A4B MoE is an implemented route with measured fit and serving evidence but no quality
qualification; its one-command builder (`tools.convert.gemma4_26b_build`) is in the
[beginner guide](docs/gemma4-guide.md). Image input (`--vision`) is opt-in on both sizes and
only in an artifact that embeds the vision tower; video is refused.

Serves grouped-Q4 weights (`q4_g32`/`q4_g128`/`q4_g256`, FP16 scales; W4A8 prefill), native GPTQ5 group64
(A16, optional FP8/INT8 prefill), or imported IQ3 GGUF projection blocks (AllowA8 prefill and decode).
Compatible global-FP8 roleplay builder/profile/generated-launcher routes select FP8 sliding rings;
native Engine/CLI ring default stays BF16. Explicit `--gemma4-sliding-kv bf16` wins; global BF16
resolves an omitted builder ring to BF16. BF16 QK is compute, not storage. Key-only globals remain
specific to explicit `memory-16gb`, opt-in `cm2-24gb`, or the explicit key-only flag. MTP uses Google's separate assistant,
with a host-only, non-persistent prefix cache and up to 131,072 tokens measured on retained artifacts, subject to actual free memory. Native Gemma
tokenizer/template, rings and attention are not a Qwen model cast. The head preserves BF16 rounding:
select `--logits-dtype bf16`; unrounded FP32 head sums are not implemented.
The 31B profile defaults, including the current MTP draft depth, are kept in the
[selection guide](docs/gemma4-selection-guide.md); numbers in this section are historical measurements at
the settings they name.

Gemma4 supports an Engine-level multiplicative repetition penalty, disabled by default (`1`):
CLI/serve `--repetition-penalty`, or Chat `repetition_penalty` (alias `repeat_penalty`; conflicting
values are refused). Its finite `[0.01,100]` bound is independent of additive `[-5,5]` penalties;
other model families reject nonneutral values. It covers the full rendered prompt plus committed
generated history, with no sliding eviction. Once per distinct seen token, positive raw logits are
divided by `r`, nonpositive ones multiplied by `r`, before additive penalties, candidate filters and
temperature. Presence/frequency penalties remain generated-only. Output constraints neutralize
preset penalties (`1/0/0` for repetition/presence/frequency); explicit overrides still apply.
MTP uses the penalized target verified distribution. See [sampling options](docs/cli.md#common-options)
and [Chat sampler ranges](docs/serving.md#sampler-ranges).

**Build a file and a launcher** (conversion, GPTQ and the launcher all live in this checkout; GPTQ runs in its own
pinned environment, see [`tools/gptq/README.md`](tools/gptq/README.md)):

```bat
python -m tools.convert.gemma4_build --preset best-small --model <BF16 Gemma-4-31B dir> --assistant <gemma-4-31B-it-assistant dir> --out-dir <dir>
python -m tools.convert.gemma4_build --preset iq3-xs --model <BF16 Gemma-4-31B dir> --assistant <assistant dir> --llama-cpp <llama binary dir> --llama-cpp-source <llama source dir> --out-dir <camp>/iq3-xs
python -m tools.convert.gemma4_build serve-check --launcher <dir>\serve-<name>.cmd
```

`best-small` uses GPTQ group 256; `best-medium` uses GPTQ group 32.

The explicit higher-quality `q5-g64` preset builds native GPTQ5 group64 with own-model Hessians,
FP8 vocabulary and the BF16-source assistant in one A16Only artifact. Select prefill compute separately:
`--gemma4-q5-prefill a16|fp8|int8-g32|int8-g64`. Q5 builds and existing native-Q5 launcher generation
select `q5-quality` when `--profile` is omitted: **INT8 g64 prefill, BF16 sliding ring pinned regardless of global
KV (fidelity-first), auto context, chunk2048 and top-k64**. The pin costs capacity: historical
diode/prefix-enabled Q5 MTP d1 starts on a 32 GB card did not reach 131k with either ring; those
auto starts resolved 98,688 tokens with the BF16 ring against 101,632-104,128 with the FP8 ring.

Explicit compute/ring/option choices win; explicit `--profile default` and other tiers retain the
general settings (`a16`, 131k, auto chunk). FP8 QK remains the roleplay/prose default, not a
maximum-fidelity promise: coding/tool or fidelity-first launchers should explicitly use
`--gemma4-qk bf16` (plus `--gemma4-q5-prefill a16` for A16 projections; the BF16 ring is already `q5-quality`'s pinned default).
See [Q5 creation and the lower-VRAM ladder](docs/weight-conversion.md#native-gptq5-group64-explicit-a16a8-permissions)
for commands, costs and bounded evidence. Diode short KL is 0.0331 A16 / 0.0336 g64 versus 0.0941
best-medium; neither that nor the plain incremental sample qualifies long-context INT8 quality.

`q4q5-mixed-a` is a supported option, not the default (`best-medium` stays the general default): best-medium with Q5
attention-output and `down` projections in every layer (+0.94 GB, two GPTQ passes on your own model, decode about -11 %).
On fresh held-out roleplay text (36 forum threads, context-512 block KL against each model's own Q8_0, diode build on the
default route) its KL is 0.74x that of best-medium (interval 0.72-0.76, lower in 36 of 36 threads). Long-context and
incremental-decode KL are not measured for it. It keeps the `default` profile at build time; add
`--gemma4-q5-prefill int8-g64` for the measured Q5 prefill route. See
[Builder preset `q4q5-mixed-a`](docs/weight-conversion.md#builder-preset-q4q5-mixed-a-supported-option-not-the-default).

`q4q5-cm2` is an **opt-in** recipe (operator decision 2026-11-30), never a default: mixed-A plus Q5 `qkv` and `gate_up` in layers
20-39 (19.95 GB, two GPTQ passes). On the diode finetune its KL is 0.79-0.83x mixed-A and 0.57-0.59x best-medium. Its launcher
profiles are `cm2-32gb` (BF16 sliding ring pinned, ordinary global K/V, 131,072 tokens measured at 32 GB) and `cm2-24gb` (FP8 ring, chunk 512, headroom
64 MiB, key-only global KV on: 56.3k-78.0k tokens, 65,536 with MTP d1 at ≤ 1.9 GiB; `--no-gemma4-key-only-kv` restores the ordinary 30.7k-42.5k). 16 GB cannot hold its weights. See
[Builder preset `q4q5-cm2`](docs/weight-conversion.md#builder-preset-q4q5-cm2-opt-in-not-the-default-and-its-launcher-profiles).

Four **research-only** presets reproduce the measured campaign recipes from any BF16 fine-tune, labeled as such and
never defaults: `q4q5-mixed-b` (Q5 `gate_up` all layers + `down` 20-59, fresh roleplay KL 0.62x best-medium), and the
16 GB IQ3 recipes `forum-iq3-16gb` (F2; FP8 assistant default, `--assistant-encoding q4-g32`/`q4-g256` options),
`forum-iq3-16gb-compact` (IQ2_S in the dense feed-forward layers, q4-g256 assistant by default, optional Q8 vision tower;
simulated on a 16 GB budget only, quality cost unmeasured; see the [small-card guide](docs/gemma4-on-16gb-or-24gb.md)) and
`forum-iq3-16gb-quality` (F1; assistant embedded, launcher without MTP plus an explicit override launcher). The forum
presets require your own importance matrix from the pinned forum roleplay corpus (`--rp-raw`/`--rp-against`) and store
the tied `q4_g32` vocabulary. See
[Research-only presets](docs/weight-conversion.md#research-only-presets-q4q5-mixed-b-forum-iq3-16gb-forum-iq3-16gb-quality)
and the [selection guide](docs/gemma4-selection-guide.md), which also resolves the quality/balanced/context bundle
recommendations per card class (labels, not CLI profiles). The 26B-A4B builder, its four `dc26b-*` launcher
profiles and the measured fit tiers are in the [beginner guide](docs/gemma4-guide.md) and the
[selection guide](docs/gemma4-selection-guide.md). The `iq3-xxs-feedback` research preset and its
requirements are in [Research-only preset `iq3-xxs-feedback`](docs/weight-conversion.md#research-only-preset-iq3-xxs-feedback-campaign-x5-stage-1);
its historical campaign measurements qualify no new build.

The smaller `iq3-xs` and `iq3-xxs` presets take `--llama-cpp <binary dir> --llama-cpp-source <source dir>`, collect the BF16 model's own
importance matrix through a Q8_0 copy and import the resulting IQ3 blocks. No GPTQ environment is needed.
Follow [HF BF16 → IQ3 creation](docs/weight-conversion.md#create-the-smaller-iq3-files-from-hf-bf16) for both
commands, prerequisites, corpus/resume policy, disk/time costs, MTP and exact-A16 options.
The [canonical four-tier comparison](docs/maintainer/gemma4-benchmarks.md#four-tier-comparison) states
measured sizes, matched quality/serving protocols and limitations. The converter embeds the fixed Gemma
chat template (`tools/chat_templates/gemma4_fixed.jinja`); `--chat-template FILE` replaces it at serve time.
Measure a Gemma quantization on unseen roleplay-forum prose with the reproducible
[held-out roleplay corpus](docs/roleplay-heldout.md) (rebuilt from a pinned public dataset; no text is committed).

**Images are opt-in** on both sizes: an artifact whose build embedded the vision tower (or a graft of one)
plus `--vision` at start reads image parts with `--vision-max-soft-tokens 70-1120` (280 default) and the
tower resident or streamed by `--vision-offload` ([image input](docs/gemma4-vision.md)).

The builder writes the launcher beside the artifact (`serve-<name>.cmd`); it binds **0.0.0.0:8001**
by default, so pass `--host 127.0.0.1` (and `--port`, `--alias`) when generating it for loopback-only use.

**Serve it.** Q4/IQ3 (or explicit `--profile default`) generated launchers use the profile below (`0.0.0.0:8001`, alias `131k`, any model name accepted); Q5 uses the defaults above with alias `gemma4-q5`:
`--max-context 131072 --kv-dtype fp8 --gemma4-qk fp8 --prefill-chunk auto --logits-dtype bf16 --max-concurrency 1
`--spec mtp --draft-tokens 3 --spec-min-p 0.9 --device-snapshot-slots 0 --host-context-mib 8192` (31B: adaptive MTP, up to 3
drafts, floor 0.9; the resident 26B profiles `dc26b-general`, `dc26b-rp-quality` and `dc26b-24gb` name no depth and the
engine drafts adaptively, up to 6, floor 0.9; `dc26b-16gb` keeps `--draft-tokens 2` because expert frames were never
qualified with adaptive drafting; explicit `--draft-tokens`/`--spec-min-p` win). Fixed d2 was the earlier default
(operator 2026-12-11; ledger DC30 measured it >= d1 on resident 32 GB, 16 GB-emulated frames and 262k with identical ids and no fit
change); the published speed and fit numbers were measured at fixed depths, before the adaptive defaults. Measured on the PR build
(RTX 5090, three seeds, sampled decoding): adaptive was clearly faster than fixed d2 only for the 26B at a 32k prompt (about +11 %) and the same
within noise elsewhere, and the 26B passed the full sampled-distribution law test ([table](docs/performance/gemma4.md#adaptive-mtp-versus-fixed-d2-pr-build-32-gb-card)). This is a descriptive RP/prose
throughput choice, not plain-decode text/distribution equivalence. Bound beyond loopback with no API key,
so on Windows the serving executable needs an inbound firewall rule for its path.

**Continuing turns** resume where the new prompt leaves the previous request: on the state the lane still holds,
copying nothing, else on a snapshot from the RAM cache. A 20-300-token tail at 124K context reaches its first token in
about 0.1-0.3 s. `--no-fast-path free-cache-resume` resumes only at whole prefill chunks instead: bit-identical to a
cold prefill, but each turn recomputes up to one chunk (2,048 tokens).

A frontend that adds system prompts after the last message or a few messages back (post-history instructions, an
author's note or lore entries at a depth) re-renders them for every request, so the next prompt diverges at the earliest
of them. The server snapshots exactly there and recomputes from it: nothing after the history if the prompts trail it
(hundreds of tokens, about 0.4-0.6 s at 100K context), but the history behind the earliest one if an entry is injected
at depth, which no cache avoids. A macro that changes the text in front of the history (a `{{roll}}` or `{{random}}` in the
system block) makes every turn a full prefill.

**Thinking is on by default**, as for every infernix chat template that has a reasoning channel: replies carry
`reasoning_content` beside `content`, and a request that sets a small `max_tokens` can spend all of it thinking. Send
`enable_thinking: false` (or `reasoning_effort: none`) per request, or start the server with `--no-thinking`, for direct
answers. A thinking budget ends a long thought: when the model's thinking reaches the budget (by default early enough
to leave the answer a quarter of `max_tokens`, from 1,024 tokens up; or `--default-thinking-budget`, or the request's
own), the server commits a short notice and `<channel|>` to the sequence and the model answers from the thinking it has.
`--thinking-budget-message` replaces the notice, and `--reasoning-loop conclude` closes a thought that keeps repeating
itself the same way ([serving](docs/serving.md)).

```bat
set INFERNIX_TMP_Q4_EXACT=1
infernix.exe model.ninfer --max-context 2048 --prefill-chunk 128 --kv-dtype bf16 --logits-dtype bf16 --spec off --prompt "Hello" --max-new 64 --greedy
```

The one-shot CLI above disables prefix reuse and is the historical scoring configuration; `INFERNIX_TMP_Q4_EXACT=1`
selects the exact W4A8 prefill route for scoring only (decode and serving do not need it). On the 26B-A4B,
the narrow router projection defaults to a parallel fixed-tree FP32 reduction (not bit-identical to the serial
order, measurably faster: see the [model reference](docs/maintainer/gemma4-model.md#narrow-router-fixed-tree-projection-default-since-2026-12-15));
`INFERNIX_TMP_GEMMA4_ROUTER_EXACT=1` restores the exact serial projection order. MTP drafts with Google's
assistant when the artifact carries it: `--spec mtp --draft-tokens N` (`1..7`, `auto` = 6; bare `--spec mtp` is adaptive
6 / 0.9 on a resident CUDA-graph 26B, fixed two on a 26B with expert frames, cold lists or `--no-cuda-graph` (static `--gemma4-host-experts` refuses MTP, so run it with speculation off), fixed one on the 31B; generated
31B profiles default to adaptive 3 / 0.9 and the resident 26B profiles to adaptive 6 / 0.9, with `dc26b-16gb` on fixed d2;
GUI automatic depth is one draft on the 31B); the assistant reads the target's KV and keeps none of its own, and constrained rows decode plainly. `--spec auto` decodes
plainly. Native full-vocabulary KL, the HTTP tail, MTP and soak campaigns and the selecting-logit evidence contract are
in [Gemma4 benchmark tools](docs/maintainer/gemma4-benchmarks.md).

Not enabled: other speculation and ngram sessions, prefix-cache persistence and the SSD tier,
concurrency above 1, reproducible/lossless/reference math, and audio; video is refused on every route.
The vision tower is opt-in and only in an artifact that embeds it: `--with-vision` at build time
(or a graft) plus `--vision` at start, with a per-image token budget of 70-1120
([image input](docs/gemma4-vision.md)). Unsupported requests refuse rather than silently selecting
a Qwen implementation.

### Qwen3.8-Flash-Next

| Repository | Converted from | What it is |
|---|---|---|
| **[Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix)** (**recommended**) | [nvidia/Qwen3.8-Flash-Next-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4-QAD) | NVIDIA's quantization-aware distillation with NVFP4 shared experts and MXFP8 GDN, attention and indexer projections. Experts, MXFP8 words and FP8 n-gram table are bit-exact; the hyper-connection mixers, PLE projections and `lm_head` are in 8 bits, as in Dense8. Experts run W4A4 as NVIDIA serves it. Perplexity 3.4385 on the quick corpus (BF16 KV), against 3.5095 for NVIDIA NVFP4 Dense8 on the same build and 3.5066 for FP4-Local at the same 4-bit expert arithmetic; decode 2-7 % faster than the bit-exact QAD conversion. Against NVIDIA NVFP4 Dense8 on one build (benchmark text, three interleaved runs): DFlash2 decode 3.1 % slower (272 against 281 tok/s), MTP decode 3.5 % faster, prefill level. Its repository has no n-gram volume: use the FP8 one. Needs `main` at `eac2b3d8` or later (a release after `windows-2026.11.07`). |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix) | [nvidia/Qwen3.8-Flash-Next-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4-QAD) | The same checkpoint with every weight exactly as NVIDIA stores it. Perplexity 3.4422, or 3.4138 with `--a16-activations` (16-bit expert activations). |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix) | [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | NVIDIA's NVFP4 experts and FP8 n-gram table bit-exact, dense projections in 8 bits: about 22 % faster than the bit-exact conversion at the same quality (perplexity 4.654 against 4.666); the one [benchmarked](#qwen38-flash-next-nvfp4-infernix-vs-strata-strata-nvfp4-and-basalt). |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix) | [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | Every weight exactly as NVIDIA stores it. |
| [Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix) | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`IQ3_S`) | Every GGUF tensor bit-exact in exact integer arithmetic, plus MTP and vision. Fastest decode (146 tok/s plain, 260 with MTP, against NVIDIA NVFP4 Dense8's 110 and 143), experts in 46.9 GiB of RAM; slower long prefill (4,324 against 10,933 tok/s at 131K). |
| [Qwen3.8-Flash-Next-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix) | [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) | Qwen's FP8 checkpoint bit-exact with its BF16 n-gram table: the most accurate and the slowest (about 44 tok/s plain; its 112.6 GiB of experts need the SSD tier on 96 GB). |
| [Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix) | [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | NVIDIA's quantization-aware-distilled FP4 checkpoint bit-exact (NVFP4 experts, MXFP8 dense, its own NVFP4 n-gram volume), 16-bit expert activations as NVIDIA serves it (`--expert-a4-activations`: 4-bit, changes the output). Perplexity 3.4865 against FP8's 3.4854 (quick corpus). |
| [Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix) | [orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4) | Abliterated (refusals removed; see its card): weight-only NVFP4 experts and FP8 projections bit-exact, other dense classes 8-bit as Dense8. Perplexity 4.772. |
| [Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix) | [edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local](https://huggingface.co/edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local) | NVIDIA FP4-Local with Huihui's abliteration (refusals removed; see its card) transferred into 96 of its MXFP8 projections, converted bit-exactly as FP4-Local and run with FP4-Local's n-gram volume. Perplexity 3.4939 against FP4-Local's 3.4865 (quick corpus). |
| [Swift-1.5-Qwen3.8-Flash-Next-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Swift-1.5-Qwen3.8-Flash-Next-NVFP4-Dense8-Infernix) | [ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4) | UkisAI's fine-tune that thinks in fewer tokens, converted like Dense8. Smoke-tested; quality and speed not measured. |

Every conversion can draft with **[Qwen3.8-Flash-Next-DFlash2-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix)**
(**recommended**, 776 MB), Inco AI's [DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)
in 8 bits (`--spec dflash2 --draft-model FILE --draft-tokens auto`), 8-11 % faster than MTP
([benchmarks](#qwen38-flash-next-dflash2-against-mtp)). On the 1M-token perplexity corpus (4,096
context, INT8 KV) FP8 scores 3.487, NVIDIA NVFP4 Dense8 3.508 and IQ3_S 3.522.

Every conversion also needs a PLE n-gram volume (`--ngram-volume`) on an NVMe drive. Any of the
five runs any conversion; **the FP8 volume is recommended**, except for the two FP4-Local
conversions (NVIDIA's and Huihui's), which store NVIDIA FP4-Local's NVFP4 table and recommend its
volume:

| Volume | Format | Bytes | Repository |
|---|---|---:|---|
| [`Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix/blob/main/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram) (**recommended**) | FP8, one scale (NVIDIA's) | 52,429,058,048 | [NVIDIA-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix), copy in [Dense8](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix) |
| [`Qwen3.8-Flash-Next-BF16.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix/blob/main/Qwen3.8-Flash-Next-BF16.ngram) | BF16 (Qwen's) | 109,227,196,416 | [FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix) |
| [`Qwen3.8-Flash-Next-BF16-P12.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix/blob/main/Qwen3.8-Flash-Next-BF16-P12.ngram) | BF16 P12: the BF16 values bit for bit in 12.8 bits each | 81,920,397,312 | [FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix) |
| [`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix/blob/main/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.ngram) | IQ4_NL, 4.5 bits (the GGUF's) | 29,127,258,112 | [GSQ-RCO-IQ3_S-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix) |
| [`Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix/blob/main/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram) (**recommended for the FP4-Local conversions**) | NVFP4, 4.5 bits (NVIDIA FP4-Local's) | 29,127,258,112 | [NVIDIA-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix) |

The NVFP4 and NVFP4-QAD conversions were measured with the FP8 table, IQ3_S with its IQ4_NL table,
FP8 with BF16, both FP4-Local conversions with FP4-Local's NVFP4 table; the uncensored, Huihui,
Swift and NVFP4-QAD repositories carry none
([n-gram table formats](docs/qwen3_8-flash-next.md#n-gram-table-formats)). IQ3_S and FP8 need
Infernix `windows-2026.10.18` or later, the uncensored conversion `windows-2026.10.09.2`, the
NVFP4-QAD conversions `main` at `eac2b3d8` or later (a release after `windows-2026.11.07`), the DFlash2
drafter a build whose `--help` lists `--draft-model`, the BF16 P12 volume `main` at `fed37c0e` or later
(a release after `windows-2026.11.20`); older builds accept only an artifact's own n-gram table or BF16.
The BF16 P12 volume gives the same output as the BF16 one in three quarters of the space; it reads as
many blocks per token ([BF16 P12](docs/qwen3_8-flash-next.md#bf16-p12-n-gram-table)).

### Qwen3.8-27B

| Repository | Converted from | What it is |
|---|---|---|
| **[Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact)** (**recommended**) | [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) | NVIDIA's quantization-aware-distilled NVFP4 checkpoint, bit-exact (Infernix only), with MTP, the DFlash2 drafter and a proposal head; it runs at NVIDIA's served precision (4-bit and static 8-bit prompts, 16-bit decode). Against the NVIDIA NVFP4 conversion below: perplexity 4.3373 against 4.3472, plain decode 1.12x, DFlash2 1.04x (RTX 5090, INT8 KV). |
| [Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3) | [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) | The same checkpoint in NInfer's form (NInfer and Infernix), a Q8 head and FP8 embedding; same drafters and head. |
| [Qwen3.8-27B-NVIDIA-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-NInferV3) | [nvidia/Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) | NVIDIA's NVFP4 checkpoint with a DFlash2 drafter and a proposal head for `--lm-head-draft`. |
| [Qwen3.8-27B-Quasar-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-Quasar-NVFP4-NInferV3) | [QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4) | The QAT-trained NVFP4 model, same drafter and head. |
| [Qwen3.8-27B-Uncensored-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-Uncensored-NVFP4-NInferV3) | [orcarouter/Qwen3.8-27B-Uncensored-NVFP4](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-NVFP4) | Abliterated (safety alignment largely removed; see its card), same drafter and head. |
| [Swift-Qwen3.8-27B-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Swift-Qwen3.8-27B-NVFP4-NInferV3) | [ukisai/Swift-Qwen3.8-27B-NVFP4](https://huggingface.co/ukisai/Swift-Qwen3.8-27B-NVFP4) | UkisAI's token-efficient fine-tune, converted like the NVIDIA artifact. Smoke-tested; quality and speed not measured. |
| [neroued/Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | NInfer's official NVFP4 artifact, the one [benchmarked](#qwen38-27b-infernix-vs-ninfer). |
| [neroued/Qwen3.8-27B-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | NInfer's official `groupwise-int` artifact. |

### Qwen3.6

| Repository | Converted from | What it is |
|---|---|---|
| [neroued/Qwen3.6-27B-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | NInfer's official `groupwise-int` artifact. |
| [neroued/Qwen3.6-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | NInfer's official NVFP4 artifact. |
| [neroued/Qwen3.6-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | NInfer's official `groupwise-int` MoE artifact, with a DFlash drafter. |

The `neroued` artifacts are NInfer's (loaded unchanged); their model cards are versioned in
[`model-cards/`](model-cards/) with the others.

### Qwen3.5-122B-A10B

A 122B mixture-of-experts model on one 32 GB GPU: the routed experts (60.75 GiB) live in host RAM
behind a VRAM expert cache, as for Flash-Next ([guide](docs/qwen3_5-122b.md)).

| Repository | Converted from | What it is |
|---|---|---|
| **[Ornith-1.5-122B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Ornith-1.5-122B-NVFP4-Infernix)** | [ornith-ai/Ornith-1.5-122B-NVFP4](https://huggingface.co/ornith-ai/Ornith-1.5-122B-NVFP4) | Every computed weight as the checkpoint stores it (NVFP4 experts, FP8 projections), plus the MTP drafter, the [DFlash2 drafter](https://huggingface.co/incoai/Ornith-1.5-122B-DFlash2) re-quantized, vision, a Q4 proposal head and the card's sampling defaults. About 64-97 tok/s plain decode depending on the text, 6,500 tok/s prefill at 32K; `--spec mtp --draft-tokens auto` (2 gated drafts) decodes 14 % faster at one request, and the decode split of 2026-10-30 adds 8-9 % to that on real code (3 % plain) ([performance](docs/qwen3_5-122b.md#performance-rtx-5090-one-request-bf16-kv-default-route)). |
| **[Ornith-1.5-122B-UNCENSORED-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Ornith-1.5-122B-UNCENSORED-NVFP4-Infernix)** | [dealignai/Ornith-1.5-122B-UNCENSORED-NVFP4](https://huggingface.co/dealignai/Ornith-1.5-122B-UNCENSORED-NVFP4) | The refusal-removed export, every computed weight as it stores it (NVFP4 experts; per-row FP8 projections, shared experts and head), with the same drafters, vision, proposal head and its card's sampling defaults (temperature 0.6, presence penalty 0). Same prefill and decode as the original at the same settings ([guide](docs/qwen3_5-122b.md#ornith-15-122b-uncensored-nvfp4)). |

### Inkling 2 Mini

Thinking Machines' looped model, resident in VRAM ([guide](docs/inkling2-mini.md)).

| Repository | Converted from | What it is |
|---|---|---|
| **[Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix)** | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | The checkpoint's NVFP4 and MXFP8 experts and BF16 weights bit-exact, with its DSpark drafter, vision tower and a token ranking for `--lm-head-draft`; one file of about 20.3 GB. Plain decode at 212 tok/s on an RTX 5090 (default route, one request); DSpark speeds depend on the text and are in the guide. Needs `main` at `a487ad24f` or later. Apache 2.0. |

## Documentation

[Launcher](docs/launcher.md), [CLI](docs/cli.md), [serving](docs/serving.md),
[Qwen4-35B-A3B](docs/qwen4-35b-a3b.md), [Qwen3.8-Flash-Next](docs/qwen3_8-flash-next.md),
[Qwen3.5-122B-A10B](docs/qwen3_5-122b.md),
[Inkling 2 Mini](docs/inkling2-mini.md), [Gemma 4](#gemma-4-31b-dense-and-26b-a4b-moe),
[LoRA adapters](docs/lora.md), [loop adapters](docs/looped-qwen.md), [ablation sidecars](docs/ablate.md),
[performance](docs/performance.md), [quality](docs/quality.md) and the [documentation map](docs/README.md).

## Support

Infernix is developed with Claude Code. To help pay for that subscription, you can
[sponsor me on GitHub](https://github.com/sponsors/Wallawalla47).

## Thanks and contributing

Infernix exists because of **[Neroued](https://github.com/Neroued)**, who created NInfer and built the engine,
artifact format and kernels this project grew from: thank you, and please support NInfer's creator
[on Ko-fi](https://ko-fi.com/neroued). Thank you also to **[Niko1221](https://github.com/Niko1221)**, whose
[Strata](https://github.com/Niko1221/Strata) set the bar for Qwen3.8-Flash-Next on one GPU and guided this
implementation, and to Strata's community, whose ideas (wangmeng's reasoning-loop recovery and eddoursul's
host-thread placement among them) shaped several features here.

And to everyone whose issues, pull requests, forks and research Infernix has drawn on:
[Michael Dementii](https://github.com/MichaelDementii),
[Minnnn](https://github.com/Minnnn),
[DuncanBetts](https://github.com/DuncanBetts),
[Valerio Dolci](https://github.com/ValerioDolci),
[Thireus](https://github.com/Thireus),
[remesis](https://github.com/remesis),
[Valeriy Selitskiy (iamwavecut)](https://github.com/iamwavecut),
[Hector Ramon Jimenez (hecrj)](https://github.com/hecrj),
[giveen](https://github.com/giveen),
[bingchengcc](https://github.com/bingchengcc),
[pkochubey](https://github.com/pkochubey),
[paq85](https://github.com/paq85),
[Macasacker](https://github.com/Macasacker),
[Sha1rholder](https://github.com/Sha1rholder),
[adubkov](https://github.com/adubkov),
[Gideon Zenz (gzenz)](https://github.com/gzenz),
[cometkim (Hyeseong Kim)](https://github.com/cometkim),
[Woesch-Nich](https://github.com/Woesch-Nich),
[Hundsbuah](https://github.com/Hundsbuah),
[lonelystarCX](https://github.com/lonelystarCX),
[gpillon](https://github.com/gpillon) (ignis),
[CaptainArni](https://github.com/CaptainArni),
[David Oelfke](https://github.com/Doelfke),
Fedor Suchkov, Yunado,
[IST-DASLab](https://github.com/IST-DASLab) (llmq), the authors of HyperQuant and Four Over Six,
the Qwen team for the models, and NVIDIA for the NVFP4 checkpoints.

Issues and pull requests of any kind are welcome: bug reports, questions, measurements on other GPUs and
machines (PCIe x16 especially), fixes, features and documentation.
