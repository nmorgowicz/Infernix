# Engine comparisons on one RTX 5090

[Performance index](../performance.md) · [Quality](../quality.md) · [README summary](../../README.md#benchmarks)

Qwen and Inkling comparisons against Strata, Basalt, llama.cpp, NInfer and Ignis share the older PC
and methods below. [Gemma 4 31B](#gemma-4-31b-infernix-and-basalt) is a separate campaign on a different
64 GiB machine, with its own artifacts, receipts and methods. The README shows excerpts.

## Summary — Qwen and Inkling only

For the Qwen/Inkling sections only: one RTX 5090 on PCIe Gen5 x8, 2026-11-27/28 (Inkling 2 Mini 2026-11-29/30). Every engine ran its latest release, natively on Windows,
with its own recommended settings and drafter and the same 84 GiB RAM budget; in the agentic replay every
engine also had the same system RAM for itself and its prompt cache. **Context**: one request, ~8K to
~250K tokens. **Replay**: an agentic coding workload, two requests at a time.

**Speed without precision shortcuts.** Infernix keeps every activation at the precision the checkpoint
specifies for the Qwen/Inkling families summarized here (16 bits where the others round to 8), runs every routed
expert and computes every logit of the output head. This is a scope statement about those comparisons, not a
global "16-bit everywhere" policy: other families have approved sub-16-bit routes, and Gemma 4's stored
Q4/GGUF `AllowA8` Uses are one (see [Activation precision](#activation-precision)). On NVIDIA's NVFP4 weights it reaches the first token 1.2-1.5× sooner than Strata and Basalt and
finishes the agentic workload 22 % sooner than Basalt and 57 % sooner than Strata, though Basalt decodes 16 %
faster on short contexts. On the IQ3_S GGUF Basalt, which computes with fewer bits there (8-bit activations,
an 8-bit copy of the hyper-connection matrices, logits from a 2-bit copy of the head), decodes 1.2-1.6× as
fast, and Infernix takes 10 % longer over the replay on average while reaching its first tokens 43 % sooner.
llama.cpp, on the same GGUF with its experts in RAM, takes 4.1-4.5 times as long as either. On the 27B
Infernix finishes the agentic workload in half the time NInfer takes on the same artifact, and level with
Ignis on its own conversion, whose shipped defaults compute the KV cache and prompt attention with fewer
bits. On Inkling 2 Mini Infernix finishes the replay level with Basalt and NInfer (within the seeds' spread),
though NInfer reads uncached prompts 1.5× as fast and Basalt decodes 15 % faster. Measured quality on IQ3_S,
FP4-Local, the 27B and Inkling 2 Mini, against the exact model: [Quality](../quality.md) (NVIDIA's NVFP4 weights
not yet).

| Infernix vs | First token | Decode | Replay: mean first token | Replay: wall time |
|---|---|---|---|---|
| **Qwen3.8-Flash-Next, NVIDIA's NVFP4 weights** | | | | |
| [Strata](https://github.com/Niko1221/Strata) v0.2.22 | 1.3-1.5× sooner | +4-11 % | 2.6 s vs 12.6 s | 5.0 vs 11.6 min |
| [Basalt](https://github.com/jesdga95/basalt) v0.5.7 | 1.2-1.4× sooner¹ | Basalt 16 % faster at 8K, level from 128K | 2.6 s vs 5.7 s | 5.0 vs 6.4 min |
| **Qwen3.8-Flash-Next, ISTA-DASLab's IQ3_S GGUF** | | | | |
| Strata v0.2.22 | 1.3× sooner at 8K, Strata 4-6 % sooner from 128K | −4 to +1 % | 2.4 s vs 10.1 s | 4.8 vs 9.1 min |
| Basalt v0.5.7 | level at 8K, Basalt 1.25-1.3× sooner from 128K² | Basalt 1.2-1.6× faster² | 2.4 s vs 4.2 s | Basalt sooner: 4.4 vs 4.8 min² |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b12810 | 5.5-6× sooner | 4.6-7× faster | 2.4 s vs 13.3 s | 4.8 vs 19.9 min |
| **Qwen3.8-27B** | | | | |
| [NInfer](https://github.com/Neroued/ninfer) `40dec5ff3` (the same NVFP4 artifact) | 13 % sooner at 8K, 1.8-2.5× from 128K | +14-48 % (own drafters), +1-2 % without | 1.7 s vs 4.6 s | 11.3 vs 22.5 min |
| [Ignis](https://github.com/gpillon/ignis) v0.11.1 (its own NVFP4 conversion)³ | Ignis 8 % sooner at 8K, 1.3× from 128K | −3 % at 8K, +2-10 % from 128K | 1.7 s vs 2.4 s | level: 11.3 vs 11.4 min |
| **Inkling 2 Mini** (replay, 2026-11-29; prefill and quality [by path](#speed-and-quality-by-path))⁴ | | | | |
| NInfer `22c225b60` (its own artifact) | | +13 % (one request), −4 % batched | NInfer sooner: 0.8 s vs 0.7 s | 5.5 vs 6.0 min |
| Basalt v0.6.0 (its own pack) | | Basalt 15 % faster | 0.8 s vs 1.3 s | level: 5.5 vs 5.6 min |
| llama.cpp b12844 (ggml-org's NVFP4 GGUF) | | 2.5× faster | 0.8 s vs 5.6 s | 5.5 vs 17.0 min |

1. Basalt reads its n-gram table from the SSD here (`ple-io direct`): in RAM it does not fit beside its
   experts. With its experts at 8 bits as Strata and Basalt run them in decode (`--a8-activations`),
   Infernix runs as many or more decode rounds a second as Basalt, but reads long prompts 33-34 % slower
   than at its default: 5.5 min in the replay.
2. All four hold the GGUF's weights as published, but Strata, Basalt and llama.cpp compute their matrix
   multiplies with **8-bit activations**, and Basalt also reads the BF16 hyper-connection matrices from an
   **8-bit copy** and takes its logits from a **2-bit copy** of the output head (the best 64 rescored
   exactly); Infernix keeps 16-bit activations, the BF16 matrices and the GGUF's head. At 8 bits
   (`--a8-activations`) Infernix reads prompts within 7 % of Basalt and finishes the replay in 4.1 min;
   Basalt still decodes 1.2-1.5× as fast.
3. Ignis reads only NInfer's older container format, so it ran its own conversion, at its shipped
   defaults: an `hq-e8-2b` KV cache, FP8 weights outside the NVFP4 layers and FP8 attention in prompts,
   where Infernix and NInfer keep INT8 KV and 16-bit attention. Its quality was not measured.
4. Each engine its own file of the release: NInfer's adds static W4A4 multipliers and runs FP8 KV (its Inkling
   attention has no INT8 profile) with no prompt cache in RAM; Basalt and llama.cpp hold the dense projections in
   Q8_0 where the release keeps them at 16 bits ([below](#inkling-2-mini-infernix-vs-ninfer-basalt-and-llamacpp)).

## Activation precision

Scope: this table describes the Qwen/Inkling routes below, not the separate Gemma campaign or a universal Infernix precision policy.
"16-bit everywhere" in a row means that listed artifact on that route, not every family; other artifacts
have approved approximate routes. In particular, Gemma 4's native Q4 (`AllowA8`) and imported-GGUF
(`AllowA8`) Uses are an approved 8-bit activation route and are not an overridden or accidental precision
reduction, so the Gemma route is not this document's "16-bit everywhere" claim. Do not transplant the
Flash-Next/Qwen rows to Gemma.

For the Qwen/Inkling routes in this table, Infernix computes at the checkpoint's specified activation
precision; options change it:

| Weights | Default | Options |
|---|---|---|
| NVIDIA NVFP4 Flash-Next (Dense8 and the bit-exact conversion) | Routed experts **4-bit** (W4A4 with NVIDIA's calibrated scales), because NVIDIA's checkpoint specifies it; everything else 16-bit | `--a8-activations`: experts 8-bit. `--a16-activations`: experts 16-bit on the stored 4-bit weights |
| NVIDIA FP4-Local Flash-Next (and Huihui's abliterated FP4-Local) | 16-bit, as NVIDIA serves it | `--expert-a4-activations`: experts 4-bit. `--a8-activations`: experts 8-bit |
| NVIDIA NVFP4-QAD Flash-Next (Dense8 and the bit-exact conversion) | Routed and shared experts **4-bit** (W4A4 with NVIDIA's scales), as NVIDIA serves it; MXFP8 projections and everything else 16-bit | `--a16-activations`: experts 16-bit (perplexity 3.4138 against 3.4422, decode within 1 %). `--a8-activations`: experts 8-bit (3.4139 on the default route, with `expert-a4-residual`) |
| Uncensored NVFP4 Flash-Next | 16-bit (weight-only NVFP4 experts) | `--a8-activations`: experts 8-bit |
| IQ3_S GGUF Flash-Next | 16-bit everywhere | `--a8-activations`: dense projections and experts 8-bit, as Strata and Basalt |
| Qwen3.8-27B NVFP4 | Prompts **4-bit** at the NVFP4 layers and **8-bit** at the FP8 ones, as the artifact specifies (NInfer the same); decode and verification 16-bit (wide rounds of several requests: the MLP two-term 4-bit residual, fast path batched-a4-residual-decode). NVIDIA's NVFP4-QAD bit-exact conversion: the same, with NVIDIA's calibrated input scales (W4A4 and static W8A8, as NVIDIA serves it) | `--a16-activations`: 16-bit everywhere. `--a8-activations`: every NVFP4 and FP8 projection 8-bit at every width, for precision comparisons. On the NVFP4-QAD conversion (RTX 5090, INT8 KV): prompts 3.9x slower than the default and 1.3x faster than `--a16-activations` (pp16384 15.5K / 3.96K / 3.0K tok/s, each with its fast paths), plain decode 5 % slower (85.7 against 90.2 tok/s) |
| Inkling 2 Mini | Routed experts **4-bit** at the NVFP4 layers (the checkpoint's four-over-six rule) and **8-bit** at the MXFP8 layers, as the model was trained; everything else 16-bit | `--a16-activations`: experts 16-bit. `--a8-activations` (approximate, implies `--q8-weights`): the NVFP4 experts, attention projections and head 8-bit; the MXFP8 experts keep their 8-bit arithmetic, the message gates and router 16-bit |

On NVIDIA's NVFP4 weights Strata and Basalt run the experts at 8 bits in decode, and Basalt every other
quantized projection too ([what each engine computes](#qwen38-flash-next-nvfp4-infernix-vs-strata-and-basalt)).
The options on Dense8 (RTX 5090, one request; 2026-11-27):

| Experts' activations | First token at ~8K / ~128K / ~250K | Decode rounds a second | Agentic replay |
|---|---|---|---|
| 4-bit (default) | 1.9 / 12.2 / 24.5 s | 81 / 75 / 57 | 5.0 min |
| 8-bit, `--a8-activations` | 5 % sooner / 34 % / 33 % later | 1-9 % more | decode level, uncached prompts 18 % slower: 5.5 min |
| 16-bit, `--a16-activations` | level / 41 % / 40 % later | level to 8 % more | not run |

Only the 4-bit route reads prompts on the RTX 5090's FP4 tensor cores, which makes it the fastest
for agents. Both options change the output; their quality is not measured yet.

## Test system — Qwen and Inkling

The Qwen/Inkling comparisons use RTX 5090 (32 GB) on **PCIe Gen5 x8**, Core i9-13900K, 96 GB DDR5,
Windows 11; Gen5 x16 reads Flash-Next's prompts up to twice as fast
([measured](#pcie-gen5-x8-against-x16)). TTFT: time to the first token; bold: best in its row.
These hardware, release, RAM-budget, cache and precision statements do not apply to Gemma.
Methods and every engine's settings are at the end of each section and
[below](#how-the-benchmarks-were-run).

## Qwen3.8-Flash-Next NVFP4: Infernix vs Strata and Basalt

Infernix runs the [Dense8 conversion](../../README.md#models) of NVIDIA's checkpoint with Inco AI's DFlash2 drafter;
Strata and Basalt run NVIDIA's checkpoint as their own packs (Basalt's DQ8 pack: dense layers 8-bit,
as in Dense8) with the model's MTP drafter.

**Context length** (one request):

| Context | TTFT: Infernix | Strata | Basalt | Decode tok/s: Infernix | Strata | Basalt |
|---|---:|---:|---:|---:|---:|---:|
| ~8K | **1.91 s** | 2.89 s | 2.68 s | 184 | 176 | **214** |
| ~128K | **12.21 s** | 15.90 s | 15.40 s | 178 | 161 | **179** |
| ~250K | **24.47 s** | 31.30 s | 29.97 s | **204** | 186 | 202 |

Decode rounds a second (the engine's speed, whatever the drafts let through): Infernix 81 / 75 / 57,
Strata 69 / 65 / 61, Basalt 65 / 75 / 57. At ~250K Strata runs the most rounds; Infernix's higher
tok/s there comes from accepting more tokens a round.

**Agentic replay** (two requests at a time, three seeds, the same system RAM for every engine):

| Metric | Strata | Basalt | Infernix | Infernix 8-bit experts† | Infernix vs Strata | vs Basalt |
|---|---:|---:|---:|---:|---:|---:|
| Mean TTFT | 12.6 s (12.1-13.5) | 5.7 s (5.4-5.9) | **2.6 s** (2.3-2.8) | 3.1 s (3.0-3.2) | −80 % | −54 % |
| Median TTFT | 8.58 s | 3.12 s | **1.58 s** | 1.82 s | −81 % | −49 % |
| 90th-percentile TTFT | 27.2 s | 13.4 s | **6.8 s** | 8.3 s | −75 % | −49 % |
| Mean TTFT, new long prompts | 11.9 s | 9.0 s | **6.0 s** | 7.7 s | −48 % | −31 % |
| Prompt tokens from cache | 39.0 % | 83.5 % | **84.6 %** | 84.4 % | +45.6 pt | +1.2 pt |
| Prefill tok/s, no cache hit | 5,274 | 6,330 | **8,085-8,213** | 6,594 | +56 % | +28 % |
| Output tok/s, one request | 117 (113-120) | **187** (175-196) | 175 (167-180) | 178 (177-178) | +50 % | −6 % |
| Output tok/s, batched | 67 | 142 | **169** (168-169) | 168 (160-174) | 2.5× | +19 % |
| Decode rounds/s, one request | 52.3 | **75.6** | 65.6 | 68.8 | +26 % | −13 % |
| Tokens per round | 2.24 | 2.47 | **2.68** | 2.59 | +20 % | +9 % |
| Wall time | 11.6 min (11.0-12.4) | 6.4 min (5.9-7.0) | **5.0 min** (4.6-5.4) | 5.5 min (5.2-5.8) | −57 % | −22 % |

Bold and the comparison columns are the engines' defaults. † `--a8-activations`: the routed experts at
8 bits, as Strata and Basalt run them in decode (every other activation stays 16-bit). Against Basalt
it reaches the first token 46 % sooner on average, decodes 5 % slower at one request and 18 % faster
batched, and finishes 14 % sooner; against Infernix's default its uncached prompts read 18 % slower and
it finishes 10 % later.

- **First tokens**: the prefix cache reuses what the others re-read (whole prompts re-prefilled on
  continuing turns per seed: Strata 14-21 of 41, Basalt 0, Infernix 0). Basalt reads its n-gram table
  from the SSD here (`ple-io direct`: in RAM it does not fit beside its experts).
- **Decode**: Basalt's engine runs 15 % more rounds a second at one request, where Infernix decodes 6 %
  slower; Infernix accepts more drafts a round and leads by 19 % while two requests decode.

**What each engine computes** (from each engine's documentation and source; not switchable unless noted):

| | Infernix (Dense8) | Strata v0.2.22 | Basalt v0.5.7 (DQ8) |
|---|---|---|---|
| Routed experts' activations (4-bit in the checkpoint) | 4-bit with NVIDIA's calibrated scales, as the checkpoint specifies (8 or 16 by option) | 8-bit in decode; 4-bit in prompts (its default on an RTX 5090; `STRATA_PREFILL_NVFP4=w4a8` makes them 8-bit) | 8-bit in decode and prompt chunks under 1,024 tokens; 4-bit in longer chunks |
| Other activations (BF16 in the checkpoint) | 16-bit | 16-bit for the routers, gates, indexer, n-gram and hyper-connection projections; 8-bit into its 8-bit dense projections (from its kernels; not documented) | **8-bit** into every quantized projection in decode; 16-bit in prompts |
| Dense layers (BF16 in the checkpoint) | 8-bit (the bit-exact conversion keeps BF16) | 8-bit | 8-bit |
| Hyper-connection mixers (BF16 in the checkpoint) | 8-bit weights, 16-bit activations (bit-exact: BF16) | BF16 | an **8-bit copy** |
| Output head (BF16 in the checkpoint) | 8-bit, every logit computed | 8-bit, every logit computed | 8-bit, screened (exact by Basalt's proof) |
| n-gram table (FP8 in the checkpoint) | FP8 | FP8 | re-rounded to 8-bit |

None of these engines has a default here below the checkpoint's precision that could be turned off
(Strata's 4-bit prompt experts are the checkpoint's own precision, as Infernix's are). Quality (KL
divergence against an exact reference) is measured on IQ3_S, FP4-Local and the 27B in
[Quality](../quality.md), not yet on these NVFP4 weights.

**Context length with 8-bit or 16-bit expert activations** (options; the comparison above is the
default):

| Infernix | TTFT ~8K / ~128K / ~250K | Decode tok/s | Decode rounds/s |
|---|---:|---:|---:|
| 4-bit experts (default) | 1.91 / 12.21 / 24.47 s | 184 / 178 / 204 | 81 / 75 / 57 |
| `--a8-activations` | 1.81 / 16.37 / 32.59 s | 191 / 186 / 261 | 87 / 76 / 63 |
| `--a16-activations` | 1.89 / 17.20 / 34.15 s | 202 / 192 / 269 | 82 / 75 / 62 |
| Basalt (as above) | 2.68 / 15.40 / 29.97 s | 214 / 179 / 202 | 65 / 75 / 57 |

At 8 bits Infernix runs as many or more decode rounds a second as Basalt, but reads long prompts 33-34 %
slower than at its default, later than Basalt from ~128K. Its tok/s at ~250K rises more than its rounds
(261 against 204) because its text and drafts differ. The 4-bit default stays the faster choice for
agents (replay 5.0 against 5.5 min).

*Settings*: Infernix `--spec auto` (DFlash2 with the drafter), draft length auto, `--lm-head-draft`,
`--vram-past-budget`. Strata: its setup's configuration for this PC (`--spec 4 --spec-min-p 0.5`, its
MTP, `--kv-resident 32768`, `--pool-workers 15`, KV streaming) and `--batch-mtp` in the two-request
replay. Basalt: its DQ8 pack, MTP windows of 8, n-gram table on the SSD. Basalt loads its model during
its first request; every session starts with an uncounted warm-up.

## Qwen3.8-Flash-Next IQ3_S: Infernix vs Strata, Basalt and llama.cpp

All four run ISTA-DASLab's GSQ-RCO `IQ3_S` GGUF: Infernix its [bit-exact conversion](../../README.md#models) with the
DFlash2 drafter, Strata and llama.cpp the GGUF itself, Basalt its IQ3_S pack.

**Context length** (one request):

| Context | TTFT: Infernix | Strata | Basalt | llama.cpp | Decode tok/s: Infernix | Strata | Basalt | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ~8K | 1.31 s | 1.67 s | **1.30 s** | 7.15 s | 226 | 224 | **362** | 46 |
| ~128K | 17.86 s | 16.84 s | **13.74 s** | 107.50 s | 193 | 191 | **305** | 42 |
| ~250K | 35.59 s | 34.16 s | **28.50 s** | 217.18 s | 263 | 273 | **326** | 37 |

Decode rounds a second: Infernix 89 / 88 / 68, Strata 96 / 93 / 68, Basalt 130 / 123 / 103. Basalt
decodes 1.2-1.6× as fast as Infernix and reads long prompts 1.25-1.3× as fast; Strata reads them 4-6 %
faster than Infernix from ~128K. llama.cpp keeps the experts in RAM behind a 14 GiB MoE cache in VRAM
and copies each miss over the link (its tuner put no share of them on the CPU): 5.5-6× slower to the
first token and 4.6-7× slower to decode.

**Agentic replay: Infernix, Basalt, llama.cpp and Strata on one GGUF** (two requests at a time, three seeds,
the same system RAM for every engine):

| Metric | Strata | Basalt | llama.cpp | Infernix | Infernix 8-bit† | vs Strata | vs Basalt | vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean TTFT | 10.1 s (9.3-11.6) | 4.2 s (3.6-4.5) | 13.3 s (12.6-14.2) | **2.4 s** (2.0-2.7) | 2.1 s (2.0-2.4) | −76 % | −43 % | −82 % |
| Median TTFT | 8.46 s | 2.37 s | 5.99 s | **1.33 s** | 1.19 s | −83 % | −42 % | −78 % |
| 90th-percentile TTFT | 22.2 s | 10.3 s | 37.1 s | **5.5 s** | 5.2 s | −75 % | −43 % | −85 % |
| Mean TTFT, new long prompts | 12.4 s | 8.2 s | 48.7 s | **7.3 s** | 5.9 s | −37 % | −8 % | −85 % |
| Prompt tokens from cache | 49.7 % | 76.7 % | 83.8 % | **84.4 %** | 84.7 % | +34.7 pt | +7.7 pt | +0.6 pt |
| Prefill tok/s, no cache hit | 6,268 | **8,551-8,593** | 960 | 6,935-7,028 | 8,260 | +14 % | −19 % | 7.2× |
| Output tok/s, one request | 171 (163-180) | **307** (302-310) | 48 (47-49) | 190 (183-194) | 214 (208-222) | +11 % | −38 % | 4.0× |
| Output tok/s, batched | 97 | **239** | 41 | 185 (178-193) | 203 (191-212) | +91 % | −22 % | 4.5× |
| Decode rounds/s, one request | 74.5 | **126.4** | 47.7 | 71.2 | 83.4 | −4 % | −44 % | +49 % |
| Tokens per round | 2.30 | 2.43 | 1.01 | **2.67** | 2.58 | +16 % | +10 % | 2.6× |
| Wall time | 9.1 min (8.8-9.4) | **4.4 min** (3.8-4.7) | 19.9 min (18.3-21.0) | 4.8 min (4.0-5.2) | 4.1 min (3.8-4.5) | −48 % | +10 % | −76 % |

Bold and the comparison columns are the engines' defaults. † `--a8-activations`: every matrix multiply's
activations at 8 bits, as the others compute them; against Basalt it reaches the first token 48 % sooner,
decodes 30 % slower at one request and 15 % slower batched, and finishes 6 % sooner on average (−19 to +17 %
by seed).

- **First tokens**: Infernix's prefix cache served 84 % of the prompt tokens and re-read no whole prompt;
  Basalt served 77 % (two of 41 main-session turns re-prefilled whole), Strata 50 % (ten). llama.cpp's prompt
  cache served nearly as much as Infernix's, but it prefills the rest at about 960 tok/s with the experts
  in RAM, so its new long prompts take 49 s on average.
- **Decode**: Basalt's engine runs 1.8× Infernix's rounds a second with its 8-bit arithmetic; Infernix decodes
  38 % slower at one request and 22 % slower batched, and takes 10 % longer over the workload on average. That
  last moves with how much text each run sampled (seed 42: Basalt wrote 30K tokens, Infernix 42K; −15 to +35 %
  by seed). llama.cpp's n-gram self-speculation accepted almost nothing here (1.01 tokens a round).
- **Seeds**: Infernix's seed 42 ran on the release (`97c216b9`); on its candidate one request of that seed was
  refused (HTTP 503, the KV pool defect the release fixes). Seeds 43 and 44 are the candidate's.

**What each engine computes** (not switchable unless noted). All four hold the GGUF's weights as
published (Basalt's pack copies them byte for byte); the differences are in what they compute:

| | Infernix | Strata v0.2.22 | Basalt v0.5.7 | llama.cpp b12810 |
|---|---|---|---|---|
| Activations in matrix multiplies | 16-bit (8 by option) | **8-bit** | **8-bit** in decode; in prompts the experts 8-bit, dense 16-bit | **8-bit** (its quantized kernels round them to Q8_1) |
| Hyper-connection matrices (BF16 in the GGUF) | BF16 | BF16 (8-bit by option) | an **8-bit copy** | BF16 |
| Experts that run | every routed expert | every routed expert (route tail skip off by default since v0.2.17) | every routed expert | every routed expert |
| Output head (Q6_K in the GGUF) | the GGUF's, every logit | the GGUF's, every logit | logits from a **2-bit copy**, the best 64 rescored exactly (+1.5 % KL divergence by Basalt's measure) | the GGUF's, every logit |

The 8-bit activations of Strata, Basalt and llama.cpp cannot be turned off.

**Infernix with 8-bit activations** (`--a8-activations`, the others' arithmetic; an option, not the
comparison above):

| | TTFT ~8K / ~128K / ~250K | Decode tok/s | Decode rounds/s |
|---|---:|---:|---:|
| Infernix (16-bit, default) | 1.31 / 17.86 / 35.59 s | 226 / 193 / 263 | 89 / 88 / 68 |
| Infernix `--a8-activations` | 1.22 / 14.64 / 29.06 s | 248 / 233 / 263 | 100 / 101 / 79 |
| Basalt (as above) | 1.30 / 13.74 / 28.50 s | 362 / 305 / 326 | 130 / 123 / 103 |

At the same 8 bits Infernix reads prompts within 7 % of Basalt; Basalt still decodes 1.2-1.5× as fast.

*Settings*: Infernix as on NVFP4, its IQ4_NL n-gram table on the SSD. Strata: its setup's
`--spec 4 --spec-min-p 0.5 --pool-workers 15`, every expert in RAM, `--prefill auto`, and `--batch-mtp`
in the replay. Basalt: n-gram table in RAM. llama.cpp: `llama-server` with the experts in RAM (`-cmoe`)
behind a 14 GiB MoE cache in VRAM (`--moe-cache-mib 14336`, from its own MoE-cache tuner), Q8_0 KV,
flash attention, `-b`/`-ub 4096` (its fastest prompt batch that fits: 8192 ran out of memory) and its
n-gram self-speculation (`--spec-type ngram-mod`, n-match 24, drafts of 48-64: the GGUF has no MTP layer
and Inco AI's DFlash2 drafter does not run on this model in llama.cpp yet); two slots sharing one
262,144-token KV cache (`-np 2 -kvu`) in the replay.

## Qwen3.8-Flash-Next: DFlash2 against MTP

Decode tok/s at one request (two runs of each drafter in ABBA order; repeats within 4 %, 5 % for Dense8's greedy
code with MTP, whose two runs wrote different texts, below):

| Conversion | Text | Plain | MTP | **DFlash2** | DFlash2 vs MTP |
|---|---|---:|---:|---:|---:|
| NVIDIA Dense8 | code, greedy | 132 | 210 | **236** | +12 % |
| NVIDIA Dense8 | code, sampled | | 190 | **216** | +14 % |
| NVIDIA Dense8 | docs, greedy | 129 | 178 | **186** | +5 % |
| NVIDIA Dense8 | docs, sampled | 128 | 161 | **176** | +9 % |
| GSQ-RCO IQ3_S | code, greedy | 127 | 247 | **287** | +16 % |
| GSQ-RCO IQ3_S | docs, greedy | | 196 | **216** | +10 % |
| GSQ-RCO IQ3_S | docs, sampled | | 171 | **201** | +17 % |

DFlash2 drafts seven tokens in one pass with a probability for each, and `auto` verifies only those
worth their cost in expert misses. Its cache holds about as many experts as MTP's (Dense8 9,257 against
9,166; IQ3_S 12,720 against 12,816). On IQ3_S greedy output is the same with either drafter. On Dense8 the
default route's fast paths let the text move with the verify windows and timing: the two drafters' greedy
texts differ, and so did the two MTP runs on code (3.48 and 3.41 tokens a round), so those rows compare
somewhat different texts (`--reproducible` fixes the text). Sampling keeps its distribution.

*Settings*: both `--draft-tokens auto --lm-head-draft`, with `--spec mtp` or `--spec dflash2
--draft-model FILE`. 24 prompts of 1,280 tokens from Infernix's sources (code) and Markdown docs at
`08dda308`, each continued for 384 tokens, greedy or sampled (temperature 1.0, top-k 20, top-p 0.95);
INT8 KV; `infernix_decode_quality_gen` of the release (2026-11-28), every run from the same starting expert
cache. Dense8's greedy code ran again after a discarded warm-up run: in the first session it ran while the
previous runs' memory was still being freed (62-74 GiB free at its starts, 81-85 later), and both drafters ran
6-8 % slower (MTP 197, DFlash2 218).

## Qwen3.8-27B: Infernix vs NInfer and Ignis

Infernix and NInfer serve NInfer's [Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer),
so both compute the same arithmetic (4-bit activations at its NVFP4 layers in prompts, as the artifact
specifies), each with its own recommended drafter. Ignis\* reads only NInfer's older container format, so it
runs its own conversion ([gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer](https://huggingface.co/gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer))
at its shipped defaults.

**Context length** (one request):

| Context | TTFT: Infernix | NInfer | Ignis\* | Drafting tok/s: Infernix | NInfer | Ignis\* | No drafting tok/s: Infernix | NInfer | Ignis\* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ~8K | 0.61 s | 0.70 s | **0.56 s** | 220 | 179 | **227** | 76 | 75 | **90** |
| ~128K | 17.90 s | 31.76 s | **14.07 s** | **194** | 170 | 176 | 64 | 63 | **65** |
| ~230K | 46.10 s | 114.52 s | **34.91 s** | **187** | 126 | 184 | **57** | 56 | 53 |

Against NInfer on the same artifact Infernix reads long prompts 1.8-2.5× as fast and decodes 14-48 % faster
with drafting (up to ~128K both engines run the same decode rounds a second, 63 and 53: the lead is its
drafter; at ~230K 47 against 41); without drafting the two are within 2 %. Ignis reaches the first token
sooner at every length (1.3× at ~128K and ~230K) and decodes 18 % faster without drafting at ~8K (7 % slower
at ~230K); with drafting it is 3 % faster at ~8K and 2-9 % slower from ~128K.

\* Ignis ran at its shipped defaults, which compute below the others: an `hq-e8-2b` KV cache (its formats are
that and BF16; the others ran INT8), FP8 weights for the layers its conversion keeps out of NVFP4, and FP8
attention in prompts. Its quality was not measured.

**Agentic replay** (two requests at a time, five seeds, the same system RAM for every engine):

| Metric | NInfer | Ignis\* | Infernix | Infernix 8-bit† | Infernix vs NInfer | vs Ignis |
|---|---:|---:|---:|---:|---:|---:|
| Mean TTFT | 4.6 s (4.2-5.2) | 2.4 s (1.7-3.3) | **1.7 s** (1.5-1.8) | 2.5 s (2.4-2.6) | −63 % | −26 % |
| Median TTFT | 1.39 s | 0.96 s | **0.47 s** | 0.76 s | −66 % | −50 % |
| 90th-percentile TTFT | 11.2 s | 5.5 s | **4.6 s** | 6.3 s | −58 % | −14 % |
| Mean TTFT, continuing turns | 4.16 s | 2.30 s | **1.47 s** | 2.03 s | −64 % | −32 % |
| Mean TTFT, new long prompts | 16.8 s | **6.0 s** | 6.4 s | 12.8 s | −62 % | +7 % |
| Prompt tokens from cache | **91.0 %** | 86.4 % | **91.0 %** | 90.9 % | −0.0 pt | +4.6 pt |
| Prefill tok/s, no cache hit | 5,997-6,146 | **11,622** | 9,411-9,450 | 4,378 | +54 % | −19 % |
| Output tok/s, one request | 91 (83-104) | **196** (184-207) | 192 (187-194) | 192 (173-231) | 2.1× | −2 % |
| Output tok/s, batched | 129 | 239 | **245** (229-253) | 209 | +92 % | +3 % |
| Decode rounds/s, one request | 36.2 | **59.2** | 58.5 | 56.3 | +64 % | −1 % |
| Tokens per round | 2.52 | **3.31** | 3.28 | 3.41 | +30 % | −1 % |
| Wall time | 22.5 min (20.3-26.6) | 11.4 min (9.9-12.6) | **11.3 min** (10.4-12.2) | 14.7 min (13.6-17.0) | −50 % | −0.5 % |

Bold and the comparison columns are the engines' defaults. † `--a8-activations`: its uncached prompts read at
less than half the default's speed (4,378 against 9,450 tok/s) and it finishes 30 % later.

- **Ignis** finishes level with Infernix (−17 to +11 % by seed) with the faster prompt path (23 % more tok/s on
  uncached prompts; it computes their attention in FP8) and the same decode. Infernix's prefix cache serves
  4.6 points more of the prompt tokens (Ignis prefilled 37 % more), so its first tokens come 26 % sooner on
  average and in half the time at the median.
- **NInfer** keeps as much in its cache as Infernix but decodes at half the rate here, and the gap grows with the
  context: its server's own decode rates fall from about 150-170 tok/s early in a seed to 56-78 tok/s late (its
  ~230K context row above: 126 tok/s; its `1882c6adb` decoded 169 there on this PC on 2026-10-31).

**8-bit activations** (`--a8-activations`: every NVFP4 and FP8 projection at 8 bits at every width; an
option, not the comparison above):

| Infernix | TTFT ~8K / ~128K / ~230K | Drafting tok/s | Decode rounds/s | No drafting tok/s |
|---|---:|---:|---:|---:|
| Default (4-bit prompts) | 0.61 / 17.90 / 46.10 s | 220 / 194 / 187 | 63 / 53 / 47 | 76 / 64 / 57 |
| `--a8-activations` | 1.57 / 33.78 / 75.03 s | 191 / 172 / 154 | 60 / 52 / 47 | 73 / 62 / 55 |

At 8 bits prompts read 1.6-2.6× slower (they leave the RTX 5090's FP4 tensor cores) and decode rounds are
up to 5 % slower; plain decode is 3-4 % slower.

*Settings*: INT8 KV (Ignis `hq-e8-2b`), 240,000 tokens, two lanes. NInfer `master` at
[`40dec5ff3`](https://github.com/Neroued/ninfer/commit/40dec5ff3) (2026-11-25) with a Windows port (Win32
I/O, an IOCP read queue, MSVC fixes), run as its RTX 5090 example: MTP 3 with the optimized proposal head,
automatic capacity, 256 MiB headroom, 1,024-token prefill chunks. Infernix: DFlash2 on its screened full
head, draft length auto, n-gram drafts. Ignis v0.11.1: its RTX 5090 profile (DFlash2, 7 drafts) with
thinking budget and loop guard off and the context pinned to 240,000. No engine caps thinking.

## Qwen3.8-27B: DSpine against DFlash2

Output tok/s over each whole run (wall clock, the prompts' prefill included), Tencent's DSpine drafter
([`drafter/` of the QAD-Exact repo](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact/tree/main/drafter))
against each artifact's own DFlash2 drafter on its screened full head, the recommended setting (two passes in
reverse order, each row's two arms in one session; passes within 4 % of each other, 5.6 % for QAD's four-request code
with DSpine):

| Artifact | Prompt | Requests | Code: DFlash2 | **DSpine** | Change | Docs, sampled: DFlash2 | **DSpine** | Change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA NVFP4 | 1,280 | 1 | 390.1 | **435.8** | +11.7 % | 185.4 | **193.0** | +4.1 % |
| NVIDIA NVFP4 | 1,280 | 2 | 595.3 | **642.1** | +7.9 % | **340.1** | 336.2 | −1.2 % |
| NVIDIA NVFP4 | 1,280 | 4 | 873.7 | **887.5** | +1.6 % | 516.5 | **527.5** | +2.1 % |
| NVIDIA NVFP4 | 1,280 | 8 | 962.8 | **983.8** | +2.2 % | **743.5** | 729.6 | −1.9 % |
| NVIDIA NVFP4-QAD | 1,280 | 1 | 396.3 | **462.5** | +16.7 % | 208.0 | 208.0 | 0.0 % |
| NVIDIA NVFP4-QAD | 1,280 | 2 | 603.3 | **628.8** | +4.2 % | 324.9 | **342.3** | +5.4 % |
| NVIDIA NVFP4-QAD | 1,280 | 4 | 810.3 | **844.7** | +4.2 % | 482.8 | **502.0** | +4.0 % |
| NVIDIA NVFP4-QAD | 1,280 | 8 | 881.7 | **898.5** | +1.9 % | 681.4 | **685.4** | +0.6 % |

Against DFlash2 with `--lm-head-draft`, the recommended setting until 2026-11-27, DSpine's lead was larger: at one
request +11.8 % (NVIDIA) and +23.1 % (QAD) on code and +6.6 % and +6.5 % on sampled docs, at two to eight requests
+4.8 to +8.7 % on code and −1.5 to +7.7 % on sampled docs; the screened full head is what closed most of it
([DFlash2](../maintainer/dflash.md)). At three, five and six requests on QAD-Exact DSpine led by +2.0 to +3.9 % on
code and +1.4 to +9.5 % on sampled docs.

In the agentic replay (NVIDIA NVFP4, 210K context, four lanes; seed 44 run in both orders; against DFlash2 with
`--lm-head-draft`, which on this artifact decoded within 0.1 % of the screened full head at one request on code and
2.5 % slower on sampled docs) DSpine decoded 12.9 %, 15.0 % and 14.2 % faster while one request decoded, and 13.1 %,
0.1 % and 7.5 % faster at the run's own batching; its rounds took 0-3 % longer, and it accepted 13-18 % more tokens a
round. Workload wall time moved −14.0 %, −10.2 % and +11.0 %, with how much text each arm happened to sample. On short
chats it is slower: 24 thinking-on chat requests of about 20 tokens on the QAD artifact (400 tokens each, greedy, two
passes) decoded 5.5 % slower (6.1 % on the reproducible route, where both decode the same text); against
`--lm-head-draft` and before QAD's head was screened, 8.3-8.8 % with thinking off or on, greedy or sampled, and ten
served chat requests 10 %. There DSpine accepts about what DFlash2 does at a slightly dearer round.

DSpine conditions each draft on the one before it within the block, so more of a long block is accepted: at one
request 32 % of its accepted code drafts lie past the seventh, against DFlash2's 24 %. Batched rounds verify at most
seven drafts, where its acceptance on sampled prose matches DFlash2's, while its rounds still cost slightly more
(its 8,192-position ring and the code bridge). It keeps the target's last 8,192 positions per layer (160 MiB a lane
against DFlash2's 40 MiB): on the NVFP4 artifact at four lanes the KV cache holds 244,352 tokens against 253,504
(−3.6 %), and on the QAD artifact about the same at two lanes (313,152 tokens against 314,688, −0.5 %: `--spec
dspine` leaves the artifact's own DFlash2 drafter unloaded) but 8.9 % less at eight (244,544 against 268,480, which
also caps `--max-context auto` there). Both screen the full head (357.6 MB). Prefill is 1 % slower.
Greedy output is the same with either drafter; sampling keeps its distribution.

*Settings*: DFlash2 `--draft-tokens auto --ngram-draft-tokens auto` (its screened full head, the recommended setting
since 2026-11-27); DSpine `--spec dspine --draft-model FILE --draft-tokens auto --ngram-draft-tokens auto` (its NVFP4
conversion: on identical text it is 0.9-2.2 % faster than the Q8 one, with 0.4-1.0 % fewer accepted drafts). 24
prompts (48 at eight requests) from Infernix's sources and Markdown docs at `08dda308`, each continued for 384 tokens,
greedy or sampled (temperature 1.0, top-k 20, top-p 0.95), N requests decoding at a time; INT8 KV;
`infernix_decode_quality_gen`, 2026-11-27 (the full head screened in passes of up to 32 columns; QAD's one- and
two-request rows ran on the build before them, whose kernels at those widths are the same: on the new build its
one-request runs drafted the same tokens and ran 0.1-0.2 % faster). The two drafters' texts diverge (their
verify widths change the target's arithmetic), which moves a cell of 24 prompts by about ±3 %, the size of most
differences at two to eight requests. DSpine's own batch lengths and width costs were measured and none
beat DFlash2's ([DSpine](../maintainer/dspine.md)).

## Inkling 2 Mini: Infernix vs NInfer, Basalt and llama.cpp

2026-11-29, agentic replay (the same rig and workload as the other models': three seeds, two requests at a time,
262,144-token context). Each engine serves Thinking Machines' release
([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) from its own file with
its own DSpark drafter and an 8-bit KV cache:

| Engine | File | KV | Prompt cache |
|---|---|---|---|
| Infernix `f874b2f8f` | [Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix): the release's weights unchanged | INT8 (the sliding windows too) | 67.8 GiB in RAM |
| NInfer `22c225b60` with a Windows port | [Inkling-2-Mini-NInfer](https://huggingface.co/neroued/Inkling-2-Mini-NInfer): the release's expert codes with offline max-calibrated W4A4 multipliers | FP8, full and sliding-window layers (its Inkling attention has no INT8 profile) | on the GPU only: its Inkling route refuses a host cache |
| Basalt v0.6.0 | its Inkling-2-Mini-NVFP4-MX8 pack: the NVFP4 experts bit for bit; the MXFP8 experts and the attention, gate, convolution and output projections in Q8_0; the head rounded to Q8_0 at load | INT8 | 65.8 GiB conversation cache |
| llama.cpp b12844 | ggml-org's Inkling-2-Mini-NVFP4 GGUF: the release's NVFP4 experts, the rest Q8_0 | Q8_0 | 47.8 GiB (`--cache-ram`) |

Each had 70 GiB of system RAM for itself and its prompt cache (each cache is 70 GiB less its engine's measured
footprint: Infernix 2.2, NInfer 4.0, Basalt 4.1, llama.cpp 22.2 GiB, which holds its memory-mapped model).

| Metric | NInfer | Basalt | llama.cpp | Infernix | Infernix vs NInfer | vs Basalt | vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean TTFT | **0.7 s** (0.7-0.7) | 1.3 s (1.2-1.4) | 5.6 s (5.1-6.2) | 0.8 s (0.8-0.9) | +18 % | −37 % | −85 % |
| Median TTFT | **0.35 s** | 0.67 s | 3.11 s | 0.45 s | +30 % | −33 % | −86 % |
| 90th-percentile TTFT | 1.5 s | 3.4 s | 9.9 s | **1.3 s** | −9 % | −61 % | −86 % |
| Mean TTFT, continuing turns | **0.56 s** | 1.10 s | 4.37 s | 0.64 s | +14 % | −42 % | −85 % |
| Mean TTFT, new long prompts | **3.7 s** | 5.0 s | 31.9 s | 5.1 s | +39 % | +2 % | −84 % |
| Prompt tokens from cache | 89.1 % | 89.2 % | 89.4 % | **89.8 %** | +0.6 pt | +0.5 pt | +0.4 pt |
| Prefill tok/s, no cache hit | **18,833** | 15,831 | 2,655 | 12,158 | −35 % | −23 % | 4.6× |
| Output tok/s, one request | 293 (264-327) | **387** (384-391) | 133 (123-142) | 330 (304-358) | +13 % | −15 % | 2.5× |
| Output tok/s, batched | 319 | **323** | 99 | 307 | −4 % | −5 % | 3.1× |
| Decode rounds/s, one request | 92.9 | **127.0** | 49.1 | 104.2 | +12 % | −18 % | 2.1× |
| Tokens per round | **3.19** | 3.05 | 2.71 | 3.18 | −0 % | +4 % | +17 % |
| Wall time | 6.0 min (5.0-7.2) | 5.6 min (5.5-5.8) | 17.0 min (13.0-19.1) | **5.5 min** (4.8-6.0) | −7 % | −2 % | −68 % |

- **NInfer** reads uncached prompts 1.5× as fast (18,833 against 12,158 tok/s), so its first tokens come sooner on
  average and at the median, though not at the 90th percentile; it computes the experts' activations with its
  artifact's static multipliers and keeps FP8 KV. With this KV (its sliding windows in FP8 too) its prompt path is
  11 % further from the exact model than Infernix's (1.12× against 1.01× honest rounding, the intervals apart) and its
  decode path level with it (1.01× against 1.00×; [below](#speed-and-quality-by-path)). Infernix decodes one request
  13 % faster and finishes 7 % sooner on average, within the seeds' spread (−19 to +20 % by seed).
- **Basalt** decodes fastest (387 tok/s, 127 rounds a second), with the release's 16-bit dense projections at 8
  bits, and reads uncached prompts 1.3× as fast as Infernix; its first tokens come later (1.3 s on average). The
  wall times are level (5.6 against 5.5 min, −24 to +18 % by seed).
- **llama.cpp** ran with micro-batches of 2,048: at 4,096 its drafter's compute buffers do not fit beside the
  model (a 6.3 GB allocation fails). It reads uncached prompts at a fifth of Infernix's rate and takes three times
  as long.

Ratios are of the seeds' means; "no cache hit" counts the requests none of the joined engines found in its cache.

*Settings*: Infernix `--kv-dtype int8 --spec dspark --draft-tokens auto --lm-head-draft` (its build reports
`windows-2026.11.27-46-g091043016-dirty`: that commit with `f874b2f8f`'s change, which adds `--logits-dtype` and
leaves the default route's arithmetic unchanged). NInfer
`--kv-dtype fp8 --swa-kv-dtype fp8 --spec dspark --draft-tokens 7 --prefill-chunk 4096` (its recommended RTX 5090
configuration). Basalt `kv int8`, two slots, its DSpark drafter at its defaults, thinking-loop guard off. llama.cpp
`-fa on -ctk q8_0 -ctv q8_0 -np 2 -kvu -b 4096 -ub 2048 --spec-type draft-dspark` with unsloth's mainline-format
Q8_0 DSpark drafter. Temperature 1.0; wall times vary between seeds with the replies each engine samples.

### Speed and quality by path

2026-11-30, each engine with its replay configuration and file (above). **Cold prefill**: one request at a time to
each engine's server, prompts of about 8K, 32K and 64K tokens of WikiText-2 text, each led by a nonce (no engine reuses
a cached prefix, and every engine reads the same prompts), `max_tokens` 1, three repetitions after a warm-up; tok/s is
the server's prompt tokens over the time to the stream's end, the median of the three. **Quality**: mean KL
divergence from the exact model as a multiple of honest rounding, all 611 WikiText-2 chunks, the same 8-bit KV
([Quality](../quality.md#inkling-2-mini); lower is closer). **Decode**: the replay above (2026-11-29; the
2026-11-30 prompt kernels leave Infernix's decode kernels as they were).

| | NInfer `22c225b60` | Basalt v0.6.0 | llama.cpp b12844 | Infernix (2026-11-30) |
|---|---:|---:|---:|---:|
| Prefill tok/s, 8K / 32K / 64K | **24,739** / **23,832** / **20,394** | 17,403 / 18,107 / 16,265 | 5,065 / 4,320 / 3,344 | 17,269 / 15,694 / 13,404 |
| Prompt path, × honest rounding | 1.12 | 0.72¹ | 0.99 | 1.01 |
| Decode tok/s, one request | 293 | **387** | 133 | 330 |
| Decode path, × honest rounding | 1.01 | **0.76** | 0.79 | 1.00 |

1. Basalt's prompt path writes no logits: its row is the first token after a cold prefill, read through a decode
   window (every 16th position; on those positions Infernix's prompt path is 0.95× and Basalt's decode path 0.72×).

Infernix's figures include three kernel changes of its prompt calls with the same bits
([below](#prompt-kernels-2026-11-30)). The same sweep's other arms:

| Arm | 8K | 32K | 64K |
|---|---:|---:|---:|
| Infernix `31fb96eef` (before them), INT8 KV, three sessions | 16,100-16,533 | 14,884-14,939 | 12,854-12,881 |
| Infernix `31fb96eef`, BF16 KV (one lane of 98,304 positions) | 16,349 | 15,408 | 13,624 |
| Infernix `31fb96eef`, `--a8-activations` (approximate) | 12,983 | 12,211 | 10,786 |
| NInfer, BF16 KV and windows (one lane of 98,304 positions) | 25,042 | 23,244 | 19,140 |

- **NInfer** reads prompts 1.4-1.5× as fast as Infernix. FP8 KV gives it 7 % of that at 64K (19,140 against 20,394
  with BF16 KV); Infernix's INT8 KV costs it 6 % (12,870 against 13,624). In nsys kernel sums over one served 64K cold
  prefill each (Infernix `31fb96eef` INT8, NInfer FP8), Infernix's kernels take 5.01 s and NInfer's 3.17 s: attention
  2.08 against 1.23 s (its full-attention layers 1.57 against 0.94 s, an FP8 matrix multiply with 8-bit queries and
  two-term 8-bit probabilities in NInfer's; the sliding windows 0.46 against 0.25 s), experts 1.30 against 0.78 s
  (the NVFP4 gate/up GEMM 0.65 against 0.40 s), projections 1.15 against 0.83 s and the rest 0.48 against 0.32 s
  (NInfer fuses its loop message gates into one cluster kernel). Its experts take its artifact's static activation
  scales and quantize the SwiGLU product in the gate/up epilogue.
- **Basalt** reads 64K prompts 1.2× as fast as Infernix.
- **`--a8-activations`** reads prompts 16-20 % slower than Infernix's default here, so it is no prefill speed-up on
  Inkling 2.

#### Prompt kernels (2026-11-30)

Measured with the real-model test's prefill profile (one 4,096-column prompt call after a given context, INT8 pools,
two processes an arm in A-B-B-A order): every change gives the same logits and pools bit for bit as before.

| Change | 4,096 columns from 0 / 32,768 / 118,784 | 64 / 256 / 1,024 / 2,048 columns |
|---|---|---|
| The projections' wide tiles 128 × 64 of 4 warps, two CTAs an SM (were 128 × 128 of 8, one) | −4.4 % at 0 (K2 −6.8 ms, W_o −2.2 ms) | |
| `quantize_h` re-reads its row instead of holding it (72 registers, three CTAs an SM) | −0.9 % at 0 | |
| Prompt attention: no per-key mask in a unit every row of a warp sees whole; the rescale only where a row's maximum moved | −0.0 / −0.5 / −1.0 % | |
| All three | −5.2 / −3.6 / −2.9 %¹ | −6.4 / −4.6 / −4.3 / −5.2 % |

1. From 118,784 with the last-wave split below also on (alone −0.3 % there).

Tried and not adopted (each measured the same way): a warp-specialized prompt attention (one producer warp loading
units, nine consumers; 10 % slower from position 0, 2.3-3.8× slower with INT8 pools deep in the context, where one
producer warp cannot decode their keys fast enough, and 6 % slower with BF16 pools), the last wave of attention CTAs
split into small tiles (0 to −0.3 %), the NVFP4 experts on wider warp tiles (+1.9 and +2.7 %), the MXFP8 experts
prefetching their next stage's weights (+0.1 %), three other projection tiles (−1.5 to −2.8 %), and `mlp_entry`
capped at 80 registers for two CTAs an SM (−0.5 % at 4,096 columns, but it spills and also runs in decode, which was
not measured).

## PCIe Gen5 x8 against x16

Measured by [siganos](https://github.com/Wallawalla47/Infernix/issues/45) with only the link width
changed. Prompts gain the most; decode only 2-7 %.

| Workload | Requests | x8 | x16 | x16 / x8 |
|---|---:|---:|---:|---:|
| Decode (`tg512`), plain | 1 | 112.8 | 115.2 | 1.02× |
| Decode, MTP 4 drafts, `--lm-head-draft` | 1 | 158.9 | 170.1 | 1.07× |
| Decode, DFlash2 `auto`, `--lm-head-draft` | 1 | 225.9 | 230.1 | 1.02× |
| Decode, plain | 2 | 91.4 | 95.8 | 1.05× |
| Decode, DFlash2 `auto` (difference within noise) | 2 | 111.8 | 119.2 | 1.07× |
| Prompt (`pp4096`), `--prefill-chunk 4096` | 1 | 2,426 | 4,277 | 1.76× |
| Prompt, `--prefill-chunk 1024` | 1 | 2,170 | 4,319 | 1.99× |
| Host-to-device copy | | 28.9 GB/s | 57.8 GB/s | 2.00× |

*Setup*: RTX 5090, Ryzen 9 7950X, 94 GiB DDR5, Linux, Infernix `5fd177ea`, Qwen3.8-Flash-Next NVIDIA
NVFP4 Dense8, INT8 KV, `infernix_bench` (means of 3-5 runs, tok/s per request).

## How the benchmarks were run
The following method applies to the older Qwen/Inkling sections, with their section-specific exceptions;
it is not the Gemma protocol.


- **Versions**: Infernix [`windows-2026.11.27`](https://github.com/Wallawalla47/Infernix/releases/tag/windows-2026.11.27).
  The context-length sessions and the Flash-Next replays ran its candidate
  [`2c18e6f8`](https://github.com/Wallawalla47/Infernix/commit/2c18e6f8). The release tag names the compiled
  executable; the commit identifies the source those runs came from. Keep them separate: a checkout HEAD does not
  by itself identify a compiled binary, and later HEADs did not rebuild that executable. It refused one request of the IQ3_S replay
  (seed 42) with HTTP 503: an idle Engine's KV pool did not grow when the device refused the memory its free-memory
  reading offered. The release that contains that fix (source pin
  [`97c216b9`](https://github.com/Wallawalla47/Infernix/commit/97c216b9), not a binary hash) is the binary that ran
  that seed, the llama.cpp comparison, the 27B replays and the drafter table. On that seed the fix
  changed the replay's wall time by +2.9 % against a 16 % spread between two runs of the candidate. The other
  engines were each the latest release on 2026-11-27: Strata v0.2.22, Basalt v0.5.7, llama.cpp b12810, Ignis v0.11.1,
  and NInfer `master` at `40dec5ff3` (it publishes no releases).
- **Client**: every engine served the OpenAI API natively on Windows to the same client, which times
  the first token from sending the request to the first streamed token (GPU power limit 575 W; the
  card's clocks checked before every timed step, and from 2026-11-28 its boost under load after it).
- **Context length**: greedy, 1,024 output tokens; three ~8K prompts and two each of ~128K and
  ~250K (~230K on the 27B). Two Infernix sessions bracket the others' one each (pooled).
- **Agentic replay** ([`bench/agentic_ab`](../../bench/agentic_ab/README.md)): three coding-agent sessions
  and eleven subagents with tool calls, compactions, retries and aborts, up to eight requests in
  flight, temperature 1.0, 68-70 requests per seed on Flash-Next and 130 on the 27B (its sessions at full
  length); every engine replays the same observations two
  requests at a time and completed every request. Cells are means over seeds (range in brackets);
  comparison columns the mean of per-seed differences. The prefill row covers the prompts every run
  prefilled cold, a set that moves with each run's cache.
- **The same system RAM in the replays**: each engine's prefix or conversation cache got what its own
  memory left of one common level, 78 GiB on Flash-Next and 70 GiB on the 27B (whose engines pin their
  host caches, which Windows caps at about 76 GiB here), so how well an engine uses memory for its cache is
  part of the result. Each engine's footprint with its cache off was measured first (two lanes, a warm-up and
  two 8K prompts); its cache = the level less that footprint. Strata sizes its caches itself under a memory
  limit, which was set to the level. Measured use during the workloads (the drop in available RAM, median
  per run): 72-79 GiB on Flash-Next for every engine except Strata on IQ3_S (65 GiB: it did not fill its
  limit) and llama.cpp (69 GiB, peaks of 77-79); 71-74 GiB on the 27B.
- **Rules for every engine**: its own recommended configuration for this PC and its own drafter;
  INT8 KV (Ignis: its own format); 262,144 tokens on Flash-Next; for the context-length runs an 8 GiB
  conversation or prefix cache; an 84 GiB RAM budget of the 96 (a server above it is stopped; none was);
  n-gram tables on the same kind of drive (Samsung 990 PRO); no thinking caps; every draft verified; and
  every switchable option that computes below the checkpoint's precision or changes which experts run
  turned off (Ignis excepted: its shipped defaults).

## Gemma 4 31B: Infernix and Basalt

**Separate measurements, not a matched-codec or universal engine ranking.** The official Google
31B artifacts were measured in the 2026-12-01 serving/fidelity/battery campaigns; the separately
dated 2026-12-02 extension uses a Q8 reference. This is not the Qwen/Inkling machine, latest-release
comparison, 84 GiB RAM budget, agentic replay, cache policy or “16-bit everywhere” route above.
Roleplay/prose is the operator's primary use; the small general-use battery is separate.

### Gemma measured system and provenance

RTX 5090 (32 GB), driver **621.40**, reported **575 W** cap, **PCIe Gen4 x16**;
Ryzen 7 **5800XT**, 8 cores/16 threads; **2 × 32 GiB RAM**, reported/configured 3600 MHz;
MSI B550 TOMAHAWK; Windows **10.0.26300 x64**. The retained serving `hardware.json` is the
hardware receipt. There was no 84 GiB host budget. Basalt intentionally gathers its
**2,818,572,288-byte BF16 embedding from mapped host RAM**: hybrid host-embedding/device-trunk
placement is part of this machine's result, not accidental device spill or an all-GPU placement match.
It also stores an FP8 GPU head; moving the host table is not deleting a duplicate GPU embedding.
No isolated quality ablation qualifies such a move, and none was made.

Infernix artifacts use `google/gemma-4-31B-it` revision
`842da3794eaa0b77d5f08bae87a17459d91ff475` and Google's assistant (staged pin `627c5ec1458b`),
own-model GPTQ Hessians from pinned English calibration (`eaddario/imatrix-calibration@e87ed55d`).
Basalt is the published `jesdga/Gemma-4-Basalt@aec7c37c4ed2c0066d56d8597aa064f0114c81e6`
`Gemma-4-31B-it-NVFP4-F8.basalt`; its authors report Google BF16 input, but the pack's exact
source revision and calibration provenance were **not independently proved**.

| Artifact | Whole-file bytes | SHA-256 |
| --- | ---: | --- |
| best-medium (Q4 g32 GPTQ) | 18,405,488,900 | `c1b9417a33704ee4d9952370e93234e13ab3f7f49030b96604560839627b8e5d` |
| mixed-A (Q4 g32 / Q5 g64 projections) | 19,344,787,716 | `5dec4a79813091b446babd727579b7d27de452f73fe94be6a9af3476e78d2f85` |
| q5-g64 (GPTQ5) | 21,151,119,620 | `d85f8b2622d1d4a51f736cd4a15ca94a2a920162b5cd63cd7cc3b715ae9edbb3` |
| Basalt (FP8 attention/NVFP4 MLP) | 26,128,119,876 | `acafc6548e0ce2ca604c5940c961d114fa126100c2a74376312ced42b0040e2c` |

Whole-file storage is not matched codec bpw or traffic: Infernix includes its assistant/resources;
Basalt additionally includes vision and a separate BF16 embedding/FP8 head. Neither file bytes times
tok/s nor nominal bytes × 8 / 31 billion measures hardware bandwidth.

Serving Infernix SHA-256
`c06625b56fa0ba8a676c9a51ed496db96adb58cec7ea939c40f9937a71eefc74` reports compiled source
`79a0e522`, **not** the campaign checkout HEAD. Basalt SHA-256
`379296d7237b20d8b07fe13587033349874cbd449786cc3e47087e5c4a84432f` is the isolated
CUDA 13.5/MSVC 19.44 build of `3535d7777525021d3be464ae3291c482ead95679`, not the older shipped binary.
No build/runtime/default change was made for this publication.

Commit-pinned extended methods and source tables below require authenticated access to the
**private tooling repository**. These are not anonymous public reproducibility links.
The aggregate results, measured system, identities, settings and interpretation limits are
published in this engine section independently of that access; publication is not independent
reproducibility of the undistributed inputs/receipts.

- [Serving preregistration, all ranges, block tables, memory and capacity](https://github.com/nmorgowicz-org/llama-local-tooling/blob/90324b040754651536c22f7c87de7b8cbcd0222e/docs/plans/20261130-google31b-general-comparison.md#amendment-7--bounded-fresh-start-serving-comparison-2026-12-01-preregistration).
- [Common BF16 fidelity: identities, explicit positions, passes A/B and schedule controls](https://github.com/nmorgowicz-org/llama-local-tooling/blob/90324b040754651536c22f7c87de7b8cbcd0222e/docs/plans/20261201-common-fidelity-campaign.md).
- [Corrected 131k Q8 extension and adverse same-token context contrast](https://github.com/nmorgowicz-org/llama-local-tooling/blob/90324b040754651536c22f7c87de7b8cbcd0222e/docs/plans/20261202-common-fidelity-131k-google-extension.md).
- [General-use battery, strict failures and template provenance](https://github.com/nmorgowicz-org/llama-local-tooling/blob/90324b040754651536c22f7c87de7b8cbcd0222e/docs/plans/20261201-google31b-general-use-battery.md).
- [Current d2 guidance and remaining equivalence gate](https://github.com/nmorgowicz-org/llama-local-tooling/blob/90324b040754651536c22f7c87de7b8cbcd0222e/docs/plans/20261201-gemma4-mtp-draft-depth.md#cpu-only-guidance-closeout-2026-12-01).

Raw payloads are retained locally, **not downloadable repository evidence**. Serving camp:
`D:/AI/CONVERSION/_tools/gemma4/serving-comparison-20261201/`, with `manifest.json`,
`prompts.json`, `hardware.json`, `counter-boundaries.json`, phase/resume schedules,
`final-instrument-identities.json`, `campaign-status.json`, `summary.json`, `tables.md`,
`blocks.md`, `capacity.md`, and `<length>-<bm|ma|q5|bs>-<off|spec>-r<N>/`
`receipt.json`, `request.json`, `sse.jsonl`, native logs and matching `lease-*.receipt.json`.
Measurement harness SHA-256:
`b59d1959460993a4c7e2e9df80f546e02218bb50c80e2e46b975229c1a3f5e0c`.
Fidelity camp: `C:/AI/CONVERSION/_tools/gemma4/common-fidelity-campaign-20261201/`
(`analysis.json`, `refs/bf16-<EN47|RP|FR>.nklref`, per-cell rows/receipts/`positions.jsonl`).
Extension camp: `C:/AI/CONVERSION/_tools/gemma4/common-fidelity-131k-20261202/`
(`analysis/analysis.json`, `cells/<artifact>-131k/report.json`, `refs/`, `refs65/`, `cells65/`).
Battery camp: `D:/AI/CONVERSION/_tools/gemma4/general-use-battery-20261201/`
(`manifest.json`, `summary.json`, per-request JSON/SSE/response/scoring,
`template-provenance.json`, `derived-reasoning-channels.json`).
The private linked plans provide further row hashes and commands; these local pointers do not
imply that raw receipts or model/corpus payloads are publicly distributed.

### Practical serving: cold wire TTFT and output throughput

One lane, greedy, thinking off, natural EOS, **512 actual output tokens** in all 120 requests;
cache0 throughout, no early EOS/transport errors. First generation of each fresh process, no warmup.
Actual inputs are **3,981 / 32,681 / 64,981 / 130,481**, not the nominal length labels.
Reservations are 65,536 for the first three and 131,072 for the last. These are one repeated-prose
family, not RP conversations or long-context quality tests. Total **136 starts / 1.548 GPU-h**
includes the 16 higher-context capacity-only starts below.

Infernix: ordinary scaled global FP8 **K+V**, QK FP8 (narrow path remains BF16), chunk2048,
BF16 logits, 1024 MiB headroom, prefix reuse disabled; best-medium/mixed-A ring FP8,
q5-g64 ring BF16. Q5 prefill is `a16` / `int8-g64` / `int8-g64` respectively (best-medium has
no Q5 projections). Stored Q4 uses W4A8 wide/A16 narrow. Basalt: its own `--kv fp8`,
value-only global cache/derived K, FP8 sliding cache, FP16 attention arithmetic, W8A8/W4A4 prompt
projections, own narrow decode, prompt-cache0 and reserve1024 MiB. Infernix BF16 residual/logit
rounding and Basalt FP32 glue/logits differ too. No templates or runtime rendered token IDs were
proved equal; matching prompt counts and source-body bytes do not prove equality.

**Off and speculation are separate arms:** Infernix fixed **d2** (one-hot proposal rejection)
versus Basalt **adaptive cap7** (sample-match), not equal issued depth or acceptance denominators.
Values below are **median[min,max]**, not confidence intervals; the [extended source tables](https://github.com/nmorgowicz-org/llama-local-tooling/blob/90324b040754651536c22f7c87de7b8cbcd0222e/docs/plans/20261130-google31b-general-comparison.md#serving-results--amended32k-block-six-fresh-starts-per-cell)
(private/authenticated) additionally retain native counters and per-start evidence. Three starts per cell,
except six at 32,681. Cross-engine rows are **directional practical observations**, not
precision-, calibration-, template-, cache-, arithmetic- or drafter-matched codec comparisons.

| Actual input | Artifact | Wire TTFT s off | Wire TTFT s d2 / cap7 | Wire TG tok/s off | Wire TG tok/s d2 / cap7 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3,981 | best-medium | 0.61 [0.60,0.61] | 0.62 [0.60,0.63] | 72.87 [72.75,73.07] | 134.83 [134.45,136.24] |
| 3,981 | mixed-A | 0.68 [0.67,0.68] | 0.67 [0.67,0.67] | 64.61 [64.57,64.84] | 123.66 [123.43,123.77] |
| 3,981 | q5-g64 | 0.79 [0.79,0.80] | 0.79 [0.79,0.80] | 54.56 [54.12,54.62] | 96.11 [95.75,96.39] |
| 3,981 | Basalt | 0.55 [0.53,0.56] | 0.56 [0.54,0.57] | 57.48 [57.26,57.61] | 115.40 [115.34,115.46] |
| 32,681 | best-medium | 7.05 [7.01,7.08] | 7.07 [6.99,7.25] | 68.32 [68.14,68.36] | 118.55 [117.12,119.04] |
| 32,681 | mixed-A | 7.55 [7.52,7.59] | 7.54 [7.50,7.56] | 61.10 [58.21,61.18] | 107.14 [106.74,107.27] |
| 32,681 | q5-g64 | 8.49 [8.45,8.99] | 8.49 [8.47,8.49] | 51.75 [51.61,51.89] | 87.60 [87.17,87.64] |
| 32,681 | Basalt | 6.82 [6.80,6.84] | 6.82 [6.78,6.84] | 50.32 [50.16,50.39] | 81.98 [79.01,82.35] |
| 64,981 | best-medium | 18.95 [18.87,18.99] | 19.01 [18.89,19.02] | 63.64 [63.60,63.76] | 104.62 [104.56,104.63] |
| 64,981 | mixed-A | 19.92 [19.90,19.94] | 19.91 [19.86,19.93] | 57.27 [57.16,57.29] | 90.13 [90.07,90.26] |
| 64,981 | q5-g64 | 21.77 [21.77,21.80] | 21.78 [21.76,21.81] | 48.79 [48.77,48.82] | 76.16 [76.16,76.16] |
| 64,981 | Basalt | 20.11 [20.09,20.17] | 20.10 [20.07,20.13] | 43.59 [43.56,43.59] | 64.32 [63.55,64.33] |
| 130,481 | best-medium | 58.41 [57.55,58.64] | 58.54 [58.17,59.08] | 55.98 [55.35,56.15] | 76.03 [73.75,76.06] |
| 130,481 | mixed-A | 61.70 [59.92,61.92] | 60.87 [60.07,61.13] | 49.14 [48.97,50.65] | 68.97 [68.04,69.07] |
| 130,481 | q5-g64 | 63.85 [63.68,64.33] | 63.75 [63.70,65.93] | 43.47 [42.50,43.88] | 61.67 [59.87,61.84] |
| 130,481 | Basalt | 68.64 [67.22,69.23] | 68.44 [67.03,69.09] | 33.73 [33.65,35.07] | 45.17 [43.59,45.27] |

Wire TTFT is client send → first nonempty content/reasoning delta. Wire TG is
`(actual output − 1)/(last visible delta − first visible delta)`; SSE buffering and speculative
multi-token bursts can bias that boundary. **No native PP ratio crosses engines:** Infernix's
CUDA prefill interval covers uploads/text layers before head/first decode; Basalt `read_prompt`
ends before the first decode window and times n−1 conditioning positions. Native TG denominators
also differ (Infernix 511 intervals, Basalt 512/full-window wall time); they remain separate.

At 32k the original mode precedence was imperfect (Basalt spec-first and mixed-A off-first in
all rounds). Three added reversed-pair starts per cell balance those original pairs, but are a
**later sequential block**, not randomization or removal of time/thermal confounding:

| 32,681 input | Original wire TG off / spec | Reversal wire TG off / spec |
| --- | --- | --- |
| best-medium | 68.33 / 118.28 | 68.32 / 118.67 |
| mixed-A | 61.09 / 107.04 | 61.12 / 107.22 |
| q5-g64 | 51.69 / 87.57 | 51.82 / 87.63 |
| Basalt | 50.27 / 81.81 | 50.38 / 82.14 |

Ranges, TTFT block splits and outliers are retained in the full tables; these are not equivalence
intervals. Later lengths alternate each artifact's mode precedence. A 131k preflight paused after
two best-medium observations on transient process/context enumeration; resume retained those two
and ran only unstarted cells. **The user reports no active overlays or VRAM applications.**
Process-name snapshots did not prove GPU activity or interference; no slowdown is attributed to
them. The schedule gap remains a limitation. The historical warmed-cache Basalt 4k TTFT is excluded
in its older sweep and is not pooled with these independently fresh-prefix observations.

### Memory and bounded capacity, not maxima or quality

At 131,072 reservation, observed whole-device peak MiB off / spec was best-medium
**26,238–26,247 / 26,713–26,864**, mixed-A **27,141 / 27,607**, q5-g64
**29,475 / 29,943**, Basalt **28,809 / 29,283**. Host process-tree peak RSS was
about 2.24–2.29 GiB for Infernix and 3.68 GiB for Basalt (RSS is not unique physical weight
residency; private bytes are not resident RAM). Full ready/peak/process/WDDM tables are linked above.
Native placement, WDDM dedicated/shared and free-VRAM observations are residency-consistent:
**no unplanned spill observed**, not eviction-free proof. Eviction/global system-commit counters
were not sampled. Ready/request Shared Usage stays108MiB /2764MiB respectively; it cannot be
subtracted from source bytes to attribute allocations. Samples every 0.565–0.740 s can miss spikes;
clocks/temperatures vary and reach83.39°C, not matched thermal states or energy measurements.

| Capacity-only requested context | best-medium off / d2 | mixed-A off / d2 | q5-g64 off / d2 | Basalt off / cap7 |
| ---: | --- | --- | --- | --- |
| 163,840 | ready / ready | ready / ready | ready / refused | ready / ready |
| 196,608 | ready / ready | ready / ready | refused / refused | ready / ready |

Exactly **16 starts:13 ready,3 native budget refusals; zero application requests** at these rungs.
Settings/headroom were unchanged, no force-fit flag. Every artifact/mode exercised only
**130,481 input +512 output =130,993 positions**, with131,072 capacity. Higher readiness is
not exercised context, maximum capacity, long-context no-spill qualification or fidelity.
This prefix-disabled one-lane route does not override prefix-enabled/other-desktop fit results.

Exact Q5 refusal planner bytes (required Engine runtime reservation / available after weights):
**163,840 d2:9,768,115,968 /9,576,963,072**;
**196,608 off:11,119,721,472 /10,063,769,088**;
**196,608 d2:11,120,785,152 /9,576,963,072**. The legacy raw refusal screen missed this
native wording; nonzero exits/raw fields were kept. Derived classification reads required>available;
no refusal was retried or hidden.

### Short controlled fidelity is a different experiment

Full-vocabulary **KL(reference‖candidate)**, MTP off, explicit frozen IDs (no chat rendering).
Reference is **our unquantized BF16 GGUF/libllama**, not Google ground truth:61,413,189,984 B,
SHA-256 `3dce1b2b111a2c8494a238a212421c56c416144edd13b2822f05eea759cb44b9`.
Producer SHA-256 `6ac468c5557aa73e5d4ec13bc1601ba345b14570e0b2987024540cd21e9dfaba`,
llama.cpp source `7f106b545`; scorer SHA-256
`871e4ca56d0c20a2e02aed69c18801849c91a703f4f0748b7837fc9e92f3917a`.
Source declares F16 reference KV; runtime observed-cache fields are null, and copied FP8 protocol
labels are not storage witnesses. Frozen EN47/RP-dev/fresh72 instruments have
13,728/25,491/22,877 positions,47/84/72 windows and12/42/36 stream/thread clusters.
Full tables retain 95% cluster-bootstrap intervals (4,000 resamples, seed2026113005).

Pass A requests Infernix BF16 global KV/ring/QK, Basalt `--kv fp16`; pass B requests Infernix
FP8 global KV/ring/QK, Basalt `--kv fp8`. Q5 prefill remains `int8-g64` on mixed-A/q5.
**Pass B is not the serving table's q5 BF16-ring arm.** Pass A controls cache requests as far as
possible; value-only versus K+V, attention, projections and logit arithmetic remain unmatched.

| Artifact | EN47 KL A / B | RP-dev KL A / B | fresh72 KL A / B |
| --- | --- | --- | --- |
| best-medium | 0.09275 /0.09431 | 0.05568 /0.05832 | 0.05601 /0.05760 |
| mixed-A | 0.06379 /0.06616 | 0.04029 /0.04266 | 0.03917 /0.04166 |
| q5-g64 | 0.02863 /0.03471 | 0.01629 /0.01903 | 0.01655 /0.01891 |
| Basalt, native incremental schedule | 0.05750 /0.06226 | 0.03615 /0.04058 | 0.03537 /0.03928 |

**There is no clean cross-engine numeric fidelity ranking here.** Basalt's native incremental
teacher-forcing gate differs from the wide/batched reference and Infernix schedule.
On best-medium/EN47 alone, switching wide to incremental gives KL(A0‖A5)
**0.01807 [0.01487,0.02162]**; that is neither a bound nor a correction for Basalt.
Within Infernix, q5-g64 is closer than mixed-A than best-medium on these instruments;
this is combined numerical fidelity, not weight-only error or human/RP preference.
Q8-vs-BF16 KL is0.00251/0.00135/0.00128 on the same short positions and is **never subtracted**.
Pass B's increased KL is resolved on RP/fresh for every Infernix tier and on EN47 only for Q5;
Basalt's fp8−fp16 increment is0.00392–0.00476, with all three intervals excluding zero.
Lower target PPL is not synonymous with closer distributions.

The normalization gate was amended from1e−6 to1e−4 under the pre-existing derivation rule after
Basalt mass residuals near1.08e−6; no rows were renormalized, filtered or changed. Failed minimum-
context and normalization attempts remain in receipts. This bounds admitted row mass, not oracle
correctness. The independent tiny/sliding-boundary controls do not establish a general masking oracle.
BF16 fidelity at65k/131k is still deferred, not proven impossible on this host.

### 131k Q8 extension and general-use adverse results

The separate extension cost **2.10 GPU-h**:4 packed two-thread windows,4,096 tail positions.
**KL(Q8‖arm), not BF16**, at131,072 is best-medium **0.11982**, mixed-A **0.09794**,
q5-g64 **0.04853**. Four dependent windows, exact4/4 sign-test p=0.125: exploratory,
instrument-local intervals, **not population significance**. The1,024-row retention margin checks
eviction geometry, not wide attention/masking correctness; there is no per-131k mask oracle.
These are unrelated forum threads packed together with the chat prefix65k from scored text,
not coherent RP, retrieval ability or human quality. Basalt fidelity at131k is absent.
On identical target IDs, the Q8 reference predicts **worse** at131k than65k (+0.10429 nats);
Q5's ΔKL is+0.00604 (window interval positive), mixed-A+0.01010 and best-medium+0.01552
have window intervals spanning zero. Extra context is not demonstrated quality improvement.

The separate general-use spot check made **94 real requests /0.234630 GPU-h**,8 starts;
all80 base answers naturally stopped, no caps/empty base finals/transport errors, but loop health
was uninstrumented. Frozen mechanical successes conceal **16/16 fenced JSON** (strict JSON0/16),
**16/16 fenced functions** (function-only0/16), and **all8 thinking-off functions failing adjacency
and mutating input**. Thinking-on adjacency/nonmutation each pass6/8, jointly5/8.
Infernix's six native tool calls and follow-ups passed; Basalt's two requests were supported but
**failed** with tool-boundary markers inside arguments and finish`stop` instead of`tool_calls`;
no repaired or invented follow-up. Cause was not isolated; this is not broad tool incapability.
Greedy off/d2 texts differed on chat for all three Infernix tiers and some other tasks; Basalt
off/cap7 texts matched here, not an equivalence proof. Native runtime token-ID equality remains
unobserved; CPU reconstruction/count agreement is weaker evidence, with a three-token
thinking-on template difference. These tiny formatting/coding/tool observations are not a
general capability ranking and do not override the operator's RP priority.

Generated 31B profiles currently use **d2**, except `memory-16gb` and GUI automatic depth **d1**.
The separate C-M2 sampled RP screen's d2 median gains (+3.22% at117,023–117,042 inputs,
+9.73% at32,658–32,701) are descriptive under one seed/three scenes and varying lengths/prefix
paths, not population inference, distribution equivalence or human-quality evidence. Same-artifact,
same-build, intended-serving-route d2 distribution/fidelity qualification remains open. No new
CLI, optimization, profile change, GPU run or default promotion follows from this publication.
