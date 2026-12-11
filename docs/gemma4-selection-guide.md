# Gemma 4 31B: choose a card, build and serving policy

Status: 2026-11-30. This guide covers **31B dense BF16 fine-tunes**, text only, not an implemented 26B-A4B route. A conversion recipe, runtime profile and qualification result are separate decisions. `best-medium` remains the existing general medium **conversion** default; this does not establish general-task quality or an optimal serving policy. `best-small` remains the recommended smaller Q4. Compatible global-FP8 roleplay builder/profile/generated-launcher routes default to FP8 sliding storage; explicit BF16 storage wins. Bundled quality/balanced/context recommendations are labels resolved to preset + profile + flags (`--list-presets`), not new CLI profiles. The [native model reference](maintainer/gemma4-model.md) owns architecture, representations, cache/MTP lifecycle and the pinned Basalt implementation comparison; [benchmark evidence](maintainer/gemma4-benchmarks.md) owns results and next qualification gates.

## Capability is per family, not per executable

Source-checked at infernix `da4f752a` (2026-11-30). “Supported” means the native path exists,
not that every checkpoint, task, precision choice or card is qualified. Optional components must be
present in the artifact and explicitly enabled. Audio inference is not advertised by these rows;
server-side PDF/image acquisition is not a separate model modality.

| Family / actual backend | Text and drafting | Runtime media | Limits relevant to a Gemma reader |
|---|---|---|---|
| Gemma 4 **31B dense**, `gemma4` | Generation, causal scoring; separate assistant MTP, one lane | **Images** with a vision-carrying artifact and `--vision` ([Gemma 4 image input](gemma4-vision.md)); video/audio refused | Without `--vision` (the default) images are refused. No native Gemma NVFP4, host-weight route, runtime LoRA/ablation, lossless route or disk prefix persistence |
| Gemma 4 **26B-A4B** | **Planning only**, not a loadable MoE model | No runtime route | Needs router, parallel dense+expert GeGLU, geometry/format/load/execution integration; shared Qwen MoE infrastructure is not Gemma support |
| Qwen3.5 dense (including supported Qwen3.6/3.8 27B instances), `qwen3_5` | Native text; bundled MTP/DFlash/DFlash2, supported DSpine companion | Image/video with compatible vision component and `--vision` | Not every published artifact includes every drafter/tower; family/config checks apply |
| Qwen3.5 MoE (35B-A3B / 122B-A10B instances), `qwen3_5` | Native text/MTP and compatible bundled drafters | Image/video with matching component | Resident/offloaded expert routes and artifact-specific support differ; 122B guide owns its host/SSD requirements |
| Qwen3.8-Flash-Next, `qwen4_exp` | Native text; MTP or external DFlash2 | Image/video through shared Qwen frontend, compatible tower and `--vision` | Host/SSD expert tiers, n-gram volume and interleaved M-RoPE constraints; no transfer to dense Gemma |
| Inkling 2 Mini, `inkling2_loop` | Native text; DSpark or DFlash2 companion | **Images** with tower/`--vision`, optional tower offload; **video refused** | Its looped model, relative-bias attention and expert precision are not Gemma's |

Source: [architecture registry](../src/models/registry.cpp), config loaders
[Gemma](../src/models/gemma4/config.cpp), [Qwen](../src/models/qwen3_5/config.cpp),
[Flash-Next](../src/models/qwen4_exp/config.cpp), [Inkling](../src/models/inkling2/config.cpp);
[shared Flash frontend binding](../src/models/qwen4_exp/program/program.h),
[Qwen media frontend](../src/models/qwen3_5/frontend/frontend.cpp),
[Inkling image-only gate](../src/models/inkling2/frontend/frontend.cpp) and
[Gemma text-only gate](../src/models/gemma4/frontend/frontend.cpp).

## Existing general-use start, not a new qualified default

The converter accepts an instruction checkpoint as well as a roleplay fine-tune.
The [BF16 build workflow below](#bf16-fine-tune-to-supported-artifact) already supplies the practical
`best-medium` general conversion start, prerequisite environments, own-model calibration, fresh directories,
preflight/plan and verification commands. The full [preset table](weight-conversion.md#gemma-4-31b-builder-presets-and-the-self-contained-workflow)
also includes `best-small`, `q5-g64`, `q4q5-mixed-a`, `q4q5-cm2`, IQ3_XS/XXS, all four research labels,
and uncalibrated smoke-only `draft`. These are conversion recipes, not task-success certifications.
Do not build a general recommendation by transplanting diode/C-M2 measurements to a new source.

After converting/verifying, this existing launcher interface gives an **explicit general-task baseline**
on the artifact you actually built (replace the paths; run from this checkout):

```text
python -m tools.convert.gemma4_build launcher --artifact "<artifact.ninfer>" --serve "<absolute-serve>" --out "<camp>/serve-general-baseline.cmd" --profile default --context auto --host 127.0.0.1 --port 8001 --alias gemma4-general --gemma4-qk bf16 --gemma4-sliding-kv bf16 --gemma4-q5-prefill a16 --no-mtp
```

Run that CMD, inspect startup and `http://127.0.0.1:8001/v1/models`, and use the
[Chat API](serving.md) at `/v1/chat/completions` with `model: gemma4-general` and explicit
`max_tokens`, `enable_thinking` and sampler/seed for a bounded request. The generated command accepts any
model name unless `--model-match exact` is chosen. No request was executed for this documentation.
The builder's default host is otherwise **0.0.0.0**; loopback above is deliberate.

This is a reproducible control, **not a newly promoted profile**: no MTP isolates target behavior;
generate a separate launcher without `--no-mtp` for the existing d2 profile route (or explicitly
select `--draft-tokens 1` as the d1 control) and compare complete answers.
BF16 QK/ring avoids the measured roleplay-specific FP8 choices but global KV remains scaled FP8.
`a16` preserves stored Uses: `best-medium` Q4 still permits W4A8; it does not force A16 across the artifact.
For a native-Q5 A16Only build it preserves Q5 A16. A whole-artifact A16 requirement needs the documented
lower-level A16Only conversion, not a Q5 flag applied to Q4/GGUF.
No general instruction/chat, structured/tool, coding/factual or general long-context fidelity campaign
has qualified these choices. Keep task scores separate from own-reference numerical KL and capacity.
The [durable qualification handoff](maintainer/gemma4-benchmarks.md#next-experiments-and-general-qualification-handoff)
specifies the official-Google comparison track and its prerequisites.

## Profiles and override precedence

All six implemented launcher profiles are below. Defaults assume global FP8 KV, BF16 logits,
concurrency1, host-prefix budget8192 MiB, MTP d2 when the artifact contains an assistant (`memory-16gb`
stays d1); `--no-mtp` disables loading/using it. Ring storage is independent of QK compute. The 2026-12-01
candidate-local Gate 1 re-run passed for d1/d2/d5, so **d2 is the default on every 31B MTP profile except
`memory-16gb`** (tooling ledger C18), and since the operator's 2026-12-11 decision also on every 26B `dc26b-*`
profile (ledger DC30: resident 32 GB, 16 GB-emulated frames and 262k qualification all measured d2 >= d1 with
identical generated ids and no fit change; final frozen qualification is still pending); it is a throughput
choice with no fidelity claim. An explicit `--draft-tokens 1` restores the d1 control everywhere.
The GUI's own automatic Gemma depth remains d1; explicit overrides win. A d2 round can
commit three outputs (two accepted drafts plus a bonus), not a fixed two-token block.

| Profile | Context / chunk / headroom MiB | Sliding / global storage | Q5 prefill / special behavior |
|---|---|---|---|
| `default` |131072 / auto /1024 | Follows global KV / ordinary K+V | `a16` preserves Uses; top-k inherited from artifact; no roleplay budget flags |
| `memory-16gb` |auto /128 /64 | FP8 / key-only FP8 **required** | `a16`; d1 or MTP off, automatic MTP-off fit fallback; BF16 logits/global FP8 enforced; not a physical16GB or32k guarantee |
| `q5-quality` |auto /2048 /1024 | **BF16 pinned** / ordinary | INT8-g64; top-k64; no key-only |
| `q5-long-context` |auto /2048 /1024 | Follows global KV / ordinary | INT8-g64; top-k64; no key-only |
| `cm2-32gb` |auto /2048 /1024 | **BF16 pinned** / ordinary | INT8-g64, top-k64; thinking8192/output16384 defaults |
| `cm2-24gb` |auto /512 /64 | Follows global KV / **key-only on** | INT8-g64, top-k64; thinking8192/output16384 defaults; launcher `--no-gemma4-key-only-kv` opts out |

Resolution comes from [ServeProfile / artifact_profile](../tools/convert/gemma4_build_launcher.py)
and [builder CLI](../tools/convert/gemma4_build_cli.py), not a model-name heuristic:

1. Explicit profile/field settings win; constrained combinations are **refused**, not silently repaired.
   `memory-16gb` specifically requires key-only/global FP8/BF16 logits and d1 if MTP is on.
2. With profile omitted: `q5-g64` build selects `q5-quality`; `q4q5-cm2` build selects `cm2-32gb`;
   mixed-A/B builds keep `default` but use auto context if context is also omitted.
   Other ordinary builds retain their documented preset contract.
3. `launcher` on an existing artifact detects native Q5 trunk cells from its directory and selects
   `q5-quality`; an omitted-profile **mixed Q4/Q5** launcher instead keeps ring storage following global KV.
   Explicit `--profile q5-quality` pins BF16. Detection never selects C-M2.
4. Explicit `--context auto` overrides the historical `default`131072. Explicit positive context is never
   shrunk. Chunk-auto seeks a fitting chunk, not a smaller context. Global BF16 with an omitted
   following ring resolves BF16; FP8 QK/key-only still require global FP8 and may therefore refuse.
5. Native Engine/CLI defaults remain BF16 QK/BF16 ring and ordinary K/V, independent of builder FP8 choices.
   Engine key-only is an enable switch: omission is off, no engine negation flag.
6. Source tokenizer/generation resources are embedded; conversion uses `gemma4_fixed.jinja` unless a
   resource override is given. Runtime `--chat-template` overrides the artifact template.
   Typed request `enable_thinking` wins over template kwargs, then reasoning effort; an absent setting
   preserves the selected template's behavior. The shipped Gemma template defaults thinking on.
   Explicit sampler settings override presets; constrained output neutralizes preset penalties but
   keeps explicit ones. Identical flags across engines do not necessarily define identical sampling.
7. C-M2's **8192 thinking /16384 total output** remain the personal roleplay defaults, not general defaults.
   Request `thinking_budget`/`max_tokens` overrides server defaults; answer room and remaining context can
   lower the effective budget. Output includes reasoning, not16384 answer tokens plus8192 reasoning.
   The tighter budget is context-internal, not extra allocated KV capacity.


## Decide by usable memory, not the box label

Plan over **1.5–2.1 GiB desktop overhead**, usually **1.5–1.7 GiB**, and accept the actual free budget rather than imposing a fixed deduction. Minimum desired resident contexts are 32,768 / 65,536 / 131,072 tokens for 16 / 24 / 32 GB classes. These are requirements, not promises. Read startup and `/v1/models`; account for output tokens too.

| Card class | Practical starting point | Qualification and tradeoff |
|---|---|---|
| 16 GB, e.g. RTX 5070 Ti / 5080 | Bundled: balanced = `forum-iq3-16gb --assistant-encoding q4-g32` + `memory-16gb`; context = the same preset with `q4-g256`; quality = `forum-iq3-16gb-quality` (MTP off by default). For the 26B-A4B, use the generated `dc26b-16gb` profile: it uses the expert-frame tier and automatically selects cold 64/72/80. Research-only labels, measured on the diode finetune. Public fallback: `iq3-xxs` plus `memory-16gb`; inspect resolved context, optionally disable MTP | F2 bundles passed explicit 32k+MTP under active ballast (dedicated peaks 13,815.95 / 13,791.95 MiB, g32 / g256); fresh-superiority unresolved, historical <0.85 gates still failed. The public XXS recipe **did not meet 32k with the registered 64 MiB margin**. IQ3_XS and Q4/Q5 do not solve this envelope. Standard RTX 5070 is not a 16 GB example. Auto-cold 16 GB starts were ballast-emulated: 131k picked cold 64 without vision / 72 with vision; 262k picked 72 without vision / 80 with vision at chunk 2048. At 262k with vision, cold 64 plus the offloaded tower leaves only 174 MiB at chunk 2048; the plan overestimates post-startup free memory by about 0.1 GiB, and the text pick flips 72/80 within ±250 MiB. |
| 24 GB, including laptop class | `best-small` context-first or `best-medium` balanced, ordinary FP8 global KV/FP8 ring, chunk512 | Current medium plans span 94,400→80,256 MTP tokens across 1.5→2.1 GiB overhead. Mixed-A ordinary FP8-ring plans reach 64k only at 1.5/1.7 GiB (73,728/68,992; below 64k at 1.9/2.1: 64,256 / 59,584), and its BF16 ring reaches it at none of the four overheads (60,736 / 56,000 / 51,264 / 46,528), so mixed-A launchers keep the FP8 ring (measured FP8-ring KL cost on the retained chunk-128 R4 route: +4.2 % to +7.8 %, all resolved; 65k shard0 +2.9 % resolved, shard1 unresolved). Q5 does not reach 64k. Plans are not real starts or laptop qualification; key-only remains a separate explicit trade, except that the opt-in C-M2 `cm2-24gb` profile enables it by default on this class (`--no-gemma4-key-only-kv` opts out). **Separate 26B-A4B profile:** operator-approved `dc26b-24gb` uses key-only global FP8 KV/BF16 ring and chunk2048 at explicit contexts; above 131,072 it also sets `--embedding-host` (operator, 2026-12-10). Its 262,144 fit was ballast-emulated, not a physical 24 GB or laptop qualification. Branch starts on mix-d: text PP/TG/free 2,780/97.5/2,038 MiB; Q8 vision-grafted PP/TG/free 2,790/97.2/1,229 MiB; both exited 0 after 262,015 prompt tokens. Vision was enabled in the second start, but its prompt had no image. |
| 32 GB desktop | `best-medium`, ordinary FP8 global KV/FP8 ring, chunk2048, current generated-profile **MTP d2** (C18). The capacity/ring measurements in this row remain the historical **d1** runs, not d2 remeasurements; see [depth guidance](#draft-depth-guidance-closeout-2026-12-01). | Current study starts resolved 131,072 for Q4/IQ3/mixed-A with either ring. Q5 ordinary-FP8-ring 131k at overhead through 1.9 GiB is derived sizing (BF16 ring: only about 1.5 GiB or less); real Q5 starts did not reach 131k: FP8 ring 101,632-104,128 (adoption study) and 112,768 (lower-free-budget paired-study start), BF16 ring 98,688 (the `q5-quality` fidelity launcher), 87,616-89,216 (adoption) and 99,200. The `q5-quality` BF16-ring pin therefore costs Q5 capacity on this card. Inspect actual startup instead of promising 131k or adding key-only implicitly. |

**16 GB and the 26B-A4B (`dc26b-16gb`, ballast-emulated only).** The routed experts of the 26B-A4B alone exceed a 16 GB card, so that launcher profile runs the expert-frame tier with the embedding in pinned RAM and lets the engine choose how many experts to offload: it emits `--gemma4-prefill-cold auto:<shipped lists>` and, at startup, takes the fewest offloaded experts (cold 64, else 72, else 80 of 128 per layer; about 3 % less decode speed per step) that leave 1 GiB of free VRAM at chunk 2048 above 131,072 tokens, else 500 MiB, at your context and with the vision tower resident or offloaded. `--plan` and the startup log report the choice. An explicit `--gemma4-prefill-cold FILE` with its frames replaces it ([cli.md](cli.md)).

Only the **AM4/DDR4/PCIe4 x16 RTX 5090 Windows desktop** was measured. Historical smaller-card starts used active ballast; current card-range rows are plans/derived sizing, not physical smaller-card fits or speed. Neither laptop speed nor Linux is measured. The old fixed usable budgets 22,509 /14,357 /29,473 MiB for 24 /16 /32 GB correspond to 1.9 GiB overhead and are historical anchors, not required current budgets. Actual WDDM availability and other applications govern.

**C-M2 (`q4q5-cm2`, opt-in; launcher profiles `cm2-32gb` / `cm2-24gb`; [details](weight-conversion.md#builder-preset-q4q5-cm2-opt-in-not-the-default-and-its-launcher-profiles)).** The generated commands carry the roleplay thinking defaults: `--default-thinking-budget 8192` (the measured default-request band is 600-1,400 thinking tokens; 8192 leaves headroom for heavy world-building reasoning) and `--default-max-tokens 16384` — both per-request overridable, the answer room lowers the budget where the output limit leaves less, and neither changes the capacity plans. 32 GB: the retained generated `cm2-32gb` command (BF16 sliding ring pinned, FP8 QK, INT8-g64 Q5 prefill, **MTP d1 at measurement; current emitter d2**, chunk 2048, auto context) started at 131,072 tokens on the measured desktop with six `serve-check` probes passing; the BF16 ring costs this tier no context there, while the FP8 ring costs C-M2 +2.1 % (65k) to +6.7 % (EN47) KL. 24 GB (**ballast-emulated on a 32 GB card, not a physical card**): the generated `cm2-24gb` command emits key-only global KV, which resolves 78,016 / 67,136 / 56,320 tokens at 1.5 / 1.9 / 2.1 GiB overhead and is what holds **65,536 with MTP d1 at ≤ 1.9 GiB** (it halves the global KV plane: 1,290 MiB at 65,536); with `--no-gemma4-key-only-kv` the same profile resolves 42,496 / 39,552 / 36,608 / 30,656 at 1.5 / 1.7 / 1.9 / 2.1 GiB (FP8 KV, FP8 ring, MTP d1) — **never 65,536**, not even with MTP off (53,248 at 1.5 GiB). The 65k quality cost of the lever is **measured as none**: KONLY − ORD −0.00114 KL [−0.00248, −0.00028] window, ratio 0.9816, 12/16 windows lower, resolved (16 windows/16 threads; tooling ledger C14); short-context quality on C-M2 was also no cost (fresh 0.9758 [0.9517, 0.9993], RP-dev unresolved). Unmeasured: context beyond 65,536 (unreachable on 24 GB with this profile anyway), human-rated roleplay, a physical card. When 24 GB must hold 65k prefer `best-medium` (wave-1 ballast start 71.2k; plans 80-94k, which overstate real emulated starts by ≈ 14.5k tokens for C-M2 and mixed-A). 16 GB: not possible. Quality and speed (2026-11-30 follow-up): the untouched-confirmation contrast is **confirmed** (new 36-stream draw, C-M2/mixed-A 0.7850 [0.7598, 0.8109]); clean 3-cold-start timing gives decode 94.9 / 91.0 / 76.4 tok/s at 1k / 16k / 64.5k prompts vs best-medium 114.9 / 115.2 / 89.9 (≈ −15 to −26 %) and mixed-A 107.3 / 97.4 / 81.1 (≈ −6 to −12 %), with completed-only MTP acceptance 0.7709 [0.7637, 0.7779] vs best-medium 0.7436 — no measured acceptance penalty.

**Sampled roleplay depth screen (2026-12-01).** On C-M2 at 131,072 configured capacity with a
117,023-117,042-token prompt (T 1.0 / top-p 0.95 / top-k 64 / min-p 0 / seed 20261201, 8,192 thinking
budget, 12,288 output cap, three adult-roleplay continuations, three fresh starts), d2 decoded **66.01 vs
d1 63.95 tok/s (+3.22 %, every matched start higher)**; at 65,536 capacity with a 32,658-32,701 prompt it
decoded **92.61 vs 84.40 (+9.73 %)**. All 54 completions were natural stops with non-empty answers and every
cell was spill-free. The screen is **descriptive, not inferential non-inferiority**, and sampled text was
not byte-identical across prefix-reuse paths; that descriptive screen alone changed no default. The later
candidate-local re-run supported the existing **d2 default on five generated profiles**;
`memory-16gb` and GUI automatic depth stay d1 (C18). d3's long-context first start was
below d1; its medians 65.95/91.50 did not beat d2. No sampled d3 recommendation follows.
Full result: tooling ledger C16 and [counter/qualification limits below](#draft-depth-guidance-closeout-2026-12-01).

**d2 qualification for a 31B-wide default (2026-12-01; adopted after the C18 screen fix).** The separate correctness/memory/tier
confirmation [C15/C16 named](https://github.com/nmorgowicz-org/llama-local-tooling/blob/research/tooling-reorganization/docs/plans/20261201-gemma4-d2-qualification.md)
ran the existing MTP tests with d2 arms, `--plan` on all six profiles, a 24 GB-emulated `cm2-24gb` start,
and sampled 32k cells on mixed-A and q5-g64. **Gate 1 did not pass:** the real-test executable exited 1
because its **d1 reference arm** failed one prompt's near-tie envelope (plain gap 0.4375 against 0.125
measured winner drift); the d2 arm passed all five greedy prompts, its column/argmax checks and the
transaction/accounting/resume target, and the CPU units passed. **Gate 2 passed:** d2 costs exactly
**526,336 B (514 KiB)** more than d1 on every profile with the same `kv_tokens`, and the emulated 24 GB
`cm2-24gb` d2 start held fixed **65,536** tokens (peak 30,472 MiB, natural stop, spill-free). **Gate 3
passed descriptively:** at a 32,658-32,701-token prompt and 65,536 capacity, mixed-A (FP8 ring, A16) read
**103.90 vs 92.98 tok/s (+11.74 %)** and q5-g64 (BF16 ring, A16) **79.89 vs 73.01 (+9.41 %)**, every
matched scene higher, all sanity gates passing, peaks 24,919 / 27,263 MiB. At the time the registered rule
required all three gates, so **d2 was not adopted and `--draft-tokens 1` remained the default**. The
reopen condition (a Gate 1 rerun on a corrected screen) was then executed as ledger C18: the preregistered
candidate-local near-tie screen passed d1/d2/d5 with the suite exit 0, and **`--draft-tokens 2` is now the
profile default on five profiles; `memory-16gb` stays d1**. The Gate 2/3 numbers above are unchanged. d2 is
a throughput choice with no fidelity or distribution-correctness claim. Full numbers and the retained
invalid first Gate 3 attempt: tooling ledger C17/C18.

**Measured 32 GB long-context ceiling (2026-12-01).** A bounded-start ladder on the measured desktop (2,223 MiB used,
29,965 MiB free of 32,607), C-M2 `36fb362f…`, serve `c06625b5…`, chunk 2048, 1,024 MiB headroom, FP8 QK: **ordinary
scaled-FP8 global K+V starts at 131,072 with the BF16 ring (MTP off or d1) or FP8 ring + d1, at 163,840 only with the
FP8 ring and MTP off, and refuses 196,608**; the 163,840 start exercised 155,294 tokens. **Key-only global FP8 K starts
at the model maximum 262,144 in every BF16/FP8 ring × MTP off/d1 combination** (a discrete tested rung, not a universal
maximum for other desktops/headroom; BF16 ring + d1 ready at 29,508 MiB; exercised 253,604 of 262,144). Every refusal is `Gemma4 KV capacity cannot hold --max-context`. The lighter Google
`best-medium` reaches **196,608 with the FP8 ring and MTP off** (163,840 with d1; exercised 188,054) and refuses
229,376. **The 131,072 setting is a conservative serving choice, not the model limit.** Key-only fidelity above 65k was
measured at 131,072 (new diode-Q8 reference, 4 packed windows): KONLY − ORD **−0.00199 KL [−0.00801, +0.00206]**,
unresolved at N=4; the 65k pair is −0.00114 resolved. Key-only is therefore a real 262,144 capacity lever, but its
above-65k fidelity is bounded, not proven; fidelity at 163,840/262,144 is unmeasured. Full table, refusal logs and
limits: [32 GB ceiling study](https://github.com/nmorgowicz-org/llama-local-tooling/blob/research/tooling-reorganization/docs/plans/20261201-gemma4-longcontext-ceiling.md).

## Draft-depth guidance closeout (2026-12-01)

Keep the existing generated-profile d2 for personal C-M2 RP/prose; no default changes here.
Do not transfer a Google-source greedy result to a finetune or sampled thinking-on use:

| Artifact / measured regime | Actual prompt / configured capacity | d1 / d2 / d3 decode tok/s |
| --- | --- | --- |
| Official Google best-medium; greedy, thinking off, repeated prose | 4,093 /65,536 | 115.69 /135.57 /150.12 |
| Same Google instrument | 32,743 /65,536 | 105.07 /120.22 /121.53 |
| Same Google instrument | 64,483 /65,536 | 90.52 /101.80 /101.40 |
| C-M2 finetune; greedy, thinking off, repeated prose | 130,033 /131,072 | 65.29 /68.35 /65.78 |
| C-M2; sampled thinking-on synthetic RP | 117,023–117,042 /131,072 | 63.95 /66.01 /65.95 |
| Same sampled RP instrument | 32,658–32,701 /65,536 | 84.40 /92.61 /91.50 |

These are descriptive three-start medians, not confidence intervals, inferential
non-inferiority or human-quality results. Google d3 led at the two shorter measured
prompts; d2/d3 overlapped at64,483. This supports an explicit d3 option for those Google
greedy rows, **not a universal ≤32k or RP recommendation**. C-M2 d2 gains were +4.69%
greedy and +3.22%/+9.73% sampled over d1; d3's first long-context sampled start lost
to d1. C-M2 greedy d2/d5 ran in a later lease/subset, not simultaneous matched pairs.
The repeated prose, synthetic scenes, one sampled seed, prefix-state/output-length
variation and single Windows5090 remain the limits; acceptance is not quality.

Use **realised drafts/round D/R**, **accepted drafts/issued drafts A/D**, and
counter-derived target rows per committed decode output **(D+R+F)/Q**, where
Q=sum(completion_tokens−1), including thinking/stop tokens but excluding each
request's prefill-produced first output. Include the anchor verification row and
one-row fallbacks F; do not divide by accepted drafts alone or assume d2 commits two.
At C-M2 greedy130,033: d1/d2/d3 D/R=1.0000/2.0000/2.9951,
A/D=0.7288/0.6184/0.5025, rows/output=1.1566/1.3405/1.5949.
At sampled117k: D/R=1/2/3, A/D=0.6797/0.5514/0.4798,
rows/output=1.1910/1.4284/1.6417. Thus d2's faster decode is **not fewer
target rows/output**. Terminal prefixes can omit the correction/bonus, so R+A+F
is not universally Q. These are inferred token-rows, not profiler work or causal attribution.

The corrected C18 Gate1 was C-M2/native test build/BF16 KV+QK/five prompts/128 outputs,
not the approved FP8-serving binary. Its sampled frequency probe was off/d5, not d2.
The candidate-local greedy screen allows bounded first-divergence changes, not exact
plain-decode equivalence. The fresh
[Google general-use battery](https://github.com/nmorgowicz-org/llama-local-tooling/blob/research/tooling-reorganization/docs/plans/20261201-google31b-general-use-battery.md#mtp-identity-and-manual-chat-reading)
also observed greedy off/d2 text differences (P2 on all three Infernix artifacts;
thinking-on P1/P4 finals differ). This limits lossless/exact-text claims; it is not
a causal quality-loss finding, sampled-distribution qualification or an RP-default veto.
Same-artifact/build/route distribution/fidelity at the intended sampler/context remains
unqualified. No acceptance, artifact-transfer, population or human-preference claim follows.
Raw pooled counts, denominators and retained unknowns:
[greedy closeout](https://github.com/nmorgowicz-org/llama-local-tooling/blob/research/tooling-reorganization/docs/plans/20261201-gemma4-mtp-draft-depth.md#cpu-only-guidance-closeout-2026-12-01),
[sampled closeout](https://github.com/nmorgowicz-org/llama-local-tooling/blob/research/tooling-reorganization/docs/plans/20261201-gemma4-draft-depth-roleplay.md#cpu-only-accounting-and-guidance-closeout-2026-12-01)
and [maintainer accounting](maintainer/gemma4-benchmarks.md#draft-depth-accounting-closeout-2026-12-01).

**Research presets, now reproducible from any BF16 fine-tune** (still research-only labels, measured on the diode
finetune, never defaults): `forum-iq3-16gb` is the measured F2 recipe — the balanced32k bundle uses
`--assistant-encoding q4-g32`, the smallest/context bundle `q4-g256`; both passed explicit 32k+MTP under ballast.
`forum-iq3-16gb-quality` is F1 (launcher without MTP, explicit `--spec mtp --draft-tokens 1 --allow-shared-memory`
override launcher beside it). `q4q5-mixed-b` is the measured higher-fidelity mixed candidate (fresh KL 0.62x
best-medium). All three require your **own** calibration: the forum presets build their imatrix from the pinned
forum roleplay corpus of your own model (`--rp-raw` from `roleplay_heldout fetch` plus `--rp-against` evaluation
texts; `--calibration-text` is refused), and mixed-B runs two GPTQ passes on your own Hessians. Supplying forum
calibration to plain `iq3-xxs` does **not** reproduce F2: the allocation and the tied `q4_g32` vocabulary are part
of the preset.

## What the supported recipes buy

| Builder preset | Measured diode native bytes including assistant | Use |
|---|---:|---|
| `iq3-xxs` | 13,019,175,940 | Smallest public recipe, highest fidelity cost here |
| `iq3-xxs-feedback` (research-only, measured on the diode finetune at XXS bytes) | 13,019,175,940 planned (same bytes as `iq3-xxs`) | The registered X5 Hessian-feedback recipe at XXS bytes: measured KL ratios 0.44-0.53 of deployed XXS, confirmed at the historical strength on an untouched confirmation draw; needs the research tooling checkout and a GPU lease; imatrix defaults to the campaign-measured generic templated corpus, the roleplay option is an unmeasured stack |
| `iq3-xs` | 13,902,732,292 | Intermediate size; not a resident32k solution for the 16 GB envelope |
| `best-small` | 16,852,045,060 | Context/size-first Q4 |
| `best-medium` | 18,405,559,556 | General medium baseline |
| `q4q5-mixed-a` | 19,344,788,484 | Q5 attention output/down, Q4 elsewhere; better measured roleplay KL at extra bytes/decode cost |
| `q4q5-cm2` (opt-in, measured on the diode finetune) | 19,946,556,420 | Mixed-A plus Q5 `qkv`/`gate_up` in layers 20-39: measured roleplay KL 0.79-0.83x mixed-A (untouched confirmation draw 0.7850, confirmed) and 0.57-0.59x best-medium, at +0.60 GB over mixed-A; decode 15-26 % slower than best-medium with no measured MTP-acceptance penalty; needs 32 GB (16 GB cannot hold its weights) |
| `q5-g64` | 21,151,124,484 | Higher-fidelity weight tier; INT8-g64 prefill is the Q5 profile balance |
| `q4q5-mixed-b` (research-only) | 20,139,576,324 | Q5 `gate_up` all layers + `down` 20-59; measured fresh roleplay KL 0.6196 [0.6061, 0.6324] of best-medium; two GPTQ passes |
| `forum-iq3-16gb` (research-only) | 12,630,891,524 (FP8 assistant); 12,431,956,996 (q4-g32); 12,407,184,388 (q4-g256) | The measured F2 16 GB recipe: forum roleplay imatrix of your own model, pinned allocation, tied q4_g32 vocabulary |
| `forum-iq3-16gb-quality` (research-only) | 13,173,652,484 planned (measured artifact +4,096 B) | The measured F1 16 GB recipe; launcher MTP-off, explicit override launcher beside it |

Sizes belong to one fine-tune, not guaranteed output sizes. KL against the model's **own Q8** measures numerical fidelity, not human roleplay quality. Do not average short and long instruments or infer PPL from KL. Sparse/missing PPL is unmeasured.

**Hessian-feedback IQ recipe (research tool; preset `iq3-xxs-feedback`).** The research tool (`llama-local-tooling` `converter/gguf/iq_hessian_feedback.py`) applies iterative Hessian error feedback while solving existing IQ blocks; on the diode finetune it produced an IQ3_XXS-tier candidate at **exactly the same encoded bytes** as the deployed XXS recipe (container byte-identical except projection payload bytes; no format, size or inventory drift). Measured against the deployed XXS (paired thread-cluster 95%, 4,000 resamples): RP-dev ratio 0.4388 [0.4248, 0.4551], fresh 0.4463 [0.4225, 0.4714], 65k-16 0.5263 [0.5024, 0.5502], and an untouched new short confirmation 0.4455 [0.4239, 0.4720] — confirmed at the historical <0.85 strength. The builder now exposes it as the research-only preset `iq3-xxs-feedback` (see [weight-conversion.md](weight-conversion.md): the recipe is reproducible from any BF16 fine-tune; the campaign measurement was on the diode finetune at XXS bytes with the generic templated imatrix, so the preset's roleplay-imatrix option is an unmeasured stack, and no end-to-end user-finetune qualification has run yet). Not a default; capacity anchors quoted for 16 GB are measured on the F2 allocation, not this container.

The feedback pipeline keeps **two independent calibration inputs**: generic chat-templated English for the
own-model importance matrix (or explicit `--calibration-text`), and raw forum roleplay for the FP64 Hessians.
Hessian windows reconstruct the original 17-token prefix, 495-token body and stride587 from the RP render
receipt; rendered text is never tokenized and prefixed a second time. Registration development threads are
URL/shingle-disjoint from Hessian calibration, and new confirmation excludes both. Damping stays frozen.
The Q8 metadata template remains available through feedback **and packing**, then normal staging pruning
removes it. `--keep-work` keeps the work directory, not normally pruned BF16/Q8/raw staging files.
Public end-to-end/second-finetune qualification:
[Dark Craving protocol](https://github.com/nmorgowicz-org/llama-local-tooling/blob/research/tooling-reorganization/docs/plans/20261128-dark-craving-x5-qualification.md).
Historical diode results are not measurements of a new fine-tune.


## Measured Google-source ladder (2026-12-01)

The three supported q4/q5 presets were measured on the **Google official** `gemma-4-31B-it` (the diode numbers above
are a different model and reference and are not ranked against these). Reference: llama.cpp Q8_0 of the same pinned
BF16 source, 32,635,677,024 B (8.50 bpw), SHA-256 `73fdeff5…`. Five retained corpora (EN47 13,728 positions, RP-dev
25,491, fresh72 22,877, 65k shards 0+1 16,384); paired thread-cluster bootstrap, 4,000 resamples, seed `2026113005`.

| preset | bytes | bpw | EN47 KL [95 %] | RP-dev KL [95 %] | fresh72 KL [95 %] | 65k(0+1) KL [95 %] |
| --- | ---: | ---: | --- | --- | --- | --- |
| `best-medium` | 18,405,488,900 | 4.750 | 0.09247 [0.07702, 0.10609] | 0.05695 [0.05384, 0.06027] | 0.05664 [0.05299, 0.06098] | 0.09396 [0.08679, 0.10121] |
| `q4q5-mixed-a` | 19,344,787,716 | 4.992 | 0.06452 [0.05351, 0.07479] | 0.04122 [0.03861, 0.04439] | 0.04030 [0.03754, 0.04363] | 0.07883 [0.07298, 0.08467] |
| `q5-g64` | 21,151,119,620 | 5.458 | 0.03033 [0.02592, 0.03455] | 0.01742 [0.01641, 0.01845] | 0.01698 [0.01543, 0.01912] | 0.03690 [0.03461, 0.03914] |

Every arm shares the instrument's reference cache; KL is ordered `q5-g64 < mixed-A < best-medium` on every corpus and
every paired interval excludes 0 (0/12, 0/42, 0/36 and 0/16 clusters reverse). Ratios to best-medium: mixed-A 0.6977
[0.6499, 0.7433] EN47, 0.7239 [0.6982, 0.7537] RP-dev, 0.7116 [0.6914, 0.7327] fresh72, 0.8390 [0.8173, 0.8612]
65k; q5-g64 0.3280 [0.2966, 0.3602], 0.3059 [0.2913, 0.3222], 0.2998 [0.2842, 0.3172], 0.3928 [0.3709, 0.4168].
The 65k arm KL additionally has 64-position block intervals (best-medium [0.09008, 0.09828], mixed-A [0.07517,
0.08307], q5-g64 [0.03559, 0.03835]). **No speed, serving, MTP or capacity row was measured for the new arms**; the
existing best-medium timing rows are unchanged and not re-timed. Full argv, costs, retained deviations and the absent
rows: [quality-ladder plan and results](https://github.com/nmorgowicz-org/llama-local-tooling/blob/research/tooling-reorganization/docs/plans/20261130-google31b-quality-ladder.md#results-executed-2026-11-30-2047--2026-12-01-0004-preregistered-at-e004cb34c5).
The bpw column uses the documented 31.0e9-parameter count, the same convention as the 4.75 figure above.
**Scope (2026-12-01 amendment):** these KL values are **combined numerical fidelity to this particular
Q8_0/libllama reference**, not BF16 weight-only error or human quality. Q8_0 is quantized, and the reference
writer copies stub KV/QK labels while audited current llama source defaults K/V to F16, so the reference's actual
linked cache/arithmetic is not proven; do not relabel it as FP8 or BF16 as fact. The bpw values are **nominal
whole-file ratios** against `31.0e9`, not matched codec bpw: source headers count 30,697,345,340 text / 575,743,536
vision / 469,518,596 assistant unique parameters, and `.ninfer` includes assistant/resources with different
embedding/head storage from GGUF. The bpw ordering is a storage ratio, not a fidelity proof.

Historical clean warmed65k MTP-on medians on that 5090: best-medium **3380 PP /95.0 TG**, mixed-A **3234/83.5**, mixed-B **3110/76.1** tok/s. Three cold starts per arm, Latin-square order, allocation warmups excluded,256-token caps, cache fully disabled, FP8 global KV/QK and BF16 ring, chunk2048, pre-staging frozen engine. These are throughput probes, not current-layout speed or completed-answer quality. Ranges are start-level ranges, **not confidence intervals**. Full observations, exact hashes, counters and quality intervals are in the [receipt matrix](https://github.com/nmorgowicz-org/llama-local-tooling/blob/research/tooling-reorganization/docs/GEMMA4-DECISION-MATRIX.md).

## BF16 fine-tune to supported artifact

Run from a clean infernix checkout. Preserve the full BF16 HF source/config/tokenizer read-only and use separate fresh output/work directories. Supply the **separate BF16 `google/gemma-4-31B-it-assistant` source** for MTP; a trunk GGUF cannot reconstruct it. Use a supported Blackwell server build; see [project build instructions](../README.md). The converter uses Python3.11 with torch/numpy/safetensors. GPTQ uses its separate pinned Python3.13 environment (`tools/gptq/requirements.txt`, compressed-tensors0.18.0 / LLM Compressor0.13.0).

These commands describe future conversion; they are **not CPU-only operations** and were not executed while writing this guide.

```text
python -m tools.convert.gemma4_build setup-gptq --venv .venv-gptq
python -m tools.convert.gemma4_build --preset best-medium --model "<BF16-dir>" --assistant "<assistant-dir>" --gptq-python "<gptq-python>" --out-dir "<camp>/best-medium" --work-dir "<scratch>/best-medium" --serve "<serve>" --check
python -m tools.convert.gemma4_build --preset best-medium --model "<BF16-dir>" --assistant "<assistant-dir>" --gptq-python "<gptq-python>" --out-dir "<camp>/best-medium" --work-dir "<scratch>/best-medium" --serve "<serve>" --yes
```

For `best-small` change the preset and both directories. For `q5-g64` likewise; its launcher selects `q5-quality` (INT8-g64 prefill, BF16 sliding ring pinned regardless of global KV, auto context). For mixed-A use the [documented complete command](weight-conversion.md#builder-preset-q4q5-mixed-a-supported-option-not-the-default), explicitly selecting `--gemma4-q5-prefill int8-g64`. Use explicit `--context auto` when building to avoid relying on version-specific implicit context defaults. Legacy builder-written default-profile launchers request131072 and can refuse with MTP; an explicitly requested131072 can still refuse. For an existing artifact, generate an auto-context launcher:

```text
python -m tools.convert.gemma4_build launcher --artifact "<mixed-A.ninfer>" --serve "<serve>" --out "<camp>/serve-mixed-auto.cmd" --context auto
```

Native Q5 detection selects `q5-quality` for this launcher, not a new weight conversion. A mixed Q4/Q5 artifact keeps the FP8 ring there (the BF16 pin applies to plain Q5; mixed-A at class B resolves 64,256 tokens with the FP8 ring against 51,264 with BF16 at 1.9 GiB overhead). Q4 cells retain stored A8; Q5 narrow decode stays A16. Explicit `--context` wins; explicit `--profile default` retains its historical fixed131072 unless context is overridden. Since `13356265`, mixed-A and mixed-B builds use auto context when **both profile and context are omitted**; other profiles and explicit settings retain their contracts. The implementation's CPU builder regression suite passed227/227; actual GPU `serve-check` remains pending. CPU launcher coverage is not runtime or capacity qualification.

IQ3 also needs GPU-enabled `llama-imatrix`, `llama-quantize`, their binary directory and llama.cpp source containing `convert_hf_to_gguf.py`; converter Python additionally needs gguf/transformers/sentencepiece/tokenizers, and pyarrow for default corpus export. This checkout's own `.venv` has no torch stack; use an interpreter that does, such as the llama-local-tooling `.venv`. It does **not** use GPTQ (the Q4/Q5 tiers use GPTQ Hessians of your model instead and never run `llama-imatrix`). The complete path (tools, exact commands, shared-input verification, per-step time/VRAM/RAM/disk and what a 16 or 24 GB card costs the imatrix pass) is [Create the smaller IQ3 files from HF BF16](weight-conversion.md#create-the-smaller-iq3-files-from-hf-bf16):

```text
python -m tools.convert.gemma4_build --preset iq3-xxs --model "<BF16-dir>" --assistant "<assistant-dir>" --llama-cpp "<llama-bin-dir>" --llama-cpp-source "<llama-source-dir>" --out-dir "<camp>/iq3-xxs" --work-dir "<scratch>/iq3-xxs" --yes
python -m tools.convert.gemma4_build launcher --profile memory-16gb --artifact "<IQ3_XXS.ninfer>" --serve "<serve>" --out "<camp>/serve-16gb.cmd"
```

For XS change preset/directories to `iq3-xs`; `memory-16gb` is specifically XXS. It plans MTP first and can fall back to off while keeping the assistant embedded. This is not a 32k guarantee.

Use `--dry-run` instead of `--yes` to inspect exact stages. Q4 requires approximately75GB minimum/103GB comfortable scratch; Q5 85/115GB; mixed-A102/132GB; mixed-B110/140GB; IQ3 at least100/120GB (`iq3-xxs-feedback` 112/130GB), excluding source and allowing separate final output space. These are planning estimates; preflight governs. IQ3 exports BF16, makes own-model Q8 for imatrix collection, quantizes pinned tensor allocations and imports blocks verbatim. The imatrix pass collects on the GPU with llama.cpp placing the layers (the fit default since 2026-11-29: measured 6.6 s/pass on a 32 GB card); `--imatrix-placement legacy` keeps the pre-2026-11-29 `--gpu-layers 999` argv, which on a card with less than about 34 GiB free overflows into shared GPU memory and runs slower (measured 18.7 s/pass against 6.6 s/pass when llama.cpp places the layers on a 32 GB card; the preflight prints the cost for your card). Artifacts built before 2026-11-29 used the legacy argv, so a rebuild with the fit default writes different bytes. GPTQ collects own-model Hessians; never borrow another fine-tune's matrix/checkpoint. Same-argument reruns resume; changed input/preset needs fresh work. Receipts, native verification, `BUILD-SUMMARY.md` and launcher are automated. `--keep-work` retains useful research intermediates but IQ3 still prunes BF16/Q8 after last use.

```text
python -m tools.convert.gemma4_q4 verify --artifact "<artifact.ninfer>"
python -m tools.convert.gemma4_build serve-check --launcher "<serve.cmd>"
```

Storage verification is not runtime qualification; serve-check is an HTTP smoke, not capacity or quality certification. See [complete conversion reference](weight-conversion.md#gemma-4-31b-builder-presets-and-the-self-contained-workflow).

## Choose runtime independently

Generate launchers with `launcher --artifact ... --serve ... --out ...`, adding documented options such as `--context auto`, `--prefill-chunk 512` or `--no-mtp` deliberately. Compatible global-FP8 roleplay builder/profile routes select FP8 ring storage, including general and the retained `q5-long-context`; `q5-quality` instead pins the BF16 ring regardless of global KV (fidelity-first, at a measured Q5 capacity cost: 98,688 BF16-ring versus 101,632-104,128 FP8-ring auto tokens on a 32 GB card, neither reaching 131k), except that a launcher for a mixed Q4/Q5 artifact keeps the ring following global KV. Neither Q5 profile adds key-only KV. Explicit `--gemma4-sliding-kv bf16` or `fp8` wins; omitted ring with global `--kv-dtype bf16` resolves BF16. Native Engine/CLI ring default stays BF16. `--gemma4-qk bf16` changes compute only, not storage; add the explicit BF16-ring flag when BF16 storage is wanted, and Q5 `--gemma4-q5-prefill a16` for A16 projections. Preserve existing explicit fidelity configurations. Key-only globals remain FP8-only and experimental; shared memory is an explicit last resort, not resident fit.

Current staged-ring BF16→FP8 savings are about **587 MiB reservation /620 MiB process at chunk2048**,
and **563 /596 MiB at chunk512**, at matched fixed capacity. Current paired timing is near parity;
old FP8-kernel gains and historical up-to-12.5% penalties are not current BF16/FP8 effects.
Short, 32k and shipped-Q5 roleplay fidelity costs and resolved mixed-A/Q5 65k costs remain; Q5 sampled MTP decode
was about 1.3% lower, while pooled acceptance intervals include zero. No equivalence or human-quality
claim follows. [Final paired evidence](https://github.com/nmorgowicz-org/llama-local-tooling/blob/research/tooling-reorganization/docs/plans/20261127-gemma4-sliding-kv-paired-study.md);
[adoption measurements, 32k/short/MTP-on gaps and real-start gates](https://github.com/nmorgowicz-org/llama-local-tooling/blob/research/tooling-reorganization/docs/plans/20261128-gemma4-fp8-ring-adoption.md).

## Calibration is not evaluation

The builder's default pinned English calibration is `eaddario/imatrix-calibration` revision `e87ed55dcba9d9c3a3e41539f3e728e981b1daa4`. `--calibration-text FILE` supplies disjoint training/calibration input, not an evaluation corpus.

[Reproducible roleplay tools and exact commands](roleplay-heldout.md) separately implement `tools.eval.roleplay_calibration` and `tools.eval.roleplay_heldout`, using dataset `lemonilia/roleplaying-forums-raw` revision **`6ba79e71d8266428eee590f634bf77aedead39b9`**. Fetch/build/check, exclusions, shingle checks, hashes, environment versions and paired KL commands are documented there. The dataset card reports CC-BY-4.0; no broader licensing conclusion is made here. Raw forum text stays outside the repository. If reused evaluation windows influence selection they become development evidence, as for the combined F2 study. Builder `--score` uses its own FP8-row reference and is not automatically the own-Q8 instrument used above.

## Qualification boundaries to keep visible

All diode/C-M2/IQ3 numbers above belong to their retained artifacts and instruments, not
`ReadyArt/Dark-Craving-31B-v3.0`, the26B finetune, or official Google instruction checkpoints.
C-M2's confirmed short roleplay KL advantage over mixed-A costs roughly6–12% decode against mixed-A
and15–26% against best-medium in its clean matched run; it is not a universal speed/quality win.
The32GB generated BF16-ring/ordinary-KV command reached131072; the24GB key-only profile reached65536
with d1 only in **ballast-emulated** starts through1.9GiB desktop overhead (67136 auto tokens there;
56320 at2.1GiB). Ordinary FP8 K/V starts were14.5–18k tokens below their plans for an unresolved reason.
No physical24GB/laptop qualification follows. Key-only fidelity is measured at 65k (resolved slight improvement) and at
131,072 (4 packed windows, unresolved; bounded below +0.00149 block), but not above 131,072; human-rated prose quality,
new-checkpoint quality and matched precision-controlled Basalt performance remain unmeasured.
See [the retained C-M2 capacity/fidelity record](weight-conversion.md#builder-preset-q4q5-cm2-opt-in-not-the-default-and-its-launcher-profiles)
and [read-only new-source receipt](maintainer/gemma4-benchmarks.md#dark-craving-31b-v30-read-only-source-receipt-2026-11-30).
