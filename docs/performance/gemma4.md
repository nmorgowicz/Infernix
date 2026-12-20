# Gemma 4 cross-engine comparison
[Performance index](../performance.md) · [Beginner guide](../gemma4-guide.md#cross-engine-comparison) ·
[Gemma 4 31B vs Basalt campaign](engine-comparison.md#gemma-4-31b-infernix-and-basalt)

Cross-engine measurements for Gemma 4 (31B dense and 26B-A4B MoE) on one NVIDIA GeForce RTX 5090,
measured 2026-12-12 … 2026-12-16. **These are descriptive cross-engine reductions, not a codec or
engine ranking**: the engines run different artifacts, weight formats, KV codings, sampler chains
and timer definitions on the same machine. The comparability verifier (`verify_run_comparability.py`)
has no native-CLI performance or KL/perplexity family and refused every evidence directory (exit 2,
"holds no run artifact"); no row here is verifier-eligible, and no rank or parity is claimed.
Every number is quoted from committed measurement evidence; evidence directories are named per
block and identified as local (retained measurement records, not distributed with this repository).

On this page: [Summary by workload](#summary-by-workload) ·
[Metric glossary](#metric-glossary) · [Conditions and identities](#conditions-and-identities) ·
[26B speed](#26b-speed) · [26B router arms](#26b-router-arms-exact-vs-default) ·
[26B quality](#26b-quality-c512) · [31B speed](#31b-speed) ·
[31B quality](#31b-quality-google-references) ·
[31B roleplay calibration](#31b-roleplay-calibration) · [Blind prose](#blind-prose-exploratory) ·
[Offload finding](#offload-host-tier-finding-26b-16-gb-emulated) ·
[Limits and exclusions](#limits-and-exclusions)

## Summary by workload

- **26B decode (TG):** by median, ninfer-all has the highest TG at all four 26B buckets
  (427.6 / 330.2 / 317.2 / 233.3), above the candidate's all-seed range at every bucket.
  Candidate all-seed TG ranges (2k/32k/65k/131k): 277.7–304.5 / 248.0–285.5 / 222.2–255.3 /
  196.5–216.3. Basalt and llama.cpp are below the candidate's range at 32k/65k/131k; at 2k
  Basalt's median (277.9) sits inside the candidate's all-seed range, so no all-seed candidate
  win over Basalt is claimed there. The engines' decode boundaries are not identical
  ([glossary](#metric-glossary)).
- **26B prompt processing (PP):** Basalt reads 2k/32k prompts faster (17,672 / 15,785 against
  the candidate's 15,069 / 12,668); ninfer-all is faster at 2k/32k/65k (16,700 / 16,700 / 12,300);
  the candidate is higher than the other two at 131k (7,885 against 6,493 / 6,200); at 65k Basalt
  is higher (10,733 against 10,543). PP definitions differ across engines; the 26B candidate PP
  cells are stage means, not medians.
- **31B prompt processing:** Basalt is higher at 2k (7,509 against the diode route's 6,920) and
  32k (4,627 against 4,370); the diode route is higher at 64k and 131k (3,380 against 3,124;
  2,240 against 1,863) — Basalt's lead is at 2k/32k, not 64k/131k. The diode route leads llama.cpp
  and ninfer-all on every 31B PP row.
- **31B decode:** ninfer-all's import has the highest 31B TG at 2k only (131.0 tok/s against the
  diode route's 116.6); the diode route is highest at 32k (113.9; ninfer-all 109.4), 64k (95.5;
  ninfer-all 94.0) and 131k (77.6).
- **26B quality (c512 KL instrument):** the merged candidate's KL is byte-identical between the
  router arms; on the two corpora every engine was scored on (general, roleplay; llama.cpp has
  no fresh34 row) llama.cpp's Q4_K_M import has the lowest KL, and the older infernix scorer
  row, ninfer-all and the two Basalt rows sit close together. These rows combine different
  weight formats, KV codings, logit conventions and (Basalt) scoring schedules, so no codec
  order follows.
- **31B quality (Google references, controlled pass A):** within that instrument the order is
  q5-g64 closest to the BF16 reference, then Basalt, then mixed-A, then best-medium, on all three
  corpora.
- **[31B roleplay calibration](#31b-roleplay-calibration):** changing the GPTQ calibration text
  reduced mean KL on 36 held-out roleplay threads from 0.05381 to 0.03830 without increasing
  file size. The result on general English was inconclusive.

## Metric glossary

- **PP (prompt processing, tok/s):** prompt tokens over the engine's prompt-stage timer. The
  engines' PP definitions are not identical: the infernix rows are stage-derived
  (prompt tokens / displayed prefill seconds, engine timer display at 3 significant figures);
  Basalt is its batched-prefill timer reading `ids − 1`; ninfer-all and llama.cpp are their own
  reported prompt rates. PP ratios are descriptive practical rates, not matched-instrument results.
- **TG (token generation, tok/s):** generated tokens over the engine's decode boundary.
  Infernix: `(generated − 1) / decode_seconds` over the engine's per-call spans, excluding the
  prefill-sampled first token and inter-call host gaps. ninfer-all: wall clock from prefill end
  to the last token, including the first-token sample and every host gap. Basalt:
  `(generated − 1)` over its own engine interval. llama.cpp: its completion-timing `eval time`.
  TG boundaries differ across engines and are never presented as identical instruments.
- **26B candidate TG cells** are all-seed decode-rate ranges
  ([min–max] over every seed in `reduction.txt`; n = 8/8/6/4 at 2k/32k/65k/131k, seeds
  20261201 onward), not confidence intervals. The complete per-seed value lists are printed under
  the [26B speed](#26b-speed) table.
- **KL:** `KL(reference ‖ candidate)`, mean natural-log divergence over the instrument's frozen
  positions, full 262,144-vocabulary; lower is closer to the reference. The reference is the
  campaign's own BF16 model (not Google ground truth), and KL is numerical fidelity to that
  reference, not human quality.
- **top-1 agreement / ΔNLL:** fraction of positions where the candidate's and the reference's
  argmax token coincide / candidate NLL minus reference NLL (positive = candidate worse).
- **95 % interval:** on the paired router rows, a Student t interval on the paired per-seed
  differences; on the quality rows, a bootstrap (or cluster bootstrap) interval. An interval that
  includes zero says the difference is unresolved, not that the arms are equivalent.
- **Context buckets:** 2k / 32k / 65k / 131k labels with actual contexts 4,096 / 33,792 / 66,560 /
  132,096 (candidate) and about 2,051 / 32,771 / 65,539 / 131,075 prompt ids on the comparators
  (infernix processes +3 pre-seeded thinking-opener ids). Do not extrapolate short-context rates
  to long contexts.

## Conditions and identities

**Machine (all rows below):** one RTX 5090 (32,607 MiB), driver 13050, CUDA 13.5 runtime, serial
GPU lease, one request at a time, on the same Windows 5090 desktop class as the
[hardware tiers](../gemma4-guide.md#hardware-tiers-and-what-fits) and the
[selection guide](../gemma4-selection-guide.md#decide-by-usable-memory-not-the-box-label). No
physical 16/24 GB card is involved anywhere on this page; emulated tiers are labeled where they
appear.

**Build identity — read before comparing rows.** The infernix 26B speed, quality and router rows
were measured on the PR-candidate build `research/gemma4-merge-20261215` @ `8021ac471` (CLI
SHA-256 `3e9ef9b1f746929d3ff37fc8e1eaffa897a23a65760b248807ee68282f80d971`), dated 2026-12-15,
with the artifact below. The 31B speed rows were measured on the **pre-merge pinned build**
(`2667cb38…`) against the 31B diode artifact; the merged build re-measured 31B only as
byte-level parity/acceptance cells, not new speed rows. Neither set is a remeasurement of the
final PR HEAD `af60fba67`; the later commits change option refusal, tests and docs only, and
speed and quality rows were not re-measured on the final binary.

**Artifacts (identity, not matched codec):**

| Artifact | Bytes | SHA-256 | What it is |
|---|---:|---|---|
| `dc26b-f64-d.ninfer` | 17,385,277,188 | `5c71a6b3…4841` | 26B candidate: q4_g64 GPTQ experts (own-Hessian calibration), FP8 attention/head, BF16 dense/embedding, embedded FP8 MTP assistant d2; all 3,840 expert records resident; FP8 global KV (`fp8-e4m3-row256`) + BF16 sliding ring; FP8 QK; chunk 2048 |
| Basalt 26B pack | 18,425,226,962 | `8c147d3c…8f768` | NVFP4 experts (round-to-format, no Hessian), FP8 attention/dense/head, F32 router/norms, BF16 embedding on host, FP8 assistant |
| ninfer-all 26B import | 17,497,569,536 | `ed582e09…d2bd` | `.ninfer` import of Q4_K_M GGUF blocks (671/671 objects byte-identical, no requantization) + Q8_0 assistant |
| llama.cpp 26B GGUF | 17,035,040,320 | `1e9810cb…33545` | Q4_K_M i1-bt mixed-format GGUF with own imatrix, Q8_0 assistant |
| Diode 31B `.ninfer` | 18,405,559,556 | `11347ddc…7833` | `Wicked-Stuff-31B-Final-diode-s15-t005-Q4_G32-GPTQ-MTP-text-only`: Q4_G32 GPTQ + FP8 vocab/head/assistant; FP8 global KV + FP8 sliding ring + FP8 QK; chunk 2048; all weights resident |
| Basalt 31B pack | 26,128,122,287 | `876b5dce…33cf7` | native NVFP4, fp8 KV, `--spec 3` (anchor + 2 drafts) |

The 31B speed rows are **same-source / different-artifact** (operator diode `s15 t005` BF16
trunk); the Google-checkpoint 31B quality rows are a different source and campaign, kept separate
[below](#31b-quality-google-references) and in the
[Gemma 4 31B vs Basalt campaign](engine-comparison.md#gemma-4-31b-infernix-and-basalt).

**Comparators** are the pinned 2026-12-12 resident rows (medians [min–max] in the source):
Basalt engine `basalt.exe` v0.7.3 `ee0aea16…`, source `9b108f0f`; ninfer-all `ninfer.exe`
`5e154e9f…cf03` (31B lane build `7b66aaf79…`); llama.cpp pinned builds (31B lane
`a4b2f3b1…` / `5ebf223b…`). The 26B candidate and router rows were measured 2026-12-15 and the
comparators were **not re-run interleaved** with them. Evidence: candidate
`evidence/dc26b-perf-20261212/router-port-merged/` (`report.md` §3, `reduction.txt`); comparators
`evidence/dc26b-perf-20261212/practical-gap-3e32/report.md` §3, quoting
`evidence/basalt-26b-practical-20261212/manifest.md` §8,
`evidence/dc26b-ninferall-20261212/manifest.md` §7 and
`evidence/dc26b-physical32-20261212/manifest.md` §4. The llama.cpp 26B QK precision is not
exposed by the pinned build (F16 flash-attention tensors, label `unknown/source-derived`).

## 26B speed

Protocol: frozen roleplay prompts, 512-token generations, thinking on, MTP d2, temperature 1.0 /
top-p 0.95 / top-k 64; context buckets as in the [glossary](#metric-glossary). Candidate cells
are the default router arm over seeds 20261201 onward (n = 8/8/6/4 at 2k/32k/65k/131k);
comparators are the single pinned 2026-12-12 seed 20261201 rows. PP in tok/s, TG as all-seed
per-seed range [min–max] tok/s. Candidate PP cells are stage means; comparators are medians.

| Context | infernix candidate PP (tok/s) | infernix candidate TG (tok/s) | Basalt PP / TG (tok/s) | ninfer-all PP / TG (tok/s) | llama.cpp PP / TG (tok/s) |
|---:|---:|---|---:|---:|---:|
| 2k (n=8) | 15,069 | 277.7–304.5 | 17,672 / 277.9 | 16,700 / 427.6 | 5,682 / 249.1 |
| 32k (n=8) | 12,668 | 248.0–285.5 | 15,785 / 219.4 | 16,700 / 330.2 | 11,594 / 211.1 |
| 65k (n=6) | 10,543 | 222.2–255.3 | 10,733 / 146.6 | 12,300 / 317.2 | 9,282 / 160.6 |
| 131k (n=4) | 7,885 | 196.5–216.3 | 6,493 / 121.1 | 8,400 / 233.3 | 6,200 / 123.6 |

Candidate per-seed TG values (default arm, `reduction.txt`): 2k: 293.8, 292.1, 300.9, 303.1,
294.6, 299.8, 277.7, 304.5; 32k: 273.7, 260.4, 275.6, 285.5, 263.5, 257.1, 255.1, 248.0; 65k:
222.2, 248.1, 255.3, 232.7, 234.7, 229.6; 131k: 196.5, 216.3, 203.8, 204.8. Exact-arm PP stage
means are 15,026.2 / 12,731.4 / 10,571.3 / 7,896.4 (see the
[router section](#26b-router-arms-exact-vs-default)).

**Instrument boundaries** (why the TG columns are keyed and never ranked): infernix decode
excludes inter-call host gaps; ninfer-all decode is wall-clock including the first token; PP
definitions are not identical; infernix processes +3 pre-seeded thinking-opener ids; the MTP
assistant implementations differ (infernix native FP8 d2; ninfer-all imported Q8_0 d2 with 5–79
fallback steps; llama.cpp Q8_0 `draft-mtp` n-max 2; Basalt embedded FP8 `--spec 3` = anchor + 2
proposals). No universal-engine conclusion is drawn. By median the candidate's TG is separated
from all three comparators at 32k/65k/131k, but at 2k the candidate's per-seed minimum (277.7)
sits below Basalt's median (277.9), and the comparators are single pinned 2026-12-12 sessions not
re-run interleaved with the candidate — so any separation is descriptive, not a verified margin.

## 26B router arms (exact vs default)

The merged build's 26B default router is the parallel fixed-tree projection; the exact serial
projection remains available through the registered temporary switch
`INFERNIX_TMP_GEMMA4_ROUTER_EXACT=1`. Same binary both arms (B = exact, C = default), same
protocol as [26B speed](#26b-speed), seeds 20261201–20261208, alternating arm order within
pairs, 216/216 reduction checks PASS. This is a within-build, within-artifact paired
measurement — the only place on this page where the instrument is one engine.

| Context (n) | Paired dTG % mean [95 % t CI] | Paired dms/step [95 % t CI] | dms/step % | Acceptance decision |
|---|---:|---:|---:|---|
| 2k (8) | +2.52 [−0.53, +5.58] — unresolved | −0.2539 [−0.2892, −0.2185] | −3.42 % | none |
| 32k (8) | +4.62 [+2.62, +6.61] — resolved | −0.2937 [−0.3702, −0.2172] | −3.50 % | none |
| 65k (6) | +3.69 [−4.43, +11.81] — unresolved | −0.2290 [−0.2862, −0.1717] | −2.49 % | none |
| 131k (4) | +4.40 [−8.16, +16.96] — unresolved | −0.1426 [−0.4157, +0.1305] | −1.30 % | none |

Read the table as: the default arm's deterministic per-step router-time saving is resolved at
2k/32k/65k (interval excludes zero; −3.4 % / −3.5 % / −2.5 %); at 131k the interval includes
zero. **No resolved systematic MTP-acceptance shift at any context** (all acceptance intervals
include zero). **No resolved average TG difference at 2k/65k/131k** (intervals include zero); at
32k the default arm shows a real average gain (+4.62 %, interval excludes zero) consistent with
the per-step saving. These are decode-step timings, not time-to-first-token, quality or
inter-token-latency measurements, and one prompt per context at temperature 1.0 means per-seed
differences include continuation-response effects.

**No merge-cost claim follows from this page.** An across-session comparison of the merged exact
build against the pre-merge exact build once reported +0.10–0.16 ms/step; a later in-session
paired re-measurement (6 primary seeds, 8 supplementary) neither reproduced nor excluded that
cost — its interval includes zero and session variation is a plausible unproven contributor.
Evidence: `evidence/dc26b-perf-20261212/router-port-merged/` (§3) and
`evidence/dc26b-perf-20261212/merge-cost-bisect/report.md` (§1–2, unresolved).

## 26B quality (c512)

Protocol: `KL(BF16 reference ‖ candidate)`, full 262,144 vocabulary, context 512 / stride 256,
17-ID prefix, natural log; ΔNLL positive = candidate NLL above the reference; 95 % bootstrap
intervals. The same `refs-c512-20261212` BF16 reference caches serve every row; same window plan,
prefix, KL direction, top-1 tie rule and 1e-4 normalization gate.

| Corpus | infernix candidate (merged, KL only) | infernix committed f64-d (KL; top-1 / ΔNLL) | llama.cpp Q4_K_M (KL; top-1 / ΔNLL) | ninfer-all (KL; top-1 / ΔNLL) | Basalt `--kv fp16` (KL; top-1 / ΔNLL) | Basalt `--kv fp8` (KL; top-1 / ΔNLL) |
|---|---:|---|---:|---:|---:|---:|
| general | 0.037123684 | 0.037121 [0.031920, 0.042289]; 93.79 % / −0.004840 | 0.024064 [0.021279, 0.026935]; 94.60 % / +0.009639 | 0.027061 [0.022849, 0.031337]; 94.43 % / +0.007315 | 0.029913 [0.026121, 0.033784]; 94.30 % / +0.003294 | 0.035181 [0.031198, 0.039014]; 93.86 % / +0.001273 |
| roleplay | 0.021346017 | 0.021487 [0.020493, 0.022517]; 92.76 % / −0.016753 | 0.019638 [0.018928, 0.020331]; 93.15 % / +0.003255 | 0.022311 [0.021435, 0.023198]; 92.61 % / +0.004590 | 0.022878 [0.021950, 0.023776]; 92.98 % / +0.000862 | 0.025604 [0.024565, 0.026651]; 92.44 % / −0.006709 |
| fresh34 | 0.022162832 | 0.022312 [0.021009, 0.023783]; 92.54 % / −0.014921 | not scored | 0.022642 [0.021444, 0.023917]; 92.53 % / +0.002805 | 0.023884 [0.022501, 0.025389]; 92.50 % / −0.000212 | 0.026839 [0.025171, 0.028669]; 91.85 % / −0.007175 |

The merged candidate row is a **KL-only re-run** and stays separate from the older scorer
row: it was re-scored on the merged build (`8021ac471`) with both router arms byte-identical on
every corpus (the wide-prefill scorer exercises no narrow router cell; BF16 KV/QK/sliding, BF16
logits, chunk 512), and the small deltas against the committed f64-d row come from the older
quoted scorer binary, reproduced and attributed in the source. The committed row's top-1/ΔNLL is
not merged-build data. **No missing metric is backfilled from other builds**: the candidate cell
has no top-1/ΔNLL, and the llama.cpp row has no fresh34 row because none exists.

Row identities: candidate
`evidence/dc26b-perf-20261212/requal-merged/report.md` §I1; committed row via
`evidence/dc26b-perf-20261212/quality-rows-1215/report.md` (from
`evidence/dc26b-perf-20261212/quality/{gen,rp,fresh}-frozen/report.json`); llama.cpp
`evidence/dc26b-perf-20261212/llama-quality-c512/` (GGUF `1e9810cb…33545`, F16 K/V, `swa_full=1`,
BF16-rounded logits, `--ngl 99`); ninfer-all
`evidence/dc26b-perf-20261212/ninferall-quality-1215/` (the same Q4_K_M blocks, 671/671
byte-identical, + Q8_0 assistant, F16 sliding K+V + F16 global values with derived keys, chunk
256, BF16-rounded logits); Basalt `evidence/dc26b-perf-20261212/quality-rows-1215/` (pack
`8c147d3c…8f768`, native F32 normalized rows, incremental `ppl_t=1` schedule, disclosed
`execution_schedules_match=false`; requested `--kv fp16`/`--kv fp8` not observed,
`observed_cache=null`). Comparability verdict: comparable at the reference-protocol level as
descriptive same-reference rows; **not codec-only** — the differences combine weight format,
engine arithmetic, KV coding, logit convention and (Basalt) scoring schedule. The
reference-header and normalization gates are the applicable protocol guards. No codec or engine
order is claimed.

## 31B speed

Protocol: same-source diode `s15 t005` BF16 trunk / different artifacts, 512-token generations,
thinking on, MTP two drafts, seed 20261201; medians of 3 fresh starts. PP and TG in tok/s. The
infernix column is the **pre-merge pinned build** (`2667cb38…`) on the diode artifact
(`11347ddc…7833`); the merged build re-measured 31B only as byte-level parity/acceptance cells,
not new speed rows.

| Context | infernix diode PP / TG (tok/s) | llama.cpp PP / TG (tok/s) | ninfer-all PP / TG (tok/s) | Basalt PP / TG (tok/s) |
|---:|---:|---:|---:|---:|
| 2k | 6,920 / 116.6 | 2,188 / 80.8 | 3,950 / 131.0 | 7,509 / 96.1 |
| 32k | 4,370 / 113.9 | 2,588 / 71.4 | 3,250 / 109.4 | 4,627 / 76.3 |
| 64k | 3,380 / 95.5 | 2,124.5 / 65.7 | 2,470 / 94.0 | 3,124 / 57.3 |
| 131k | 2,240 / 77.6 | 731.0 / 5.81 (spill-limited) | 1,670 / 64.7 | 1,863 / 41.9 |

Cell-by-cell: the diode route has the highest 31B TG at 32k (113.9), 64k (95.5) and 131k (77.6);
**ninfer-all's import is the highest 31B TG at 2k only** (131.0 against 116.6). PP: Basalt is
higher at 2k (7,509 against 6,920) and 32k (4,627 against 4,370); the diode route is higher at
64k (3,380 against 3,124) and 131k (2,240 against 1,863). The diode route leads llama.cpp and
ninfer-all on every 31B PP row.

**Spill and offload caveat:** llama.cpp's 131k rows are spill-limited (about 4.9 GiB of
shared-memory paging) and are excluded from its clean medians — that row describes a spill-limited
run, not a matched-placement rate. ninfer-all's 31B 131k rows are clean (2.07 GiB margin) and
Basalt's are clean (3.2 GiB margin).

Row identities: infernix `evidence/31b-roleplay-practical-pilot-20261212/manifest.md` §3, §8;
llama.cpp same manifest (i1-bt Q5_K_S trunk `f333d9a4…`, 21.5 GB, + Q8_0 assistant `5ae8b011…`,
q8_0 K/V, `-ngl all`); ninfer-all `evidence/ninferall-31b-practical-20261212/manifest.md` §6
(verbatim Q4_K_M GGUF import, 816-object byte identity verified, BF16 KV, Q8_0 assistant);
Basalt `evidence/basalt-31b-practical-20261212/manifest.md`. Instruments differ (engine-native
counters, different decode boundaries and sampler chains). Descriptive same-source/different-
artifact comparison; the verifier's refusal applies; no universal-engine conclusion is drawn.

## 31B quality (Google references)

A **different source and instrument** from the diode rows above: official Google 31B BF16
references, full-vocabulary `KL(BF16 ‖ arm)` on the frozen EN47 / RP-dev / fresh72 positions,
95 % cluster bootstrap. Controlled pass A: infernix BF16 global KV + BF16 ring + BF16 QK;
Basalt `--kv fp16`. All arms from the same Google 31B BF16 source; best-medium 18,405,488,900 B
(~4.75 bpw); Basalt pack 26,128,119,876 B (NVFP4, nominal 6.743 bpw).

| Corpus | infernix best-medium | Basalt | infernix mixed-A | infernix q5-g64 |
|---|---:|---:|---:|---:|
| EN47 | 0.09275 [0.07646, 0.10805] | 0.05750 [0.04715, 0.06764] | 0.06379 [0.05328, 0.07308] | 0.02863 [0.02399, 0.03276] |
| RP-dev | 0.05568 [0.05256, 0.05903] | 0.03615 [0.03429, 0.03806] | 0.04029 [0.03768, 0.04341] | 0.01629 [0.01538, 0.01726] |
| fresh72 | 0.05601 [0.05264, 0.06008] | 0.03537 [0.03319, 0.03772] | 0.03917 [0.03641, 0.04245] | 0.01655 [0.01493, 0.01858] |

On these three corpora the order is q5-g64 closest to the reference, then Basalt, then mixed-A,
then best-medium — a within-instrument order on this instrument, not a codec ranking (Basalt's
value-only KV + compressed attention and incremental `ppl_t=1` schedule, disclosed and not
corrected, differ from the infernix arms' BF16 KV/QK/ring and chunk-512 windows). Pass B
(FP8 KV/QK/ring everywhere) rows exist in the same campaign section and are not pooled here. The
deployed diode route's rows are a separate instrument and reference and stay separate.

Source: the committed common-fidelity campaign plan, §R5 (pass A). The **deployed diode route**
rows (separate instrument/reference): RP-dev mean KL 0.051272086, EN47 0.094064737; the merged
build re-scored the same route byte-identically to the pre-merge scorer against regenerated
references (RP 0.050991565, EN 0.091574698) — the absolute deltas against the committed rows are
the regenerated reference producer's numerics (the reference producer (`llama.dll`) was rebuilt
2026-12-12; recorded reference-producer drift), not engine deltas. Comparability verdict:
descriptive same-reference rows per instrument; cross-instrument and cross-engine rows are not
pooled; the verifier's refusal applies.

## 31B roleplay calibration

On a modified Wicked Stuff 31B checkpoint (`diode-s15-t005`), I tested whether the text used
to calibrate GPTQ affects fidelity on roleplay. Both conversions used `best-medium` (Q4 groups
of 32), the same BF16 source and the same assistant. Only the calibration text changed.
The default remains general English.

| Calibration | Artifact SHA-256 prefix | File size (bytes) | Mean KL | Top-1 disagreement | ΔNLL vs reference |
|---|---|---:|---:|---:|---:|
| General English | `11347ddc` | 18,405,559,556 | 0.05381 | 11.35% | +0.01008 |
| Roleplay forums | `f8f5e5ec` | 18,405,493,764 | 0.03830 | 9.58% | −0.00037 |

**Result.** Mean KL was 28.8% lower with forum calibration. It was lower on all 36 threads.
The roleplay file was 65,792 bytes smaller, less than 0.001% of the package. The paired KL
ratio was 0.7118 (95% interval 0.6818 to 0.7378), with a difference of −0.01551
(−0.01730 to −0.01378). I resampled whole threads 4,000 times, keeping the two scores paired.

**How I measured it.** I drew the confirmation set after selecting the recipe, excluding
528 previously used thread URLs in addition to the development and long-context exclusions.
No 60-character text overlap was found in the exclusion check. The draw used seed
`r3-confirmation-20261129` and redistributed the quota for the quests category, which lacked
enough unused threads. The result covers 69 windows and 22,183 scored positions.

I rescored both files with the same `infernix-perplexity` binary (`871e4ca5`), using
512-token windows, stride 256, prefill chunk 128, FP8 KV and QK and BF16 logits. The score is
full-vocabulary KL(reference ‖ conversion). The reference (`b10704cb`) came from a Q8 conversion
of that same modified checkpoint via libllama, **not** from unquantized BF16 weights.
These are the author's November 29 measurements; the raw texts and per-position scores
aren't distributed here.

**Scope.** On a separate 65k test (16 windows, last 1,024 positions each), the paired ratio was
0.8474 (0.7948 to 0.9041). The general-English estimate went the other way, but the interval
included no change. These results describe prefill fidelity on one fine-tune, not human preference
or generation quality. The fine-tune's training data may include forum text. See the
[conversion guide](../gemma4-guide.md) for calibration options.

## Blind prose (exploratory)

`evidence/dc26b-perf-20261212/blind-prose/ai-controls/closeout.md`: the AI prose-preference
pilot failed its repeatability check (the delayed R1 repeat of a tie preferred the other arm),
its continuity reader was not repeatable on a stable tie, and the batch ran on the wrong binary
(the narrow-fusion candidate `7bad4506…` instead of the protocol's `2667cb38…` build).
**Exploratory only, not a qualification**: no human-rated roleplay or prose-quality evidence
exists in this record. A defensible preference comparison needs unfamiliar story worlds, reader
repeatability checks and a second independently calibrated model family.

## Offload host-tier finding (26B, 16 GB emulated)

Practical host-offload behavior, included as a boundary note on the 16 GB class only. **All 16/24
GB results in this record are ballast-emulated on the 32 GB card, not physical cards** (the
[hardware tiers](../gemma4-guide.md#hardware-tiers-and-what-fits) make the same boundary).

Measured (engine build `34f92317ca`, artifact `dc26b-f64-d.ninfer` (`5c71a6b3…4841`), the
generated `dc26b-16gb` launcher flags — expert-frame tier, embedding in pinned host RAM, FP8
key-only global KV, cold expert list `dc26b-cold-{64,72,80}` (cold 64 sha256 `1cf25419…79adfc`,
cold 72 sha256 `f64df374…615c48`), MTP d1, greedy, 128 new tokens, ballast-emulated 16 GB class
at 14,357 MiB free, two starts per cell, medians): at the 262,144-token context, chunk 2048 costs
715 MiB of free-after-load headroom and buys about +49 % PP (TTFT 154 → 104 s); one 8-expert
cold step (cold 64 → 72, frames 1,920 → 1,680) buys that headroom back for about −3 % TG
(55 → 53 tok/s); cold 80 leaves 1,833 MiB free at −9 % TG (47 tok/s). At 131,072 tokens chunk
2048 needs no extra cold and gains about +64 % PP at −2 % TG (one start per cell). Evidence:
committed tooling plan `docs/plans/20261209-dc26b-offload-vs-chunk.md` (operator decision
2026-12-09; the 16 GB tier's chunk/cold rule is recorded there). Boundaries: emulated class,
offline harness, one prompt family, general corpus; not a cross-engine speed claim and not a
physical-16 GB qualification. The cold-ladder decode cost noted in the
[selection guide](../gemma4-selection-guide.md#decide-by-usable-memory-not-the-box-label) (about
3 % less decode per step when more experts are offloaded) is the same measurement family,
recorded there.

## Adaptive MTP versus fixed d2 (PR build, 32 GB card)

**Historical three-seed study (2026-12-17), kept for the record. The six-seed re-run
[below](#six-seed-paired-re-run-2026-12-18) is the current evidence and reverses its one resolved cell.**

Conditions: RTX 5090, PR build (code commit `2f7aef2db`; CLI SHA-256 `3f4f5c89…c0b8`, serve `301a22df…92fd`), three
seeds (20261201-20261203), 512 generated tokens, sampled decoding (temperature 1, top-p 0.95, top-k 64), thinking on,
frozen roleplay prompts at 2k / 32k / 65k / 131k. Arms ran in ABBAAB order, 48 cells. Prompt processing (PP) is
unchanged: adaptive and fixed PP agree within rounding at every context (the PP columns are in the evidence report).
TG is decode speed in tok/s, the mean of three seeds; "change" is the paired geometric-mean ratio with its 95 % interval
(three seeds, so the intervals are wide and cover seed variation only).

**26B-A4B** (adaptive up to 6 drafts, floor 0.9, against fixed d2):

| Context | Fixed d2 TG | Adaptive TG | Change |
|---|---:|---:|---|
| 2k | 300.0 | 312.4 | same within noise (+4.1 %, 95 % interval -4.8 % to +13.9 %) |
| 32k | 272.0 | 301.1 | **faster** (+10.6 %, 95 % interval +4.5 % to +17.1 %) |
| 65k | 244.9 | 235.9 | same within noise (-3.6 %, 95 % interval -9.1 % to +2.2 %) |
| 131k | 209.7 | 197.9 | same within noise (-5.6 %, 95 % interval -18.6 % to +9.5 %) |

**31B dense** (diode Q4_G32 artifact; adaptive up to 3 drafts, floor 0.9, against fixed d2):

| Context | Fixed d2 TG | Adaptive TG | Change |
|---|---:|---:|---|
| 2k | 134.8 | 141.9 | same within noise (+5.2 %, 95 % interval -9.0 % to +21.6 %) |
| 32k | 120.3 | 129.2 | same within noise (+7.2 %, 95 % interval -11.3 % to +29.6 %) |
| 65k | 103.7 | 103.6 | same within noise (-0.2 %, 95 % interval -30.0 % to +42.3 %) |
| 131k | 78.3 | 80.3 | same within noise (+2.4 %, 95 % interval -17.3 % to +26.9 %) |

Reading: the three-seed run resolved a gain only at the 26B 32k cell. Every other cell includes "no change". The 26B
at 65k and 131k averaged slightly lower with adaptive drafting, but within noise. Adaptive drafting accepted more
drafts per round in every cell (26B 2k: 1.526 against 1.125), which does not by itself mean faster decoding. The 31B
artifact here is the Q4_G32 diode file, so its absolute speeds are not comparable with the C-M2 studies. These
measurements were recorded in the author's non-public evidence repository and are summarised here
(report: `evidence/dc26b-perf-20261217/adaptive-speed-tables/report.md`).

### Six-seed paired re-run (2026-12-18)

Same RTX 5090 and the same PR-build CLI (`3f4f5c89…c0b8`); six paired seeds 20261201-20261206 (fixed arm first for
odd seeds, adaptive first for even), 512 sampled tokens per run, all 96 runs finished with no OOM or spill line. Arms:
fixed `--draft-tokens 2` against the profiles' adaptive defaults (26B 6 drafts / 0.9 floor; 31B 3 / 0.9). **The 31B
artifact differs from the three-seed run**: the original published Wicked Stuff 31B checkpoint,
`best-medium` (Google assistant, Q4_G32 GPTQ, English calibration, `c1dc6c30…`), not the modified
checkpoint. Prompt lengths were 2,054 / 32,774 / 65,542 / 131,078 tokens; the corresponding
KV capacities were 4,096 / 33,792 / 66,560 / 132,096 tokens.

| Model | Context | Fixed d2 TG (tok/s) | Adaptive TG (tok/s) | Adaptive / fixed | Fixed d2 PP (tok/s) | Adaptive PP (tok/s) |
|---|---|---:|---:|---|---:|---:|
| 26B | 2k | 288.7 | 303.5 | +5.1 % [1.006, 1.098] — resolved | 13,448.6 | 14,412.4 |
| 26B | 32k | 260.1 | 280.6 | +7.7 % [0.964, 1.203] — unresolved | 12,545.6 | 12,605.4 |
| 26B | 65k | 238.4 | 241.0 | +1.0 % [0.939, 1.086] — unresolved | 10,864.0 | 10,893.8 |
| 26B | 131k | 206.3 | 200.2 | −3.1 % [0.923, 1.018] — unresolved, point estimate slower | 7,931.4 | 7,939.5 |
| 31B best-medium | 2k | 132.5 | 143.2 | +8.0 % [1.013, 1.152] — resolved | 6,902.6 | 7,030.5 |
| 31B best-medium | 32k | 113.9 | 117.0 | +2.5 % [0.932, 1.126] — unresolved | 4,474.6 | 4,470.4 |
| 31B best-medium | 65k | 98.8 | 107.3 | +8.7 % [1.000, 1.182] — interval reaches 1.000 | 3,408.3 | 3,364.4 |
| 31B best-medium | 131k | 78.7 | 82.1 | +4.3 % [0.967, 1.126] — unresolved | 2,250.3 | 2,235.2 |

PP and TG are six-seed means. The TG intervals are paired Student-t intervals on per-seed
adaptive/fixed ratios. All PP ratio intervals included 1. The earlier three-seed runs are
not pooled into this table.

Current reading: adaptive was clearly faster only at 2k, on both models. **The three-seed 26B 32k "resolved" gain did
not survive six seeds.** At 131k the 26B point estimate sits below 1 in both studies (−5.6 %, then −3.1 %); this is a
reversal of the short-context direction, not a proven slowdown (the interval includes 1). The 31B 65k interval only
just touches 1.000. **Missing proof**: these 95 % Student-t intervals describe seed variation only — they exclude
run-to-run session drift and get no multiplicity correction, and the rows qualify only this RTX 5090 configuration.
No quality or other-card claim follows. Practical consequence: the generated profiles' adaptive defaults stay
reasonable for mixed-length chat; if you serve sustained ~131k contexts, generate a fixed-depth control launcher and
compare complete answers:

```text
python -m tools.convert.gemma4_build launcher --artifact "<artifact.ninfer>" --serve "<serve>" --out "<camp>/serve-fixed-d2.cmd" --context auto --draft-tokens 2
```

Report, protocol, per-run logs and receipts: `evidence/dc26b-perf-20261218/speed/report.md` (`protocol.md`,
`cells/`, `results/tables-all.md`).

**Sampled-distribution check (26B, PR build).** Adaptive drafting passed the full 26B law study on this build: 3,000
trials per arm on roleplay and general histories, no arm rejected at a Bonferroni level of 1e-4, and the null control
(two plain runs with independent seeds) not rejected. This means no detected change in what the model writes, at a
resolution of a total-variation error of about 0.05-0.15; a non-rejection is not a proof that the distributions are
equal. Evidence: `evidence/dc26b-perf-20261217/law26-full/report.md`.

## Limits and exclusions

1. **No verifier-certified comparability anywhere on this page.** The native comparability
   verifier refused every evidence directory (exit 2, no native performance or KL family); every
   table is a descriptive reduction over different artifacts and instruments.
2. **No causal merge-cost claim.** The across-session +0.10–0.16 ms/step merge cost was neither
   reproduced nor excluded by the in-session paired re-measurement
   (`merge-cost-bisect/report.md`: unresolved); no cause is demonstrated.
3. **Build scoping.** The 26B rows are `8021ac471`-build rows, not final-`af60fba67`
   remeasurements; the 31B speed rows are pre-merge `2667cb38…` rows. The comparators were not
   re-run interleaved with the candidate.
4. **Deferred and excluded**: 16 GB offload / 24 GB ballast cross-engine tiers, 262k
   capacity-only probes and cold-expert tier comparisons are excluded from the comparison tables
   and not ranked (the offload finding above is a within-engine boundary note, not a cross-engine
   row). No row is verifier-eligible or a universal-engine winner.
5. **What the numbers do not show**: long-context quality, human prose preference, verifier-
   certified comparability, or codec-only effects. What was measured is named per block above,
   with its boundaries.
6. **Instrument provenance rule.** A measurement is only a measurement of what it names: the
   measurement program's durable rule requires the instrument's identity before two numbers are
   compared. Every block on this page names its artifact, build, reference and timer boundary for
   that reason.

Related: the [Gemma 4 31B vs Basalt campaign](engine-comparison.md#gemma-4-31b-infernix-and-basalt)
(serving, capacity and fidelity on the Google 31B, a separate machine campaign),
[image input](../gemma4-vision.md) (vision measurements),
[conversion costs](../gemma4-guide.md#measured-costs),
[hardware tiers](../gemma4-guide.md#hardware-tiers-and-what-fits) and the
[beginner guide's comparison pointer](../gemma4-guide.md#cross-engine-comparison).
