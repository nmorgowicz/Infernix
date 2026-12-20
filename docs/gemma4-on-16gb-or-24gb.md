# Gemma 4 on a 16, 24 or 32 GB Blackwell card

> **Simulated only.** No real 16 GB or 24 GB card has been measured. Every 16 and 24 GB row below comes from a
> 5090 made to look smaller; treat those rows as simulated.

Status: 2026-12-19. A short, practical guide to what runs on which RTX 50-series card, for both the 26B-A4B and
the 31B dense, and what to read when a start refuses. It owns no profile or card-class numbers: the
[selection guide](gemma4-selection-guide.md) owns profiles, the [beginner guide](gemma4-guide.md) owns serving
steps, and [image input](gemma4-vision.md) owns vision.

**What is and is not known.** Only a 32 GB RTX 5090 Windows desktop was tested directly. Every 16 GB and 24 GB
result in this repository is **simulated**: the 5090 was made to look smaller by holding memory back with a ballast
process. No physical 16 GB or 24 GB card, laptop or Linux machine was measured, so fit, reachable context and speed on
your card can differ. Plan first, read the startup log, and report what you see
([checklist](#report-checklist-for-physical-testers)).

## What runs where

| Card | 26B-A4B | 31B dense |
| --- | --- | --- |
| 16 GB (simulated) | `dc26b-16gb`: some experts live in system RAM, so decoding is slower than on a bigger card | the compact 31B recipe below (`memory-16gb`); the ordinary 4-bit and 5-bit 31B files do not fit |
| 24 GB (simulated) | `dc26b-24gb`: every expert on the GPU | `best-small` or `best-medium` with the explicit flag set and `--prefill-chunk 512` below |
| 32 GB (measured) | `dc26b-general` or `dc26b-rp-quality` | `best-medium` |

Two different 31B artifacts behave differently on 24 GB; do not mix up their evidence:

- **Mixed-A** (`q4q5-mixed-a`, a Q4/Q5 mix): plan-only evidence, all of it refusing. With FP8 global KV and chunk
  2048, the simulated 24 GB planner rejected every tested chunk-2048 configuration for both an explicit BF16 sliding
  ring and a detected/explicit FP8 sliding ring; with chunk 512 only auto-context
  13,888/21,568-token plans fit (1,024 MiB headroom). Never recommend a static CPU-expert layout for it; see the
  [mixed-A planning results](gemma4-selection-guide.md#decide-by-usable-memory-not-the-box-label).
- **Dense** (`best-medium`, `best-small`): the qualified form is the **default profile** (not `cm2-24gb`, which is
  refused on these files as they are not mixed Q4/Q5) with **explicit overrides** — key-only global KV, FP8
  global KV/QK/sliding ring, BF16 logits, 1,024 MiB headroom, chunk 512, adaptive MTP (3 drafts, cut 0.9). With
  those flags, verified starts reached 65,536 context on `best-medium` and 131,072 on `best-small` in the 24 GB
  simulation. Key-only is what makes those contexts fit: chunk 512 without key-only, and any chunk-2048 key-only
  request on `best-medium`, were refused before start (`vram.kv_tokens` 44,800 and 35,200 against 65,536 requested).

Verified launcher (2026-12-19; the command shape was generated with the builder and the emitted serve argv parsed
and checked; the server was never run on a physical 24 GB card — all numbers are simulated):

```text
python -m tools.convert.gemma4_build launcher ^
  --artifact BEST_MEDIUM_OR_SMALL.ninfer --serve infernix-serve.exe ^
  --out serve-24gb.cmd --profile default --host 127.0.0.1 --port 8001 ^
  --context 65536 ^
  --prefill-chunk 512 --vram-headroom-mib 1024 ^
  --kv-dtype fp8 --gemma4-qk fp8 --gemma4-sliding-kv fp8 --gemma4-key-only-kv ^
  --draft-tokens 3 --spec-min-p 0.9
```

`--context 65536` is the balanced `best-medium` form; for the context-first form use `best-small` with
`--context 131072`. Explicit flags win over every profile default, so the overrides above survive into the generated
`.cmd`. The builder writes only the serve command: it does **not** emit a plan command or plan file. To plan, take the
exact `infernix-serve` line from the generated `.cmd` and append **`--plan plan.json` and nothing else**; run that
first, and start only when it exits 0 with no `error`, `fits: true` and `vram.kv_tokens` covering your prompt plus
generation budget at the requested context. Confirm key-only from the startup log's `global kv dtype` line, not the
flag: it is active only with FP8 global KV. Run `--plan` with the same options you intend to serve.

Vision (image input) is optional everywhere. Start with text, then add an image-capable file.

## 31B on a 16 GB card: the compact recipe (simulated)

The compact 31B is a roughly 12 GB file: IQ3_XXS-class weights tuned (calibrated) on roleplay forum text, a smaller
MTP helper model, and an optional Q8 vision tower. It is the only 31B file that has been started under the 16 GB
simulation. Its measured plan size without MTP is 11,048,241,652 B and with the default q4-g256 helper
11,311,340,548 B (the vision tower is extra and stays in system RAM, see below).

The two simulated memory budgets are **A16** (14,357 MiB free for the server: a 16 GB card with a heavier desktop) and
**C16** (15,518 MiB free: a lighter desktop). All rows below are **simulated on an RTX 5090, not a real 16 GB
card**.

| Setting | A16 context | A16 generation | C16 context | C16 generation |
| --- | ---: | ---: | ---: | ---: |
| MTP on (adaptive) | 22,912 | 127.4 tok/s | 71,744 | 127.4 tok/s |
| MTP off | 34,432 | 81.9 tok/s | 83,264 | 82.2 tok/s |
| MTP on + vision | 17,088 | 155.0 tok/s | 69,824 | 149.4 tok/s |
| MTP off + vision | 28,544 | 83.9 tok/s | 81,088 | 85.7 tok/s |

Notes for reading the table:

- Context is the context the server chose on its own at startup. Generation speed is decode speed. The text rows use
  a 2,054-token prompt and 256 generated tokens; the vision rows use one small image (94 prompt tokens, 47 generated),
  so the vision rows' speed is not directly comparable with the text rows.
- "MTP on" means the draft helper is on. These runs used the adaptive setting (up to 3 drafted tokens, confidence
  cut 0.9) with 64 MiB of headroom, prefill chunk 128, key-only FP8 global KV and an FP8 sliding ring, vision tower
  offloaded with 70 image tokens. The helper costs memory, so turning it off buys context (22,912 to 34,432 on A16)
  but costs about a third of the speed.
- **Measured on a different build.** The table above is from the development branch `research/gemma4-mtp-integration`
  (recipe commit `12b6dd362`). This branch now carries the same adaptive dense MTP, the `forum-iq3-16gb-compact`
  preset and a `memory-16gb` launcher that accepts a vision artifact (offloaded tower, 70 image tokens). The
  `memory-16gb` launcher defaults to adaptive MTP (`--draft-tokens 3 --spec-min-p 0.9`); an explicit `--draft-tokens N`
  stays fixed. The bare engine `--spec mtp` on a 31B stays fixed depth 1.
- The speeds are a 5090's; a real 16 GB card is expected to differ.

**PR-build result (simulated, not a real 16 GB card).** The same compact file (SHA-256 `ec06f83b…14b`) was started
with this branch's `infernix-serve.exe` and its generated `memory-16gb` launcher at the same two budgets, 2,054-token
prompt, 256 generated tokens (vision rows: one small image). "a3" is adaptive MTP, up to 3 drafts.

| Setting | A16 context | A16 generation | C16 context | C16 generation |
| --- | ---: | ---: | ---: | ---: |
| MTP on (a3) | 22,656 | 125.4 tok/s | 76,928 | 125.6 tok/s |
| MTP off | 34,176 | 81.7 tok/s | 88,448 | 81.5 tok/s |
| MTP on + vision | 16,832 | 153.4 tok/s | 71,104 | 151.6 tok/s |
| MTP off + vision | 28,352 | 83.6 tok/s | 82,560 | 83.6 tok/s |

- Every start kept at least the 64 MiB headroom, no spill appeared, and the output token ids matched the same-context
  unballasted 32 GB-card baselines in all 11 comparisons. The MTP transaction test (31B, chunks default and 1024) and
  a 26B adaptive law smoke also passed on this build (the full 26B law study, a larger test, passed later; it is not
  a small-card test). Draft acceptance with MTP on was 0.658 (150 of 228 drafts) on
  the text prompt.
- The A16 request for a fixed 33,792-token context with MTP on was refused before ready (the headroom rule above); MTP
  off at the same context started at 74.4 tok/s. At C16 the same context with MTP on ran at 99.0 tok/s.
- These are timing rows from one simulated card, with no numeric pass line; they are the same class as the
  development-build rows, not an improvement over them. A real 16 GB card can differ. The adaptive-versus-fixed
  speed comparison ([cross-engine page](performance/gemma4.md#adaptive-mtp-versus-fixed-d2-pr-build-32-gb-card)) was
  measured on an RTX 5090 without a small-card simulation: no 16 or 24 GB speed claim about adaptive MTP exists.

**Where the vision weights go.** On 16 GB the vision tower's weights are kept in ordinary system RAM and streamed to
the GPU only while an image is encoded, instead of sitting in video memory. That frees about 0.5 GiB of VRAM for
context and the MTP helper (the simulated plans fit with the tower in system RAM and did not fit with it resident
on A16). It costs a few milliseconds per image and needs pinned system RAM; see
[image input](gemma4-vision.md#vram).

**A fixed context that is too big now refuses.** If you ask for an explicit `--max-context` the card cannot hold with
the safety headroom left over, the server refuses at startup with a message to free GPU memory and restart, rather than
starting and running into shared memory. In the simulation, a 33,792-token fixed context with MTP on at A16 was
refused this way before any model work began, while the same context with MTP off started and ran (74.7 tok/s on a
32,774-token prompt). A `--plan` is an estimate made before the weights load and can still say it fits, so trust the
startup result. This is the engine's rule since commit `8310cb71a`: vision memory is reserved once, and every normal
(non-shared-memory) start, including a fixed context, checks the final free-memory headroom.

## Build the compact file and start it

Build from the checkout (not a download), from a Hugging Face BF16 31B checkpoint and its matching assistant. The
recipe is research-only: IQ2_S in the dense feed-forward layers has no quality measurement, so expect more KL than the
measured 16 GB recipes (how much is unknown). It needs the forum roleplay corpus for an own-model importance matrix and
GPU-enabled `llama-imatrix`/`llama-quantize` ([IQ3 path](weight-conversion.md#create-the-smaller-iq3-files-from-hf-bf16)).
The preset exists on this branch (`forum-iq3-16gb-compact`).

```text
python -m tools.convert.gemma4_build --preset forum-iq3-16gb-compact --model "<BF16-dir>" --assistant "<assistant-dir>" --with-vision --rp-raw "<forum-parquet-dir>" --rp-against "<eval-text-or-dir>" --llama-cpp "<llama.cpp-bin-dir>" --llama-cpp-source "<llama.cpp-source>" --out-dir "<out>" --work-dir "<scratch>" --serve "<absolute-infernix-serve.exe>" --yes
```

The builder writes a `serve-<name>.cmd` that already uses the `memory-16gb` profile (adaptive MTP, up to 3 drafts, cut
0.9, unless you pass an explicit `--draft-tokens`; with an artifact that has an assistant it tries MTP first and falls
back to MTP off when only that fits). To make one for an existing file,
or to ask for a particular behaviour (add `--vision` for images):

```text
python -m tools.convert.gemma4_build launcher --artifact "<compact.ninfer>" --serve "<absolute-infernix-serve.exe>" --out "<out>/serve-16gb.cmd" --profile memory-16gb --host 127.0.0.1 --vision
python -m tools.convert.gemma4_build launcher --artifact "<compact.ninfer>" --serve "<absolute-infernix-serve.exe>" --out "<out>/serve-16gb-nomtp.cmd" --profile memory-16gb --host 127.0.0.1 --no-mtp
```

`--assistant-encoding` accepts `fp8`, `q4-g32` or `q4-g256` (the compact default is `q4-g256`, the smallest). Run
the generated `.cmd` in a terminal, or check it with
`python -m tools.convert.gemma4_build serve-check --launcher "<out>/serve-16gb.cmd"`. Plan before you start (below).

## What uses the memory

- **Weights** of the artifact (file size is not the VRAM figure), the **MTP assistant** (about 410 MiB on the 26B,
  464 MiB on the 31B; the 16 GB launchers plan with it first and retry without it), and the **vision tower**
  (about 0.58 GiB for the default Q8 tower, on the GPU or in system RAM).
- **KV cache**: grows with context; key-only global FP8 KV roughly halves the global plane. The sliding **ring** is a
  separate choice (BF16 or FP8).
- **Workspace and CUDA-graph allowance**: scales with `--prefill-chunk`.
- **Headroom** (`--vram-headroom-mib`): VRAM the sizing deliberately leaves for the display and other programs.
- **Host RAM**: the prefix cache (`--host-context-mib`, 8192 MiB by default), pinned RAM for an offloaded vision tower
  or embedding, and the 26B frame tier's host experts. No host-RAM minimum is qualified.

**Windows shared GPU memory is not free VRAM.** When dedicated VRAM is full, the Windows driver can page GPU
allocations into *shared GPU memory*, which is system RAM reached over PCIe. The start still "works", but decode and
prefill collapse. The server refuses a host-paged start unless you pass `--allow-shared-memory` (an explicit last
resort, never a fit).

## Plan before you start

`--plan FILE` sizes a start without loading the model and exits 0 (fits), 3 (does not) or 1 (no plan). Use the
server flags from your generated command, including KV, MTP and vision, and append `--plan plan.json` to the **server
invocation**, not the builder (set `$Serve` and `$Artifact` as in the [guide](gemma4-guide.md)). Read `fits` and
`error` first, then `gpu.free_bytes`, `vram.kv_tokens` and `vram.left_bytes`. `max_context` is `null` for an explicit
`--max-context` (the value is yours) and only measured by an `auto` plan. A plan reads free memory *before* the
weights; compare it with a start only under the same free memory, and close other GPU programs first.

## Symptoms, diagnostics, safe flags

| Symptom | Diagnose | Safe flags (change one at a time) |
| --- | --- | --- |
| Start refuses: required headroom is no longer free | `--plan`; the refusal prints free MiB, headroom and context | Lower `--max-context`, turn off MTP (`--no-mtp`), drop `--vision`, close GPU programs. Do **not** lower headroom to squeeze under the line |
| Start refuses with `cannot fit the minimum usable 9216 tokens` | `--plan`: `fits`, `error`, `gpu.free_bytes` against the weights | Free VRAM; a smaller chunk (`--prefill-chunk 256` or `128` where the profile allows); `--no-mtp` |
| Explicit context refuses (`KV capacity cannot hold --max-context`) | plan the same N; compare `vram.kv_tokens` | Lower the context; key-only global KV (on by default on `memory-16gb`, `dc26b-24gb`, `dc26b-16gb`; the dense 24 GB form above passes it explicitly); `--context auto` |
| Auto context is smaller than hoped | Read the actual KV capacity in the startup log | Free VRAM or lower the chunk |
| Starts but decode or prefill is slow; Task Manager shows **Shared GPU memory** growing while **Dedicated** is near full | Task Manager -> Performance -> GPU | Treat as a spill: lower context and chunk, drop vision, `--no-mtp`. Never fix it with `--allow-shared-memory` |
| Vision start refused or image rejected | Plan with `--vision`; image soft tokens + 2 against the chunk | `--vision-max-soft-tokens 70` at chunk 128 (`140` at 256); `--vision-offload on`; or text only |
| 26B `dc26b-16gb` decodes slowly | The plan's `prefill_cold_per_layer` (64, 72 or 80) | Expected on the frame route: deeper cold levels trade VRAM for slower decode; the launcher already picked the shallowest level that safely fits, so the only lever is freeing VRAM (fewer desktop programs, drop vision) to let a shallower level hold |

**Do not lower the VRAM margin to force a fit.** `--vram-headroom-mib` below the profile default only moves the
failure to a later request or into shared memory. Reduce context, chunk or features instead.

## Report checklist for physical testers

Share only what is listed; strip everything else.

- GPU model and VRAM, driver version, Windows build, whether a display is attached to this GPU, and the *kinds* of other
  GPU programs open (browser, game, capture), not their names or content.
- Infernix revision (the startup log's build line), the artifact's family (26B-A4B or 31B), preset or recipe label, and
  file size; no paths, usernames or hostnames.
- Builder and server flags with all local paths, addresses and secrets removed.
- From `plan.json`: `fits`, sanitized `error`, `gpu.free_bytes`, `vram.kv_tokens`, `max_context`, `vram.left_bytes`.
- Startup-log lines on resolved context, chunk, placement and drafting mode; whether the start was refused, and the
  first refusal sentence.
- Task Manager readings during a run: Dedicated and Shared GPU memory, before and at the peak.
- Prompt length, `max_tokens`, decode and prefill speeds the server reports, whether vision or thinking was on, and
  MTP-on / MTP-off comparisons if you ran them.
- No prompt text, replies, images, API keys or addresses. A result from one card is an observation, not a
  qualification of that card or of the preset.

## Where the evidence is

The compact 31B rows were measured on an RTX 5090 with memory ballast reserving VRAM to simulate the 16 GB budgets
(A16 and C16 above); the generated token ids matched same-context unballasted baselines on the same card. The
development-build run quoted above is earlier than this branch. The build of this branch (`5b84598d4`, December 2026)
was requalified under the same simulation: 20 plans and 27 starts, no gate failures and no spill lines. These
numbers are a simulation on one card, not a physical 16 GB card. All 16/24 GB rows in this repository are
ballast-simulated. The 24 GB evidence has two strands. The **mixed-A** strand (2026-12-19, historical) is
plan-only and all-refusing: chunk-2048 plans with a BF16 ring and with an FP8 ring refused every cell;
a chunk-512 FP8-ring plan fit only auto-context 13,888/21,568 tokens. The **dense** strand (2026-12-19) contains actual starts of
`best-medium`/`best-small` with the explicit flag set above: six long runs completed on prompts of 32,250 / 65,018 /
130,554 tokens with 256 generated tokens each (greedy), requested context held exactly (`kv_capacity` 32,768 / 65,536
/ 131,072), and two planned no-fit cells (chunk 512 without key-only; chunk 2048 key-only on `best-medium` at 65,536)
were refused before start, as intended. Long-prompt detail: MTP acceptance fell from about 0.92 at 32k prompts to
0.59–0.63 at 64k/131k, so the reported decode rate drops accordingly — a prompt-length observation at 256 generated
tokens, not a speed ranking, and only a 256-token generation budget was measured (no long-output capacity run). The 2026-12-19 compact16 attempt is the first with starts on the original Wicked Stuff compact artifact (`03e73f9e…`, text+mtp+vision, generated `memory-16gb` launcher): 20 plans (17 fit; 3 `--max-context auto` cells refused as unable to hold the 9,216-token minimum) and 15 starts (1 refused), no gate failures, no spill, output ids matching the unballasted baselines in all 11 comparisons. Start rows (context / decode tok/s, A16 / C16; text rows a 2,054-token prompt + 256 output, vision rows a 94-token image prompt): MTP on 23,680 / 73,408 at 104.7 / 94.3, MTP off 37,568 / 84,288 at 63.9 / 58.1; with the offloaded vision tower MTP on 22,336 / 68,416 at 115.9 / 103.4, MTP off 32,256 / 79,616 at 65.9 / 60.7. Boundary refusal: the A16 fixed 33,792-token probe with MTP on was refused before ready by the pre-ready headroom guard (free 17 MiB against the required 64 MiB headroom); the other three 33,792 probes ran clean (MTP off 70.4 / 71.3 tok/s, MTP on C16 97.8). The tables above are earlier historical measurements (development branch and PR build, different artifact) and keep their own numbers.

**The 26B small-card simulation runs (2026-12-19) are the same kind of simulation.** A 32 GB RTX 5090 was ballasted to hold
free memory at a target of 14,357 MiB (16 GB class) or 23,170 MiB (24 GB class) — a controlled environment, not a
physical 16 or 24 GB card. Each run served a 32,768- or 65,536-token prompt plus 128 generated tokens. On the
simulated 24 GB profile, all experts stayed on the GPU and the process peaked at 370 MiB of shared GPU memory.
That counter can include pinned buffers and host-visible mappings. It does not identify the allocation
type or show whether Windows moved data out of dedicated VRAM.
On the simulated 16 GB profile, the peaks were 7.4, 8.1 and 8.9 GiB with 64, 72 and 80 cold experts per
layer, respectively. The pinned expert banks and 1.375 GiB host embedding account for most of this usage.

Task Manager's system-wide dedicated memory includes the ballast. The figures above are shared memory
for the inference process alone. These counters cannot tell us whether Windows paged any GPU allocations
into system RAM. The timings describe the simulated budgets, not speeds on physical 16 or 24 GB cards.
