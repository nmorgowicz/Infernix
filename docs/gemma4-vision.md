# Gemma 4 image input

Gemma 4 (31B dense and 26B-A4B) reads images through its own vision tower. Vision is **off by default**: a
text-only start allocates nothing for it and its output is byte-identical with and without the tower in the file.
You opt in at start (`--vision`) with an artifact that carries the tower.

This page covers turning it on, getting a vision-capable file, the image token budget (the one knob that matters),
the memory it costs, and the limits you should know about. Image input only: Gemma 4 video and audio are still
refused. For the engine internals see [Gemma 4 model](maintainer/gemma4-model.md#images-in-the-language-model-vision-slice-v4).

## Turn it on

```
infernix model-with-vision.ninfer --vision --messages chat.json
infernix-serve model-with-vision.ninfer --vision
```

`--messages` takes OpenAI-style content parts; an `image_url` part may be a local path, an HTTP(S) URL or a base64
data URI. Several images in one prompt are fine (each is expanded and masked on its own). The server accepts the
same parts on `/v1/chat/completions`, `/v1/responses` and the Anthropic route.

| Flag | Meaning |
| --- | --- |
| `--vision` | load the tower and accept images; without it, a prompt with an image is refused (`vision_disabled`) |
| `--vision-offload auto\|on\|off` | where the tower lives; see [VRAM](#vram) (default `auto`) |
| `--vision-max-soft-tokens N` | the image token budget: 70, 140, 280, 560 or 1120 (default 280); must fit the prefill chunk |
| `--gemma4-fp8-prefill-split-k off\|on` | Dense FP8 prefill schedule: `off` (default) avoids clustered K reduction, preserving output bits across call widths; `on` restores the previous K-split route |

The launcher's configure page exposes `--vision`, `--vision-offload`, `--vision-max-soft-tokens` and
`--gemma4-fp8-prefill-split-k`.

On the 26B, the default schedule and image-span fixes made six chunk/ring straddle cases
bit-identical between chunk sizes 512 and 2048 (90/90 answer-position argmax matches). Selecting
`on` restores the earlier FP8 K-split schedule and does not guarantee this identity. The 31B
still has width-dependent numerical differences; do not assume cross-chunk bit identity there.

A server-wide `--vision-max-soft-tokens` is the cap. A request may lower or raise the budget for its own prompt with
the field `vision_max_soft_tokens` (same five values); a request above the server's cap is clamped to it.

## Get a vision-capable file

A vision file is the ordinary text artifact plus a `vision` component (the tower, its processor settings and the
budget metadata). Text weights are not touched. Two ways to get one:

1. **Convert with the tower**: add `--with-vision` to the Gemma 4 build (`python -m tools.convert.gemma4_q4 convert`
   and `tools.convert.gemma4_26b`, and the preset builder). `--vision-tower q8|fp8|bf16` picks the stored encoding
   (below). `--vision-only` writes just the tower as a small artifact.
2. **Graft onto an existing text-only file** without re-converting it (the text objects are copied byte for byte):

   ```
   python -m tools.convert.gemma4_q4 convert --model <HF checkpoint> --out vision-tower.ninfer --no-mtp --vision-only --vision-tower q8
   python -m tools.convert.graft --into model-text-only.ninfer --graft vision=vision-tower.ninfer --out model-with-vision.ninfer
   ```

   The graft refuses a tower whose geometry or text hidden size does not match the target, and never overwrites its
   output.

| `--vision-tower` | Stored size | Notes |
| --- | --- | --- |
| `q8` (default) | ~0.58 GiB (594 MiB loaded) | Q8_G32 matrices, FP8 for the large MLP projections, BF16 norms and position table |
| `fp8` | ~0.56 GiB | smallest; 2 % per-row ceiling in the conversion gate |
| `bf16` | ~1.07 GiB | the parity reference; use it when you want the tower out of the error budget |

All three give comparable image answers: against an unquantized Hugging Face reference the three encodings measured
within noise of one another on both models (mean KL 0.14–0.26 on 26B-A4B, 0.10–0.12 on 31B over 4 images, 81 scored
positions; the text-only floor of the quantized trunk is 0.14 and 0.25). Prefer `q8` unless you have a reason.

## Image token budget

An image costs a number of *soft tokens* in the prompt. The budget is a **cap**: the image keeps its aspect ratio,
is resized to a 48-pixel grid (16-pixel patches pooled 3 x 3) so that it yields at most `budget` tokens, plus a
`begin-of-image` and an `end-of-image` token. A wide or tall image yields fewer.

- **Allowed values: 70, 140, 280, 560, 1120.** Anything else is rejected. **Default 280**, as in Google's processor,
  Hugging Face, vLLM and llama.cpp.
- **A bigger budget helps documents, not chat.** From the Gemma 4 report (same checkpoints):

  | Benchmark | 31B @280 | 31B @1120 | 26B-A4B @280 | 26B-A4B @1120 |
  | --- | --- | --- | --- | --- |
  | MMMU Pro | 75.8 | 76.9 | 73.2 | 73.8 |
  | MATH-Vision | 83.4 | 85.6 | 80.3 | 82.4 |
  | InfographicVQA | 82.8 | **92.0** | 77.8 | **89.3** |
  | OmniDocBench 1.5 (lower is better) | 0.201 | **0.131** | 0.269 | **0.149** |

  Use 1120 for documents, screenshots, tables and OCR; keep 280 for everyday chat. 70 and 140 only help a card
  that is out of KV.
- **The whole image must sit inside one prefill chunk** (budget + 2 <= chunk). A budget that does not fit is
  **refused at start**, never silently downscaled:

  ```
  error: gemma4 vision soft-token budget 560 (plus boi/eoi) does not fit the 512-token prefill chunk
  ```

  Chunk 2048 profiles allow every budget; chunk 1024 allows up to 560; a **512-token chunk is limited to 280**
  (measured on both models: 280 starts at chunk 512; 560 and 1120 are refused at chunk 512, 1120 is refused at
  chunk 1024, 560 starts at chunk 1024). The generated 24 GB and 16 GB launcher profiles (`dc26b-24gb`,
  `dc26b-16gb`) use chunk 2048 at every context (operator 2026-12-10), so every budget fits them; an explicit
  smaller `--prefill-chunk` limits the budget again by the ladder above.
- To ask for 1120: `--vision-max-soft-tokens 1120` at start (needs `--prefill-chunk 2048`), or
  `"vision_max_soft_tokens": 1120` on a request to a server whose cap allows it.

### Measured cost per budget

One 640 x 480 picture, RTX 5090, chunk 2048, MTP off, Q8 tower, greedy. Prompt tokens include about 31 tokens of
question and template. The prefill column is the whole prompt (tower plus language model) in a cold process;
the tower column is the warm tower alone for the patch grid of that budget (`budget x 9` patches). KV per image is
the global-layer rows the image adds (FP8 K and V; the sliding rings are fixed size and do not grow with images);
the key-only profile halves it.

| Budget | Prompt tokens | Tower resident / offloaded (ms) | Prefill 26B / 31B (ms) | KV per image 26B / 31B (MiB) |
| --- | --- | --- | --- | --- |
| 70 | 94 | 11 / 25 | 180 / 92 | 0.7 / 2.8 |
| 140 | 161 | 19 / 28 | 204 / 115 | 1.4 / 5.5 |
| **280** | 297 | 40 / 46 | 222 / 148 | **2.8 / 11** |
| 560 | 571 | 96 / 99 | 302 / 268 | 5.5 / 22 |
| 1120 | 1095 | 273 / 273 | 513 / 477 | 11 / 44 |

The KV figures come from the engine's reported global KV size (26B-A4B 10.1 KiB per token, 31B 40.3 KiB per token)
times the image's tokens (the numbers above use the full budget); an image costs context positions equal to its
tokens, which is the larger cost at 1120.

Two images in one prompt add up (567 prompt tokens for the 640 x 480 and 240 x 336 pair at 280) and decode the same
with MTP on and off.

## VRAM

`--vision-offload` decides where the tower's weights live.

| Mode | Tower | Cost |
| --- | --- | --- |
| `off` (resident) | on the GPU, 594 MiB (Q8) | none at encode time |
| `on` | in pinned system RAM, streamed through an 89.5 MiB staging window per encode | **-541 MiB** of VRAM after load (peak -454 MiB); the encode is the same bytes, so the image rows are bit-identical; small images pay about 14 ms (70 tokens) to 7 ms (280), large ones nothing (1120: 273 ms either way) |
| `auto` (default) | resident, unless the resident plan does not fit: the start then streams the tower from pinned RAM (expert offload is one way the resident plan runs out of room, not the rule) | `auto` also keeps the tower resident when the fixed context's KV capacity would not fit without the saved memory; it is the Gemma 4 decision the measured fits below show, not a flag value the engine ignores |

Measured fits on the 16 GB tier (26B-A4B `dc26b-f64-d`, MTP, prefill chunk 2048, FP8 KV, `--vision --vision-offload auto`):

| Context | Prefill cold-expert tier | Offload | Fits | Headroom (MiB) | Decode (tok/s) |
| --- | --- | --- | --- | --- | --- |
| 131k | 64 | on | yes | 2229 (resident 1693) | 55.6 |
| 262k | 64 | auto (picks offload) | yes | 1585 | 49.8 |
| 262k | 72 | on | yes | 2440 (resident 1747) | 45.8 |

A resident tower at 262k / cold 64 does not fit; `auto` now picks offload there.

## Quality

Measured against an unquantized Hugging Face fp32 reference on two pictures (40 answer positions), the 280 and the
1120 budgets are both at the quantization floor of the trunk: mean KL 0.20 (280) and 0.30 (1120) on 26B-A4B, 0.15
and 0.09 on 31B. The 26B mean is carried by a few positions (median 0.002-0.006); see the limit below.

## Known limits

- **26B-A4B routing is sensitive on image prompts.** The expert routers are close to uniform on image rows, so any
  rounding difference (quantization, a different tower encoding, a different chunk size, even Hugging Face's own
  bf16 run against its fp32) flips about 55-58 % of the top-8 expert choices on image columns, against 12-22 % on
  text columns. The effect is on a handful of answer positions (one position can show a KL of 3-5 while its
  neighbours are near zero), so judge 26B image quality by mean KL or NLL over many positions, not by the worst
  position. It is an inherent property of the model, not a defect of the image path; the same prompts on the 31B
  dense model are smooth.
- Image input only: video is refused (`gemma4 vision supports images; video is not supported`) and so is audio.
- The tower is an input encoder: decode, MTP drafting and speculative rounds never see an image row, and the prefix
  cache never shares state between two prompts with different images, even when their placeholder tokens match.
  On the 26B-A4B the two host expert tiers combine differently with images and MTP: the dynamic
  `--gemma4-offload-frames` tier accepts `--vision` (the `dc26b-16gb` `auto` cold ladder prices the vision
  choice at each rung) and MTP drafts; the static `--gemma4-host-experts` prefix refuses MTP at startup and
  is exclusive with `--gemma4-offload-frames`.
- The text path is unchanged: a text-only prompt on a `--vision` server, the same file started without `--vision`, and
  the original text-only artifact produce the same tokens and the same perplexity (checked for greedy ids with MTP on
  and off and for a 512-token perplexity run on both models).
