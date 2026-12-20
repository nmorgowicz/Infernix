# Weight conversion

Infernix's converter creates `.infernix` artifacts from local weights and a Python recipe; the
container is the one NInfer named `.ninfer`, and Infernix loads either extension, so the examples
below that write `.ninfer` work unchanged with `--out <name>.infernix`. A recipe
can reuse an official conversion, change selected layers or projections, combine sources, or call
your own conversion method. The artifact contains the resulting configuration, encoded weights,
logical bindings and frontend resources.

Run the commands below from the repository root.

## Upgrade an existing v2 artifact

The offline upgrade tool supports the official Qwen3.6/3.8-27B groupwise-int and NVFP4 artifacts,
and Qwen3.6-35B-A3B groupwise-int. Update your checkout to the current `master` and
[rebuild Infernix](../README.md#build-from-source), then run with Python 3.11:

```bash
python3 tools/upgrade_ninfer_v2_to_v3.py \
  models/qwen3_8_27b_nvfp4.ninfer \
  models/qwen3_8_27b_nvfp4.v3.ninfer
```

The output must use a new path. After upgrading, use it directly or rename it to replace the
original file. Stored weight values and formats are preserved. The upgrade also installs the
matching template from `tools/chat_templates/`. Published SHA-256 checksums apply only to
downloaded files.

## Start with an official recipe

Source-weight conversion requires a Python 3.11 environment with PyTorch and NumPy. It uses CUDA
by default; `--device cpu` selects CPU conversion, and `--workers N` converts up to N weight objects
at once on the CPU (written in order; each in-flight object, at most 2N, is held whole in RAM, and
`--max-buffered-bytes`, default 8 GiB, bounds their total; a larger object converts alone). The
input paths below are placeholders for your local checkpoint directories. A Safetensors checkpoint
is read through its `model.safetensors.index.json`; without one, `model.safetensors`, or else every
`*.safetensors` file in the directory (a tensor stored in two of them is rejected).

For Qwen3.6-27B floating-point source weights:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe qwen3_6_27b \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --proposal \
  --name qwen3.6-27b \
  --out models/qwen3_6_27b.ninfer
```

`--components` defaults to `text`. Include only the optional components you want to distribute.
`--proposal` adds the indexed proposal head used by speculative decoding. Its rows are the most
frequent tokens of a token ranking, the repository's by default
(`--ranking tools/freq_corpus/fixtures/ranking/ranking.train.counts.i64`), and it keeps 131,072 of
them by default (`--proposal-rows`). The ordinary full-vocabulary output head is retained.

The built-in recipes are ordinary Python functions in
[`official_recipes.py`](../tools/convert/official_recipes.py):

| Recipe | Main representation choices | Additional source |
|---|---|---|
| `qwen3_6_27b` | Q4/Q5 projections, Q6 vocabulary weights | None |
| `qwen3_8_27b` | Q4/Q5 projections, Q8 vocabulary weights | None |
| `qwen3_8_27b_q6` | Q4/Q5 projections, Q6 MLP gate/up, Q8 vocabulary weights | None |
| `qwen3_6_35b_a3b` | Q4 experts, Q5/Q6 expert down, Q8 shared/projection weights | None |
| `qwen3_6_27b_nvfp4` | Imported NVFP4, selected BF16 projections, Q8 vocabulary weights | `quantized` |
| `qwen3_8_27b_nvfp4` | Imported NVFP4/FP8, FP8 embedding generated from BF16 | `quantized` |
| `qwen3_8_27b_nvfp4_nvidia` | NVIDIA's ModelOpt mixed NVFP4/FP8 27B exports (`nvidia/Qwen3.8-27B-NVFP4`, and `-NVFP4-QAD`, whose GDN projections are NVFP4 in 38 of 48 layers) in the formats of NInfer's official 27B artifacts: every text projection imported in its stored encoding, NVFP4 (A4 permitted) or per-tensor FP8 (A8 permitted), their FP32 scales as a divisor and BF16 row scales (below); FP8 embedding from BF16, Q8 vocabulary weights (A16) re-quantized from the NVFP4 head; an MTP stem the checkpoint lacks from `mtp` (below); a selected DFlash2 drafter stores its MLP gate/up as NVFP4 (`nvfp4_mse`, A16) and the rest as Q8 | `quantized`; `mtp` when the checkpoint has no MTP stem |
| `qwen3_8_27b_nvfp4_nvidia_exact` | The same exports bit-exact (below): NVFP4 as `nvfp4_mul` with NVIDIA's multiplier and input scale (W4A4), FP8 as `fp8_e4m3fn_row_f32` with its static input scale (W8A8), the NVFP4 head as `nvfp4_mul`, every BF16 tensor (embedding, vision) kept; only the drafters re-quantized | `quantized`; `mtp` when the checkpoint has no MTP stem |
| `qwen3_8_27b_nvfp4_orcarouter` | orcarouter GPTQ layout: imported NVFP4 MLP for layers 0–55, imported FP8 for the last eight layers' MLP and every attention/GDN projection, FP8 embedding and vocabulary weights from BF16 | `quantized` |
| `qwen3_8_flash_next_nvfp4` | Qwen3.8-Flash-Next recipe A: every tensor as NVIDIA stores it (routed experts as exact `nvfp4_mul` banks, the FP8 n-gram table in its own volume); only the MTP drafter re-quantized (Q8 projections, Q4 experts) ([guide](qwen3_8-flash-next.md)) | None |
| `qwen3_8_flash_next_nvfp4_dense8` | Recipe B (Dense8): recipe A plus Q8 for the dense projection classes that dominate per-token weight reads (GDN, QSA output, shared experts, hyper-connection mixers, PLE projections, `lm_head`) | None |
| `qwen3_8_flash_next_nvfp4_qad` | NVIDIA's Qwen3.8-Flash-Next-NVFP4-QAD, bit-exact: routed experts as recipe A's W4A4 `nvfp4_mul` banks, the NVFP4 shared experts as one-record banks of the same layout (W4A4, run as the routed call's last job), MXFP8 GDN/QSA/indexer projections as `fp8_e4m3fn_g32_e8m0`, every BF16 tensor kept, recipe A's FP8 n-gram volume (`--ngram-reuse`); only the drafter re-quantized ([guide](qwen3_8-flash-next.md#nvidia-nvfp4-qad-checkpoint)) | None |
| `qwen3_8_flash_next_nvfp4_qad_dense8` | The same, plus `q8_g32_fp16` for the classes still BF16: hyper-connection mixers, PLE projections, final mixer and `lm_head` | None |
| `qwen3_8_flash_next_fp4_local` | NVIDIA's QAD Qwen3.8-Flash-Next-FP4-Local, bit-exact: `nvfp4_mul` expert banks (NVFP4-CSF scales restored) with their calibrated activation scales, run W4A16 by default and W4A4 with `--expert-a4-activations`, MXFP8 GDN/QSA/shared-expert projections as `fp8_e4m3fn_g32_e8m0`, the NVFP4 vision MLPs and merger as dense `nvfp4_mul` in `nvfp4_rg16_v1`, FP32 norms kept, the NVFP4 n-gram table in its own volume; only the drafter re-quantized ([guide](qwen3_8-flash-next.md#nvidia-fp4-local-checkpoint)) | None |

These names select conversion choices. Runtime execution is selected from the architecture,
configuration and actual bindings stored in the artifact. `--name` sets the public model name;
it does not select kernels.

`qwen3_8_27b_q6` differs from `qwen3_8_27b` in one place: the MLP gate and up projections carry Q6
instead of Q4. Those two parameters are 43% of the text weights, and at 4.25 bits per weight Q4
leaves precision unused there (11.5% relative weight error against 2.6% for Q6 at 6.25 bits per
weight). The vocabulary endpoints deliberately stay Q8, which at 8.5 bits per weight already
outranks Q6.

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_q6 \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b-q6 \
  --out models/qwen3_8_27b_q6.ninfer
```

Measured with `infernix-perplexity` over a 47,917-token corpus at `--context 4096 --stride 2048`
with `--kv-dtype int8`, this artifact scores 1.520765 against 1.524538 for `qwen3_8_27b` and
1.530857 for `qwen3_8_27b_nvfp4`.

The FFN evaluates a Q6 gate/up pair through its existing materialized decomposition (the generic
`linear` op followed by `silu_mul`) rather than the fused `linear_swiglu` op, which has no Q6
variant. That decomposition costs nothing measurable: forcing the fused Q4 route through the same
decomposition moves the corpus perplexity from 1.524538 to 1.524618.

For a Qwen3.8-27B NVFP4/FP8 artifact with DFlash2:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_nvfp4 \
  --source quantized=/path/to/Qwen3.8-27B-NVFP4 \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_nvfp4.ninfer
```

MTP and Vision use the main source. DFlash and DFlash2 use the corresponding named source, supplied
as `--source dflash=PATH` or `--source dflash2=PATH`. An artifact may contain several optional
components; the Engine loads only the ones selected at startup, including at most one speculative
backend. Component availability and startup selection are independent.

A drafter can instead be copied byte for byte from an existing artifact of the same target
geometry: `--graft dflash2=ARTIFACT` (or `dflash=`) keeps that artifact's stored objects, bindings
and Uses, and the new artifact's own heads read the drafter's final hidden state, as a converted
drafter's. The copy is refused unless its bindings and Uses are exactly those of a drafter of its
config over the new target. A grafted drafter is not also named in `--components` or `--source`.

When upstream republishes one component and keeps every other tensor (Qwen4-35B-A3B's MTP drafter on
2026-12-07), `--refresh mtp=ARTIFACT` converts only that component's objects again and copies every
other object of the existing artifact byte for byte. Give the recipe, components, sources and options
the artifact was converted with (its `.conversion.json` records them): every refreshed object must
keep its id, format, layout and shape, and each refreshed parameter its binding and Uses, or nothing
is written. An object a kept parameter or kept Use also reads (an activation divisor shared between the
drafter and the main model, for example) cannot be refreshed alone: name every component that reads
it. The new artifact keeps the existing directory, n-gram binding and grafts, records the
refresh under `provenance.refreshed`, and gets its own `artifact_id`. Several components are named
with commas (`--refresh mtp,dflash2=ARTIFACT`); each must also be in `--components`.
For NVIDIA's QAD 27B, whose export keeps the MTP decoder layer but omits its stem (`mtp.fc` and the
three MTP norms; the layer is byte for byte `nvidia/Qwen3.8-27B-NVFP4`'s), the stem comes from a
Safetensors file holding those four tensors. Its bit-exact conversion:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B-NVFP4-QAD \
  --recipe qwen3_8_27b_nvfp4_nvidia_exact \
  --source quantized=/path/to/Qwen3.8-27B-NVFP4-QAD \
  --source mtp=/path/to/mtp-stem.safetensors \
  --graft dflash2=/path/to/qwen3_8_27b_nvfp4-nvidia.ninfer \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --device cpu --workers 8 \
  --name qwen3.8-27b-nvidia-nvfp4-qad \
  --out models/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix.infernix
```

`qwen3_8_27b_nvfp4_nvidia_exact` keeps every word and FP32 scale NVIDIA stores: NVFP4 as `nvfp4_mul` in
`block_scale_k16_m128x4_v1` (its `weight_scale_2` the multiplier, its `input_scale` the A4 inputs'
activation scale), per-tensor FP8 as `fp8_e4m3fn_row_f32` (`weight_scale` in every row, `input_scale`
the static A8 scale), the NVFP4 head likewise, and the BF16 embedding and vision tower as stored; only
the drafters are re-quantized. The engine runs these with NVIDIA's served arithmetic: 4-bit NVFP4 and
static 8-bit FP8 prompt activations (fl32(1 / `input_scale`) encodes, fl32(`input_scale` ×
`weight_scale_2`) scales an NVFP4 product), 16-bit decode, and `--a16-activations` for 16-bit
everywhere. Its artifact is Infernix-only: NInfer has neither form at these shapes.

`qwen3_8_27b_nvfp4_nvidia` writes the formats of NInfer's official 27B artifacts instead. Its NVFP4 and FP8 words are imported as
stored, but two of their FP32 scales are not: an NVFP4 matrix keeps the FP32-rounded reciprocal of
`weight_scale_2` as its divisor, and an FP8 matrix its per-tensor `weight_scale` rounded to BF16 in
every row (on the QAD checkpoint only 2 of 306 NVFP4 global scales are powers of two, and BF16
rounding rescales 89 of its 94 FP8 matrices, by up to 0.33 %), and it re-quantizes the head to Q8
(16-bit activations: NInfer serves the vocabulary projection in Q8, Q6 or FP8, and Q8 scored 0.0026
nats/token closer to the exact head than row-scaled FP8 on the QAD's quick corpus, for 0.5 % of NInfer's
decode), the embedding to row-scaled FP8 and the vision tower to grouped formats.

A Qwen3.8-Flash-Next DFlash2 drafter is converted on its own, into a companion artifact that runs
beside any Flash-Next artifact (`--spec dflash2 --draft-model FILE`): `--components dflash2` alone,
with `--model` naming any Flash-Next checkpoint for its config and tokenizer (no weights are read
from it):

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-Flash-Next-FP8 \
  --source dflash2=/path/to/Qwen3.8-Flash-Next-DFlash2 \
  --components dflash2 \
  --recipe qwen3_8_flash_next_dflash2 \
  --name Qwen3.8-Flash-Next-DFlash2-Infernix \
  --out models/Qwen3.8-Flash-Next-DFlash2-Infernix.infernix
```

The recipe stores the drafter as NInfer's official Qwen3.8-27B artifact stores its DFlash2:
`q8_g32_fp16` projections (absmax scales; the context K/V projections share the block's K/V words),
BF16 dynamic-convolution kernel projections, selector projection and codebooks, norms and base
kernels. The drafter reuses the main artifact's token embedding and its text or proposal head, so
the companion holds none of them (776 MB). See [container §4.3](maintainer/artifact-container.md#43-companion-artifacts).

A DSpine drafter (Tencent's `Qwen3.8-27B-DSpine-b16`) converts from its own checkpoint into a standalone artifact
that runs beside a Qwen3.8-27B artifact (`--spec dspine --draft-model FILE`, [DSpine](maintainer/dspine.md)):
`--components dspine`, `--model` naming the drafter's checkpoint:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B-DSpine-b16 \
  --components dspine \
  --recipe qwen3_8_27b_dspine_nvfp4 \
  --name Qwen3.8-27B-DSpine-b16-Infernix \
  --out models/Qwen3.8-27B-DSpine-b16-Infernix.infernix
```

The converter derives the code bridge's projection (the gate, predecessor-gate and value weights, one below the
other) and its sender table (each token's normalized code times the predecessor-gate and value weights, formed in
FP64 and rounded to BF16 once) from the checkpoint. `qwen3_8_27b_dspine_q8` stores every layer projection and the
feature projection `q8_g32_fp16`, the context K/V sharing the layer's K/V words, and the bridge BF16 (2.27 GiB:
NInfer-all's `dspine_q8` byte for byte but for the sender table's rounding, in 0.006 % of its bytes).
`qwen3_8_27b_dspine_nvfp4_mlp` stores the layers' MLP in NVFP4 (16-bit activations; 1.64 GiB), and
`qwen3_8_27b_dspine_nvfp4` the attention output, MLP and feature projection too (1.53 GiB); both keep the fused
query/key/value in Q8, which the drafter's query/key/value Op and the fused context materialization read.
`qwen3_8_27b_dspine_nvfp4` is the recommended one: on an RTX 5090 it decoded fastest of the three in every measured
case (0.9-2.2 % faster than Q8, 0-0.5 % faster than NVFP4-MLP) and leaves the most VRAM for KV cache, with 0.4-1.0 %
fewer accepted drafts than Q8 on varied text. The drafter only proposes tokens the model verifies, so its format
changes acceptance and speed, never output.

Tencent's DSpine2 drafter of Qwen4-35B-A3B ([tencent/Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8))
converts from its own checkpoint into a standalone artifact that runs beside any Qwen4-35B-A3B artifact
(`--spec dspine --draft-model FILE`, [DSpine2](maintainer/dspine2.md)):

```bash
python3 -m tools.convert \
  --model /path/to/Qwen4-35B-A3B-DSpine2-b8 \
  --components dspine2 \
  --recipe qwen4_35b_a3b_dspine2_nvfp4 \
  --name Qwen4-35B-A3B-DSpine2-NVFP4-Infernix \
  --out models/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix
```

It stores neither the embedding nor the head (the model's bind at load). The converter folds the reference's gates and
scales into their projections (each product formed in FP64 and rounded to BF16 once), concatenates the projections
that read one input, and refuses a checkpoint whose config asks for other mathematics than Tencent's reference.
`qwen4_35b_a3b_dspine2_nvfp4` (recommended, 389 MB, published as
[Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix)) stores the 14 projection shapes the NVFP4 linear registers for it
in NVFP4 (MSE scales, 16-bit activations) and the rest Q8; `_nvfp4_mlp` only the MLP (570 MB), `_q8` every projection
Q8 (664 MB) and `_bf16` the checkpoint's values (1.25 GB). On an RTX 5090 the three quantized ones decoded within 2 %
of each other greedy, and Q8 11 % slower sampled at one request; NVFP4 leaves the most VRAM for KV cache.

Inkling 2 Mini's DFlash2 drafter ([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2))
converts the same way into a companion of any Inkling 2 Mini artifact (`--spec dflash2 --draft-model FILE`), with
`--model` naming an Inkling 2 Mini checkpoint or a folder holding only its `config.json` and tokenizer (no weights
are read from it) and the recipe `inkling2_mini_dflash2_nvfp4_mlp` (the recommended one, published in the `drafter`
folder of [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix/tree/main/drafter)):

```bash
python3 -m tools.convert \
  --model /path/to/Inkling-2-Mini \
  --source dflash2=/path/to/Inkling-2-Mini-DFlash2 \
  --components dflash2 \
  --recipe inkling2_mini_dflash2_nvfp4_mlp \
  --name Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix \
  --out models/Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix
```

The drafter's blocks start from the main artifact's normed token embeddings and draft from its text head or the
`--lm-head-draft` shortlist, so the companion holds neither. The converter checks the drafter's `target_config`
(architecture, hidden size, vocabulary, layers and the loop's 48 visits) against the checkpoint's, and the engine
checks it against the artifact's at load. `inkling2_mini_dflash2_nvfp4_mlp` stores every layer's MLP (gate/up and
down) in NVFP4 (`nvfp4_mse`, run with 16-bit activations) and the rest as the Flash-Next recipe does (515 MB);
`inkling2_mini_dflash2` stores it all that way, the MLP in `q8_g32_fp16` (635 MB). Against the Q8 companion the
NVFP4-MLP one took the same wall time over the agentic replay (-0.08 %), leaves 1.3 % more KV tokens and drafts 2-3 %
faster, but accepts slightly fewer drafts: on short prompts it ran 0.9-1.8 % slower
([measured](inkling2-mini.md#speed-and-memory-against-dspark)).

## Change part of a recipe

Save the following as `my_recipe.py`:

```python
from tools.convert.official_recipes import qwen3_6_27b


def configure(model, recipe, sources):
    qwen3_6_27b(model, recipe, sources)
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method="grouped_absmax",
    )
```

Run it with the same source and component selection:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe my_recipe.py \
  --components text,vision,mtp \
  --proposal \
  --out models/my_qwen.ninfer
```

The default entry function is `configure`; `--recipe my_recipe.py:customize` selects another
function. Alternatively, use an official `--recipe` and put only the changes in an `--override`
file. Overrides run after the base recipe and optional proposal-head setup.

`model.parameters` maps logical names to their shape, source and mathematical inputs. To see the
available names for your selected components, a recipe can print them:

```python
for name, parameter in model.parameters.items():
    print(name, parameter.shape, parameter.inputs)
```

`recipe.assign` accepts one name, a list of names, or shell-style patterns such as
`text/layers/*/mlp/down`. A selector that matches nothing fails. Assignments run in Python order;
later assignments replace only the explicitly supplied choices. Changing `format` does not
automatically change `method`. Use `layout="auto"` to select the registered layout for the format
when overriding an earlier explicit layout choice.

The principal choices are:

| Argument | Meaning |
|---|---|
| `format` | Persistent numeric format |
| `layout` | Physical encoding; inferred from format unless explicitly set |
| `method` | Built-in method name or Python callable |
| `source` | Logical values or encoded rows from the selected source |
| `parameters` | JSON-serializable numerical parameters passed to the method |
| `rows=(begin, end)` | Override complete leading-axis rows in a half-open range |
| `activation_policy` | Permission for activation precision at the parameter's mathematical inputs |

For example, `rows=(0, 128)` can give the first 128 rows a different format. This creates multiple
physical parts when necessary. The container can represent that result; the intended Op must also
support consuming those parts. Current native projections generally require a contiguous parent
region, so arbitrary splits of one projection are not automatically executable.

## Formats, methods and activation precision

The converter currently writes these formats:

| Format | Built-in method for floating-point input | Import of already encoded input |
|---|---|---|
| `bf16`, `fp32`, `int32` | `cast_direct`, `cast_exact` | Direct words through the source reader |
| `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16` | `grouped_absmax` | Supply a custom method/source if needed |
| `fp8_e4m3fn_row_bf16` | `fp8_row_maxabs` | `import_encoded` |
| `fp8_e4m3fn_g32_e8m0` (MXFP8) | None | `import_encoded` (ModelOpt MXFP8 sources) |
| `nvfp4` | `nvfp4_absmax`, `nvfp4_mse` | `import_encoded` |

`grouped_absmax` stores one FP16 scale per group and signed integer codes. `fp8_row_maxabs` first
rounds input values to BF16, then produces E4M3FN codes and one BF16 multiplier per row.
`nvfp4_absmax` maps each 16-value group's largest magnitude to the largest E2M1 code (6) through
an E4M3FN group scale, with one FP32 divisor for the whole parent; `nvfp4_mse` evaluates every
positive finite E4M3FN group scale and keeps the one with the least squared reconstruction error
(ModelOpt's NVFP4 weight-MSE scale sweep), so it is never worse, group by group, than any fixed
max-magnitude target at the same divisor. Both round codes to nearest with ties to even. They quantize weights only: an `AllowA4` use still needs its activation
divisor supplied through `recipe.use`, so for an uncalibrated parent use `A16Only`.
`import_encoded` preserves compatible code and scale words, including NVFP4's matrix weight divisor.
It does not dequantize and requantize them. `cast_direct` rounds exact binary64 source values (an
MXFP8 or weight-only NVFP4 matrix's) to BF16 once, to nearest even. `cast_exact` converts the same way
but fails when any stored value differs from its source value, as an FP32 tensor that BF16 cannot hold
would; the bit-exact NVIDIA 27B recipe (`qwen3_8_27b_nvfp4_nvidia_exact`) stores its kept tensors with it.

The exact numeric and packing rules are in [numeric formats](maintainer/tensor-formats.md) and
[storage layouts](maintainer/storage-layouts.md). Source format names alone do not establish
compatibility: scale direction, granularity, code meaning and axis order must also match.

Activation permissions are independent of the stored weight format:

| Policy | Permitted activation paths |
|---|---|
| `A16Only` | A16 |
| `AllowA8` | A16, A8 |
| `AllowA4` | A16, A8, A4 |

They permit choices; they do not force a kernel to use the lowest precision. A fused operation that
shares one activation across several projections must respect the intersection of their
permissions. `recipe.use(parameter, input_name, ...)` can set one mathematical input independently;
the names are available in `parameter.inputs`.

An NVFP4 A4 input requires a positive finite activation divisor. `import_encoded` obtains it from
the selected source, or a recipe supplies it through
`recipe.use(..., auxiliaries={"activation_input_divisor": value})`. Shared weights retain separate
Use records; sharing weights does not share calibration implicitly.

## Fused parents and logical projections

The Qwen adapter exposes Q, K, gate and V separately, even when they came from fused source tensors.
It also supplies finite packing groups for attention, GDN, MLP and MoE. Compatible selections are
packed into a shared parent automatically by the built-in methods.

For the Dense groupwise recipe, attention Q/K form one Q4 parent and gate/V form one Q5 parent.
The native fused Op receives two weights. To use the supported single-parent FP8 form, an override
can assign all four projections together:

```python
def configure(model, recipe, sources):
    for layer, kind in enumerate(model.config["layer_types"]):
        if kind != "full_attention":
            continue
        prefix = f"text/layers/{layer}/attention/"
        recipe.assign(
            [prefix + role for role in ("query", "key", "gate", "value")],
            format="fp8_e4m3fn_row_bf16",
            layout="auto",
            method="fp8_row_maxabs",
            activation_policy="AllowA8",
        )
```

Use this file as `--override` after `qwen3_6_27b` or `qwen3_8_27b`. It leaves the other parameters
under that recipe. The adapter handles source Q/gate row order; the override works with logical
projections. Changing their representation can change numerical results and the physical kernels.

For explicit organization, `recipe.group([names...])` concatenates compatible selections in the
given order, `recipe.separate(names)` disables automatic grouping for those parameters, and
`recipe.share(parameter, target)` binds equal-shaped parameters to the same physical data.
Explicit groups must be disjoint and use unsplit selections with matching format, layout, method
and method parameters. NVFP4 parents also require a common weight divisor. Automatic grouping is
limited to built-in methods; custom methods can request explicit groups.

Keep the vision tower's attention `query`, `key` and `value` (and their biases) in one group, in one
format: the native vision encoder takes them as one packed parent with a joined bias, so a recipe that
separates them, or gives them different formats or packing, converts but does not load.

Grouping chooses storage. Model execution code chooses the supported fused implementation. The
loader uploads the stored representation, without repacking an inconvenient arrangement.

## Read another source

`--model` supplies the main config, default resources and the source named `base`. Add other
Safetensors sources with repeated `--source NAME=PATH`; they are opened when used. Single-file
Safetensors and indexed shards are supported. Additional tensor-only sources can omit model config;
sources carrying config are checked against the relevant model geometry.

To replace a logical parameter from another compatible checkpoint in a recipe:

```python
name = "text/layers/0/mlp/down"
recipe.assign(
    name,
    source=model.source(name, sources["alternate"]),
    format="q6_g64_fp16",
    method="grouped_absmax",
)
```

Supply `--source alternate=/path/to/alternate-checkpoint`. `model.source` applies the architecture's
source-name and axis mapping, including Q/gate extraction. The built-in compressed-tensors reader
understands the implemented per-row FP8 and NVFP4 code/scale conventions. It can expose decoded
values for another quantizer or encoded rows for exact import.

For another file format or quantization convention, provide a `LogicalSource`. Its value reader
accepts flat C-order element bounds and returns exactly that range. For example, a recipe can read
a logical matrix from a NumPy file stored beside the recipe:

```python
from pathlib import Path
import numpy as np
import torch
from tools.convert.sources.logical import LogicalSource


def configure(model, recipe, sources):
    name = "text/layers/0/mlp/down"
    path = Path(__file__).with_name("mlp-down.npy")
    data = np.load(path, mmap_mode="r")
    if tuple(data.shape) != model.parameters[name].shape or not data.flags.c_contiguous:
        raise ValueError("mlp-down.npy must have the logical shape and C-order storage")

    def read_values(begin, end):
        values = data.reshape(-1)[begin:end].astype(np.float32, copy=True)
        return torch.from_numpy(values)

    source = LogicalSource(tuple(data.shape), str(path), read_values)
    recipe.assign(name, source=source, format="q6_g64_fp16", method="grouped_absmax")
```

Use this as an override. The NumPy file must already follow the logical row/column order. For an
unfamiliar quantized source, its reader performs the corresponding decoding before returning
values. To preserve existing compatible encoded words, also provide `read_encoded` returning
`EncodedRows`, and the format's required divisor accessors. Their definitions are in
[`sources/logical.py`](../tools/convert/sources/logical.py).

## Import a GGUF bit-exactly

`--gguf` imports a llama.cpp GGUF's stored blocks as they are, with no dequantization and
re-quantization, so the artifact runs exactly the weights llama.cpp runs from that file. Two
architectures are supported: Qwen3.8-Flash-Next (see
[its guide](qwen3_8-flash-next.md#gguf-import-ista-daslab-gsq-rco-iq3_s)), and Qwen3.5 dense
(`qwen35`) GGUFs in `Q8_0`, text only. For the second, `--model` needs only the checkpoint's
config and tokenizer files:

```bash
python -m tools.convert --model /path/to/Qwen3.8-27B-config-only \
  --gguf /path/to/Qwen3.8-27B-Q8_0.gguf --recipe qwen3_5_gguf_q8_0 \
  --device cpu --out out/qwen3_8_27b_gguf_q8_0.infernix
```

Each Q8_0 block becomes the identical `q8_g32_fp16` word, including the token embedding and
the head. The F32 gating projections and every vector keep their exact values.
[`tools/convert/qwen3_5_gguf.py`](../tools/convert/qwen3_5_gguf.py) undoes llama.cpp's export
transforms and checks each one: the `+1` on the norms, the gated delta-net's tiled value-head
order (rows and whole output-projection column blocks), `-exp(A_log)`, and the squeezed
convolution. The GGUF's metadata must agree with the config. The MTP block and any mmproj are
not imported, and the recipe refuses other ggml formats.

Both architectures take the tokenizer from `--model` but the embedding and head rows from the GGUF,
so the importer compares the GGUF's `tokenizer.ggml.tokens` with that tokenizer ID by ID and refuses
any difference (a same-size vocabulary in another order would otherwise pair rows with the wrong
tokens). llama.cpp's trailing `[PAD<id>]` rows and byte tokens (`<0xNN>`) are read as such, and the
GGUF's bos, eos, padding and unknown IDs must name the tokens of those roles in
`tokenizer_config.json`. A GGUF without a `gpt2` token list is refused: use a GGUF written by
`convert_hf_to_gguf.py` from the same checkpoint, or the Hugging Face checkpoint itself. Repeated
`--gguf` files must be one complete llama.cpp split (`split.no`, `split.count`,
`split.tensors.count` agree and no index repeats), given in any order; a single file needs none.

This was checked on bartowski's Qwen3.8-27B `Q8_0` against Qwen's BF16 checkpoint:

- Sampled rows of every matrix role equal llama.cpp's Q8_0 quantization of the checkpoint's
  rows in Hugging Face order.
- `A_log` and `dt_bias` are exact on all 48 delta-net layers.
- The norms, convolutions and gating projections of seven layers are exact, except two gamma
  elements below 2^-16 that llama.cpp's binary32 `1 + g` rounded. The import keeps the GGUF's
  values there.

## Convert from a GGUF quant instead of the full checkpoint

The base `--model` checkpoint only needs to supply `config.json` and the frontend
resources (tokenizer, chat template, generation config); it does not need every
weight tensor present. If you already have a GGUF export of the model -- F16, or a
ggml quant level such as `Q8_0` or `Q4_K_M` -- an override recipe can read the actual
tensor values from that file instead of downloading the multi-gigabyte Safetensors
checkpoint again. Keep only the checkpoint's small config/tokenizer files locally, and
pass the GGUF file as a named `--source`:

```bash
python3 -m tools.convert \
  --model /path/to/checkpoint-config-only \
  --recipe qwen3_6_27b \
  --source quantized=/path/to/model-Q4_K_M.gguf \
  --override use_gguf_source.py \
  --out models/my_qwen.ninfer
```

`tools/convert/sources/gguf.py` reads the GGUF file (via the `gguf` package --
`pip install gguf`; it performs the actual block dequantization, since GGUF's quant
byte layouts are intricate enough that reusing the maintained ggml-org reader beats
reimplementing them) and exposes its tensors as FP32 values. Because GGUF tensor
names never match the HF Safetensors names a recipe's `source_name`s are written
against (`model.layers.0.self_attn.q_proj.weight` vs. `blk.0.attn_q.weight`), and
some architectures reorder tensors on export, `HFAliasSource` wraps a `GGUFSource`
with an explicit `{hf_name: gguf_name}` map (plus optional per-tensor transforms)
so it satisfies the same interface a recipe already expects from `sources["..."]`.

`use_gguf_source.py`:

```python
from tools.convert.sources.gguf import HFAliasSource, standard_dense_name_map


def configure(model, recipe, sources):
    gguf_source = sources["quantized"]  # opened as a GGUFSource because the path ends in .gguf
    name_map, transforms, shapes = standard_dense_name_map(
        model.config["num_hidden_layers"],
        tie_word_embeddings=model.config["tie_word_embeddings"],
        text_prefix="model.language_model.",  # "model." for a text-only (non-vision) checkpoint
    )
    quantized = HFAliasSource(gguf_source, name_map, transforms=transforms, shapes=shapes)
    for name, parameter in model.parameters.items():
        if parameter.source_factory is None:
            continue
        recipe.assign(name, source=model.source(name, quantized))
```

Parameters whose HF source name isn't in `name_map` (mixture-of-experts routing,
MTP, vision, ...) fail with a clear "no GGUF tensor mapped for ..." error rather
than silently reading the wrong bytes; extend `name_map`/`transforms` for those
before assigning them too, or leave them assigned to the base recipe's original
source by only looping over the names you've actually mapped.

### MTP, vision, and DFlash2 from GGUF

`--components text,vision,mtp,dflash2` works with GGUF sources too, matching a
normal multi-component conversion, though each component needs its own wiring:

- **MTP** is usually exported as a *separate* GGUF file (llama.cpp names these
  `mtp-*.gguf`), not fused into the main model's file. It appears as one more
  transformer layer appended after the base model's real layers (layer 64 for a
  64-layer model), reusing the same attention/MLP/norm tensor roles
  `standard_dense_name_map` already covers, plus four MTP-specific tensors.
  `qwen35_mtp_name_map(gguf_layer_index, hf_prefix=...)` builds that map --
  `hf_prefix="mtp."` when the MTP tensors are fused into the main checkpoint's
  state dict, or `hf_prefix=""` for a standalone MTP-only checkpoint whose
  tensors have no prefix. Pass it its own `--source mtp_quantized=mtp-*.gguf`
  and wrap that in its own `HFAliasSource`.

- **Vision** is exported as a separate `mmproj-*.gguf` file (GGUF architecture
  `clip`, not the text model's `qwen35`/`qwen35moe`) covering the ViT tower and
  the projector MLP. `qwen35_vision_name_map(depth, hidden_size=..., patch_size=...,
  temporal_patch_size=..., ...)` builds its name map from the checkpoint's own
  `vision_config`. It also needs a `--source vision_quantized=mmproj-*.gguf`.
  One tensor needs more than a name/value transform: the patch-embed Conv3d
  kernel's temporal dimension is split across two separate GGUF tensors
  (`v.patch_embd.weight` / `.weight.1`), which `HFAliasSource`'s `composites`
  argument reassembles by reading both from the underlying `GGUFSource` and
  stacking them -- see its docstring if you need the same pattern elsewhere.

- **DFlash2** needs no GGUF-specific code at all in the cases seen so far: it's
  a small enough draft head that a plain Safetensors checkpoint for it is the
  normal way to get one, and `tools.convert` already reads that natively via
  `--source dflash2=PATH` plus `--components ...,dflash2` -- the same mechanism
  `qwen3_8_27b_nvfp4`'s example in this doc already uses. An override recipe
  only needs to touch `dflash2/*` parameters if you actually have a GGUF export
  of the draft head to source them from instead.

All three name maps above were checked against a real checkpoint/GGUF pair on
this machine the same way `qwen35_linear_attention_name_map` was (see its
docstring): every tensor's dequantized GGUF value was compared back to the
original Safetensors value. MTP's own norm tensors turned out to need **no**
+1 shift (unlike the base model's layers -- verified, not assumed), vision
needs no shift at all (it's LayerNorm, not RMSNorm), and the patch-embed
temporal split reassembles to the exact original kernel. None of the three
cover mixture-of-experts tensors, and the vision map doesn't cover deepstack
layers (no checkpoint with those to verify against was available).

This keeps every format/method choice the base recipe already made (`qwen3_6_27b`
here); only the byte source for each parameter's values changes. Formats needing
higher source fidelity than the GGUF file provides will simply re-quantize its
already-lossy values -- e.g. re-deriving `q4_g64_fp16` from a `Q4_K_M` source
compounds two rounds of quantization error. Prefer the highest-fidelity GGUF you
have (F16 or `Q8_0`/`Q6_K`) as the source when the target format is more precise
than the GGUF's own quant level.

`standard_dense_name_map` only covers ordinary attention/MLP/norm tensors. Run
`python3 -m tools.convert.sources.gguf /path/to/model.gguf` to list every tensor
name, shape and ggml type in your file, and extend the map for anything it doesn't
cover -- mixture-of-experts routing/shared-expert tensors, MTP/nextn tensors, or
(for Qwen3.5's hybrid linear-attention layers) the GDN tensors handled by
`qwen35_linear_attention_name_map` and `reorder_linear_attention_v_heads` in the
same module. Verify a full conversion's outputs (`tools.artifact.inspect`, then the
normal CLI/serving smoke test) before relying on it -- name-mapping mistakes for a
component this map doesn't cover fail as a missing-tensor error, but a wrong
element ordering for a component it does claim to cover would not.

## Gemma 4 31B: builder presets and the self-contained workflow

`python -m tools.convert.gemma4_build` turns a BF16 Gemma 4 31B dense checkpoint (or a fine-tune of it) into a
Q4, Q5 or IQ3 `.ninfer` with the MTP assistant, then writes the receipts, a Windows `infernix-serve` launcher and
`BUILD-SUMMARY.md`. It builds command lines and records which step finished; conversion is owned by
`python -m tools.convert.gemma4_q4 {convert,verify,calibration-text}`, GPTQ by `tools/gptq/`, and the IQ3
collector/quantizer by an existing llama.cpp build supplied explicitly below. No other orchestration repository
is needed. Source weights are read-only, outputs are never overwritten, and a failed build resumes with the same command.

The [selection guide](gemma4-selection-guide.md) distinguishes **conversion recipe**, **runtime profile**
and **task qualification**, with the complete six-profile override table and an existing general-use
serving control. The [native Gemma reference](maintainer/gemma4-model.md) owns architecture/RoPE,
tensor-format/layout/Use compatibility, KV/MTP lifecycle and the pinned Basalt source comparison.
Nothing here promotes a new general serving default or transfers historical diode results to a new checkpoint.

| preset | quantization method | stored text projections |
|---|---|---|
| `best-small` (recommended q4) | calibrated GPTQ, group 256 | `q4_g256_fp16` plus permutation-safe g32 global output projections |
| `best-medium` | calibrated GPTQ, group 32 | `q4_g32_fp16` |
| `q5-g64` (higher-quality Q5) | own-model calibrated GPTQ, 5 bits, group 64 | `q5_g64_fp16`, A16Only |
| `q4q5-mixed-a` (supported option, not the default) | own-model calibrated GPTQ g32 plus GPTQ 5-bit g64 for the Q5 groups | `q4_g32_fp16` with `q5_g64_fp16` (A16Only) attention output and `down` in all 60 layers |
| `q4q5-cm2` (opt-in, not the default; measured on the diode finetune) | own-model calibrated GPTQ g32 plus GPTQ 5-bit g64 for the Q5 groups | `q4_g32_fp16` with `q5_g64_fp16` (A16Only) `o` and `down` in all 60 layers plus `qkv` and `gate_up` in layers 20-39; about 19.95 GB |
| `q4q5-mixed-b` (research-only, measured on the diode finetune) | own-model calibrated GPTQ g32 plus GPTQ 5-bit g64 for the Q5 groups | `q4_g32_fp16` with `q5_g64_fp16` (A16Only) `gate_up` in all 60 layers and `down` in layers 20-59; about 20.14 GB |
| `iq3-xs` | own-model importance matrix, IQ3_XS allocation | GGUF IQ3_S / IQ3_XXS / Q6_K blocks |
| `iq3-xxs` | own-model importance matrix, IQ3_XXS allocation | GGUF IQ3_XXS / IQ2_S / IQ3_S blocks |
| `forum-iq3-16gb` (research-only, measured on the diode finetune) | own-model roleplay-imatrix, the measured forum allocation (campaign F2), tied q4_g32 vocabulary | GGUF IQ2_S / IQ3_XXS / IQ3_S blocks; 12,630,891,524 B (FP8 assistant), 12,431,956,996 B (q4-g32), 12,407,184,388 B (q4-g256) |
| `forum-iq3-16gb-quality` (research-only, measured on the diode finetune) | own-model roleplay-imatrix, the measured F1 allocation, tied q4_g32 vocabulary | GGUF IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS blocks; planned 13,173,652,484 B (the measured F1 artifact is 4,096 B larger) |
| `iq3-xxs-feedback` (research-only, measured on the diode finetune at XXS bytes) | own-model importance matrix (generic templated default; roleplay option), the deployed XXS allocation with all 410 projections re-solved by Hessian error feedback (frozen X5 damping), FP8 vocabulary | GGUF IQ2_S / IQ3_XXS / IQ3_S blocks; planned 13,019,175,940 B (FP8 assistant), 12,820,241,412 B (q4-g32), 12,795,468,804 B (q4-g256) |
| `draft` | uncalibrated absmax, group 32 | `q4_g32_fp16`; a quick conversion smoke, not a calibrated tier |

See the [canonical four-tier comparison](maintainer/gemma4-benchmarks.md#four-tier-comparison) for measured
text-plus-MTP bytes, model/reference-specific KL, matched thinking-enabled serving and limitations. In particular,
do not compare the plain-model IQ3 KL numbers to a diode-model q4 number or mix FP8-row and Q8_0 references.
The three supported q4/q5 presets also have a measured same-source ladder on the **Google official** checkpoint
against its own Q8_0 (bytes 18.41/19.34/21.15 GB at 4.750/4.992/5.458 bpw; EN47 KL 0.0925/0.0645/0.0303, wider
corpora in the [selection guide](gemma4-selection-guide.md#measured-google-source-ladder-2026-12-01)); those rows do
not transfer to a fine-tune and are not a default change.
The two-level 6-bit `q4_g32_s6_fp16` and calibrated round-to-nearest `lite-*` presets are not built here.

GPTQ runs in its own interpreter, pinned by `tools/gptq/requirements.txt`, and never in the converter's: create
it once, then point the builder at it with `--gptq-python` or `INFERNIX_GPTQ_PYTHON` (default
`.venv-gptq` in the checkout).

```text
python -m tools.convert.gemma4_build setup-gptq --venv .venv-gptq
python -m tools.convert.gemma4_build --preset best-small --model <BF16 dir> --assistant <assistant dir> --out-dir <dir> --check
python -m tools.convert.gemma4_build --preset best-small --model <BF16 dir> --assistant <assistant dir> --out-dir <dir> --dry-run
python -m tools.convert.gemma4_build --preset best-small --model <BF16 dir> --assistant <assistant dir> --out-dir <dir> --yes
```

### Native GPTQ5 group64, explicit A16/A8 permissions

The canonical one-call preset is `q5-g64`: the same calibration/render/tokenize/text-tree/GPTQ/check/import
workflow as best-medium, with explicit five-bit/group64 quantization and `q5_g64_a16` import. It collects
Hessians on **your actual model**; plain-model Hessians must never be reused for a diode variant.
It writes one A16Only artifact with FP8 vocabulary and the BF16-source MTP assistant (assistant layer
projections encoded FP8, outer projections BF16). It does not replace or rename best-medium.

```text
python -m tools.convert.gemma4_build --preset q5-g64 --model "<BF16-dir>" --assistant "<assistant-dir>" --gptq-python "<gptq-python>" --out-dir "<camp>/q5-g64" --work-dir "<camp>/convert/q5-g64" --serve "<absolute-infernix-serve-path>" --yes
```

Use `--dry-run` for exact commands and input/RAM/disk checks. Budget roughly 60 GB for the owned BF16
text stage plus the checkpoint/artifact (85 GB minimum scratch, 115 GB comfortable); these estimates
exclude the preserved original source. `--keep-work` retains logs/checkpoint/stage for qualification.

Artifact selection and compute selection are independent.
**Q5 profiles default to `int8-g64`**, the measured speed/fidelity balance; explicit
`--gemma4-q5-prefill a16|fp8|int8-g32|int8-g64` always wins. `fp8` is faster but less faithful;
For the 26B-A4B MoE artifact, `--gemma4-host-experts N` is a runtime placement opt-in, not a
conversion or requantization: it executes the lowest N expert ids of every routed layer on the CPU
from the artifact's existing `gemma4_expert_rs_k64_v1` bank and keeps the rest in a compact device bank.
The bank is mapped read-only and verified once; the default 0 is the unchanged resident route. It
requires `--no-cuda-graph` and static BF16 K+V/QK; it is not a dynamic expert stream or SSD tier.
`a16` preserves artifact policy (A16 on the builder's A16Only artifact). Narrow trunk decode/MTP
verification stays A16. Do not rebuild or duplicate weights to change compute.

Omitting `--profile` selects `q5-quality` for `--preset q5-g64` and for `launcher` when the artifact
directory contains native Q5 weights; the filename/HF model name is not used. Explicit `--profile default`
retains the historical general settings, including `a16`, 131072 context and automatic chunk.
Compute/context/chunk settings of Q4/IQ3 and `memory-16gb` retain their contracts; the compatible global-FP8 ring policy below applies across profiles. Direct Python callers use
`ServeSettings(profile="q5-quality")` or `ServeProfile(profile="q5-long-context")`; unspecified fields
resolve in the same place as the CLI. `write_launcher(..., profile=None)` detects the artifact.

| Serving profile | Prefill compute | Sliding ring | Context / chunk | Global KV |
|---|---|---|---|---|
| `q5-quality` (Q5 default) | INT8 g64 | **BF16, pinned** (fidelity-first; explicit `--gemma4-sliding-kv fp8` restores FP8) | auto / 2048 | normal stored FP8 K/V |
| `q5-long-context` | INT8 g64 | FP8 with global FP8 KV | auto / 2048 | normal stored FP8 K/V |

Both retain 1024 MiB headroom, thinking on, top-k 64, adaptive MTP (`--draft-tokens 3 --spec-min-p 0.9`, the generated-profile default since the adaptive port; d2 was the earlier default; an explicit
`--draft-tokens 1` is the d1 control — see [the d2 adoption record](#builder-preset-q4q5-cm2-opt-in-not-the-default-and-its-launcher-profiles)),
BF16 logits and an 8192 MiB host-only
prefix cache. **“Quality” means the higher-quality Q5 weight tier, not BF16 storage or maximum-fidelity
arithmetic.** Both profile names remain available; since the operator's 2026-11-28 fidelity follow-up,
`q5-quality` pins BF16 sliding storage regardless of global KV because the FP8 ring measurably costs KL
([ring evidence](maintainer/gemma4-benchmarks.md#fp8-sliding-ring)), while `q5-long-context` keeps the FP8 ring.
**The pin is not free on a 32 GB class-C card:** no measured Q5 start with MTP d1 reached 131,072 tokens with either
ring. Measured
auto-context starts resolved 98,688 tokens with the BF16 ring (regenerated fidelity launcher, native
`sliding bf16 (1.22 GiB)`) against 101,632-104,128 with the FP8 ring (103,936 `q5-quality` before the pin,
104,128 `q5-long-context`, 101,632 shipped Q5 launcher; ring adoption study); the same-session BF16-ring starts
there resolved 87,616-89,216. Auto capacity is fitted from the free VRAM at each start, so the figures differ by run
and are not a guarantee; the pin costs roughly 3k-5k tokens against the 98,688 start and 14k-16k against the
same-session starts, plus about 587 MiB of startup reservation at chunk 2048. Derived sizing (not a start) is less
favorable to the pin: Q5 MTP d1 reaches 131,072 with the FP8 ring through 1.9 GiB desktop overhead but with the BF16
ring only at about 1.5 GiB or less. `--gemma4-sliding-kv fp8` buys the capacity back.
FP8 global QK remains the roleplay/prose compute choice, faster on long prompts but measurably less faithful.
For coding/tools or maximum-fidelity use, explicitly add `--gemma4-qk bf16` and `--gemma4-q5-prefill a16`
for A16 projections (the BF16 ring is already `q5-quality`'s default). QK does not select storage.
No existing explicit fidelity configuration is rewritten. Explicit ring, QK, compute, sampling and capacity overrides win.
Neither Q5 profile implicitly enables key-only KV. Auto context fits actual available resident
VRAM at startup (minimum 9216), not a promise of 131k; read startup and `/v1/models`.

#### Lower-VRAM Q5 ladder (same artifact)

Generate a **new** CMD for the choice you need, then run that CMD. These are alternatives, not
automatically enabled fallbacks; combine options only deliberately. `<Q5.ninfer>` is the one
verified A16Only file and `<serve>` is the absolute `infernix-serve` executable path.

| Choice | Cost / limit |
|---|---|
| `q5-quality` | Recommended Q5 balance; BF16 ring pinned (fidelity-first), chunk 2048; `--gemma4-sliding-kv fp8` restores the smaller FP8 ring (~587 MiB less startup reservation at chunk 2048) explicitly. |
| `q5-long-context` | Retained name, FP8-ring policy. At fixed capacity the staged ring saves ~587 MiB reservation /620 MiB process at chunk2048 versus BF16. Current paired speed is near parity, not the old up-to-12.5% prefill loss; numerical fidelity still changes ([evidence](maintainer/gemma4-benchmarks.md#fp8-sliding-ring)). |
| Chunk 1536 | Smaller workspace can leave more room. The historical BF16-ring **884.129 MiB = 478.875 workspace + 400 ring + 5.254 other** reservation saving predates shared staging; it is not today's ring saving or extra-token/speed qualification. |
| `--no-mtp` | Leaves the embedded assistant unloaded; forfeits speculative decode speed for more room. |
| Shorter `--context 16384` | Limits conversation capacity; explicit context must fit unchanged. Auto already chooses what fits. |
| Explicit `--gemma4-key-only-kv` | Experimental extra global capacity; changes attention arithmetic and has measured fidelity/long-context speed costs. Never implicit. |
| `--allow-shared-memory` | Explicit **last resort**, system RAM over PCIe, potentially much slower. Q5 does not automatically try no-MTP first: choose it explicitly. Not resident operation. |

```text
python -m tools.convert.gemma4_build launcher --artifact "<Q5.ninfer>" --serve "<serve>" --out "<camp>/serve-q5.cmd"
python -m tools.convert.gemma4_build launcher --profile q5-long-context --artifact "<Q5.ninfer>" --serve "<serve>" --out "<camp>/serve-q5-fp8-ring.cmd"
python -m tools.convert.gemma4_build launcher --artifact "<Q5.ninfer>" --serve "<serve>" --out "<camp>/serve-q5-1536.cmd" --prefill-chunk 1536
python -m tools.convert.gemma4_build launcher --artifact "<Q5.ninfer>" --serve "<serve>" --out "<camp>/serve-q5-no-mtp.cmd" --no-mtp
python -m tools.convert.gemma4_build launcher --artifact "<Q5.ninfer>" --serve "<serve>" --out "<camp>/serve-q5-16k.cmd" --context 16384
python -m tools.convert.gemma4_build launcher --profile q5-long-context --artifact "<Q5.ninfer>" --serve "<serve>" --out "<camp>/serve-q5-key-only.cmd" --gemma4-key-only-kv
python -m tools.convert.gemma4_build launcher --profile q5-long-context --artifact "<Q5.ninfer>" --serve "<serve>" --out "<camp>/serve-q5-shared.cmd" --prefill-chunk 1536 --no-mtp --context 16384 --allow-shared-memory
python -m tools.convert.gemma4_build launcher --profile q5-long-context --artifact "<Q5.ninfer>" --serve "<serve>" --out "<camp>/serve-q5-fidelity.cmd" --gemma4-sliding-kv bf16 --gemma4-qk bf16 --gemma4-q5-prefill a16
```

Q5's roughly **21.15 GB native file** (about 20.63 GB device weights without MTP in the measured plain
artifact) cannot fit resident on a **16 GB card regardless of KV changes**. For resident 16 GB serving
use the smaller IQ3_XXS `memory-16gb` tier below, accepting its quality tradeoff. The ladder is useful
when Q5 weights fit but context/workspace do not; it is not a 16 GB Q5 fit claim.

The historical plain-model short block-prefill KL is A16 0.0199 / INT8-g64 0.0203 / FP8 0.0296.
The separate 276-position incremental sample is g64 0.0104 / A16 0.00995; overlapping-window
uncertainty is not equivalence. G32 has a significant measured incremental delta-NLL increase.
Long-context INT8 quality is unmeasured. Matched diode own-Q8 short block-prefill KL is 0.0331
A16 / 0.0336 g64 versus 0.0941 best-medium; that does not qualify diode incremental or long-context
quality. See [the measured protocols and limitations](maintainer/gemma4-q5-prefill.md).

The lower-level explicit conversion alternatives remain available: `q5_g64_a16` keeps A16Only Uses,
while `q5_g64` permits the historical wide A8 policy. Every target text projection uses
`q5_g64_fp16`. These are storage permissions, not a second serving-compute selector.

Start with a complete unquantized Gemma 4 **31B dense** BF16 HF checkpoint, its tokenizer and the
converter environment (Python 3.11 with torch/numpy/safetensors). GPTQ uses the separate pinned
environment in `tools/gptq/requirements.txt` (Python 3.13; compressed-tensors **0.18.0**, LLM
Compressor 0.13.0), not the converter interpreter. Supply absolute interpreter paths below.
Use fresh output/scratch directories outside the read-only HF source, with room for the text-only
BF16 tree, disk-offloaded weights, packed checkpoint and final artifact.

Render disjoint public calibration text with the matching tokenizer/template using
`gemma4_q4 calibration-text` first, or reuse an existing token tensor only after establishing its
source/tokenizer/chat-prefix identity. Matching `400 x 512` dimensions alone do not establish this.
Create a full text-only tree (omitting `--layers` keeps all 60 layers); the runner does not consume
the multimodal tree directly:

```text
"<converter-python-3.11>" tools/gptq/make_text_tree.py --model "<BF16-dir>" --out "<work>/text60"
"<gptq-python>" tools/gptq/make_calib.py --text "<matching-chat-prefixed-calibration.txt>" --tokenizer "<BF16-dir>/tokenizer.json" --out "<work>/calib.pt"
"<gptq-python>" tools/gptq/run_gptq.py --recipe gemma4_31b --tree "<work>/text60" --calib "<work>/calib.pt" --bits 5 --group-size 64 --max-cpu-gb 32 --offload-dir "<work>/offload5" --out "<work>/gptq5-g64"
"<converter-python-3.11>" tools/gptq/check_checkpoint.py --bits 5 --gptq "<work>/gptq5-g64" --tree "<work>/text60"
"<converter-python-3.11>" -m tools.convert.gemma4_q4 convert --model "<BF16-dir>" --text-only --no-mtp --weights q5_g64_a16 --gptq-source "<work>/gptq5-g64" --out "<out>/gemma4-gptq5-g64-a16.ninfer"
"<converter-python-3.11>" -m tools.convert.gemma4_q4 verify --artifact "<out>/gemma4-gptq5-g64-a16.ninfer"
```

To select the wide-prefill FP8 route, keep that **same A16Only artifact** and generate a launcher:

```text
"<converter-python-3.11>" -m tools.convert.gemma4_build launcher --artifact "<out>/gemma4-gptq5-g64-a16.ninfer" --serve "<absolute-infernix-serve-path>" --gemma4-q5-prefill fp8 --out "<out>/serve-gemma4-gptq5-fp8.cmd"
```

The lower-level `q5_g64` import remains a storage-permission alternative, not a required duplicate:

| Explicit weights recipe | Target projection Uses | Execution permission |
|---|---|---|
| `q5_g64_a16` | `A16Only` | Native Q5 with 16-bit activations at every width |
| `q5_g64` | `AllowA8` | Wide prefill (64 columns and above) may bake Q5 to FP8-row for FP8 GEMM; narrower calls stay native Q5 A16 |

Vocabulary, assistant and other non-target-projection Uses do not acquire `AllowA8`. Native server
defaults preserve stored policy; the Q5 launcher profile explicitly selects INT8 g64 unless overridden.
There is no Q5 narrow/decode A8 route.
The wide A8 composition belongs to Gemma's projection dispatcher (`project()`), not a new
generic Linear Q5-A8 kernel: generic `ops::linear` on Q5 remains A16 even with `AllowA8`.

The Q5 wide-prefill bake uses **actual decoded values**, not the Q4 scale-order bound.
For each stored signed five-bit code `q` and binary16 scale `d`, decode
`v = FP32_RN(q * d)` first (this finite product is exact), with no intermediate BF16
weight cast. Set `m = max(abs(v))` over the logical row, then the row multiplier
`s = BF16_round_toward_positive_infinity(FP32_RN(m / 448))`; a zero row uses `s = 1`.
Compute `r = FP32_RN(1 / FP32(s))` and encode
`E4M3FN_RN_ties_even_satfinite(FP32_RN(v * r))`. The represented baked weight is that
E4M3FN value times `FP32(s)`. In particular, this is **not** Q4's
`q * FP32_RN(d * r)` ordering, nor a BF16-rounded weight maximum. The FP8 activation
encoder/GEMM is then reused for allowed wide calls. This is a distinct approximate
execution path, not a hidden precision mode or a guarantee of native-A16 numerical identity.
Its quality/performance require separate measurements; the A16 artifact retains its own path.

The converter requires a clean tracked checkout for its revision receipt. Replace `--no-mtp` with
`--mtp-assistant "<assistant-BF16-dir>"` to include the separate assistant: its layer projections
default to FP8, its outer projections stay BF16, and its head is FP8 unless `--mtp-head` says otherwise. GPTQ supplies
**only target text projections**; the tied vocabulary is FP8-row from `--model` unless `--vocab-weights` says otherwise, and norms,
frontend resources and optional components retain their existing explicit HF/BF16-source policy.

The [pinned compressor](https://github.com/vllm-project/compressed-tensors/blob/0.18.0/src/compressed_tensors/compressors/pack_quantized/helpers.py)
supports native five-bit compression with **dense cross-word offset-binary packing**: code `j`
starts at bit `5*j`, words have shape `[N, ceil(K*5/32)]`, and codes may straddle int32 words.
This is **not** six codes per word (`floor(32/5)`). The runner proves its installed compressor's
layout against an independent fixed bitstream before loading the model and refuses unsupported
compression instead of inventing a repacker. Its config records the actual compressor version,
bit width and packing; conversion receipts retain those facts. Other packing shapes, zero points,
activation-ordered groups, non-group64 INT5 and mismatched bit widths are refused.

Import copies every signed code and binary16-exact scale without dequantization/requantization
or scale rerounding. Global q/k reorder complete rows. Global o's rotary permutation moves
complete **64-wide** groups, so it too stays native `q5_g64_fp16`; a split group is an error,
not a fallback format. Scales not exactly representable in binary16 are refused.

Both `q5_g64` and `q5_g64_a16` fix native group64: do not add Q4 `--group-size`,
`--region-group`, `--native-groups` or scale-search flags. Without `--gptq-source` either
explicit recipe uses uncalibrated group64 RTN from HF BF16; that is a separate quality arm, not GPTQ.
Existing Q4 conversion and `run_gptq.py` defaults remain four-bit/group32. For a matched GPTQ4
baseline rerun with `--bits 4 --group-size 32`, the **same** text tree/calibration tensor and
separate fresh output/offload directories; import with `--weights q4_g32_a16` for A16 or the
unchanged `--weights q4_g32` for its separate W4A8 performance arm.

**A16 prefill of a native Q4 artifact is not a fast path.** An A16Only `q4_g32_fp16` / `q4_g128_fp16` / `q4_g256_fp16`
projection (`--weights q4_g32_a16`) takes the `Wide` route from 17 tokens (`src/ops/linear/q4/q4_g32_route.h`), a SIMT kernel
launched once per 8-token tile (`q4_g32_wide.cu`), so every 8 prompt tokens stream and decode the whole weight matrix again.
Measured on an RTX 5090 (build `windows-2026.11.07-203-g132c9dcf`, plain-model g32 artifacts, `infernix-serve`, chunk 2048, FP8 KV):
109-112 prompt tok/s at 1k, 2k and 4k tokens against 6,665-7,271 for the same weights stored `AllowA8` (fused/baked FP8 GEMM);
a 65,536-token scoring window of the A16 artifact had not finished after 1,200 s (the A8 artifact took 91 s, a Q5 A16 artifact
145 s), and none finished within 300 s at chunk 128, 512 or 1,024 or with FP8 QK. Use A16 Q4 artifacts only for short windows
(chunk-128 KL anchors), never for long-context scoring or serving. The GGUF-block A16Only route is a different kernel (dense BF16
plus cuBLAS) and is not affected.

#### Mixed Q4 / Q5 artifacts (per fused projection group and layer)

One artifact may hold native `q4_g32_fp16` and `q5_g64_fp16` projections side by side. The unit is a fused
projection group of one layer, because q/k(/v) and gate/up are stored as one matrix and so share a format:
`qkv` (sliding q,k,v; global q,k), `o`, `gate_up` and `down`, across all 60 layers. Start from an INT4 g32 import and
name the groups that come from a matching INT5 group64 checkpoint of the same model (same text tree and calibration):

```text
"<converter-python-3.11>" -m tools.convert.gemma4_q4 convert --model "<BF16-dir>" --text-only --mtp-assistant "<assistant-BF16-dir>" --weights q4_g32_a16 --gptq-source "<work>/gptq4-g32" --q5-gptq-source "<work>/gptq5-g64" --q5-unit down --q5-unit qkv@0-19 --out "<out>/gemma4-mixed.ninfer"
```

`--q5-unit ROLE[@LAYERS]` repeats; `LAYERS` is a comma list of layer numbers or inclusive ranges (default all
layers) and overlapping selectors are a union. Every named group is stored `q5_g64_fp16` with an `A16Only` Use; every
other projection follows the INT4 import unchanged, and `--weights q4_g32` still gives those Q4 projections
`AllowA8` (the Q5 groups stay `A16Only`; `--gemma4-q5-prefill` selects their prefill compute at launch, and applies
to the Q5 groups only). Each group costs `0.75` bit per weight over Q4 (4.5 vs 5.25 bit including scales), so
all four roles over all layers reproduce the full Q5 artifact's size. The flags need `--weights q4_g32|q4_g32_a16`
with `--gptq-source`, refuse `--native-groups`, unknown roles, malformed or out-of-range layers and a source that
is not INT5 g64, and the build receipt lists the cells (`scale_search.q5_source`) and the per-format tensor counts.
The loader, the per-layer workspace arena and the route selection work per prepared projection, so no engine
option is involved.

##### Builder preset `q4q5-mixed-a` (supported option, not the default)

`--preset q4q5-mixed-a` is best-medium with Q5 `o` and `down` in every layer, built in one call: the shared
calibration/render/tokenize/text-tree steps, a group-32 GPTQ pass (`gptq`, `gptq-check`), a 5-bit group-64 pass
(`gptq-q5`, `gptq-q5-check`, checkpoint `gptq-q5`) from the same text tree and calibration tensor, then
`gemma4_q4 convert --weights q4_g32 --gptq-source <gptq> --q5-gptq-source <gptq-q5> --q5-unit o --q5-unit down`. Both
checkpoints therefore use Hessians of **your actual model**. The artifact is the best-medium file plus about 0.94 GB
(0.9393 GB measured on the plain model; 19.34 GB with MTP): Q4 projections keep `AllowA8`, the Q5 projections are `A16Only`.

It is a supported option; `best-medium` stays the general default. Choose it when roleplay-text fidelity is worth +0.94 GB
and about 11 % slower decode.

**Evidence.** The instrument is block-prefill KL at context 512 against each model's own Q8_0 reference, on roleplay
text from public forums.

- **Fresh held-out text** (the reproducible [held-out roleplay corpus](roleplay-heldout.md): 36 forum threads, 72 windows,
  disjoint from the development windows and every calibration text). The deployed diode's candidate A on the default
  route (Q4 cells keep A8, Q5 cells INT8 g64) scored KL 0.0405 against 0.0547 for the promoted best-medium: ratio **0.740**
  (95 % thread-cluster interval 0.722-0.759), lower in all 36 threads. The A16-compute plain-model rebuild scored 0.0272
  against 0.0381 for plain Q4, ratio 0.713 (0.697-0.727).
- **Development windows** (42 threads, 84 windows; the allocation was selected on the plain model on these and PG-19
  prose). Plain model ratio to Q4 0.724; diode ratio 0.762 on A16 compute (interval 0.744-0.781) and 0.747 on the default
  route (0.723-0.770); PG-19 prose ratio 0.742 on A16 compute. Selection on those windows is why the held-out set above is the
  confirmation, not them.
- **Speed and capacity** against the diode best-medium (default route, HTTP, chunk 2048, FP8 KV/QK): decode 64.5 against
  72.6 tok/s at 1k (about -11 %), prefill 3,263 against 3,424 tok/s at 65k (about -5 %), capacity 131,072 tokens with MTP off
  and 122,432 with MTP d1.

**Limits.** Context-512 block KL only: long-context and incremental-decode KL are not measured for this allocation. The
Q5 INT8-g64 prefill route (the measured route above) has a resolved long-context cost on the full-Q5 diode at 65k (KL
0.00108 on 0.0369, +2.9 %; llama-local-tooling `docs/plans/20261124-gemma4-long-context-roleplay.md`); neither route
was measured at long context on this mixed artifact. One GPTQ pass per width (GPTQ is
deterministic, so there is no seed variation), one GPU, roleplay text from three forums that the finetune may have seen,
and a keyword-only content screen. Measure your own build before relying on it. Evidence: llama-local-tooling
`docs/plans/20261123-gemma4-diode-mixed-a.md` and `docs/plans/20261125-gemma4-fresh-heldout.md`.

The build keeps the `default` serve profile and its compute/ring/MTP settings, but uses context `auto` when both
`--profile` and `--context` are omitted. No Q5 profile is selected by this preset at build time. Explicit
`--profile default` retains the historical 131072 context; an explicit `--context` always wins, including `auto`.
The Q5 cells' prefill compute remains a launch choice on the same artifact; the measured route lets the Q4 cells
keep their A8 paths and runs Q5 prefill as INT8 g64:

```text
python -m tools.convert.gemma4_build --preset q4q5-mixed-a --model "<BF16-dir>" --assistant "<assistant-dir>" --gptq-python "<gptq-python>" --out-dir "<camp>/q4q5-mixed-a" --gemma4-q5-prefill int8-g64 --serve "<absolute-infernix-serve-path>" --yes
```

`--gemma4-q5-prefill` applies to the Q5 groups only (narrow decode stays A16 there). The builder needs a server that knows
both `q4_g32_fp16` and `q5_g64_fp16`, a second GPTQ pass (about 25 more minutes) and about 102 GB minimum scratch (132 GB
comfortable) on the work drive. `--score` measures the Q4 cells on their exact W4A8 route and the Q5 cells on A16, so it is not
the default-route figure above.

**Launcher for the finished artifact.** `launcher --artifact <file>` without `--profile` detects native Q5 cells in the
artifact directory and selects `q5-quality` for this mixed file too. For it that means: Q5 cells INT8 g64 (the measured
route; the Q4 cells keep their stored AllowA8 policy, since the override applies to Q5 trunk calls only), an **FP8
sliding ring with FP8 global KV** (the `q5-quality` BF16 ring pin is not applied to a mixed Q4/Q5 artifact: with an
omitted ring it follows global KV, BF16 only with `--kv-dtype bf16`), context `auto` (fitted to available resident VRAM, not a guarantee of the historical 122,432-token MTP d1 capacity),
chunk 2048 (the measured speed protocol), top-k 64, adaptive MTP (3 / 0.9, the generated-profile default; d2 was the earlier one; explicit `--draft-tokens 1` restores the d1 control), and the model alias `gemma4-q5`, a name only. Nothing in that
profile is incompatible with the mixed file. The ring is explicit because mixed-A is the class-B (24 GB) tier: at
1.9 GiB desktop overhead, chunk 512, MTP d1, `--plan --max-context auto` resolves **64,256** tokens with the FP8 ring
and **51,264** with the BF16 ring ([paired study R15](maintainer/gemma4-benchmarks.md#fp8-sliding-ring)), against the 65,536 class minimum. The FP8 ring reaches it only
at 1.5 and 1.7 GiB overhead (73,728 / 68,992); the BF16 ring reaches it at none of the four overheads tested
(60,736 at 1.5 GiB). An explicit `--gemma4-sliding-kv` wins, and an explicit `--profile q5-quality` still pins BF16.
The builder-written launcher instead keeps general settings:
context `auto` by default, chunk auto, `a16` unless `--gemma4-q5-prefill` is given, and the existing alias resolver (same FP8 ring).
To reproduce those settings with `launcher`, pass `--profile default --context auto`
and the same explicit compute/alias overrides. Explicit `--profile default` without `--context` still requests 131072;
an oversized explicit context is not silently shrunk. Both launchers keep the generated-profile draft depth
(adaptive 3 / 0.9; an explicit `--draft-tokens` wins) and neither changes the weights.

The implicit mixed-A auto-context policy is implemented and covered by CPU fake-runner build/launcher/receipt
regressions, including explicit 131072 and shorter/auto overrides. An actual GPU `serve-check` of the newly generated
auto launcher remains pending; neither these CPU tests nor the historical capacity measurement proves that startup.

##### Builder preset `q4q5-cm2` (opt-in, not the default) and its launcher profiles

`--preset q4q5-cm2` reproduces the measured campaign candidate **C-M2** (R4): best-medium with Q5 `o` and `down` in every
layer plus Q5 `qkv` and `gate_up` in layers 20-39 (`--q5-unit o --q5-unit down --q5-unit qkv@20-39 --q5-unit gate_up@20-39`),
two GPTQ passes on your own model, the same build steps and scratch as mixed-A (102 GB minimum, 132 GB comfortable). The
retained diode artifact is 19,946,556,420 B (+1.54 GB over best-medium, +0.60 GB over mixed-A; the plan arithmetic is 4,096 B
high, as for mixed-A). It is an opt-in recipe by operator decision (2026-11-30), never a default, and no detection selects it.

**Evidence (diode finetune, generic calibration, own-Q8 reference, default route with INT8-g64 Q5 prefill, BF16 sliding ring;
short cells FP8 QK, context 512; 65k cells BF16 QK, chunk 2048; paired whole-thread bootstrap, 4,000 resamples):**
KL ratio to mixed-A EN47 0.8006 [0.7601, 0.8433], RP-dev 0.7949 [0.7687, 0.8232], fresh 0.8014 [0.7759, 0.8282], 65k-16
0.8305 [0.7865, 0.8801]; to best-medium 0.574 / 0.587 / 0.592 (EN47 / RP-dev / fresh), every thread lower except one EN
thread against mixed-A (11 of 12) and two RP threads (40 of 42). The R12 table of the campaign record carried a wrong fresh
delta and a wrong EN comparison arm; these values are the corrected ones (llama-local-tooling
`docs/plans/20261130-gemma4-cm2-launcher-profile.md`).
**Costs and limits:** decode below the anchors (clean timing, 3 cold starts per arm in a Latin square, one binary, the generated `cm2-32gb`
flags at 66,560 context, 2026-11-30 follow-up): decode medians 94.9 / 91.0 / 76.4 tok/s at 1k / 16k / 64.5k prompts vs mixed-A 107.3 /
97.4 / 81.1 (≈ −6 to −12 %) and best-medium 114.9 / 115.2 / 89.9 (≈ −15 to −26 %); prefill 5520 / 4090 / 3120 tok/s at 4.5k / 32k /
64.5k vs best-medium 6350 / 4560 / 3380; start-level ranges within ±3 %, arms compared inside that run only. Completed-only MTP acceptance
on 24 natural requests per arm (two seed sets, deterministic per seeds): **0.7709 [0.7637, 0.7779]** vs mixed-A 0.7673 and best-medium
0.7436 — no measured acceptance penalty; on the four stage-C seed prompts the shipped INT8-g64 route reads 0.7565 (identical over all 3
starts) against 0.783 on the earlier A16 route (n = 1 there; unresolved, operator-declared likely noise). Untouched confirmation measured
and **confirmed** (new 36-stream draw under the R5 corpus contract, C-M2/mixed-A ratio 0.7850 [0.7598, 0.8109], C-M2/best-medium 0.5849).
Key-only global KV has no measured short-context quality cost on this recipe (fresh 0.9758 [0.9517, 0.9993], RP-dev unresolved);
the paired65k ring-wrapping result below is now available. Quality beyond65k, QK cost on this recipe, and physical24GB cards
remain unmeasured. One GPTQ pass per width; nothing here is measured on your build.

**Profiles (opt-in; `launcher --profile cm2-32gb|cm2-24gb`, or `--preset q4q5-cm2` whose omitted profile is `cm2-32gb`).**
Both require a mixed Q4/Q5 artifact (`launcher` refuses otherwise), use INT8-g64 Q5 prefill (the scored route), FP8 global
KV, FP8 QK, adaptive MTP (3 / 0.9; measured at d2), `--max-context auto`, top-k 64, alias `gemma4-cm2`, and — the roleplay thinking
defaults — `--default-thinking-budget 8192` and `--default-max-tokens 16384`; explicit flags win. **`cm2-24gb` also emits
key-only global KV** (`--gemma4-key-only-kv`), the measured 65k lever on that tier; `cm2-32gb` keeps ordinary global K/V:

| Profile | Ring | Key-only global KV | Chunk | Headroom | Command flags (after the artifact path) |
|---|---|---|---:|---:|---|
| `cm2-32gb` (class C) | **BF16, pinned** | off | 2048 | 1,024 MiB | `--max-context auto --kv-capacity auto --vram-headroom-mib 1024 --kv-dtype fp8 --default-max-tokens 16384 --gemma4-sliding-kv bf16 --gemma4-q5-prefill int8-g64 --gemma4-qk fp8 --max-concurrency 1 --prefill-chunk 2048 --logits-dtype bf16 --top-k 64 --default-thinking-budget 8192 --spec mtp --draft-tokens 2 --device-snapshot-slots 0 --host-context-mib 8192` |
| `cm2-24gb` (class B) | follows global KV (FP8) | **on** (`--gemma4-key-only-kv`) | 512 | 64 MiB | as `cm2-32gb` with `--vram-headroom-mib 64 --gemma4-key-only-kv --gemma4-sliding-kv fp8 --prefill-chunk 512` |

A sampled, thinking-on roleplay screen on C-M2 (T 1.0/top-p 0.95/top-k 64/min-p 0, 8,192 thinking budget,
12,288 output cap, three adult-roleplay continuations, three fresh starts) measured `--draft-tokens 2`
**+3.22 %** at 131,072 configured capacity and **+9.73 %** at 65,536, descriptively; every completion was a
natural stop. That screen alone changed no default (tooling ledger C16). A later qualification ran the
existing MTP tests with d2 arms, `--plan` on all six 31B profiles, a 24 GB-emulated `cm2-24gb` start and
sampled 32k cells on mixed-A/q5-g64: d2 costs only **526,336 B** more and passed the memory and tier gates
(mixed-A +11.74 %, q5-g64 +9.41 % at 32k). Its first correctness run exited 1 on the **d1 reference arm**
because the near-tie screen measured only the plain winner's drift; a preregistered candidate-local screen
was then fixed (exact plain top-2 tie, both picks in the other row's top-8, gap bounded by the candidate
drift over the top-8 union), and the Gate 1 rerun exited 0 for d1/d2/d5. **`--draft-tokens 2` was therefore
the generated-profile default** on `default`, `q5-quality`, `q5-long-context`, `cm2-32gb` and `cm2-24gb` (since superseded: all six 31B profiles now default to adaptive 3 / 0.9);
`memory-16gb` kept 1 (its fixed layout was qualified at d1; it now takes adaptive 3 / 0.9 too), and since the operator's
2026-12-11 decision the separate 26B `dc26b-*` launcher profiles also defaulted to d2, now adaptive 6 / 0.9 on `dc26b-general`, `dc26b-rp-quality` and `dc26b-24gb` and still fixed d2 on `dc26b-16gb` (an explicit
`--draft-tokens 1` is the d1 control; see
[gemma4-model.md](maintainer/gemma4-model.md#context-capacity-and-kv-options-fp8v30-artifacts-2026-12-07)). d2 is a
throughput choice with **no
fidelity claim**; the per-request/CLI override is unchanged (tooling ledger C18).

Why `cm2-24gb` takes key-only and `cm2-32gb` does not: key-only stores the global FP8 K plane alone and rebuilds V from K,
halving the global KV payload — 41,280 → 20,640 B/token over the ten global layers, i.e. **1,290 MiB at 65,536** and
2,580 MiB at 131,072. At the 24 GB class (ballast-emulated) that is what holds **65,536 with MTP d1 at ≤ 1.9 GiB desktop
overhead** (78,016 / 67,136 / 56,320 tokens at 1.5 / 1.9 / 2.1 GiB); ordinary FP8 global KV still cannot: its plan reaches
66,496 only with MTP off at 1.7 GiB, and real emulated starts resolve ≈14.5k fewer (50,304 at 1.7 GiB). Its quality cost at that context is **measured as none** on C-M2: the
paired 65k roleplay study scored KONLY − ORD **−0.00114 KL [−0.00248, −0.00028]** (window; block
[−0.00263, −0.00002]), ratio 0.9816, 12/16 windows lower — a resolved small improvement, not a penalty
(llama-local-tooling `docs/plans/20261130-gemma4-keyonly-longcontext-quality.md`, ledger C14). At 32 GB the BF16 ring
already measures 131,072, so that profile takes no change measured only through 65k.
The residue: **quality beyond65,536 remains unmeasured**, even where key-only auto capacity exceeds65k
(78,016 tokens at1.5GiB overhead;56,320 at2.1GiB). Human-rated roleplay is unmeasured, and the24GB rows are
ballast-emulated, not physical-card results. **To disable:** `launcher --profile cm2-24gb ... --no-gemma4-key-only-kv`
drops the flag and restores ordinary global FP8 K/V; an imported command can delete the flag instead. The engine has no
negation flag — `--gemma4-key-only-kv` is a switch and omission is off — so a launcher generated without it is the revert.

The two roleplay defaults (operator, 2026-11-30): model-origin thinking is capped at 8,192 tokens for requests that set
none — the measured default-request band on these artifacts is 600-1,400 thinking tokens and 8,192 leaves headroom for
heavy world-building reasoning (SillyTavern-style templates run 4,096-8,192) — and the output limit for requests without
`max_tokens` is 16,384 (server default 8,192). Both are per-request overridable (`thinking_budget` / `max_tokens` in the
chat API; every app sets its own), and `--default-thinking-budget`/`--default-max-tokens` on the command win over the
profiles. The answer room accounts within the output limit and is context-internal (no VRAM-plan change): at a 16,384
limit the 8,192 budget stands (reserve 4,096); tighter limits or a near-full context lower it (measured live: a 1,536-token
limit lowered a 4,096 default to 1,152, the control closed the thought, and the model answered).

Why the rings differ: the BF16 ring costs C-M2 **no context at 32 GB** (131,072 measured with the generated `cm2-32gb`
command: ready in 4 s, 28,948 MiB in use at ready on a desktop that held 1,690 MiB before the start, six `serve-check`
probes pass, four thinking-on completions end naturally) while the FP8 ring costs fidelity that grows with context
(Q5: +0.00097 at 65k, +0.00387 ≈ 4x at 118.8k; **C-M2 itself, FP8 minus BF16 ring: EN47 +0.00362 (+6.7 %), RP-dev +0.00134
(+4.4 %), fresh +0.00114 (+3.5 %), 65k-16 +0.00128 (+2.1 %), all intervals above zero**). At 24 GB the FP8 ring is the capacity
lever (BF16 ring, MTP d1, 1.9 GiB overhead: 23,552 tokens against 36,608). `--gemma4-sliding-kv fp8` on `cm2-32gb` or
`bf16` on `cm2-24gb` wins and is the documented switch; `--gemma4-qk bf16` (and `--gemma4-q5-prefill a16`) are the
coding/maximum-fidelity switches.

**Card classes.** 16 GB: **not possible** — the weights alone are 18.5 GiB with MTP (18.1 GiB without) against a 16 GiB
card (`--plan` on the real artifact: 9,216 tokens need 2,499 MiB beside the weights at chunk 2048 and 1,040 MiB at chunk 128, with 0 MiB
remaining; short by that much even key-only/FP8 ring/MTP off); use the IQ3 tiers. 24 GB (class B, usable 24,455 MiB minus
1.5-2.1 GiB desktop overhead, headroom 64 MiB, chunk 512, **emulated by an active VRAM ballast on a 32 GB card, never a
physical 24 GB card**), auto start, resolved tokens by overhead 1.5 / 1.7 / 1.9 / 2.1 GiB:

| Setting | 1.5 | 1.7 | 1.9 | 2.1 |
|---|---:|---:|---:|---:|
| FP8 KV, FP8 ring, MTP d1 (ordinary; `--no-gemma4-key-only-kv`) | 42,496 | 39,552 | 36,608 | 30,656 |
| FP8 KV, FP8 ring, MTP off | 53,248 | 50,304 | not run | not run |
| FP8 KV, BF16 ring, MTP d1 | not run | not run | 23,552 | not run |
| key-only, FP8 ring, MTP d1 (**`cm2-24gb` as generated**) | 78,016 | not run | 67,136 | 56,320 |
| key-only, FP8 ring, MTP off | not run | not run | 86,784 | not run |

So **65,536 is not reachable with ordinary FP8 KV at any overhead (not even MTP off)**; the generated `cm2-24gb` profile
reaches it **with MTP d1** through 1.9 GiB via its key-only default (67,136 tokens at 1.9 GiB; 1,290 MiB less global KV at
65,536 than ordinary FP8), and the 65k quality cost is measured as none (−0.00114 resolved, above).
**32,768 is reached through 1.9 GiB and not at 2.1 GiB** by the ordinary-FP8 row (30,656; key-only reaches it at every overhead, 56,320 at 2.1). Each emulated start answered a
thinking-on completion. The `--plan` sizing (exact against the retained plan rows, 128 of 128 plans, with C-M2 = the mixed-A
plan + its 601,767,936 B weight delta − 2,387,968 B) lists 60,544 / 55,808 / 51,072 / 46,336 for the first row: **real
emulated starts resolved ≈ 14.5-18k tokens (≈ 0.63-0.78 GiB) fewer than the plan, for C-M2 and for the mixed-A control (49,792 against 64,256 at
1.9 GiB), cause unresolved**; quote the starts, not the plan. QK precision does not change capacity (16 of 16 plan pairs identical bytes).
32 GB (class C): 131,072 is measured with both rings (MTP off), the FP8 ring with MTP d1, and the full `cm2-32gb` command; the plan
keeps every ring/KV/MTP row at 131,072 through 2.1 GiB (BF16 ring + MTP d1 has the least slack, 549 MiB of plan slack at 2.1 GiB,
which the emulated-start offset above would consume: context is `auto`, so a heavier desktop resolves less instead of refusing).
Not measured: physical24GB cards, laptops, Linux, or multi-start timing at each emulated card-class fit. The clean matched timing above has its own retained-artifact scope.

```text
python -m tools.convert.gemma4_build --preset q4q5-cm2 --model "<BF16-dir>" --assistant "<assistant-dir>" --gptq-python "<gptq-python>" --out-dir "<camp>/q4q5-cm2" --serve "<absolute-infernix-serve-path>" --yes
python -m tools.convert.gemma4_build launcher --artifact "<q4q5-cm2.ninfer>" --serve "<absolute-infernix-serve-path>" --out "<camp>/serve-cm2-24gb.cmd" --profile cm2-24gb
```

The desktop launcher takes a generated command through **Import script** (every flag the profiles emit has a Configure control
and is accepted for Gemma 4; an explicit BF16 ring is kept); it has no profile concept and no native recipe was added.

#### Research-only presets: `q4q5-mixed-b`, `forum-iq3-16gb`, `forum-iq3-16gb-quality`

These reproduce the measured campaign recipes from any BF16 fine-tune. They are **labels, never defaults**, and
every number below was measured on the diode finetune campaign — none of it is a measurement of your build
(`--score` measures your own).

- `q4q5-mixed-b` (about 20.14 GB, planned 20,139,580,420 B; the measured artifact is 20,139,576,324 B) is
  best-medium with Q5 `gate_up` in every layer and `down` in layers 20-59: two GPTQ passes on your own model's
  Hessians (`--q5-unit gate_up --q5-unit down@20-59`), the same shared text tree and calibration as mixed-A.
  Measured: fresh held-out roleplay KL 0.6196 [0.6061, 0.6324] of best-medium (context-512 block KL, diode,
  default route), 65k KL 0.06673 [0.06181, 0.07352] against medium's 0.08497, clean 65k medians 3109.60 PP /
  76.14 TG tok/s (medium 3380.24 / 95.01; mixed-A 3233.83 / 83.49).
- `forum-iq3-16gb` (campaign F2) and `forum-iq3-16gb-quality` (campaign F1) quantize with the pinned per-tensor
  allocation of the registered X2/F arms on the deployed IQ3_XXS base: F2 = sliding-layer K IQ3_XXS, V IQ3_S,
  `ffn_down` 20-39 IQ3_S (Q/K IQ2_S, O IQ3_S, gate/up/remaining V/down IQ3_XXS; global layers keep the native
  tied handling); F1 = V IQ3_S, all Q/K IQ3_XXS, `ffn_down` 20-39 IQ3_S and 40-59 IQ4_XS. The tied vocabulary
  is stored as `q4_g32` with absmax scale search (`--vocab-weights q4_g32 --vocab-scale-search absmax`).

**Roleplay calibration imatrix is required for the forum presets.** They never use the public English corpus
and never reuse a diode or publisher matrix: pass `--rp-raw DIR` (the six raw forum parquet files from
`python -m tools.eval.roleplay_heldout fetch --out DIR`) and at least one `--rp-against PATH` (your evaluation
or earlier calibration texts; the corpus is shingle-checked disjoint from them). The builder runs
`python -m tools.eval.roleplay_calibration build` on your own model's tokenizer, renders the usual
400 × 512-token chat-prefixed chunks and collects the imatrix from your model; the corpus id, SHA-256, seed and
excerpt count are recorded in the build receipt and `BUILD-SUMMARY.md`. Forum text is not committed anywhere.
`--calibration-text` is refused for these presets.

`forum-iq3-16gb` embeds the FP8 assistant by default; `--assistant-encoding q4-g32`
(`--mtp-weights q4 --mtp-head q4_g32`, balanced, better observed acceptance, 24,772,608 B larger than g256) or
`--assistant-encoding q4-g256` (`--mtp-weights q4_g256 --mtp-head q4_g256`, smallest, higher tested context)
store the draft smaller. Measured anchors: explicit 32k+MTP passed under active ballast with dedicated peaks
13,815.95 / 13,791.95 MiB (g32 / g256); highest passing contexts 37,888 (fp8, next refusal 38,912) and 47,104
(g256, next refusal 49,152), not exact maxima; the g32 maximum is unmeasured. Fresh forum KL ratio 0.9707
[0.9415, 1.0018] to the deployed XXS control (unresolved — superiority not demonstrated); long-window ratio
0.8790 [0.8557, 0.9027] resolved. The historical <0.85 fresh-superiority gates stay failed where registered.

`forum-iq3-16gb-quality` embeds the FP8 assistant but generates its launcher **without MTP**; the
`serve-<name>-mtp.cmd` launcher beside it is the explicit opt-in override using the native flags
`--spec mtp --draft-tokens 3 --spec-min-p 0.9 --allow-shared-memory` (shared memory is system RAM over PCIe, not a resident fit).
Its fresh forum KL ratio 0.847 missed the registered 0.85 gate on the plain control; key-only/FP8-ring/chunk-128
serving passed 32768/36864/38912 and refused 39936 under ballast with MTP off.

`forum-iq3-16gb-compact` (research-only, **unmeasured quality**) is the vision-capable 16 GB recipe: IQ3_XXS base, R4 and
gate/up on layers 40-49 in IQ2_S, a q4-g256 assistant by default (11,311,340,548 B planned with it) and, with
`--with-vision`, a Q8 vision tower that the `memory-16gb` launcher offloads to pinned RAM with 70 soft tokens. IQ2_S in the
dense feed-forward layers has no quality measurement. It was started only under the 16 GB ballast simulation (A16 and C16,
PR requalification `pr-v2a1`, 125-126 tok/s with adaptive MTP on, about 82 tok/s with it off; see the
[small-card guide](gemma4-on-16gb-or-24gb.md)); no physical 16 GB card was measured. Its imatrix pass uses `--no-op-offload`;
no other preset's recipe changed.

MTP embedding (the stored assistant and its encoding) stays separate from MTP enable (the launcher/runtime).

Both forum presets build the **16 GB serve profile** by default (`--profile memory-16gb`: key-only FP8 global KV and
ring, chunk 128, auto context, 64 MiB headroom, adaptive MTP 3 / 0.9 (their capacity anchors were measured at d1), a plan-then-fallback launcher), because that is the layout
their capacity anchors were measured on. `--profile default` builds
the general 131k launcher instead (FP8 K+V, chunk auto, adaptive MTP) for a card that can hold it, and is not the measured
16 GB configuration.

#### Research-only preset: `iq3-xxs-feedback` (campaign X5 stage 1)

`--preset iq3-xxs-feedback` reproduces the registered X5 Hessian-feedback recipe from any BF16 fine-tune: the
deployed IQ3_XXS role allocation with **all 410 projections re-solved by decoder-layer-sequential Hessian error
feedback** (FP64 covariance capture, exact IQ decode rounded BF16), packed same-bytes over the stock own-imatrix
XXS container and imported with the ordinary IQ3 route (native A8 scoring; speed unchanged by construction — no
timing claim). Planned artifact 13,019,175,940 B (the same bytes as the deployed XXS `.ninfer`; the campaign's
stock container was 11,103,270,944 B on the campaign inputs). Measured on the diode finetune, candidate/deployed-KL
ratios RP-dev 0.4388 [0.4248, 0.4551], fresh 0.4463 [0.4225, 0.4714], 65k-16 long 0.5263 [0.5024, 0.5502],
untouched short confirmation 0.4455 [0.4239, 0.4720] — confirmed at the historical <0.85 strength. Labels:
research-only, never a default.

Extra needs beyond the IQ3 route (all in [the IQ3 path below](#create-the-smaller-iq3-files-from-hf-bf16)): the
research tooling checkout, `--feedback-tooling <llama-local-tooling>` (or `INFERNIX_FEEDBACK_TOOLING`), which carries
`converter/gguf/iq_hessian_feedback.py`; the GPTQ Python environment (the tool's interpreter, `--gptq-python`;
`gguf` comes from `<llama.cpp source>/gguf-py`, which the builder puts on the research steps' `PYTHONPATH`); `ggml-base`
beside the llama.cpp binaries; exclusive GPU use for the feedback pass (the Dark Craving build measured 123.0 min,
the diode campaign 2.3 h of GPU loop time); and about 112 GB of work drive (102.3 GB peak at the baseline step: Q8_0
metadata template, the lossless BF16 projection GGUF and the stock container; 35.2 GB at the end). The preset also
requires `--rp-raw`/`--rp-against` in every mode: the registration corpus, validation windows and the untouched
confirmation draw are always built from the pinned forum corpus of your own model and never reuse public or
diode data. The Dark Craving build took 317 min end to end, 120.4 of them in a spilling imatrix pass.

**Imatrix choice is explicit.** The campaign stage 1 measured the **generic templated English** imatrix; that
campaign-faithful stack is the default. `--imatrix-corpus roleplay` swaps the importance matrix to the pinned
forum calibration corpus of your own model — an **UNMEASURED stack** (everything else stays the registered
recipe). The build plan, `BUILD-SUMMARY.md` and the receipt label the choice.

**Imatrix placement** (all IQ3 presets, including this one): since 2026-11-29 the default is `fit` — the builder runs
`llama-imatrix` without `--gpu-layers` so llama.cpp places the layers itself (measured 11 min instead of 31 min for the
100 passes on a 32 GB card, and far less VRAM; the paired fit-vs-default KL effect on the finished artifacts was
negligible). `--imatrix-placement legacy` (old name `default`, still accepted) keeps the pre-2026-11-29 frozen
`--gpu-layers 999` argv unchanged and reproduces the bytes of artifacts built before the flip. The placement changes the
collected numbers, so the two are different recipes: the plan, `BUILD-SUMMARY.md` and the receipt name the placement, and
a legacy work dir and a fit work dir never resume each other. Measured effect on the artifact:
[the imatrix pass on smaller GPUs](#create-the-smaller-iq3-files-from-hf-bf16).

The damping policy is **frozen** from the campaign's validation-only stage-0 selection (attn 0.01x120,
0.03x230, down 0.1x60 tensor counts) and is never re-selected; the registered stage-0 gate is copied into the
work dir unchanged and pinned by SHA-256. Pipeline stages: `rp-corpus` (+ `calibration-source` for the public
imatrix) → `calibration-render` → `gguf-bf16` → `gguf-q8` (kept as the metadata template) → `imatrix` →
`feedback-config` → `feedback-prepare` (registration; writes the untouched confirmation draw) →
`feedback-register` (pins tool/solver SHAs, config hash, metadata template) → `feedback-baseline` (stock
quantize with whole/slab parity on all 410 tensors) → `feedback-capture` (the FP64 Hessian-feedback pass) →
`feedback-pack` (same-byte pack, re-reads every payload) → `convert` → `receipt-check` → `finalize`. The
receipt check enforces the registered same-bytes facts: 410 projections at exactly 11,087,462,400 projection
bytes and the planned artifact size. The receipt and `BUILD-SUMMARY.md` record the imatrix, stage-0 gate,
damping, tool/solver/config and candidate SHAs.

Launcher defaults follow the mixed-A style: default serve profile, MTP (adaptive 3 / 0.9 now; two fixed draft tokens when this was written), **auto context**.
Memory expectations: the file is 13.02 GB; the measured 32k+MTP anchors were taken on the F2 forum allocation,
**not** on this container — treat any 16 GB capacity claim for this exact container as unmeasured.

### Bundled recommendations (labels, not CLI profiles)

`--list-presets` and `--help` print the resolved quality / balanced / context bundles per card class
(16 GB ≥ 32k, 24 GB ≥ 64k, 32 GB ≥ 131k, about 1.9 GiB desktop overhead assumed). Each label resolves to a
concrete preset + serve profile + explicit flag combination with its measured anchors — for example the 16 GB
balanced bundle is `--preset forum-iq3-16gb --assistant-encoding q4-g32` served with `--profile memory-16gb`,
and the 16 GB context bundle is the same preset with `q4-g256`. Explicit operator flags always win; key-only KV
stays explicit; the targets are planning targets, not capacity promises. `resolve_bundle` refuses an explicit
context beyond the bundle's measured anchor (the shortfall is named, never silently spilled), and auto context
stays auto: read the resolved limit from `/v1/models` after startup. On 24 GB the measured anchors are
best-small 91.4k, best-medium 71.2k and mixed-A key-only 67.6k with MTP (ballast); Q5 never meets 64k there.
On 32 GB the medium default reaches 131k physically, mixed-A with FP8 ring or key-only reaches 131k explicitly.

### Create the smaller IQ3 files from HF BF16

This is the complete path from a BF16 Hugging Face fine-tune of Gemma 4 **31B dense** (not the 26B-A4B MoE) to a
finished IQ3 `.ninfer`: which presets take it, the tools and environments it needs, the exact commands, the shared
calibration inputs and how they are verified, and what each step costs. Source files stay read-only; use output
and scratch directories outside that tree. Preset status: `iq3-xs` and `iq3-xxs` are supported (user-facing);
`forum-iq3-16gb`, `forum-iq3-16gb-quality` and `iq3-xxs-feedback` are **research-only** (measured on the diode
fine-tune, never defaults, and `iq3-xxs-feedback` additionally needs the research tooling checkout).

#### Which presets need the own-model Q8_0 and the llama.cpp imatrix pass

| Preset | Own-model Q8_0 GGUF | `llama-imatrix` pass | Other calibration |
|---|---|---|---|
| `iq3-xs`, `iq3-xxs` (supported) | yes, pruned after the imatrix pass | yes, on the generic templated English corpus | none |
| `forum-iq3-16gb`, `forum-iq3-16gb-quality` (research-only) | yes, pruned after the pass | yes, on the pinned forum roleplay corpus of **your** model (`--rp-raw`, `--rp-against`) | none |
| `iq3-xxs-feedback` (research-only) | yes, **kept** as the metadata template until packing | yes, generic templated text by default (`--imatrix-corpus roleplay` is an unmeasured stack) | FP64 Hessians of the forum corpus, collected by the research tool (GPU) |
| `best-small`, `best-medium`, `q5-g64`, `q4q5-mixed-a`, `q4q5-mixed-b`, `q4q5-cm2` | **no** | **no** | GPTQ Hessians of your model (below) |
| `draft` | no | no | none (uncalibrated absmax) |

The Q4/Q5 GPTQ tiers do not touch llama.cpp. `tools/gptq/run_gptq.py` runs LLM Compressor's GPTQ over a text-only
BF16 tree (`calibration-tokens`, `text-tree`, `gptq`, `gptq-check`); the Hessians are accumulated from your model's own
activations while it quantizes layer by layer, and the `imatrix_mse` observer weighs the scale search by the
activations seen at each projection. No GGUF, Q8_0 or `llama-imatrix` is involved and the GPTQ environment is
separate (`setup-gptq`). Never reuse another fine-tune's Hessians or imatrix.

#### Tools and environments

| Need | What |
|---|---|
| Converter interpreter | The Python that starts `python -m tools.convert.gemma4_build`: Python 3.11 or newer with CUDA `torch`, `numpy`, `safetensors`, `tokenizers`, `gguf`, `transformers`, `sentencepiece` and `pyarrow` (default corpus export); the forum presets also need `lxml==6.1.2` (`tools/eval/roleplay_heldout/requirements.txt`; a different parser stack can change the corpus). **This checkout's own `.venv` has none of the torch stack**: `--check` with it fails ("converter Python did not run: No module named 'torch'"); the verified interpreter is the llama-local-tooling repository's `.venv` (`uv sync --extra dev`; Python 3.13.10, torch 2.13.0+cu130, gguf 0.19.0, transformers 5.15.1, tokenizers 0.22.2, sentencepiece 0.2.2, pyarrow 25.0.1, lxml 6.1.2). `--check` names what is missing. |
| llama.cpp | `--llama-cpp <binary dir>` with GPU-enabled `llama-imatrix` and `llama-quantize` (and `ggml-base` beside them for `iq3-xxs-feedback`), `--llama-cpp-source <checkout>` with `convert_hf_to_gguf.py` and `gguf-py/`. Measured with build 12480 (`7f106b545`). Environment fallbacks `INFERNIX_LLAMA_CPP`, `INFERNIX_LLAMA_CPP_SOURCE`. |
| MTP assistant | `--assistant <dir>` (the BF16 `google/gemma-4-31B-it-assistant`), or `--no-mtp`. A trunk GGUF cannot reconstruct it. |
| Forum presets and `iq3-xxs-feedback` | `--rp-raw <dir>` (the six pinned raw parquet files; restored automatically if missing, below) and `--rp-against <text or dir>` (repeatable; every evaluation or earlier calibration text the corpus must be thread- and shingle-disjoint from). |
| `iq3-xxs-feedback` only | `--feedback-tooling <llama-local-tooling checkout>` (or `INFERNIX_FEEDBACK_TOOLING`) carrying `converter/gguf/iq_hessian_feedback.py` and the registered stage-0 record; `--gptq-python`, the interpreter that runs the research tool (torch, transformers, safetensors; it does not need `gguf`: the builder puts `<llama.cpp source>/gguf-py` on those steps' `PYTHONPATH`, replacing a user `PYTHONPATH` for them). |
| GPU | CUDA for the imatrix pass and the feedback pass; the artifact is served on Blackwell (`sm_120a`). Exclusive use of the GPU during the feedback pass is the operator's responsibility. |
| Imatrix placement | `--imatrix-placement fit` (the default since 2026-11-29: `--gpu-layers` is omitted and llama.cpp places the layers; faster and lighter on smaller cards) or `legacy` (the pre-2026-11-29 frozen `--gpu-layers 999` argv; `default` is accepted as its old name and it reproduces the bytes of artifacts built before the flip). IQ3 presets only. |
| Checkout | A clean infernix Git checkout (tracked modifications are refused so the receipt names the code that ran). |

Both IQ3 presets are text-only by default; `--with-vision` is explicit and outside the measurements here.

#### Commands

From this checkout; `<py>` is the converter interpreter above, directories are explicit and outside the source tree:

```text
<py> -m tools.convert.gemma4_build --preset iq3-xxs --model "<BF16-dir>" --assistant "<assistant-dir>" --llama-cpp "<llama-bin-dir>" --llama-cpp-source "<llama-source-dir>" --out-dir "<camp>/iq3-xxs" --work-dir "<scratch>/iq3-xxs" --check
<py> -m tools.convert.gemma4_build --preset iq3-xxs ...same arguments... --dry-run
<py> -m tools.convert.gemma4_build --preset iq3-xxs ...same arguments... --yes
<py> -m tools.convert.gemma4_q4 verify --artifact "<camp>/iq3-xxs/<name>.ninfer"
<py> -m tools.convert.gemma4_build serve-check --launcher "<camp>/iq3-xxs/serve-<name>.cmd"
```

`iq3-xs` differs only in `--preset`; `memory-16gb` (`launcher --profile memory-16gb`) is specifically XXS. The
research presets add their inputs to the same command:

```text
<py> -m tools.convert.gemma4_build --preset forum-iq3-16gb --assistant-encoding q4-g32 --rp-raw "<raw-dir>" --rp-against "<eval-text-or-dir>" ...
<py> -m tools.convert.gemma4_build --preset iq3-xxs-feedback --rp-raw "<raw-dir>" --rp-against "<eval-text-or-dir>" --rp-against "<more>" --feedback-tooling "<llama-local-tooling>" --gptq-python "<gptq-python>" ...
```

`<name>` defaults to the sanitized `<HF-directory-name>-<preset>` (`--name` sets it); the artifact is
`<out-dir>/<name>.ninfer` and the build prints its path and the launcher's. Identical arguments resume a failed build
at the failed step; a changed argument needs a fresh `--work-dir`. `--check` runs only the preflight; `--dry-run`
also prints every step with its estimate, resources and exact command and writes nothing. `--keep-work` keeps the work
directory (matrix, corpus, IQ3 GGUF, logs) but BF16/Q8 staging is still pruned after its last use; there is no
shared cross-preset imatrix cache and no `--imatrix`/`--gguf-source` override (an existing own-model GGUF can use the
direct import workflow instead).

The pipeline per preset: `iq3-xs`/`iq3-xxs`: `calibration-source` (pinned public text), `calibration-render` (400 chat-prefixed chunks of 512 tokens),
`gguf-bf16`, `gguf-q8`, `imatrix`, `gguf-quantize` (measured allocation pins), `convert`, `receipt-check`,
`finalize`. The forum presets replace `calibration-source` by `rp-corpus`. `iq3-xxs-feedback` is described in its own
section above. No publisher or base-model importance matrix is ever substituted; the projections are imported
verbatim, vocabulary/norms/scalars come from the HF BF16 and MTP from the explicit assistant. The build verifies storage
and writes the artifact, two conversion receipts, `BUILD-SUMMARY.md`, the builder receipt and `serve-<name>.cmd`.

#### Shared calibration and evaluation inputs

Every input besides the model is a pinned public download or a deterministic function of one.
`tools/convert/gemma4_build_inputs.json` (generated by `python -m tools.convert.gemma4_build_inputs manifest`,
kept equal to the code by a test) records for each: source repository, **pinned revision**, file sizes and SHA-256,
licence, the code that derives it (cleaning rules `rp-forum-filters/1`, selection version), its seed and the published
hash of the result.

| Input | Source and pin | Derived by |
|---|---|---|
| Public English calibration text | `eaddario/imatrix-calibration` `e87ed55dcba9d9c3a3e41539f3e728e981b1daa4`, `combined_en_large.parquet` (12,083,615 B, sha256 `8a804421...`, MIT per the dataset card) | `export_author_text`: 20,360,187 B, sha256 `82b7e780...` |
| Raw forum text | `lemonilia/roleplaying-forums-raw` `6ba79e71d8266428eee590f634bf77aedead39b9`, six parquet files, 305 MB, each pinned by size and SHA-256 (**CC-BY-4.0**, the members' writing) | `roleplay_calibration` (seed `20261130`, published corpus sha256 `2232e11f...`), `roleplay_heldout` (seed `20261125`, `61ea33b9...`, evaluation only) |
| Thread exclusion lists | `tools/eval/roleplay_heldout/excluded_threads.json`, `tools/eval/roleplay_calibration/{fresh_heldout,calibration}_threads.json` (committed, LF, hashed in the manifest) | - |
| `--rp-against` evaluation texts | camp files without a pin (the development, long-context and confirmation sets) | the builder hashes every file |

Raw corpora are **never committed** (licence and size); the manifest and the tooling are. On **every start** the
builder (a) hashes the committed thread lists, an explicit `--calibration-text`, every pinned raw file and every
`--rp-against` file, and writes `<work>/inputs-manifest.json` (copied into the build receipt and `BUILD-SUMMARY.md`);
(b) restores a missing or wrong pinned raw file from its pinned revision, **keeping a wrong file as
`<name>.rejected-<sha8>` rather than deleting it**; (c) regenerates its own cached public text and parquet when their
hash differs from the pin (a finished step whose pinned output no longer hashes to it reruns); (d) refuses a resume
whose `--rp-against` text changed since the corpus was drawn. An explicit external input (`--calibration-text`,
`--rp-raw`, `--rp-against`, the model, assistant, tooling, llama.cpp paths and interpreters) is never removed, moved or
rewritten by any step: a plan that would own one, for example a work directory inside it, is refused before anything
is written. By hand:

```text
<py> -m tools.convert.gemma4_build_inputs verify --rp-raw "<raw-dir>" --public-calibration "<source.txt>" --against "<eval-dir>"
<py> -m tools.convert.gemma4_build_inputs fetch  --rp-raw "<raw-dir>" --public-calibration "<source.txt>"
```

An explicit `--calibration-text` that is not the pinned corpus is a **custom text**: it is hashed, recorded and never
modified, but no pin can restore it. The roleplay calibration corpus equals its published hash only when the
`--rp-against` texts remove no candidate thread; `rp-corpus/provenance.json` holds what a build actually made.

#### What it costs

Measured on the Dark Craving fine-tune (RTX 5090 32 GB, AM4 desktop, NVMe, Windows 11; Q8_0 32,635,677,152 B, BF16
GGUF about 62.5 GB); `--dry-run` prints these per step and the preflight compares them with your machine. Fields
not measured are left out of the plan.

| Step | Time | Work drive held | VRAM / RAM |
|---|---:|---:|---|
| `gguf-bf16` | 6.8 min | 62.5 GB | - |
| `gguf-q8` | 2.2 min | 95.1 GB (BF16 + Q8_0) | - |
| `imatrix` (100 passes) | 11 min with the fit default placement (below); 31 min with `--imatrix-placement legacy` on this card | 95.1 GB | fit: 30.3 GiB dedicated here; legacy placement: 32.6 GiB VRAM with every layer resident; RAM: the memory-mapped Q8_0, peak working set 33-36 GiB |
| `gguf-quantize` (IQ3) | about 45 min (an estimate, not re-measured) | 73.6 GB | CPU |
| `feedback-baseline` | 53.9 min | 102.3 GB, the peak of the whole build | CPU |
| `feedback-capture` | 123.0 min | 54.9 GB | GPU; peaks not recorded |
| `feedback-pack` | 2.1 min | 65.9 GB | - |
| `convert` | 4.1 min | 24.1 GB (35.2 GB for the feedback preset) | - |

End to end the Dark Craving `iq3-xxs-feedback` build recorded 317 min (5.3 h), of which the imatrix pass was 120.4 min
in that build; a plain IQ3 build is about 1.5-2 h. Preflight requires 100 GB free for `iq3-xs`/`iq3-xxs` (95.1 GB peak)
and 112 GB for `iq3-xxs-feedback` (102.3 GB peak), plus the artifact (file size + 2 GB) when output and scratch share a
drive, in addition to the source. `--score` adds about 62 GB and a long FP8-row reference build; its reference is not
automatically the Q8_0 instrument used in the canonical comparison.

**The imatrix pass on smaller GPUs.** Since the operator decision of 2026-11-29 the builder runs `llama-imatrix` on the own
Q8_0 with llama.cpp placing the layers (the fit default: the argv omits `--gpu-layers`); `--imatrix-placement legacy` keeps
the pre-2026-11-29 frozen argv `--ctx-size 512 --gpu-layers 999 ... --chunks 400` (100 passes of 4 chunks) — the argv every
artifact built before that date used. Everything on the GPU (the legacy argv) needs about 32.6 GiB
(Q8_0 31,109 MiB, KV 1,760, compute 555, plus llama.cpp's 1 GiB margin), more than any 32 GB card has free. The pass is
data collection, so the overflow only costs time: on the measured Windows card it is paged into shared GPU memory
(system RAM over PCIe) and the pass completed. `--check`/`--dry-run` print the placement, the overflow and the cost for
your card. The measured placements on the 32 GB card (30,991 MiB free, 16 chunks, three repeats, 2026-11-29):

| `llama-imatrix` placement | s/pass (range) | 100 passes | GPU memory dedicated / shared |
|---|---:|---:|---|
| legacy `--gpu-layers 999` (2.4 GiB overflow; the pre-2026-11-29 default) | 18.7 (18.7-18.9) | 31 min | 31,257 / 4,900 MiB |
| builder default fit (flag omitted) = `--gpu-layers 54` of 61 | 6.6 (6.6-6.6) | 11 min | 30,332 / 2,168 MiB |
| `--gpu-layers 40` | 9.6 (9.5-9.9) | 16 min | 23,030 / 2,168 MiB |
| `--gpu-layers 20` | 13.6 (13.6-13.7) | 23 min | 12,588 / 2,168 MiB |
| `--gpu-layers 0` (weights stream from RAM, GPU computes) | 18.1 (18.1-18.3) | 30 min | 2,618 / 120 MiB |
| `--device none` (CPU only; one pass, two runs) | 253.7 and 263.7 | about 7.1 h | 0 / 0 |

The "shared" column includes about 2.2 GiB of pinned host staging buffers that exist without any overflow. All runs
loaded the Q8_0 from a warm file cache with 0-2 process hard faults; a cold first load read the 32 GB from disk (78,297
hard faults, 32 s instead of 15 s). The process working set peaked at 33.2-35.9 GiB (the mapped Q8_0) and at least
4.6 GiB of the 64 GiB stayed available. Runs were serial under the GPU lease with no other heavy GPU process. The same
argv took 83.6 s/pass (120.4 min) in the Dark Craving build on the same card with 4.8 GiB of shared memory; that was not
reproduced and its cause was not established, so plan for 31-139 min. Estimates for 16 and 24 GB cards are
[INFERENCE]: they extrapolate the measured layer-placement curve (a 24 GB card with about 22.5 GiB free would keep about
37 layers resident, about 10 s/pass, 17 min; a 16 GB card with about 14.5 GiB free about 23 layers, about 13 s/pass,
22 min) **if llama.cpp places the layers**, whereas the legacy `--gpu-layers 999` argv overflows by 10.7-18.2 GiB
there, a cost that was not measured and is expected to be no lower than the 2.4 GiB case. A driver without a
shared-memory fallback can refuse the allocation instead [INFERENCE]. RAM matters on those cards: layers that are not
resident are streamed from the mapped Q8_0 on every pass, so its 32.6 GB should fit in free RAM.

**The placement changes the numbers.** One placement is bit-reproducible (two repeats of the legacy `--gpu-layers 999`
argv write byte-identical imatrix files; so do two `--gpu-layers 54` runs and llama.cpp's own fit: on the full Dark Craving
run the builder's fit imatrix and a standalone one have bit-equal tensors, and differ as files only in the
`imatrix.datasets` path metadata, which also decides the file hash of a legacy imatrix), but different placements write
different imatrix files: on the same 16 chunks every placement other than the legacy argv differs from it by 0.25 % mean
relative difference per element, at most 3.5 % relative L2 per tensor and a minimum tensor cosine of 0.9998 (elementwise
maxima up to 0.92 on near-zero channels); over all 400 chunks the fit imatrix differs from the legacy one by 0.088 % mean
relative importance, at most 0.77 % relative L2 per tensor and a minimum cosine of 0.999989. `fit` is therefore a
different recipe, not a speed setting: the operator made it the builder default on 2026-11-29 after the paired evidence
below; `--imatrix-placement legacy` (old name `default`) reproduces the pre-change argv and bytes, and a legacy work dir
and a fit work dir never resume each other.

**Measured effect of `--imatrix-placement fit` on the artifact (Dark Craving, one model, one fit imatrix against one default
imatrix; research-only for the feedback preset).** A full public `iq3-xxs-feedback --imatrix-placement fit` build (imatrix
pass 642 s against 1,888 s, all other inputs byte-identical) gave two artifacts of the same 13,019,175,940 bytes whose
projection payloads differ from the default build's in 337 of 340 objects (stock: 4-15 % of the 256-weight blocks inside
the differing objects; X5: about 95 %). Against the same own-Q8 references, KL (fit minus default, thread-cluster 95 %
intervals) moved for the stock IQ3_XXS by -0.7 % to +0.1 % and for X5 by -1.9 % to +2.6 % across RP-dev, fresh, 65k and the
36-thread confirmation (reused, previously scored for the default arms); seven of eight cluster intervals include 0. The
X5/stock KL ratio under the fit imatrix is 0.4605 [0.4362, 0.4867] on the confirmation (default 0.4595 [0.4381, 0.4822]);
serve-check 6/6 and a completed thinking-on answer for both fit artifacts. No equivalence or superiority is claimed;
other models and cards are unmeasured. Numbers and caveats: llama-local-tooling
`docs/plans/20261129-fit-imatrix-placement-qualification.md`.

After building, verify the file and the generated launcher separately (commands above). A storage receipt does not
establish runtime behavior or model quality; `serve-check` is an HTTP smoke, not a long-context/VRAM/quality
certificate. Check the real startup KV capacity and chunk, especially on smaller cards. Measured file sizes and matched
throughput are in the canonical comparison.


The launcher runs `infernix-serve` with the operator roleplay profile: `--max-context 131072` (alias `131k`),
`--kv-dtype fp8`, `--gemma4-qk fp8`, `--prefill-chunk auto`, one lane, `--spec mtp --draft-tokens 3 --spec-min-p 0.9` (adaptive) when the
file carries the assistant (`memory-16gb` takes the same adaptive pair), `--logits-dtype bf16`, a host-only prefix cache (`--device-snapshot-slots 0
--host-context-mib 8192`), `--any-model-name`, and `0.0.0.0:8001`. The server binary is
`apps/Release/infernix-serve.exe` (or a `build*/apps/Release` of the checkout) unless `--serve` names another.
Every setting has a flag; `--gemma4-qk bf16` omits the QK flag.
Compatible global-FP8 roleplay builder/profile/generated-launcher routes default to FP8 rings, including general
and `q5-long-context`; the `q5-quality` fidelity profile instead pins BF16 ring storage regardless of global KV
(operator, 2026-11-28 follow-up: measured KL cost; it costs plain Q5 capacity on class C, 98,688 BF16-ring versus
101,632-104,128 FP8-ring measured auto tokens, and no measured start reached 131k with either). A launcher generated for a mixed Q4/Q5
artifact (mixed-A) with `--profile` omitted keeps the ring following global KV (FP8), which the 24 GB class needs
(64,256 versus 51,264 tokens). Explicit
`--gemma4-sliding-kv` always wins; global `--kv-dtype bf16`
resolves an omitted ring to BF16 for the other profiles. `--gemma4-qk bf16` changes compute only, not ring storage.
Native Engine/CLI ring default stays BF16. FP8 storage requires global FP8 KV; no new key-only policy is implicit
beyond the documented `cm2-24gb` default (above), and the engine flag itself stays opt-in.
Current staged-ring BF16→FP8 savings at fixed capacity: ~587 MiB reservation /620 MiB process at chunk2048,
~563 /596 MiB at chunk512. Current paired BF16/FP8 speed is near parity, not the historical old-kernel penalty;
short RP, 32k, shipped-Q5 and mixed-A/Q5 65k fidelity costs remain ([measurements and limits](maintainer/gemma4-benchmarks.md#fp8-sliding-ring)).
Mixed-A's own ring gap on the retained R4 chunk-128 instruments is resolved at +7.8% EN47 / +5.0% RP-dev / +4.2% fresh72
(FP8 QK + INT8-g64; BF16 QK +6.5/+5.5/+6.3%; record in the tooling plan `20261130-gemma4-mixed-a-ring-gap`); its 65k rows
reproduce the paired study, and the shipped A16/auto-chunk/MTP route is unmeasured.
Use actual available VRAM; card-range planning uses 1.5–2.1 GiB desktop overhead, usually 1.5–1.7 GiB,
not a mandatory fixed deduction. Plans/derived budgets are not actual starts or physical smaller-card guarantees.
The adoption record
holds the measurements and real-start gates.
Planning/fallback commands preserve the selected ring, and `serve-check` records the effective selection.
`--gemma4-q5-prefill a16|fp8|int8-g32|int8-g64` defaults to `int8-g64` for Q5 profiles and `a16`
for others. Non-`a16` selections are forwarded to every serve command; `serve-check` records them.
`fp8` enables the existing wide Q5 row-E4M3 bake on the same A16Only artifact; narrow decode/MTP remains A16.

```text
python -m tools.convert.gemma4_build launcher --artifact <file.ninfer> --out <serve.cmd>
python -m tools.convert.gemma4_build serve-check --launcher <serve.cmd>
```

`serve-check` starts the server the launcher runs, checks `/v1/models` and chat requests with the launcher's
model id, another model name (200 with `--any-model-name`, 404 without), no model field (400) and an arbitrary
bearer key, stops the server and writes a JSON receipt with the launcher's effective profile.

### Opt-in 16 GB memory profile

`--profile memory-16gb` extends the same builder and launcher machinery; it is not a new converter.
For a build it selects `iq3-xxs` when `--preset` is omitted and refuses any other recipe or vision.
The normal profile and all four artifact tiers are unchanged.

```text
python -m tools.convert.gemma4_build --profile memory-16gb --model "<BF16-dir>" --assistant "<assistant-dir>" --llama-cpp "<llama-bin-dir>" --llama-cpp-source "<llama-source-dir>" --out-dir "<camp>/iq3-xxs" --yes
python -m tools.convert.gemma4_build launcher --profile memory-16gb --artifact "<IQ3_XXS.ninfer>" --serve "<absolute-infernix-serve-path>" --out "<camp>/serve-16gb.cmd"
```

Run the resulting `serve-16gb.cmd`. It plans with the MTP assistant first (`--plan`, no GPU work) and starts without it
when only that fits (`echo` notice on stderr; the artifact keeps the assistant). `launcher ... --no-mtp` always omits it, which
buys context: the explicit ladder fits 24,576 tokens without it against 20,480 (the highest tried) with it at 14,767 MiB usable and zero headroom. Thinking stays enabled.
The profile emits `--max-context auto --kv-capacity auto --gemma4-key-only-kv --kv-dtype fp8 --gemma4-qk fp8 --gemma4-sliding-kv fp8 --prefill-chunk 128`,
BF16 logits, one lane, a host-only 8192 MiB prefix cache, 64 MiB VRAM headroom (`--vram-headroom-mib`, any value from 0) and one
MTP draft when enabled. The default alias is `gemma4-16gb`; host/port retain `0.0.0.0:8001` (use `--host 127.0.0.1` for local-only).
No environment variable enables key-only KV, and this profile refuses `--no-gemma4-key-only-kv`: its qualified 16 GB layout stores global FP8 K alone.

The Engine, not the launcher generator, fits context at each launch from the actual free resident VRAM (NVML free less the WDDM
budget gap latched at the first reading) and its complete weights/KV/workspace/graphs plan, checks again after upload and after
startup, and reports the resolved limit in `/v1/models` and startup logs. It never assumes that every 16 GB desktop can hold 65k, and it adapts
to whatever other programs hold at launch (a desktop idling at 1.9-2.7 GiB, a video app already open). Rule: automatic context is page-aligned,
capped at 131072/native positions, the largest context whose reservation, plus 4 KiB per token and 160 MiB for what the plan does
not name, fits beside `--vram-headroom-mib` free; below **9216 tokens** (about 1k of prompt plus an 8192-token output cap) it refuses and
states the shortfall in MiB, never paging, shrinking an explicit `--context` or starting with less than the headroom after startup.
Auto requires `--kv-capacity auto` and a physical-free reading; Gemma refuses `--vram-past-budget`. When a refusal is short by a few
tens of MiB lower `--vram-headroom-mib` (0 gives the 1.9 GiB desktop 16,192 tokens instead of a refusal), close programs holding VRAM,
or use `--no-mtp`.

Historical **BF16-ring** measurements on an RTX 5090 with the ballast method of the [16 GB envelopes](maintainer/gemma4-benchmarks.md#16-gb-profile-qualification)
(not a physical 16 GB card; rates are the 5090's): headless 15,791 MiB usable resolves **58,752 tokens with MTP**; a 14,767 MiB desktop (1.5 GiB
reserved) **11,392-13,248 tokens with MTP** (115-121 tok/s) or, [INFERENCE] from the explicit ladder, about 20k without; a ~1.9 GiB-idle desktop (14,357 MiB) **13,184 tokens without
MTP**, 16,192 with `--vram-headroom-mib 0`; a 2.5 GiB-reserve desktop (13,743 MiB) is **refused**, 9,216 tokens being short by about 253 MiB with
no headroom (512 MiB at the default). Context is bytes-limited, so the same card reads differently with a video app open: read `/v1/models` after startup.
Other programs opening after launch did not slow or page decode in the one test (80-83 tok/s with up to 2.3 GiB more taken), because
Windows demotes idle allocations first; the headroom setting protects the next startup, not a later spike, and no profile guarantees
complete answers or the absence of loops.

**Opt-in: `--allow-shared-memory`.** Users who must run below the refusal line can generate the launcher with
`launcher --profile memory-16gb --allow-shared-memory` (or add the flag to `infernix-serve`): the CMD still tries resident starts first
(plan with MTP, plan without it) and only when neither fits starts without MTP with the flag, printing a `WARNING` and a server `SHARED GPU
MEMORY ALLOWED` line with the estimated bytes in shared memory. Every refusal of the profile names the option. Measured cost on the 2.5 GiB-reserve
desktop (13,743 MiB usable): none up to 24,576 tokens (72 tok/s), because the shortfall is 0.2-0.5 GiB; beyond about 0.8 GiB short decode
falls 58-75 % and prefill 57-68 % ([measurements](maintainer/gemma4-benchmarks.md#shared-gpu-memory---allow-shared-memory)). Default behavior
without the flag is unchanged: refusal, nothing paged.

Profile overrides permit chunks `128`, `256`, `512` (larger chunks trade context for prompt speed: 1,081 / 1,381 MiB of ring plus KV at
chunk 128 / 512), any non-negative headroom, and one MTP draft only. FP8 KV and BF16 logits are required. Key-only KV is
experimental and changes attention arithmetic; the FP8 sliding ring is this profile's default, with an explicit BF16 override.
Key-only's historical numerical and long-context speed costs remain in the [key-only measurements](maintainer/gemma4-benchmarks.md#key-only-global-kv-cache-experimental-off-by-default).

### Gemma 4 31B from a llama.cpp GGUF quant (IQ3_XS, IQ3_XXS, ...)

If a same-model IQ3_XS/IQ3_XXS GGUF already exists, skip collection/quantization and import it directly.
The original BF16 tree is still required; this is not a GGUF-only conversion:

```text
python -m tools.convert.gemma4_q4 convert --model "<BF16-dir>" --gguf-source "<same-model-IQ3.gguf>" --mtp-assistant "<assistant-dir>" --text-only --out "<camp>/model-iq3-mtp.ninfer"
python -m tools.convert.gemma4_q4 verify --artifact "<camp>/model-iq3-mtp.ninfer"
python -m tools.convert.gemma4_build launcher --artifact "<camp>/model-iq3-mtp.ninfer" --serve "<absolute-infernix-serve-path>" --out "<camp>/serve-model-iq3.cmd"
python -m tools.convert.gemma4_build serve-check --launcher "<camp>/serve-model-iq3.cmd"
```

For no MTP replace `--mtp-assistant "<assistant-dir>"` with `--no-mtp`. Every text-layer projection is
copied **as GGUF blocks, not dequantized and requantized**. The GGUF vocabulary is **not** imported:
the tied embedding/output vocabulary is encoded from HF BF16 into FP8-row storage (or native Q4 with `--vocab-weights`). Norms, scalars,
tokenizer/template and optional components likewise use their explicit HF sources. A published GGUF of a
different base or a pre-edit variant is not an equivalent source. Projection blocks are stored in
`ggml_rows_v1` in the GGUF's own format (IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_0, Q4_K, Q5_K or Q6_K) and run
by the GGUF block kernels. With the default `--weights q4_g32` the projections allow 8-bit activations (AllowA8), as
q4 trunks do: decode and MTP verification (up to 63 columns) take `ops::ggml_linear`'s 8-bit activation route, and
prefill (64 columns and more) widens the blocks once per call to E4M3 rows with a BF16 row multiplier
(`ops::ggml_widen_e4m3`) and runs the FP8 A8 GEMM. `--weights q4_g32_a16` keeps them on 16-bit activations
(A16Only): the exact A16 route at decode widths, and from 64 columns the blocks decoded into a dense BF16 matrix and
run as one cuBLAS GEMM. Existing artifacts keep their stored policies: loading an A16Only artifact does not
silently opt it into A8. There are no temporary GGUF activation environment switches.

For an explicit exact-A16 activation artifact, add `--weights q4_g32_a16` to the direct import command and
choose a fresh output path. The `q4_g32` part of this option name does **not** requantize imported IQ3
weights: `--gguf-source` decides their blocks; the option sets the activation permission. The builder presets
always choose AllowA8 and have no `--weights` flag. To use their retained GGUF on A16, build with
`--keep-work`, then import `work-<name>/model-IQ3_XS.gguf` or `model-IQ3_XXS.gguf` with that option.
This does not overwrite or silently change an existing artifact.

See the [canonical comparison](maintainer/gemma4-benchmarks.md#four-tier-comparison) for model-specific
quality costs and thinking-enabled rates. Smaller storage does not imply equal quality.
Global-layer query and key rows are reordered as whole rows; the global output projection keeps the
GGUF's column order and the text config records `global_output_order: "source"`, so the runtime reads the
attention output through a permutation of 64-element blocks. A 256-element block cannot be split, so this is the
only exact way to keep those tensors. `--gguf-source` excludes `--gptq-source`, scale searches, imatrix,
group sizes and `--native-groups`: the GGUF decides every projection's stored blocks. Code:
`tools/convert/gemma4_gguf.py`; native test `infernix_gemma4_gguf_projection_test`.

### Vocabulary and MTP-assistant storage

The tied vocabulary table (the token-embedding gather and the output head are one stored object of
262,144 x 5,376 rows) is FP8-row by default: 1,409,810,432 bytes. `--vocab-weights q4_g256|q4_g128|q4_g32`
stores that same object, from the BF16 source, in the real native `q4_g256_fp16` / `q4_g128_fp16` /
`q4_g32_fp16` format: 715,653,120 / 726,663,168 / 792,723,456 bytes, which is 694.2 / 683.1 / 617.1 MB smaller.
`--vocab-scale-search absmax` (default) takes each group's absolute maximum; `mse` runs the exact unweighted
squared-error search per group. The runtime gather multiplies the unscaled rows by the BF16 `sqrt(hidden)` as for
FP8, and the head runs on 16-bit activations. The option applies to every Q4/Q5 `--weights` value and to
`--gguf-source` imports (the GGUF's own vocabulary is never used) and is refused for `--weights fp8_row`. The
receipt's `vocabulary` record gives the stored format, scale search and bytes, and the recipe name carries
`q4_g256_vocab` (`q4_g256_mse_vocab`) in place of `fp8_vocab`. The format changes the target's logits and gathered
embeddings, so its quality effect has to be measured; `--dry-run` prints the byte arithmetic without writing.

The MTP assistant's storage has two independent choices, both on 16-bit activations. `--mtp-weights`
(layer projections query, output, gate, up, down): `fp8` (default), `bf16`, `q4` (q4_g32) or `q4_g256` (native). `--mtp-head`
(its own 262,144 x 1,024 vocabulary head): `fp8` (default, 268,959,744 bytes), `q4_g32` (150,994,944) or `q4_g256` (136,314,880).
Its two outer projections and norms stay BF16 (33,067,536 bytes). From the tensor shapes the assistant is 486,806,032 bytes
at the defaults, 287,871,504 with `--mtp-weights q4 --mtp-head q4_g32` and 263,098,896 with `--mtp-weights q4_g256
--mtp-head q4_g256`. Only the draft's proposals depend on these choices; the target's output does not.

## Write a conversion method

A method receives a `PrepareRequest` and returns `request.job(produce=...)`. Preparation validates
the target and determines auxiliary values. The `produce` function reads bounded source regions
and writes values or codes/scales through `TensorOutput`; the writer owns placement and file I/O.

This example adds explicit clipping before the existing grouped quantizer. It demonstrates the
method interface; the clipping threshold is a numerical choice made by the recipe author.

```python
import math
import torch
from tools.artifact.formats import QuantFormat, get_format
from tools.convert.quantization.groupwise import quantize_matrix


def clipped_grouped(request):
    if len(request.target.shape) != 2 or not isinstance(
        get_format(request.target.format), QuantFormat
    ):
        raise ValueError("clipped_grouped requires a grouped-integer matrix")
    limit = float(request.parameters["clip"])
    if not math.isfinite(limit) or limit <= 0 or request.rows_per_chunk <= 0:
        raise ValueError("clip and rows_per_chunk must be positive")
    n, k = request.target.shape

    def produce(output):
        for begin in range(0, n, request.rows_per_chunk):
            end = min(n, begin + request.rows_per_chunk)
            values = request.values(begin * k, end * k).reshape(end - begin, k)
            if not bool(torch.isfinite(values).all()):
                raise ValueError("source contains non-finite values")
            encoded = quantize_matrix(
                values.clamp(-limit, limit),
                request.target.format,
                device=request.device,
            )
            output.write_codes(begin, encoded.codes, encoded.scales)

    return request.job(produce=produce)


def configure(model, recipe, sources):
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method=clipped_grouped,
        parameters={"clip": 1.0},
    )
```

Use this as an override. `request.values` traverses the prepared logical inputs in parent order,
including explicit groups. `output.write_codes` performs the registered packing and validates
codes/scales; the method should not duplicate that byte-layout logic. Direct output uses
`output.write_values`. Keep source blocks and temporary device tensors bounded to the method's
working set. `--rows-per-chunk` defaults to 512; custom methods own how they use it.

## Resources, files and inspection

Text includes `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and
`generation_config.json`. Vision adds its image and video processor configs. Resources come from
`--model`; `--resource ROLE=PATH` replaces a selected resource:

```text
--resource chat_template.jinja=/path/to/chat_template.jinja
```

`--resource sampling.json=PATH` adds the optional text resource `sampling.json`: a checkpoint's
recommended sampling presets, which the runtime uses as its defaults in place of the
architecture's (process flags and request fields still override them). It holds a `thinking` and a
`non_thinking` preset, each with `temperature` [0,2], `top_k` [1,64] for Gemma4 or [1,20] for Qwen,
`top_p` [0,1], `min_p` [0,1], `presence_penalty` and `frequency_penalty` [-2,2], and optionally
`repetition_penalty` (omitted means `1`, disabled). Gemma4 accepts finite repetition values
in [0.01,100], independently of additive penalty bounds; other architectures accept only `1`.
An optional `source` string records provenance. The converter and runtime refuse missing required,
unknown, mistyped, nonfinite or out-of-range values. These preset ranges for temperature and
additive penalties are narrower than the runtime's explicit overrides.
[ornith-1.5-122b.json](../tools/convert/sampling/ornith-1.5-122b.json)
is Ornith-1.5-122B's model-card set and
[ornith-1.5-122b-uncensored.json](../tools/convert/sampling/ornith-1.5-122b-uncensored.json)
dealignai's Ornith-1.5-122B-UNCENSORED-NVFP4's.

Gemma4 Engine applies repetition once per distinct token from the entire rendered request prompt
plus committed generated history, with no sliding eviction: positive raw logits are divided by
`r`, nonpositive ones multiplied by `r`, before additive penalties, candidate filters and temperature.
Presence/frequency penalties remain generated-only. The registered repetition default is `1`,
and constrained outputs suppress preset repetition/presence/frequency penalties to `1/0/0`;
explicit `--repetition-penalty` CLI/serve flags or Chat `repetition_penalty` (`repeat_penalty` alias)
still apply. Conflicting Chat alias values are refused. MTP applies the penalty to the target
verified distribution. See [sampler ranges](serving.md#sampler-ranges).

The official conversion examples select these maintained templates:

| Model | Template | Defaults |
|---|---|---|
| Qwen3.6 Dense/MoE | [qwen3_6.jinja](../tools/chat_templates/qwen3_6.jinja) | thinking on; closed-turn reasoning omitted |
| Qwen3.8 27B and Flash-Next | [qwen3_8.jinja](../tools/chat_templates/qwen3_8.jinja) | thinking on; effort `xhigh`; closed-turn reasoning retained |

Use your own Jinja file to change the artifact's default template. A startup
[`--chat-template FILE`](cli.md#text-input) overrides the stored template.
`generation_config.json` is preserved; sampling presets come from `sampling.json` when supplied,
otherwise the architecture, with explicit application/request settings taking precedence.

The default maximum file size is 32,000,000,000 bytes, including framing. Smaller artifacts remain
one file. Larger artifacts use an entry such as `models/my_qwen.ninfer` plus
`my_qwen.ninfer.part-0001`, `my_qwen.ninfer.part-0002`, and so on in the same directory. Pass only the
entry path to Infernix and keep all its recorded parts together. `--max-file-bytes` changes the limit.

Conversion writes `models/my_qwen.ninfer.conversion.json` alongside the artifact, recording sources,
methods, formats, component configs, files and timing. Existing output files are not overwritten. The
report is staged under a name of its own before the artifact is published, and a file already beside the
artifact is never touched; a Qwen4 artifact's n-gram volume is written just before its model is
published, so a failed conversion leaves neither. `--ngram-out` must not name the model, its report or
the volume's own `.tmp` staging file.
The report is useful for reproducing a recipe; the Engine reads the artifact itself.

```bash
python3 -m tools.artifact.inspect models/my_qwen.ninfer --objects --bindings
python3 -m tools.artifact.inspect models/my_qwen.ninfer --json
```

Inspection reads directory facts without running inference.

```bash
python3 -m tools.artifact.rename models/my_qwen.ninfer my_qwen.infernix
```

Renaming moves a whole file set in place, for example a `.ninfer` artifact to `.infernix`: the parts
take the new entry's names and the entry's file table is rewritten inside its existing directory
space, so no payload moves. `--numbered` names the files as numbered shards instead,
`my_qwen-00001-of-00003.infernix` (the entry, the file to open) to `my_qwen-00003-of-00003.infernix`.
The conversion report follows, with only its `output` and `files` entries (the moved files' paths)
updated; its provenance is copied as it is. The report is read and staged before anything moves, so an
unreadable report refuses the rename and the set stays as it was. Other sidecars (an n-gram volume, a
saved expert state) are listed and keep their names.

Conversion rejects missing logical coverage, invalid source geometry, unsupported encodings and
invalid method output. Actual Op
support is checked by consumers during preparation, resource queries, warmup or execution. A
valid file may need additional Op support before its chosen combination can run. Exercise the
phases and optional components you intend to use through the normal [CLI](cli.md) or
[serving](serving.md) route.
