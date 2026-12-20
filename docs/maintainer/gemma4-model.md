# Gemma 4: native model, numerics and implementation comparison

Source review: 2026-11-30, infernix `gemma4` at
`da4f752ace3b15ce33f7ed6be8a996cb4711e561`
-- that pin fixes the pinned comparison section below; the resident 26B-A4B text/MTP, images and KV routes
described further down were added after it and were verified against the merged source at `af60fba67`.
This reference owns Gemma mathematics, representation and state contracts, not a second conversion workflow.
Use the [selection guide](../gemma4-selection-guide.md) for capabilities, profiles and a general-use start,
[weight conversion](../weight-conversion.md#gemma-4-31b-builder-presets-and-the-self-contained-workflow) for recipes,
and [benchmark evidence and handoff](gemma4-benchmarks.md) for measured results and next gates.
Source support is not quality qualification; the directional general-serving rows below are not a matched
Gemma Basalt/infernix benchmark.

## Architecture and coordinate layouts

The adapter covers both text scales: **dense 31B** and, since the resident 26B-A4B section below, **26B-A4B
MoE**, generation and causal scoring, one execution lane. At the 2026-11-30 review pin only the dense 31B
existed and the
[converter](../../tools/convert/gemma4.py) rejected MoE;
the 26B conversion is now `tools/convert/gemma4_26b.py` (its own streaming recipe, below). The
[config loader](../../src/models/gemma4/config.cpp) rejects host embeddings/streamed weights,
external draft models, proposal heads, YaRN and the lossless/reference route. Runtime vision is an opt-in
(`--vision`) of artifacts that retain the `vision` component: see "Images in the language model" below.

| 31B axis | Native contract |
|---|---|
| Blocks | 60: five sliding then one global, repeated ten times (50/10) |
| Widths | Hidden 5,376; dense GeGLU MLP 21,504; tied vocabulary 262,144 |
| Sliding | 32 Q / 16 KV heads, D256, causal window 1,024, full-width RoPE theta 10,000 |
| Global | 32 Q / 4 KV heads, D512, one source K/V projection (`attention_k_eq_v`); full causal history |
| Global RoPE | Source theta 1,000,000, proportional factor 0.25: 64 rotated pairs, 128 dimensions |
| Normalization | Learned headwise Q/K RMSNorm; unweighted V RMSNorm; epsilon 1e-6 |
| Attention/logits | Attention scale **1**, not 1/sqrt(D); final logit softcap 30 |

The [forward path](../../src/models/gemma4/execution/text_forward.cpp) pre-normalizes the residual,
projects Q/K/(V), normalizes heads, rotates Q/K at **absolute** positions, writes KV, attends and projects O.
It post-normalizes attention before adding the residual, applies pre-FFN norm, GeGLU, down projection,
post-FFN norm and residual, then the layer scalar. Residual/norm outputs and projection interfaces are BF16;
reductions use FP32. Fused residual/next-layer norm and GeGLU/ready-A8 down preserve these visible boundaries,
not a promise of one unfused evaluation order. Final norm/head/softcap complete the text path.

`prope_perm` maps source half-split pairs `(j, j+D/2)` to a contiguous Neox rotated prefix.
For D512/factor0.25 the prefix is source `[0:64] + [256:320]`, followed by unrotated coordinates.
Q/K projection rows and Q/K norm vectors are permuted; the matching O input-column order matters too.
In this layout `theta_eff = theta ** factor`, so native partial-Neox frequencies equal source proportional
frequencies. It is a coordinate transformation, not a context-extension setting.
The assistant's global queries must use the target's layout.

The generic adapter permutes O columns; encoded GPTQ/GGUF import paths may instead retain source-order
O columns and declare `global_output_order: source` or a prepared input permutation. Respect the loaded
metadata and [projection descriptor](../../src/models/gemma4/execution/projection.h), not the filename.
Neither an unpermuted Basalt matrix nor an arbitrary GGUF block can be reinterpreted as a native permuted one.
The converter uses BF16-rounded sqrt(hidden) for embedding scaling; weight recipes may share the resident
tied embedding/head object with a separate embedding multiplier. Do not assume an independently scaled
embedding and head are byte-identical merely because the HF source is tied.

### 26B-A4B initial CPU boundary (2026-12-01, historical)

> **Superseded 2026-12-02 by the resident route below.** This subsection records the boundary before the
> resident text path existed; its "not runnable"/"unwired" statements and the unresolved assistant position
> are no longer current, and the bring-up guard that kept the 26B cache BF16 K+V/QK was removed with the
> 2026-12-07 FP8/KV-lever decisions. The pinned assistant header facts remain valid.

26B is **not runnable** at the review pin. The converter retained its original MoE refusal verbatim until
`tools/convert/gemma4_26b.py` existed. As of 2026-12-02 the
test-only paths for the missing arithmetic exist: a CPU reference block, a host-tier expert route, a GPU
RowSplit A16 GeGLU expert operator, and a device-routed block with the router, five norms, dense GeGLU
branch, expert-id-order combine and final scalar, now using the registered production dense ops by default.
They are still unwired: `TextConfig`/`LayerWeights`/`text_forward` are dense, there is no 26B layer schema,
expert recipe, production binder call, Program, residency plan or launcher, and `config.cpp::text` refuses
`enable_moe_block: true`. Do not remove that refusal before those paths and a real end-to-end run exist. The
existing Qwen `moe_route` requires E+1 logits and emits a sigmoid shared gate; it is not Gemma routing.
`resident_moe_experts` is SwiGLU-only and lacks a host route. A geometry alias alone cannot fix either.

Small reads of the pinned Google 26B (`4d7ae498…`) **and** Dark Craving 26B v3 (`01437b66…`)
checkpoint headers and all five global BF16 key-norm payloads found constant, finite, nonzero vectors:
layers5/11/17/23/29 have values0.062255859375/0.06005859375/0.0634765625/0.0634765625/0.0615234375.
Each vector has512 elements and one distinct BF16 word. Both sources are **key-only candidates, unqualified**:
the scalar-norm prerequisite passes, not the full cross-KV derivation, loaded-artifact or execution contract.
Keep ordinary FP8 as the initial control; ValueOnly remains refused. The26B assistant header has48 tensors,
plain embedding/head `[262144,1024]`, pre/post projections `[1024,5632]`/`[2816,1024]`, and no centroid
tensors. `use_ordered_embeddings:false` governs the head, not the inert2048/32 centroid fields.
Its per-kind KV sources are `[28,28,28,29]`. The pinned HF candidate generator fixes the query position:
`inputs_embeds = cat([embedding(last_token), last_hidden_state], -1)`, `position_ids = [[input_ids.shape[1]-1]]`
(the last **seen** token, not the next one), and every draft step reuses that constant position while reading
the target's shared K/V cropped to the same length. Infernix's `gemma4_draft_step` uses the same last-fed
position and reads the target cache before the verify append, so the two agree on the absolute query position
and the final-normed carry boundary. The real 26B stage oracle (native target state fed to HF) is the
qualification; the source read alone is not a receipt.

The conditional real-arithmetic derivation is `u=Wk*x=Wv*x`, `v=u/rms(u)` (same unweighted norm/epsilon),
`K_p=RoPE_p(c*v)=c*RoPE_p(v)`, hence `v=unRoPE_p(K_p)/c`. This requires the same projection and norm,
one finite nonzero scalar over the complete head, matching head/coordinate permutation and absolute position.
It does **not** prove bit equality through separate BF16 casts or FP8 encode/decode; key-only stores K unchanged
but reconstructs V approximately. Assistant sources0/1/2→target28 are sliding ordinary-K/V; source3→target29
would have to use that target layer's scalar, permutation, head mapping, cache identity and visible key positions,
not the assistant layer index or query position for inverse RoPE. The resident Program now binds sources
0/1/2 to target 28's ordinary sliding K/V and source 3 to target 29. With the initial MTP route the 26B cache
is BF16 K+V/QK, so the stored V planes are read directly and the key-only inverse-RoPE derivation is not on
that path. Key-only + MTP remains unqualified; ordinary FP8 remains the control.

The native bank boundary is important: RowSplit Q4/Q5 **matrix formats are not offloaded expert execution**;
the registered `gemma4_expert_rs_k64_v1` identity below is reader-only.
The existing offloaded expert path accepts NVFP4 records or its GGML/block-FP8 banks at registered Qwen
geometries, not arbitrary RowSplit expert tensors. The initial CPU representation fixture chooses to retain
router projection/input scale and per-expert scale separately (scale in combine), preserving the BF16 source
objects; it does not add a loader or quantizer. `ExpertGeometry` accepts64-divisible dimensions, and exact
W4A16 wide limb tiles useK=64, but `A4Planes` still requires128-divisible I. I704 is not a universal supported
shape, nor does that assert block every exact route. An explicit Q4/Q5 bank/scale/record design and64-wide
versus padded execution qualification must precede enabling conversion. Keep logicalI704 distinct from
physicalK padding; do not silently turn experts intoI768.

**Gate axis (2026-12-01).** [`canonical_math.h`](../../src/ops/common/canonical_math.h) now has a
`GateFunction` (`kSwiglu`, `kGegluTanh`), `gelu_tanh_c`/`geglu_bf16` and `gate_mul_bf16<Gate>`. GeGLU is the
checkpoint's `gelu_pytorch_tanh`: `g * 0.5 * (1 + tanh(sqrt(2/pi)(g + 0.044715 g^3)))`, evaluated as the
mathematically identical `g * sigmoid(2a)` because `1 + tanh a` cancels for negative `a`; the operands are
promoted, the product is rounded to BF16 once, the same boundary as `swiglu_bf16`. `kSwiglu` is
`swiglu_bf16`'s bits, unchanged. `ExpertGeometry<H,I,Gate>` carries the gate as a compile-time type parameter
(default SwiGLU; `FlashNextExperts`/`Qwen3_5_122BExperts` unchanged), and the narrow/wide expert epilogues on
the CPU and CUDA take it through the geometry (`gate_mul_bf16<G::kGate>`) or a defaulted template parameter on
the Flash-Next-only kernels, so no inner loop branches at run time. The CPU W4A4 and W4A16 routes take the gate
as a defaulted template parameter (`expert_forward<Gate>`, `gate_up_units<Gate>`, `gate_up_units_a16<Gate>`,
`expert_forward_a16<Gate>`; `gate_mul_bf16_n<Gate>` keeps the AVX2 SwiGLU path and adds a scalar canonical GeGLU
path). **No bank may select GeGLU yet:** `gate_admitted` is true only for SwiGLU at a registered geometry, no
GeGLU geometry or artifact is registered, and `text_config`/`build_model` still raise the MoE refusal. The
CUDA GeGLU instantiations are contract-only: they have not been run, timed or qualified on a GPU. The exact
W4A16 limb layout is structurally K64-capable, but the A4-residual `%128` assertion is not relaxed and no new
K64 kernel was added; the K64-versus-K128 evidence in the addendum remains a prerequisite.

**Registered bank identity, reader only (2026-12-02).** The `gemma4_expert_rs_k64_v1` identity is now in both
storage registries: [`tools/artifact/layouts.py`](../../tools/artifact/layouts.py) (`gemma4_expert_bank_geometry`,
`encoded_size`) and the native `QuantLayout::Gemma4ExpertRsK64` (`parse_layout`, `weight_geometry`,
`expert_bank_layout` in [`src/core/weight_view.cpp`](../../src/core/weight_view.cpp)). It stores one 4 KiB-aligned
record per expert -- gate `[I,H]`, up `[I,H]` and down `[H,I]` as `row_split_k128_v1` payloads at group32/64 --
then zero bytes to the stride; `[128,2816,704]` gives the same record/stride/layer bytes as the converter.
Gate and up share a format role and admit `q4_g32`, `q4_g64`, `q4_g128`, `q4_g256` and `q5_g64`;
down is an independent role and admits only the fine `q4_g32`/`q4_g64`/`q5_g64` because its
logical K is I=704, which a coarse group does not divide. A direct or FP8 format and `H`/`I` not
multiples of 64 are refused. The 26B text loader (`src/models/gemma4/load.cpp`) admits the same
roles, and the artifact object's optional `down_format` names the down role (absent means uniform).
`Program::plan` sizes one dimension-based `BlockWorkspace`, so formats may differ per layer and per
role; per-expert mixing is not representable by the record. The converter's
`--expert-format-recipe` validates those rules before a build.
Router projection/scale and per-expert scale are separate direct BF16 tensors, never bank bytes.
[`src/artifact/gemma4_expert_bank.cpp`](../../src/artifact/gemma4_expert_bank.cpp) verifies a packed bank:
exact length, record/plane offsets, finite nonnegative FP16 scales, a zero scale hiding no nonzero code, zero
padding groups and a zero record tail. `infernix_artifact_gemma4_expert_interop_test` has the Python packer write
tiny `[E,128,64]` Q4-g32, Q4-g64 and Q5-g64 artifacts (down K64 pads to 128) and compares the native reader's
gate/up/down slices byte-for-byte with the packer's, including the Q5 high plane. **Nothing is loadable:** there is
no production binder/open path, recipe, CLI wiring or kernel, and 26B `text_config`/`build_model` still raise
`Gemma 4 MoE text is not in this adapter`. A test-only experiment-grade binder now opens the bank and its router
tensors behind that refusal (next paragraph). Admission
stays fail-closed: I=704 is representable only on the A16 K64 limb-plane path
(`expert_plane_shape_admitted(ExpertPlanePath::kA16K64, 2816, 704)`); the A4 residual plane path still requires
128-divisible H/I and refuses I=704 with `A4Planes<G>`'s whole-128 K-tile reason. No `ExpertShape{2816,704}` is
registered, so `registered_shape` and `gate_admitted` return false for both SwiGLU and GeGLU; the GeGLU refusal
lives in [`src/ops/offloaded_sparse_moe/cpu/w4a4_expert.h`](../../src/ops/offloaded_sparse_moe/cpu/w4a4_expert.h)'s
`gate_admitted`. Treat this as a storage/reader contract for later B3 work, never as a capability change.

**CPU reference execution, still unwired (2026-12-02).**
[`src/models/gemma4/reference/moe_reference.{h,cpp}`](../../src/models/gemma4/reference/moe_reference.h) is a
test-only reference for one 26B MoE block over the same registered bank. It is compiled only into
`infernix_gemma4_moe_reference_test`; no production library, binder, recipe, CLI, residency plan or kernel links
it, so this fixes a numeric contract, not model enablement. The expert contract is the canonical A16 activation
encoding (`a16_column_exponent`/`a16_value`), exact int64 sums per stored group (32/64), `fl32(P) * 2^(emax-147) *
scale` with the stored FP16 group scale exactly widened, an ascending binary32 group fold and one final BF16
rounding. The K64 contract, a split-integer path and a K128 tile path are bit-identical; physical padding groups,
plane padding and the record tail are never read. GeGLU goes through `geglu_bf16`; a non-finite activation column
yields canonical NaNs; a non-finite or negative logical scale fails closed. The router is its own named function
over the raw post-attention residual (unweighted RMSNorm BF16, BF16 `* scale`, BF16 `* H^-1/2`, 128 BF16
projection logits, FP32 softmax over all 128, stable top-8 with lower-ID ties, FP32 renormalize, then
`per_expert_scale[id]` with no final BF16 rounding; no shared expert, no E+1 row, no sigmoid gate). The block
composes the dense GeGLU branch (`I=2112`), `post_ffn_norm_1`, experts on `pre_ffn_norm_2(r)` (a different norm
from the dense branch), the ascending-expert-id BF16 combine, `post_ffn_norm_2`, the BF16 `h1+h2` add and the
BF16 `residual + final_norm` add before the BF16 `layer_scalar` multiply.

`infernix_gemma4_moe_reference_oracle_test` (NumPy FP64; skips without NumPy) writes a deterministic
`[128,2816,704]` q4_g64 bank and BF16 tensors, evaluates the block in float64 with the declared BF16 storage
boundaries, and requires exact router ids (including the zero-residual uniform top-8 and a negated-residual change
of experts), router logits/softmax/normalized weights/scale-combined weights within 1e-5, expert outputs
bit-identical at this fixture, and dense/norm/combine/block outputs within one BF16 ulp. SwiGLU differs from GeGLU
on 21,822 of 22,528 expert elements and matches its own FP64 arm. The native suite covers lower-ID ties at slots
7/8 and non-adjacent ties, NaN/Inf fail-closed routing, corrupt scales, padding mutation, wrong shapes and the
three internal accumulation paths. MSVC 19.44.35207 Release in `build-local-main`: the native test passed; the
NumPy interop was run with the tooling 3.13.10 venv. The nine CPU MoE suites, `gemma4_expert_bank_test` and
`artifact_reader_test` pass unmodified. **Still absent:** production loader/recipe/CLI wiring (the experiment-grade binder below is not called by any
production path), an `ExpertShape{2816,704}` registration, any `gate_admitted` change (it still refuses GeGLU), GPU
execution/qualification and real-checkpoint conversion. `text_config`/`build_model` still raise `Gemma 4 MoE text is not in this adapter`, so 26B stays
unloadable. GPU kernels must now meet this contract, including K64/K128 bit identity on the same represented
weights and the A16 group-fold order.

**Experiment-grade MoE open/binder, still unwired (2026-12-02).**
[`src/artifact/gemma4_moe_binding.{h,cpp}`](../../src/artifact/gemma4_moe_binding.h) is the native side a future
loader calls, and no production loader calls it. It reads one layer's expert bank plus
`router.proj.weight`/`router.scale`/`router.per_expert_scale` and the three feed-forward norms through the
registered `Reader`; checks the artifact's layout, format, shape, record/stride, matrix offsets, group size and byte
count against a caller contract mirroring `tools/convert/gemma4_experts.py`; verifies each object's SHA-256; runs
`verify_gemma4_expert_bank` (finite/nonnegative scales, zero padding groups, plane padding, record tail); and
returns the expert gate/up/down plane pointers (`codes`, Q5 `high`, FP16 `scales`) plus exact BF16 router/norm
words. Every refusal is an `ArtifactError` naming the object and field/rule, including a coarse down role,
a contract/artifact format or hash disagreement, truncation and `A4Planes<G>`'s whole-128 tile at I=704 (the A16
K64 limb path admits I=704 structurally; this is not a registry or `gate_admitted` change).
`src/models/gemma4/config.cpp` now refuses a text config with `enable_moe_block: true` with the converter's
message `Gemma 4 MoE text is not in this adapter` before `plan_load` constructs `Bindings`, so a real 26B artifact
cannot reach the binder. New suite `infernix_gemma4_moe_bind_test`: its `--interop` mode opens a Python-packed
tiny two-layer/four-expert artifact (`H=128`, `I=192`; q4_g64 and q5_g64; down K192 pads to 256 as three logical
g64 groups plus one padding group) with per-object SHA-256 and matches every gate/up/down payload and scale plane
and every router/norm object; the artifact stays in the campaign directory, never the repo. No recipe, CLI,
residency plan, expert kernel, `ExpertShape{2816,704}`, GeGLU admission or real-checkpoint load exists.

**Host-tier expert execution from a bound bank, still unwired (2026-12-02).**
[`src/models/gemma4/execution/host_expert.{h,cpp}`](../../src/models/gemma4/execution/host_expert.h) executes one
routed expert directly from a `Gemma4ExpertBinding` (the binder's gate/up/down `RowSplitMatrixPlan` and its
`codes` / Q5 `high` / FP16 `scales` pointers), so no separate kernel re-derives the bank layout. The binder now
exposes the one plane derivation (`gemma4_expert_planes`) used by both `Gemma4MoeLayerBinding::expert` and the
host route, and `Gemma4MatrixBinding` carries the registered `group_size`/`bits` so a bound matrix is
self-describing. The module is compiled into `infernix_model_runtime` (which a future host-expert tier links);
the loader library `infernix_model_loading` does not link it, and nothing calls it. It is **not** the existing
NVFP4 A16 route: `w4a16_expert.cpp` stores 16-element blocks with E4M3 scales and folds one int64 sum into
`a16_row_output` (`2^(emax-157) * multiplier`), which cannot represent this bank's FP16 per-logical-group
scales and ascending binary32 group fold. Adapting it would change the pinned arithmetic, so the RowSplit
route is dedicated. Only `ops/common/canonical_math.h` primitives are shared; the test-only
`moe_reference.cpp` was restored to its own implementation, so the equality test compares two independent
decoders rather than one function twice.

The numeric contract is the reference's: per logical group (G=32/64) an exact int64 sum of signed code × X,
`fl32(P) * 2^(emax-147) * scale` with the FP16 scale widened exactly, an ascending binary32 group fold and one
BF16 rounding; GeGLU is `canon::gate_mul_bf16<kGegluTanh>`. The host route walks K in 64-element tiles
(`A16Planes<G>::kA16KTile`: one g64 group or two g32 groups per tile), which is why H=2816 and I=704 are whole
tiles; a tile boundary introduces no rounding, so its bits equal the reference's group-by-group traversal.
Physical K padding, padding groups, plane alignment and the record tail are never read. A caller creates one
`Workspace` per bank geometry: `prepare` validates the full plan/pointer/count contract and sizes the activation,
middle and optional trace buffers, and every subsequent expert call reuses those buffers and allocates nothing.
The gate/up arrays exist only when the workspace was prepared with trace support; a returned trace is a
non-owning view into the workspace and is overwritten by the next call. Per call, the prepared plan is compared
field-by-field with the binding and the three plane pointers are re-checked, so a mutated plan or pointer is
refused without re-deriving the arithmetic. A malformed binding, a workspace prepared for another geometry, a
trace request without trace storage, a negative/non-finite logical scale or a wrong activation width throws
`std::invalid_argument`; a non-finite activation column does not throw and yields the canonical A16 NaNs.

`infernix_gemma4_host_expert_test` is the evidence (details and measured CPU time in the addendum §9.12): real
`[128,2816,704]` q4_g32/q4_g64/q5_g64 banks with nontrivial dense codes and diverse finite scales, the router's
deterministic top-8 plus experts 0/127 and extra activation shapes bit-identical to the reference; exhaustive
128-expert tiny coverage; padding mutation unchanged while `verify_gemma4_expert_bank` still refuses; a native
tiny artifact through `Reader`/`Gemma4MoeLayerBinding`; negative bindings and corrupt scales. The NumPy FP64
oracle is unchanged and passed. On the build host (AMD Ryzen 7 5800XT, MSVC 19.44 Release) the host route with
the reusable workspace ran one routed top-8 expert set at real geometry in 155.5 / 138.6 / 240.3 ms (q4_g32 /
q4_g64 / q5_g64, best of three, synthetic 441/417/515 MB banks, router excluded); the earlier per-call-allocation
version measured 142.8 / 122.8 / 236.8 ms on the same bounded fixture. Those are single-run fixture measurements
for a future host tier, not a serving, throughput, GPU or real-weight claim. **Still not provable from this**: real checkpoint
weights, model-level runs, quality, budget/placement, loader/recipe/CLI wiring or loadability (GPU execution is
a separate qualification below and still does not prove any of these). 26B remains unloadable:
`text_config`/`build_model` still raise `Gemma 4 MoE text is not in this adapter`, no `ExpertShape{2816,704}`
is registered, `gate_admitted` still refuses GeGLU, and the binder/host route remain uncalled by production.

**GPU RowSplit A16 GeGLU expert operator, still unwired (2026-12-02).**
[`src/ops/gemma4_moe/rowsplit_a16_expert.{h,cu}`](../../src/ops/gemma4_moe/rowsplit_a16_expert.h)
holds the device kernels (compiled into the non-RDC `infernix_gemma4_ops` archive);
[`src/models/gemma4/execution/gpu_expert.{h,cpp}`](../../src/models/gemma4/execution/gpu_expert.h) is the
runtime adapter and per-geometry device workspace (compiled into `infernix_model_runtime`). It executes one
routed expert directly from the bank's `row_split_k128_v1` planes and reproduces the contract above bit for
bit: canonical A16 encoding, an exact int64 sum of signed code times X per logical group, the stored FP16 scale
widened exactly, `fl32(P_g) * 2^(emax-147) * scale_g` in two exact power-of-two steps and one binary32 multiply,
the ascending binary32 group fold and one BF16 rounding, then `canon::gate_mul_bf16<kGegluTanh>`; GeGLU's
device transcendental path is canonical_math.h's, so it matches the CPU reference's bits. Physical K padding,
padding groups, plane alignment and the record tail are never read; a non-finite activation column yields the
canonical A16 NaNs. Both the K64 and K128 traversals are implemented on the same encoded planes and are
bit-identical; this is a traversal check, not a g64/g128 requantization.

**Reuse boundary.** The representation is read as stored: q4_rowsplit_storage's nibble pairing, the Q5 high
plane and one FP16 scale per logical group. The existing offloaded NVFP4 A16 route is not reused (its 16-element
units and E4M3 block scales cannot express the per-group FP16 rounding), and its wide GEMM is not reused either
(decoding codes to BF16 weights before an MMA changes the bits). Only `canonical_math.h` and the IMAD.WIDE
instruction (`mad.wide.s32`) are shared.

**Workspace and pipeline.** A caller creates one `Workspace` per bank geometry: `prepare()` validates the full
plan/geometry contract once and allocates the encoded activation, encoded middle and BF16 middle (gate/up only
when a trace is requested). Every call reuses those device buffers, so steady state allocates and copies
nothing. `moe_experts_forward()` takes a **host** `expert_ids` array, encodes the activation once, resolves each
id to bank-record pointers with host arithmetic, launches one expert kernel per slot sequentially on the
stream into a caller-owned `[count][hidden]` BF16 buffer, and combines
`m = bf16_rn(sum_slot fl32(w_slot * bf16(y_slot)))` in ascending slot order with one BF16 store. This is the
experiment-grade host-selected **diagnostic** combine, not the device-routed block's production HF boundary;
the block now rounds each term and each add in ascending expert-id order. The host route performs no
device->host copy or stream synchronization, but it is **host-ID-selected, not device-routed**: a GPU router
that leaves its ids on device needs a caller-side readback (and the synchronization that implies) or a future
device-ID dispatch kernel. The width axis is this selected-expert count sharing one encoded activation column;
it is not a token/column batch, and there is no fused batched-width kernel. The bank must
already have passed `verify_gemma4_expert_bank` (finite nonnegative scales, zero padding groups/tail), which is
where a negative/non-finite scale still fails closed; the kernels do not re-scan scales.

**Implemented, verified (synthetic banks, single GPU qualification run).**
`infernix_gemma4_gpu_expert_test` requires GPU bit identity (no tolerance) against both independent CPU
decoders, the untouched reference and the host route, and against a test-local raw-plan oracle for the
boundary fixtures. It passed: real `[128,2816,704]` q4_g32/q4_g64/q5_g64 banks for the router's top-8 plus
experts 0/127, ordinary/wide-range/tiny/cancellation/non-finite activations, with y/gate/up/middle identical
and k64 == k128; exhaustive 128-expert tiny `[128,128,192]` coverage for all three formats; selected-expert
counts 1/2/4/8/16/32 (sequential per-slot launches sharing one activation column, different ids and weights per
slot) and rotated slot placement with every expert and the combine bit-identical to the CPU oracles; K64
versus an explicitly zero-padded K128 traversal on the same encoded weights; logical terminal lanes 639/640/703 and ignored padding lanes 704..767; guard bytes around bank, activation, outputs and combine
buffers intact; and refusals for malformed plans, an out-of-range expert, a null bank and a wrong-geometry
workspace. Bounded GPU time for one host-selected selected-8 pipeline (router excluded, synthetic bank) was 0.435 /
0.219 / 0.288 ms for q4_g32/q4_g64/q5_g64 on the RTX 5090 host (best of three; single fixture, not a
throughput or serving claim). The whole GPU qualification took 10.0 s, under the 900 s test ceiling and the
30-minute packet ceiling. The unchanged NumPy FP64 oracle passed, and the 14-suite narrow CPU regression
(offloaded MoE CPU, artifact reader/bank, reference, binder, host expert) passed 14/14 in 49.6 s.

**Implemented but not used on real checkpoint weights.** The operator and pipeline are implemented and
verified only on synthetic fixture banks. Their behavior on Google/Dark Craving weight distributions is
untested use, not a missing implementation; no loader, recipe or Program calls them.

**Device-routed MoE block slice, production dense branch, real-weight qualified (2026-12-02).**
[`src/ops/gemma4_moe/moe_block.{h,cu}`](../../src/ops/gemma4_moe/moe_block.h) adds the device router, the
block norms, the dense BF16 GeGLU branch and the pinned HF BF16 expert-id-order combine;
[`rowsplit_a16_expert.{h,cu}`](../../src/ops/gemma4_moe/rowsplit_a16_expert.h) adds device-ID expert
dispatch with a real independent-column axis; and
[`src/models/gemma4/execution/gpu_moe_block.{h,cpp}`](../../src/models/gemma4/execution/gpu_moe_block.h) is
the callable block entry point with a prepared, guarded `BlockWorkspace`. The entry now has an explicit
`DenseRoute`: `kRegistered` (the default) runs the registered production BF16 Linear problems and the
registered GeGLU op; `kSerialDiagnostic` keeps the one-thread ascending-K dense kernel for the exact-boundary
reference tests and must be selected explicitly. This is still unwired: no loader, recipe, CLI, Program,
registry or admission calls it, and the synthetic and real-weight qualifications are test-only.

The router consumes the raw post-attention residual and reproduces the pinned HF tensor boundaries:
unweighted RMSNorm output BF16, `* scale` BF16, `* H^-1/2` BF16, [E] BF16 projection outputs, FP32 softmax
over all experts, stable top-8 with lower-ID ties, FP32 renormalize, then `per_expert_scale[id]` (no BF16
rounding of the final weight). It writes ids, weights and logits to device memory; the dispatch
kernels read those ids directly, form each expert's record pointers on device and guard the id range, so the
operator performs no device->host copy, no stream synchronization and no host per-selected-expert launch loop.
`columns` is the independent token/verify-column axis: every column has its own activation and route. The
block composes the dense GeGLU branch (`I=2112`) from its own pre-FFN norm, the experts from the different
`pre_ffn_norm_2`, `post_ffn_norm_1`/`_2`, the BF16 expert contribution added in ascending expert-id order,
the BF16 `h1+h2` add, the BF16 `residual + final_norm` add, and the BF16 checkpoint `layer_scalar` multiply.
A non-finite residual, projection result or per-expert scale sets a device error word and makes the column's
outputs canonical NaN instead of routing silently.

**Router data movement (2026-12-03).** The router stages the residual and `q` columns in shared memory,
checks the finiteness predicates block-wide, streams each expert row with aligned 16-byte loads and a
prefetch/unroll pipeline, and memoises `exp_c(l[e] − max)` once per expert. The contract folds keep their
stock element order and `canon` calls: the sum of squares, each projection and the softmax total are still
one ascending reduction, ids/weights/logits/error and every failure path's observer state are unchanged,
and `grid.x == columns` still launches one CTA per real column (no invented width, no cross-CTA expert
reduction). The dev harness `tests/models/gemma4/test_router_candidate_a.cpp` captures the real router
inputs, compares the old and candidate kernels byte-for-byte, and scores per-position model hashes; the
26B Candidate A campaign recorded 825/825 replay files byte-identical, all 511 model positions' logit and
log-probability bits identical, generated ids identical, frozen end-to-end decode 0.53–0.55× and the
router span 0.20–0.29× of the stock kernel over the paired matrix. This is a data-movement change only;
the pinned fidelity rows stand unchanged.

**Staged block RMSNorm and route-grouped resident expert prefill (2026-12-03).** The block's five
RMSNorm launches now copy the column into dynamic shared memory and run the **same** ascending
`fma_rn` sum of squares and the same `mul_rn`/BF16 epilogue over the staged values; if the staged
buffer would exceed the 48 KiB default shared limit the stock global-memory kernel is used. The
plain resident expert route additionally takes a route-grouped dispatch for wide calls
(`columns >= 64`; the workspace appends the offsets/pairs regions and keeps every existing region
offset). A one-CTA device pass counts the routed ids per expert, writes the exclusive offsets and a
pair list grouped by expert, and raises the column error for an id outside the bank exactly as the
stock gate/up CTA does. The grouped gate/up and down kernels tile 32 matrix rows per CTA: one warp
owns one routed pair and its lanes own the rows, so each output element's logical group is
accumulated by one lane with exact int64 partial sums (|code| ≤ 16 and |X| < 2^21 bound a 64-lane
group sum below 2^31, far inside int64), the expert's code bytes are decoded once per (row, group)
and reused for every pair of the bucket, and the activation group is staged in shared memory. The
stored FP16 group scale, the two exact power-of-two steps, the ascending binary32 group fold and the
single BF16 rounding are `group_contribution` and `project_row`'s contract per output element, so
grouped outputs are byte-identical to the stock dispatch. Padding groups are never read; a nonzero
column error or an out-of-bank id makes that column's expert outputs canonical NaN. Narrow calls
(decode and verification widths) keep the stock per-column dispatch, and the host-prefix, dynamic
frame and offload tiers are unchanged. The grouped kernels live in their own translation unit
(`ops/gemma4_moe/grouped_dispatch.cu`) so the stock expert TU's code is unchanged; the unit matrix
covers real 64/128/65-column routes, uneven/concentrated/repeated buckets, router-error,
out-of-bank and non-finite-column fixtures, and the production 64-column block path against the CPU
reference bit for bit, while `tests/models/gemma4/test_norm_candidate.cu` covers the staged norm at
hidden 2816 for BF16/FP32. No default, preset or quantization setting changes; the tooling
integration packet records the combined build against accepted A and the norm-only candidate.

**Staged block RMSNorm: overlapped fold (2026-12-08).** The staged block RMSNorm's sum of squares
is a dependent ascending `fma_rn` chain, so it cannot be split across threads or CTAs without
re-associating the sum and changing the rounding; this change moves latency instead. On a narrow
call (`gridDim.x <= 8`: decode, MTP draft and verify) warps 1..7 stage the column into shared
memory while warp 0's lane 0 folds the same values read from global memory with eight 16-byte words
in flight, and one `__syncthreads` where there were two releases an output phase that reads the
staged values plus `gain` and writes its result 16 bytes at a time. Wide calls (prefill, one CTA per
bucket column), the FP32 route and any column that is not 16-byte aligned on every pointer or whose
`hidden` is not a whole number of words keep the stock staged order: at width the stage is cheap and
the fold's own global read only adds traffic. Element order, every `fma_rn`, `mul_rn`, `div_rn`,
`__fsqrt_rn` and the BF16 rounding are the stock sequence in both branches, so this is a
data-movement change only. `tests/models/gemma4/test_norm_candidate.cu` reports 0 mismatches over
the ten BF16/FP32 fixtures at columns 1 and 128, `infernix_gemma4_gpu_expert_test` and
`infernix_gemma4_gpu_moe_block_test` pass, and the 129- and 33-token greedy ids are unchanged on q5
`f5-cu` (2k, 32k), q4 `f64-cu` and `f5-d` with MTP off and MTP d1 over two repeats per arm. Decode
TG rises 4.1-6.9 % (mean 5.8 %) on those cells and prefill is unchanged.

**Production dense reuse.** The dense branch has two routes over the same BF16 tensors and the same HF
boundaries. `kRegistered` calls `ops::linear` on the registered BF16 problems `[2112,2816]` (gate and up) and
`[2816,2112]` (down) and `ops::geglu(..., GegluVariant::kCanonical)`; the problems select the runtime-shape
production route (skinny GEMV to 8 columns, chain to 64, tiled SIMT GEMM above). `kSerialDiagnostic` keeps the
one-thread ascending-K dense kernel and the block-local canonical GeGLU; it is a diagnostic/oracle route, not
a production-performance route, and production never imposes serial bit identity on the registered kernels.
The registered GeGLU op's default `kTanh` evaluation is unchanged for every existing family; `kCanonical` is
the `canonical_math.h` `geglu_bf16` form the 26B dense branch and the routed experts use. The arithmetic a
resident path must meet is the FP32 summation theorem plus the BF16 output-storage boundary, not a threshold
fitted to the trace: for each output of length K, with `u=2^-24`, `gamma_K=K u/(1-K u)`,
`S=sum|w_k x_k|` and `ideal=sum w_k x_k` in FP64,
`|stored BF16 - ideal| <= gamma_K S + 2^-8 S (1+gamma_K) + 2^-134`. The first term is the reduction-order
bound, the second is the BF16 tensor boundary the block stores, and the last covers a subnormal store.
Conflating the BF16 output rounding with FP32 roundoff is exactly the error corrected below.

`infernix_gemma4_gpu_moe_block_test` is the synthetic qualification (tooling gate and hashes: addendum
§9.14/§9.15). It requires GPU bit identity with the untouched CPU reference for every block tensor (dense
output, h1, moe_out, h2, block out and each routed expert output), exact router ids, router logits/weights
within the declared one-BF16-ulp/1e-4 envelopes against an independent FP64 arm, direct operator fixtures
that distinguish the historical binary32 glue from the adopted BF16 h1+h2, pre-scalar and expert-id combine
roundings, and the device ids naming exactly the dispatched experts
(compared with the independent host route), K64 == K128, padding groups/tails never read, workspace guard
bytes intact, and fail-closed corrupt inputs. Real `[128,2816,704]` q4_g32/q4_g64/q5_g64, tiny
`[128,128,192]` with a full FP64 block within one BF16 ulp, independent columns 1/2/4/8/16/17/32 with distinct
activations and routes, exact lower-ID ties, a near-tie case where FP64 reorders at a 5.33e-14 decision gap
(classified as route instability, not kernel error), and the per-format dispatch/padding/guards checks passed
in a 13.0 s bounded run. These are synthetic fixture measurements for the declared native boundary, not a
throughput, serving, real-weight GPU, checkpoint-bit-identity or quality claim.

**Real-weight GPU block qualification, production dense route (2026-12-02).** `tests/models/gemma4/`
`test_gpu_moe_real_block.cpp` (target `infernix_gemma4_gpu_moe_real_block_test`, run only with
`INFERNIX_GEMMA4_26B_TRACE` set; skips otherwise) runs the retained layer-0 evidence directory from the CPU
trace: the real 416,808,960-byte q4_g64 bank (16 nonzero records, native verifier receipt 3,255,296 /
3,256,320 bytes record/stride, 360,448 zero padding groups), the real BF16 dense matrices, router tensors,
five norms and the two frozen residual columns. It runs the production block with `DenseRoute::kRegistered`
on two independent columns, then the explicit serial diagnostic arm. Results (final bounded run, 2.791 s
test time: 0.533 s CPU reference, 1.057 s production GPU, 0.098 s bank verification):

| Check | Result |
|---|---|
| Coverage | exactly the 16 retained nonzero records; both columns' ids equal the retained routes and all name nonzero records; unused expert 1 record all zero; every selected expert output nonzero |
| Router | ids exact; q/logits/weights **bit-identical** to the untouched CPU reference on both real columns |
| Experts | 16/16 routed real experts **bit-identical** to the CPU reference on the same represented bank |
| GeGLU/norms/combine/mix/final scale | **bit-identical** to a host recomputation from the GPU's own inputs |
| Dense theorem bound | zero violations for both arms; worst observed error/bound 0.146/0.130/0.307/0.136/0.156/0.381 for production gate/up/down cases 0-1 (identical maxima on the CPU arm) |
| Serial diagnostic arm | full block (dense included) **bit-identical** to the CPU reference on these real weights |
| First divergence, production vs CPU | case 0 `dense_out` index 489: one BF16 ulp (`0xBD78`/`0xBD77`); gate/up/middle and case 1 are bit-identical; `h1` inherits that one ulp, downstream `moe/h2/final_norm/out` are bit-identical |
| HF diagnostic (not a gate) | production dense stage rel L2 4.11e-4/5.57e-4/3.57e-4 (gate/up/middle), dense 1.03e-3, experts 1.2e-3..3.7e-3, out 2.14e-3 for case 0 (case 1 5.03e-4/5.17e-4/2.88e-4, 8.39e-4, 1.7e-3..3.7e-3, 2.48e-3), matching the retained source-BF16 arm's distance; this is representation/reduction provenance, not kernel identity |

The BF16 output-storage term was initially omitted from the gate draft; a debug run then reported 199 rows
above the (wrong) bound with a maximum ratio of 3.52, which located the omission. The corrected theorem was
fixed before the qualifying run; the failed debug run is retained in the tooling record. These are two real
columns and one real layer on synthetic-free weights, not a full-layer or full-model run, not a throughput
claim, and not a quality claim. `[INFERENCE]` A third real residual column was not required: the gate is a
theorem on the represented values, not a threshold calibrated on the two columns; the HF comparison is
diagnostic only. GPU execution on Dark Craving weights, a resident layer and text generation remain
unqualified.

**Pinned HF semantics, adopted 2026-12-02, and the real-checkpoint CPU trace.** The canonical 26B production
semantics are the pinned transformers implementation's BF16 tensor boundaries, not ninfer-all's historical
FP32 glue. Audit source: Google checkpoint revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, shards
`1127684971bbca…` (49,907,246,508 bytes) and `aab47033e1e8…` (1,704,763,408 bytes); transformers 5.15.1,
`modeling_gemma4.py` SHA-256 `4f874549f79deda4bb9ce7fb7d7b8e7349122be1711f733f7a4157e46ed10cc3`.

- **Norm gain convention.** `Gemma4RMSNorm` applies `weight` directly, not `1 + weight`
  (`modeling_gemma4.py:197-216`, `normed_output * self.weight.float()`); the converter copies `*.weight`
  unchanged and the native 31B path calls `ops::rmsnorm(..., unit_offset=false)`. The router `scale` and
  `per_expert_scale` are direct parameters (`modeling_gemma4.py:1319-1370`), with no `1 +`. The 26B gain is
  the raw checkpoint BF16 weight.
- **Router precision.** `Gemma4TextRouter` stores the no-scale norm output, each of the two scale multiplies
  and the `proj` linear output as BF16 tensors, computes softmax in FP32, and multiplies the renormalized
  top-k weight by the BF16 `per_expert_scale` (FP32 result). The native router now stores BF16 q and BF16
  logits and keeps the final weight FP32; it no longer keeps the normalized value or logits in FP32.
- **Expert combine boundary.** `Gemma4TextExperts` visits `expert_hit` in ascending expert id and
  `index_add_`s each contribution into a BF16 accumulator: `term = BF16(w * BF16(y))`, then one BF16
  rounding per add, in expert-id order. The native combine previously used an ascending-router-slot binary32
  `fma` with one BF16 store; that historical arm is superseded, remains only as a test fixture, and is not a
  default or alias.
- **Post-FFN boundary.** HF adds `h1 + h2` as a BF16 tensor before the final norm, then rounds
  `residual + final_norm` to BF16 before multiplying by the BF16 `layer_scalar`
  (`modeling_gemma4.py:1388-1450`). The native arm now performs both pre-consumer BF16 roundings.
- **Dense and expert gates.** The dense branch is the checkpoint's BF16 `gelu_pytorch_tanh` GeGLU with BF16
  storage of gate/up/middle/down; the routed expert gate is the same canonical GeGLU. The historical
  binary32 sum-of-groups glue is not the production contract.

**Real weights, bounded CPU block trace (2026-12-02).** `tests/models/gemma4/gemma4_26b_hf_block_trace.py`
reads only layer 0 and the routed experts selected by two frozen embedding-derived residual columns (tokens
2028 and 1000). It never constructs a model or loads a whole shard; `safe_open` slices the selected expert
rows. It packs a real `q4_g64_fp16` bank with only the 16 selected experts nonzero (416,808,960 bytes,
SHA-256 recorded in the receipt), verifies it natively, and runs three independent HF arms: source BF16
experts, represented BF16 experts, and the exact FP32 dequantized represented weights with the same BF16
storage boundaries. The native CPU reference is compared against the FP32-represented arm; source-vs-
represented distance is the weight-quantization gap, not a kernel error.

Observed on the RTX-5090 host CPU (2 cases, 8 routed experts each, 67.9 s including a full re-hash of both
immutable shards):

| Stage | Result |
|---|---|
| Router q / logits | case 0 bit-identical; case 1 q 9/2816 and logits 26/128 one-ulp flips, rel L2 3.8e-4 / 1.5e-3 |
| Router ids | exact in both cases; p7-p9 gap 1.16e-3 / 6.97e-4, no near-tie ambiguity |
| p / normalized / weights | p rel L2 <= 3.9e-4; normalized and weights <= 8e-8 |
| Dense gate/up/middle/down/h1 | rel L2 <= 1.03e-3; first divergences are one-ulp projection flips |
| Expert output vs FP32-represented | rel L2 1.2e-3..3.7e-3, one BF16 ulp in a projection amplified by GeGLU and the 704-wide down sum |
| Source-vs-represented expert | rel L2 0.116..0.221 (q4_g64 quantization gap) |
| moe / h2 / mixed / final_norm / out | rel L2 1.9e-3..5.0e-3 |
| Guards/identity | bank verified, shard pins re-hashed, no model/checkpoint copy |

This table is **exploratory error characterization, not a passed preregistered numeric gate.** The gate
fixed before that trace bounded native-vs-FP32-represented expert rel L2 at **2^-13 (1.2207e-4)**; it
**failed** on the observed **1.2e-3..3.7e-3**. The recorded **2^-7 (7.8125e-3)** and the 10% RMS-outlier
allowance (`norm_max: 0.1`) were chosen **after** observing these two columns. They are post-hoc and are not
independent validation: the same two frozen columns calibrated the number and reported it. They are also not
a claim that the quantized A16 kernel must equal unquantized HF bit for bit. A single BF16 code flip near zero
is not "2^-7 relative"; a tensor relative-L2 norm ratio and an elementwise ulp bound are different quantities
and must not be equated. The provenance is also narrower than "HF block": only `Gemma4RMSNorm.forward`,
`Gemma4TextMLP.forward` and `Gemma4TextRouter.forward` executed; `Gemma4TextExperts` and
`Gemma4TextDecoderLayer` did not, and the selected-expert loop and block glue are a handwritten
source-aligned reimplementation. The correct label is **composite source-aligned trace**. Its three arms stay
distinct: `repr_fp32` (exact FP32 dequantized represented weights), `repr_bf16` (those weights rounded to
BF16) and `source` (the checkpoint's original BF16 experts); native-vs-`repr_fp32` is reduction order on the
same represented values, `source`-vs-represented is the q4_g64 quantization gap. The trace also demonstrates
the historical FP32 glue would differ at the fixtures in
`tests/models/gemma4/test_moe_reference.cpp::boundary_contract` and the direct GPU operator fixtures. The
independent NumPy FP64 oracle was updated to the same BF16 boundaries and still passes. The real GPU gate
above uses neither 2^-7 nor a fitted threshold.

**Overflow policy.** Finite BF16 inputs can still overflow the binary32 RMS sum of squares, a router
`q` product or the routed combine's weighted sum. All three now fail closed: the router/combine set a device
error word and write canonical NaN (never a silently uniform or infinite route), and the CPU reference throws
`std::invalid_argument`. This is a policy boundary of the native arm, tested with a finite wide-exponent
residual and a finite-maximal BF16 combine fixture.

**Not implemented.** A `Program`/residency path, loader/recipe/CLI wiring, `ExpertShape{2816,704}`,
`gate_admitted` GeGLU admission, real-checkpoint conversion, Dark Craving qualification and the resident 26B
text path. The GPU block has now run on the real Google layer-0 weights (two frozen columns) through the
production dense route; that is a bounded layer-0 qualification, not a resident layer or a text run. 26B
stays unloadable: `config.cpp::text` still refuses `enable_moe_block: true`, no expert shape is registered,
GeGLU is still refused by the offloaded-expert gate, and nothing in production calls the binder, host route,
GPU expert operator or this block.

**Prerequisites for the minimal resident text path (mapped 2026-12-02, not implemented).**

* `src/models/gemma4/config.cpp::text` refuses `enable_moe_block: true` before `plan_load`; `TextConfig` in
  `config.h` has no expert fields. The official 26B text config is 30 layers (25 sliding, 5 full), hidden
  2816, dense intermediate 2112, moe intermediate 704, 128 experts, top-8, 16 Q heads with 8 sliding KV
  heads D256, and 2 global KV heads D512 with K==V (GQA 2 sliding, 8 global). Header crosscheck:
  layer 0 (sliding) `q_proj` [4096,2816] = 16x256, `k_proj`/`v_proj` [2048,2816] = 8x256, norms 256;
  layer 5 (global) `q_proj` [8192,2816] = 16x512, `k_proj` [1024,2816] = 2x512, no `v_proj`, norms 512.
  Tied 262,144 vocabulary, GeGLU, vocab softcap 30 and the same proportional RoPE as 31B. (The 31B table
  above remains 32 Q / 4 global KV; these are different models.)
* `src/models/gemma4/weights.h::LayerWeights` is dense: `gate/up/down` plus four norms and a scalar, with
  gate/up fused into one stored parent. A 26B **layer has seven RMSNorms**: the attention side's
  `input_layernorm` and `post_attention_layernorm` (already bound by the dense schema) plus the block's five
  (`pre_feedforward_layernorm`, `post_feedforward_layernorm_1`, `pre_feedforward_layernorm_2`,
  `post_feedforward_layernorm_2`, `post_feedforward_layernorm`); the block owns the last five. A 26B layer
  also needs separate dense gate/up/down, router `proj/scale/per_expert_scale`, a bank `WeightId` with its
  `Gemma4ExpertBankGeometry`, and the layer scalar. `src/models/gemma4/load.cpp::LayerBinder` binds the dense
  schema and fuses gate/up; the MoE schema and the production call site for `Gemma4MoeLayerBinding` do not
  exist.
* `src/models/gemma4/execution/parameters.{h,cpp}` prepares dense `Weight`s and `Gemma4LayerWeights` per
  layer. It needs per-layer `BlockWeights` and a resident bank (`DeviceBuffer`; 416,808,960 B/layer, about
  12.5 GB for 30 layers), plus a `BlockWorkspace` per layer/column schedule. Total resident text estimate
  `[INFERENCE]`: about 15.5 GB of BF16/banked weights plus KV on the 32 GB card. The tied BF16
  embedding/head is 262,144 x 2,816 x 2 B = 1,476,395,008 B (1.48 GB decimal, 1.375 GiB); keeping it BF16
  is the right default and needs no extra quantization for the first text slice.
* `src/models/gemma4/execution/text_forward.cpp::layer_body` computes the dense `gate_up` GeGLU and down
  proj after `gemma4_residual_norm`. A 26B branch must call `gpu::moe_block_forward` with the prepared weights
  and workspace; the block owns its own five norms, so the branch must feed it the raw post-attention
  residual and not pre-apply `pre_feedforward_norm`. Attention/QKV/cache code is reusable unchanged.
* `src/models/gemma4/program/program.cpp` needs the 26B residency plan and shape capture for the resident
  path. A layer-0 smoke does not need the full Program, but the minimal text run does.
* `tools/convert/gemma4.py::text_config` raises `Gemma 4 MoE text is not in this adapter`; it must emit
  `enable_moe_block`, `num_experts`, `moe_intermediate_size` and `top_k_experts` and add a 26B layer schema to
  `_Builder`. `tools/convert/gemma4_experts.py` already has `expert_bank_contract`, `pack_expert_bank` and
  `verify_expert_bank`; the converter needs an expert-bank logical source for the fused
  `experts.gate_up_proj` `[E,2I,H]` plus `experts.down_proj` `[E,H,I]` (the trace script already exercises
  this packing) and a recipe method writing the `q4_g64_fp16` tensor object in layout
  `gemma4_expert_rs_k64_v1`. Router tensors and norms stay direct BF16 parameters.
* `ExpertShape{2816,704}` and GeGLU in `gate_admitted` are prerequisites for the *registered offloaded-expert*
  compute routes. The device block's own `rowsplit_a16_expert` path does not consult `gate_admitted`; the
  minimal resident path can use the block directly. Advertising the general offloaded route remains separate,
  and no registration should be added just to advertise an unsupported offload.

**One end-to-end next slice (bounded, real Google text).** Convert the pinned Google 26B checkpoint once into
a v3 artifact containing text config (with the MoE fields above), the tied BF16 embedding/head and final
norm, and all 30 layers: five norms, dense matrices, router `proj/scale/per_expert_scale`, layer scalar and a
complete q4_g64 bank per layer (128 experts; the layer-0 trace bank is the packing precedent); keep the
converter's determinism/verification. Then wire the production `plan_load` to the MoE layer schema and bank
binder, prepare the resident `Parameters`, and make `text_forward` call `gpu::moe_block_forward`. Acceptance
is a real greedy continuation of a short fixed prompt through the full 30-layer text path, with (a) at
**actual attention-produced residuals**, a teacher-forced comparison of layer 0 and then the full stack
against an independent HF/reference forward on the same represented weights: router/experts/norms/combine
bit-identical where the contract is exact, dense within the analytical bound above; (b) the retained
`case0/case1` fixtures used only for the block (they are embedding-derived FFN inputs, not whole-layer
residuals); and (c) the config refusal removed only in that same change behind a capability admission that is
off by default. Token determinism or cache-off/cache-on equality is a secondary scheduler check, never the
numerical acceptance: the GPU cache arithmetic may legitimately differ from a host reference. The new dense
problems and the canonical GeGLU variant are already covered on fresh deterministic seeded data by the
existing BF16 Linear oracle sweeps and the GeGLU op test, independent of the trace; no new held-out residual
column is a statistical validation of the theorem. No 26B conversion, loader, Program, admission or
generation exists yet, so `config.cpp::text` keeps refusing `enable_moe_block: true` today.

The tooling initial-gates receipt owns the B0 payload/header hashes, revised E0–E7 status,
bounded B1 scalar FP64/FP32 folding experiment, subsequent file ownership and Qwen nonregression gates.
Its synthetic oracle does not execute production CUDA. Converter behavior tests cover fail-closed MoE,
existing dense mapping, plain assistant wiring and ordered-head refusal; no C++/GPU support is inferred.


## Persistent tensors, Uses and compute are separate

The v3 [container](artifact-container.md) stores objects, logical parameter bindings, resources and per-input
**Uses**. [Numeric formats](tensor-formats.md) define represented values; [layouts](storage-layouts.md)
define planes, padding and addressing. The [Gemma binder](../../src/models/gemma4/load.cpp), not the global
format registry, defines which combinations this family actually consumes.

| Gemma stored tensor | Encoding/scales and binding | Compute consequence |
|---|---|---|
| BF16 matrix | Direct words; complete logical matrix/row binding | A16 path; BF16 is not IEEE FP16 |
| Native Q4 g32/g128/g256 | Signed codes [-8,7], binary16 multiplier per K group; `row_split_k128_v1` low-nibble code plane then aligned scale plane, padded K | Uses select A16Only or AllowA8; standard Q4 builders permit wide W4A8. Scale `fp16` does not mean FP16 activations |
| Native Q5 g64 | Signed [-16,15], binary16 multiplier per64; RowSplit low4 plane, separate high-bit plane, aligned scales | **Trunk projections only**; A16Only/AllowA8 accepted. Head/assistant do not gain Q5 support from this route |
| Row FP8 | E4M3FN code per weight, **one BF16 multiplier per logical row**, `row_scale_v1` | Vocabulary/head and assistant projections supported; head/assistant Uses must be A16Only; no automatic A8 head |
| Imported GGUF trunk | Verbatim `ggml_rows_v1` Q2_0/Q4_K/Q5_K/Q6_K/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL blocks, each with its own ggml scale/code contract | AllowA8 permits **narrow as well as wide** approximate arithmetic; A16Only is a distinct route |
| Norms / layer scalar | BF16 direct norm vectors on device; finite FP32 scalar on host (converted from source if necessary) | No low-bit norm inference from the trunk format |
| NVFP4 / other shared formats | Registered elsewhere in infernix, **not accepted by this Gemma matrix binder** | No supported Gemma NVFP4 recipe/runtime cutover; shared kernels are not family support |

Q/K/(V) and gate/up native groups bind consecutive whole-row ranges of one parent. Layouts that require a
complete parent must fill it. GGUF segments can span multiple parents but cannot mix native and ggml
formats within one fused projection. The tied vocabulary may bind one object for embedding and head;
sharing is checked from object/range identity, not inferred from matching values.

The [dispatcher](../../src/models/gemma4/execution/projection.cpp) and its workspace query agree:

- Native Q5 at **64+ columns**: explicit INT8-g32/g64 uses stored Q5 codes with groupwise INT8 activations;
  otherwise AllowA8/`--gemma4-q5-prefill fp8` uses a **transient row-FP8 weight bake** and FP8 activations.
  Narrow decode/verification remains native Q5 A16. `a16` means preserve stored policy, not override an
  existing AllowA8 Use. The builder's `q5-g64` artifact is A16Only.
- A Q5 bake first decodes FP32 `q*d`, takes the row maximum and a BF16 upward-rounded scale, then encodes
  E4M3FN with ties-to-even/saturation. It is not Q4's scale-order bound or BF16-rounded weight maximum.
  Full rounding details stay in [the Q5 conversion reference](../weight-conversion.md#native-gptq5-group64-explicit-a16a8-permissions).
- GGUF at 64+ columns: AllowA8 bakes E4M3 rows plus BF16 row multipliers for FP8 GEMM; A16Only widens to BF16,
  cuBLAS FP32 sums, then BF16 output. Below64 it uses the corresponding ggml A8 or A16 route.
- Row-FP8 A16Only uses the cuBLAS widening route from512 columns; smaller calls use native Linear.
  These are call-local arena workspaces, not persistent duplicate weights or artifact rewrites.
- `--gemma4-q5-prefill` affects native Q5 **trunk** only, not Q4, GGUF, vocabulary or assistant.
  `--logits-dtype bf16` retains rounded head logits; an unrounded FP32-head route is not implemented.

Changing a recipe changes stored codes/calibration; changing a Use changes allowed execution;
changing a runtime override changes the selected route. None proves fidelity of the other two.

## Attention, KV and rings

[Cache layouts](../../src/models/gemma4/program/kv_layout.h) accept **BF16 or scaled FP8 only** for Gemma.
INT8, BF16p, NVFP4, K8V4, VQ2 and K4V2 support in other families does not apply here.
A 64-token page bundle stores K then V; each side is BF16 words, or E4M3 codes plus one **FP16 scale per256
columns** (two scales per D512 head row, one per D256). This runtime codec is not the row-FP8 weight format.
K is head-normalized and already rotated; V is unweighted normalized, unrotated.
[QKV preparation](../../src/ops/launcher/gemma4_qkv_prep.cu) rounds norm/rotation to BF16 before FP8 storage.

Three independent choices must be reported: global KV storage, sliding-ring storage, and global QK compute.
Native defaults are BF16 storage/QK; the builder's compatible FP8 profiles explicitly select different settings.
FP8 sliding storage still expands to BF16 attention arithmetic. `--gemma4-qk fp8` needs global FP8 KV and
changes **global prompt QK at64+ query tokens**, not sliding QK, PV storage, or narrow decode.

[Dispatch](../../src/ops/launcher/gemma4_attention.cu) uses tensor cores from64 queries; below64,
D512 GQA<=8 uses shared-KV-head decode and D256 uses SIMT. Current D512 prompt attention contracts separate
256-wide QK halves across paired warps, optionally uses FP8 QK, and uses hi+lo BF16 probability terms for PV.
D256 stages compact FP8 rows/scales and expands them in place to BF16. D512 narrow attention stages each key
tile once per KV-head CTA for up to8 Q heads with FP32 score/value accumulation and context split-K.
These are current kernels, not the older spill-heavy FP8-ring or duplicate-QK implementations.
See [D512 prompt](../../src/ops/launcher/gemma4_attention_mma_d512.cu),
[D256 prompt](../../src/ops/launcher/gemma4_attention_mma.cu) and
[D512 decode](../../src/ops/launcher/gemma4_attention_decode_d512.cu).

**26B D512 value shadow (automatic, no user flag).** The 26B global geometry (16 Q / 2 global KV heads,
D512, FP8 K and stored FP8 V with `--gemma4-qk fp8`) admits one capacity-sized BF16 V plane over the
global cache's physical pages: `[512,64,2,pages]`, **128 KiB per page** (4,096 pages = 512 MiB at
262,144 tokens; 66 / 130 / 258 MiB at the other qualified 32k / 64k / 131k page counts). For every
wide prefill call (64+ query rows, window 0) [gemma4_attention](../../src/ops/wrapper/gemma4_attention.cpp)
first reduces the call's highest active position on the device and fills each mapped key at or below it
with exactly `gemma4_fp8_expand(code, per-256 scale)`; the pinned D512 tensor-core kernel then stages V
from that plane as BF16 instead of expanding the FP8 codes in-tile. The arithmetic, tile, split,
softmax, probability split and combine code are unchanged, so the route is bit-identical to the pinned
expansion; only V's expansion work moves out of the attention CTA. Mapped tail slots past the call's
last key are zero. Invalid/negative/out-of-range physical pages are skipped; every logical page's CTA
exits before its first dead key, so no host key frontier or pointer geometry is needed. The fill's two
launches are fixed (one reduction CTA, one CTA per `block_table` page), so capture/replay never reads
`positions` back to the host.

The plane is reused by the five global layers and rebuilt for all visible rows on every call. That
makes prefix restores, live reuse, decode/MTP KV writes and layer 29's `kv_only` partial-prefill rows
safe by construction: the next global attention call reads the current FP8 pages. The cost is a full
visible-context fill per global layer per chunk, included in the measured 7.38 % whole-path kernel
saving at 131k (8.04 % at 32k, 2.57 % at 2k); it is admitted by operator decision despite the
preregistered 8.4 % gate.

The reservation is charged in `ProgramDevicePlan::fixed_bytes()` and the capacity curve's minimum
**before** capacity resolution and graph capture (`ProgramDevicePlan::value_shadow`,
`MemorySummary::gemma4_value_shadow_bytes`, `EnginePlanVram::value_shadow_bytes`). It is a dedicated
buffer beside the layer arena; the existing 472 MiB workspace has at most ~29 MiB free during global
attention, so aliasing it is not possible. Admission resolves the pinned baseline under the ordinary
startup headroom and applies the reserve the automatic choices made only to the shadow candidate.
That reserve is the larger of the auto-cold tier's margin and the full automatic-context allowance
(160 MiB plus 4,096 bytes per resolved token, the same per-token source auto-context sizing uses);
both reserve the same free space beyond the headroom, so the larger covers the other and they never
stack (`gemma4_shadow_reserve_headroom`, `admit_gemma4_value_shadow`). Automatic KV capacity takes
the reserve as extra headroom beside its ordinary headroom; explicit KV capacity ignores headroom,
so its candidate budget deducts the reserve from the available bytes instead. The shadow is kept
only when the candidate fit gives at least the pinned tokens, so the shadow's extra bytes can never
consume an automatic reserve without changing one token; an unfit shadow is simply not admitted and
never causes a refusal. Otherwise the start keeps the pinned in-tile expansion, consumes no extra
bytes, and **does not lower context, KV pages or prefill chunk**. `--max-context auto` and
`--prefill-chunk auto` are resolved against the pinned plan first, then the shadow is tried at that
result. The automatic cold-expert tier is priced first, from the pinned plan, and the shadow must fit
inside the tier decision that produced; admission never changes the selected cold set, frames or any
other placement policy. The admission reading is not the final one: the parameters and runtime state
land after it, so startup fits the admitted shadow one more time at the final real budget beside that
reserve, with the same explicit-KV deduction (`fit_gemma4_value_shadow_final`), and falls back
unconditionally to the pinned plan when the fit no longer holds `--max-context`; the kept curve is
then resolved with the ordinary headroom, so a genuine refusal carries its real diagnostics. Runtime activation is observable without model output:
`--plan` reports `vram.value_shadow_bytes`, the startup/reservation summary reports
`gemma4_value_shadow_bytes`, and the request log's `memory.gemma4_value_shadow_bytes` (and the
`gemma4 value shadow` CLI metric) is nonzero only when the plane is held. Zero/absent is the pinned
fallback. Other geometries (including 31B's 32 Q / 4 global KV), BF16 KV, BF16 QK, key-only V, sliding
rings, short (<64-row) calls and partial-prefill layer-29 KV-only calls never take the plane and keep
their existing routes.

**Key-only is not value-only.** With `--gemma4-key-only-kv`, global FP8 keeps rotated K codes/scales only;
readers reconstruct `V = unRoPE(K) / c`, rounded to BF16. Every global loaded BF16 `k_norm` must be one
finite nonzero constant **equal to converter metadata**; both planning and loaded-weight checks refuse otherwise.
Quantization/rounding makes this a different arithmetic route, not lossless redundancy removal.
The `ValueOnly` descriptor is explicitly unimplemented/refused, never an alias of key-only or ordinary K/V.
Analytic 31B global payloads (excluding tables/scratch/padding): BF16 ordinary81,920 B/token,
scaled-FP8 ordinary41,280, key-only20,640. At65,536, key-only saves1,290 MiB versus ordinary FP8.

Sliding row p sees `[max(0,p-1023),p]`; absolute positions drive RoPE independently of ring modulo.
[Program planning](../../src/models/gemma4/program/program.cpp) keeps24 persistent pages =1,536 rows per
sliding layer at chunks>=1,024 plus **one shared** page-rounded `chunk+1023` staging ring. Wide calls copy
old-window rows in and the retained tail back on the compute stream; at chunk512 the per-layer1,536 rows
already suffice, with no shared stage. Keep logical reach, physical capacity and speculative writes distinct.
`--prefill-chunk auto` tries2048/1024/512/256/128 against the **whole page-rounded requested context** and
headroom; it does not silently shrink an explicit context. `--max-context auto` fits actual free resident VRAM,
with minimum9,216; `--allow-shared-memory` is a separate explicit slow/nonresident escape, not a fit result.
Weights, prepared scales, ring/stage, head/workspace, tables and startup graph/first-launch allowances all count.

## MTP, transactions, graphs and prefix lifecycle

The separate BF16-source Google assistant is query-only: it reads the target's last sliding/global layer via
validated `kv_source_layers`, has no private target KV, and uses target token embedding plus the last target
state as its stem. Assistant matrices are A16Only; four layers/hidden1,024 with a plain head are supported;
`use_ordered_embeddings: true` (centroid head) is refused. The configs reviewed for both31B and26B set it false.
The assistant's six-token generation recommendation is not a serving requirement: native depth is1..7,
with up to d+1 verification rows. **2026-12-01 guidance closeout:** generated 31B ServeProfile
launchers used d2 from `e557ba7934` (adaptive 3 / 0.9 now, including `memory-16gb`); GUI automatic depth remains d1,
and explicit process-level overrides win. No default changes here. d2 issues at most two
drafts and a full all-accepted round can commit **three outputs**, not a fixed two.

**26B-A4B MTP (2026-12-02).** The same assembly is now admitted on the resident 26B route. `config.cpp`
parses the 26B assistant and refuses only `--gemma4-host-experts` + MTP; `program.cpp` refuses the same
host-tier combination. The 26B BF16 K+V/QK cache restriction quoted here was a bring-up guard, not a kernel
limit: the 2026-12-07 KV-lever packet removed it and the FP8 global/KV-option table in the resident 26B
section measures every arm. `tools/convert/gemma4_26b.py
--mtp-assistant DIR` embeds the plain four-layer assistant as the `mtp` component, preserving the text
expert banks and the provenance receipt; the assistant's per-kind sources are `[28,28,28,29]`. Its layer
projections and its own vocabulary head are stored like the 31B assistant: FP8 per-row by default
(`--mtp-weights fp8`, `--mtp-head fp8`), `bf16` as the test-only opt-out and native `q4_g32` as an opt-in.
`--mtp-weights bf16` alone restores the old all-BF16 assistant; an explicit `--mtp-head` overrides the head,
so the flags stay independent when both are given. The outer projection and the norms stay BF16, and the
resolved choices are written to the artifact name, provenance and receipt. The draft
position is the last fed absolute index for every step of a round, and the carry is the target final-normed
hidden. Initial route at admission: resident experts only, BF16 K+V and BF16 QK, d1 (now admitted through
depths 1..7; the quoted KV restriction was the 2026-12-07 KV-lever packet's removal target, measured in the
table in the resident 26B section above; the 2026-12-11 operator default was d2 on every 26B launcher
profile; now adaptive 6 / 0.9 on the resident ones, `dc26b-16gb` stays d2). Not yet a qualified feature until a

The stage oracle is `tests/models/gemma4/test_gemma4_26b_mtp_stage.cpp` +
`gemma4_26b_assistant_stage_oracle.py`: the native target produces the exact gather, carry and layers 28/29
K/V, then the pinned HF assistant runs on those bytes at the same absolute position. A wrong stem order,
normalizer boundary, query position or source mapping fails the argmax/carry checks. The bounded real test
`test_gemma4_26b_mtp_real` gates the acceptance contract on the actual verify columns (licensed token = its
column's argmax, accepted = licensed - 1, round/counter sums) and reports/limits token divergence only under
the candidate-local BF16 near-tie screen; an optional two-turn cache check compares a restored follow-up with
a cache-off lane.

C-M2 sampled thinking-on synthetic RP measured d1/d2/d3 medians63.95/66.01/65.95 at
117,023–117,042 actual prompt /131,072 capacity, and84.40/92.61/91.50 at
32,658–32,701 /65,536. The +3.22%/+9.73% d2 gains are descriptive, not quality,
inferential non-inferiority or distribution equivalence. Google greedy/thinking-off prose
favoring d3 at4,093/32,743 does not transfer to this finetune or RP sampler.
The original Gate1 failure was on d1; the corrected candidate-local C-M2 BF16 test passed,
alongside retained memory/tier evidence (C17/C18). It is not the approved FP8 serve,
and its sampled opening-frequency probe is off/d5, not sampled d2 qualification.
See [measured regimes and remaining gates](../gemma4-selection-guide.md#draft-depth-guidance-closeout-2026-12-01)
and [counter definitions/terminal limits](gemma4-benchmarks.md#draft-depth-accounting-closeout-2026-12-01).
See [draft execution](../../src/models/gemma4/execution/draft_forward.cpp).

A captured round drafts greedily, verifies through the target, computes target head/penalties and accepts
licensed tokens. At nonzero temperature infernix uses **one-hot proposal rejection**: accept d with p(d),
on rejection sample the target support excluding d, and draw a bonus row on all-accepted.
For a fixed selecting target law this one-hot rejection construction preserves that law;
it does **not** establish the same law as plain decode when row arithmetic/reduction
schedules change with verify width, nor the same seeded text.

**Decode/verification column invariance (2026-12-09).** A verify row is `K+1` columns wide while plain
decode runs one, and two of the 26B text route's kernels dispatched on that width: the FP8 A16 dense
projection (`fp8_dense::launch_a16`: a one-column GEMV below two columns, the eight-warp K split above)
and the attention context split (`gemma4_attention_chunks`/`gemma4_decode_d512_chunks` count the call's
columns). Both changed only the FP32 summation order, at 1-4 BF16 ulps of the logits, which over 30
layers flipped near-tie greedy argmaxes - so greedy MTP did not reproduce plain decode's ids on the
26B-A4B, and the acceptance sweep saw it. `--gemma4-decode-invariant off|on|mtp` now selects a
width-invariant decode/verification route: `fp8_dense::launch_invariant` runs the eight-column K-split
schedule at every width for the five 26B text shapes that register it (`[8192,2816]`, `[9216,2816]`,
`[2816,4096]`, `[2816,8192]`, `[262144,2816]`; the drafter registers nothing), the 31B's six Q4 trunk
projections take `q4g32_tc8` (the verify round's own tensor-core kernel, whose K schedule never mixes
columns, run at every width one eight-column slice at a time, so the one-column decode and every verify
width share one accumulation order), its FP8 head
`[262144,5376]` takes `fp8_dense::launch_gemv_multi` (the same construction over the one-column GEMV
that head already ran, so plain decode's bits do not move and the verify columns reproduce them), its
six Q5 trunk projections (`[16384,5376]`, `[18432,5376]`, `[43008,5376]`, `[5376,8192]`,
`[5376,16384]`, `[5376,21504]`) take the shipped exact route at one to four columns and that route
once per column at five to eight (the sliced 5..8-column MMA reduces K with tensor cores and does not
keep the one-column order), and a narrow
attention call (at most eight columns) passes the one-column chunk count as its plan. Every other
width, format and policy keeps the artifact's route, so prompt prefill is untouched. `mtp`, the
default, resolves to `on` when the artifact carries an MTP component and the text hidden size is
2,816 (the 26B-A4B) or 5,376 (the 31B),
keyed on the artifact rather than on this run's
`--spec`, so a plain decode and a verify forward of the same file take one route; non-Gemma loads and
other hidden sizes stay `off`, and the shape registry inside the projection is the final gate. It is
exact - the weights, KV codecs and logits dtype are unchanged; on the 31B plain decode's bits move
once onto the shared tensor-core route (on G32 the on/off full-vocabulary KL is 0.0, max logprob diff
one ulp), on the 26B they move once onto the K-split route. `off` reproduces the width-dispatched bits.
Gates, cost and the decision: tooling `docs/plans/20261209-dc26b-mtp-width-invariance.md`.

The 31B's 5,376 route was first built as a multi-column GEMV (`q4g32_gemv_t1_multi`, branch
`research/gemma4-31b-decode-invariant`, 2026-12-09) that kept the one-column GEMV's arithmetic but
failed the 2 % MTP TG speed gate (-5.5..-8.5 % in the reworked round); it was replaced by the shared
tensor-core kernel `q4g32_tc8` and the GEMV family removed (engine `42816113c`), which passed the gate
and became the default. Named tests of the changed code (not run during this source-only documentation
task): the synthetic op tests `infernix_linear_q4_g32_a16_test` (its `q4_g32_column_invariance` case),
`infernix_linear_fp8_a16_test` (its `fp8_a16_column_invariance` case, including `[262144,5376]`) and
`infernix_linear_gemma4_q5_a16_test` (its `q5_trunk_column_invariance` case) need no artifact; the
real-artifact tests `infernix_gemma4_31b_mtp_width_columns_real_test`,
`infernix_gemma4_26b_mtp_width_columns_real_test`, `infernix_gemma4_mtp_real_test` (31B) and
`infernix_gemma4_26b_mtp_real_test` (26B) skip (77) without `INFERNIX_GEMMA4_ARTIFACT` (the 31B
width-columns test also accepts `INFERNIX_GEMMA4_31B_MTP_ARTIFACT`). The separate prompt-processing
split-K option below is covered by `infernix_gemma4_chunk_tail_real_test` (default `off` arm) and
`infernix_gemma4_chunk_tail_q4_split_k_real_test` (the `identity-split` arm), both real-artifact.

**31B Q4 A8 prefill width invariance (operator decision, 2026-12-10).** The default `--gemma4-q4-a8-split-k off`
uses the same fused/baked W4A8 math with an unsplit K schedule, so chunk width no longer changes the trunk GEMM's
reduction order; `on` restores the old split-K route. This option is specific to the 31B Q4 trunk. The measured
identity sweep, decode gates, prefill cost and reference comparison are recorded in the tooling repo's
`docs/plans/20261208-gemma4-31b-chunk-route.md` §7 and `docs/GEMMA4-EXPERIMENT-LEDGER.md` DC25.

No end-to-end d2 distribution
equivalence is qualified by that algebra. The Google-source general-use battery also retained
greedy off/d2 text differences; these do not isolate a cause or prove RP quality loss.
Sampling order also matters: penalties precede top-k; temperature precedes top-p/min-p
support construction. Gemma top-k is capped64.
Shared wider samplers elsewhere do not expose unlimited Gemma support.

[Program advance/commit](../../src/models/gemma4/program/program.cpp) separates physical-written/fed rows,
pending licensed outputs and committed history. Verification writes target KV; drafting does not.
Rejected physical suffixes may remain only while causal masks, frontier and ring reach keep them invisible.
Only accepted/committed prefixes may be published; failures invalidate state, and cleanup/restore must respect
in-flight writes. Ring wrap, zero/partial/all accept, EOS inside a window, grammar fallback, cancellation,
failure after writes and warm-prefix replay are distinct correctness cases.

The [prefix backend](../../src/models/gemma4/program/prefix/prefix_cache.h) writes global blocks through to a
bounded pinned host slab pool and makes host-born sliding-window/partial-page images. Live global pages are
identity mapped; there is **no retained device block pool**. Copies use the same compute stream, events retire
batches; restore precedes forward. Layout identity includes dtype/storage model, scale geometry, sliding dtype,
QK, layer/head geometry, window/chunk, packing version and page size; mismatched images are refused.
Host snapshot reuse is not active host-backed attention KV, dense weight offload, or disk persistence:
`--prefix-cache-file` is refused. Startup eagerly warms/captures configured decode/round/prompt shapes;
sampler-capacity changes can recapture. Cold startup/capture costs must not be hidden in warmed throughput.

## Pinned comparison with Basalt: implementation, not a race result

Basalt pin **`3535d7777525021d3be464ae3291c482ead95679`**, reviewed2026-11-30, is the sole Basalt source identity
in this section. The [model page][B-model] and [precision page][B-precision] describe its Google packs, not our
finetune/artifact. This section is frozen at the source review below and does not itself measure either engine. Directional
general-serving rows exist in the tooling comparison (one start per engine/MTP arm, Basalt's cached-4k TTFT
excluded, no common rendered-token-ID receipt, different codecs/activation/KV/sampler/template), but there is
**no matched, precision-controlled cross-engine Gemma speed, capacity or fidelity result** in this checkout;
Qwen/Inkling comparisons in the root README do not transfer. Cross-engine fidelity is **unmeasured, not
unmeasurable**: Basalt already supports full-vocabulary teacher-forced scoring (`basalt_score.py --top 0`;
`PplGate score_top=0`; binary int64 predictor + int32 target + V float32 normalized-log-probability rows), so a
common-reference comparison is offline work, not an engine or HTTP-logits gap. Different weights and runtime
permit a combined-fidelity comparison, not codec-only attribution. The Google-source own-Q8 ladder is a
within-engine measurement against its particular Q8_0/libllama reference and does not substitute for this.
Neither implementation is universally superior.

| Mechanism | Basalt at the pin | infernix at the reviewed pin / consequence |
|---|---|---|
| RoPE | Source half-split coordinates | Permuted partial-Neox prefix with O-order metadata; packs incompatible |
| Global one-plane KV | **V only**; FP16 or unit-scale FP8, derive `RoPE(V*k_norm)` including vector norms [B-attn] | **K only**, scaled FP8, derive V; scalar norm gate. Different rounding/error direction |
| Prompt derived-key cost | Shared full-context FP16 K scratch, rederived through current position each chunk; FP8 V expanded too [B-prompt] | No Basalt-style full-context derived-K scratch; count actual attention workspace |
| Sliding persistence | W+2048=3072 rows/layer [B-model-code] |1536/layer + one shared stage at our2048 profile,1536 without stage at512; replacing it is not a free saving |
| Attention | Grouped GQA heads form FP16 MMA rows even at narrow widths; decode Q/K hi+residual score terms, **single FP16 P** for PV [B-mma] | Narrow D256 SIMT is a candidate for grouped MMA; current BF16-visible storage and hi/lo prompt-PV must remain explicit controls |
| Width invariance | Fixed per-row split/reduction and glue intended to preserve plain/window row identity [B-session] | Not a universal bit-identity guarantee; adopting this property is a separate numerical/performance experiment |
| Dense weights | Direct-rounded NVFP4 MLP + per-matrix FP8 attention, FP32 matrix scales; prompt one-term W4A4 dense MLP [B-convert] | Own-Hessian native Q4/Q5 trunk; row-FP8 BF16 scales. No byte/quality equivalence; dense and MoE activation paths differ |
| Vocabulary/glue | BF16 mapped-host embedding, separate row-FP8 head with FP32 scales; FP32 residual/glue | Resident possibly shared FP8 table/head; BF16 visible intermediates. Host embedding alone cannot free the still-required tied head |
| Speculation | Sample target pick per row, accept while draft matches; within-response confidence/cost `DraftPolicy` [B-policy] | One-hot rejection preserves a fixed selecting target law; plain/window arithmetic equivalence is unqualified. Adaptivity/seed identity are separate; d1 remains the control |
| Graphs/checkpoints | Lazy shape capture; ring checkpoints/parked full cells [B-session] | Eager startup capture and host-only prefix slabs; neither alone proves lower end-to-end latency |
| Capabilities |31B/26B/12B and real Gemma vision;26B host expert compute|31B text plus the 26B-A4B MoE resident route and the opt-in vision slice below; other host-expert routes stay experimental, not flags to unlock |

Basalt decode's `Qhi*Khi + Qlo*Khi + Qhi*Klo` omits low*low: a high-precision approximation, not exact FP32 QK.
Its sample-match seed identity depends on width-invariant logits/history/RNG; copying its accept loop alone is insufficient.
An unresolved assistant position discrepancy also remains: Basalt queries at anchor p with target state/keys ending p-1;
infernix queries at the last-fed position. Both target-verify. Resolve with a pinned HF assistant oracle before changing
indexing; it is not evidence of target-output corruption.

External context only: Basalt's model page reports31B explanation/JSON/prose165/263/125 tok/s and16k prefill5,526
on RTX5090 at400W, FP8 KV, vision on, drafting on, thinking **off**, second run. Its precision suite reports31B
KLD0.0319 +/-0.0014, top1 96.34%, PPL ratio1.0338,410 conversations/203,794 assistant rows, drafting off,
max context5,120, seven long conversations skipped; vLLM BF16 generated-chat reference with capped top probabilities
and a remainder bucket. Those are not our thinking-on own-Q8 full-row roleplay or long-context instrument.
The committed31B community row uses575W, FP16 KV and a different run. Do not combine them into one configuration.
Basalt's26B results similarly do not qualify a31B or ReadyArt checkpoint.

PR scope: #867 is the Gemma implementation; #926/#979 are community records (no31B kernel gain);
#1049 K8V5 is Qwen-only and Gemma rejects it; #947 family/architecture metadata was merged **then reverted**.
The26B community commit `111b050dac1f1ab2c561b57815cfb6791e0ab31f` is the peeled `v0.6.0` commit;
`70c4f0f4d1ebcfc07441f86114c0ae57ae88462a` is its annotated tag object, not a competing engine revision.

Basalt is MIT at the root but [third-party notices][B-license] attribute Apache-2.0 Infernix projection/expert
kernels and llama.cpp/FlashAttention-derived attention. Preserve applicable licenses, attribution and modification
notices when adapting code; round-tripping our kernels is not independent corroboration. Model/assistant/finetune
licenses are separate, and this review grants no redistribution rights.

Full research receipts remain in the tooling 31B source review and 26B addendum section8.
These retain PR metadata, external rows and rejected leads; this native reference is the engine contract.

[B-model]: https://github.com/jesdga95/basalt/blob/3535d7777525021d3be464ae3291c482ead95679/docs/models/gemma4.md
[B-precision]: https://github.com/jesdga95/basalt/blob/3535d7777525021d3be464ae3291c482ead95679/docs/precision/gemma4.md
[B-attn]: https://github.com/jesdga95/basalt/blob/3535d7777525021d3be464ae3291c482ead95679/src/models/gemma4/kernels/attn.cu
[B-prompt]: https://github.com/jesdga95/basalt/blob/3535d7777525021d3be464ae3291c482ead95679/src/models/gemma4/prompt.cpp
[B-model-code]: https://github.com/jesdga95/basalt/blob/3535d7777525021d3be464ae3291c482ead95679/src/models/gemma4/model.cpp
[B-mma]: https://github.com/jesdga95/basalt/blob/3535d7777525021d3be464ae3291c482ead95679/src/models/gemma4/kernels/attn_mma.cu
[B-convert]: https://github.com/jesdga95/basalt/blob/3535d7777525021d3be464ae3291c482ead95679/tools/convert/checkpoint_gemma4.py
[B-session]: https://github.com/jesdga95/basalt/blob/3535d7777525021d3be464ae3291c482ead95679/src/models/gemma4/session.cpp
[B-policy]: https://github.com/jesdga95/basalt/blob/3535d7777525021d3be464ae3291c482ead95679/src/spec/draft_policy.cpp
[B-license]: https://github.com/jesdga95/basalt/blob/3535d7777525021d3be464ae3291c482ead95679/THIRD_PARTY_LICENSES

## Resident 26B-A4B text route (2026-12-02)

The first real Google 26B-A4B text path is now implemented end to end; it is a bring-up route, not a quality
qualification. `TextConfig`/`LayerWeights` carry the MoE fields, `config.cpp::text` admits `enable_moe_block`
only for this route (explicit `attention_k_eq_v`, `top_k_experts == 8`, `hidden_size` and
`moe_intermediate_size` divisible by 64; the explicit BF16 K+V requirement was the bring-up guard, removed by
the 2026-12-07 KV-lever packet, whose options and measurements are in the subsection below; resident MTP is
admitted by the separate
MTP route above, while `--gemma4-host-experts` + MTP is refused), the loader binds a
`gemma4_expert_rs_k64_v1` bank (fine or coarse gate/up with an independent fine down, per layer) plus the router
projection/scale/per-expert scale and the three extra norms, `Parameters` prepares `gpu::BlockWeights`
and the bank's device base, and `text_forward` calls
`gpu::moe_block_forward` (production registered dense branch) on the post-attention residual. `Program` prices
and owns one shared `BlockWorkspace` for the prompt chunk; narrower calls reuse it. The dense 31B schema and
paths are unchanged when `enable_moe_block` is absent.

Conversion is `tools/convert/gemma4_26b.py`: it streams the pinned checkpoint per expert through the existing
packer (no whole-model or FP32 copy), stores BF16 attention/dense/router/norm/embedding/head tensors, and one
q4_g64 RTN bank per layer. The produced artifact is 18,803,388,674 bytes, SHA-256
`333828275827cb530b909a4c6e47d2c78cef8cb8dad41d482e6a2d0473638d5f`; all 30 banks (416,808,960 bytes each)
pass `verify_gemma4_expert_bank`. Driven by `infernix` with `--greedy --max-new 8 --no-cuda-graph
--logits-dtype bf16`, the prompt "The capital of France is" completes " **Paris**." identically on two runs;
weights load in 6.1 s (17.5 GiB), prefill 1.2 s and eight decode tokens 225 ms on the RTX 5090.

Teacher-forced evidence used the 8-token prefix `818 5279 529 7001 563 9079 236761 1030` and
`score_tokens` (`INFERNIX_GEMMA4_26B_TEXT`; `infernix_gemma4_26b_text_test`). The actual installed
transformers 5.15.1 `Gemma4TextDecoderLayer.forward` was run layer by layer with source BF16 dense/router/norm/
attention tensors and the artifact's q4 bank dequantized to BF16; the engine's per-layer residual and logits
were captured at the last processed input position. Argmax agreed at all 7 scored positions. The frozen
relative-L2 envelope was 2^-6 (1.5625e-2): it **failed**. Layer 0 hidden error was 5.15e-3 (inside), the
first exceed was layer 7 at 1.7437e-2, the maximum was layer 18 at 1.8471e-1, and layer 29 was 4.8470e-2;
logits relative L2 ranged 2.57e-2..1.894e-1. This is the first divergence record, not a relaxed gate: the HF arm can only use BF16 dequantized expert weights while the A16
kernels consume the exact FP32 represented values, and the per-layer distance grows across 30 layers. The
result does not qualify fidelity; the router/argmax route is stable on this prefix, but no quality, long-context
or full-reference claim follows. Cache-on/cache-off equality is a scheduler/state check, not numerical
conformance; it is bit-identical on the tested decode/cache cells below.

### Context capacity and KV options (fp8/v3.0 artifacts, 2026-12-07)

Operator decision, 2026-12-07, after the KV-lever packet (development engine `5076f65e`): FP8 global KV is
the default of every 26B launcher profile; the BF16 sliding ring is the default on every tier but the 16 GB one; the
24 GB and 16 GB profiles store key-only global FP8 KV. The FP8 ring saves only about 70-150 MiB on the 26B's small
sliding rings and no prompt speed at 131k, while it raises short KL from 0.0034/0.0033/0.0033 to 0.0096/0.0065/0.0066
(65k roleplay 0.0032 → 0.0072), so only `dc26b-16gb` keeps it as a space choice. The engine's own defaults (no
launcher) remain BF16 global K+V with a BF16 ring and BF16 QK.

| Option | Flags | Global KV @131k | Short-context KL general / roleplay / fresh-RP |
| --- | --- | ---: | --- |
| BF16 global K+V (engine default) | no flag | 2,560 MiB | 0 (reference) |
| FP8 global K+V | `--kv-dtype fp8` | 1,290 MiB | 0.0034 / 0.0033 / 0.0033 |
| key-only FP8 global | `--kv-dtype fp8 --gemma4-key-only-kv` | 645 MiB | 0.0039 / 0.0032 / 0.0033 |
| FP8 sliding ring | `--kv-dtype fp8 --gemma4-sliding-kv fp8` | 1,290 MiB | 0.0096 / 0.0065 / 0.0066 |
| FP8 attention QK | `--kv-dtype fp8 --gemma4-qk fp8` | 1,290 MiB | 0.0041 / 0.0038 / 0.0037 |

KL is measured on the FP8 head+attention+MTP artifact (`1035a635…9e95`) against its own BF16-KV logits, so the BF16
reference is exactly 0 by construction; every row is measured. Key-only needs one finite nonzero
`global_k_norm_scalar` per global layer (the converter writes it); there is no BF16 key-only.

| Launcher profile | Context | Global KV | Ring | Key-only | Status |
| --- | --- | --- | --- | --- | --- |
| `dc26b-general` | 262,144 (the artifact ceiling) | FP8 | BF16 | off | 262,144 **measured** on a 32 GB card, all five KV arms |
| `dc26b-rp-quality` | 131,072; 262,144 via `--context 262144` | FP8 | BF16 | off | 131,072 measured; the 262,144 opt-in measured on 32 GB |
| `dc26b-24gb` | 262,144 | FP8 | BF16 | on | **emulated** 24 GB class: 262,144 fit with 3.63 GiB free in the key-only/BF16-ring cell; BF16 global KV refused 17.2 MiB short |
| `dc26b-16gb` | auto (startup fit) | FP8 | FP8 | on | **emulated** 16 GB class: 32k cold 56 / 65k cold 64 measured with BF16 KV; key-only is extrapolated |

`python -m tools.convert.gemma4_build launcher --artifact <26B .ninfer> --profile …` writes these; an omitted
`--profile` on a 26B artifact selects `dc26b-general`. MTP d2 was the default draft depth on every 26B profile; it is now adaptive 6 / 0.9 on `dc26b-general`, `dc26b-rp-quality` and `dc26b-24gb`, and `dc26b-16gb` keeps fixed d2 (expert frames were never qualified with adaptive drafting)
(operator 2026-12-11; the engine's omitted-count resolution now drafts adaptively on a resident CUDA-graph 26B MoE, two elsewhere on it, and one on the dense 31B;
explicit `--draft-tokens 1` is the d1 control). Chunk 2048 is the adopted 26B plan at **every** context
(operator 2026-12-10, after the width-invariant fixes; the 2026-12-09 adoption history and the 32k PP/TG pair live
in `docs/plans/20261209-dc26b-chunk-fit-vision.md`); `dc26b-24gb` additionally turns on `--embedding-host` only
for `auto` context or contexts above 131,072, and `dc26b-16gb` runs the automatic cold-expert tier. Explicit flags
win; `--no-gemma4-key-only-kv` restores ordinary global K/V and `--gemma4-sliding-kv fp8` restores the smaller ring on
the BF16 tiers (`--gemma4-sliding-kv bf16` on `dc26b-16gb`). The 16 GB profile asks for `--max-context auto`, so a
card that cannot hold 262,144 starts at the largest context that fits instead of refusing.

### Finetune loadability (2026-12-02)

The first finetune artifact on this route is `ReadyArt/Dark-Craving-26B-A4B-v3.0` at
`01437b663090df07d296547031497dbda4f290d1`, converted with the same streaming recipe into its own camp
(`<model-dir>/ReadyArt__Dark-Craving-26B-A4B-v3.0__resident-20261202/`). It is 18,803,392,770 B,
SHA-256 `5c19b0c5c36acba699d8b7c64c68da87d062c3771b3cdcdc0a0112fa7135688a`; all 30 banks verify at
416,808,960 B. The extra 4,096 B over the Google artifact is one payload block caused by the 648-byte
`tokenizer_config.json` growth, not a tensor-shape change. `tools/convert/gemma4_26b.py` now accepts
`--source`, `--revision` and `--license` provenance flags; their defaults still name the Google base, so
the existing recipe is unchanged.

Selected-weight identity is established for layers 0/1 and the layer-29 dense MLP: the artifact's BF16
attention and dense MLP bytes equal the finetune source and differ from the Google artifact. At the sampled
layers 0/1/15/29 the layer-0 router, seven norms, layer scalar and repacked expert banks are **unchanged**
from the Google base. This does not generalize: layers outside that sample and the other expert banks were
not compared, and **all 30 banks may differ at unsampled layers**; no full-model “only attention/MLP
changed” claim is made. At the sampled layers the router/norm/expert payloads are not a derivative-identity
signal; the attention/dense payloads are. Expert-bank equality is a source property, not a conversion
defect. The converter accepts `--source`, `--revision` and `--license` with Google defaults; no other
default changed by the finetune packet. The full receipt is the tooling addendum
`docs/plans/20261202-gemma4-26b-finetune-resident-route.md`.

Loadability was observed on the existing native route: the text test passes with BF16 K+V/QK/logits and
the four capability refusals; two same-schedule runs give byte-identical logits and hidden states; CLI
greedy generation is non-empty and stops on cap; and a two-turn Program/Engine run restores a real
`HybridSnapshot` with bit-identical warm/cache-clear rows. **The multiturn binary exited 1, so this is not a
closed pass.** Its only failing check is the test's non-preregistered per-fixture natural-stop policy:
`harbour-letter` hit the 64-token cap on both turns. Every exact cache/content gate passed; the criterion
is not waived retrospectively and was not retried with a different cap, fixture or setting. This is
**experimental loadability, determinism and cache-state coverage only** — the banks are uncalibrated RTN
q4_g64, no quality/GPTQ/imatrix claim is made, and the Google artifact's `2^-6` gate failure and pilot KL
values do not transfer. MTP/vision, dynamic host/streamed experts (the static CPU prefix is separate), FP8/key-only KV, long context,
arbitrary-frontier restore and full-reference fidelity remain unmeasured **on that packet's 2026-12-02 route;
the FP8/KV and MTP depth coverage arrived later** (the KV-lever and launcher sections above). **Update 2026-12-02:** resident
26B MTP d1 now has text+mtp artifacts, the CPU admission/oracle harnesses and a bounded real d1 run. The
assistant-storage packet (FP8 default against the BF16 reference, twelve fixed prompts) is preregistered and
measured in the tooling addendum §9.30. The artifact and storage gates pass and FP8 is token-identical to
BF16 on that matrix (aggregate acceptance −0.53 pp, paired 95 % interval −1.91..+1.38 pp), but the **frozen
per-arm A4 screen fails at prompt 0 in both arms**, so the packet is not a pass and FP8-specific causation
is inconclusive; its numbers are storage/draft-acceptance evidence, not target quality. 26B MTP d1 remains
experimental, and d2..d7, sampled acceptance, FP8/key-only KV with MTP, the host tier with MTP and
quality/conformance stay unqualified. No implicit defaults changed beyond the converter's assistant storage
(FP8 when `--mtp-assistant` is passed).

Storage/layout debt: the owning camp/model is
`<model-dir>/ReadyArt__Dark-Craving-26B-A4B-v3.0`, but this artifact and its evidence were written to
the sibling camp `<model-dir>/ReadyArt__Dark-Craving-26B-A4B-v3.0__resident-20261202/`. That violates
one-camp-per-model; the files are preserved and must not be moved or deleted without approval, and future
receipts belong under the actual source camp's `variants/`, `convert/` or `eval/` paths.

### Experimental 26B host expert tier: static CPU prefix (2026-12-02)

This is one explicit bring-up route, not the final efficient host/stream architecture. `infernix
--gemma4-host-experts N` places the **lowest N expert ids of every routed layer** on the CPU
(`N` in `[1,127]`; 0, the default, is the resident route unchanged). It is a static CPU offload, not a
dynamic expert cache, host-to-device expert stream, SSD prefetch or placement tuner. No model-specific
default, recipe or preset changes.

* **Placement and bytes.** The expert bank binds `Residency::Streamed`, so the quantized bank stays in
  the artifact instead of the device arena. `Parameters` requires the bank object to be **one
  contiguous single-file streamed object** and refuses a multipart or cross-segment record layout
  explicitly. It memory-maps the artifact file (`ReadOnlyFile`), runs
  `verify_gemma4_expert_bank` once over the complete bank (host prefix **and** resident suffix: exact
  length, record/plane offsets, finite nonnegative scales, zero scale hiding no nonzero code, zero
  padding groups and a zero record tail), and only then builds one host binding per placed expert and
  one reusable host `Workspace` per layer. The resident suffix `[N,128)` is copied once from the same
  validated mapping into a compact device bank (it does not retain the original full device bank).
  Runtime reads the host prefix in place from the mapping; the mapping lives as long as `Parameters`,
  so it outlives every CPU expert call.
* **Block call.** Router, the block norms, the dense GeGLU branch and the combine stay on the device.
  For each block call the host tier copies the BF16 expert input and the device router's ids, weights
  and error word D2H on the caller's compute stream, records one reusable CUDA event and waits for it
  (one explicit, counted synchronization; this is not a hidden sync and never a “no host sync” claim).
  Each host column is A16-encoded once and reused across its host-routed experts; the CPU runs
  `host::expert_forward_encoded` (the same A16/group-fold/GeGLU contract as the resident dispatch) for
  each selected expert id `< N`, and its output is copied H2D into exactly its router slot. The device
  dispatch runs for ids `>= N` over the compact bank and writes canonical NaN for host slots **before**
  the H2D uploads; the combine is enqueued after every host slot was merged. A partial merge is refused
  before the combine. A router error or an out-of-range id still fails the column closed (error word +
  canonical NaN). A CPU/validation failure throws to the caller; the GPU work already enqueued is the
  layer's earlier router/dense/norm work, not a combine over placeholders.
* **Capability boundaries.** The route refuses CUDA graphs (`--no-cuda-graph` is mandatory: the D2H
  handoff is eager), MTP (both `config.cpp` and `program.cpp` refuse the assistant beside it) and the generic
  `--stream-experts`; it is exclusive with `--gemma4-offload-frames`, and non-26B-MoE artifacts are refused.
  `--embedding-host` and `--vision` may be combined. The bring-up record below also listed FP8/key-only/NVFP4
  KV among its refusals; the FP8 and key-only arms are no longer refused at af60fba67 and were not re-qualified
  with this tier. `N == 128` (all experts on the CPU) is not implemented
  in this slice: the compact resident dispatch and its device-ID path are exercised by this route, so
  its contract requires a nonempty resident suffix. That is a bounded bring-up choice, not a
  fundamental limit; an all-host variant would skip the dispatch and its placeholder rule and needs its
  own gate.
* **Accounting and diagnostics.** `Parameters::geometry` prices the compact resident bank in the device
  plan, so the Program's resident reservation and `derived_device_bytes()` agreement still hold. The
  host-transfer workspace is bounded pinned memory for the widest prepared column count; it allocates
  once outside the per-token loop. It records cumulative calls, routed slots, host/resident slots,
  D2H/H2D bytes and explicit synchronizations; the GPU test prints them. The D2H ids/sync are a real
  cost of CPU placement, not a “no copy” route.
* **Verification.** `infernix_gemma4_gpu_moe_block_test` adds tiny-bank cases at `[E=128,H=128,I=192]`:
  mixed host/resident, all-host and resident-only routes must all equal the untouched all-resident
  block bit for bit; the zero-residual route must select ids 0..7 (both host and resident for N=4);
  counters must show the expected host/resident slots and D2H/H2D bytes with one sync; a forged host
  binding must throw in the CPU expert before a combine; device dispatch must write NaN without an
  error for host ids and set the error for ids past the compact bank. Real-artifact equality is a
  separate, preregistered run (tooling addendum §9.28): same artifact, prefix, BF16 K+V/QK/logits and
  `--no-cuda-graph`, resident N=0 versus forced N=32 chosen from captured routes so every layer
  records at least one host and one resident execution. It is a correctness check of the placement,
  not a throughput, quality, long-context or final host-stream qualification.

**Result (2026-12-02).** The tiny GPU gate passed (mixed/all-host/resident-only bit-identical; host
placeholder/error and forged-binding failures checked; post-failure recovery equal). On the Dark Craving
artifact with the frozen 32-token teacher-forced prefix and the short greedy prompt, N=0 and N=32
produced byte-identical `logits.f32` and `hidden.f32`; the N=32 counters recorded 1852 CPU / 5588
resident slots, 30/30 layers with both, 5,301,000 B D2H, 10,430,464 B H2D and 30 explicit syncs. The
CLI N=32 run kept "Paris", stopped on the same token, and was much slower (25.9 s prefill, 1.1 s
decode) — a single-sample bring-up cost, not a throughput result. The compact suffix is a separate
`Parameters` allocation of exactly 30 × 96 × 3,256,320 = 9,378,201,600 B (8.734 GiB), priced in
`prepared_row_scales`/`fixed_bytes`. `MemorySummary.weights` and `EnginePlanVram.weights_bytes` now
include `prepared_weights_bytes`; the CLI subtracts that overlap from the reservation display, so the
same artifact reports 14.6 GiB weights, 9.04 GiB runtime reservation and an unchanged 14.9 GiB planned
total (the historical pre-fix 5.84 GiB line was only the materialized storage arena). Bank+dense
weights are about 5.855 + 8.734 = 14.589 GiB versus 17.5 GiB resident. Exact retained-plan bytes:
N=32 storage arena 6,266,707,968 B + derived compact bank 9,378,201,600 B = tracked 15,644,909,568 B
(14.568 GiB, CLI 14.6); prepared row scales are 0. At the CLI's 2048-token plan the fixed bytes are
400,478,464 (N=0) and 9,778,680,064 (N=32), KV 277,872,896 both; storage+fixed moves from
19,171,533,312 to 16,045,388,032 B. The full-bank storage removal is 12,504,346,880 B =
12,504,268,800 bank + 78,080 B arena alignment, so the whole delta is
−(host prefix 3,126,067,200 + 78,080). The 2.911 GiB host
prefix is mmap only. This is accounting, not measured physical VRAM residency/fit; no
process/dedicated-use reading was taken. The Google artifact was not run. Full receipts and hashes are in the tooling
addendum §9.28.1.

### Experimental 26B dynamic expert-frame tier (2026-12-02)

`infernix --gemma4-offload-frames N` is the first dynamic 26B-A4B expert offload: N device expert
frames over the **shared** `runtime::expert_offload::ExpertResidency`, the mapped artifact records as
the host backing, and the existing Gemma CPU host expert for the experts without a frame. It is
opt-in, requires `--no-cuda-graph`, is exclusive with `--gemma4-host-experts` and
`--stream-experts`, may be combined with `--embedding-host` and with `--vision` (the `dc26b-16gb`
auto-cold ladder prices the vision choice at each rung), and refuses `N` outside
`[layers, layers × (experts−1)]`.
MTP drafts are allowed on this tier: the assistant's own layers are dense, and its verification
call (width `drafts + 1`) is a narrow round the miss assist serves. `0` (the default) leaves the
resident and static-prefix routes exactly as they were; no Qwen path or model artifact changes.

`infernix-serve` accepts the same two flags (`--gemma4-offload-frames N --gemma4-prefill-cold FILE`,
eager, with `--embedding-host` optional) as of the dc26b-16gb launcher fix, and the `dc26b-16gb`
launcher profile emits them: the whole resident model plus runtime buffers and KV does not fit a 16 GB budget (the routed experts alone are 12,504,268,800 B, about 11.65 GiB), so the profile hosts
the route-count cold experts and runs the rest from device frames. The cold profiles ship under
`tools/convert/gemma4-cold-profiles/` (cold 64 → 1,920 frames, cold 56 → 2,160, plus cold 72/80 lists the
`auto` ladder walks); the launcher derives
the frame count from whichever profile `--gemma4-prefill-cold` names.

`--gemma4-prefill-cold auto:<dir|file,file,...>` (engine, `construct_gemma4` in
`src/runtime/engine/gemma4_instance.cpp`) makes the cold level the start's decision. After the vision choice (resident
tower, else offloaded, decided at the lightest rung) it tries the ladder's rungs fewest-cold-first, cold 64 → 72 → 80
when those lists are named (the resolver walks the named lists in ascending cold order; the shipped directory
ships cold 56/64/72/80): each rung sets its list and frames (`layers × (experts − cold)`), plans the
Program at `--max-context` and the effective chunk (2048 while the chunk is auto), and keeps the first whose
`left_bytes` (free after weights and the vision charge, minus the reservation and the headroom) reaches the margin: 1 GiB
at chunk 2048 above 131,072 tokens, else 500 MiB. When none does, cold 80 starts if the 500 MiB floor holds, else the
ordinary "KV capacity cannot hold --max-context" refusal. The pick is in `EnginePlan` (`vram.expert_frames`,
`vram.prefill_cold_per_layer`), `LoadSummary::gemma4_cold_auto` (the `cold auto` startup line) and `Engine::options()`
(which then names the resolved list and frames). Explicit lists, frames, `--gemma4-host-experts` and the 31B are refused
beside it; on Windows it needs the DXGI budget reading. The `dc26b-16gb` launcher emits it with the shipped directory.

* **Shared pieces used.** Only the record-neutral parts of the tier: frame pools, per-layer frame
  tables, the round route log, the LFRU/adaptive policy, `resize`/`GrowthLimit` admission and the
  promotion copy. `ExpertResidency` receives the bank bases and `record_stride`; every record is
  copied as opaque `record_stride` bytes. The promotion counter records the exact record bytes issued
  (`Stats::promotion_bytes`). The route log is `I32[layer][columns][8]`; the block uploads its own
  D2H router ids there. A KV-only last layer is marked `-1` and is never credited.
* **Pieces refused.** `HostExpertTier`/`ExpertStore`/SSD reads, `ExpertStream` and
  `ops::offloaded_moe`'s CPU miss service assume Qwen/NVFP4/GGUF headers, block scales or CPU expert
  kernels; they cannot decode `gemma4_expert_rs_k64_v1` records without a re-quantization or a second
  contract. The compatible CPU miss path is `host::expert_forward_encoded` (the same A16/group-fold
  GeGLU contract already used by the static prefix). No Qwen kernel is used for Gemma records.
* **Block call.** The device router runs; its ids/weights/error and the expert input are copied D2H
  once (one event, one counted sync). Each column is A16-encoded once for its CPU misses. Framed ids
  run in the device dispatch from `frame_base(layer) + frame × frame_pitch`; unframed ids receive
  canonical NaN and are filled by the CPU. Only CPU outputs are copied H2D; the merge count is checked
  before the combine. Device table entries are validated against the frame run on the host before
  every launch, and an id outside `[0,128)` still sets the column error word.
* **Decode/verify miss assist (`--gemma4-decode-assist`, default on; `off` restores the serial
  handoff above).** A narrow call (`columns < 64`, i.e. no prefill layer bank) groups its host misses
  by expert id and splits them by a measured rule: `t_cpu = pairs_left × measured per-pair service
  time / team size` against `t_dev = staged records × stride / measured pinned H2D rate`; the split
  minimises the later side, ties to fewer bytes (`--gemma4-decode-share auto|cpu|device|F` overrides,
  `--gemma4-decode-threads` sizes the team, default physical cores − 1 up to 16,
  `--gemma4-decode-stage` sizes the one shared staging buffer, default 16 records). The staged
  records are copied on the compute stream into that buffer, a per-layer `I32[experts]` slot table is
  uploaded (512 B), and the *existing* dispatch resolves each id through the frame table and then the
  staged bank, so a staged expert runs the resident kernels on the same record bytes. The dispatch is
  enqueued before the host work and the CPU team (one pinned worker per physical core, one
  `host::Workspace` each, the engine thread taking a share) runs the rest concurrently; its outputs
  are H2D'd after the dispatch, before the combine. The source is the prefill layer bank's pinned
  cold pool when that profile is present (~28 GB/s), else the mapped artifact. Counters
  (`assist_calls/pairs/cpu_pairs/device_pairs/device_experts/copy_bytes/copy_us/cpu_us/cpu_wall_us`,
  split shapes, measured rates) are diagnostic; the split changes no output bits.
* **Promotion between tokens (`--gemma4-decode-promote`, default on).** The residency's LFRU still
  decides at decode/verification round boundaries (one admission per layer per round); `off` sets
  that budget to 0. A promoted expert becomes visible at the next `before_round`, as before.
* **Round boundary.** `before_round` publishes promotions whose copies completed and uploads the
  tables; the block calls read one table snapshot. `after_round` downloads the round's route log and
  issues evictions/promotions; a promotion's table entry becomes visible only after its copy, so a
  frame is never read while overwritten. The frame arena and table addresses do not move.
* **Admission/accounting.** `Program::plan_device` charges frames × stride + tables in
  `fixed_bytes`. Construction calls `ExpertResidency::resize` with a 512 MiB headroom / 128 MiB
  reserve and fails closed on a refused, system-memory-spilled or short grow. Runtime stats
  (`MemorySummary.gemma4_host_experts` with `offload=true`) report requested/backed frames, frame and
  table bytes, exact residency routed/hits/promotions/promotion bytes, per-layer CPU/device slot
  counts, D2H/H2D/route-upload bytes and explicit syncs. Hits are round-start residency hits, not a
  physical-read, latency or throughput measurement.

**Still open.** SSD/streamed host reads for a bank that does not fit RAM, prefetch/route prediction,
placement tuning, preset/VRAM-class qualification, vision with a dynamic tier, and a throughput
claim. The 120-frame demonstration is not a recommended default or a fit qualification. Numerical
equality with the resident route is established only by the preregistered tiny block and
8-token real-artifact gates; broader fidelity/quality coverage remains open. MTP and the decode miss
assist are implemented here but their measured evidence lives in the tooling packets
(`20261203-dc-26b-decode-miss-assist.md`), not as a default recommendation.

### Router route counts (2026-12-02)

`infernix-perplexity --route-counts FILE` is the routing-statistics instrument: after each
`gemma4_layer` MoE block it copies only `BlockWorkspace::router_ids()` (`columns x 8`) to the host and
counts the ids. The public seam is `ScoreOptions::route_observer`; it is absent unless the flag is
given, forces an eager prefill, validates eight distinct legal ids per column, and changes no
arithmetic (a real test compares its per-layer counts with an independent full-column
`stage_observer` capture and checks the log-probabilities bit-for-bit against a no-observer run).
`--window-limit N` bounds the sample. A count is a processed-token occurrence, so overlapping
windows count each time; the final input token of a window is only a target. The last layer is
skipped on non-predicting prefill chunks, so its column count is legitimately lower than the other
layers'. The counts are static and conditional on the artifact and schedule: they are not cache
hits, expert traffic, prefetch, latency or a placement result, and they do not transfer to another
artifact or schedule. The measured Dark Craving `q4_g64` general/roleplay rows are recorded in the
tooling addendum §9.33.1.

### Narrow router fixed-tree projection (default since 2026-12-15)

The 26B router projection has two implementations for *narrow* calls (decode, MTP draft/verify;
columns ≤ 8, hidden 2816, 128 experts, grouped 16-expert split, 16-byte-aligned projection base):

- **Default — parallel fixed-tree** (`router_tree_kernel`): 16 lanes per expert each fold a
  contiguous 176-element FP32 segment, then a fixed `__shfl_down_sync` shuffle-tree reduction. Only
  the FP32 reduction order differs from the serial order; prologue, finite checks, BF16-rounded
  normalization, error/zero semantics and `router_select_kernel` are unchanged. It uses fewer
  registers than the stock kernel (48 vs 128, no spill) and keeps wide, misaligned,
  other-shape and fallback launches on the stock serial kernel.
- **Exact serial order** — the registered temporary switch `INFERNIX_TMP_GEMMA4_ROUTER_EXACT=1`
  (Scope Gemma4, registered in `src/core/temporary_switches.cpp`) restores the exact serial FP32
  projection order on every eligible cell. With the switch the merged build reproduces the
  pre-change parity IDs end to end.

Measured (companion tooling repo, `evidence/dc26b-perf-20261212/tg-router-tree/report.md` and
`evidence/dc26b-perf-20261212/router-port-merged/report.md`; the exact-switch registration is in
`evidence/dc26b-perf-20261212/merge-1215/report.md`):

- **Speed:** mean ms/step is lower by 0.14–0.29 ms at every measured context (2k −0.25, 32k −0.29,
  65k −0.23 ms/step, intervals excluding zero); paired 32k text generation over 8 seeds is
  **+4.6 % TG** (95 % CI excludes zero). Prompt processing is unchanged by design.
- **Fidelity:** narrow incremental full-vocabulary KL mean 2.6e-4 with **0/288 top-1 changes**; on
  the real-router replay (16,128 logits over 126 eligible columns), **1 logit changed by 1 BF16
  ulp**, **0/126** expert-id sets and **0/126** orders changed, and selected weights moved on only
  2/1,008 slots (max 3e-8). Ties, non-finite and all wide/fallback cells are byte-identical; the
  four differing replay cells are the expected reduction-order cells (one real cell, three
  projection-overflow fixtures where both arms fail closed).
- **Not bit-identical.** The default's output is *not* bit-identical to the exact path: sampled
  generations diverge deterministically (first differing token index 124 of 128 on a 2k greedy
  cell, both with MTP off and on; 31B is byte-identical — it has no MoE router). The exact switch
  is the bit-identity route.

### Reference-conformance diagnosis (2026-12-02)

The original cross-arithmetic reference remains **FAILED** and is not rewritten. A bounded diagnosis then
separated the retained HF arm's three differences: BF16-rounded represented expert weights, HF eager's BF16
attention weights and BF16 RoPE angles, and reduction order. The arms were preregistered before the GPU stage
capture; every input, position, KV flag and schedule was the same 8-token prefix, teacher-forced at
`first_target=1`.

| Arm | Expert representation | Attention/RoPE arithmetic | Hidden first exceed | Hidden max | Logits max | Argmax |
|---|---|---|---|---|---|---|
| A retained | artifact q4_g64 bank rounded to BF16 | HF eager / BF16 cos-sin | L7 1.7437e-2 | L18 1.8471e-1 | 1.8945e-1 | 7/7 |
| B matched weights | exact FP32 represented experts | HF eager / BF16 cos-sin | L6 1.7493e-2 | L28 2.1023e-1 | 2.4350e-1 | 6/7 |
| C matched arithmetic | exact FP32 represented experts | native FP32 weights / FP32 angles | L7 1.7104e-2 | L18 2.1730e-1 | 3.8502e-1 | 6/7 |
| D matched kernel | native A16 K64 group dot | native FP32 weights / FP32 angles | L7 1.7637e-2 | L28 1.7090e-1 | 1.2491e-1 | 6/7 |
| D' native-matched diagnostic | native A16 K64 + one-round GeGLU + canonical RNE combine | native FP32 weights / FP32 angles | L7 1.6292e-2 | L18 1.8429e-1 | 1.5175e-1 | 6/7 |

Arm B exactly reproduces Arm A's retained BF16 numbers when selected, so the harness is faithful. No arm
passes, and the matched-weight arm is not better at layer 0 (5.593e-3 vs 5.151e-3): expert-weight rounding
alone is **not sufficient** to explain the gate failure. That does not prove it is irrelevant as one
contributor; all matched arms still fail and the full-stack attribution is unresolved.

**Stage attribution and paired replay.** The D chain vs native starts from bit-identical
`input`/`input_norm`; its qkv projection differs 8.62e-6, attention 2.44e-5, and the propagated `o_proj` /
post-attention residual diverge 1.12e-4 / 1.51e-4 because they consume the drifted attention. The D chain's
routed expert output is 3.69e-3, but that is **not** an A16 dot error. Feeding the already-captured native
stage input to one operator at a time gives (relative L2):

| paired replay on native input | L0 | L7 | L18 |
|---|---|---|---|
| `qkv_projection` | 8.62e-6 | 2.91e-5 | 0 |
| `attention` (native arithmetic) | 3.16e-5 | 3.11e-5 | 2.05e-5 |
| `o_proj`, post-attention norm+add | 0 | 0 | 0 |
| router q/logits/ids/weights | 0 / exact / 9.87e-8 | 0 / exact / 5.28e-8 | 0 / exact / 0 |
| pre-FFN norm 2, expert outputs, combine | 0 | 0 | 0 |
| `h2` norm | 9.33e-5 | 0 | 6.28e-5 |
| pre-FFN norm, dense gate/up/GeGLU/down | 0 / 2.70e-5 / 0 / 3.42e-8 / 0 | 3.05e-5 / 0 / 0 / 0 / 1.49e-6 | 0 / 3.36e-8 / 0 / 0 / 0 |
| `h1`, `mixed`, final norm, final scale | 0 | 3.54e-5 / 0 / 0 / 0 | 0 |

These are local operator replays on the same captured native inputs. At L7 and L18 every tested operator is
bit-identical or within 3.6e-5; that sparse sample does not by itself exclude a local defect at other layers or
positions, nor a norm/reduction contribution. The 30-layer x 7-position replay below is the stronger statement.

**GeGLU contract.** The pinned HF `Gemma4TextMLP`/`Gemma4TextExperts` compute `act_fn(gate) * up` with two
BF16 roundings (the activation tensor, then the product), and the act is ATen's literal
`0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715 x^3)))` in FP32. That differs from the resident
`canonical_math.h::geglu_bf16` in two ways, not one: the resident form evaluates the same function with the
stable `sigmoid(2a)` rearrangement (so it never underflows the `1+tanh` cancellation, while ATen saturates to
exactly zero below `gate ~= -5.05`) and rounds the product once instead of twice. Deterministic consumer-visible
cases (actual installed `Gemma4TextMLP`, not a kernel emulation): `gate=-4.625, up=1.5` gives ATen one-round
`0xb67a` and HF two-round `0xb679`; `gate=-6.0, up=1.5` gives HF two-round `-0.0` while the stable canonical
one-round keeps `0xaf0b`; `gate=-2.375, up=1.5` gives canonical one-round `0xbcfb` and HF two-round `0xbcfc`
(robust product-rounding difference). `tests/models/gemma4/test_gemma4_geglu_rounding.py` asserts both the
actual module and the independent two-round reference; the GPU op fixtures are in `tests/ops/test_geglu.cpp`.
Note that the earlier D' arm used ATen's float `gelu` (the saturating act) with one product rounding, so it was
not the resident canonical boundary; on the captured gates this differs from the resident canonical form by at
most 1.31e-3 locally and is 3.4e-8..4e-8 at most positions.

D' is the **native-matched diagnostic** (one-round GeGLU, canonical RNE combine, exact A16 K64). It improves
L0 (1.678e-3 vs D 1.995e-3) and L7 (1.6292e-2 vs D 1.7637e-2), but L18 is 1.8429e-1 vs D 1.294e-1 and the
logits maximum is 1.5175e-1 vs D 1.2491e-1; the stack is not monotonic because route choices flip. D' still
fails the frozen gate. Router ids are exact at L0 and L7 and differ at L18 (native `[4,105,75,123,40,62,73,100]`
vs D' `[4,105,123,75,40,62,100,93]`), consistent with route-flip amplification. D' therefore does **not**
close a native contract and does **not** establish HF conformance; A remains the actual HF arm and remains
FAILED.

The remaining measured local contributors are qkv/attention reductions (<=3.2e-5), dense reductions (<=3.1e-5)
and the `h2` norm (<=9.4e-5). The retained HF arm also rounds cos/sin to BF16 and casts attention weights to
BF16; native keeps FP32. That is a cross-arithmetic comparison at those boundaries, but it **does not**
establish that the frozen envelope is unattainable or that no engine defect exists. All matched arms B/C/D/D'
still fail; the full-stack attribution is unresolved.

**26B-only HF two-round GeGLU: paired native experiment (2026-12-02).** A 26B-only diagnostic switch now
selects the actual HF boundary at both FFN GeGLU sites through the existing gate/variant templates
(`GegluVariant::kHfTwoRound`, `canon::GateFunction::kGegluTanhTwoRound`, `ScoreOptions::
gemma4_hf_two_round_geglu`, test env `INFERNIX_GEMMA4_26B_GEGLU=two_round`). The default one-round bits of
every 31B/Qwen caller and of the resident 26B path are unchanged; the option is rejected for non-MoE models
and forces an eager prefill. Two native runs used the same artifact, the same eight frozen token ids, the same
positions/KV flags (`first_target=1`, one prefill chunk, no CUDA graph) and the same build; `native-one` is
byte-identical to the retained A evidence. Against the **unchanged** actual-HF reference:

| Native arm | First hidden exceed | Hidden max | Logits max | Argmax |
|---|---|---|---|---|
| one-round (resident) | L7 1.7437e-2 | L18 1.8471e-1 | 1.8945e-1 | 7/7 |
| HF two-round | L8 1.843e-2 | L28 1.8635e-1 | 2.2661e-1 | 6/7 |

The two-round curve is lower at most intermediate layers (L1 6.62e-3 vs 8.68e-3, L7 1.326e-2 vs 1.744e-2,
L18 1.374e-1 vs 1.847e-1) but not at L0 (5.228e-3 vs 5.151e-3), L2-L4, L24, L27 and L28-L29; first exceed moves
L7 -> L8 and the hidden maximum moves L18 -> L28, while the logits maximum and the position-6 argmax (native
108 vs HF 107) get worse. This is **not** a monotone improvement and **not** a gate pass: the frozen 2^-6
envelope still fails. Matching native-arithmetic CPU arms show the same shape: one-round L0 1.678e-3 / L7
1.6292e-2 / max L18 1.8429e-1 / logits 1.5175e-1 / argmax 6/7, and two-round L0 **6.994e-4** (2.4x lower) / L7
1.016e-2 / first exceed L8 / max L28 2.245e-1 / logits 2.1738e-1 / argmax 7/7. The L0 CPU improvement isolates
the boundary: with the exact FP32 represented experts and native attention, the HF two-round act/product
accounts for a large part of the L0 residual, but the native-vs-HF L0 error stays ~5.2e-3 because that
reference arm uses the artifact bank rounded to BF16 (and HF eager BF16 attention/RoPE). So the boundary is a
real contributor, not the whole cause; no quality or conformance claim follows.

The paired replay now covers **all 30 layers x all 7 processed positions** on the captured native stages.
Feeding the captured inputs to the local chain (exact A16 K64 expert projections, dense projections, canonical
GeGLU, canonical RNE combine) reproduces the captured dense `dense_middle` and `expert_outputs` **bit for bit**
(0 of 210 layer-positions differ) on the one-round run. On the two-round run, the independent actual-HF
two-round reference matches the captured dense middle to at most 1.8e-8 relative (nonzero at only the 26 L0
columns, from CUDA-vs-ATen `tanhf` in the `1+tanh` cancellation band) and the expert outputs to 1.6e-8 at one
of 210 positions; the whole expert chain is otherwise bit-identical to the reference, which verifies the new
kernel semantics against the independent reference rather than against itself. The local two-round delta on
the same captured gates is 5.7e-4..6.2e-3 relative in the dense middle (max at L11p0) and 2.3e-3..4.7e-3 in the
expert outputs (first at L0p0), i.e. a real per-layer perturbation that the stack amplifies. Isolated
attention replay (native arithmetic) stays <=9.5e-4 with a 2.6e-5 mean; qkv <=2.0e-4. The router head is the
remaining measured local difference: with the same captured post-attention residual, top-8 *order* differs at
53/210 (one-round capture) and 55/210 (two-round), but only 13 and 7 are *membership* flips. The other 40/48
are pure rank permutations of the same set; with HF weights mapped by expert id, the canonical combine is
bit-identical (rel 0.0), so rank order is not material. Every membership flip is exactly one expert at an
exact top8/9 tie (margin 0.0, 8th/9th logits bit-identical): native picks the lower expert id, HF `topk` picks
the other tied id. Common-expert weights are identical (<=9e-8); the combine changes 0.058..0.258. Selected
logits are bit-identical (1680/1680 one-round, 1678/1680 two-round) and `router_q` is 99.98% BF16-identical,
so this is a tie-policy confound, not a projection/softmax error. The HF arm's BF16 expert-weight
representation is the other remaining contributor. The attention reproduction error measured here is against
the native-arithmetic wrapper, not HF eager's BF16 cos/sin/weights.

A harness defect found during this extension: native global layers (`layer_types == full_attention`, layers
5/11/17/23/29) keep their attention output in the prope-permuted head order, while the HF wrapper's
pre-`o_proj` tensor is unpermuted. The first replay pass compared them directly and reported spurious ~1.0
attention/`o_proj` deltas at exactly those layers; the corrected replay unpermutes (inverse `prope_perm`).
Independent tensor identity at all five layers, p0 and p6: `o_proj(unpermute(attention))` reproduces the
captured native `o_proj` to 0..1.55e-4, the permuted tensor gives 0.996..1.462, and a random 512-permutation
gives 1.328..1.906; the mapping is the 512-unique `prope_perm(512,0.25)`. The pre-fix JSONs are retained.

Independence scope: the router comparison and the two-round boundary check use the actual HF module/ops; the
canonical 30x7 replay is a Python reimplementation of the documented formulas (same arithmetic, not a
different-arithmetic oracle). Its 0/210 exact result means the documented local formulas reproduce the
captured outputs, not that every possible local defect was excluded.

**26B-only GeGLU disposition.** The two-round boundary is now implemented and verified against the actual HF
expression, but it remains **diagnostic/experimental**: it improves the same-arithmetic L0/L7 residual and
changes the hidden curve materially, yet the native-vs-HF gate still fails from L8 with a worse logits maximum
and one argmax flip. It is not promoted to the resident 26B contract.

**HF stable-tie intervention (preregistered diagnostic, original gate unchanged).** The actual HF
`Gemma4TextRouter.forward` was left numerically intact except that exact top-k ties resolve to the lower expert
id (stable descending sort), matching the resident policy. At matched router inputs this makes the selected
ids and order **exactly native at 210/210 layer-positions on both captures** (0 set differences, 0 rank
permutations), so the earlier 13/7 membership flips and 40/48 rank permutations were entirely the tie policy
(PyTorch's unspecified tie order). The full-stack factor against the unchanged native capture does not close:
original repr_bf16 0.1847 max / 0.1895 logits / 7-7, stable repr_bf16 0.1766 / 0.2376 / 5-7; original
repr_fp32 0.2102 / 0.2435 / 6-7, stable repr_fp32 0.2011 / 0.2476 / 6-7. First exceed stays L7/L6. The tie
policy is therefore not sufficient in these factor arms to close the gate, not promoted, and the original
FAILED receipt is untouched. The next single-factor candidate is the HF eager BF16 attention/RoPE boundary
(the remaining measured difference against native) or the HF BF16 expert representation, tested one at a
time.

**HF attention-boundary factor (preregistered diagnostic; original gate unchanged).** Named baseline: actual
HF decoder layer with source BF16 dense/router/norm/attention, exact FP32 represented experts, stable lower-id
tie and actual HF two-round GeGLU, compared to native one-round. Four single-factor attention arms: baseline
(BF16 cos/sin + BF16 P*V weights), `cos` (FP32 angles, rope output BF16, BF16 weights), `weights` (BF16
angles, FP32 softmax/P*V, output BF16), `both`. The baseline HF hidden/logits arrays are byte-identical to the
preserved stable-tie baseline; only report metadata differs. Local attention (30x7, same captured
input_norm/positions, global layers unpermuted): baseline 2.912e-3 mean / 1.179e-2 max, `cos` 2.893e-3 /
1.174e-2, `weights` 2.350e-3 / 1.191e-2, `both` 2.301e-3 / 1.183e-2; position 0 is 2.7e-6 in every arm, but a
one-key query cannot exercise causality, so that is not evidence about the mask or head order (withdrawn
below). Cos/sin rounding is nearly irrelevant locally; the BF16 weight
cast explains ~19% of the mean and ~30% of the global-layer local error. Full-stack: baseline L6 / 0.2011 /
0.2476 / 6-7; `cos` L7 / 0.2488 / 0.2306 / 6-7; `weights` L6 / 0.2254 / 0.2664 / 6-7; `both` L8 / 0.2096 /
0.3790 / 4-7. No factor closes the gate or is monotone. The largest local difference under identical captured
inputs remains sliding-layer attention at L0p6: 1.179e-2 at baseline and 1.183e-2 after both boundaries, while
the GeGLU local delta is 5.7e-4..6.2e-3 and the router tie policy is fully explained. The attention boundary
is not sufficient in these factor arms; no automatic next arm was run. **The open question is resolved: the
L0p6 residual is the HF eager BF16 q.k score boundary, not a native attention defect.**
`tests/models/gemma4/gemma4_26b_attention_isolation.py` stops restarting from `input_norm`: it uses the
captured native `q_norm_rope` Q, rebuilds K from the captured raw `qkv_projection` K rows with the source
k-norm and the native FP32-angle rotation, and rebuilds V from the captured raw V rows (position-0 attention
equals V, and the rebuild is bit-identical there). The Q path validates the reconstruction (raw projection
6.52e-6, native norm+FP32 RoPE 2.27e-5). On those same operands at L0p6: native FP32 attention vs the captured
operator 2.44e-5; FP64 oracle 2.39e-5; installed HF `eager_attention_forward` 1.174e-2; an arm that only
rounds the q.k result to BF16 1.183e-2; HF with q.k kept FP32 2.55e-3. **Metric definition:** with A = HF
eager, R = the same HF expression with q.k kept FP32, and N = the captured native attention, the one-factor
counterfactual reduces the error norm by 1 - ||R-N||/||A-N|| = 78.3% and its square by
1 - (||R-N||/||A-N||)^2 = 95.3%. These are nested-arm counterfactual norm reductions, **not** orthogonal
causal-variance explained and not an additive partition: only the q.k dtype changes, and the 2.55e-3 R-N
residual is consistent with the HF BF16 softmax-weight/P*V cast that the `weights` factor already reduced,
but the two effects are not separated additively. The HF BF16 cos/sin is a separate upstream
boundary (q/k differ by 2.0e-3) but is second-order on the output (swapping the HF-rope K changes 1.176e-2 to
1.174e-2).

**Mask, GQA and position fixtures.** The installed BF16 `create_sliding_window_causal_mask` output equals a
reference inclusive-causal mask at 7 tokens. With the correct mask the native FP32 arm reproduces all seven
captured columns (max 2.44e-5); a no-self mask gives 0.667, a one-future mask 0.139 at p3, and a wrong
q->KV map (h % 8) 1.320, so p0 alone is not used as evidence and the Q head h -> KV head h//2 mapping is
positively exercised. The first non-zero position is p1 (p0 is exact); the first head above 1e-3 is head 0;
the p6 per-head range is 3.0e-4..4.24e-2. Q head h reads KV head h//2 on both sides. The 1024 window is not
binding at 7 tokens; `first=max(0,qpos+1-window)` is source-audited. Spot checks at L1p6, L7p3 and L18p6 pass
the same checks (native-vs-capture 0.0..2.44e-5; the score-only arm reproduces 0.85..1.01 of the HF error).

**Disposition.** No production arithmetic change is justified. A rerun of the unchanged original arm is not
justified: the 1.179e-2 is inside the frozen 2^-6 envelope, the gate failure is stack amplification, and
unchanged code would re-measure the same reference boundary. A fully matched score-FP32 reference with every
other boundary frozen is a different instrument and may justify a rerun once it is defined and preregistered;
it is not approved or run here. HF-eager-BF16 conformance would be a new 26B-only opt-in semantic and needs a
separate contract decision. The full audit, tables and evidence hashes are in the addendum §9.22.

The original failure is preserved: first exceed at layer 7 (A), maximum at layer 18 (A), argmax 7/7. Router
near-ties were the local router difference, but the stable-tie arm shows the policy is not sufficient in these
factor arms; the attention factor arms likewise do not close it. No quality, long-context, or all-30-layer
conformance claim follows.

**Unsupported and unqualified:** MTP/assistant, vision, dynamic host/streamed experts (not the static CPU prefix), FP8/KeyOnly/NVFP4 KV,
prefix-cache numerical claims, all-30-layer reference conformance at the frozen envelope, long context,
throughput and quality. `ExpertShape{2816,704}` and `gate_admitted` GeGLU in the offloaded NVFP4/Qwen routes are still absent;
this route calls the dedicated GPU block and does not relabel those routes.

**Independent native-arithmetic CPU instrument (2026-12-02).** A new, complete Python/NumPy implementation
of the documented 26B text arithmetic
([`tests/models/gemma4/gemma4_26b_native_cpu_instrument.py`](../../tests/models/gemma4/gemma4_26b_native_cpu_instrument.py))
streams one source layer at a time, decodes the q4_g64 bank itself, and implements its own whole
projections, head norm, FP32-angle RoPE (with the global prope transform and its inverse before `o_proj`),
FP32-score/softmax/PV attention, router, exact A16 group fold, dense GeGLU, expert-id-order combine and block
tail. It shares only BF16 round-to-nearest-even, the one-round `geglu_bf16` definition and the storage decoder;
it does not call the engine or the HF decoder. The matched-input budgets pass at the tested points; this is
not HF conformance and not quality. On the captured L0 p6 (sliding) and L5 p6 (global) inputs an independent
FP64 oracle and the instrument reproduce the captured native attention to 2.39e-5 / 0.0 and 0.0 / 0.0 (the
installed HF eager BF16-score path is 1.17e-2 / 2.61e-3), the expert fold is bit-identical for all eight
selected slots, the mask/GQA fixtures and the prope inverse identity pass, and the same-input one-layer
output budget is 2.5e-3/1.9e-3/8.3e-4/7.3e-4/1.7e-3 at five tested layers L0/L3/L5/L8/L18 (not all 30).
The whole 8-token, 7-column, 30-layer run is **not** reproducible at the frozen 2^-6 screen: hidden at the
retained processed column first exceeds at L8 (2.1e-2), maximum L18 (1.56e-1); logits maximum 1.46e-1; 71/210
router selections differ, and the observed flips sit at captured 8th/9th margins of 0 or 1–2 BF16 ulps (a
correlation, not a causal closure). The original HF gate remains **FAILED** and untouched; the new local
matched-input checks pass at the tested points and the new whole-stack screen fails. Removing the HF eager
score-BF16 boundary did not resolve the whole-stack failure (D' already used that path; the FP32-score
instrument still fails). The first mismatch at L3 p6 is residual drift: given the captured native residual
the instrument router reproduces the native query and logits bit-exactly and the native ids, and a
same-native-query replay matches 210/210 with mean logit relative L2 6.34e-6; the first arithmetic divergence
is the linear partial-sum reduction tree (native T≤8 skinny GEMV with a fixed warp butterfly versus the
instrument's BLAS), not the canonical exp. These are isolated fixtures, not a causal closure; no engine
defect is demonstrated here, and no no-defect claim is made. No production default, artifact or conversion
changes; the route stays **experimental**. Whole-stack conformance remains **unresolved**; no new acceptance
is promoted, and because the observed flip margins are 0 or 1–2 BF16 ulps, any future criterion would have to
be preregistered from the observations before a rerun. Evidence is under
`<evidence-dir>/gemma4-26b-text-native-instrument-20261202/`; the addendum §9.23 has the full
table, the L3p6 fixture, the 210-position router replay and caveats.

**L0 qkv ideal check (2026-12-02).** On the captured L0 `input_norm` (bit-identical to the instrument and the
embedding output), the native qkv is within the FP32 reduction theorem bound including the BF16 output
boundary: worst any-order utilization 0.936, worst two-level estimate 0.997, 0 violations over 57,344
elements. Native differs from the correctly rounded BF16 ideal at 5 elements (max 2 BF16 codes; worst 1.625
spacings) and BLAS at 8. The artifact q/k/v bytes are exactly the source BF16 bytes (no transpose or
permutation). An independent Python float32/`math.fma` emulation of the T≤8 skinny lane-chunk + XOR-butterfly
order matches the captured native bit-for-bit on all five worst rows. The FP64 ideal is verified (summation
error bound 1.63e-4 of half a BF16 ulp; `math.fsum` agrees on the changed rows). No root fix is inferred; the
observed first projection-reduction-tree → residual-drift chain is a single fixture and does not prove all
layers. No cancellation fixture was needed because the emulator matched and the native did not violate the
bound.

**Local captured contract grid (2026-12-02).** A separate CPU instrument qualified the resident 26B local
arithmetic on the already captured stage tensors, one operator at a time and without a new whole-stack arm.
It uses independent FP64 oracles (BF16 RNE, RMSNorm, RoPE, attention, linear theorem bound, stable-sigmoid
GeGLU, exact int64 A16 fold) and does not import `text_forward`, `gpu_moe_block`, `moe_reference`,
`host_expert`, the A16 kernels or the HF decoder layer. The tooling addendum §9.24 has the frozen
preregistration and §9.24.1 the full table; the receipt is
`<evidence-dir>/gemma4-26b-text-local-contract-20261202/local-contract-grid.json`
(SHA-256 `4f6e22f7093242046dbd73577a3e40f7e0e1f0c1392cfa57e78219f1eaaa7b4c`). Runtime 62 s CPU.

*Measured and passing.* 30 layers × 7 processed positions: 1,470 norm-output checks (7 norm stages), 210
attention FP64-oracle checks, 210 router chains (selection exact from the captured logits 210/210; zero
FP64-logit flips), 210 dense GeGLU checks, 210 expert-id-order combine checks plus the 1,260 tail checks, 175
sampled `o_proj` row-position checks on sliding layers, and full-row `o_proj` at the 5 global layers × 7
positions (the inverse prope composition reproduces the capture; identity and random permutations fail by
0.996–1.758). Exact-byte identity holds for every layer's q/k/v/o, dense gate/up/down, router
projection/scale/per-expert scale, seven norms and layer scalar, including the global prope row/column/vector
transforms and the absent global value binding (K==V). Storage is BF16-valued where declared; `router_ids` are
valid distinct top-8 ids; `router_weights` are finite FP32. Dense projections were tested on 295 gate / 292 up /
292 down unique rows across the 30 layers (63,065 / 63,068 / 84,188 row-layer units untested), and experts on
the minimum and maximum selected id per layer (60/3,840 expert-layer pairs, 168 selected slots: 167
bit-identical, one within one BF16 ulp). Worst bound utilization was 0.924 (router logits, one BF16 code at a
large logit); all other local gates were at or below 0.553. Negative controls were consumer-visible: no-self
mask 0.667, one-future 0.139, wrong GQA 1.249; the HF two-round GeGLU exceeds the one-round bound at 9/210
sites (max 4.84e-3) and the independent two-round oracle reproduces the retained two-round capture at all 210
sites (max 4.87e-6); reversed exact ties change membership at 30/210 positions; a one-bit weight corruption is
caught by bytes and by the theorem bound. No genuine local bug was proved, so no root fix and no engine,
artifact or default change was made.

*Untested.* Non-sampled dense and sliding `o_proj` rows; 122/128 experts per layer and every expert not
selected at this prefix; 262,137 embedding/head rows per table; positions beyond 7 tokens, the 1,024 sliding
window, incremental decode, cache-on/off equality, long context, GPU/host expert execution, MTP/vision,
streamed/host weights and non-BF16 KV. No full-checkpoint materialization and no full 50 GB rehash.

*Rejected / not promoted.* The local grid does not pass the whole-stack 2^-6 HF gate, does not close native
whole-stack conformance, and is not a reference-conformance or quality claim. The HF two-round GeGLU remains a
diagnostic boundary, not the resident 26B contract; no threshold was relaxed and no "no engine bug" or
"fully qualified" statement is made. The original HF receipt and the native-instrument screen remain
**FAILED**; representative fidelity is pending.

The next packet, if the parent accepts this limited grid, must be preregistered as a representative-fidelity
protocol (held-out prompts, actual attention-produced residuals, separate unchanged-HF and same-arithmetic
native arms, declared stable-tie policy with the 0/1–2-ulp near-tie caveat, retained 2^-6 envelope and
per-stage theorem budgets). It is not a quality score and cannot retroactively pass the old gate.

### Bounded representative-fidelity pilot (2026-12-02)

The preregistered pilot in the tooling repository (`docs/plans/20261202-gemma4-26b-fidelity-pilot.md`)
measures numerical fidelity on four held-out 32-token windows (2 roleplay, 1 post-frontmatter PG-19
prose, 1 IFEval prompt text), scoring the last eight teacher-forced next-token targets per window (32
full-vocabulary rows). It is not a quality score, not an HF-conformance pass/fail, and it does not
rewrite the original failures.

Arms: **S** = the actual installed `Gemma4TextDecoderLayer.forward` streamed one layer at a time with
source BF16 dense/router/norm/attention/embedding/head and the checkpoint's BF16 experts; **R** = the
same actual HF layer with the artifact `gemma4_expert_rs_k64_v1` q4_g64 bank dequantized to BF16; **N**
= the resident native 26B route on the q4_g64 artifact with explicit BF16 K+V, BF16 QK, BF16 logits
and MTP off. The new test-only producer is
[`tests/models/gemma4/gemma4_26b_hf_fidelity_rows.py`](../../tests/models/gemma4/gemma4_26b_hf_fidelity_rows.py);
no production loader, recipe, Program or kernel changed.

All three producers' one-window `rp-a` rows are byte-identical to the first eight rows of the full
four-window run. Every row is finite, no entry is positive and the maximum FP64 mass error is
`1.32e-7` (frozen gate `1e-6`); no raw KL is negative. Full-vocabulary F32 natural-log rows were read
by the existing `common_fidelity.py` reader (FP64 KL(ref||cand), NLL ratio, top-1) with no softmax,
renormalization, clamp, top-K mask or row filter.

| Pair (32 rows) | mean KL | ref NLL | cand NLL | PPL ratio | top-1 dis. |
|---|---:|---:|---:|---:|---:|
| **S vs N** | **0.8226** | 8.9789 | 8.8113 | 0.8457 | 11/32 |
| S vs R | 0.9047 | 8.9789 | 8.8189 | 0.8521 | 10/32 |
| R vs N | 0.5411 | 8.8189 | 8.8113 | 0.9924 | 8/32 |

Per-window S-vs-N KL: rp-a 0.1795, rp-b 0.6564, prose 1.0291, instruction 1.4252. The source-HF mean
NLL is not lower than the native mean NLL on this sample; that is a 32-target numerical observation,
not a quality or quantization-preference result. KL is not a distance, so the three pairs are reported
separately and no codec-only or arithmetic-only subtraction is made. Cost: 20.24 s GPU in two serial
leases (minimum free RAM 43.4/44.1 GiB), about 350 s HF CPU, and 126,025,018 B of retained evidence; no
full checkpoint materialization and no full source rehash.

**Still not proved:** generated text, instruction following, roleplay preference, capability, long
context, MTP/assistant, vision, host/streamed experts, incremental decode, cache-on/off equality,
sampling or human quality. N = 4 windows / 32 positions is exploratory: no population interval or
significance test is claimed, and no threshold turns this into a pass. The original 2^-6 HF receipt and
the independent native-instrument screen remain **FAILED**; the resident 26B text route remains
**experimental runnable**. Evidence:
`<evidence-dir>/gemma4-26b-fidelity-pilot-20261202/` (`manifest.json` SHA-256
`067db49e1f82af046a8d50e783c2a98da52e1421efa37bb64693333804c4c8b2`).

### Incremental decode and prefix reuse on the frozen pilot windows (2026-12-02)

This is a native scheduler/arithmetic qualification, not a new fidelity campaign: no HF CPU rerun, no new
corpus, and no quality or conformance claim. It uses the four frozen pilot windows' exact input ids and
eight frozen target ids, the inherited q4_g64 artifact, explicit BF16 K+V, BF16 QK, BF16 logits and MTP off.
The test is
[`tests/models/gemma4/test_gemma4_26b_decode_cache_real.cpp`](../../tests/models/gemma4/test_gemma4_26b_decode_cache_real.cpp),
registered as `infernix_gemma4_26b_decode_cache_real_test`; the matrix inputs are the frozen ids copied to
`<evidence-dir>/gemma4-26b-decode-cache-20261202/matrix-inputs.tsv`
(SHA-256 `2cedfec3752b4b6192999bdff63955c9aa853366169f0a40c929442490ff5697`).

**The pilot route is reproduced exactly.** The batched arm is the actual `Program::causal_score` path used
by the pilot producer (tokens `[0,32)`, `first_target=24`, eight scored positions, chunk 1024). Its raw BF16
logits, passed through the producer's own log-softmax order (FP32 peak, FP64 sum, one narrowing), are
**bit-identical to all 32 rows** of `rows/native-full.nklref`: 0 differing F32 elements, `32/32` top-1,
maximum row-mass error `5.85e-8` on both sides. This binds the matrix to the frozen ids, positions, targets
and batch schedule; it is not a new HF comparison.

**Cache state is exact when the arithmetic schedule matches.** The serving Program used prefill chunk 16 and
the reproducible (no free-cache-resume) route, so a restored request's remaining prefill calls have the same
widths and positions as the cold run's calls. Cold, restored and cache-clear requests were scored through the
public Program decode path with forced single-token continuation (a one-token sampler mask per step). No
free-running generation or unconstrained sampler choice was exercised: the only emitted tokens are the
frozen continuation ids, used as teacher-forced inputs.

| Cell | Rows | Cold vs restored | Cold vs cache-clear | Restore counter (image reservation + blocks) |
|---|---:|---|---|---|
| four frozen windows, 24-token prompt + 8 forced tokens | 8 each | **bit-identical 8/8** (max abs 0) | **bit-identical 8/8** | frontier 16; 1 snapshot hit; 1 Host image restore; 210,821,376 B |
| derived boundary 1023 | 4 | **bit-identical 4/4** | **bit-identical 4/4** | frontier 896; 1 snapshot hit; 1 image + 14 block restores; 227,860,736 B |
| derived boundary 1024 | 4 | **bit-identical 4/4** | **bit-identical 4/4** | frontier 896; 1 snapshot hit; 1 image + 14 block restores; 227,860,736 B |
| derived boundary 1025 | 4 | **bit-identical 4/4** | **bit-identical 4/4** | frontier 1024; 1 snapshot hit; 1 image + 16 block restores; 230,482,176 B |

The warm request's source candidate carried `reused_tokens` 16 (short) or 896/896/1024 (boundary) and
`reuse_path` `HybridSnapshot`; the cold and cache-clear runs recorded zero reused tokens, zero snapshot hits
and zero restore bytes. The changed-prefix negative control (one token changed inside the 16-token shared
prefix) missed the cached snapshot, then hit its own new snapshot and was bit-identical to its cold run
(8/8 rows). This is a restore receipt plus teacher-forced continuation equality, not prompt counting; the
image byte figures below are reservation/accounting bytes, not wire bytes (see Cost and admission).

**Different schedules differ numerically; this is a fidelity risk.** The same eight positions were scored by the batched route, the
incremental causal-score route, and the serving cold route (chunk 16). These are different GEMM trees and head
tilings; bit identity is neither expected nor preregistered across them.

| Frozen window | batched vs incremental mean KL / max abs / top-1 | cache-cold vs batched | cache-cold vs incremental | aligned-batch vs incremental |
|---|---:|---:|---:|---:|
| rp-a | 0.01231 / 2.656 / 8/8 | 0.02727 / 3.297 / 7/8 | 0.01891 / 3.918 / 7/8 | **bit-identical 8/8** |
| rp-b | 0.30003 / 9.344 / 8/8 | 0.16779 / 9.0 / 8/8 | 0.03265 / 5.316 / 8/8 | **bit-identical 8/8** |
| prose | 0.14949 / 7.688 / 4/8 | 0.21385 / 7.438 / 6/8 | 0.28969 / 8.078 / 4/8 | **bit-identical 8/8** |
| instruction | 0.27199 / 10.449 / 5/8 | 0.23891 / 7.109 / 6/8 | 0.35557 / 11.531 / 5/8 | **bit-identical 8/8** |

The aligned-batch control uses the same 24-token prefill call and single-token steps as the incremental
route (chunk 1024) and is bit-identical to it on every window. That removes the prefill-partition difference
from *this comparison*; it does **not** prove a broad "not a cache defect" statement for every alternative
partition, and it does not attribute the residual to head tiling versus FFN/attention reduction (no stage
capture was taken). It is a repeat/path control, not a per-stage proof. The large rows are a material
schedule-sensitive fidelity risk, not a benign detail: rp-b's batched-vs-incremental mean KL `0.300` and
instruction `0.272` are not small, and the native distribution at the same frozen positions depends on the
prefill partition. They are not evidence of a cache bug, but they may matter for roleplay/instruction
fidelity and must not be dismissed as "just different GEMMs" without local stage evidence. The tested
statement is limited to: no state bug was found in these same-schedule restore cells.
At the derived boundary, batched vs cache-cold mean KL is `8.97e-6` / `1.35e-6` / `4.71e-7`, max abs
`3.19` / `1.50` / `1.44`, top-1 `4/4`, while incremental vs cache-cold is bit-identical `4/4` in all three
cells. Router near-ties can amplify a schedule-arithmetic difference; no global bit-identity or quality
claim follows.

**Cause of that difference, measured (2026-12-02).** Per-layer stage capture at positions 23, 27 and 30
(addendum §9.29) now attributes it. At position 23 the two arms both run a ≥24-column call, so the dense
projections (column-invariant chain kernel, 9..64 columns) and the router (one CTA per column, ascending
fold) are the same route: L0 `qkv_projection`, `q_norm_rope` and `attention` are **bit-identical**, and the
first difference is `attention` at L1–L3 with maximum absolute one BF16 ulp on identical (q, K, V). The
attention context-split count is a function of `tokens * kv_heads` (1 vs 2 splits on the 16-KV-head sliding
layers, 6 vs 8 on the 4-KV-head global layers), so the FP32 partial-sum merge differs and the BF16 store
rounds a few elements differently. At the one-column positions the skinny (1..8) versus chain (9..64) dense
routes add a further seed, but it is at or below the attention seed at the same layer (1.4–20× smaller; L0
`qkv` relative L2 ≤ 8.7e-6). The divergence then
grows geometrically (4e-3 at L1 to 0.04–0.17 at L29) and every one of 84 top-8 set flips is margin-limited
(the 8th/9th margin is at or below the largest router-logit difference over the 16 candidates); the flipped
expert's weight×output term is 31–100 % (median 76 %) of that layer's combined-MoE difference. The
chunk-24-versus-incremental control is bit-identical on all 30 layers, so this is not a cache, ring, prope
or position defect. Bound for serving: within one schedule the engine is deterministic and same-width paths
are bit-identical; across schedules the measured distribution is the bound (mean KL 0.012–0.300,
per-position up to 1.58, top-1 8/8 on rp-a/rp-b and 5/8 on instruction at these positions). Prefill and
decode must not be mixed inside one quality measurement, and MTP verification (d+1 columns in one call) must
be compared against same-width columns, not against one-column plain decode; winner drift is expected only
at margin-limited ties. This is not a quality qualification, and the head's own width contribution is not
separately measured.

**Cost and admission.** The restore counter reports 210,821,376 B for a 16-token prefix and 227.9/230.5 MB
for the ~1024-token boundary, but these are **reservation/accounting bytes, not wire bytes or latency**:
the 26B state image reserves one full `W-1` (1023-token) sliding-ring window per sliding layer (25 layers,
BF16 K+V), so its `image_bytes` is ~201 MiB independent of the frontier; the scatter copies only
`[image_start, frontier)` (about 3.3 MB at 16 tokens from the layer/token geometry, derived not measured).
The block-record portions are per-block. The counter is therefore not evidence that 210.8 MB moved, and it
does not establish cost amortization.

At the Engine level, Gemma4 generation's prefix cache is **enabled by default when a Host tier resolves**
(`ContextCacheOptions::enabled`; `--host-context-mib 0` disables it). The 26B artifact has no named
launcher/serve preset or default public frontend, but it is loadable by the normal explicit artifact path;
this matrix used a dedicated test Program with explicit chunk/host settings. The follow-up generated
multi-turn packet below does establish the actual Engine default: with `ContextCacheOptions` defaults and
one explicit Host tier, a first request missed and an identical repeat restored 106 prompt tokens; the serve
default is the same (enabled, automatic tier), the one-shot CLI disables it, there is no named 26B launcher
preset, and `Engine::plan` does not report the Gemma4 Host tier. The scoring route never binds the cache, and
persistence is refused (`attach_prefix_cache_file`; the test asserts that refusal). "Test-only" in this
packet means the dedicated harness, not an Engine-wide off switch.

GPU cost for the whole matrix was 47.40 s in one wrapper lease (minimum free RAM 39.67 GiB), with
140,599,131 B of retained evidence over 45 files. The next step is not a broader benchmark: first answer
default admission and measure cold-vs-warm **wall** cost amortization (bytes are not latency), then run a
bounded multi-turn serving check with explicit shared prefixes. Arbitrary-frontier/free-cache-resume
restore, sampling, longer contexts and multi-turn reuse remain untested.

**Retained.** The original whole-prefix 2^-6 HF gate and the independent native-instrument screen remain
**FAILED**, and the pilot's `KL(S||N) 0.8226`, `KL(S||R) 0.9047`, `KL(R||N) 0.5411` are unchanged and not
reinterpreted. This section adds a scheduler/state check only. Evidence:
`<evidence-dir>/gemma4-26b-decode-cache-20261202/`; `summary.json` SHA-256
`dc236b66235c1eaf1c0579121036bb2830bd08f3cc8176b2edb144695b553989`, `manifest.json` SHA-256
`fb87105458b26f542506e438fa64e8b1a385f472c469e6d230392c672d35bd0b`.

### Actual generated multi-turn text and prefix-cache path (2026-12-02)

This is the first **free-running generated** coverage for the 26B text route. The prior packet emitted only
frozen teacher-forced ids; here the public Program and Engine paths sample real replies with the artifact's own
chat template and tokenizer, greedy sampling (`temperature 0`, `top_k 20`, `top_p 1`), thinking off, MTP off,
and at most 64 accepted tokens per turn. It is a scheduler/state and semantic-health check, **not** a quality,
instruction-following, roleplay-preference or benchmark result: N = 2 fixtures and no population inference.

**Fixtures, predeclared before the run.** `<evidence-dir>/gemma4-26b-multiturn-20261202/fixtures.tsv`
(SHA-256 `e6cbd6b4eaa623f80bd8bf54a576b4e879bdd8fb1d718c9eadd76987c5e869cb`) holds two three-turn fixtures:
`keeper-dawn` (roleplay/prose, a short scene in three user turns) and `kettle-order` (instruction/order
follow-up: list three steps, reverse them, rewrite one). Each fixture's assistant turns are its own first-pass
greedy replies, frozen and replayed; the user texts, the turn order, the cap and the decoding settings were
frozen in the test before the run. The exact test is
[`tests/models/gemma4/test_gemma4_26b_multiturn_real.cpp`](../../tests/models/gemma4/test_gemma4_26b_multiturn_real.cpp)
(SHA-256 `602676ed71fca9e7a120d62fe7ca8e1a7f68bfaeb15e51772d3993aabd9cc405`). No production loader, recipe,
Program default, cache policy, launcher or kernel changed; this is a dedicated test Program plus one Engine
control.

**Lanes (identical frozen histories).** All lanes render the same history with the real template and must produce
the same prompt token ids and rendered-text hash (FNV-1a bookkeeping over the exact prompt ids and rendered
bytes, recorded in `prompts.jsonl`; not a cryptographic template identity).

* **A (first pass)** — a fresh cache-on Program, prefill chunk 64, reproducible route (`free_cache_resume` off),
  explicit BF16 K+V, BF16 QK, BF16 logits. Turn 0 is a cold miss; later turns legitimately reuse the conversation
  prefix. A's replies are frozen for every other lane.
* **B (warm replay)** — the same Program and the same frozen histories again.
* **C (cache-clear)** — a new Program with the same options and an empty cache.
* **D (cache off)** — a Program with `prefix_cache=false`, so every turn is a full prefill.
* **B-late** — a targeted second replay of one anomalous history (see the prompt-end grid note).

The golden lines must be bit-identical: B vs A and C vs A at **every** predicting position and in generated
tokens. D's prefill partition differs in general, so its gate is generated-token equality; its full-row
comparison is reported, not required. Any divergence would be diagnosed by first position/vocabulary, prompt
ids, rendered hash and prefill widths, never relaxed.

**Receipts and equality.** Each turn's prompt, generated count, stop reason, warm restore frontier, charged
counter, and the derived scatter estimate:

| Fixture | Turn | Prompt | Generated | Finish | Warm frontier / reused | Charged (image + blocks) | Derived scatter |
|---|---:|---:|---:|---|---:|---:|---:|
| keeper-dawn | 0 | 107 | 64 | output cap | 64 / 64 | 210,821,376 B | 13,107,200 B |
| keeper-dawn | 1 | 245 | 64 | output cap | 192 / 192 | 213,442,816 B | 39,321,600 B |
| keeper-dawn | 2 | 376 | 64 | stop token (64th) | 320 / 320 | 216,064,256 B | 65,536,000 B |
| kettle-order | 0 | 104 | 31 | stop token | 64 / 64 | 210,821,376 B | 13,107,200 B |
| kettle-order | 1 | 192 | 31 | stop token | **64 / 64** (see below) | 210,821,376 B | 13,107,200 B |
| kettle-order | 2 | 267 | 9 | stop token | 256 / 256 | 214,753,536 B | 52,428,800 B |

Every warm receipt carried `reuse_path=HybridSnapshot`, a snapshot hit, one Host image restore and 1/3/5/1/1/4
block restores; cold/first-pass and cache-off requests recorded zero reused tokens, zero snapshot hits and zero
restore bytes. Full-vocabulary rows were **bit-identical** for A vs B and A vs C at all `64/64/64/31/31/9`
predicting positions of the six turns (the retained raw subset keeps four rows per request and also matches
4/4). The cache-off lane D's greedy tokens were equal in all six turns, and in this aligned schedule its full
rows were also observed bit-identical (`0` differing positions, max abs `0`) — an observation, not a
preregistered gate. Content was non-empty on every request; thinking produced zero reasoning tokens; `keeper-dawn` generated 64
tokens on all three turns (turn 2's 64th accepted token was the stop token) and `kettle-order` stopped naturally
at `stop_token` on all three turns (31/31/9 tokens). That is
non-emptiness/stop-policy health, not a quality judgment.

**Prompt-end grid frontier (diagnosed, not relaxed).** `kettle-order` turn 1 has a 192-token prompt — a whole
number of 64-token chunks — and its first pass restored only 64. Counters for that request show one new tap,
`taps_skipped=0`, an image write of 210,821,376 B; a second replay after the request (`B-late`), when the capture
had certainly landed, still quoted 64. The cause is the matcher's frontier bound, not a race or a failed restore:
`PrefixCacheIndex::match` caps candidates at `prompt_tokens - 1`, so a snapshot at the full prompt end can never be
offered; the tap planner's only accepted tap for this prompt (the generation opener near the end) is realized at
that final call. The warm replay therefore starts at the same 64-token frontier as the first pass and recomputes
`[64,192)` with the same call widths, which is why rows and tokens stay bit-identical. The evidence-backed next
step, if the operator wants the last chunk amortized, is a **Flexible tap at the deepest pre-final grid boundary**
when the prompt ends on the grid, measured by wall time before any default change. No tap, cache or admission
policy was changed in this packet.

**Wall cost (one run, not a benchmark).** TTFT and total request wall for the same frozen history:

| Fixture/turn | A first-pass TTFT / total | B warm TTFT / total | D cache-off TTFT / total |
|---|---:|---:|---:|
| keeper-dawn/0 | 0.410 / 2.354 s | 0.115 / 2.061 s | 0.261 / 2.240 s |
| keeper-dawn/1 | 0.433 / 2.382 s | 0.136 / 2.084 s | 0.578 / 2.528 s |
| keeper-dawn/2 | 0.441 / 2.394 s | 0.142 / 2.095 s | 0.887 / 2.841 s |
| kettle-order/0 | 0.257 / 1.185 s | 0.110 / 1.039 s | 0.255 / 1.184 s |
| kettle-order/1 | 0.306 / 1.234 s | 0.306 / 1.236 s | 0.453 / 1.383 s |
| kettle-order/2 | 0.502 / 0.751 s | 0.057 / 0.305 s | 0.651 / 0.898 s |

The restore moves TTFT (prefill) work, not decode; the 64-token `keeper-dawn` replies are decode-dominated
(about 1.94 s of decode in every lane), so their total barely improves even when TTFT drops from 0.41 to 0.11 s.
`kettle-order` turn 1 shows no gain because the frontier stayed at 64 (note above); turn 2 gains 0.45 s of TTFT.
These are single-sample wall stages for N = 2, not throughput or latency generalization.

**Admission and defaults (correction to the earlier scope).** The Engine's `ContextCacheOptions` default is
`enabled=true`; with one explicit 1 GiB Host tier, a real `Engine::generate` pair on `keeper-dawn` turn 0
finished its first request with 0 reused prompt tokens and the identical repeat with **106**, both with non-empty
content. The serve binary leaves those defaults alone (automatic Host tier); the one-shot CLI explicitly disables
the cache for its single request; there is no named 26B launcher preset. `Engine::plan` does not populate
`ram.host_context_bytes` for Gemma4 — `construct_gemma4` resolves the automatic tier into the Engine options — so
an unset plan field must not be read as "cache off." `attach_prefix_cache_file` still refuses persistence. The
earlier packet's "test-only" wording therefore scoped the dedicated harness, not a runtime off switch.

**Byte accounting (correction).** `host_restore_bytes` is the cache's **charged image reservation plus whole
block records**, not transferred bytes: the 26B image reserves one full 1023-token sliding-ring window per
sliding layer (25 layers, BF16 K+V), so it charges ~201 MiB whatever the frontier. The separate
`scatter_bytes_derived` column above estimates the actual `[window_start, frontier)` ring scatter from the
layout (204,800 B/token; 13.1 MB at 64, 65.5 MB at 320); it is derived, not measured. Neither figure is latency,
bandwidth or an admission signal, and no optimization follows from bytes alone.

**Cost and retained evidence.** The matrix ran in 63.42 s in one wrapper lease (exit 0, minimum free RAM
35.50 GiB). Evidence: `<evidence-dir>/gemma4-26b-multiturn-20261202/` (52,618,470 B over 32 files;
`summary.json` SHA-256 `0b51add148e2c56e6418ab84f35706699d377658c829e589013c5d5ed1f32d6d`, `manifest.json`
SHA-256 `491a28d3f236f99fadcce906f49caeaccfefccb96dc2bc248203d3bd458f52d1`). The artifact is the inherited
18,803,388,674 B q4_g64 text artifact (`333828275827cb530b909a4c6e47d2c78cef8cb8dad41d482e6a2d0473638d5f`),
read-only; no new artifact, no full rehash.

**Retained.** The original whole-prefix `2^-6` HF gate and the independent native-instrument screen remain
**FAILED**, and the pilot's `KL(S||N) 0.8226`, `KL(S||R) 0.9047`, `KL(R||N) 0.5411` are unchanged and not
reinterpreted. This section adds generated-text/scheduler coverage on two fixtures only. Non-greedy sampling,
long context, arbitrary-frontier/free-cache-resume restore, MTP/assistant, vision, dynamic host/streamed experts (not the static CPU prefix) and human
or model-judged quality remain unmeasured; nothing here is a benchmark or a capability claim.

## Images in the language model (vision slice V4)

With `--vision` and an artifact carrying the `vision` component, a prompt's images reach the text forward as follows
(design `docs/plans/20261209-gemma4-vision-design.md` §1.3, §1.5, §4.5, §6.6/§6.7):

- **Rows.** The frontend expands each image to `<|image>` + `soft_tokens x <|image|>` + `<image|>` and keeps the prepared
  patches (`PromptMedia`). Before a prefill call that holds an image span, `ProgramImpl::prepare_images` runs the tower
  (`vision_encode`, resident or streamed from pinned RAM) into one `[hidden, prefill_chunk]` BF16 buffer and
  `gemma4_layers` copies the rows over the placeholder embeddings **as they are**: the vision rows bypass the
  `sqrt(hidden)` scale the token table carries. The call runs eagerly (spans are per-call kernel parameters no captured
  graph holds); decode, MTP rounds and drafting never see an image (the drafter reads the target's KV).
- **Mask.** Sliding layers see a span bidirectionally (`Gemma4AttentionSpans`, the window clause kept:
  `p < j < min(span_end, p + window)`), global layers stay causal, prefill only: HF `create_masks_for_vision_model`
  (`AND(sliding_window, OR(causal, blockwise))`). One tensor-core kernel serves the BF16 and the FP8 ring
  (`gemma4_attention_mma.cu`, template parameter `Spans`; calls without spans compile to the unchanged kernel). A call
  holding a span takes the tensor-core kernel whatever its width: an image can be narrower than 64 soft tokens (the
  budget bounds it from above), and only that kernel carries the mask. A row's output does not depend on its call:
  the online softmax of the sliding kernel keeps a row's state exactly (`alpha` = 1) through key tiles in which the
  row sees nothing, so which tiles a row walks (the union over its 64-row tile's rows, counted from the call's first
  row) no longer moves its bits; the op test `gemma4_attention` checks rows against calls starting at other offsets and
  against span-free calls. The global D=512 kernel still splits each tile's keys by the tile's range, so it is
  invariant only for calls starting on the 64-row grid, which the scheduler keeps (below).
- **Chunk invariance of image prompts.** The D256 sliding kernel forces `alpha = 1` when a row sees no keys in a
  tile, avoiding an online-softmax rounding residual that otherwise depends on the tile walk. `whole_span_call_end`
  keeps span calls on 64-row boundaries (below). The remaining 26B width dependence was in dense FP8 projections:
  the clustered `prefill_k_split` schedule (for example, the 2816-wide `o_proj` at calls up to 384 columns) changes a
  reduction's order with call width, including on text prompts. `--gemma4-fp8-prefill-split-k off` (default) uses the
  non-clustered route; `on` restores the prior clustered K-split schedule.
- **Whole spans.** `whole_span_call_end` (`program/image_spans.h`) moves a prefill call's end before a span it would
  split (or extends a call that must hold a span over it); a call never holds more than 64 spans, and a final tail
  shorter than one 64-row tile is absorbed when needed. The kernels tile a call's query rows by 64 from its first row
  and size key ranges (and the D=512 context split) per tile, so a row's bits depend on its tile mates; call ends
  therefore stay on absolute multiples of 64 where the plan, chunk and neighbouring spans allow (cut at the tile
  boundary before a span, extend to the boundary after it), so every chunking tiles a row alike. The frontend refuses
  a budget that does not fit the chunk. A call that starts inside a span is a bug (`std::logic_error`).
- **Identity.** Each image has a content key (grid + every patch word, `vision_image_key`). `PromptMedia::block_extra`
  chains the keys of the images that begin before a 64-token block's end into the block's prefix-cache extra key (and
  hash), so two prompts with the same placeholder ids but different images never share a block; the lane-resident
  state (`resident.media`) and snapshot restore compare images too, and no state is restored from inside a span.
- **Scoring.** `Engine::score_prompt` scores a prepared prompt (a Gemma image prompt keeps its images); `score_tokens`
  remains the text entry. `tools/eval/gemma4_vision_logit_reference.py` / `..._logit_compare.py` are the HF parity
  instrument for it.
- **Offloaded tower.** With `--vision-offload on` (or `auto` resolving to it) the load binds every tower tensor
  `HostPinned` (`bind_vision`): the weights are read from the artifact into the model's pinned host block and are never
  uploaded, so the device holds no tower copy (~594 MiB Q8 less in `gpu weights used`). `VisionOffloadedTower` resolves
  each extent to its pinned host bytes (the weights address the block's mapped alias) and streams them through a staging
  window (prelude, merger, two layer slots; `vision_staging_bytes`, 89.5 MiB for the Q8 tower) that the plan charges
  with the encode workspace and soft-token rows; the resident tower is charged only through the weights. Every upload
  is a byte copy, so the rows are bit-identical to the resident encode.
