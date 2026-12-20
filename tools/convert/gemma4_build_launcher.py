"""Windows launcher for `infernix-serve` on a Gemma 4 31B artifact, the server binary search, and binary checks.

The default `ServeProfile` is the operator roleplay profile: 131,072 context (alias `131k`), FP8 global KV and
sliding K/V storage, FP8 attention QK, one lane, `--prefill-chunk auto`, MTP with adaptive drafting (`--draft-tokens 3
--spec-min-p 0.9`, a round stops at the first draft whose raw probability is <= 0.9; operator-approved for every dense
profile) when the artifact carries the assistant, BF16-rounded logits, a
host-only prefix cache (no device snapshot slots, 8192 MiB host context), any model name accepted, listening on
`0.0.0.0:8001`. Every field can be changed; `--gemma4-qk bf16` omits the QK flag so the
engine default applies without changing ring storage. Omitted ring storage follows global KV, except the
`q5-quality` fidelity profile, which pins BF16 storage; an explicit ring always wins. A launcher generated for an
existing mixed Q4/Q5 artifact with `--profile` omitted selects `q5-quality` but keeps the ring following global KV
(FP8 with FP8 globals): at class B the BF16 ring costs mixed-A about 13k tokens (`artifact_profile`).
A launcher generated for a Gemma 4 26B-A4B artifact with `--profile` omitted selects `dc26b-general` (operator
decision 2026-12-07): 262,144 context, FP8 global KV and the BF16 sliding ring; `dc26b-rp-quality` keeps the 131,072
roleplay default with the same ring; `dc26b-24gb` stores 262,144 with key-only global FP8 KV and the BF16 ring;
`dc26b-16gb` keeps key-only global FP8 KV and the smaller FP8 ring, auto-fits its context, and runs the dynamic
expert-frame tier (`--gemma4-offload-frames --gemma4-prefill-cold`, eager with `--no-cuda-graph`) with the token
embedding in pinned host RAM. Chunk 2048 is the adopted 26B plan (operator 2026-12-09); the 24 GB tier takes it at
every context and enables embedding-host above 131,072 to restore startup margin (operator 2026-12-10). The 16 GB tier
keeps 2048 at every context with automatic cold-expert selection; explicit settings still win. The resident 26B
profiles (`dc26b-general`, `dc26b-rp-quality`, `dc26b-24gb`) default to adaptive MTP (`--draft-tokens 6 --spec-min-p
0.9`, operator-approved, qualified on the resident CUDA-graph route); `dc26b-16gb` (expert frames) keeps MTP d2, and
`--draft-tokens 2` restores the fixed d2 on every 26B profile; `memory-16gb` stays d1 where adaptive does not apply.
This module imports nothing from the other `gemma4_build*` modules.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
import glob
import mmap
import os
from pathlib import Path
import re

SERVER_NAME = "infernix-serve"
PERPLEXITY_NAME = "infernix-perplexity"
DEFAULT_CONTEXT = 131072
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8001
SERVER_DEFAULT_HOST = "127.0.0.1"  # what infernix-serve binds when a launcher passes no --host
SERVER_DEFAULT_PORT = 8080
KV_DTYPES = ("fp8", "bf16")
MODEL_MATCHES = ("any", "exact")  # "any" emits --any-model-name; "exact" emits nothing (the server default)
DEFAULT_MODEL_MATCH = "any"
GEMMA4_QKS = ("bf16", "fp8")
DEFAULT_GEMMA4_QK = "fp8"
DEFAULT_PREFILL_CHUNK = "auto"
LOGITS_DTYPES = ("bf16", "fp32")
DEFAULT_LOGITS_DTYPE = "bf16"
DEFAULT_DRAFT_TOKENS = "2"
DEFAULT_HOST_CONTEXT_MIB = 8192
DEFAULT_VRAM_HEADROOM_MIB = 1024
SMALL_VRAM_HEADROOM_MIB = 64  # memory-16gb default; any value >= 0 (docs/weight-conversion.md, 16 GB profile)
SERVE_PROFILES = ("default", "memory-16gb", "q5-quality", "q5-long-context", "cm2-32gb", "cm2-24gb",
                  "dc26b-general", "dc26b-rp-quality", "dc26b-24gb", "dc26b-16gb")
# Adaptive MTP drafting (engine: --spec mtp --draft-tokens N --spec-min-p 0.9): the default of every dense 31B profile
# (N = 3, operator approval; raw p<=0.9 keeps the crossing token; speed evidence is the 32 GB C-M2 only, 24 and 16 GB
# are ballast simulations) and of the resident 26B profiles (N = 6). Each profile has exactly one qualified pair; any
# other pair is refused. dc26b-16gb runs expert frames, which the cut is not qualified on, so it keeps fixed d2.
DENSE_ADAPTIVE_DRAFT_TOKENS = "3"
ADAPTIVE_DRAFT_TOKENS = "6"
ADAPTIVE_SPEC_MIN_P = "0.9"
DC26B_ADAPTIVE_PROFILES = ("dc26b-general", "dc26b-rp-quality", "dc26b-24gb")
DENSE_ADAPTIVE_PROFILES = ("default", "memory-16gb", "q5-quality", "q5-long-context", "cm2-32gb", "cm2-24gb")


def adaptive_draft_tokens(profile: str) -> str | None:
    """The one qualified adaptive depth of a profile (its floor is ADAPTIVE_SPEC_MIN_P); None: no adaptive pair."""
    if profile in DC26B_ADAPTIVE_PROFILES:
        return ADAPTIVE_DRAFT_TOKENS
    return DENSE_ADAPTIVE_DRAFT_TOKENS if profile in DENSE_ADAPTIVE_PROFILES else None


# DC 26B-A4B (Dark Craving v3.0) profiles: the operator's 2026-12-07 launcher-default decision after
# docs/plans/20261207-dc-26b-kv-levers.md (ledger DC12). FP8 global KV is the default on every tier (measured
# short KL 0.0034 general / 0.0033 roleplay / 0.0033 fresh-RP against BF16 KV). The BF16 sliding ring is the default
# on every tier but 16 GB (dc26b-general, dc26b-rp-quality, dc26b-24gb): its measured FP8 cost is 0.0096 / 0.0065 /
# 0.0066 (65k roleplay 0.0072) against a ring that saves only ~70-150 MiB on the 26B and no prompt speed at 131k, so
# the FP8 ring is a 16 GB space choice only and --gemma4-sliding-kv fp8 restores it (roleplay keeps the q5-quality-style
# pin; general and 24 GB measured no capacity loss). dc26b-24gb and dc26b-16gb store key-only global FP8 KV
# (measured 0.0039 / 0.0032 / 0.0033, never worse than ordinary FP8; --no-gemma4-key-only-kv restores ordinary
# K/V). The general tier asks for the artifact's 262,144-token ceiling (all five measured KV arms reached it on the
# 32 GB card); roleplay keeps 131,072 with 262,144 as the --context opt-in; 16 GB auto-fits context because the
# ceiling cannot fit there (24 GB reaches 262,144 with key-only, measured emulated). MTP d2 is the fixed 26B depth
# (operator 2026-12-11, ledger DC30; dc26b-16gb keeps it, the resident profiles default to adaptive 6/0.9 above); an
# explicit --draft-tokens 1 restores the d1 control. Chunk 2048 is the adopted 32 GB plan (operator 2026-12-09): the Dec-3 chunk-2048 id
# divergence was the partial-chunk tail bug fixed in 5c6d02b3, and greedy ids are now identical to chunk 512
# (docs/plans/20261209-dc26b-chunk-fit-vision.md); the 24 GB tier takes chunk 2048 at every context and uses
# `--embedding-host` above 131,072 to preserve its VRAM margin (operator 2026-12-10; docs/plans/
# 20261209-dc26b-offload-vs-chunk.md, DC22). The 16 GB tier takes chunk 2048 at every context and lets the engine
# pick the cold level (`--gemma4-prefill-cold auto:<dir>`, cold 64 -> 72 -> 80: fewest offloaded experts that leave
# the free-VRAM margin at the requested context and vision setting; docs/plans/20261209-dc26b-offload-vs-chunk.md).
# These profiles are opt-in on a 26B artifact and refused on other artifacts; the 26B route has no build preset.
DC26B_PROFILES = ("dc26b-general", "dc26b-rp-quality", "dc26b-24gb", "dc26b-16gb")
# The 24 GB tier takes chunk 2048 at every context; above 131,072 it also keeps token embeddings in pinned host RAM.
# The 16 GB tier takes 2048 at every context and lets the engine size the cold level (ledger DC22).
DC26B_TIGHT_PROFILES = ("dc26b-24gb", "dc26b-16gb")
DC26B_CHUNK_2048_MAX_CONTEXT = 131072
# The one 26B tier that keeps the FP8 ring (operator decision 2026-12-07 follow-up): the ring saves only ~70-150 MiB
# on the 26B and no prompt speed at 131k, so the 16 GB tier is the only one that trades KL (0.0096/0.0065/0.0066 short,
# 0.0072 at 65k roleplay) for space; explicit --gemma4-sliding-kv fp8 restores it on the other tiers.
DC26B_FP8_RING_PROFILES = ("dc26b-16gb",)
DC26B_MAX_CONTEXT = 262144
# The 16 GB route: the 26B-A4B routed experts do not fit a 16 GB card, so dc26b-16gb runs the dynamic
# expert-frame tier (--gemma4-prefill-cold auto:DIR, eager with --no-cuda-graph) and keeps the token embedding in
# pinned host RAM (--embedding-host). The engine picks the fewest offloaded experts among DIR's cold-64/72/80 lists
# that leave the free-VRAM margin (1 GiB at chunk 2048 above 131,072 tokens, else 500 MiB) at the requested context and
# vision setting, and derives --gemma4-offload-frames = routed layers * (experts - cold experts) itself (1,920 for cold
# 64, 1,680 for 72, 1,440 for 80). A cold profile lists each routed layer's least-routed experts (generated from the
# pinned general+roleplay route-count passes; the files ship beside this module, and any profile with the engine's
# documented format works). An explicit --gemma4-prefill-cold FILE (and its frames, e.g. 2,160 for cold 56) replaces auto.
DC26B_COLD_PROFILE_DIR = Path(__file__).resolve().parent / "gemma4-cold-profiles"
DC26B_DEFAULT_COLD_PROFILE = DC26B_COLD_PROFILE_DIR / "dc26b-cold-64.txt"
DC26B_EXPERTS = 128
# C-M2 (preset q4q5-cm2; docs/plans/20261130-gemma4-cm2-launcher-profile.md): opt-in profiles of the mixed Q4/Q5 artifact,
# never selected by detection. cm2-32gb (class C) pins the BF16 sliding ring like q5-quality: on this tier it costs no
# capacity at 32 GB (131,072 by plan through 2.1 GiB desktop overhead) and the FP8 ring's KL cost grows with context
# (Q5, R5: ~4x at 118.8k). cm2-24gb (class B) keeps the ring following global KV (FP8: +13k tokens at 24 GB), chunk 512
# and the class-B 64 MiB headroom of the card-class studies, and it enables key-only global KV: that halves the global
# KV plane (1,290 MiB at 65,536) and is what lets the emulated 24 GB class hold 65,536 with MTP d1 at <= 1.9 GiB desktop
# overhead; the 65k paired study measured no quality cost on C-M2 (KONLY - ORD -0.00114 [-0.00248, -0.00028], resolved,
# ratio 0.9816; docs/plans/20261130-gemma4-keyonly-longcontext-quality.md, ledger C14). cm2-32gb does not: the BF16 ring
# pin already holds 131,072 there, so it takes no change measured only through 65k. Explicit flags win;
# --no-gemma4-key-only-kv on the launcher CLI turns the 24 GB default off (the engine has no negation flag: omission is off).
CM2_PROFILES = ("cm2-32gb", "cm2-24gb")
# The operator roleplay tiers (cm2-*; "Roleplay is the target", cm2 plan) cap model-origin thinking at
# ROLEPLAY_DEFAULT_THINKING_BUDGET tokens by default. The measured default-request band on these artifacts is
# 600-1,400 thinking tokens (repetition-penalty plan §4.6: the model opens its own `<|channel>thought`), and
# 8192 leaves headroom for heavy world-building reasoning (operator usage: SillyTavern templates run 4096-8192).
# A request's own thinking_budget overrides it per request, and the answer room lowers it where the output
# limit leaves less than the reserve (measured live: a 1,536-token limit lowered 4,096 -> 1,152 and the model
# answered after the control; context-internal, so no VRAM-plan change).
ROLEPLAY_DEFAULT_THINKING_BUDGET = 8192
# The same tiers also pin the output limit a request without max_tokens runs to: 16,384 tokens (operator
# usage; the server default is 8,192, serve_options kDefaultMaxTokens). A request's own max_tokens overrides
# it, and SillyTavern-style apps set their own per request. The answer room accounts within this limit (at
# 16,384 the 8,192-token budget stands: the reserve is 4,096; tighter limits or a near-full context lower
# the budget - context-internal, no VRAM-plan change).
ROLEPLAY_DEFAULT_MAX_TOKENS = 16384
CLASS_B_VRAM_HEADROOM_MIB = 64
# Fidelity-first tiers pin the BF16 sliding ring regardless of global KV (operator, 2026-11-28): the FP8 ring
# measurably costs KL, and the pin costs plain Q5 capacity (no measured 32 GB MTP d1 start reached 131k with either
# ring). An explicit --gemma4-sliding-kv always wins.
FIDELITY_PROFILES = ("q5-quality", "cm2-32gb")
MAX_TOP_K = 64  # Gemma4's sampler ceiling (Qwen stays at 20)
REASONING_LOOPS = ("stop", "conclude")  # --reasoning-loop; "off" is the server default and emits no flag
# Libraries infernix binaries load from their own directory: FFmpeg (vcpkg) and the staged cuBLAS.
REQUIRED_DLLS = (
    "avcodec-*.dll",
    "avformat-*.dll",
    "avutil-*.dll",
    "swscale-*.dll",
    "swresample-*.dll",
    "cublas64_*.dll",
    "cublasLt64_*.dll",
)
_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:-]*")


@dataclass(frozen=True, slots=True)
class ArtifactInfo:
    """What the launcher needs to know about a `.ninfer` file."""

    mtp: bool
    vision: bool
    max_context: int
    iq3_xxs: bool = False
    q5: bool = False
    q4: bool = False  # Q4 trunk cells beside the Q5 ones: a mixed Q4/Q5 artifact (q4q5-mixed-a/-b)
    moe: bool = False  # a Gemma 4 26B-A4B text artifact (routed expert banks): the dc26b-* profiles' target

    @property
    def mixed_q4q5(self) -> bool:
        return self.q5 and self.q4


def dc26b_prefill_chunk(profile: str, context: int | str) -> str:
    """The 26B prefill chunk for a profile at its requested context (operator 2026-12-10).

    Chunk 2048 is id-identical to 512 after the partial-chunk tail fix. All 26B tiers use it at every
    context; the 16 GB tier also uses the engine's automatic cold-expert selection.
    """
    return "2048"


@dataclass(frozen=True, slots=True)
class ServeProfile:
    """The `infernix-serve` settings a launcher decides; `alias` None means `<context/1000>k`."""

    profile: str = "default"
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    alias: str | None = None
    context: int | str | None = None
    kv_dtype: str = "fp8"
    model_match: str = DEFAULT_MODEL_MATCH
    gemma4_qk: str = DEFAULT_GEMMA4_QK
    prefill_chunk: str | None = None
    draft_tokens: str | None = None
    spec_min_p: str | None = None  # adaptive MTP cut (dense profiles); None: every round drafts draft_tokens
    logits_dtype: str = DEFAULT_LOGITS_DTYPE
    host_context_mib: int = DEFAULT_HOST_CONTEXT_MIB
    vram_headroom_mib: int | None = None
    top_k: int | None = None  # None: no flag, the artifact's sampling preset applies
    chat_template: Path | None = None  # runtime override of the artifact's template (--chat-template)
    # Output limit for requests without max_tokens (--default-max-tokens; server default 8,192). None: no
    # flag; the roleplay tiers pin 16,384.
    default_max_tokens: int | None = None
    # Thinking control (none by default: the server's answer room already ends a long thought, and the loop guard is
    # off): --default-thinking-budget N, --thinking-budget-message TEXT, --reasoning-loop stop|conclude.
    default_thinking_budget: int | None = None
    thinking_budget_message: str | None = None
    reasoning_loop: str | None = None
    # None: the profile decides (cm2-24gb and memory-16gb on, the rest off); True/False is explicit and wins.
    gemma4_key_only_kv: bool | None = None
    gemma4_sliding_kv: str | None = None
    gemma4_q5_prefill: str | None = None
    # The 26B-A4B dynamic expert-frame tier (dc26b-16gb defaults it on): the route-count cold profile, plus the
    # embedding in pinned host RAM. dc26b-16gb names `gemma4_prefill_cold_auto` (a directory of cold-64/72/80 lists):
    # the engine picks the level at startup and derives the frames. `gemma4_offload_frames` is derived from an
    # explicit `gemma4_prefill_cold` when omitted; an explicit file or frames replace the auto ladder.
    gemma4_offload_frames: int | None = None
    gemma4_prefill_cold: Path | None = None
    gemma4_prefill_cold_auto: Path | None = None
    gemma4_embedding_host: bool | None = None
    mtp_fallback: bool | None = None  # memory-16gb: start without MTP when only that fits
    allow_shared_memory: bool = False  # --allow-shared-memory: start with the shortfall in shared GPU memory (slow)
    # Vision is opt-in and off by default (design §0.2.3): the artifact may carry the tower, but a generated
    # launcher emits --vision only when this is set. The image budget and the tower's residency are Gemma 4's
    # (--vision-max-soft-tokens, --vision-offload); None/"auto" emit no flag.
    vision: bool = False
    vision_max_soft_tokens: int | None = None
    vision_offload: str | None = None  # None: the profile decides (memory-16gb with vision: on), else auto

    def __post_init__(self) -> None:
        """Resolve only unspecified fields; CLI and Python callers share these defaults."""
        if self.profile not in SERVE_PROFILES:
            raise ValueError(f"--profile must be one of {SERVE_PROFILES}")
        small = self.profile == "memory-16gb"
        class_b = self.profile == "cm2-24gb"
        dc26b = self.profile in DC26B_PROFILES
        dc26b_tight = self.profile in DC26B_TIGHT_PROFILES
        q5 = self.profile in ("q5-quality", "q5-long-context") or self.profile in CM2_PROFILES
        requested_key_only = self.gemma4_key_only_kv
        # The context this profile asks for before an explicit --context; the 26B chunk default below reads it.
        context = self.context if self.context is not None else (
            "auto" if small or q5 or self.profile == "dc26b-16gb" else
            DC26B_MAX_CONTEXT if self.profile in ("dc26b-general", "dc26b-24gb") else DEFAULT_CONTEXT)
        # Adaptive MTP drafting is the default of every dense profile and the resident 26B profiles, taken only when
        # both the depth and the floor are omitted and no expert-frame override is given; an explicit --draft-tokens (including d1/d2/auto) or a raw
        # frame override keeps the fixed depth. A floor without a depth is refused, as the engine refuses it: it is a
        # choice of neither the default nor a fixed depth.
        adaptive = adaptive_draft_tokens(self.profile)
        if self.spec_min_p is not None and adaptive is None:
            raise ValueError(f"--spec-min-p is unsupported on {self.profile}: this profile uses fixed d2 MTP and "
                             "adaptive pairs are unsupported there (pass --draft-tokens N alone for a fixed depth)")
        if self.spec_min_p is not None and self.draft_tokens is None:
            raise ValueError(f"--spec-min-p needs --draft-tokens {adaptive or 'N'} beside it (an explicit numeric depth, "
                             f"never auto; the qualified adaptive MTP cut on {self.profile} is --draft-tokens "
                             f"{adaptive or 'N'} --spec-min-p {ADAPTIVE_SPEC_MIN_P}); omit both for the profile's "
                             "adaptive default")
        if (self.spec_min_p is None and self.draft_tokens is None and adaptive is not None
                and self.gemma4_offload_frames is None and self.gemma4_prefill_cold is None
                and self.gemma4_prefill_cold_auto is None):
            object.__setattr__(self, "draft_tokens", adaptive)
            object.__setattr__(self, "spec_min_p", ADAPTIVE_SPEC_MIN_P)
        defaults = {
            # The 26B general tier asks for the model's 262,144 ceiling; 16 GB auto-fits because the ceiling cannot
            # fit there at chunk 2048 (the server sizes the largest context whose smallest reservation fits; it
            # never refuses for that reason). 24 GB reaches 262,144 with key-only on the emulated class.
            "context": context,
            # MTP depth 2 is the fixed 31B/26B default when adaptive does not apply (the dense profiles above default
            # to adaptive 3/0.9, taken before this table): expert-frame overrides keep it. memory-16gb keeps d1 there,
            # where its qualified fixed layout was measured; an explicit --draft-tokens always wins.
            "draft_tokens": "1" if small else DEFAULT_DRAFT_TOKENS,
            # Chunk 2048 is adopted at every 26B context; the 24 GB profile enables embedding-host above 131,072
            # to recover startup margin, and the 16 GB tier uses automatic cold-expert selection.
            "prefill_chunk": dc26b_prefill_chunk(self.profile, context) if dc26b else "128" if small
            else "512" if class_b else "2048" if q5 else DEFAULT_PREFILL_CHUNK,
            "vram_headroom_mib": SMALL_VRAM_HEADROOM_MIB if small or dc26b_tight else
            CLASS_B_VRAM_HEADROOM_MIB if class_b else DEFAULT_VRAM_HEADROOM_MIB,
            "gemma4_sliding_kv": "bf16" if self.profile in FIDELITY_PROFILES
            or (dc26b and self.profile not in DC26B_FP8_RING_PROFILES) else self.kv_dtype,
            "gemma4_q5_prefill": "int8-g64" if q5 else "a16",
            # The 16 GB tier retries without the MTP assistant (about 410 MiB on the 26B) when only that fits.
            "mtp_fallback": small or self.profile == "dc26b-16gb",
            # cm2-24gb: the measured 65k lever (see the profile comment); every other profile stays off unless named.
            # The 26B 24/16 GB tiers default it on (the 262k/auto-capacity decision); --no-gemma4-key-only-kv reverts.
            "gemma4_key_only_kv": True if small or class_b or dc26b_tight else False,
            # memory-16gb with vision: the Q8 tower lives in pinned RAM and the image budget is the smallest, which is
            # what lets the vision start fit beside adaptive MTP on a 16 GB card; an explicit value always wins.
            "vision_offload": "on" if small and self.vision else "auto",
            "vision_max_soft_tokens": 70 if small and self.vision else None,
            # The 16 GB tier runs the expert-frame offload route and keeps the token embedding in pinned
            # host RAM; 24 GB enables it above 131,072 tokens or for automatic context.
            "gemma4_embedding_host": self.profile == "dc26b-16gb" or
            (self.profile == "dc26b-24gb" and (context == "auto" or
             context > DC26B_CHUNK_2048_MAX_CONTEXT)),
            # The roleplay tiers cap model-origin thinking unless the request (or an explicit --default-
            # thinking-budget) says otherwise; every other profile keeps "no flag, the answer room decides".
            "default_thinking_budget": ROLEPLAY_DEFAULT_THINKING_BUDGET if self.profile in CM2_PROFILES else None,
            "default_max_tokens": ROLEPLAY_DEFAULT_MAX_TOKENS if self.profile in CM2_PROFILES else None,
        }
        if q5:
            defaults.update(alias="gemma4-cm2" if self.profile in CM2_PROFILES else "gemma4-q5", top_k=64)
        elif dc26b:
            defaults.update(alias="gemma4-26b")
        for name, value in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)
        if self.profile == "dc26b-16gb" and self.gemma4_prefill_cold is None and self.gemma4_prefill_cold_auto is None:
            if self.gemma4_offload_frames is None:
                object.__setattr__(self, "gemma4_prefill_cold_auto", DC26B_COLD_PROFILE_DIR)
            else:
                object.__setattr__(self, "gemma4_prefill_cold", DC26B_DEFAULT_COLD_PROFILE)
        if self.gemma4_prefill_cold_auto is not None and (
                self.gemma4_prefill_cold is not None or self.gemma4_offload_frames is not None):
            raise ValueError("--gemma4-prefill-cold auto: derives the cold list and --gemma4-offload-frames itself; "
                             "name an explicit cold file (and frames) instead of auto, not both")
        if self.gemma4_prefill_cold is not None:
            layers, cold = cold_profile_shape(Path(self.gemma4_prefill_cold))
            expected = layers * (DC26B_EXPERTS - cold)
            if self.gemma4_offload_frames is None:
                object.__setattr__(self, "gemma4_offload_frames", expected)
            elif self.gemma4_offload_frames != expected:
                raise ValueError(
                    f"--gemma4-offload-frames {self.gemma4_offload_frames} does not match {self.gemma4_prefill_cold} "
                    f"({layers} layers * ({DC26B_EXPERTS} - {cold} cold) = {expected})")
        if small:
            if requested_key_only is False:
                raise ValueError("--profile memory-16gb requires --gemma4-key-only-kv: its qualified 16 GB layout "
                                 "stores global FP8 K alone")
            object.__setattr__(self, "gemma4_key_only_kv", True)
            if self.kv_dtype != "fp8" or self.logits_dtype != "bf16":
                raise ValueError("--profile memory-16gb requires --kv-dtype fp8 and --logits-dtype bf16")
            if self.prefill_chunk not in ("128", "256", "512"):
                raise ValueError("--profile memory-16gb supports --prefill-chunk 128, 256 or 512 (default 128)")
            if self.context != "auto" and self.context < 9216:
                raise ValueError("--profile memory-16gb needs --context auto or at least 9216 tokens")
            # Any explicit fixed depth is the caller's; --draft-tokens 1 stays the documented recovery.

    @property
    def model_id(self) -> str:
        return self.alias or ("gemma4-16gb" if self.context == "auto" else default_alias(self.context))


def exe_name(base: str) -> str:
    return base + (".exe" if os.name == "nt" else "")


def cmd_path(value: Path) -> str:
    """Absolute path safe inside a double-quoted CMD word; refuses quotes and line breaks like the other tools."""
    text = str(Path(value).resolve())
    if any(char in text for char in ('"', "\r", "\n")):
        raise ValueError(f"CMD paths cannot contain quotes or line breaks: {text!r}")
    return text.replace("%", "%%")


def _decimal_equals(text: str, expected: str) -> bool:
    """Exact decimal equality of a floor's text with the qualified one ('0.90' is 0.9; no float rounding)."""
    try:
        return Decimal(text) == Decimal(expected)
    except InvalidOperation:
        return False


def default_alias(context: int) -> str:
    return f"{round(context / 1000)}k"


def cold_profile_shape(path: Path) -> tuple[int, int]:
    """(routed layers, cold experts per layer) of a `gemma4-prefill-cold 1` profile; refuses a malformed file.

    The engine requires every layer to list the same count and the frame count to equal
    `layers * (128 - cold)`, so the launcher derives the latter from the profile it is given.
    """
    layers, cold, header = 0, None, False
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        text = raw.split("#", 1)[0].strip()
        if not text:
            continue
        if not header:
            if text.split() != ["gemma4-prefill-cold", "1"]:
                raise ValueError(f"{path}:{number}: expected the 'gemma4-prefill-cold 1' header")
            header = True
            continue
        words = text.split()
        if words[0] != "layer" or len(words) < 3:
            raise ValueError(f"{path}:{number}: expected 'layer <index> <count> <expert>...'")
        try:
            count = int(words[2])
        except ValueError as error:
            raise ValueError(f"{path}:{number}: bad cold count {words[2]!r}") from error
        if not 1 <= count < DC26B_EXPERTS:
            raise ValueError(f"{path}:{number}: the cold count must be 1..{DC26B_EXPERTS - 1}")
        if len(words) != 3 + count:
            raise ValueError(f"{path}:{number}: the count does not match the listed expert ids")
        if cold is not None and count != cold:
            raise ValueError(f"{path}:{number}: every layer must hold the same number of cold experts")
        cold, layers = count, layers + 1
    if not header or cold is None:
        raise ValueError(f"{path}: the profile names no routed layer")
    return layers, cold


def check_serve_settings(profile: ServeProfile) -> None:
    """Refuse settings the server would reject or a CMD line cannot carry; every message names the flag."""
    if not _HOST.fullmatch(profile.host):
        raise ValueError(
            f"--host {profile.host!r}: use an IPv4/IPv6 address or host name (letters, digits, '.', ':', '-')"
        )
    if not 1 <= profile.port <= 65535:
        raise ValueError("--port must be 1..65535")
    if not _ALIAS.fullmatch(profile.model_id):
        raise ValueError(
            f"--alias {profile.model_id!r}: use letters, digits, '.', '_' and '-' only (no spaces, quotes or %)"
        )
    if profile.context != "auto" and (not isinstance(profile.context, int) or profile.context < 1):
        raise ValueError("--context must be positive or 'auto'")
    if profile.kv_dtype not in KV_DTYPES:
        raise ValueError(f"--kv-dtype must be one of {KV_DTYPES} (fp8 is the qualified setting)")
    if profile.model_match not in MODEL_MATCHES:
        raise ValueError(f"--model-match must be one of {MODEL_MATCHES}")
    if profile.gemma4_key_only_kv and profile.kv_dtype != "fp8":
        raise ValueError("--gemma4-key-only-kv needs --kv-dtype fp8 (cm2-24gb and dc26b-24gb/dc26b-16gb enable it; "
                         "--no-gemma4-key-only-kv turns it off)")
    if profile.gemma4_sliding_kv not in ("bf16", "fp8"):
        raise ValueError("--gemma4-sliding-kv must be bf16 or fp8")
    if profile.gemma4_q5_prefill not in ("a16", "fp8", "int8-g32", "int8-g64"):
        raise ValueError("--gemma4-q5-prefill must be a16, fp8, int8-g32 or int8-g64")
    if profile.gemma4_sliding_kv == "fp8" and profile.kv_dtype != "fp8":
        raise ValueError("--gemma4-sliding-kv fp8 needs --kv-dtype fp8")
    if profile.gemma4_qk not in GEMMA4_QKS:
        raise ValueError(f"--gemma4-qk must be bf16 or fp8, got {profile.gemma4_qk!r}")
    if profile.gemma4_qk == "fp8" and profile.kv_dtype != "fp8":
        raise ValueError("--gemma4-qk fp8 needs --kv-dtype fp8 (the server rejects it with "
                         f"{profile.kv_dtype} KV); drop --gemma4-qk or use --kv-dtype fp8")
    chunk = profile.prefill_chunk
    if chunk != "auto" and not (str(chunk).isdigit() and 128 <= int(chunk) <= 16384 and int(chunk) % 128 == 0):
        raise ValueError(f"--prefill-chunk must be 'auto' or a multiple of 128 in 128..16384, got {chunk!r}")
    if profile.vision_offload not in ("auto", "on", "off"):
        raise ValueError("--vision-offload must be auto, on or off")
    if profile.vision_offload != "auto" and not profile.vision:
        raise ValueError("--vision-offload needs --vision")
    if profile.vision_max_soft_tokens is not None:
        budget = profile.vision_max_soft_tokens
        if budget not in (70, 140, 280, 560, 1120):
            raise ValueError("--vision-max-soft-tokens must be one of 70, 140, 280, 560 or 1120")
        if not profile.vision:
            raise ValueError("--vision-max-soft-tokens needs --vision")
        # A picture must lie whole in one prefill chunk: the soft tokens plus boi/eoi (design §4.5). An
        # automatic chunk is the server's to resolve; a start that lands on 512 refuses 560 and 1120 itself.
        if chunk != "auto" and budget + 2 > int(chunk):
            raise ValueError(f"--vision-max-soft-tokens {budget} does not fit --prefill-chunk {chunk} "
                             "(the span is the budget plus boi/eoi); use 280 on a 512-chunk profile")
    if profile.draft_tokens != "auto" and profile.draft_tokens not in tuple(str(n) for n in range(1, 8)):
        raise ValueError(f"--draft-tokens must be 'auto' or 1..7, got {profile.draft_tokens!r}")
    if profile.spec_min_p is not None:
        # The engine's adaptive MTP cut: one qualified pair per profile (dense 3, resident 26B 6; dc26b-16gb stays fixed).
        adaptive = adaptive_draft_tokens(profile.profile)
        if adaptive is None:
            raise ValueError(f"--spec-min-p applies to the resident 26B profiles {DC26B_ADAPTIVE_PROFILES} and the "
                             f"dense profiles {DENSE_ADAPTIVE_PROFILES}: {profile.profile} drafts a fixed "
                             "--draft-tokens N (expert frames are not qualified for the cut)")
        if not _decimal_equals(profile.spec_min_p, ADAPTIVE_SPEC_MIN_P) or profile.draft_tokens != adaptive:
            raise ValueError(f"--spec-min-p: only --spec-min-p {ADAPTIVE_SPEC_MIN_P} with --draft-tokens {adaptive} is "
                             f"qualified on {profile.profile} (got {profile.spec_min_p!r} with "
                             f"{profile.draft_tokens!r}; 'auto' is not numeric); --draft-tokens N alone drafts N "
                             "every round")
        if (profile.gemma4_offload_frames is not None or profile.gemma4_prefill_cold is not None
                or profile.gemma4_prefill_cold_auto is not None):
            raise ValueError("--spec-min-p needs every expert resident: it refuses --gemma4-offload-frames and "
                             "--gemma4-prefill-cold")
    if profile.logits_dtype not in LOGITS_DTYPES:
        raise ValueError(f"--logits-dtype must be one of {LOGITS_DTYPES}")
    if profile.host_context_mib < 1:
        raise ValueError("--host-context-mib must be positive (the Gemma prefix cache is host-only)")
    if profile.vram_headroom_mib < 0:
        raise ValueError("--vram-headroom-mib must not be negative")
    if profile.top_k is not None and not 0 <= profile.top_k <= MAX_TOP_K:
        raise ValueError(f"--top-k must be 0..{MAX_TOP_K} for Gemma, got {profile.top_k}")
    if profile.default_thinking_budget is not None and profile.default_thinking_budget < 1:
        raise ValueError("--default-thinking-budget must be positive")
    if profile.default_max_tokens is not None and profile.default_max_tokens < 1:
        raise ValueError("--default-max-tokens must be a positive output-token cap")
    message = profile.thinking_budget_message
    if message is not None and (not message.strip() or any(char in message for char in ('"', "%", "\r", "\n"))):
        raise ValueError("--thinking-budget-message must be non-empty text without quotes, '%' or line breaks")
    if profile.reasoning_loop is not None and profile.reasoning_loop not in REASONING_LOOPS:
        raise ValueError(f"--reasoning-loop must be one of {REASONING_LOOPS} (omit it for off)")
    if profile.gemma4_prefill_cold is not None and profile.gemma4_offload_frames is None:
        raise ValueError("--gemma4-prefill-cold needs --gemma4-offload-frames (the engine refuses a cold profile alone)")
    if profile.gemma4_offload_frames is not None and profile.gemma4_offload_frames < 1:
        raise ValueError("--gemma4-offload-frames must be positive; omit it to stay resident")


def vision_offload_mode(profile: ServeProfile, vision: bool) -> str:
    """The --vision-offload mode a generated CMD names for this profile.

    Provisional (operator 2026-12-09, design §5/§7 V7): on the 24/16 GB 26B tiers the Q8 tower (~0.6 GiB) and its
    encoder workspace (~0.15-0.5 GiB) do not fit the profile's free-VRAM floor, so vision-on starts with the tower
    in pinned RAM and borrows device memory per encode (`--vision-offload auto`, Gemma's extension of upstream's
    mechanism). The other profiles keep the caller's choice. V7's measured fit replaces these numbers. The cold level
    needs no rule here: `--gemma4-prefill-cold auto:` (dc26b-16gb) takes the next cold level (72, then 80) when the
    tower's encode workspace leaves less than the free-VRAM margin. The rule lives here alone so the measurement
    changes one function.
    """
    if vision and profile.profile in DC26B_TIGHT_PROFILES:
        if profile.vision_offload == "off":
            raise ValueError(f"--vision-offload off cannot start vision on {profile.profile}: its free-VRAM floor "
                             "needs the tower in pinned RAM (auto)")
        return profile.vision_offload if profile.vision_offload == "on" else "auto"
    return profile.vision_offload


def serve_groups(
    profile: ServeProfile, *, mtp: bool, vision: bool, chat_template: str | None = None, shared_memory: bool = False,
    prefill_cold: str | None = None, prefill_cold_auto: str | None = None,
) -> list[list[str]]:
    """The `infernix-serve` flags (after the artifact path), grouped one launcher line each.

    `chat_template`, `prefill_cold` and `prefill_cold_auto` (the cold-list directory) are the paths as they must
    appear in the command (a `cmd_path` string for CMD lines); they default to `profile.chat_template`,
    `profile.gemma4_prefill_cold` and `profile.gemma4_prefill_cold_auto`.
    """
    if chat_template is None and profile.chat_template is not None:
        chat_template = str(profile.chat_template)
    if prefill_cold is None and profile.gemma4_prefill_cold is not None:
        prefill_cold = str(profile.gemma4_prefill_cold)
    if prefill_cold_auto is None and profile.gemma4_prefill_cold_auto is not None:
        prefill_cold_auto = str(profile.gemma4_prefill_cold_auto)
    groups = [
        ["--host", profile.host, "--port", str(profile.port), "--model-id", profile.model_id]
        + (["--any-model-name"] if profile.model_match == "any" else []),
        ["--max-context", str(profile.context), "--kv-capacity", "auto", "--vram-headroom-mib",
         str(profile.vram_headroom_mib), "--kv-dtype", profile.kv_dtype]
        + (["--default-max-tokens", str(profile.default_max_tokens)] if profile.default_max_tokens is not None else [])
        + (["--gemma4-key-only-kv"] if profile.gemma4_key_only_kv else [])
        + ["--gemma4-sliding-kv", profile.gemma4_sliding_kv]
        + (["--gemma4-q5-prefill", profile.gemma4_q5_prefill] if profile.gemma4_q5_prefill != "a16" else [])
        + (["--gemma4-qk", "fp8"] if profile.gemma4_qk == "fp8" else []),
        ["--max-concurrency", "1", "--prefill-chunk", profile.prefill_chunk, "--logits-dtype", profile.logits_dtype]
        + (["--top-k", str(profile.top_k)] if profile.top_k is not None else [])
        + (["--chat-template", chat_template] if chat_template else [])
        + (["--embedding-host"] if profile.gemma4_embedding_host else []),
    ]
    if prefill_cold_auto:
        # The engine picks the cold level from the free VRAM and derives the frames itself; the tier is eager.
        groups.append(["--no-cuda-graph", "--gemma4-prefill-cold", "auto:" + prefill_cold_auto])
    elif profile.gemma4_offload_frames is not None:
        # The frame tier hands its router ids/inputs back to the CPU each block, which a CUDA graph cannot
        # capture: the engine requires the eager route, and frames = layers * (experts - cold experts) when
        # a prefill cold profile is present.
        groups.append(["--no-cuda-graph", "--gemma4-offload-frames", str(profile.gemma4_offload_frames)]
                      + (["--gemma4-prefill-cold", prefill_cold] if prefill_cold else []))
    thinking = (
        (["--default-thinking-budget", str(profile.default_thinking_budget)]
         if profile.default_thinking_budget is not None else [])
        + (["--thinking-budget-message", profile.thinking_budget_message]
           if profile.thinking_budget_message is not None else [])
        + (["--reasoning-loop", profile.reasoning_loop] if profile.reasoning_loop is not None else [])
    )
    if thinking:
        groups.append(thinking)
    if mtp:
        groups.append(["--spec", "mtp"]
                      + (["--draft-tokens", profile.draft_tokens] if profile.draft_tokens is not None else [])
                      + (["--spec-min-p", profile.spec_min_p] if profile.spec_min_p is not None else []))
    vision_flags = ["--vision"] if vision else []
    if vision:
        offload = vision_offload_mode(profile, vision)
        # Tight tiers name auto explicitly (the profile's floor depends on it); elsewhere auto is the server default.
        if offload != "auto" or profile.profile in DC26B_TIGHT_PROFILES:
            vision_flags += ["--vision-offload", offload]
        if profile.vision_max_soft_tokens is not None:
            vision_flags += ["--vision-max-soft-tokens", str(profile.vision_max_soft_tokens)]
    groups.append(["--device-snapshot-slots", "0", "--host-context-mib", str(profile.host_context_mib)]
                  + (["--allow-shared-memory"] if shared_memory else [])
                  + vision_flags)
    return groups


def serve_argv(server: Path, artifact: Path, profile: ServeProfile, *, mtp: bool, vision: bool) -> list[str]:
    """Flat argv of the server command, for the build summary."""
    return [str(server), str(artifact)] + [
        flag for group in serve_groups(profile, mtp=mtp, vision=vision) for flag in group
    ]


def _cmd_word(word: str) -> str:
    return f'"{word}"' if any(char.isspace() or char in "&|<>^()" for char in word) else word


def _command_lines(server: str, artifact: str, groups: list[list[str]], suffix: str = "") -> list[str]:
    lines = [f'"{server}" "{artifact}" ^']
    for index, group in enumerate(groups):
        last = index == len(groups) - 1
        lines.append("  " + " ".join(_cmd_word(word) for word in group) + (suffix if last else " ^"))
    return lines


def _plan_branch(label: str) -> list[str]:
    """CMD lines after a `--plan` command: exactly exit 3 (no fit) goes to `:label`, 0 continues, any other code is
    returned unchanged. `if errorlevel N` is `>= N` and signed, so 4+ is peeled off first, then 3 is exact, then 1-2,
    then negatives (`not errorlevel 0`). A bare `exit /b` keeps the current code, so no variable (or inherited
    ERRORLEVEL variable) is read."""
    return ["if errorlevel 4 exit /b", f"if errorlevel 3 goto :{label}", "if errorlevel 1 exit /b",
            "if not errorlevel 0 exit /b"]


def launcher_lines(
    server: str,
    artifact: str,
    profile: ServeProfile,
    *,
    mtp: bool,
    vision: bool,
    cuda_bin: str | None = None,
    chat_template: str | None = None,
    model_label: str = "31B",
) -> list[str]:
    """CMD lines; `server`, `artifact`, `cuda_bin` and `chat_template` are already `cmd_path` strings.

    `model_label` names the artifact family in the generated comment only ("31B" keeps every existing launcher's
    bytes; `write_launcher` passes "26B-A4B" for a routed-expert artifact).
    """
    check_serve_settings(profile)
    # The memory profile asks for shared GPU memory only after the resident starts (below) do not fit.
    staged = profile.allow_shared_memory and profile.mtp_fallback
    cold = cmd_path(profile.gemma4_prefill_cold) if profile.gemma4_prefill_cold is not None else None
    cold_auto = cmd_path(profile.gemma4_prefill_cold_auto) if profile.gemma4_prefill_cold_auto is not None else None
    groups = serve_groups(profile, mtp=mtp, vision=vision, chat_template=chat_template,
                          shared_memory=profile.allow_shared_memory and not staged, prefill_cold=cold,
                          prefill_cold_auto=cold_auto)
    kv = "FP8" if profile.kv_dtype == "fp8" else "BF16"
    qk = "FP8" if profile.gemma4_qk == "fp8" else "BF16"
    lines = [
        "@echo off",
        "setlocal DisableDelayedExpansion",
        f"rem Generated by python -m tools.convert.gemma4_build for infernix-serve; Gemma 4 {model_label} profile: {kv} KV "
        f"cache, {qk} attention QK" + ("; MTP assistant enabled." if mtp else "; no MTP assistant in this artifact."),
        "rem The server accepts any API key (none is configured). "
        + (
            "--any-model-name: OpenAI requests may send any model name."
            if profile.model_match == "any"
            else "OpenAI endpoints answer only to --model-id."
        ),
        "rem Prefix cache is host-only: no device snapshot slots, "
        f"{profile.host_context_mib} MiB of pinned host context.",
    ]
    if profile.gemma4_key_only_kv:
        if profile.profile in DC26B_PROFILES:
            lines.append("rem Key-only global FP8 KV (26B 24/16 GB default, operator 2026-12-07): stores K alone and "
                         "rebuilds V from unrope(K)/c, halving the global KV plane. Measured 26B short KL 0.0039 general / "
                         "0.0032 roleplay / 0.0033 fresh-RP (BF16 KV is the zero reference; never worse than ordinary "
                         "FP8's 0.0034 / 0.0033 / 0.0033). The engine has no negation flag: drop --gemma4-key-only-kv "
                         "to store K/V normally (launcher CLI: --no-gemma4-key-only-kv).")
        else:
            lines.append("rem Key-only global FP8 KV: halves the global KV plane; a 65k paired study measured no quality cost "
                         "on C-M2 (KONLY - ORD -0.00114, resolved, ratio 0.9816), and it is what lets cm2-24gb hold 65,536 "
                         "with MTP d1. The engine has no negation flag: drop --gemma4-key-only-kv to store K/V normally "
                         "(the launcher CLI: --no-gemma4-key-only-kv).")
    if profile.gemma4_sliding_kv == "fp8":
        if profile.profile in DC26B_PROFILES:
            lines.append("rem FP8 sliding K/V ring (dc26b-16gb 16 GB default, operator 2026-12-07): lower memory, lossy "
                         "storage. Measured 26B short KL 0.0096 general / 0.0065 roleplay / 0.0066 fresh-RP against "
                         "0.0034 / 0.0033 / 0.0033 with the BF16 ring (65k roleplay 0.0072), while the 26B ring is small: "
                         "it saves only about 70-150 MiB and no prompt speed at 131k. --gemma4-sliding-kv bf16 restores "
                         "BF16 storage independently of QK precision.")
        else:
            lines.append("rem FP8 sliding K/V ring: lower memory, lossy K/V storage; --gemma4-sliding-kv bf16 preserves BF16 storage independently of QK precision.")
    elif profile.profile == "dc26b-rp-quality":
        lines.append("rem BF16 sliding K/V ring (dc26b-rp-quality fidelity default, mirroring q5-quality): exact K/V "
                     "storage; the measured 26B ring cost is 0.0096 general / 0.0065 roleplay / 0.0066 fresh-RP "
                     "(65k roleplay 0.0072) against 0.0034 / 0.0033 / 0.0033 without it, so the quality tier pins it. "
                     "--gemma4-sliding-kv fp8 restores the smaller ring.")
    elif profile.profile in DC26B_PROFILES:
        lines.append("rem BF16 sliding K/V ring (26B default outside dc26b-16gb, operator 2026-12-07): exact K/V "
                     "storage. The FP8 ring saves only about 70-150 MiB on the 26B and no prompt speed at 131k, while "
                     "it raises short KL from 0.0034 to 0.0096 general, 0.0033 to 0.0065 roleplay and 0.0066 fresh-RP "
                     "(65k roleplay 0.0072). --gemma4-sliding-kv fp8 restores the smaller ring.")
    elif profile.profile == "cm2-32gb":
        lines.append("rem BF16 sliding K/V ring (cm2-32gb fidelity default): exact K/V storage; costs about 587 MiB more "
                     "startup reservation than FP8 at chunk 2048 but no context on this tier at 32 GB: 131,072 tokens were "
                     "measured with this ring and MTP d1 at about 1.7 GiB desktop overhead (the margin narrows toward 2.1 GiB; "
                     "context is auto). The FP8 ring's KL cost grows with context (Q5: about 4x at 118.8k). "
                     "--gemma4-sliding-kv fp8 restores the smaller ring.")
    elif profile.profile in FIDELITY_PROFILES:
        lines.append("rem BF16 sliding K/V ring (q5-quality fidelity default): exact K/V storage; costs about "
                     "587 MiB more startup reservation than FP8 at chunk 2048 (Q5 auto context in measured 32 GB "
                     "starts: 98,688 tokens BF16 ring, 101,632-104,128 FP8 ring). --gemma4-sliding-kv fp8 restores "
                     "the smaller ring.")
    if profile.profile in DC26B_PROFILES:
        lines.append("rem Width-invariant decode and verification (--gemma4-decode-invariant mtp, the engine default for "
                     "a 26B-A4B text artifact with MTP, operator 2026-12-09): a verification call computes each column "
                     "exactly as a one-column decode of the same prefix, so greedy MTP reproduces plain decode's ids "
                     "(the 1-4 BF16 ulp width drift no longer flips near-tie argmaxes over 30 layers). Exact, no lossy "
                     "step; TG with MTP d1 stays within the operator's 2% gate at 2k and 32k "
                     "(docs/plans/20261209-dc26b-mtp-width-invariance.md). --gemma4-decode-invariant off restores the "
                     "width-dispatched routes.")
    if profile.profile == "dc26b-general":
        lines.append("rem dc26b-general: --max-context 262144, the artifact's max_position_embeddings, at the adopted "
                     "chunk 2048 (operator 2026-12-09; greedy ids identical to chunk 512 after the partial-chunk tail fix). "
                     "Measured on a 32 GB card with MTP d1 and chunk 512: every KV arm (BF16, FP8, key-only, FP8 ring, FP8 QK) "
                     "reached 262,144; FP8 global KV peaked 20,638 MiB with 10.1 GiB slack. The BF16 ring is the default (about "
                     "70-150 MiB over the FP8 ring) and also reached 262,144. On a class where that reservation "
                     "cannot fit, select dc26b-24gb/dc26b-16gb or pass --context auto for auto capacity.")
    elif profile.profile == "dc26b-rp-quality":
        lines.append("rem dc26b-rp-quality: 131,072 context, the roleplay default, with the BF16 ring. 262,144 is the "
                     "explicit opt-in (--context 262144); all five measured KV arms fit it on the 32 GB card (single "
                     "starts: PP 1,351-1,569 tok/s, TTFT 167-194 s).")
    elif profile.profile == "dc26b-24gb":
        chunk_note = (
            "Chunk " + profile.prefill_chunk + " here (operator 2026-12-10): 2048 plus --embedding-host above "
            "131,072 tokens; headroom 64 MiB. "
            if profile.context == "auto" or profile.context > DC26B_CHUNK_2048_MAX_CONTEXT else
            "Chunk " + profile.prefill_chunk + " here: 2048 at or below 131,072 tokens, 512 above it "
            "(262,144 keeps 636 MiB free at 2048, operator 2026-12-09); headroom 64 MiB. "
        )
        lines.append("rem dc26b-24gb (class B; measured only on a ballast-emulated 24 GB card, never a physical one): "
                     "262,144 with key-only FP8 KV, the BF16 ring and MTP d1 measured fit (peak 27,317 MiB, 3.63 GiB "
                     "engine free after startup; ordinary FP8 also fit at 2.36 GiB, BF16 global KV refused 17.2 MiB "
                     "short). " + chunk_note + "--no-gemma4-key-only-kv restores ordinary global FP8 K/V.")
    elif profile.profile == "dc26b-16gb":
        lines.append("rem dc26b-16gb (class A; measured only on a ballast-emulated 16 GB card, never a physical one): "
                     "the routed experts do not fit, so this profile runs the dynamic expert-frame tier "
                     "(--gemma4-prefill-cold, eager with --no-cuda-graph) with the token "
                     "embedding in pinned host RAM. The cold lists are the route-count-derived lists of each layer's "
                     "least-routed experts. " + (
                         "--gemma4-prefill-cold auto: lets the server pick the fewest offloaded experts at startup: "
                         "cold 64, else 72, else 80 of the shipped dc26b-cold-*.txt lists, the first whose plan leaves "
                         "the margin (1 GiB at chunk 2048 above 131,072 tokens, else 500 MiB) of free VRAM beside the "
                         "weights, the vision choice and the KV for this context; it derives the frames itself "
                         "(30 * (128 - cold): 1,920 / 1,680 / 1,440). The step costs about 3 percent decode "
                         "throughput per 8 experts (cold 72 returns the 715 MiB chunk 2048 costs at 262,144; "
                         "docs/plans/20261209-dc26b-offload-vs-chunk.md, ledger DC22/DC23). "
                         "An explicit cold FILE with its frame count replaces auto. "
                         if profile.gemma4_prefill_cold_auto is not None else
                         "This launcher names an explicit cold list: frames = 30 * (128 - cold), e.g. "
                         "dc26b-cold-64.txt (cold 64, frames 1,920) reaches 65,536 tokens and cold 56 (frames 2,160) "
                         "keeps more experts on the GPU for a 32k deployment. ") +
                     "Chunk " + profile.prefill_chunk + " here, at every context (262,144 at chunk 2048 costs "
                     "715 MiB that the cold level buys back). Key-only FP8 global KV and "
                     "the FP8 ring are the operator defaults; --no-gemma4-key-only-kv restores ordinary K/V, "
                     "--gemma4-sliding-kv bf16 the BF16 ring. MTP d1 runs on this tier; when the plan says only the "
                     "MTP-free start fits, the launcher retries without it.")
    elif profile.profile == "cm2-24gb":
        lines.append("rem cm2-24gb (class B; measured only on a ballast-emulated 24 GB card, never a physical one): chunk 512, "
                     "headroom 64 MiB, FP8 ring, key-only global KV on by default. Emulated starts with ordinary FP8 KV and "
                     "MTP d1 resolved 42,496 / 39,552 / 36,608 / 30,656 tokens at 1.5 / 1.7 / 1.9 / 2.1 GiB desktop overhead, "
                     "never 65,536; key-only (1,290 MiB less global KV at 65,536) reaches 78,016 / 67,136 / 56,320 and holds "
                     "65,536 with MTP d1 at <= 1.9 GiB. At 65k it measured no quality cost (KONLY - ORD -0.00114, resolved, "
                     "ratio 0.9816); beyond 65k and human-rated roleplay are unmeasured. --no-gemma4-key-only-kv restores "
                     "ordinary global FP8 K/V; --no-mtp alone did not reach 65k (53,248 at 1.5).")
    if profile.gemma4_q5_prefill != "a16":
        lines.append(f"rem Q5 prefill {profile.gemma4_q5_prefill} (lossy; int8-g64 is the Q5 profile default): calls of 64+ columns; narrow decode/MTP verification stays A16. Artifact unchanged.")
    if profile.context == "auto":
        lines.append("rem Context is fitted at startup to available VRAM; refuses below 9216 tokens. Read /v1/models for the resolved limit.")
    if profile.gemma4_qk == "fp8":
        lines.append("rem Gemma attention QK in FP8: faster long prompts, measurably lower fidelity "
                     "(infernix docs/serving.md, --gemma4-qk).")
    if mtp and profile.spec_min_p is not None:
        lines.append(f"rem MTP adaptive drafting: up to {profile.draft_tokens} drafts a round, cut at the first draft whose raw "
                     f"probability is <= {profile.spec_min_p} (same output law; the crossing draft is kept). Evidence: speed was "
                     "measured on a 32 GB card only, 24 and 16 GB classes are ballast simulations, and a seeded sampled "
                     "output differs from a fixed depth. --draft-tokens 1 (or 2) restores a fixed depth; --no-mtp removes "
                     "speculation.")
    if cuda_bin:
        lines.append(f'set "PATH={cuda_bin};%PATH%"')
    if staged:
        plan = '"%TEMP%\\infernix-memory-16gb-plan.json"'
        lines.append("rem Shared GPU memory was allowed when this launcher was generated: a start that fits resident is never spilled. The server plans (no GPU work) with")
        lines.append("rem the MTP assistant, then without it, and only when neither fits starts without it WITH shared GPU memory")
        lines.append("rem (system RAM over PCIe: much slower). Without the option those cases are refused.")
        if mtp:
            lines.extend(_command_lines(server, artifact, groups, f" --plan {plan} >nul 2>nul"))
            lines.extend(_plan_branch("no_mtp"))
            lines.extend(_command_lines(server, artifact, groups))
            lines.append("exit /b %errorlevel%")
            lines.append(":no_mtp")
            groups = serve_groups(profile, mtp=False, vision=vision, chat_template=chat_template, prefill_cold=cold,
                                  prefill_cold_auto=cold_auto)
        lines.extend(_command_lines(server, artifact, groups, f" --plan {plan} >nul 2>nul"))
        lines.extend(_plan_branch("shared_memory"))
        lines.extend(_command_lines(server, artifact, groups))
        lines.append("exit /b %errorlevel%")
        lines.append(":shared_memory")
        lines.append("echo WARNING: the model does not fit the free VRAM; starting with shared GPU memory (much slower). 1>&2")
        groups = serve_groups(profile, mtp=False, vision=vision, chat_template=chat_template, shared_memory=True,
                              prefill_cold=cold, prefill_cold_auto=cold_auto)
    elif mtp and profile.mtp_fallback:
        plan = f'"%TEMP%\\infernix-memory-16gb-plan.json"'
        extra = "410 MiB" if profile.profile in DC26B_PROFILES else "464 MiB"
        lines.append(f"rem The MTP assistant needs about {extra} more VRAM: the server plans with it first (no GPU work) and")
        lines.append("rem starts without it when only that fits. Neither fitting is the server's refusal; nothing is paged.")
        lines.extend(_command_lines(server, artifact, groups, f" --plan {plan} >nul 2>nul"))
        lines.extend(_plan_branch("no_mtp"))
        lines.extend(_command_lines(server, artifact, groups))
        lines.append("exit /b %errorlevel%")
        lines.append(":no_mtp")
        lines.append("echo The MTP assistant does not fit in the free VRAM; starting without it. 1>&2")
        groups = serve_groups(profile, mtp=False, vision=vision, chat_template=chat_template, prefill_cold=cold,
                              prefill_cold_auto=cold_auto)
    lines.extend(_command_lines(server, artifact, groups))
    lines.extend(["exit /b %errorlevel%", ""])
    return lines


def artifact_info(path: Path) -> ArtifactInfo:
    """Components and context limit of a Gemma 4 artifact (reads the directory only)."""
    from tools.artifact.reader import Artifact
    from tools.artifact.schema import binding_parts

    with Artifact(path) as artifact:
        components = artifact.directory.components
        config = components["text"]["config"]
        if config.get("architectures") != ["Gemma4ForCausalLM"]:
            raise ValueError(f"{path} is not a Gemma 4 text artifact")
        objects = {obj.id: obj for obj in artifact.objects}
        trunk = {
            objects[object_id].format
            for name, binding in artifact.directory.bindings.items()
            if name.startswith("text/layers/")
            for object_id, _, _ in binding_parts(binding, objects, name)
        }
        return ArtifactInfo(
            mtp="mtp" in components,
            vision="vision" in components,
            iq3_xxs=sum(obj.bytes for obj in artifact.objects if getattr(obj, "format", None) == "ggml_iq3_xxs")
            > sum(obj.bytes for obj in artifact.objects if getattr(obj, "format", None) == "ggml_iq3_s"),
            max_context=int(config["max_position_embeddings"]),
            q5="q5_g64_fp16" in trunk,
            q4=any(str(fmt).startswith("q4_") for fmt in trunk),
            moe=int(config.get("num_experts") or 0) > 0,
        )


def artifact_profile(info: ArtifactInfo, **fields) -> ServeProfile:
    """The profile of a launcher generated for an existing artifact; `fields` are `ServeProfile` arguments where
    an omitted `profile` or `gemma4_sliding_kv` is None or absent.

    An omitted profile is `q5-quality` for an artifact with native Q5 trunk cells, `dc26b-general` for a Gemma 4
    26B-A4B routed-expert artifact (operator decision 2026-12-07: FP8 global KV everywhere, 262,144 on the general
    tier, key-only on the 24/16 GB tiers), else `default`. A mixed Q4/Q5 artifact keeps that profile but its omitted
    ring follows global KV instead of the fidelity BF16 pin: at class B (24 GB, 1.9 GiB desktop overhead, chunk 512,
    MTP d1 `--plan` rows) mixed-A resolves 64,256 tokens with the FP8 ring and 51,264 with BF16 against the 65,536
    class minimum. An explicit profile or ring is never rewritten.
    """
    omitted = fields.get("profile") is None
    fields["profile"] = ("q5-quality" if info.q5 else "dc26b-general" if info.moe else "default") \
        if omitted else fields["profile"]
    if fields["profile"] in CM2_PROFILES and not info.mixed_q4q5:
        raise ValueError(f"--profile {fields['profile']} needs a mixed Q4/Q5 artifact (the q4q5-cm2 build); this "
                         "artifact does not carry both Q4 and Q5 trunk cells")
    if fields["profile"] in DC26B_PROFILES and not info.moe:
        raise ValueError(f"--profile {fields['profile']} needs a Gemma 4 26B-A4B routed-expert artifact; this "
                         "artifact has no routed expert banks")
    if omitted and info.mixed_q4q5 and fields.get("gemma4_sliding_kv") is None:
        fields["gemma4_sliding_kv"] = fields.get("kv_dtype", "fp8")
    return ServeProfile(**fields)


def write_launcher(
    out: Path,
    artifact: Path,
    server: Path,
    profile: ServeProfile | None = None,
    *,
    no_mtp: bool = False,
    cuda_bin: Path | None = None,
    info: ArtifactInfo | None = None,
    overwrite: bool = False,
    vision: bool = False,
) -> ArtifactInfo:
    """Write `out` (CRLF, refuses an existing file unless `overwrite`) and return what it detected.

    `vision` is the launcher's opt-in switch and defaults off (design §0.2.3): an artifact with the tower still
    starts text-only unless the caller asks for --vision.
    """
    if not server.is_file():
        raise ValueError(f"server binary not found: {server}")
    if not artifact.is_file():
        raise ValueError(f"artifact not found: {artifact}")
    if out.exists() and not overwrite:
        raise FileExistsError(f"Launcher already exists: {out}")
    info = info or artifact_info(artifact)
    profile = profile or artifact_profile(info)
    if profile.chat_template is not None and not profile.chat_template.is_file():
        raise ValueError(f"--chat-template file not found: {profile.chat_template}")
    if profile.gemma4_prefill_cold is not None and not Path(profile.gemma4_prefill_cold).is_file():
        raise ValueError(f"--gemma4-prefill-cold file not found: {profile.gemma4_prefill_cold}")
    if profile.gemma4_prefill_cold_auto is not None and not Path(profile.gemma4_prefill_cold_auto).is_dir():
        raise ValueError(f"--gemma4-prefill-cold auto: directory not found: {profile.gemma4_prefill_cold_auto}")
    if profile.context != "auto" and profile.context > info.max_context:
        raise ValueError(f"--context {profile.context} exceeds the artifact's position limit {info.max_context}")
    if vision and not info.vision:
        raise ValueError(f"--vision needs an artifact with the vision component: {artifact} has none")
    if vision and not profile.vision:
        profile = replace(profile, vision=True)
    check_serve_settings(profile)
    lines = launcher_lines(
        cmd_path(server),
        cmd_path(artifact),
        profile,
        mtp=info.mtp and not no_mtp,
        vision=vision,
        cuda_bin=cmd_path(cuda_bin) if cuda_bin else None,
        chat_template=cmd_path(profile.chat_template) if profile.chat_template else None,
        model_label="26B-A4B" if info.moe else "31B",
    )
    if any(ord(char) > 127 for line in lines for char in line):
        lines.insert(1, "chcp 65001 >nul")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\r\n".join(lines), encoding="utf-8", newline="")
    return info


def server_candidates(repo_root: Path) -> list[Path]:
    """`infernix-serve` builds of a checkout, newest first: `apps/Release` and `build*/apps/Release`."""
    exe = exe_name(SERVER_NAME)
    patterns = [str(repo_root / "apps" / "Release" / exe), str(repo_root / "build*" / "apps" / "Release" / exe)]
    found = {Path(item) for pattern in patterns for item in glob.glob(pattern)}
    return sorted(found, key=lambda path: path.stat().st_mtime, reverse=True)


def scan_binary(path: Path, needles: tuple[str, ...]) -> dict[str, bool]:
    """Whether each ASCII needle occurs in the binary (memory-mapped, read-only)."""
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return {needle: data.find(needle.encode("ascii")) >= 0 for needle in needles}


def find_server_exe(repo_root: Path, required: tuple[str, ...] = ()) -> Path | None:
    """The newest server build that contains every `required` format name; else the newest build; else None."""
    candidates = server_candidates(repo_root)
    for path in candidates:
        if all(scan_binary(path, required).values()):
            return path
    return candidates[0] if candidates else None


def missing_dlls(exe: Path) -> list[str]:
    """DLL patterns found neither next to `exe` nor in a PATH directory."""
    folders = [exe.parent] + [Path(item) for item in os.environ.get("PATH", "").split(os.pathsep) if item]
    missing = []
    for pattern in REQUIRED_DLLS:
        if not any(glob.glob(str(folder / pattern)) for folder in folders):
            missing.append(pattern)
    return missing


def sibling_binary(server: Path, base: str) -> Path | None:
    path = server.parent / exe_name(base)
    return path if path.is_file() else None
