"""Time, VRAM, RAM and disk estimates of the Gemma 4 31B builder steps, and the imatrix placement model.

Every number is tied to a measurement and its basis is printed with it:

* disk: file sizes of the Dark Craving build (builder attempts a3/a6, 2026-11-28; the Q8_0 and the finished artifact are
  exact, the BF16 GGUF is the source tensor bytes, the projection-only BF16 GGUF is twice the projection element count)
  and that run's measured free-space minimum (450.4 GB, from about 519 GB free when the baseline step started);
* time: the recorded step seconds of that build on an RTX 5090 32 GB, NVMe, AM4 desktop;
* imatrix VRAM and speed: `llama-imatrix` (build 12480) on that model's own Q8_0 with the builder's argv, 16 chunks
  (4 passes of 4 chunks) per run, three repeats per placement on the same card and the same free budget
  (30,991 MiB free of 32,607), 2026-11-29 (plan `20261128-dark-craving-x5-qualification.md`, tooling repository).

Anything for another card, or not measured, is labelled [INFERENCE]. This module must not import `gemma4_build` at
module level (that module imports this one).
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------- imatrix on the own Q8_0 (measured)

IMATRIX_PASSES = 100  # 400 chunks / 4 sequences per pass (batch 2048, context 512)
IMATRIX_LAYERS = 61  # 60 decoder layers + the output layer: llama.cpp's offload units for this model
IMATRIX_ALL_MIB = 33_423  # llama.cpp's own projection with every unit on the GPU: Q8_0 31,109 + KV 1,760 + compute
IMATRIX_FIT_TARGET_MIB = 1_024  # llama.cpp's default free-memory margin when it places layers itself
IMATRIX_FIT_ANCHOR = (54, 29_761)  # (layers, MiB) the fit chose with 30,991 MiB free
IMATRIX_LAYER_MIB = 517  # device MiB per further layer (fit probes of 54 and 55 layers: 29,761 and 30,278)
MEASURED_FREE_MIB = 30_991
IMATRIX_RAM_GIB = 36.0  # peak process working set measured 33.2-35.9 GiB: the memory-mapped Q8_0 file pages plus buffers
# Seconds per pass (4 chunks) by layers resident on the GPU when llama.cpp places them (`--gpu-layers N`, or unset so
# that its fit chooses): medians of three repeats. The Q8_0 layers that do not fit stream from system RAM to the GPU
# every batch. 61 reuses the 54-layer figure (all resident was not measured: this card cannot hold it).
IMATRIX_FIT_SECONDS = ((0, 18.1), (20, 13.6), (40, 9.6), (54, 6.6), (61, 6.6))
IMATRIX_CPU_ONLY_SECONDS = 254.0  # `--device none`, no GPU at all (253.7 and 263.7 in two single-pass runs)
# The builder's `--gpu-layers 999` with a 2.4 GiB device overflow (shared GPU memory 4.9 GiB, 2.2 GiB of it pinned host
# staging): 18.7 s/pass in three repeats on 2026-11-29; 83.6 s/pass in the Dark Craving build, same card and argv, cause
# not established.
IMATRIX_SPILL_SECONDS = (18.7, 83.6)

# ---------------------------------------------------------------- sizes held on the work drive (decimal GB)

BF16_GGUF_GB = 62.5
Q8_GGUF_GB = 32.64
IQ3_GGUF_GB = 11.1  # stock XXS container (11,103,271,520 B on Dark Craving)
PROJECTION_BF16_GB = 58.57  # projection-only lossless BF16 GGUF of the feedback baseline: 2 B x 29,286,727,680 weights
PAYLOAD_RAW_GB = 11.09
ARTIFACT_GB = 13.02
SMALL_GB = 0.05


@dataclass(frozen=True)
class StepNeeds:
    """What a step holds or wants while it runs. None = not measured; the plan then omits the field."""

    disk_gb: float | None  # intermediates alive on the work drive while the step runs (peak, decimal GB)
    vram_gib: float | None = None
    ram_gib: float | None = None
    note: str = ""


def _needs(disk: float, vram: float | None = None, ram: float | None = None, note: str = "") -> StepNeeds:
    return StepNeeds(round(disk, 1), vram, ram, note)


STEP_NEEDS = {
    "calibration-source": _needs(SMALL_GB, note="12 MB parquet, 20 MB text"),
    "rp-corpus": _needs(SMALL_GB),
    "calibration-render": _needs(SMALL_GB),
    "hessian-render": _needs(SMALL_GB),
    "gguf-bf16": _needs(BF16_GGUF_GB),
    "gguf-q8": _needs(BF16_GGUF_GB + Q8_GGUF_GB, note="the BF16 GGUF stays until its last use"),
    "imatrix": _needs(BF16_GGUF_GB + Q8_GGUF_GB, vram=round(IMATRIX_ALL_MIB / 1024, 1), ram=IMATRIX_RAM_GIB,
                      note="VRAM with every layer resident, less when llama.cpp places layers (0 layers: 2.6 GiB, "
                           "measured); RAM is the memory-mapped Q8_0's working set"),
    "gguf-quantize": _needs(BF16_GGUF_GB + IQ3_GGUF_GB, note="CPU; the Q8_0 is pruned before"),
    "feedback-config": _needs(Q8_GGUF_GB + SMALL_GB, note="prunes the BF16 GGUF"),
    "feedback-prepare": _needs(Q8_GGUF_GB + SMALL_GB),
    "feedback-register": _needs(Q8_GGUF_GB + SMALL_GB),
    "feedback-baseline": _needs(Q8_GGUF_GB + PROJECTION_BF16_GB + IQ3_GGUF_GB,
                                note="CPU; peak of the whole build (measured free-space minimum 450.4 GB); the "
                                     "projection-only BF16 GGUF is pruned afterwards"),
    "feedback-capture": _needs(Q8_GGUF_GB + IQ3_GGUF_GB + PAYLOAD_RAW_GB,
                               note="GPU, FP64 covariances; its VRAM and RAM peaks were not recorded"),
    "feedback-pack": _needs(Q8_GGUF_GB + 2 * IQ3_GGUF_GB + PAYLOAD_RAW_GB, note="prunes the raw payloads and the Q8_0"),
    "convert": _needs(IQ3_GGUF_GB + ARTIFACT_GB),
}


def step_needs(step_id: str, *, feedback: bool) -> StepNeeds | None:
    """The needs of a step for a preset; the feedback preset's convert also holds the stock container."""
    needs = STEP_NEEDS.get(step_id)
    if needs is not None and step_id == "convert" and feedback:
        return _needs(IQ3_GGUF_GB * 2 + ARTIFACT_GB, note="the stock container is kept beside the feedback one")
    return needs


def peak_disk_gb(step_ids: list[str], *, feedback: bool) -> float:
    """Most the work drive holds at any step of the plan (decimal GB)."""
    held = [needs.disk_gb for step_id in step_ids if (needs := step_needs(step_id, feedback=feedback)) is not None
            and needs.disk_gb is not None]
    return max(held, default=0.0)


# ---------------------------------------------------------------- imatrix placement


@dataclass(frozen=True)
class ImatrixPlan:
    free_mib: int
    all_resident: bool  # the builder argv's placement fits the free device memory
    spill_mib: int  # device memory the builder argv asks for beyond what is free
    fit_layers: int  # layers llama.cpp keeps resident when it places them itself
    builder_seconds_per_pass: tuple[float, float]  # (low, high) with the legacy pre-2026-11-29 `--gpu-layers 999` argv
    fit_seconds_per_pass: float  # with llama.cpp's own placement (the builder's fit default since 2026-11-29)
    on_measured_budget: bool  # the free budget is within 1 GiB of the measured card's


def fit_layers(free_mib: int) -> int:
    """Layers llama.cpp's own fit keeps resident for this model (it leaves `IMATRIX_FIT_TARGET_MIB` free)."""
    anchor_layers, anchor_mib = IMATRIX_FIT_ANCHOR
    layers = anchor_layers + (free_mib - IMATRIX_FIT_TARGET_MIB - anchor_mib) // IMATRIX_LAYER_MIB
    return max(0, min(IMATRIX_LAYERS, int(layers)))


def seconds_per_pass(layers: int) -> float:
    """Piecewise-linear over the measured placements."""
    points = IMATRIX_FIT_SECONDS
    layers = max(points[0][0], min(points[-1][0], layers))
    for (lo, lo_s), (hi, hi_s) in zip(points, points[1:]):
        if lo <= layers <= hi:
            return lo_s + (hi_s - lo_s) * (layers - lo) / (hi - lo)
    return points[-1][1]


def imatrix_plan(free_mib: int) -> ImatrixPlan:
    spill = max(0, IMATRIX_ALL_MIB - free_mib)
    layers = fit_layers(free_mib)
    fit = seconds_per_pass(layers)
    return ImatrixPlan(
        free_mib=free_mib, all_resident=spill == 0, spill_mib=spill, fit_layers=layers,
        builder_seconds_per_pass=(seconds_per_pass(IMATRIX_LAYERS),) * 2 if spill == 0 else IMATRIX_SPILL_SECONDS,
        fit_seconds_per_pass=fit, on_measured_budget=abs(free_mib - MEASURED_FREE_MIB) <= 1024)


def imatrix_minutes(seconds: float) -> float:
    return seconds * IMATRIX_PASSES / 60


def imatrix_seconds_per_pass(plan: ImatrixPlan, placement: str) -> tuple[float, float]:
    """(low, high) seconds per pass of the chosen placement: llama.cpp's own fit (the builder's default since
    2026-11-29), or the legacy `--gpu-layers 999` argv (`fit` and anything else than `fit` maps legacy-ward)."""
    return (plan.fit_seconds_per_pass,) * 2 if placement == "fit" else plan.builder_seconds_per_pass


def fit_message(plan: ImatrixPlan, total_mib: int) -> tuple[str, str, str]:
    """(level, detail, action) of the fit default (2026-11-29): what llama.cpp's own placement does on this card."""
    free_gib, seconds = plan.free_mib / 1024, plan.fit_seconds_per_pass
    every = plan.fit_layers >= IMATRIX_LAYERS
    if every:
        placed = f"every layer stays resident in the {free_gib:.1f} GiB free"
        basis = ("[INFERENCE: all layers resident was not measured; 54 of 61 resident measured "
                 f"{seconds_per_pass(54):.1f} s/pass]")
    else:
        placed = (f"about {plan.fit_layers} of {IMATRIX_LAYERS} layers stay resident in the {free_gib:.1f} of "
                  f"{total_mib / 1024:.1f} GiB free and the rest streams from the memory-mapped Q8_0 every pass")
        basis = "measured" if plan.on_measured_budget else "[INFERENCE for your card]"
    detail = (
        "`--imatrix-placement fit` (the default since 2026-11-29): the builder omits `--gpu-layers`, so llama.cpp places "
        f"the layers itself (it keeps a 1 GiB free-memory margin): {placed}. Expect about {seconds:.1f} s/pass, "
        f"{imatrix_minutes(seconds):.0f} min for {IMATRIX_PASSES} passes ({basis}). Reference measurement, a 32 GB card "
        f"with {MEASURED_FREE_MIB:,} MiB free: 54 of {IMATRIX_LAYERS} layers, {seconds_per_pass(54):.1f} s/pass, 11 min, "
        f"30.3 GiB dedicated, against {IMATRIX_SPILL_SECONDS[0]:.1f} s/pass and a 2.4 GiB shared-memory overflow for the "
        "legacy full-offload argv (`--imatrix-placement legacy`). No overflow is requested; the about 2.2 GiB of shared "
        "memory measured in both placements is llama.cpp's pinned host staging. This writes a numerically different "
        "imatrix than the legacy full-offload recipe, the one artifacts built before 2026-11-29 used (measured on 16 "
        "chunks: 0.25 % mean relative importance difference, at most 3.5 % relative L2 per tensor); its effect on the "
        "quantized artifact is measured on Dark Craving only (llama-local-tooling "
        "docs/plans/20261129-fit-imatrix-placement-qualification.md: negligible paired KL effect)")
    if every or plan.on_measured_budget:
        return "ok", detail, ""
    return "warn", detail, ("the estimate extrapolates the measured layer curve to your card; the pass is data collection, "
                            "so a different time changes nothing else")


def imatrix_message(plan: ImatrixPlan, total_mib: int, placement: str = "fit") -> tuple[str, str, str]:
    """(level, detail, action): how the imatrix pass of the chosen placement uses this card, with what a shortfall costs."""
    if placement == "fit":
        return fit_message(plan, total_mib)
    free_gib, need_gib = plan.free_mib / 1024, IMATRIX_ALL_MIB / 1024
    low, high = plan.builder_seconds_per_pass
    if plan.all_resident:
        return ("ok", f"the pass wants about {need_gib:.1f} GiB (Q8_0 weights, KV and compute buffers) and {free_gib:.1f} "
                f"GiB are free: every layer stays resident, about {imatrix_minutes(low):.0f} min for {IMATRIX_PASSES} "
                "passes [INFERENCE: all layers resident was not measured; 54 of 61 resident measured "
                f"{seconds_per_pass(54):.1f} s/pass]", "")
    basis = "measured" if plan.on_measured_budget else "[INFERENCE for your card]"
    detail = (
        f"the pass wants about {need_gib:.1f} GiB (Q8_0 weights, KV and compute buffers) plus llama.cpp's 1 GiB margin, "
        f"but {free_gib:.1f} of {total_mib / 1024:.1f} GiB are free. The legacy `--gpu-layers 999` argv (the recipe "
        f"artifacts built before 2026-11-29 used; receipts of that time record it as `default`) asks for every layer on "
        f"the GPU, so the {plan.spill_mib / 1024:.1f} GiB overflow is paged to shared GPU memory (system RAM over PCIe "
        f"on Windows; a driver without that fallback refuses the allocation [INFERENCE]). Cost, measured on a 32 GB card "
        f"with a 2.4 GiB overflow: {IMATRIX_SPILL_SECONDS[0]:.1f} s/pass in three repeats and "
        f"{IMATRIX_SPILL_SECONDS[1]:.1f} s/pass once in an earlier build (cause not established), i.e. "
        f"{imatrix_minutes(low):.0f}-{imatrix_minutes(high):.0f} min for {IMATRIX_PASSES} passes; a larger overflow "
        f"(yours: {plan.spill_mib / 1024:.1f} GiB) is not measured and is expected to be no faster [INFERENCE]. For "
        f"comparison, llama.cpp placing about {plan.fit_layers} of {IMATRIX_LAYERS} layers itself and streaming the rest "
        f"from RAM runs {plan.fit_seconds_per_pass:.0f} s/pass (about {imatrix_minutes(plan.fit_seconds_per_pass):.0f} "
        f"min; {basis}; with no GPU layers at all 18 s/pass in 2.6 GiB of VRAM and CPU-only "
        f"{IMATRIX_CPU_ONLY_SECONDS / 60:.1f} min per pass, measured) — that is the fit default since 2026-11-29, it "
        "writes a numerically different imatrix and its paired KL effect was negligible on Dark Craving "
        "(llama-local-tooling docs/plans/20261129-fit-imatrix-placement-qualification.md)")
    action = ("expect the longer collection (it is data collection only: spill is allowed and changes only the time); "
              "closing other GPU programs shrinks the overflow")
    return "warn", detail, action
