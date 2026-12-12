"""One-command Gemma 4 26B-A4B `.ninfer` builder: calibrated routed-GPTQ route or explicit RTN, resumable.

`python -m tools.convert.gemma4_26b_build --model <26B tree> --out-dir <dir> [--calibration-text FILE |
--capture-dir DIR] [--format q4_g64_fp16|...] [--solver-device cuda|cpu] [--rtn]` chains the supported
26B route end to end and writes the artifact, its receipts, a build receipt and (when an explicit
`--serve` server binary is given) a `serve-<name>.cmd` with a 26B launcher profile. Every stage is an
existing module run as a child process; this module only builds their command lines, runs them with
logs, verifies their receipts and records which step finished. The converter, capture, solver and
postcheck keep doing the work; no stage logic is copied here.

Fresh calibration (the default when `--calibration-text` is given):
  calibration-text  render the source text as 400 chat-prefixed 512-token chunks
                    (`gemma4_q4 calibration-text`); the render receipt must show `chunks 400`
                    and `skipped 0` before anything expensive runs
  make-calib        tokenize those chunks into the 400 x 512 int32 rows (.pt) (`make_calib`);
                    the written tensor is re-loaded and checked for dtype, shape and row count
  tree              the 30-layer BF16 text tree (`wholemodel_capture build-tree`)
  capture           320-window activation capture (`wholemodel_capture capture`, resumable shards)
  capture-verify    capture identity and top-8 conservation (`wholemodel_capture verify`)
  classes           per-expert class counts (`wholemodel_capture classes`)
  producer-proof    the pre-bulk producer proof the solve requires
  solve             routed + all-token GPTQ banks per layer (`wholemodel_solve`); a recipe is
                    solved as exact per-format layer groups, never as one span
  convert           assemble the artifact with the solved routed banks (`gemma4_26b`)
  stock             the RTN stock build of the same source (the postcheck's comparison)
  alltoken          the all-token-arm build of the same source (the postcheck's second arm)
  postcheck         the calibrated artifact differs from stock only in the 30 expert banks
  receipt-check     the converter's own storage verification, re-checked against the file
  verify            canonical artifact verification (`gemma4_q4 verify`)
  finalize          build receipt, BUILD-SUMMARY.md and the launcher

Cached calibration (`--capture-dir`): the same chain minus calibration-text/make-calib/tree. The
capture directory is a read-only dependency bundle: every later stage uses the tree, calibration
tensor and rendered calibration text that its own receipt names, plus the original capture run's
results directory, which must be given explicitly with `--capture-results` (the receipt does not
record it and the builder never guesses a sibling). The capture identity is checked against this
run's tree, tokenizer and source; its recorded rendered calibration text (from the receipt, or
`--capture-calib-text` for receipts that record none) is re-tokenized and compared to its
calibration tensor, so a foreign or stale calibration is refused before any expensive work.

`--rtn` skips calibration entirely: the converter packs RTN banks itself (no capture, no solver, no
postcheck), which is the bring-up route, never a calibrated build.

Source files are read-only; the artifact and every receipt are new files (never overwritten). The
GPTQ stages run in their own interpreter (`--gptq-python`, `$INFERNIX_GPTQ_PYTHON`, or
`<checkout>/.venv-gptq`), pinned against `tools/gptq/requirements.txt` in preflight; the
converter, the calibration-text render and the canonical verify run in the interpreter that started
this command. The work dir never contains the output directory, a source or the checkout, so a
successful cleanup cannot delete a finished artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from . import gemma4_build as build
from . import gemma4_build_checks as checks
from .gemma4_build import (
    REPO_ROOT,
    BuildError,
    Step,
    default_gptq_python,
    fingerprint_of,
    load_state,
    read_json,
    run_child,
    safe_name,
    sha256_file,
    tail_line,
    write_json,
)

BUILD_SCHEMA = "infernix.gemma4-26b-build/v1"
STATE_SCHEMA = "infernix.gemma4-26b-build-state/v1"
CAPTURE_TOOL = "tools.gptq.wholemodel_capture"
SOLVE_TOOL = "tools.gptq.wholemodel_solve"
PROOF_TOOL = "tools.gptq.wholemodel_producer_proof"
POSTCHECK_TOOL = "tools.gptq.wholemodel_postcheck"
CONVERT_TOOL = "tools.convert.gemma4_26b"
CALIB_TEXT_TOOL = "tools.convert.gemma4_q4"
MAKE_CALIB_TOOL = "tools.gptq.make_calib"
VERIFY_TOOL = "tools.convert.gemma4_q4"
LAYERS = 30
CAPTURE_CONTEXT = 512
CALIBRATION_CHUNKS = 400  # make_calib renders 400 rows; capture uses the first 320
# The frozen chat prefix make_calib/load_calibration require as every row's head (token ids).
GEMMA4_CHAT_PREFIX = "2,105,2364,107,34230,506,2354,236761,106,107,105,4368,107,100,45518,107,101"
# The 26B GPTQ stages import torch, transformers, tokenizers, safetensors and compressed-tensors; they
# do not import llmcompressor, so the 31B pin set does not apply here.
GPTQ26_PINS = ("torch", "transformers", "tokenizers", "safetensors", "compressed-tensors")
# Measured 2026-12-06/07 (llama-local-tooling docs/plans/20261206-dc-26b-gptq-solver-speed.md §5):
# GPU solve 1,975.7 s for 30 layers at 9.20 GiB peak VRAM; CPU is the byte-identical exact route.
SOLVER_VRAM_GIB = 12
SOLVER_RAM_GIB = 40
# Projected per-artifact/per-tree sizes (measured on the retained Dark-Craving 26B build): the work
# tree is ~50 GB, the capture ~28 GB, both solver arms ~25 GB, one artifact ~19 GB. BANKS_GIB is
# format-aware in `projected_disk` (q5 banks and their artifacts run larger).
TREE_GIB = 50
CAPTURE_GIB = 28
BANKS_GIB = 25
ARTIFACT_GIB = 19
DISK_FLOOR_GIB = 100  # keep at least this free on C: and D: after every projected write
GATE_UP_FORMATS = ("q4_g32_fp16", "q4_g64_fp16", "q4_g128_fp16", "q4_g256_fp16", "q5_g64_fp16")
DOWN_FORMATS = ("q4_g32_fp16", "q4_g64_fp16", "q5_g64_fp16")
# The converter's own bank geometry: a coarse gate/up group (g128/g256) is admitted for gate/up
# only, because down's logical K is intermediate=704, which a coarse group does not divide.
COARSE_GATE_UP_FORMATS = ("q4_g128_fp16", "q4_g256_fp16")


@dataclass
class Build26Config:
    """Everything that decides the 26B artifact; launcher settings live in `ServeSettings`."""

    model: Path
    assistant: Path | None
    out_dir: Path
    work_dir: Path
    name: str
    with_vision: bool
    vision_tower: str
    format: str
    down_format: str | None
    expert_format_recipe: Path | None
    calibration_text: Path | None
    capture_dir: Path | None
    capture_results: Path | None  # the cached capture's original run results dir (required with --capture-dir)
    capture_calib_text: Path | None  # explicit rendered-text override for receipts that lack calib_text
    rtn: bool
    solver_device: str
    threads: int
    gpu_cap_gib: float
    device: str  # the converter's device
    python: str = sys.executable
    gptq_python: Path | None = None
    keep_work: bool = False
    serve: bool = True
    mtp_weights: str | None = None
    mtp_head: str | None = None
    text_projections: str = "bf16"
    text_head: str = "bf16"
    source: str = "google/gemma-4-26B-A4B-it"
    revision: str = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    license: str = "Apache-2.0"
    assistant_source: str = "google/gemma-4-26B-A4B-it-assistant"
    assistant_revision: str = "6e5aaaf4c42b98394530b8fda2e95cadd65c151c"

    @property
    def calibrated(self) -> bool:
        return not self.rtn

    @property
    def artifact(self) -> Path:
        return self.out_dir / f"{self.name}.ninfer"

    @property
    def receipts(self) -> tuple[Path, ...]:
        base = str(self.artifact)
        return (self.artifact, Path(base + ".conversion.json"))

    def work(self, *parts: str) -> Path:
        return self.work_dir.joinpath(*parts)


def protected_inputs(cfg: Build26Config) -> tuple[Path, ...]:
    """Explicit external inputs: a build step may read them, never remove, move or rewrite them."""
    given = [cfg.model, cfg.assistant, cfg.calibration_text, cfg.capture_dir, cfg.capture_results,
             cfg.capture_calib_text, cfg.expert_format_recipe, cfg.gptq_python]
    return tuple(Path(path).resolve() for path in given if path is not None)


def build_identity(cfg: Build26Config) -> dict:
    """Facts that decide the artifact; a work dir only resumes under the same identity. Reads inputs, writes nothing."""
    model = cfg.model
    index = model / "model.safetensors.index.json"
    shards = sorted(set(read_json(index)["weight_map"].values())) if index.is_file() else ["model.safetensors"]
    files = {name: build._hash_or_none(model / name)
             for name in ("config.json", "model.safetensors.index.json", "tokenizer.json")}
    files["shards"] = [[name, (model / name).stat().st_size if (model / name).is_file() else None]
                       for name in shards]
    assistant = None
    if cfg.assistant is not None:
        assistant = {"config_sha256": build._hash_or_none(cfg.assistant / "config.json")}
        assistant["weights"] = sorted([path.name, path.stat().st_size]
                                      for path in cfg.assistant.glob("*.safetensors"))
    calibration = None
    if not cfg.rtn:
        if cfg.capture_dir is not None:
            # The rendered text is the capture's receipt-recorded dependency (or the explicit
            # override); its hash identifies the calibration rows a resume is reusing.
            rendered = cfg.capture_calib_text
            if rendered is None:
                try:
                    recorded = _capture_receipt(cfg.capture_dir).get("calib_text")
                    rendered = Path(recorded) if recorded else None
                except (BuildError, OSError, ValueError):
                    rendered = None
            calibration = {"mode": "cached", "capture_dir": str(cfg.capture_dir.resolve()),
                           "capture_results": (str(cfg.capture_results.resolve())
                                               if cfg.capture_results is not None else None),
                           "capture_calib_text": (str(cfg.capture_calib_text.resolve())
                                                  if cfg.capture_calib_text is not None else None),
                           "calib_text_sha256": (sha256_file(rendered)
                                                 if rendered is not None and rendered.is_file() else None)}
        else:
            calibration = {"mode": "fresh", "calibration_text": str(cfg.calibration_text.resolve()),
                           "calibration_text_sha256": build._hash_or_none(cfg.calibration_text)}
    return {
        "schema": BUILD_SCHEMA,
        "model": str(model.resolve()),
        "model_files": files,
        "assistant": str(cfg.assistant.resolve()) if cfg.assistant is not None else None,
        "assistant_files": assistant,
        "with_vision": cfg.with_vision,
        **({"vision_tower": cfg.vision_tower} if cfg.with_vision else {}),
        "name": cfg.name,
        "out_dir": str(cfg.out_dir.resolve()),
        "format": cfg.format,
        "down_format": cfg.down_format,
        "expert_format_recipe": (str(cfg.expert_format_recipe.resolve())
                                 if cfg.expert_format_recipe is not None else None),
        "expert_format_recipe_sha256": (sha256_file(cfg.expert_format_recipe)
                                        if cfg.expert_format_recipe is not None else None),
        "calibration": calibration,
        "rtn": cfg.rtn,
        "solver_device": cfg.solver_device if cfg.calibrated else None,
        "threads": cfg.threads if cfg.calibrated else None,
        "gpu_cap_gib": cfg.gpu_cap_gib if cfg.calibrated else None,
        "device": cfg.device,
        "text_projections": cfg.text_projections,
        "text_head": cfg.text_head,
        "mtp_weights": cfg.mtp_weights,
        "mtp_head": cfg.mtp_head,
        "source": cfg.source,
        "revision": cfg.revision,
        "license": cfg.license,
        "assistant_source": cfg.assistant_source,
        "assistant_revision": cfg.assistant_revision,
    }


def _converter_flags(cfg: Build26Config) -> list[str]:
    """The `gemma4_26b` flags shared by the calibrated convert, the all-token arm and the RTN stock build."""
    if cfg.expert_format_recipe is not None:
        flags = ["--expert-format-recipe", str(cfg.expert_format_recipe)]
    else:
        flags = ["--format", cfg.format]
        if cfg.down_format is not None:
            flags += ["--down-format", cfg.down_format]
    flags += ["--text-projections", cfg.text_projections, "--text-head", cfg.text_head,
              "--source", cfg.source, "--revision", cfg.revision, "--license", cfg.license]
    if cfg.assistant is not None:
        flags += ["--mtp-assistant", str(cfg.assistant), "--assistant-source", cfg.assistant_source,
                  "--assistant-revision", cfg.assistant_revision]
        if cfg.mtp_weights is not None:
            flags += ["--mtp-weights", cfg.mtp_weights]
        if cfg.mtp_head is not None:
            flags += ["--mtp-head", cfg.mtp_head]
    else:
        flags.append("--no-mtp")
    if cfg.with_vision:
        flags += ["--with-vision", "--vision-tower", cfg.vision_tower]
    return flags


def _expert_method_label(cfg: Build26Config) -> str:
    tag = "recipe" if cfg.expert_format_recipe is not None else cfg.format.removesuffix("_fp16")
    return f"gptq_{tag}_{cfg.solver_device}"


def _recipe_groups(cfg: Build26Config) -> list[tuple[tuple[int, ...], str, str | None]]:
    """Exact (layers, gate_up, down) solve groups for an expert-format recipe.

    The solver takes one `--format`/`--down-format` per invocation and one contiguous `--layers`
    span, so a heterogeneous recipe is solved as one grouped solve per distinct (gate_up, down)
    pair, each group's layers listed exactly. A group whose layers are not contiguous is split
    into contiguous runs: never widened into a span that would re-solve another group's layers in
    the wrong format. A uniform recipe collapses to one group.
    """
    from .gemma4_expert_recipe import load_recipe, resolve_expert_formats

    config = json.loads((cfg.model / "config.json").read_text(encoding="utf-8"))
    text = config["text_config"] if isinstance(config.get("text_config"), dict) else config
    doc = load_recipe(cfg.expert_format_recipe, layers=LAYERS, experts=int(text["num_experts"]))
    formats = resolve_expert_formats(
        doc, layers=LAYERS, experts=int(text["num_experts"]),
        hidden=int(text["hidden_size"]), intermediate=int(text["moe_intermediate_size"]),
    )
    groups: dict[tuple[str, str | None], list[int]] = {}
    for layer in range(LAYERS):
        roles = formats[layer]
        key = (roles["gate_up"], roles["down"])
        groups.setdefault(key, []).append(layer)
    spans: list[tuple[tuple[int, ...], str, str | None]] = []
    for (gate_up, down), layers in sorted(groups.items(), key=lambda item: item[1][0]):
        runs: list[list[int]] = []
        for layer in layers:
            if runs and layer == runs[-1][-1] + 1:
                runs[-1].append(layer)
            else:
                runs.append([layer])
        for run in runs:
            spans.append((tuple(run), gate_up, down))
    return spans


def _solve_steps(cfg: Build26Config, banks: Path, results: Path, tree: Path,
                 capture: Path) -> list[Step]:
    """One solve step per format group; a uniform build is a single 0-29 step.

    `--classes` and `--proof` are this build's own results (the capture's results directory is a
    read-only input, never where this build writes), and `--results` is the solver's output dir.
    """
    if cfg.expert_format_recipe is not None:
        groups = _recipe_groups(cfg)
    else:
        groups = [(tuple(range(LAYERS)), cfg.format, cfg.down_format)]
    steps = []
    for index, (layers, gate_up, down) in enumerate(groups):
        first, last = layers[0], layers[-1]
        # The solver takes one inclusive `--layers` span; a noncontiguous group would be widened
        # into a span that re-solves another group's layers in the wrong format, so it is solved
        # as exact runs (see `_recipe_groups`), each run one contiguous span.
        span = f"{first}-{last}"
        argv = [str(cfg.gptq_python), "-m", SOLVE_TOOL, "--tree", str(tree), "--capture", str(capture),
                "--out", str(banks), "--results", str(results), "--classes",
                str(results / "class-counts.json"), "--proof", str(results / "producer-proof.json"),
                "--layers", span, "--threads", str(cfg.threads), "--gpu-cap-gib",
                str(cfg.gpu_cap_gib), "--solver-device", cfg.solver_device, "--format", gate_up]
        if down is not None and down != gate_up:
            argv += ["--down-format", down]
        steps.append(Step(
            "solve" if index == 0 else f"solve-{index}",
            f"Solve the routed and all-token GPTQ banks for layers {span} ({gate_up}"
            + (f"/{down} down" if down and down != gate_up else "")
            + f"; {cfg.solver_device})",
            40, argv,
            outputs=(banks / f"layer-{last:02d}.json",),
            note="resumes from complete layer manifests whose hashes, formats and solver device match",
        ))
    return steps


def build_plan(cfg: Build26Config) -> list[Step]:
    """The ordered steps with their exact commands. Pure: touches no file."""
    tree = cfg.work("tree")
    capture = cfg.capture_dir if cfg.capture_dir is not None else cfg.work("capture")
    # The capture run's own results directory (it writes down-precision.json and bit-identity.json
    # there) and this build's results directory are distinct on the cached route: the capture's
    # directory is a read-only input and must never be written by this build.
    capture_results = cfg.work("capture-results")
    results = cfg.work("results")
    banks = cfg.work("banks")
    stock = cfg.work("stock") / f"{cfg.name}-stock.ninfer"
    alltoken = cfg.work("alltoken") / f"{cfg.name}-alltoken.ninfer"
    steps: list[Step] = []
    if cfg.calibrated:
        if cfg.capture_dir is None:
            calib_text = cfg.work("calibration-text.txt")
            calib_pt = cfg.work("calib.pt")
            steps += [
                Step("calibration-text", "Render the source text as 400 chat-prefixed 512-token chunks", 1,
                     [cfg.python, "-m", CALIB_TEXT_TOOL, "calibration-text", "--tokenizer",
                      str(cfg.model / "tokenizer.json"), "--source", str(cfg.calibration_text),
                      "--prefix-ids", GEMMA4_CHAT_PREFIX, "--chunks", str(CALIBRATION_CHUNKS),
                      "--ctx-size", str(CAPTURE_CONTEXT), "--out", str(calib_text)],
                     outputs=(calib_text,),
                     note="the render receipt must show chunks 400 and skipped 0; a short render "
                          "is refused before the tree is built"),
                Step("check-render", "Check the rendered calibration text has exactly 400 clean rows", 1,
                     call=check_render_receipt,
                     note="chunks 400 and skipped 0; a short render is refused before the tree"),
                Step("make-calib", "Tokenize the rendered chunks into the 400 x 512 int32 rows", 1,
                     [str(cfg.gptq_python), "-m", MAKE_CALIB_TOOL, "--text", str(calib_text),
                      "--tokenizer", str(cfg.model / "tokenizer.json"), "--out", str(calib_pt),
                      "--context", str(CAPTURE_CONTEXT)],
                     outputs=(calib_pt,)),
                Step("tree", f"Write the {LAYERS}-layer BF16 text tree the capture and solver load (about 50 GB)",
                     25, [str(cfg.gptq_python), "-m", CAPTURE_TOOL, "build-tree", "--model", str(cfg.model),
                          "--out", str(tree), "--layers", str(LAYERS)],
                     outputs=(tree / "build-receipt.json",),
                     note="an interrupted tree dir is removed and rebuilt; the source is never touched"),
                Step("check-calib", "Validate the rendered calibration rows before the capture", 1,
                     call=check_calib_rows,
                     note="int32 [400, 512], every row starts with the frozen chat prefix; a short or "
                          "malformed render fails here, not after the capture"),
            ]
            calib_pt_arg = str(calib_pt)
            calib_text_arg = str(calib_text)
            tree_arg = str(tree)
            capture_results_arg = str(capture_results)
            steps += [
                Step("capture", "Capture the 320-window activation shards (resumable; about 25 min on the GPU)",
                     30, [str(cfg.gptq_python), "-m", CAPTURE_TOOL, "capture", "--dc", str(cfg.model),
                          "--calib-pt", calib_pt_arg,
                          "--calib-text", calib_text_arg, "--tree", tree_arg, "--out", str(capture),
                          "--results", capture_results_arg, "--gpu-cap-gib", str(cfg.gpu_cap_gib)],
                     outputs=(capture / "capture-receipt.json",),
                     note="resumes from complete shards whose producer receipt matches this run"),
            ]
        else:
            steps.append(Step(
                "capture", "Validate the read-only cached capture against this run's inputs", 1,
                call=check_cached_capture,
                note="the capture directory is never written; its tree, calibration tensor and "
                     "rendered text come from its receipt, and that rendered text is re-tokenized "
                     "and compared to the capture's calibration tensor",
            ))
            # The cached route is a read-only dependency bundle: every later stage uses the tree,
            # calibration tensor and rendered text the capture's own receipt names, plus the
            # original capture run's results directory (given explicitly, never guessed). Only the
            # producer proof reads that directory (down-precision.json); verify, classes, proof,
            # solve and every other write land in this build's work/results, so a reused results
            # directory is never rewritten.
            bundle = cached_capture_bundle(cfg)
            calib_pt_arg = str(bundle["calib_pt"])
            calib_text_arg = str(bundle["calib_text"])
            tree_arg = str(bundle["tree"])
            capture_results_arg = str(bundle["results"])
        steps += [
            Step("capture-verify", "Verify every capture shard against the producer identity", 5,
                 [str(cfg.gptq_python), "-m", CAPTURE_TOOL, "verify", "--dc", str(cfg.model),
                  "--calib-pt", calib_pt_arg,
                  "--calib-text", calib_text_arg, "--tree", tree_arg, "--out", str(capture),
                  "--results", str(results)],
                 outputs=(results / "capture-verify.json",)),
            Step("classes", "Classify the 3,840 expert cells from the capture's router ids", 5,
                 [str(cfg.gptq_python), "-m", CAPTURE_TOOL, "classes", "--dc", str(cfg.model),
                  "--calib-pt", calib_pt_arg,
                  "--calib-text", calib_text_arg, "--tree", tree_arg, "--out", str(capture),
                  "--results", str(results)],
                 outputs=(results / "class-counts.json",)),
            Step("producer-proof", "Prove the production producer matches the captured eager control", 5,
                 [str(cfg.gptq_python), "-m", PROOF_TOOL, "--tree", tree_arg, "--capture", str(capture),
                 "--results", capture_results_arg, "--out", str(results / "producer-proof.json"),
                 "--gpu-cap-gib", str(cfg.gpu_cap_gib)],
                 outputs=(results / "producer-proof.json",)),
        ]
        steps += _solve_steps(cfg, banks, results, Path(tree_arg), capture)
        steps += [
            Step("convert", "Assemble the artifact with the solved routed banks (the converter verifies storage)",
                 5, [cfg.python, "-m", CONVERT_TOOL, str(cfg.model), str(cfg.artifact)]
                 + _converter_flags(cfg)
                 + ["--expert-bank-dir", str(banks / "routed"), "--expert-arm", "routed",
                    "--expert-method-label", _expert_method_label(cfg), "--device", cfg.device],
                 outputs=cfg.receipts, external=True),
            Step("stock", "Build the RTN stock artifact of the same source for the postcheck (about 2 min)",
                 5, [cfg.python, "-m", CONVERT_TOOL, str(cfg.model), str(stock)] + _converter_flags(cfg)
                 + ["--device", cfg.device],
                 outputs=(stock,)),
            Step("alltoken", "Build the all-token-arm artifact of the same source (the postcheck's second arm)",
                 5, [cfg.python, "-m", CONVERT_TOOL, str(cfg.model), str(alltoken)]
                 + _converter_flags(cfg)
                 + ["--expert-bank-dir", str(banks / "alltoken"), "--expert-arm", "alltoken",
                    "--expert-method-label", _expert_method_label(cfg).replace("gptq_", "gptq_alltoken_"),
                    "--device", cfg.device],
                 outputs=(alltoken,)),
            Step("postcheck", "Assert the calibrated artifact differs from stock only in the 30 banks",
                 5, [cfg.python, "-m", POSTCHECK_TOOL, "--stock", str(stock), "--routed", str(cfg.artifact),
                     "--alltoken", str(alltoken), "--out", str(results / "postcheck.json")],
                 outputs=(results / "postcheck.json",)),
        ]
    else:
        steps.append(Step("convert", "Assemble the artifact with RTN expert banks (the converter verifies storage)",
                          5, [cfg.python, "-m", CONVERT_TOOL, str(cfg.model), str(cfg.artifact)]
                          + _converter_flags(cfg) + ["--device", cfg.device],
                          outputs=cfg.receipts, external=True))
    steps += [
        Step("receipt-check", "Check the converter's receipt (output, files, payload, provenance)", 1,
             call=check_receipt),
        Step("verify", "Canonical artifact verification: every object, headers, lengths, encodings, hashes", 2,
             [cfg.python, "-m", VERIFY_TOOL, "verify", "--artifact", str(cfg.artifact)],
             outputs=(cfg.work("verify.json"),),
             note="the verifier prints its receipt to stdout; the step log records it"),
        Step("finalize", "Write the build receipt, BUILD-SUMMARY.md and the launcher", 1, call=finalize,
             outputs=finalize_outputs(cfg), external=True),
    ]
    return steps


def finalize_outputs(cfg: Build26Config) -> tuple[Path, ...]:
    outputs = [cfg.out_dir / "BUILD-SUMMARY.md", cfg.out_dir / f"{cfg.name}.gemma4-26b-build.json"]
    if cfg.serve:
        outputs.append(cfg.out_dir / f"serve-{cfg.name}.cmd")
    return tuple(outputs)


# ---------------------------------------------------------------- verification


def check_receipt(builder: "Builder26") -> None:
    """The converter writes a `pipeline.convert` receipt; confirm it names this artifact and is complete.

    The 26B receipt has no `status`/`artifact` key (those belong to the 31B `gemma4_q4_cli` receipt).
    It records `output`, the split `files`, `payload_bytes`, `artifact_id` and `provenance`. The canonical
    `verify` stage re-reads every object; this step only confirms the receipt describes the file on disk.
    """
    cfg = builder.cfg
    receipt_path = Path(str(cfg.artifact) + ".conversion.json")
    if not receipt_path.is_file():
        raise BuildError(f"converter receipt missing: {receipt_path}")
    receipt = read_json(receipt_path)
    if receipt.get("output") != str(cfg.artifact):
        raise BuildError(f"converter receipt names {receipt.get('output')!r}, not {cfg.artifact}")
    files = receipt.get("files")
    if not isinstance(files, list) or not files:
        raise BuildError("converter receipt has no artifact files")
    payload = receipt.get("payload_bytes")
    if not isinstance(payload, int) or payload <= 0:
        raise BuildError(f"converter receipt payload_bytes is {payload!r}")
    if not receipt.get("artifact_id"):
        raise BuildError("converter receipt has no artifact_id")
    provenance = receipt.get("provenance") or {}
    # The converter writes the recipe's resolved per-role formats: one format when every layer
    # agrees, "mixed" only when the role actually varies. Derive the expectation from the same
    # resolution the converter runs, never a blanket "mixed" for every recipe.
    expected = _expected_receipt_formats(cfg)
    if provenance.get("expert_format") != expected[0]:
        raise BuildError(f"converter receipt expert_format is {provenance.get('expert_format')!r}, "
                         f"expected {expected[0]!r}")
    if provenance.get("expert_down_format") != expected[1]:
        raise BuildError(f"converter receipt expert_down_format is {provenance.get('expert_down_format')!r}, "
                         f"expected {expected[1]!r}")
    if not cfg.artifact.is_file() or cfg.artifact.stat().st_size == 0:
        raise BuildError(f"{cfg.artifact} is missing or empty")
    builder.log(f"receipt ok: {len(files)} files, {payload} payload bytes, artifact {receipt['artifact_id']}")


def _expected_receipt_formats(cfg: Build26Config) -> tuple[str, str]:
    """The (gate_up, down) expert_format strings the converter's receipt must carry.

    The converter (`gemma4_26b`) resolves a recipe per layer and writes the single format when
    every layer agrees for that role, else "mixed". A uniform recipe and a recipe that varies
    only the down projection therefore keep their real format names, not a blanket "mixed".
    """
    if cfg.expert_format_recipe is None:
        return cfg.format, cfg.down_format or cfg.format
    from .gemma4_expert_recipe import load_recipe, resolve_expert_formats

    config = json.loads((cfg.model / "config.json").read_text(encoding="utf-8"))
    text = config["text_config"] if isinstance(config.get("text_config"), dict) else config
    doc = load_recipe(cfg.expert_format_recipe, layers=LAYERS, experts=int(text["num_experts"]))
    formats = resolve_expert_formats(
        doc, layers=LAYERS, experts=int(text["num_experts"]),
        hidden=int(text["hidden_size"]), intermediate=int(text["moe_intermediate_size"]),
    )
    gate_up = {roles["gate_up"] for roles in formats.values()}
    down = {roles["down"] for roles in formats.values()}
    return (gate_up.pop() if len(gate_up) == 1 else "mixed",
            down.pop() if len(down) == 1 else "mixed")


def _capture_receipt(capture: Path) -> dict:
    receipt_path = capture / "capture-receipt.json"
    if not receipt_path.is_file():
        raise BuildError(f"{capture} has no capture-receipt.json: it is not a completed capture directory")
    receipt = read_json(receipt_path)
    if receipt.get("complete") is not True:
        raise BuildError(f"{capture} is not a completed capture (capture-receipt.json says "
                         f"complete={receipt.get('complete')!r})")
    return receipt


def _capture_inputs(cfg: Build26Config, capture: Path) -> tuple[Path, Path]:
    """The (tree, calib_pt) a cached capture was made from, read from its own receipt."""
    receipt = _capture_receipt(capture)
    tree = Path(receipt.get("tree") or "")
    calib_pt = Path(receipt.get("calib_pt") or "")
    if not tree.is_dir() or not (tree / "build-receipt.json").is_file():
        raise BuildError(f"{capture} names tree {tree}, which has no build-receipt.json; the capture is "
                         "incomplete or foreign")
    if not calib_pt.is_file():
        raise BuildError(f"{capture} names calibration {calib_pt}, which does not exist")
    return tree, calib_pt


def cached_capture_bundle(cfg: Build26Config) -> dict[str, Path]:
    """The read-only dependency bundle a cached capture needs: tree, calib tensor, rendered text, results.

    The tree, calibration tensor and rendered calibration text come from the capture's own receipt
    (`tree`, `calib_pt`, `calib_text`). Receipts written before `calib_text` was recorded may lack
    it; then the rendered text must be given explicitly with `--capture-calib-text` (never guessed
    as a sibling). The original capture run's results directory is not recorded by the receipt, so
    it must be given explicitly with `--capture-results`; the builder never guesses a sibling.
    """
    receipt = _capture_receipt(cfg.capture_dir)
    tree, calib_pt = _capture_inputs(cfg, cfg.capture_dir)
    calib_text = Path(receipt.get("calib_text") or "") if receipt.get("calib_text") else None
    if calib_text is None:
        calib_text = cfg.capture_calib_text
        if calib_text is None:
            raise BuildError(f"{cfg.capture_dir}'s capture receipt records no calib_text: pass "
                             "--capture-calib-text <rendered calibration-text file> so the capture's "
                             "rendered input is an explicit dependency, not a guessed sibling")
    results = cfg.capture_results
    if results is None:
        raise BuildError(f"--capture-dir {cfg.capture_dir} needs --capture-results <dir>: the original "
                         "capture run's results directory (down-precision.json, bit-identity.json) is "
                         "not recorded in the capture receipt and is never guessed")
    if not (results / "down-precision.json").is_file():
        raise BuildError(f"--capture-results {results} has no down-precision.json: it is not the "
                         "original capture run's results directory")
    if not (results / "bit-identity.json").is_file():
        raise BuildError(f"--capture-results {results} has no bit-identity.json: it is not the "
                         "original capture run's results directory")
    return {"tree": tree, "calib_pt": calib_pt, "calib_text": calib_text, "results": results}


def verify_capture_identity(cfg: Build26Config, capture: Path) -> None:
    """A cached capture must name this run's tree, tokenizer and calibration rows, or the run refuses.

    The capture directory is read-only: nothing here writes. The tree, calibration tensor and
    rendered text come from the capture's own receipt, not from this run's work dir, because a
    cached capture was made elsewhere. The rendered rows are re-tokenized and compared to the
    capture's recorded calibration tensor, so a stale or foreign calibration text is refused.
    """
    receipt = _capture_receipt(capture)
    tree, calib_pt = _capture_inputs(cfg, capture)
    producer = receipt.get("producer", {})
    expected = {
        "tree_config_sha256": sha256_file(tree / "config.json"),
        "tree_index_sha256": sha256_file(tree / "model.safetensors.index.json"),
        "source_config_sha256": sha256_file(cfg.model / "config.json"),
        "source_index_sha256": sha256_file(cfg.model / "model.safetensors.index.json"),
        "tokenizer_sha256": sha256_file(cfg.model / "tokenizer.json"),
        "calib_pt_sha256": sha256_file(calib_pt),
    }
    wrong = [key for key, value in expected.items() if producer.get(key) != value]
    if wrong:
        raise BuildError(f"{capture} was captured for different inputs ({', '.join(wrong)}); it is a foreign "
                         "capture for this model/calibration. Point --capture-dir at a capture of this tree, "
                         "or drop it to capture fresh.")
    # The calibration identity: the capture's rendered text must re-tokenize to its tensor. The
    # rendered text is a receipt-recorded dependency (or the explicit --capture-calib-text
    # override for old receipts), never the fresh route's raw source text.
    _check_calibration_text(cfg, cached_capture_bundle(cfg)["calib_text"], calib_pt)


def _check_calibration_text(cfg: Build26Config, rendered_text: Path, calib_pt: Path) -> None:
    """Re-tokenize the capture's rendered calibration text and compare it to its tensor.

    This is the non-tautological half of the cached identity: the receipt's `calib_pt_sha256`
    only proves the tensor was not edited after the capture; this proves the tensor is the
    render of the rendered text the capture names or the user supplied for an old receipt.
    """
    import torch
    from tokenizers import Tokenizer

    from tools.gptq.make_calib import calibration_rows

    prefix = [int(value) for value in GEMMA4_CHAT_PREFIX.split(",")]
    tokenizer = Tokenizer.from_file(str(cfg.model / "tokenizer.json"))
    rows = calibration_rows(rendered_text.read_text(encoding="utf-8"), tokenizer,
                            CAPTURE_CONTEXT, prefix)
    expected = torch.tensor(rows, dtype=torch.int32)
    stored = torch.load(calib_pt, map_location="cpu")
    if stored.dtype != torch.int32 or stored.ndim != 2 or stored.shape[1] != CAPTURE_CONTEXT:
        raise BuildError(f"{calib_pt} is {stored.dtype} {tuple(stored.shape)}, expected int32 "
                         f"[rows, {CAPTURE_CONTEXT}]")
    if not torch.equal(stored, expected):
        raise BuildError(f"the calibration text re-tokenizes to rows that differ from {calib_pt}: the "
                         "cached capture was made from a different calibration. Point --capture-dir at "
                         "the capture made from this text (or pass the matching --capture-calib-text for "
                         "an old receipt), or drop --capture-dir to capture fresh.")


def check_render_receipt(builder: "Builder26") -> None:
    """The fresh route's first gate: the render receipt shows exactly 400 clean chunks, zero skipped.

    `calibration-text` silently skips chunks that do not re-encode cleanly, and `make_calib` does
    not enforce the row count, so a short render would only surface at `capture` (after the tree
    was built). This refuses it before the tree, with an actionable message.
    """
    cfg = builder.cfg
    receipt_path = cfg.work("calibration-text.json")
    if not receipt_path.is_file():
        raise BuildError(f"calibration-text wrote no receipt at {receipt_path}: the render did not "
                         "complete; rerun the build")
    receipt = read_json(receipt_path)
    chunks, skipped = receipt.get("chunks"), receipt.get("skipped")
    if chunks != CALIBRATION_CHUNKS or skipped != 0:
        raise BuildError(f"calibration-text rendered {chunks} chunks with {skipped} skipped; the "
                         f"capture needs exactly {CALIBRATION_CHUNKS} clean rows. Use a longer or "
                         "cleaner source text (or fewer chunks) and rerun.")
    builder.log(f"render ok: {chunks} chunks, {skipped} skipped")


def check_calib_rows(builder: "Builder26") -> None:
    """The fresh route's pre-capture gate: the rendered rows are exactly 400 clean int32 512-token rows.

    `calibration-text` silently skips chunks that do not re-encode cleanly and `make_calib` does
    not enforce the row count, so a short render would only surface at `capture` (after the tree
    was built). This checks the render receipt and the written tensor before the capture starts.
    """
    cfg = builder.cfg
    calib_text = cfg.work("calibration-text.txt")
    calib_pt = cfg.work("calib.pt")
    receipt_path = calib_text.with_suffix(".json")
    if not receipt_path.is_file():
        raise BuildError(f"calibration-text wrote no receipt at {receipt_path}: the render did not "
                         "complete; rerun the build")
    receipt = read_json(receipt_path)
    chunks, skipped = receipt.get("chunks"), receipt.get("skipped")
    if chunks != CALIBRATION_CHUNKS or skipped != 0:
        raise BuildError(f"calibration-text rendered {chunks} chunks with {skipped} skipped; the "
                         f"capture needs exactly {CALIBRATION_CHUNKS} clean rows. Use a longer or "
                         "cleaner source text (or fewer chunks) and rerun.")
    import torch

    if not calib_pt.is_file():
        raise BuildError(f"{calib_pt} is missing: make-calib did not write the calibration tensor")
    stored = torch.load(calib_pt, map_location="cpu")
    if stored.dtype != torch.int32 or tuple(stored.shape) != (CALIBRATION_CHUNKS, CAPTURE_CONTEXT):
        raise BuildError(f"{calib_pt} is {stored.dtype} {tuple(stored.shape)}, expected int32 "
                         f"[{CALIBRATION_CHUNKS}, {CAPTURE_CONTEXT}]")
    prefix = [int(value) for value in GEMMA4_CHAT_PREFIX.split(",")]
    head = torch.tensor(prefix, dtype=torch.int32).expand(CALIBRATION_CHUNKS, -1)
    if not torch.equal(stored[:, : len(prefix)], head):
        raise BuildError(f"{calib_pt} rows do not all start with the frozen chat prefix")
    builder.log(f"calibration rows ok: int32 {tuple(stored.shape)}, {skipped} skipped")


def check_cached_capture(builder: "Builder26") -> None:
    """The cached-route 'capture' step: validate the read-only capture without writing to it."""
    cfg = builder.cfg
    capture = cfg.capture_dir
    bundle = cached_capture_bundle(cfg)
    verify_capture_identity(cfg, capture)
    builder.log(f"cached capture ok: tree {bundle['tree']}, calibration {bundle['calib_pt']}, "
                f"text {bundle['calib_text']}, results {bundle['results']}")


# ---------------------------------------------------------------- finalize


def build_info(builder: "Builder26") -> dict:
    cfg = builder.cfg
    return {
        "schema": BUILD_SCHEMA,
        "name": cfg.name,
        "artifact": str(cfg.artifact),
        "artifact_bytes": cfg.artifact.stat().st_size if cfg.artifact.is_file() else None,
        "model": str(cfg.model),
        "assistant": str(cfg.assistant) if cfg.assistant else None,
        "with_vision": cfg.with_vision,
        "vision_tower": cfg.vision_tower if cfg.with_vision else None,
        "format": cfg.format,
        "down_format": cfg.down_format,
        "expert_format_recipe": str(cfg.expert_format_recipe) if cfg.expert_format_recipe else None,
        "calibrated": cfg.calibrated,
        "calibration": ("cached capture" if cfg.capture_dir is not None else "fresh capture")
        if cfg.calibrated else "rtn (uncalibrated)",
        "solver_device": cfg.solver_device if cfg.calibrated else None,
        "device": cfg.device,
        "steps": [{"id": name, "status": rec.get("status"), "seconds": rec.get("seconds")}
                  for name, rec in builder.state["steps"].items()],
        "revision": builder.revision,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def render_summary(info: dict) -> str:
    steps = "\n".join(f"| {s['id']} | {s['status']} | {(s['seconds'] or 0):.0f} |" for s in info["steps"])
    return "\n".join([
        f"# {info['name']}",
        "",
        "Built by `python -m tools.convert.gemma4_26b_build` for `infernix-serve`.",
        "",
        "## What you built",
        "",
        f"- Model: {info['model']}",
        f"- Expert banks: {info['format']}"
        + (f" gate/up, {info['down_format']} down" if info["down_format"] else "")
        + (f" (per-layer recipe {info['expert_format_recipe']})" if info["expert_format_recipe"] else ""),
        f"- Calibration: {info['calibration']}"
        + (f", solver device {info['solver_device']}" if info["solver_device"] else ""),
        f"- MTP assistant: {info['assistant'] or 'none (--no-mtp)'}",
        f"- Vision: {'tower ' + str(info['vision_tower']) if info['with_vision'] else 'text only'}",
        f"- Artifact: {info['artifact']} ({info['artifact_bytes']} bytes)",
        "",
        "## Steps",
        "",
        "| step | status | seconds |",
        "|---|---|---|",
        steps,
        "",
        f"Engine revision {info['revision']}; built {info['built']}.",
        "",
    ])


def finalize(builder: "Builder26") -> None:
    cfg = builder.cfg
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    # This callable is the receipt writer, so its own state record is still `running` when
    # build_info composes the steps; mark it done first or the receipt and summary permanently
    # report finalize as running even though the run completed.
    record = builder.state["steps"].get("finalize")
    if record is not None and record.get("status") == "running":
        record["status"] = "done"
        started = record.get("started")
        if started is not None:
            record["seconds"] = max(0.0, time.time() - time.mktime(time.strptime(started, "%Y-%m-%dT%H:%M:%S")))
    info = build_info(builder)
    write_json(cfg.out_dir / f"{cfg.name}.gemma4-26b-build.json", info)
    (cfg.out_dir / "BUILD-SUMMARY.md").write_text(render_summary(info), encoding="utf-8")
    if cfg.serve and builder.server_exe is not None:
        from . import gemma4_build_launcher as launcher_tools

        info_obj = builder.read_artifact_info()
        profile = launcher_tools.artifact_profile(info_obj, profile="dc26b-general")
        launcher_tools.write_launcher(
            cfg.out_dir / f"serve-{cfg.name}.cmd", cfg.artifact, builder.server_exe, profile,
            cuda_bin=builder.serve.cuda_bin, info=info_obj, vision=cfg.with_vision,
        )
        builder.log(f"wrote {cfg.out_dir / f'serve-{cfg.name}.cmd'}")


# ---------------------------------------------------------------- runner


class Builder26:
    """Runs the 26B plan in order, skipping steps whose done-marker matches, and records every step."""

    def __init__(
        self,
        cfg: Build26Config,
        steps: list[Step],
        identity: dict,
        serve=None,
        *,
        server_exe: Path | None = None,
        runner=run_child,
        out=print,
        artifact_info=None,
    ):
        self.cfg, self.steps, self.identity = cfg, steps, identity
        self.protected = protected_inputs(cfg)
        self.server_exe = server_exe
        self.serve = serve
        self.disk_free = lambda path: shutil.disk_usage(path).free
        self.runner, self.out = runner, out
        self.artifact_info = artifact_info
        self.fingerprint = fingerprint_of(identity)
        self.state: dict = {}
        self.revision = ""
        self._log_path: Path | None = None

    @property
    def state_path(self) -> Path:
        return self.cfg.work("build-state.json")

    def save(self) -> None:
        write_json(self.state_path, self.state)

    def read_artifact_info(self):
        from . import gemma4_build_launcher as launcher_tools

        if self.artifact_info is None:
            self.artifact_info = launcher_tools.artifact_info(self.cfg.artifact)
        return self.artifact_info

    def open_work_dir(self) -> None:
        state = load_state(self.cfg.work_dir, self.fingerprint, self.identity)
        if state is not None:
            self.state = state
            return
        work = self.cfg.work_dir
        work.mkdir(parents=True, exist_ok=True)
        (work / "logs").mkdir(exist_ok=True)
        self.state = {"schema": STATE_SCHEMA, "fingerprint": self.fingerprint, "identity": self.identity,
                      "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": {}}
        self.save()

    def remove(self, path: Path) -> None:
        owner = build.overlapping_input(path, self.protected)
        if owner is not None:
            raise BuildError(f"refusing to remove {path}: it is or contains the explicit input {owner}")
        build.remove_path(path)

    def check_ownership(self) -> None:
        for step in self.steps:
            for path in step.outputs or ():
                owner = build.overlapping_input(path, self.protected)
                if owner is not None:
                    raise BuildError(f"step {step.id} would own {path}, which is or contains the explicit input "
                                     f"{owner}: a build never removes or rewrites its inputs")

    def check_outputs_free(self) -> None:
        for step in self.steps:
            if step.id in self.state["steps"]:
                continue
            for path in step.outputs or ():
                if path.exists():
                    raise BuildError(f"Output already exists: {path}. This build never overwrites; choose another "
                                     "--name or --out-dir, or move the file away.")

    def step_key(self, step: Step) -> str:
        args = step.argv[1:] if step.argv else [step.id]
        return hashlib.sha256(json.dumps([self.fingerprint, step.id, args, step.env]).encode()).hexdigest()

    def log(self, message: str) -> None:
        if self._log_path is not None:
            with self._log_path.open("a", encoding="utf-8") as stream:
                stream.write(message + "\n")

    def finished(self, step: Step) -> bool:
        record = self.state["steps"].get(step.id)
        if not record or record.get("status") != "done" or record.get("key") != self.step_key(step):
            return False
        pruned = set(record.get("pruned", []))
        return all(path.exists() or str(path) in pruned for path in step.outputs or ())

    def run_step(self, index: int, step: Step) -> None:
        total = len(self.steps)
        if self.finished(step):
            self.out(f"[{index}/{total}] {step.id}: already done, skipped")
            return
        for path in step.outputs or ():
            owned = not step.external or step.id in self.state["steps"]
            if not owned:
                continue
            if path.exists():
                self.remove(path)
            elif step.id == "tree" and path.parent.exists() and not path.parent.is_symlink():
                # build-tree refuses an existing out dir, so an interrupted tree (killed after the
                # step exited 0 but before the state was saved) is pruned. Only a directory this
                # build owns is pruned: the tree dir must be inside this build's own work dir, so a
                # reused tree, capture, results, checkout or output can never be deleted.
                work = self.cfg.work_dir.resolve()
                parent = path.parent.resolve()
                if parent == work or work in parent.parents:
                    self.remove(path.parent)
        self._log_path = self.cfg.work("logs", f"{index:02d}-{step.id}.log")
        started = time.time()
        self.out(f"[{index}/{total}] {step.id}: {step.title}; log {self._log_path}")
        self.state["steps"][step.id] = {"status": "running", "key": self.step_key(step),
                                        "log": str(self._log_path),
                                        "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.save()
        try:
            if step.call is not None:
                step.call(self)
                code = 0
            else:
                code = self.runner(step.argv, self._log_path, step.env, REPO_ROOT, lambda last: None)
                if step.id == "verify":
                    self.cfg.work("verify.json").write_text(
                        self._log_path.read_text(encoding="utf-8"), encoding="utf-8")
        except BaseException as error:
            self.state["steps"][step.id].update(status="failed", seconds=time.time() - started, error=str(error))
            self.save()
            raise
        if code != 0:
            self.state["steps"][step.id].update(status="failed", seconds=time.time() - started,
                                                error=f"exit code {code}")
            self.save()
            raise BuildError(f"step {step.id} failed (exit code {code}). Log: {self._log_path}\n"
                             f"    last line: {tail_line(self._log_path)}\n"
                             "    Fix the cause and rerun the same command: finished steps are skipped.")
        self.state["steps"][step.id].update(status="done", seconds=time.time() - started,
                                            finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
        self.save()
        self.out(f"[{index}/{total}] {step.id}: done in {self.state['steps'][step.id]['seconds'] / 60:.1f} min")

    def run(self) -> None:
        self.check_ownership()
        self.open_work_dir()
        self.check_outputs_free()
        self.cfg.out_dir.mkdir(parents=True, exist_ok=True)
        for index, step in enumerate(self.steps, 1):
            try:
                self.run_step(index, step)
            except Exception as error:
                message = str(error) if isinstance(error, BuildError) else f"step {step.id} failed: {error}"
                raise BuildError(message) from error

    def cleanup(self) -> bool:
        """Delete this build's own work dir after success; returns whether it did.

        The work dir never contains the output directory, a source or the checkout (resolve_config
        refuses those), so a successful cleanup cannot delete a finished artifact.
        """
        if not self.cfg.keep_work:
            work = self.cfg.work_dir.resolve()
            protected = [self.cfg.out_dir.resolve(), self.cfg.model.resolve(), REPO_ROOT.resolve()]
            if self.cfg.assistant:
                protected.append(self.cfg.assistant.resolve())
            if self.cfg.capture_dir is not None:
                protected += [self.cfg.capture_dir.resolve()]
                if self.cfg.capture_results is not None:
                    protected.append(self.cfg.capture_results.resolve())
            if any(work == item or work in item.parents for item in protected):
                raise BuildError(f"refusing to delete {work}: it contains the output, a source or the checkout")
            build.remove_path(work)
            return True
        return False


# ---------------------------------------------------------------- CLI


def build26_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m tools.convert.gemma4_26b_build",
        description="Build a Gemma 4 26B-A4B .ninfer in one command: calibrated routed-GPTQ banks from your own "
                    "calibration text (or a verified capture cache), or explicit --rtn bring-up banks; then the "
                    "converter, the postcheck, canonical verification, receipts and a 26B launcher profile.",
    )
    add = parser.add_argument
    add("--model", required=True, type=Path,
        help="pinned 26B-A4B checkpoint directory (BF16, 30 layers, 128 experts; only read)")
    add("--out-dir", required=True, type=Path, help="where the artifact and receipts go; never overwritten")
    add("--work-dir", type=Path, default=None,
        help="scratch and resume state (default: <out-dir>/work-<name>); put it on a big fast drive")
    add("--name", help="artifact name (default: <model dir>-26b)")
    add("--assistant", type=Path, help="Gemma4AssistantForCausalLM directory embedded as the mtp component")
    add("--no-mtp", action="store_true", help="build without the MTP assistant (pass this or --assistant)")
    add("--mtp-weights", choices=("bf16", "fp8", "q4_g32"), default=None,
        help="assistant layer projection storage (default fp8)")
    add("--mtp-head", choices=("bf16", "fp8", "q4_g32"), default=None,
        help="assistant vocabulary head storage (default fp8, or bf16 with --mtp-weights bf16)")
    add("--with-vision", action="store_true", help="embed the image tower (default: text only)")
    add("--vision-tower", choices=("bf16", "q8", "fp8"), default="q8", help="tower encoding with --with-vision")
    add("--format", default="q4_g64_fp16",
        help="expert bank gate/up format (q4_g32/q4_g64/q4_g128/q4_g256/q5_g64 _fp16; default q4_g64_fp16)")
    add("--down-format", default=None, help="expert bank down format (default: --format)")
    add("--expert-format-recipe", type=Path, default=None,
        help="JSON per-layer/role expert format recipe (mutually exclusive with --format/--down-format)")
    add("--calibration-text", type=Path, default=None,
        help="your UTF-8 calibration source text for a fresh capture (required unless --capture-dir or --rtn; "
             "not used with --capture-dir, whose receipt names the rendered text)")
    add("--capture-dir", type=Path, default=None,
        help="a completed capture directory to reuse (verified against this model's tree/tokenizer/calibration "
             "rows; a foreign capture is refused)")
    add("--capture-results", type=Path, default=None,
        help="the cached capture's original run results directory (down-precision.json, bit-identity.json); "
             "required with --capture-dir, never guessed")
    add("--capture-calib-text", type=Path, default=None,
        help="the cached capture's rendered calibration-text file, when its receipt records none")
    add("--rtn", action="store_true",
        help="skip calibration: RTN expert banks packed by the converter (bring-up quality, no quality claim)")
    add("--solver-device", choices=("cuda", "cpu"), default="cuda",
        help="calibrated solve device: cuda (default, the batched GPU engine) or cpu (the exact byte-identical "
             "route); cuda without a CUDA device fails, never falls back")
    add("--threads", type=int, default=16, help="solver CPU threads (default 16)")
    add("--gpu-cap-gib", type=float, default=28.5, help="GPU memory cap for the capture/solver/proof (default 28.5)")
    add("--device", choices=("cuda", "cpu"), default="cuda", help="the converter's device (default cuda)")
    add("--text-projections", choices=("bf16", "fp8"), default="bf16",
        help="text trunk attention projection storage (bf16 default; fp8 is the lossy measurement variant)")
    add("--text-head", choices=("bf16", "fp8"), default="bf16", help="text vocabulary head storage")
    add("--source", default="google/gemma-4-26B-A4B-it", help="provenance source name")
    add("--revision", default="4d7ae4984b7db7de8f8457170b3f1a419ee76d52", help="provenance source revision")
    add("--license", default="Apache-2.0", help="provenance license note")
    add("--assistant-source", default="google/gemma-4-26B-A4B-it-assistant", help="assistant provenance name")
    add("--assistant-revision", default="6e5aaaf4c42b98394530b8fda2e95cadd65c151c",
        help="assistant provenance revision")
    add("--gptq-python", type=Path, default=None,
        help="python.exe of the GPTQ environment (default: $INFERNIX_GPTQ_PYTHON, else <checkout>/.venv-gptq)")
    add("--serve", "--server-exe", dest="serve", type=Path, default=None,
        help="absolute path to the infernix-serve executable for the generated launcher (required for a launcher; "
             "pass --no-launcher to build without one)")
    add("--no-launcher", action="store_true", help="do not generate a launcher")
    add("--keep-work", action="store_true", help="keep the work dir after success")
    add("--yes", action="store_true", help="do not ask for confirmation")
    add("--dry-run", action="store_true", help="print the plan and checks, write nothing, exit 0")
    add("--check", action="store_true", help="run only the preflight checks; exit 1 if any fails")
    return parser


def resolve_config(args) -> tuple[Build26Config, Path | None]:
    """Turn flags into a config; every argument-only mistake is refused here, before any probe."""
    model = args.model.resolve()
    out_dir = args.out_dir.resolve()
    if args.format not in GATE_UP_FORMATS:
        raise ValueError(f"--format must be one of {', '.join(GATE_UP_FORMATS)}, got {args.format!r}")
    if args.down_format is not None and args.down_format not in DOWN_FORMATS:
        raise ValueError(f"--down-format must be one of {', '.join(DOWN_FORMATS)}, got {args.down_format!r}")
    if args.expert_format_recipe is not None and (args.format != "q4_g64_fp16" or args.down_format is not None):
        raise ValueError("--expert-format-recipe is mutually exclusive with --format/--down-format")
    if args.no_mtp == (args.assistant is not None):
        raise ValueError("Pass --assistant <dir> or explicitly --no-mtp")
    if args.rtn and (args.calibration_text is not None or args.capture_dir is not None):
        raise ValueError("--rtn skips calibration; --calibration-text/--capture-dir do not apply to it")
    if not args.rtn and args.calibration_text is None and args.capture_dir is None:
        raise ValueError("a calibrated build needs --calibration-text <file> (fresh capture) or --capture-dir "
                         "<verified capture directory>; pass --rtn for the uncalibrated bring-up route")
    if args.capture_dir is not None and args.capture_results is None:
        raise ValueError("--capture-dir needs --capture-results <dir>: the original capture run's results "
                         "directory is not recorded in the capture receipt and is never guessed")
    if args.capture_dir is not None and args.calibration_text is not None:
        raise ValueError("--capture-dir reuses the capture's rendered calibration text from its receipt; "
                         "--calibration-text is the fresh-capture source. Drop it, or pass "
                         "--capture-calib-text <rendered file> only when the receipt records none.")
    if args.format in COARSE_GATE_UP_FORMATS and args.down_format is None:
        raise ValueError(f"--format {args.format} is a coarse gate/up group; the down role defaults to it, "
                         "which the expert-bank geometry refuses (down's logical K is intermediate=704). "
                         "Pass --down-format q4_g32_fp16, q4_g64_fp16 or q5_g64_fp16.")
    name = safe_name(args.name) if args.name else safe_name(f"{model.name}-26b")
    work_dir = (args.work_dir or out_dir / f"work-{name}").resolve()
    if work_dir == out_dir or work_dir in out_dir.parents:
        raise ValueError("--work-dir must not be the output directory or contain it; a successful cleanup "
                         "deletes the work dir, so the artifact must live outside it")
    for label, path in (("--out-dir", out_dir), ("--work-dir", work_dir)):
        if path == model or model in path.parents:
            raise ValueError(f"{label} {path} is inside the source model directory; the source is only ever read")
    cfg = Build26Config(
        model=model, assistant=args.assistant.resolve() if args.assistant else None, out_dir=out_dir,
        work_dir=work_dir, name=name, with_vision=args.with_vision, vision_tower=args.vision_tower,
        format=args.format, down_format=args.down_format,
        expert_format_recipe=args.expert_format_recipe.resolve() if args.expert_format_recipe else None,
        calibration_text=args.calibration_text.resolve() if args.calibration_text else None,
        capture_dir=args.capture_dir.resolve() if args.capture_dir else None,
        capture_results=args.capture_results.resolve() if args.capture_results else None,
        capture_calib_text=args.capture_calib_text.resolve() if args.capture_calib_text else None,
        rtn=args.rtn,
        solver_device=args.solver_device, threads=args.threads, gpu_cap_gib=args.gpu_cap_gib,
        device=args.device, gptq_python=(args.gptq_python or default_gptq_python()).absolute(),
        keep_work=args.keep_work, serve=not args.no_launcher, mtp_weights=args.mtp_weights,
        mtp_head=args.mtp_head, text_projections=args.text_projections, text_head=args.text_head,
        source=args.source, revision=args.revision, license=args.license,
        assistant_source=args.assistant_source, assistant_revision=args.assistant_revision,
    )
    server = None
    if args.serve is not None:
        server = args.serve.resolve()
        if not server.is_absolute():
            raise ValueError(f"--serve must be an absolute path to the infernix-serve executable, got {args.serve}")
        if not server.is_file():
            raise ValueError(f"--serve {server} is not a file")
    elif not args.no_launcher:
        raise ValueError("a launcher needs an explicit --serve <absolute path to infernix-serve>; this builder "
                         "never guesses a dev server. Pass --serve, or --no-launcher to build without one.")
    return cfg, server


def _bank_scale(cfg: Build26Config) -> float:
    """The bank/artifact size multiplier of this build's formats, from the real bank geometry.

    q4_g64 is the measured baseline (BANKS_GIB/ARTIFACT_GIB); q5_g64 carries a 5-bit code plus a
    high plane, so its banks and every artifact built from them run larger. Coarse gate/up groups
    are smaller than g64. The scale is derived from the actual contract, never a constant that
    omits a large real product.
    """
    from tools.convert.gemma4_experts import expert_bank_contract

    gate_up = cfg.format
    down = cfg.down_format or cfg.format
    if cfg.expert_format_recipe is not None:
        from .gemma4_expert_recipe import load_recipe, resolve_expert_formats

        config = json.loads((cfg.model / "config.json").read_text(encoding="utf-8"))
        text = config["text_config"] if isinstance(config.get("text_config"), dict) else config
        doc = load_recipe(cfg.expert_format_recipe, layers=LAYERS, experts=int(text["num_experts"]))
        formats = resolve_expert_formats(
            doc, layers=LAYERS, experts=int(text["num_experts"]),
            hidden=int(text["hidden_size"]), intermediate=int(text["moe_intermediate_size"]),
        )
        gate_up = next(iter({roles["gate_up"] for roles in formats.values()}))
        down = next(iter({roles["down"] for roles in formats.values()}))
    contract = expert_bank_contract(gate_up, (128, 2816, 704), down)
    baseline = expert_bank_contract("q4_g64_fp16", (128, 2816, 704), "q4_g64_fp16")
    return contract.layer_bytes / baseline.layer_bytes


def projected_disk(cfg: Build26Config) -> dict[str, int]:
    """Bytes each drive must hold for this build, so preflight can keep the 100 GiB floors on C: and D:."""
    gib = 2**30
    scale = _bank_scale(cfg) if cfg.calibrated else 1.0
    banks = BANKS_GIB * scale
    artifact = ARTIFACT_GIB * scale
    work = TREE_GIB + CAPTURE_GIB + banks + 2 * artifact + 2  # tree+capture+banks+stock+alltoken+slack
    if cfg.capture_dir is not None:
        work = banks + 2 * artifact + 2  # the capture is reused, not rewritten
    if not cfg.calibrated:
        work = ARTIFACT_GIB + 2
    out = artifact + 1  # the routed artifact plus receipts/summary
    needs: dict[str, int] = {}
    for path, amount in ((cfg.work_dir, work * gib), (cfg.out_dir, out * gib)):
        drive = path.drive.upper().rstrip("\\") or path.anchor
        needs[drive] = needs.get(drive, 0) + amount
    return needs


def preflight26(cfg: Build26Config, probes, identity: dict) -> checks.Report:
    report = checks.Report()
    model = cfg.model
    config_path = model / "config.json"
    text_hidden: int | None = None
    if not config_path.is_file():
        report.add("fail", "model", f"{model} has no config.json", "--model must be a 26B-A4B checkpoint directory")
    else:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            report.add("fail", "model", f"{model}: {error}", "")
            config = None
        if config is not None:
            text = config.get("text_config", {}) if isinstance(config.get("text_config"), dict) else {}
            text_hidden = text.get("hidden_size") if isinstance(text.get("hidden_size"), int) else None
            if not text.get("enable_moe_block"):
                report.add("fail", "model", f"{config_path} does not declare text_config.enable_moe_block",
                           "this builder is the 26B-A4B MoE route; a 31B dense tree uses gemma4_build")
            elif text.get("num_hidden_layers") != LAYERS:
                report.add("fail", "model", f"text_config.num_hidden_layers is {text.get('num_hidden_layers')}",
                           f"the 26B route captures and solves {LAYERS} layers")
            else:
                report.add("ok", "model", f"{model}: 26B-A4B MoE, {LAYERS} layers")
    if not (model / "tokenizer.json").is_file():
        report.add("fail", "tokenizer", f"{model / 'tokenizer.json'} is missing", "restore tokenizer.json")
    if cfg.with_vision and not (model / "processor_config.json").is_file():
        report.add("fail", "vision", f"{model / 'processor_config.json'} is missing",
                   "--with-vision needs the source processor_config.json: the converter records its hash")
    if cfg.assistant is not None:
        from .gemma4_q4 import check_assistant

        try:
            if text_hidden is None:
                raise ValueError("the model's text_config.hidden_size is unreadable, so the MTP assistant's "
                                 "backbone size cannot be checked")
            check_assistant(cfg.assistant, backbone_hidden_size=text_hidden)
            report.add("ok", "MTP assistant", f"{cfg.assistant} (backbone {text_hidden})")
        except (ValueError, OSError) as error:
            report.add("fail", "MTP assistant", str(error), "pass --assistant <dir> or --no-mtp")
    for label, path in (("--out-dir", cfg.out_dir), ("--work-dir", cfg.work_dir)):
        resolved = path.resolve()
        if resolved == model or model in resolved.parents:
            report.add("fail", label, f"{path} is inside the source model directory",
                       "the source is only ever read; choose a directory outside it")
    if cfg.calibration_text is not None and not cfg.calibration_text.is_file():
        report.add("fail", "calibration text", f"{cfg.calibration_text} not found",
                   "pass your own UTF-8 calibration source text file")
    if cfg.capture_dir is not None:
        if not (cfg.capture_dir / "capture-receipt.json").is_file():
            report.add("fail", "capture dir", f"{cfg.capture_dir} has no capture-receipt.json",
                       "point --capture-dir at a completed capture directory")
        else:
            try:
                bundle = cached_capture_bundle(cfg)
            except BuildError as error:
                report.add("fail", "capture dir", str(error), "give the explicit dependency the message names")
            else:
                report.add("ok", "capture dir", f"{cfg.capture_dir}: tree {bundle['tree']}, "
                           f"calibration {bundle['calib_pt']}, results {bundle['results']}")
    if cfg.calibrated and cfg.gptq_python is not None:
        tool_pins = checks.parse_pins(REPO_ROOT / "tools" / "gptq" / "requirements.txt", GPTQ26_PINS)
        for name in ("torch", "tokenizers"):
            if name not in tool_pins:
                report.add("fail", "toolchain", f"tools/gptq/requirements.txt pins no {name}",
                           "the pinned GPTQ environment must match the native modules' imports")
    toolchain = probes.python_info(sys.executable, ("tokenizers",), cuda=False)
    if toolchain is None or "error" in toolchain or not toolchain["packages"].get("tokenizers"):
        report.add("fail", "toolchain", f"{sys.executable} cannot import tokenizers",
                   "the calibration-text render, convert and verify run in this interpreter; use one with "
                   "tokenizers installed")
    else:
        report.add("ok", "toolchain", f"{sys.executable}: tokenizers {toolchain['packages']['tokenizers']}")
    if cfg.gptq_python is None or not Path(cfg.gptq_python).is_file():
        report.add("fail", "GPTQ environment", f"no interpreter at {cfg.gptq_python}",
                   "python -m tools.convert.gemma4_build setup-gptq --venv <dir>, then --gptq-python")
    else:
        pins = checks.parse_pins(REPO_ROOT / "tools" / "gptq" / "requirements.txt", GPTQ26_PINS)
        info = probes.python_info(str(cfg.gptq_python), GPTQ26_PINS, cuda=True)
        if info is None or "error" in info:
            report.add("fail", "GPTQ environment", f"{cfg.gptq_python} did not run", "rebuild it with setup-gptq")
        else:
            wrong = [f"{name} {info['packages'].get(name) or 'MISSING'} (pinned {pins[name]})" for name in pins
                     if (info["packages"].get(name) or "").split("+")[0] != pins[name].split("+")[0]]
            if wrong:
                report.add("fail", "GPTQ environment", "; ".join(wrong), "rebuild with setup-gptq")
            elif cfg.calibrated and cfg.solver_device == "cuda" and not info.get("cuda"):
                report.add("fail", "GPTQ environment", f"torch in {cfg.gptq_python} cannot see CUDA",
                           "pass --solver-device cpu or rebuild the environment with cu130 torch")
            else:
                report.add("ok", "GPTQ environment", str(cfg.gptq_python))
    gpu = probes.gpu()
    if cfg.calibrated and cfg.solver_device == "cuda":
        if gpu is None:
            report.add("fail", "GPU", "nvidia-smi found no NVIDIA GPU",
                       "pass --solver-device cpu for the exact route, or install the driver")
        elif gpu.free_mib / 1024 < SOLVER_VRAM_GIB:
            report.add("fail", "GPU memory", f"{gpu.free_mib / 1024:.1f} GiB free; the solve peaks near 9.2 GiB",
                       "close whatever uses the GPU and rerun")
        else:
            report.add("ok", "GPU", f"{gpu.name}, {gpu.free_mib / 1024:.1f} GiB free")
    total, available = probes.ram()
    if cfg.calibrated and available < SOLVER_RAM_GIB * 2**30:
        report.add("fail", "RAM", f"{available / 2**30:.0f} GiB available; the route wants about {SOLVER_RAM_GIB} GiB",
                   "close other programs and rerun")
    else:
        report.add("ok", "RAM", f"{available / 2**30:.0f} GiB available of {total / 2**30:.0f} GiB")
    floor = DISK_FLOOR_GIB * 2**30
    for drive, need in sorted(projected_disk(cfg).items()):
        probe = Path(f"{drive}\\") if drive else cfg.work_dir
        free = probes.disk_free(probe)
        if free - need < floor:
            report.add("fail", "disk", f"{drive} has {free / 2**30:.0f} GiB free; this build projects "
                       f"{need / 2**30:.0f} GiB of writes there and must keep {DISK_FLOOR_GIB} GiB free",
                       "free space, move --work-dir/--out-dir, or choose a bigger drive")
        else:
            report.add("ok", "disk", f"{drive}: {free / 2**30:.0f} GiB free, {need / 2**30:.0f} GiB projected")
    try:
        revision, dirty = probes.git_state()
    except (subprocess.SubprocessError, OSError) as error:
        report.add("fail", "infernix checkout", f"cannot read the git revision ({error})", "")
        revision, dirty = "", []
    if dirty:
        report.add("fail", "infernix checkout", f"{len(dirty)} tracked file(s) modified",
                   "commit or stash them: the receipt names the code that ran")
    else:
        report.add("ok", "infernix checkout", f"revision {revision[:12]}, clean")
    return report


def run_build26(args, probes) -> int:
    cfg, server = resolve_config(args)
    identity = build_identity(cfg)
    report = preflight26(cfg, probes, identity)
    print("Preflight")
    print("\n".join(report.render()))
    print()
    if args.check:
        print(f"{len(report.failed)} check(s) failed." if report.failed else "All checks passed.")
        return 1 if report.failed else 0
    steps = build_plan(cfg)
    print("\n".join(f"  {step.id}: {step.title}" for step in steps))
    print()
    if args.dry_run:
        if report.failed:
            print(f"Dry run: nothing was written. {len(report.failed)} preflight check(s) above would stop a real run.")
        else:
            print("Dry run: nothing was written.")
        return 0
    if report.failed:
        print(f"Not starting: {len(report.failed)} preflight check(s) failed (see the lines marked [FAIL]).",
              file=sys.stderr)
        return 1
    if not args.yes:
        if not sys.stdin.isatty():
            print("infernix: not a terminal; pass --yes to start without a prompt", file=sys.stderr)
            return 1
        if input("Start the build? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Cancelled; nothing was written.")
            return 1
    from . import gemma4_build_cli as cli

    serve = cli.ServeSettings(profile="dc26b-general", host=cli.launcher_tools.DEFAULT_HOST,
                              port=cli.launcher_tools.DEFAULT_PORT, alias="gemma4-26b", context=262144,
                              kv_dtype="fp8", model_match=cli.launcher_tools.DEFAULT_MODEL_MATCH,
                              gemma4_qk=cli.launcher_tools.DEFAULT_GEMMA4_QK, server_exe=server,
                              launcher=cfg.serve)
    builder = Builder26(cfg, steps, identity, serve, server_exe=server)
    try:
        builder.revision = probes.git_state()[0]
    except (subprocess.SubprocessError, OSError):
        builder.revision = "unknown"
    builder.run()
    removed = builder.cleanup()
    print()
    print(f"Done. Artifact: {cfg.artifact}")
    print(f"      Summary:  {cfg.out_dir / 'BUILD-SUMMARY.md'}")
    if cfg.serve and server is not None:
        print(f"      Launcher: {cfg.out_dir / f'serve-{cfg.name}.cmd'}")
    print("      Work dir removed." if removed else f"      Work dir kept: {cfg.work_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8")
    argv = list(sys.argv[1:] if argv is None else argv)
    probes = checks.Probes()
    try:
        return run_build26(build26_parser().parse_args(argv), probes)
    except (ValueError, OSError, BuildError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"infernix: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("infernix: interrupted; rerun the same command to resume", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())