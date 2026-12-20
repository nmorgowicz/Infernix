"""Convert a pinned Gemma 4 26B-A4B text checkpoint (Google base or finetune) to a resident v3 artifact.

This is the first end-to-end 26B path, not a general recipe framework:

* BF16 attention, dense MLP, router, norms and tied vocabulary/head (exactly the checkpoint's
  source bits where the store is BF16);
* one ``gemma4_expert_rs_k64_v1`` bank per layer, built by the existing streaming packer
  (``tools.convert.gemma4_experts.pack_gemma4_expert_bank``), at q4_g64 by default or at formats
  chosen by ``--format``/``--down-format`` / an ``--expert-format-recipe`` JSON. Gate and up share
  one format (q4_g32, q4_g64, q4_g128, q4_g256 or q5_g64); down may differ (q4_g32, q4_g64 or
  q5_g64). The recipe may pin formats per layer;
* no GPTQ/imatrix calibration in this path: RTN expert banks are bring-up, and no quality claim is
  implied (the whole-model solver supplies calibrated banks through ``--expert-bank-dir``);
* optional ``--mtp-assistant`` embeds the agent ``Gemma4AssistantForCausalLM`` checkpoint as the
  ``mtp`` component, stored like the 31B route: FP8 per-row layer projections and FP8 per-row head by
  default (``--mtp-weights``/``--mtp-head``), with ``bf16`` as the test-only opt-out and ``q4_g32`` as
  an opt-in. The assistant's outer projection and norms stay BF16. Without the assistant the artifact
  is text-only; ``--no-mtp`` states that choice explicitly.
* optional ``--with-vision`` embeds the image tower (``--vision-tower q8|fp8|bf16``, default q8: Q8_G32
  RowSplit with FP8 per-row ``mlp/down``, BF16 norms and position table).

The source is read per expert through the safetensors header, so a 50 GB checkpoint is never
materialized whole and no FP32 model copy exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from .gemma4 import VISION_TOWERS, build_model
from .gemma4_expert_recipe import (
    DOWN_FORMATS,
    GATE_UP_FORMATS,
    load_recipe,
    recipe_receipt,
    resolve_expert_formats,
)
from .gemma4_experts import BANK_LAYOUT, import_gemma4_expert_bank, pack_gemma4_expert_bank
from .gemma4_q4 import q4_table_assignment
from .official_recipes import FP8, fp8_row_maxabs
from .pipeline import convert
from .recipe import Recipe
from .sources.safetensors import SafetensorsSource

# The 26B assistant is a plain four-layer drafter, so it takes the 31B storage choices for the same
# reasons: fp8 layers + fp8 head are the default, bf16 is the old layout (test-only), q4_g32 the
# 16 GB-card option. `q4`/`q4_g256` are not offered here until that sizing decision is made.
MTP_WEIGHTS = ("bf16", "fp8", "q4_g32")
MTP_HEADS = ("bf16", "fp8", "q4_g32")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assistant_identity(path: Path) -> dict:
    """Provenance receipt for the assistant checkpoint; no weight bytes are read twice."""
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    weights = sorted(
        (name, (path / name).stat().st_size) for name in (p.name for p in path.glob("*.safetensors"))
    )
    if not weights:
        raise ValueError(f"the MTP assistant has no safetensors weights: {path}")
    return {
        "path": str(path.resolve()),
        "architecture": config.get("architectures"),
        "backbone_hidden_size": config.get("backbone_hidden_size"),
        "use_ordered_embeddings": config.get("use_ordered_embeddings"),
        "config_sha256": sha256_file(path / "config.json"),
        "weights": [{"name": name, "bytes": size} for name, size in weights],
    }


def resolve_mtp_encoding(
    has_assistant: bool, mtp_weights: str | None = None, mtp_head: str | None = None
) -> tuple[str, str]:
    """The assistant storage actually written: `(layer weights, head)`.

    With the assistant present the layers default to FP8 and the head to FP8. `--mtp-weights bf16`
    without `--mtp-head` restores the old all-BF16 assistant; `--mtp-head` alone overrides the head,
    so the two flags remain independent when both are given (the 31B semantics). Without the
    assistant both flags are refused: a text-only artifact has no MTP component to encode.
    """
    if not has_assistant:
        if mtp_weights is not None:
            raise ValueError("--mtp-weights needs the mtp component; pass --mtp-assistant")
        if mtp_head not in (None, "fp8"):
            raise ValueError("--mtp-head needs the mtp component; pass --mtp-assistant")
        return "bf16", "bf16"
    weights = mtp_weights or "fp8"
    if weights not in MTP_WEIGHTS:
        raise ValueError(f"--mtp-weights must be one of {MTP_WEIGHTS}, got {weights!r}")
    head = mtp_head or ("bf16" if weights == "bf16" else "fp8")
    if head not in MTP_HEADS:
        raise ValueError(f"--mtp-head must be one of {MTP_HEADS}, got {head!r}")
    return weights, head


def artifact_name(
    has_assistant: bool, mtp_weights: str, mtp_head: str, expert_format: str = "q4_g64_fp16",
    vision_tower: str | None = None,
) -> str:
    """The receipt name: it states the text recipe and, when present, the assistant's storage and the
    vision tower's encoding."""
    experts = expert_format.removesuffix("_fp16")
    name = "Gemma 4 26B-A4B text"
    if not has_assistant:
        name += f" ({experts} experts, BF16 rest)"
    else:
        name += (
            f" + MTP assistant (layers {mtp_weights}, head {mtp_head}; "
            f"{experts} experts)"
        )
    if vision_tower is not None:
        name += f" + vision ({vision_tower})"
    return name


def build_recipe(
    model,
    model_dir: Path | None,
    *,
    format: str = "q4_g64_fp16",
    down_format: str | None = None,
    expert_formats: dict[int, dict[str, str]] | None = None,
    mtp_weights: str | None = None,
    mtp_head: str | None = None,
    expert_bank_dir: Path | None = None,
    expert_arm: str | None = None,
    text_projections: str = "bf16",
    text_head: str = "bf16",
    vision_tower: str = "q8",
) -> Recipe:
    recipe = Recipe(model)
    config = model.config
    if not config.get("enable_moe_block"):
        raise ValueError("the model is not a 26B MoE text checkpoint")
    if text_projections not in ("bf16", "fp8"):
        raise ValueError("--text-projections must be bf16 or fp8")
    if text_head not in ("bf16", "fp8"):
        raise ValueError("--text-head must be bf16 or fp8")
    for layer in range(config["num_hidden_layers"]):
        if expert_formats is not None:
            roles = expert_formats[layer]
            layer_format = roles["gate_up"]
            layer_down = roles["down"]
        else:
            layer_format = format
            layer_down = down_format or format
        if expert_bank_dir is not None:
            recipe.assign(
                f"text/layers/{layer}/experts",
                format=layer_format,
                down_format=layer_down,
                layout=BANK_LAYOUT,
                method=import_gemma4_expert_bank,
                parameters={"bank_dir": str(expert_bank_dir), "arm": expert_arm},
            )
        else:
            recipe.assign(
                f"text/layers/{layer}/experts",
                format=layer_format,
                down_format=layer_down,
                layout=BANK_LAYOUT,
                method=pack_gemma4_expert_bank,
                parameters={"model_dir": str(model_dir)},
            )
    if text_projections == "fp8":
        # Only the attention projections take the row-scaled FP8 table: the fused q/k/v, the fused
        # q/k and the attention output. The 26B-A4B block consumes the dense MLP's gate, up and
        # down as direct BF16 pointers in its fused GeGLU kernel, so an FP8 dense MLP would make
        # the artifact unloadable; it stays BF16 in this measurement variant.
        for name, parameter in model.parameters.items():
            if not name.startswith("text/layers/") or not parameter.projection:
                continue
            if "/attention/" not in name or name.endswith("_norm"):
                continue
            recipe.assign(name, format=FP8, method=fp8_row_maxabs)
    if text_head == "fp8":
        recipe.assign("text/output_head", format=FP8, method=fp8_row_maxabs)
    weights, head = resolve_mtp_encoding("mtp" in model.components, mtp_weights, mtp_head)
    if weights != "bf16":
        # The same generic `Recipe.assign` calls as the 31B route: every assistant layer projection
        # (query, output, gate, up, down), never the outer projection or the norms.
        for name, parameter in model.parameters.items():
            if not name.startswith("mtp/layers/") or not parameter.projection:
                continue
            if weights == "fp8":
                recipe.assign(name, format=FP8, method=fp8_row_maxabs)
            else:
                recipe.assign(name, **q4_table_assignment(weights))
    if head == "fp8":
        recipe.assign("mtp/output_head", format=FP8, method=fp8_row_maxabs)
    elif head != "bf16":
        recipe.assign("mtp/output_head", **q4_table_assignment(head))
    from .gemma4 import vision_tower_recipe

    vision_tower_recipe(model, recipe, vision_tower)
    return recipe


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="pinned 26B checkpoint directory")
    parser.add_argument("output", type=Path, help="output .ninfer path (must not exist)")
    parser.add_argument("--device", default="cuda", help="conversion device (default cuda)")
    parser.add_argument(
        "--format",
        choices=GATE_UP_FORMATS,
        default=None,
        help="expert bank gate/up format for every layer (default q4_g64_fp16); "
        "mutually exclusive with --expert-format-recipe",
    )
    parser.add_argument(
        "--down-format",
        choices=DOWN_FORMATS,
        default=None,
        help="expert bank down format for every layer (default: --format); coarse groups are "
        "refused because down_proj's K is intermediate",
    )
    parser.add_argument(
        "--expert-format-recipe",
        type=Path,
        default=None,
        help="JSON recipe selecting the expert-bank format per layer/role; gate/up and down "
        "resolve independently. Mutually exclusive with --format/--down-format",
    )
    parser.add_argument(
        "--expert-bank-dir",
        type=Path,
        default=None,
        help="import prebuilt per-layer banks from this solver arm directory instead of packing RTN",
    )
    parser.add_argument(
        "--expert-arm",
        choices=("routed", "alltoken"),
        default=None,
        help="manifest bank arm for --expert-bank-dir",
    )
    parser.add_argument(
        "--expert-method-label",
        default=None,
        help="provenance label for the expert method (default: the RTN label or the arm label)",
    )
    parser.add_argument("--rows-per-chunk", type=int, default=512)
    parser.add_argument("--name", default=None)
    parser.add_argument(
        "--mtp-assistant",
        type=Path,
        default=None,
        help="local gemma-4-26B-A4B-it-assistant checkpoint embedded as the mtp component",
    )
    parser.add_argument(
        "--no-mtp",
        action="store_true",
        help="explicitly build without the MTP assistant (the default)",
    )
    parser.add_argument(
        "--mtp-weights",
        choices=MTP_WEIGHTS,
        default=None,
        help="storage of the MTP assistant's layer projections (query, output, gate, up, down): "
        "fp8 (FP8 per-row; the default), bf16 (the old layout) or q4_g32 (native q4_g32_fp16). "
        "They run on 16-bit activations; the assistant's outer projection and norms are unchanged "
        "and its head follows --mtp-head. Draft quality, not target output, is at risk",
    )
    parser.add_argument(
        "--text-projections",
        choices=("bf16", "fp8"),
        default="bf16",
        help="storage of the text trunk's fused q/k/v, fused q/k and attention output "
        "projections: bf16 (the checkpoint's bits, the default) or fp8 (row-scaled "
        "FP8_E4M3FN; lossy, for a measurement variant). The dense MLP stays BF16: the 26B-A4B "
        "block reads its gate, up and down as direct BF16 pointers",
    )
    parser.add_argument(
        "--text-head",
        choices=("bf16", "fp8"),
        default="bf16",
        help="storage of the text vocabulary head: bf16 (the checkpoint's bits, the default) or "
        "fp8 (row-scaled FP8_E4M3FN; lossy, for a measurement variant)",
    )
    parser.add_argument(
        "--mtp-head",
        choices=MTP_HEADS,
        default=None,
        help="storage of the MTP assistant's own 262,144 x 1,024 vocabulary head: fp8 (FP8 per-row; "
        "the default), bf16 (the old layout; the default with --mtp-weights bf16) or q4_g32 (native "
        "q4_g32_fp16). Needs the assistant. Draft quality, not target output, is at risk",
    )
    parser.add_argument(
        "--with-vision",
        action="store_true",
        help="embed the image tower (default: text only). It is opt-in at serve time like every other "
        "model; the artifact only declares the capability",
    )
    parser.add_argument(
        "--vision-tower",
        choices=VISION_TOWERS,
        default="q8",
        help="stored encoding of the tower: q8 (default: Q8_G32 RowSplit, FP8 per-row for mlp/down, "
        "BF16 norms and position table; ~0.58 GiB), bf16 (~1.07 GiB) or fp8 (~0.56 GiB)",
    )
    parser.add_argument(
        "--assistant-source",
        default="google/gemma-4-26B-A4B-it-assistant",
        help="provenance assistant source name (default: google/gemma-4-26B-A4B-it-assistant)",
    )
    parser.add_argument(
        "--assistant-revision",
        default="6e5aaaf4c42b98394530b8fda2e95cadd65c151c",
        help="provenance assistant revision (default: the pinned 26B assistant)",
    )
    parser.add_argument(
        "--source",
        default="google/gemma-4-26B-A4B-it",
        help="provenance source name written to the artifact "
        "(default: google/gemma-4-26B-A4B-it)",
    )
    parser.add_argument(
        "--revision",
        default="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        help="provenance source revision written to the artifact "
        "(default: 4d7ae4984b7db7de8f8457170b3f1a419ee76d52)",
    )
    parser.add_argument(
        "--license",
        default="Apache-2.0",
        help="provenance license note written to the artifact (default: Apache-2.0)",
    )
    args = parser.parse_args(argv)
    if (args.expert_bank_dir is None) != (args.expert_arm is None):
        parser.error("--expert-bank-dir and --expert-arm go together")
    if (args.format is not None or args.down_format is not None) and args.expert_format_recipe is not None:
        parser.error("--format/--down-format and --expert-format-recipe are mutually exclusive")
    if args.expert_format_recipe is not None and not args.expert_format_recipe.is_file():
        parser.error(f"--expert-format-recipe is not a file: {args.expert_format_recipe}")
    if args.mtp_assistant is not None and args.no_mtp:
        parser.error("--mtp-assistant and --no-mtp are mutually exclusive")
    if args.mtp_assistant is None:
        if args.mtp_weights is not None:
            parser.error("--mtp-weights needs --mtp-assistant")
        if args.mtp_head not in (None, "fp8"):
            parser.error("--mtp-head needs --mtp-assistant")
    if args.mtp_assistant is not None:
        for name in ("config.json",):
            if not (args.mtp_assistant / name).is_file():
                parser.error(f"--mtp-assistant is missing {name}")
        if not any(args.mtp_assistant.glob("*.safetensors")):
            parser.error("--mtp-assistant has no safetensors weights")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = SafetensorsSource(args.checkpoint)
    assistant_source = (
        SafetensorsSource(args.mtp_assistant) if args.mtp_assistant is not None else None
    )
    components = ["text"]
    if args.with_vision:
        components.append("vision")
    if assistant_source is not None:
        components.append("mtp")
    model = build_model(
        source,
        components=tuple(components),
        companions={"mtp": assistant_source} if assistant_source is not None else None,
    )
    config = model.config
    expert_format = args.format or "q4_g64_fp16"
    expert_down_format = args.down_format or expert_format
    expert_formats = None
    recipe_document = None
    if args.expert_format_recipe is not None:
        recipe_document = load_recipe(
            args.expert_format_recipe,
            layers=config["num_hidden_layers"],
            experts=config["num_experts"],
        )
        expert_formats = resolve_expert_formats(
            recipe_document,
            layers=config["num_hidden_layers"],
            experts=config["num_experts"],
            hidden=config["hidden_size"],
            intermediate=config["moe_intermediate_size"],
        )
        gate_up = {roles["gate_up"] for roles in expert_formats.values()}
        down = {roles["down"] for roles in expert_formats.values()}
        expert_format = gate_up.pop() if len(gate_up) == 1 else "mixed"
        expert_down_format = down.pop() if len(down) == 1 else "mixed"
    recipe = build_recipe(
        model,
        args.checkpoint,
        format=expert_format,
        down_format=expert_down_format,
        expert_formats=expert_formats,
        mtp_weights=args.mtp_weights,
        mtp_head=args.mtp_head,
        expert_bank_dir=args.expert_bank_dir,
        expert_arm=args.expert_arm,
        text_projections=args.text_projections,
        text_head=args.text_head,
        vision_tower=args.vision_tower,
    )
    mtp_weights, mtp_head = resolve_mtp_encoding(
        assistant_source is not None, args.mtp_weights, args.mtp_head
    )
    config_path = args.checkpoint / "config.json"
    index_path = args.checkpoint / "model.safetensors.index.json"
    provenance = {
        "source": args.source,
        "revision": args.revision,
        "license": args.license,
        "config_sha256": sha256_file(config_path),
        "index_sha256": sha256_file(index_path) if index_path.is_file() else None,
        "expert_format": expert_format,
        "expert_down_format": expert_down_format,
        "expert_format_recipe": (
            {
                "path": str(args.expert_format_recipe.resolve()),
                "sha256": sha256_file(args.expert_format_recipe),
                "resolved": recipe_receipt(recipe_document, expert_formats),
            }
            if recipe_document is not None
            else None
        ),
        "expert_method": args.expert_method_label or (
            f"gptq_{expert_format.removesuffix('_fp16')}_{args.expert_arm}"
            if args.expert_arm
            else f"rtn_{expert_format.removesuffix('_fp16')}_no_imatrix"
        ),
        "text_projections": args.text_projections,
        "text_head": args.text_head,
        "mtp_weights": mtp_weights if assistant_source is not None else None,
        "mtp_head": mtp_head if assistant_source is not None else None,
        "vision_tower": args.vision_tower if args.with_vision else None,
        "processor_config_sha256": (
            sha256_file(args.checkpoint / "processor_config.json") if args.with_vision else None
        ),
        "artifact": (
            (
                f"text + MTP assistant (layers {mtp_weights}, head {mtp_head}); explicit global K==V; "
                + (f"vision ({args.vision_tower})" if args.with_vision else "no vision")
            )
            if assistant_source is not None
            else (
                "text-only; explicit global K==V; "
                + (f"vision ({args.vision_tower})" if args.with_vision else "no vision; no MTP")
            )
        ),
    }
    if assistant_source is not None:
        provenance["assistant"] = assistant_identity(args.mtp_assistant)
        provenance["assistant_source"] = args.assistant_source
        provenance["assistant_revision"] = args.assistant_revision
    report = convert(
        model,
        recipe,
        args.output,
        name=args.name
        or artifact_name(
            assistant_source is not None, mtp_weights, mtp_head, expert_format,
            vision_tower=args.vision_tower if args.with_vision else None,
        ),
        provenance=provenance,
        device=args.device,
        rows_per_chunk=args.rows_per_chunk,
        workers=1,
        progress=lambda done, total, job: print(
            f"[{done}/{total}] {','.join(job.parameters)} ({job.method_name})", flush=True
        ),
    )
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
