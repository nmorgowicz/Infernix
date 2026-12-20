"""Convert Gemma 4 31B BF16 into a Q4/Q5/FP8 artifact, verify it, and render calibration text.

`python -m tools.convert.gemma4_q4 <command>`; run it from this checkout. `convert` uses the converter's
Q4 group-32 kernels with an FP8 vocabulary by default (`--vocab-weights` stores the tied table in real native Q4),
not QAT recovery or NVFP4 calibration. The MTP assistant
(google/gemma-4-31B-it-assistant) is embedded as the `mtp` component unless --no-mtp is given. The chat
template is embedded at conversion time (`--resource chat_template.jinja=PATH`; default
tools/chat_templates/gemma4_fixed.jinja). Source files are read-only. Conversion receipts attest storage
and identity, not model quality.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys

from .gemma4 import VISION_TOWERS
from .gemma4_q4 import (
    ASSISTANT_HINT,
    MTP_HEADS,
    MTP_WEIGHTS,
    ASSISTANT_REPO,
    Q4_REGIONS,
    Q4_WEIGHTS,
    VOCAB_SCALE_SEARCHES,
    VOCAB_WEIGHTS,
    SCALE_SEARCHES,
    Q4Options,
    build_recipe,
    build_vision_recipe,
    check_assistant,
    normalize_config,
    render,
    select_components,
    sha256_file,
)
from .resources import OPTIONAL_TEXT_RESOURCES, TEXT_RESOURCES

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_SCHEMA = "infernix.gemma4-q4-build/v1"
CALIBRATION_SCHEMA = "infernix.templated-calibration/v1"


def checkout_revision() -> str:
    """HEAD of this checkout; tracked modifications are refused so a receipt names the code that ran."""
    revision = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"], text=True
    )
    if dirty.strip():
        raise ValueError("this infernix checkout has tracked modifications; reconcile them before conversion")
    return revision


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def verify_artifact(path: Path) -> dict:
    from tools.artifact.inspect import artifact_summary
    from tools.artifact.reader import Artifact

    with Artifact(path) as artifact:
        summary = artifact_summary(artifact)
        text = artifact.directory.components.get("text")
        if text is not None and text["config"].get("architectures") != ["Gemma4ForCausalLM"]:
            raise ValueError("Artifact is not a Gemma 4 text model")
        if text is None and "vision" not in artifact.directory.components:
            raise ValueError("Artifact is neither a Gemma 4 text nor a vision artifact")
        # Iterating every object checks continuation headers, lengths and encodings.
        for obj in artifact.objects:
            for _ in artifact.iter_object(obj.id):
                pass
        files = [
            path if index == 0 else path.parent / record.path
            for index, record in enumerate(artifact.directory.files)
        ]
    summary["file_sha256"] = {file.name: sha256_file(file) for file in files}
    return summary


def options_from(args: argparse.Namespace) -> Q4Options:
    return Q4Options(
        weights=args.weights,
        group_size=args.group_size,
        region_groups=tuple(args.region_group),
        scale_search=args.scale_search,
        native_groups=args.native_groups,
        imatrix=args.imatrix,
        mtp_weights=args.mtp_weights,
        mtp_head=args.mtp_head,
        vocab_weights=args.vocab_weights,
        vocab_scale_search=args.vocab_scale_search,
        gptq_source=args.gptq_source,
        gguf_source=args.gguf_source,
        q5_gptq_source=args.q5_gptq_source,
        q5_units=tuple(args.q5_unit),
        vision_tower=args.vision_tower,
    )


def resource_overrides(args: argparse.Namespace) -> dict[str, Path]:
    """Parse --resource ROLE=PATH into {role: file}; unknown roles and missing files are refused."""
    allowed = TEXT_RESOURCES + OPTIONAL_TEXT_RESOURCES
    result: dict[str, Path] = {}
    for item in args.resource:
        role, separator, path = item.partition("=")
        if not separator or not path or role not in allowed or role in result:
            raise ValueError(f"--resource expects unique ROLE=PATH with ROLE in {allowed}, got {item!r}")
        if not Path(path).is_file():
            raise ValueError(f"--resource {role}: file not found: {path}")
        result[role] = Path(path)
    return result


def check_convert_arguments(args: argparse.Namespace) -> tuple[Q4Options, Path]:
    """Refuse every argument-only mistake before any checkpoint is opened; return options and output."""
    if args.rows_per_chunk < 1:
        raise ValueError("--rows-per-chunk must be positive")
    output = args.out.resolve()
    if output.suffix != ".ninfer":
        raise ValueError("--out must end in .ninfer")
    if (
        output.exists()
        or Path(str(output) + ".build.json").exists()
        or Path(str(output) + ".conversion.json").exists()
    ):
        raise FileExistsError(f"Output already exists: {output}; use a fresh run directory")
    if output.is_relative_to(args.model.resolve()):
        raise ValueError("Output must be outside the source checkpoint")
    if args.no_mtp == (args.mtp_assistant is not None):
        raise ValueError(f"Pass --mtp-assistant <dir> ({ASSISTANT_HINT}) or explicitly --no-mtp")
    if args.no_mtp and (args.mtp_weights is not None or args.mtp_head != "fp8"):
        raise ValueError("--mtp-weights/--mtp-head need the MTP assistant; they cannot be combined with --no-mtp")
    if args.vision_only:
        if args.mtp_assistant is not None:
            raise ValueError("--vision-only writes the vision component alone; pass --no-mtp")
        if args.text_only:
            raise ValueError("--vision-only and --text-only are exclusive")
    options = options_from(args)
    resource_overrides(args)
    if args.mtp_assistant is not None:
        check_assistant(args.mtp_assistant)
    return options, output


def convert_model(args: argparse.Namespace) -> None:
    from tools.convert.gemma4 import build_model, resource_paths
    from tools.convert.pipeline import convert
    from tools.convert.sources.safetensors import SafetensorsSource

    revision = checkout_revision()
    options, output = check_convert_arguments(args)
    overrides = resource_overrides(args)
    receipt_path = Path(str(output) + ".build.json")
    with ExitStack() as stack:
        source = stack.enter_context(SafetensorsSource(args.model))
        assistant = (
            stack.enter_context(SafetensorsSource(args.mtp_assistant))
            if args.mtp_assistant is not None
            else None
        )
        original_config = source.config
        if not args.vision_only:
            # The 31B text recipe's normalization; a vision-only micro-artifact reads no text geometry.
            source.config = normalize_config(original_config)
        components = (
            ("vision",)
            if args.vision_only
            else select_components(bool(original_config.get("vision_config")), args.text_only, assistant is not None)
        )
        if args.vision_only:
            from tools.convert.gemma4 import build_vision_model

            if not original_config.get("vision_config"):
                raise ValueError("--vision-only needs a checkpoint with vision_config")
            model = build_vision_model(source, resource_overrides=overrides)
        else:
            model = build_model(
                source,
                components=components,
                companions={"mtp": assistant} if assistant else None,
                resource_overrides=overrides,
            )
        # A bounded read forces the adapter to check every selected source shape.
        for parameter in model.parameters.values():
            parameter.source.values(0, 1)
        sources = [source] + ([assistant] if assistant else [])
        if any(src.describe(name).dtype not in ("BF16", "F32") for src in sources for name in src.weight_map):
            raise ValueError("Expected BF16 weights (F32 scalars allowed)")
        built = (
            build_vision_recipe(model, options, device=args.device, rows_per_chunk=args.rows_per_chunk)
            if args.vision_only
            else build_recipe(model, source, options, device=args.device, rows_per_chunk=args.rows_per_chunk)
        )
        print(
            json.dumps(
                {
                    "revision": revision,
                    "source": str(args.model),
                    "components": components,
                    "recipe": built.name,
                    "weight_bytes": built.payload,
                    "weight_gib": built.payload / 2**30,
                    "q4_groups": built.q4_groups,
                    "vocabulary": built.vocabulary,
                    "global_head_dim": None if args.vision_only else model.config["global_head_dim"],
                    "num_global_key_value_heads": None if args.vision_only else model.config["num_global_key_value_heads"],
                },
                indent=2,
            ),
            flush=True,
        )
        if args.dry_run:
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        if args.vision_only:
            prefixes = ("model.vision_tower.", "model.embed_vision.")
            metadata_files = {
                path for path in (args.model / "config.json", args.model / "model.safetensors.index.json")
                if path.is_file()
            }
            input_files = sorted(
                {file for name, file in source.weight_map.items() if name.startswith(prefixes)}
                | metadata_files
            )
            input_files.append(args.model / "processor_config.json")
        else:
            metadata_files = {
                path for path in (args.model / "config.json", args.model / "model.safetensors.index.json")
                if path.is_file()
            }
            input_files = sorted(set(source.weight_map.values()) | metadata_files)
            if "vision" in components:
                input_files.append(args.model / "processor_config.json")
        print("Hashing source inputs (read-only)", flush=True)
        provenance = {
            "repository": "infernix",
            "revision": revision,
            "tool_sha256": sha256_file(Path(__file__)),
            "source": str(args.model.resolve()),
            "source_sha256": {file.name: sha256_file(file) for file in input_files},
            "resources": (
                {
                    "processor_config.json": {
                        "path": str((args.model / "processor_config.json").resolve()),
                        "sha256": sha256_file(args.model / "processor_config.json"),
                    }
                }
                if args.vision_only
                else {
                    role: {"path": str(path.resolve()), "sha256": sha256_file(path)}
                    for role, path in sorted(resource_paths(args.model, overrides).items())
                }
            ),
            "normalized_text_config": source.config["text_config"],
            "recipe": built.name,
            "q4_groups": built.q4_groups,
            "scale_search": built.scale_search,
            "vocabulary": built.vocabulary,
            "mtp": (
                {
                    "source": str(args.mtp_assistant.resolve()),
                    "sha256": {
                        file.name: sha256_file(file)
                        for file in sorted(
                            set(assistant.weight_map.values()) | {args.mtp_assistant / "config.json"}
                        )
                    },
                    "recipe": "gemma4_31b_fp8 base; layer projections per --mtp-weights, head per --mtp-head",
                }
                if assistant
                else "omitted (--no-mtp)"
            ),
        }
        receipt = {"schema": BUILD_SCHEMA, "status": "converting", **provenance}
        write_json(receipt_path, receipt)

        def progress(index, total, job):
            print(f"[{index + 1}/{total}] {job.parameters[0]}: {job.spec.format}", flush=True)

        try:
            report = convert(
                model,
                built.recipe,
                output,
                name=args.name or args.model.name,
                provenance=provenance,
                device=args.device,
                rows_per_chunk=args.rows_per_chunk,
                progress=progress,
            )
            receipt["artifact"] = verify_artifact(output)
            receipt["seconds"] = report["seconds"]
            receipt["status"] = "storage-verified; runtime-and-quality-unverified"
        except Exception as error:
            receipt.update(status="failed", error=str(error))
            raise
        finally:
            write_json(receipt_path, receipt)
        print(f"Verified storage: {output}", flush=True)


def calibration_text(args: argparse.Namespace) -> int:
    receipt_path = args.out.with_suffix(".json")
    if args.out.exists() or receipt_path.exists():
        print(f"error: {args.out} or its receipt already exists; use a fresh path", file=sys.stderr)
        return 2
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise ValueError("calibration-text requires the tokenizers package: pip install tokenizers") from error
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prefix_ids = [int(item) for item in args.prefix_ids.split(",")]
    text = args.source.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    try:
        segments, skipped, stride = render(tokenizer, text, prefix_ids, args.ctx_size, args.chunks)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(segments), encoding="utf-8", newline="")
    receipt = {
        "schema": CALIBRATION_SCHEMA,
        "out": str(args.out.resolve()),
        "out_sha256": sha256_file(args.out),
        "source": str(args.source.resolve()),
        "source_sha256": sha256_file(args.source),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "prefix_ids": prefix_ids,
        "ctx_size": args.ctx_size,
        "chunks": len(segments),
        "skipped": skipped,
        "stride_tokens": stride,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tools.convert.gemma4_q4", description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    build = subs.add_parser("convert", help="Read BF16 source and write Q4/Q5/FP8 V3 artifact plus receipts")
    build.add_argument("--model", required=True, type=Path)
    build.add_argument("--out", required=True, type=Path)
    build.add_argument("--name", default="")
    build.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    build.add_argument("--rows-per-chunk", type=int, default=512)
    build.add_argument("--text-only", action="store_true", help="Omit source vision tower")
    build.add_argument(
        "--vision-tower",
        choices=VISION_TOWERS,
        default="q8",
        help="Stored encoding of the vision tower: q8 (default: Q8_G32 RowSplit, FP8 per-row for mlp/down "
        "whose K = 4304, BF16 norms/position table; ~0.58 GiB), bf16 (the reference build, ~1.07 GiB) or "
        "fp8 (per-row FP8 for every matrix, ~0.56 GiB)",
    )
    build.add_argument(
        "--vision-only",
        action="store_true",
        help="Write the vision component alone (a graft source for `python -m tools.convert.graft`); needs "
        "--no-mtp and reads only the tower's tensors",
    )
    build.add_argument(
        "--weights",
        choices=Q4_WEIGHTS,
        default="q4_g32",
        help="q4_g32: shipping Q4/W4A8 recipe (default). q4_g32_a16: same Q4 weights with A16 only. "
        "q5_g64: native five-bit group64 with AllowA8 target projections (wide FP8 prefill, narrow A16). "
        "q5_g64_a16: identical Q5 storage, A16 only. Both import exact GPTQ5 with --gptq-source, otherwise "
        "BF16-source RTN. fp8_row: near-BF16 A16 reference, not a deliverable",
    )
    build.add_argument(
        "--group-size",
        type=int,
        choices=(32, 64, 128, 256),
        default=32,
        help="Q4 logical absmax group for projections not matched by --region-group. Values above 32 "
        "use the emulated method: g32 words with the coarse scale repeated, so quality is "
        "measured but the file does not shrink. Ignored for --weights fp8_row",
    )
    build.add_argument(
        "--region-group",
        action="append",
        default=[],
        metavar="REGION=G",
        help="Per-region logical group; repeat. Regions: "
        + ", ".join(Q4_REGIONS)
        + ". The first matching flag wins, in command order",
    )
    build.add_argument(
        "--scale-search",
        choices=SCALE_SEARCHES,
        default="absmax",
        help="Q4 scale choice. absmax: existing control. mse: exact squared-error scale search "
        "(unweighted). weighted: the same search with imatrix importance (needs --imatrix)",
    )
    build.add_argument(
        "--native-groups",
        action="store_true",
        help="Q4 only: store logical groups above 32 in real q4_g128_fp16/q4_g256_fp16 instead of repeated "
        "g32 scales. Q4 group64 has no Gemma kernels. Q5 recipes are already native group64; do not pass this flag",
    )
    build.add_argument(
        "--imatrix",
        type=Path,
        help="GGUF imatrix for --scale-search weighted (needs `pip install gguf`). A file from a different "
        "model is a sensitivity arm, recorded as such; production statistics come from the target model",
    )
    build.add_argument(
        "--mtp-assistant",
        type=Path,
        help=f"Local {ASSISTANT_REPO} directory embedded as the mtp component (required unless --no-mtp)",
    )
    build.add_argument("--no-mtp", action="store_true", help="Explicitly build without the MTP assistant")
    build.add_argument(
        "--mtp-weights",
        choices=MTP_WEIGHTS,
        default=None,
        help="Storage of the MTP assistant's layer projections (query, output, gate, up, down): fp8 (FP8 per-row; "
        "the default for Q4/Q5 weights), bf16 (the old layout, 184 MB larger), q4 (q4_g32; 81 MB smaller than "
        "fp8 but about 1 point lower draft acceptance) or q4_g256 (native q4_g256_fp16, 91 MB smaller than fp8). "
        "They run on 16-bit activations; the assistant's outer projections are unchanged and its head follows "
        "--mtp-head. Draft quality, not target output, is at risk",
    )
    build.add_argument(
        "--mtp-head",
        choices=MTP_HEADS,
        default="fp8",
        help="Storage of the MTP assistant's own 262,144 x 1,024 vocabulary head: fp8 (FP8 per-row; the default), "
        "q4_g32 (118 MB smaller) or q4_g256 (native q4_g256_fp16, 133 MB smaller). Needs the assistant and Q4/Q5 weights. "
        "Draft quality, not target output, is at risk",
    )
    build.add_argument(
        "--vocab-weights",
        choices=VOCAB_WEIGHTS,
        default="fp8",
        help="Storage of the tied vocabulary table (token embedding and output head, one stored object, 262,144 x "
        "5,376): fp8 (FP8 per-row, 1,409,810,432 bytes; the default), or the real native "
        "q4_g256_fp16 / q4_g128_fp16 / q4_g32_fp16 (715,653,120 / 726,663,168 / 792,723,456 bytes: 694 / 683 / 617 MB "
        "smaller). The output head runs on 16-bit activations. Changes the target's logits and gathered embeddings: "
        "measure it",
    )
    build.add_argument(
        "--vocab-scale-search",
        choices=VOCAB_SCALE_SEARCHES,
        default="absmax",
        help="Scale choice of a q4 --vocab-weights table: absmax (default) or mse (exact unweighted squared-error "
        "search per group)",
    )
    build.add_argument(
        "--gptq-source",
        type=Path,
        help="Directory of an external compressed-tensors pack-quantized checkpoint (LLM Compressor GPTQ, "
        "symmetric, static groups, no activation order, text projections only). Q4 recipes require INT4; "
        "q5_g64/q5_g64_a16 require dense-cross-word INT5 group64 and store native q5_g64_fp16. Codes and "
        "binary16-exact scales are copied without re-rounding. Q4 optionally stores native g128/g256 "
        "with --native-groups. Incompatible layouts and bit widths are refused. Mutually exclusive with "
        "--scale-search/--imatrix/--group-size/--region-group",
    )
    build.add_argument(
        "--gguf-source",
        type=Path,
        help="A llama.cpp GGUF of the same model (llama-quantize output, e.g. IQ3_XS/IQ3_XXS; the first shard of a "
        "split file). Every text-layer projection keeps its GGUF blocks verbatim (ggml_rows_v1 in the GGUF's own "
        "format: IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_0, Q4_K, Q5_K or Q6_K), run by the GGUF block kernels; "
        "--weights q4_g32 (default) lets them take 8-bit activations as q4 trunks do (E4M3 rows + FP8 GEMM at prefill, "
        "the 8-bit GGUF route at decode), --weights q4_g32_a16 keeps the exact 16-bit routes. Vocabulary, norms and "
        "MTP come from --model as before. Mutually exclusive with "
        "--gptq-source/--scale-search/--imatrix/--group-size/--region-group/--native-groups",
    )
    build.add_argument(
        "--q5-gptq-source",
        type=Path,
        help="Mixed Q4/Q5 build: directory of an INT5 group64 compressed-tensors checkpoint (dense cross-word "
        "packing) of the same model, read for the cells named by --q5-unit. Needs --weights q4_g32 or q4_g32_a16 "
        "with the INT4 --gptq-source; every other projection stays Q4",
    )
    build.add_argument(
        "--q5-unit",
        action="append",
        default=[],
        metavar="ROLE[@LAYERS]",
        help="Store this fused projection group in native q5_g64_fp16 (A16Only Use) from --q5-gptq-source. ROLE: "
        "qkv (q,k[,v]), o, gate_up or down; LAYERS: comma list of layer numbers or inclusive ranges such as "
        "0-19,40 (default: all 60). Repeat for several cells. Members of one stored matrix share a format, so "
        "the unit is never smaller than the group",
    )
    build.add_argument(
        "--resource",
        action="append",
        default=[],
        metavar="ROLE=PATH",
        help="Embed this file as the text resource ROLE (chat_template.jinja, tokenizer.json, "
        "tokenizer_config.json, generation_config.json, sampling.json) instead of the default. Without it the "
        "artifact embeds tools/chat_templates/gemma4_fixed.jinja of this checkout as chat_template.jinja and the "
        "checkpoint's own other resources",
    )
    build.add_argument(
        "--dry-run", action="store_true", help="Read-only shape/recipe preflight; writes nothing"
    )
    verify = subs.add_parser("verify", help="Read all artifact objects, validate storage and hash files")
    verify.add_argument("--artifact", required=True, type=Path)
    calibration = subs.add_parser(
        "calibration-text",
        help="Render public text as fixed-length chunks that each start with a chat prefix, for llama-imatrix",
        description="A chat fine-tune scores prose badly without its turn prefix, so statistics collected on "
        "bare text describe activations the model never sees at evaluation. This writes one text file in which "
        "every --ctx-size-token chunk is `prefix + body`; collect it with llama-imatrix --parse-special "
        "--ctx-size N --chunks K. llama-imatrix adds one BOS to the whole file, so the first chunk's literal BOS "
        "is dropped; every later chunk keeps its own. Bodies are spread evenly across the source; a chunk that "
        "does not re-encode to exactly the chunk length is skipped and counted. The source text must be disjoint "
        "from the evaluation corpus: the receipt records its hash. Needs the tokenizers package.",
    )
    calibration.add_argument("--tokenizer", required=True, type=Path, help="tokenizer.json of the target model")
    calibration.add_argument(
        "--source", required=True, type=Path, help="public UTF-8 text, disjoint from the evaluation corpus"
    )
    calibration.add_argument(
        "--prefix-ids", required=True, help="comma-separated prefix token ids, starting with BOS"
    )
    calibration.add_argument("--chunks", required=True, type=int)
    calibration.add_argument("--ctx-size", type=int, default=512)
    calibration.add_argument(
        "--out", required=True, type=Path, help="new text file; a .json receipt is written beside it"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "convert":
            convert_model(args)
        elif args.command == "verify":
            print(json.dumps(verify_artifact(args.artifact), indent=2))
        else:
            return calibration_text(args)
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"gemma4_q4: {error}", file=sys.stderr)
        return 1
