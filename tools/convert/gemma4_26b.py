"""Convert a pinned Gemma 4 26B-A4B text checkpoint (Google base or finetune) to a resident text-only v3 artifact.

This is the first end-to-end 26B path, not a general recipe framework:

* BF16 attention, dense MLP, router, norms and tied vocabulary/head (exactly the checkpoint's
  source bits where the store is BF16);
* one ``gemma4_expert_rs_k64_v1`` q4_g64 bank per layer, built by the existing streaming packer
  (``tools.convert.gemma4_experts.pack_gemma4_expert_bank``);
* no GPTQ/imatrix calibration: the expert banks are RTN q4_g64 bring-up, and no quality claim is
  implied;
* no vision component and no MTP assistant.

The source is read per expert through the safetensors header, so a 50 GB checkpoint is never
materialized whole and no FP32 model copy exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from .gemma4 import build_model
from .gemma4_experts import BANK_LAYOUT, pack_gemma4_expert_bank
from .pipeline import convert
from .recipe import Recipe
from .sources.safetensors import SafetensorsSource


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_recipe(model, model_dir: Path, *, format: str = "q4_g64_fp16") -> Recipe:
    recipe = Recipe(model)
    config = model.config
    if not config.get("enable_moe_block"):
        raise ValueError("the model is not a 26B MoE text checkpoint")
    for layer in range(config["num_hidden_layers"]):
        recipe.assign(
            f"text/layers/{layer}/experts",
            format=format,
            layout=BANK_LAYOUT,
            method=pack_gemma4_expert_bank,
            parameters={"model_dir": str(model_dir)},
        )
    return recipe


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="pinned 26B checkpoint directory")
    parser.add_argument("output", type=Path, help="output .ninfer path (must not exist)")
    parser.add_argument("--device", default="cuda", help="conversion device (default cuda)")
    parser.add_argument("--format", default="q4_g64_fp16", help="expert bank format")
    parser.add_argument("--rows-per-chunk", type=int, default=512)
    parser.add_argument("--name", default=None)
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = SafetensorsSource(args.checkpoint)
    model = build_model(source, components=("text",))
    recipe = build_recipe(model, args.checkpoint, format=args.format)
    config_path = args.checkpoint / "config.json"
    index_path = args.checkpoint / "model.safetensors.index.json"
    provenance = {
        "source": args.source,
        "revision": args.revision,
        "license": args.license,
        "config_sha256": sha256_file(config_path),
        "index_sha256": sha256_file(index_path) if index_path.is_file() else None,
        "expert_format": args.format,
        "expert_method": "rtn_q4_g64_no_imatrix",
        "artifact": "text-only; explicit global K==V; no vision; no MTP",
    }
    report = convert(
        model,
        recipe,
        args.output,
        name=args.name or "Gemma 4 26B-A4B text (q4_g64 experts, BF16 rest)",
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
