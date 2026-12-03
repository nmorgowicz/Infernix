"""Layerwise GPU-eager down-input validation for the frozen whole-model capture samples.

The frozen E0F9 gate at ``docs/plans/20261202-dc-26b-gptq-wholemodel-first-comparison.md``
commit ``ad8faab`` is the **unsquared** relative Frobenius norm ``||diff|| / ||down|| <= 1e-3``.
The capture's CPU-float32-vs-BF16 comparison failed that literal gate (norm 0.00678). This tool
does not reinterpret the gate; it recomputes the same frozen samples through the exact GPU eager
GeGLU route and dtype the BF16 capture used and reports the literal unsquared metric.

It loads the 30-layer model once, then for each frozen (layer, expert, window=0) sample reads only
that layer's first capture shard and calls only that layer's ``experts`` module. It does not run a
whole-tree capture, write a shard, compute a Hessian, solve GPTQ, assemble a bank or score.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gptq import multilayer_validation as mld  # noqa: E402
from tools.gptq.wholemodel_capture import shard_dir, source_gate_up  # noqa: E402

LAYERS = tuple(range(30))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-cap-gib", type=float, default=28.5)
    args = parser.parse_args(argv)

    samples = json.loads((args.results / "down-precision.json").read_text(encoding="utf-8"))
    frozen = [{"layer": item["layer"], "expert": item["expert"], "window": 0} for item in samples]
    if not frozen:
        raise RuntimeError("no frozen samples")
    mld.LAYERS = LAYERS
    mld._tree = args.tree
    model, load_receipt = mld.load_model(args.tree, max_gpu_gib=args.gpu_cap_gib)
    device = next(model.parameters()).device
    checks = []
    for item in frozen:
        layer, expert = int(item["layer"]), int(item["expert"])
        payload = torch.load(shard_dir(args.capture, layer, 0) / "payload.pt", map_location="cpu")
        x = payload["x_all"][item["window"]].to(device, torch.bfloat16)
        ids = payload["router_ids"][item["window"]].to(device, torch.int64)
        weights = payload["router_weights"][item["window"]].to(device, torch.float32)
        module = model.model.layers[layer].experts
        selected = {expert}
        records = {expert: {"window": [], "token": [], "input": [], "down": []}}
        saved = mld._install_capture_forward(
            module, mld._capture_experts_forward(module, selected, records, item["window"])
        )
        try:
            module(x, ids, weights)
        finally:
            mld._restore_capture_forward(module, saved)
        if not records[expert]["down"]:
            raise RuntimeError(f"layer {layer} expert {expert}: no actual down rows")
        actual = records[expert]["down"][0].to(device, torch.bfloat16)
        tokens = records[expert]["token"][0].to(device, torch.int64)
        source = source_gate_up(args.tree, layer, expert).to(device, torch.bfloat16)
        fused = F.linear(x[tokens], source)
        gate, up = fused.chunk(2, dim=-1)
        recomputed = module.act_fn(gate) * up
        bit_equal = bool(torch.equal(recomputed, actual))
        diff = recomputed.float() - actual.float()
        energy = float(torch.sum(actual.float().to(torch.float64) ** 2))
        sse = float(torch.sum(diff.to(torch.float64) ** 2))
        relative_squared = sse / energy if energy else float("inf")
        relative_norm = relative_squared ** 0.5
        checks.append({
            "layer": layer,
            "expert": expert,
            "window": item["window"],
            "rows": int(tokens.numel()),
            "bit_equal": bit_equal,
            "relative_frobenius_squared": relative_squared,
            "relative_frobenius": relative_norm,
            "max_abs": float(diff.abs().max()) if diff.numel() else 0.0,
            "finite": bool(torch.isfinite(recomputed).all()),
        })
    maximum_norm = max(item["relative_frobenius"] for item in checks)
    maximum_squared = max(item["relative_frobenius_squared"] for item in checks)
    receipt = {
        "schema": "dc26b-gptq-wholemodel-gpu-eager-down-validation/1",
        "route": "GPU eager BF16 F.linear + module.act_fn(gelu_pytorch_tanh) * up",
        "frozen_samples": len(frozen),
        "bit_equal": sum(1 for item in checks if item["bit_equal"]),
        "max_relative_frobenius": maximum_norm,
        "max_relative_frobenius_squared": maximum_squared,
        "literal_gate_1e-3_ok": maximum_norm <= 1e-3,
        "squared_1e-3_ok": maximum_squared <= 1e-3,
        "all_finite": all(item["finite"] for item in checks),
        "checks": checks,
        "load": load_receipt,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "frozen_samples": len(frozen),
        "bit_equal": receipt["bit_equal"],
        "max_relative_frobenius": maximum_norm,
        "max_relative_frobenius_squared": maximum_squared,
        "literal_gate_1e-3_ok": receipt["literal_gate_1e-3_ok"],
        "all_finite": receipt["all_finite"],
    }, indent=2), flush=True)
    return 0 if receipt["literal_gate_1e-3_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
