"""Pre-bulk proof that the production producer matches the captured eager control.

This is the solve-path proof required before bulk: it calls the same
``wholemodel_producer.down_routed`` / ``down_all`` functions the layer solver imports, at the
solver's real chunk width (one 512-token window; routed rows in capture order), and compares them
against the model's captured eager control. The literal unsquared 1e-3 gate is enforced; any
failure exits nonzero and no bulk solve may start.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gptq import multilayer_validation as mld  # noqa: E402
from tools.gptq.wholemodel_capture import shard_dir, source_gate_up  # noqa: E402
from tools.gptq.wholemodel_producer import (  # noqa: E402
    down_all,
    down_routed,
    producer_sha256,
)

LAYERS = tuple(range(30))


def control_down(module, x, ids, weights, expert, window):
    selected = {expert}
    records = {expert: {"window": [], "token": [], "input": [], "down": []}}
    saved = mld._install_capture_forward(module, mld._capture_experts_forward(module, selected, records, window))
    try:
        module(x, ids, weights)
    finally:
        mld._restore_capture_forward(module, saved)
    if not records[expert]["down"]:
        raise RuntimeError(f"layer {module} expert {expert}: control produced no rows")
    return records[expert]["down"][0].to(torch.bfloat16), records[expert]["token"][0]


def metric(actual: torch.Tensor, produced: torch.Tensor) -> dict:
    actual = actual.detach().to("cpu")
    produced = produced.detach().to("cpu")
    if tuple(actual.shape) != tuple(produced.shape):
        raise RuntimeError(f"shape mismatch {tuple(actual.shape)} vs {tuple(produced.shape)}")
    actual_f = actual.float()
    produced_f = produced.float()
    diff = produced_f - actual_f
    energy = float(torch.sum(actual_f.to(torch.float64) ** 2))
    sse = float(torch.sum(diff.to(torch.float64) ** 2))
    squared = sse / energy if energy else float("inf")
    return {
        "bit_equal": bool(torch.equal(actual, produced)),
        "relative_frobenius_squared": squared,
        "relative_frobenius": squared ** 0.5,
        "max_abs": float(diff.abs().max()) if diff.numel() else 0.0,
        "finite": bool(torch.isfinite(produced).all()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-cap-gib", type=float, default=28.5)
    args = parser.parse_args(argv)

    frozen = json.loads((args.results / "down-precision.json").read_text(encoding="utf-8"))
    samples = [{"layer": int(item["layer"]), "expert": int(item["expert"]), "window": 0} for item in frozen]
    mld.LAYERS = LAYERS
    mld._tree = args.tree
    model, load_receipt = mld.load_model(args.tree, max_gpu_gib=args.gpu_cap_gib)
    device = next(model.parameters()).device
    routed = []
    all_token = []
    for sample in samples:
        layer, expert, window = sample["layer"], sample["expert"], sample["window"]
        payload = torch.load(shard_dir(args.capture, layer, 0) / "payload.pt", map_location="cpu")
        x = payload["x_all"][window].to(device, torch.bfloat16)
        ids = payload["router_ids"][window].to(device, torch.int64)
        weights = payload["router_weights"][window].to(device, torch.float32)
        source = source_gate_up(args.tree, layer, expert).to(device, torch.bfloat16)
        module = model.model.layers[layer].experts
        actual, tokens = control_down(module, x, ids, weights, expert, window)
        produced, produced_tokens = down_routed(x, source, ids, expert)
        if not torch.equal(tokens.to(torch.int64).cpu(), produced_tokens.to(torch.int64).cpu()):
            raise RuntimeError(f"layer {layer} expert {expert}: routed row order differs from capture")
        routed.append({"layer": layer, "expert": expert, "rows": int(tokens.numel()), **metric(actual, produced)})
        # All-token control: route every token once, in slot 0, then read this expert's down.
        synthetic = torch.full_like(ids, (expert + 1) % 128)
        synthetic[:, 0] = expert
        actual_all, _ = control_down(module, x, synthetic, torch.ones_like(weights), expert, window)
        produced_all = down_all(x, source)
        all_token.append({"layer": layer, "expert": expert, "rows": int(x.shape[0]), **metric(actual_all, produced_all)})
    routed_max = max(item["relative_frobenius"] for item in routed)
    all_max = max(item["relative_frobenius"] for item in all_token)
    receipt = {
        "schema": "dc26b-gptq-wholemodel-producer-proof/1",
        "producer": producer_sha256(),
        "producer_route": "GPU eager BF16 F.linear + gelu_pytorch_tanh(gate) * up",
        "chunk_width_tokens": 512,
        "frozen_samples": len(samples),
        "routed": {"samples": len(routed), "max_relative_frobenius": routed_max,
                   "literal_gate_1e-3_ok": routed_max <= 1e-3, "checks": routed},
        "all_token_off_distribution": {"samples": len(all_token), "max_relative_frobenius": all_max,
                                       "literal_gate_1e-3_ok": all_max <= 1e-3, "checks": all_token},
        "all_finite": all(item["finite"] for item in routed + all_token),
        "load": load_receipt,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "producer": receipt["producer"],
        "routed_max": routed_max,
        "routed_literal_ok": receipt["routed"]["literal_gate_1e-3_ok"],
        "all_token_max": all_max,
        "all_token_literal_ok": receipt["all_token_off_distribution"]["literal_gate_1e-3_ok"],
        "all_finite": receipt["all_finite"],
    }, indent=2), flush=True)
    return 0 if receipt["routed"]["literal_gate_1e-3_ok"] and receipt["all_token_off_distribution"]["literal_gate_1e-3_ok"] and receipt["all_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
