"""Checkpointed all-layer BF16 calibration capture for the DC 26B-A4B whole-model packet.

This is the capture-only stage authorized by the parent: it builds the 30-layer text tree, captures
the 320 English calibration windows into atomic per-layer 20-window shards, verifies the capture
instrument and storage contract, and writes class counts plus a revised offline forecast. It does
not compute a Hessian, solve GPTQ, assemble a bank, build an artifact or score anything.

The protocol is ``docs/plans/20261202-dc-26b-gptq-wholemodel-first-comparison.md`` in
``llama-local-tooling``. The shard transport and the eager-expert bit check reuse
``tools.gptq.multilayer_validation`` / ``multilayer_sharded`` patterns; the quantizer is not
imported for any solve here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gptq import multilayer_validation as mld  # noqa: E402
from tools.gptq.expert_calibration import build_text_tree_26b  # noqa: E402
from tools.gptq.make_calib import GEMMA4_CHAT_PREFIX, calibration_rows  # noqa: E402

SCHEMA = "dc26b-gptq-wholemodel-capture/1"
CONTEXT = 512
CALIB_WINDOWS = 320
SHARD_WINDOWS = 20
LAYERS = tuple(range(30))
PREFIX = tuple(int(value) for value in GEMMA4_CHAT_PREFIX.split(","))
K_GATE_UP = 2816
K_DOWN = 704
THRESHOLD_GATE_UP = 2 * K_GATE_UP
THRESHOLD_DOWN = 2 * K_DOWN
SHINGLE = 13

# Measurement bases from the design doc (16-thread CPU, measured 2026-12-02).
RATES = {
    "weighted_gate_up_s": 0.047,
    "weighted_down_s": 0.010,
    "gptq_gate_up_s": 0.84,
    "gptq_down_s": 0.06,
    "hessian_gate_up_per_10k_s": 0.235,
    "hessian_down_per_10k_s": 0.018,
    "hessian_all_token_gate_up_layer_s": 6.36,
    "hessian_all_token_down_expert_s": 5.8,
    "pack_gate_up_s": 0.026,
    "pack_down_s": 0.002,
    "oracle_matrix_s": 0.33,
}


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_torch_save(path: Path, value: object) -> str:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)
    return sha_file(path)


def producer_identity(tree: Path, calib_pt: Path, dc: Path, shard_windows: int) -> dict:
    receipt = tree / "build-receipt.json"
    return {
        "schema": SCHEMA,
        "driver_sha256": sha_file(Path(__file__).resolve()),
        "expert_quant_sha256": sha_file(ROOT / "tools/gptq/expert_quant.py"),
        "tree_config_sha256": sha_file(tree / "config.json"),
        "tree_index_sha256": sha_file(tree / "model.safetensors.index.json"),
        "tree_build_receipt_sha256": sha_file(receipt) if receipt.exists() else None,
        "calib_pt_sha256": sha_file(calib_pt),
        "source_config_sha256": sha_file(dc / "config.json"),
        "source_index_sha256": sha_file(dc / "model.safetensors.index.json"),
        "tokenizer_sha256": sha_file(dc / "tokenizer.json"),
        "layers": list(LAYERS),
        "context": CONTEXT,
        "shard_windows": shard_windows,
    }


def load_calibration(calib_pt: Path, calib_text: Path, tokenizer_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the exact int32 [400,512] rows and the contiguous 320-row capture slice."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    regenerated = calibration_rows(calib_text.read_text(encoding="utf-8"), tokenizer, CONTEXT, list(PREFIX))
    expected = torch.tensor(regenerated, dtype=torch.int32)
    stored = torch.load(calib_pt, map_location="cpu")
    if stored.dtype != torch.int32 or tuple(stored.shape) != (400, CONTEXT):
        raise RuntimeError(f"calibration .pt is {stored.dtype} {tuple(stored.shape)}, expected int32 [400,{CONTEXT}]")
    if not torch.equal(stored, expected):
        raise RuntimeError("stored calibration rows differ from the pinned rendered text")
    rows = stored[:CALIB_WINDOWS].contiguous()
    if tuple(rows.shape) != (CALIB_WINDOWS, CONTEXT):
        raise RuntimeError("calibration rows are not contiguous 320 x 512")
    if not torch.equal(rows[:, : len(PREFIX)], torch.tensor(PREFIX, dtype=torch.int32).expand(CALIB_WINDOWS, -1)):
        raise RuntimeError("calibration row does not start with the frozen chat prefix")
    return stored, rows


def shard_dir(root: Path, layer: int, start: int) -> Path:
    return root / f"layer-{layer:02d}" / f"shard-{start:04d}"


def top8_check(ids: torch.Tensor, weights: torch.Tensor, layer: int, window: int) -> dict:
    if tuple(ids.shape) != (CONTEXT, 8) or tuple(weights.shape) != (CONTEXT, 8):
        raise RuntimeError(f"layer {layer} window {window}: router shape {tuple(ids.shape)}/{tuple(weights.shape)}")
    host_ids = ids.detach().to("cpu", torch.int32)
    if int(host_ids.min()) < 0 or int(host_ids.max()) >= 128:
        raise RuntimeError(f"layer {layer} window {window}: router id outside [0,128)")
    ordered = torch.sort(host_ids, dim=1).values
    if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
        raise RuntimeError(f"layer {layer} window {window}: duplicate expert in one top-8")
    if not bool(torch.isfinite(weights.detach()).all()):
        raise RuntimeError(f"layer {layer} window {window}: non-finite router weight")
    return {"events": int(host_ids.numel()), "unique_rows": True, "weights_finite": True}


def source_gate_up(tree: Path, layer: int, expert: int) -> torch.Tensor:
    from safetensors import safe_open

    index = json.loads((tree / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    key = f"model.layers.{layer}.experts.gate_up_proj"
    if key not in index:
        raise RuntimeError(f"tree is missing {key}")
    with safe_open(str(tree / index[key]), framework="pt", device="cpu") as handle:
        return handle.get_slice(key)[expert]


def recording_forward(module, selected: set[int], records: dict, window: int):
    """The pinned eager loop plus recordings for the requested experts only."""
    return mld._capture_experts_forward(module, selected, records, window)


def capture_chunk(
    model,
    rows: torch.Tensor,
    start: int,
    end: int,
    root: Path,
    missing_layers: tuple[int, ...],
    producer: dict,
    tree: Path,
    controls: bool,
) -> tuple[dict, dict, dict]:
    """Capture one contiguous chunk and write one atomic shard per requested layer."""
    device = next(model.parameters()).device
    modules = {layer: model.model.layers[layer].experts for layer in missing_layers}
    acc = {layer: {"x": [], "ids": [], "weights": []} for layer in missing_layers}
    top8_totals = {layer: torch.zeros(128, dtype=torch.int64) for layer in missing_layers}
    out_hooks: list = []
    captured_out: dict[int, torch.Tensor] = {}
    bit_checks: list[dict] = []
    precision: list[dict] = []
    started = time.time()
    for window in range(start, end):
        ids = rows[window : window + 1].to(device).to(torch.int64)
        attention = torch.ones_like(ids)
        position = torch.arange(CONTEXT, device=device).unsqueeze(0)
        recorded: dict[int, dict[str, torch.Tensor]] = {}
        handles = []
        for layer, module in modules.items():
            def make_pre(layer=layer):
                def pre_hook(module, args, kwargs):
                    recorded[layer] = {
                        "x": args[0].detach(),
                        "ids": args[1].detach(),
                        "weights": args[2].detach(),
                    }
                return pre_hook
            handles.append(module.register_forward_pre_hook(make_pre(), with_kwargs=True))
        do_controls = controls and window == start
        if do_controls:
            for layer, module in modules.items():
                def make_out(layer=layer):
                    def out_hook(module, args, output):
                        captured_out[layer] = output.detach()
                    return out_hook
                out_hooks.append(module.register_forward_hook(make_out()))
        try:
            with torch.inference_mode():
                model(input_ids=ids, attention_mask=attention, position_ids=position, use_cache=False, output_hidden_states=False)
        finally:
            for handle in handles:
                handle.remove()
            for handle in out_hooks:
                handle.remove()
            out_hooks.clear()
        for layer in missing_layers:
            rec = recorded[layer]
            check = top8_check(rec["ids"], rec["weights"], layer, window)
            top8_totals[layer] += torch.bincount(rec["ids"].detach().to("cpu", torch.int64).flatten(), minlength=128)
            acc[layer]["x"].append(rec["x"].to("cpu", torch.bfloat16))
            acc[layer]["ids"].append(rec["ids"].to("cpu", torch.int32))
            acc[layer]["weights"].append(rec["weights"].to("cpu", torch.float32))
            if do_controls and check["events"] != CONTEXT * 8:
                raise RuntimeError(f"layer {layer} window {window}: top-8 event count {check['events']}")
        if do_controls:
            for layer in missing_layers:
                module = modules[layer]
                rec = recorded[layer]
                counts = torch.bincount(rec["ids"].detach().to("cpu", torch.int64).flatten(), minlength=128)
                chosen = [int(index) for index in torch.topk(counts, k=min(3, int((counts > 0).sum()))).indices.tolist()]
                selected = set(chosen)
                sample = {expert: {"window": [], "token": [], "input": [], "down": []} for expert in selected}
                saved = mld._install_capture_forward(module, recording_forward(module, selected, sample, window))
                try:
                    got = module(rec["x"], rec["ids"], rec["weights"])
                finally:
                    mld._restore_capture_forward(module, saved)
                if not torch.equal(got.detach().cpu(), captured_out[layer].detach().cpu()):
                    raise RuntimeError(f"layer {layer} window {window}: recording loop is not bit-identical")
                bit_checks.append({"layer": layer, "window": window, "bit_identical": True})
                for expert, sample_rec in sample.items():
                    if not sample_rec["input"]:
                        continue
                    x = sample_rec["input"][0].to(torch.float32)
                    down = sample_rec["down"][0].to(torch.float32)
                    gate_up = source_gate_up(tree, layer, expert).to(torch.float32)
                    fused = x @ gate_up.t()
                    gate, up = fused.chunk(2, dim=-1)
                    recomputed = module.act_fn(gate) * up
                    diff = recomputed - down
                    energy = float(torch.sum(down.to(torch.float64) ** 2))
                    sse = float(torch.sum(diff.to(torch.float64) ** 2))
                    # The prior packet's 1e-3 bound is on the squared relative Frobenius
                    # (sse / energy); its reported 1.58e-5 is that squared value. Report both.
                    relative_squared = sse / energy if energy else float("inf")
                    relative_norm = relative_squared ** 0.5
                    maximum = float(diff.abs().max()) if down.numel() else 0.0
                    precision.append({
                        "layer": layer,
                        "expert": expert,
                        "rows": int(x.shape[0]),
                        "relative_frobenius_squared": relative_squared,
                        "relative_frobenius": relative_norm,
                        "max_abs": maximum,
                        "finite": bool(torch.isfinite(recomputed).all()),
                    })
                    if not torch.isfinite(recomputed).all() or relative_squared > 1e-3:
                        raise RuntimeError(
                            f"layer {layer} expert {expert}: down-input squared relative {relative_squared} > 1e-3"
                        )
    seconds = time.time() - started
    receipts = {}
    for layer in missing_layers:
        x_all = torch.stack(acc[layer]["x"], dim=0).contiguous()
        router_ids = torch.stack(acc[layer]["ids"], dim=0).contiguous()
        router_weights = torch.stack(acc[layer]["weights"], dim=0).contiguous()
        expected_shape = (end - start, CONTEXT, 2816)
        if tuple(x_all.shape) != expected_shape or x_all.dtype != torch.bfloat16:
            raise RuntimeError(f"layer {layer}: x_all {tuple(x_all.shape)} {x_all.dtype}")
        if tuple(router_ids.shape) != (end - start, CONTEXT, 8) or router_ids.dtype != torch.int32:
            raise RuntimeError(f"layer {layer}: router_ids {tuple(router_ids.shape)} {router_ids.dtype}")
        if tuple(router_weights.shape) != (end - start, CONTEXT, 8) or router_weights.dtype != torch.float32:
            raise RuntimeError(f"layer {layer}: router_weights {tuple(router_weights.shape)} {router_weights.dtype}")
        raw_bytes = x_all.numel() * x_all.element_size() + router_ids.numel() * 4 + router_weights.numel() * 4
        payload = {
            "schema": SCHEMA,
            "layer": layer,
            "corpus": "en",
            "split": "calibration",
            "start": start,
            "end": end,
            "dtype": {"x_all": str(x_all.dtype), "router_ids": str(router_ids.dtype), "router_weights": str(router_weights.dtype)},
            "shape": {"x_all": list(x_all.shape), "router_ids": list(router_ids.shape), "router_weights": list(router_weights.shape)},
            "x_all": x_all,
            "router_ids": router_ids,
            "router_weights": router_weights,
        }
        directory = shard_dir(root, layer, start)
        # A valid shard was filtered out before this call. An incomplete directory is recaptured
        # in place; a completed shard is never overwritten because it is skipped by validation.
        directory.mkdir(parents=True, exist_ok=True)
        payload_sha = atomic_torch_save(directory / "payload.pt", payload)
        manifest = {
            **producer,
            "layer": layer,
            "corpus": "en",
            "split": "calibration",
            "start": start,
            "end": end,
            "windows": end - start,
            "rows_sha256": sha_bytes(rows[start:end].numpy().tobytes()),
            "payload_sha256": payload_sha,
            "payload_bytes": (directory / "payload.pt").stat().st_size,
            "raw_bytes": raw_bytes,
            "dtype": payload["dtype"],
            "shape": payload["shape"],
            "top8": {
                "events": int(top8_totals[layer].sum()),
                "counts_sum": int(torch.bincount(router_ids.flatten().to(torch.int64), minlength=128).sum()),
                "counts": torch.bincount(router_ids.flatten().to(torch.int64), minlength=128).tolist(),
            },
            "seconds": seconds,
            "complete": True,
        }
        write_json(directory / "manifest.json", manifest)
        receipts[layer] = manifest
    return receipts, {"bit_checks": bit_checks, "precision": precision}, {"seconds": seconds, "windows": end - start}


def validate_shard(directory: Path, producer: dict, rows: torch.Tensor, layer: int, start: int, end: int) -> dict | None:
    manifest_path = directory / "manifest.json"
    payload_path = directory / "payload.pt"
    if not manifest_path.exists() or not payload_path.exists():
        return None
    try:
        manifest = read_json(manifest_path)
    except Exception:
        return None
    if {key: manifest.get(key) for key in producer} != producer:
        return None
    if manifest.get("layer") != layer or manifest.get("start") != start or manifest.get("end") != end:
        return None
    if manifest.get("complete") is not True:
        return None
    if manifest.get("rows_sha256") != sha_bytes(rows[start:end].numpy().tobytes()):
        return None
    if manifest.get("payload_sha256") != sha_file(payload_path):
        return None
    payload = torch.load(payload_path, map_location="cpu")
    if tuple(payload["x_all"].shape) != (end - start, CONTEXT, 2816) or payload["x_all"].dtype != torch.bfloat16:
        return None
    if tuple(payload["router_ids"].shape) != (end - start, CONTEXT, 8) or payload["router_ids"].dtype != torch.int32:
        return None
    if tuple(payload["router_weights"].shape) != (end - start, CONTEXT, 8) or payload["router_weights"].dtype != torch.float32:
        return None
    raw = payload["x_all"].numel() * 2 + payload["router_ids"].numel() * 4 + payload["router_weights"].numel() * 4
    if raw != manifest.get("raw_bytes"):
        return None
    return manifest


def fixture(model, rows: torch.Tensor, root: Path, producer: dict, tree: Path) -> dict:
    """Two windows as one shard vs 1+1 shards; compare every layer tensor bitwise."""
    layers = (0, 14, 29)
    full_root = root / "fixture" / "full"
    split_root = root / "fixture" / "split"
    capture_chunk(model, rows, 0, 2, full_root, layers, producer, tree, controls=False)
    capture_chunk(model, rows, 0, 1, split_root, layers, producer, tree, controls=False)
    capture_chunk(model, rows, 1, 2, split_root, layers, producer, tree, controls=False)
    checks = {}
    for layer in layers:
        full = torch.load(shard_dir(full_root, layer, 0) / "payload.pt", map_location="cpu")
        first = torch.load(shard_dir(split_root, layer, 0) / "payload.pt", map_location="cpu")
        second = torch.load(shard_dir(split_root, layer, 1) / "payload.pt", map_location="cpu")
        for key in ("x_all", "router_ids", "router_weights"):
            joined = torch.cat([first[key], second[key]], dim=0)
            checks[f"{layer}/{key}"] = bool(torch.equal(joined, full[key]))
    receipt = {
        "schema": "dc26b-gptq-wholemodel-fixture/1",
        "producer": producer,
        "layers": list(layers),
        "full_root": str(full_root),
        "split_root": str(split_root),
        "checks": checks,
        "all_equal": all(checks.values()),
    }
    write_json(root / "fixture-receipt.json", receipt)
    if not receipt["all_equal"]:
        raise RuntimeError("fixture: sharded payload is not bitwise equal to the uninterrupted payload")
    return receipt


def capture(args: argparse.Namespace) -> int:
    tree = args.tree
    dc = args.dc
    calib_pt = args.calib_pt
    capture_root = args.out
    capture_root.mkdir(parents=True, exist_ok=True)
    stored, rows = load_calibration(calib_pt, args.calib_text, dc / "tokenizer.json")
    producer = producer_identity(tree, calib_pt, dc, args.shard_windows)
    mld.LAYERS = LAYERS
    mld._tree = tree
    model, load_receipt = mld.load_model(tree, max_gpu_gib=args.gpu_cap_gib)
    resource = {
        "load": load_receipt,
        "gpu_free_after_load": mld.cuda_free_bytes(),
        "host_free_after_load": mld.host_free_bytes(),
        "host_free_min": mld.host_free_bytes(),
        "peak_allocated": 0,
        "peak_reserved": 0,
    }
    fixture_receipt = None
    if args.fixture:
        fixture_path = capture_root / "fixture-receipt.json"
        existing_fixture = read_json(fixture_path) if fixture_path.exists() else None
        if existing_fixture and existing_fixture.get("all_equal") is True and existing_fixture.get("producer") == producer:
            fixture_receipt = existing_fixture
        else:
            fixture_receipt = fixture(model, rows, capture_root, producer, tree)
    shard_receipts = []
    bit_checks = []
    precision = []
    first_new = None
    started = time.time()
    for start in range(0, CALIB_WINDOWS, args.shard_windows):
        end = min(CALIB_WINDOWS, start + args.shard_windows)
        missing = tuple(layer for layer in LAYERS if validate_shard(shard_dir(capture_root, layer, start), producer, rows, layer, start, end) is None)
        if not missing:
            for layer in LAYERS:
                manifest = read_json(shard_dir(capture_root, layer, start) / "manifest.json")
                shard_receipts.append({
                    "layer": layer,
                    "start": start,
                    "end": end,
                    "reused": True,
                    "seconds": manifest.get("seconds"),
                    "payload_sha256": manifest.get("payload_sha256"),
                    "payload_bytes": manifest.get("payload_bytes"),
                    "raw_bytes": manifest.get("raw_bytes"),
                })
            continue
        controls = first_new is None
        if controls:
            first_new = start
        chunk_started = time.time()
        manifests, control_receipt, timing = capture_chunk(model, rows, start, end, capture_root, missing, producer, tree, controls=controls)
        if controls:
            bit_checks = control_receipt["bit_checks"]
            precision = control_receipt["precision"]
        for layer in missing:
            manifest = manifests[layer]
            shard_receipts.append({
                "layer": layer,
                "start": start,
                "end": end,
                "reused": False,
                "seconds": timing["seconds"],
                "payload_sha256": manifest["payload_sha256"],
                "payload_bytes": manifest["payload_bytes"],
                "raw_bytes": manifest["raw_bytes"],
            })
        resource["host_free_min"] = min(resource["host_free_min"], mld.host_free_bytes())
        resource["peak_allocated"] = max(resource["peak_allocated"], torch.cuda.max_memory_allocated(0))
        resource["peak_reserved"] = max(resource["peak_reserved"], torch.cuda.max_memory_reserved(0))
        print(f"chunk {start}-{end}: {len(missing)} new layer shards in {timing['seconds']:.1f}s", flush=True)
    total_seconds = time.time() - started
    if producer_identity(tree, calib_pt, dc, args.shard_windows) != producer:
        raise RuntimeError("producer identity changed during the capture")
    raw_bytes = sum(item.get("raw_bytes", 0) for item in shard_receipts)
    file_bytes = sum(item.get("payload_bytes", 0) for item in shard_receipts)
    receipt = {
        "schema": "dc26b-gptq-wholemodel-capture-receipt/1",
        "producer": producer,
        "tree": str(tree),
        "calib_pt": str(calib_pt),
        "calib_text": str(args.calib_text),
        "rows": CALIB_WINDOWS,
        "shard_windows": args.shard_windows,
        "layers": list(LAYERS),
        "fixture": fixture_receipt,
        "shards": {
            "total": len(shard_receipts),
            "reused": sum(1 for item in shard_receipts if item["reused"]),
            "written": sum(1 for item in shard_receipts if not item["reused"]),
            "raw_bytes": raw_bytes,
            "file_bytes": file_bytes,
            "seconds": total_seconds,
        },
        "throughput": {
            "first_new_chunk": first_new,
            "seconds_for_first_chunk": next((item["seconds"] for item in shard_receipts if item["start"] == first_new and not item["reused"]), None),
            "windows_per_second": (CALIB_WINDOWS / total_seconds) if total_seconds else None,
        },
        "resources": resource,
        "bit_identity": bit_checks,
        "down_precision": precision,
        "complete": True,
    }
    write_json(capture_root / "capture-receipt.json", receipt)
    write_json(args.results / "down-precision.json", precision)
    write_json(args.results / "bit-identity.json", bit_checks)
    print(json.dumps({"complete": True, "shards": receipt["shards"], "throughput": receipt["throughput"]}, indent=2), flush=True)
    return 0


def verify(args: argparse.Namespace) -> int:
    stored, rows = load_calibration(args.calib_pt, args.calib_text, args.dc / "tokenizer.json")
    producer = producer_identity(args.tree, args.calib_pt, args.dc, args.shard_windows)
    shards = []
    top8 = {}
    for layer in LAYERS:
        total = torch.zeros(128, dtype=torch.int64)
        for start in range(0, CALIB_WINDOWS, args.shard_windows):
            end = min(CALIB_WINDOWS, start + args.shard_windows)
            directory = shard_dir(args.out, layer, start)
            manifest = validate_shard(directory, producer, rows, layer, start, end)
            if manifest is None:
                raise RuntimeError(f"invalid/missing shard {directory}")
            payload = torch.load(directory / "payload.pt", map_location="cpu")
            total += torch.bincount(payload["router_ids"].flatten().to(torch.int64), minlength=128)
            shards.append({"layer": layer, "start": start, "end": end, "raw_bytes": manifest["raw_bytes"], "payload_bytes": manifest["payload_bytes"]})
        top8[str(layer)] = {"events": int(total.sum()), "counts": total.tolist()}
        if int(total.sum()) != CALIB_WINDOWS * CONTEXT * 8:
            raise RuntimeError(f"layer {layer}: top8 conservation {int(total.sum())} != {CALIB_WINDOWS * CONTEXT * 8}")
    raw = sum(item["raw_bytes"] for item in shards)
    files = sum(item["payload_bytes"] for item in shards)
    receipt = {
        "schema": "dc26b-gptq-wholemodel-verify/1",
        "producer": producer,
        "layers": list(LAYERS),
        "shards": len(shards),
        "raw_bytes": raw,
        "file_bytes": files,
        "top8": top8,
        "all_valid": True,
    }
    write_json(args.results / "capture-verify.json", receipt)
    print(json.dumps({"all_valid": True, "shards": len(shards), "raw_bytes": raw, "file_bytes": files}, indent=2), flush=True)
    return 0


def classify(counts: list[int]) -> dict:
    gate_up = {"common": 0, "sparse": 0, "zero": 0}
    down = {"common": 0, "sparse": 0, "zero": 0}
    bridge = []
    for expert, n in enumerate(counts):
        if n == 0:
            gate_up["zero"] += 1
            down["zero"] += 1
        else:
            gate_up["common" if n >= THRESHOLD_GATE_UP else "sparse"] += 1
            down["common" if n >= THRESHOLD_DOWN else "sparse"] += 1
            if THRESHOLD_DOWN <= n < THRESHOLD_GATE_UP:
                bridge.append({"expert": expert, "n_cal": n, "gate_up": "sparse", "down": "common"})
    if gate_up["zero"] != down["zero"]:
        raise RuntimeError("zero sets differ between gate/up and down")
    return {"gate_up": gate_up, "down": down, "gate_up_sparse_down_common": bridge}


def classes(args: argparse.Namespace) -> int:
    stored, rows = load_calibration(args.calib_pt, args.calib_text, args.dc / "tokenizer.json")
    producer = producer_identity(args.tree, args.calib_pt, args.dc, args.shard_windows)
    per_layer = []
    totals = {"gate_up": {"common": 0, "sparse": 0, "zero": 0}, "down": {"common": 0, "sparse": 0, "zero": 0}}
    zero_cells = []
    all_counts = {}
    for layer in LAYERS:
        pieces = []
        for start in range(0, CALIB_WINDOWS, args.shard_windows):
            end = min(CALIB_WINDOWS, start + args.shard_windows)
            directory = shard_dir(args.out, layer, start)
            manifest = validate_shard(directory, producer, rows, layer, start, end)
            if manifest is None:
                raise RuntimeError(f"invalid/missing shard {directory}")
            pieces.append(torch.load(directory / "payload.pt", map_location="cpu")["router_ids"])
        ids = torch.cat(pieces, dim=0)
        if tuple(ids.shape) != (CALIB_WINDOWS, CONTEXT, 8):
            raise RuntimeError(f"layer {layer}: assembled router ids {tuple(ids.shape)}")
        counts = torch.bincount(ids.flatten().to(torch.int64), minlength=128).tolist()
        if sum(counts) != CALIB_WINDOWS * CONTEXT * 8:
            raise RuntimeError(f"layer {layer}: top8 conservation")
        classified = classify(counts)
        all_counts[str(layer)] = counts
        for group in ("gate_up", "down"):
            for name in ("common", "sparse", "zero"):
                totals[group][name] += classified[group][name]
        for expert, n in enumerate(counts):
            if n == 0:
                zero_cells.append({"layer": layer, "expert": expert})
        per_layer.append({
            "layer": layer,
            "counts": counts,
            "gate_up": classified["gate_up"],
            "down": classified["down"],
            "gate_up_sparse_down_common": classified["gate_up_sparse_down_common"],
            "gate_up_matrix_cells": {key: 2 * value for key, value in classified["gate_up"].items()},
            "down_matrix_cells": grouped_down(classified["down"]),
        })
    zero_matrix_cells = len(zero_cells) * 3
    receipt = {
        "schema": "dc26b-gptq-wholemodel-class-counts/1",
        "producer": producer,
        "thresholds": {"gate_up_2K": THRESHOLD_GATE_UP, "down_2K": THRESHOLD_DOWN},
        "layers": per_layer,
        "totals": totals,
        "zero_experts": zero_cells,
        "zero_experts_count": len(zero_cells),
        "zero_matrix_cells": zero_matrix_cells,
        "matrix_cells": {
            "gate_up_common": 2 * totals["gate_up"]["common"],
            "gate_up_sparse": 2 * totals["gate_up"]["sparse"],
            "gate_up_zero": 2 * totals["gate_up"]["zero"],
            "down_common": totals["down"]["common"],
            "down_sparse": totals["down"]["sparse"],
            "down_zero": totals["down"]["zero"],
        },
        "gate_up_sparse_down_common_count": sum(len(item["gate_up_sparse_down_common"]) for item in per_layer),
        "all_token_down_experts": totals["down"]["sparse"] + totals["down"]["zero"],
        "all_token_gate_up_experts": totals["gate_up"]["sparse"] + totals["gate_up"]["zero"],
    }
    write_json(args.results / "class-counts.json", receipt)
    forecast = revised_forecast(per_layer, totals, args.results)
    write_json(args.results / "revised-forecast.json", forecast)
    print(json.dumps({
        "totals": totals,
        "zero_experts": len(zero_cells),
        "zero_matrix_cells": zero_matrix_cells,
        "gate_up_sparse_down_common": receipt["gate_up_sparse_down_common_count"],
        "forecast_seconds": forecast["total_seconds"],
    }, indent=2), flush=True)
    return 0


def grouped_down(classified: dict) -> dict:
    return dict(classified)


def revised_forecast(per_layer: list[dict], totals: dict, results: Path) -> dict:
    """Point forecast from the measured rates and the actual class counts; not a cap."""
    weighted = 0.0
    gptq = 0.0
    hessian = 0.0
    all_token_down = 0
    all_token_gate_up_layers = 0
    routed_gate_up_hessian = 0.0
    routed_down_hessian = 0.0
    for item in per_layer:
        counts = item["counts"]
        if any(n > 0 for n in counts):
            weighted += 2 * sum(1 for n in counts if n > 0) * RATES["weighted_gate_up_s"]
            weighted += sum(1 for n in counts if n > 0) * RATES["weighted_down_s"]
        all_token_gate_up = sum(1 for n in counts if n < THRESHOLD_GATE_UP)
        all_token_down_here = sum(1 for n in counts if n < THRESHOLD_DOWN)
        weighted += 2 * all_token_gate_up * RATES["weighted_gate_up_s"]
        weighted += all_token_down_here * RATES["weighted_down_s"]
        all_token_down += all_token_down_here
        if all_token_gate_up:
            all_token_gate_up_layers += 1
            hessian += RATES["hessian_all_token_gate_up_layer_s"]
        for n in counts:
            if n >= THRESHOLD_GATE_UP:
                routed_gate_up_hessian += RATES["hessian_gate_up_per_10k_s"] * (n / 10240.0)
            if n >= THRESHOLD_DOWN:
                routed_down_hessian += RATES["hessian_down_per_10k_s"] * (n / 10240.0)
        hessian += all_token_down_here * RATES["hessian_all_token_down_expert_s"]
    hessian += routed_gate_up_hessian + routed_down_hessian
    gptq = 7680 * RATES["gptq_gate_up_s"] + 3840 * RATES["gptq_down_s"]
    pack = 1.5 * (7680 * RATES["pack_gate_up_s"] + 3840 * RATES["pack_down_s"])
    sparse_zero_records = 2 * (2 * (totals["gate_up"]["sparse"] + totals["gate_up"]["zero"]) + (totals["down"]["sparse"] + totals["down"]["zero"]))
    sentinel_records = 3 * 384 * 2
    common_records = 2 * (2 * totals["gate_up"]["common"] + totals["down"]["common"])
    oracle = (sparse_zero_records + sentinel_records + common_records / 16.0) * RATES["oracle_matrix_s"]
    total = weighted + gptq + hessian + pack + oracle
    return {
        "schema": "dc26b-gptq-wholemodel-revised-forecast/1",
        "basis": RATES,
        "rates_are_forecasts_not_caps": True,
        "weighted_seconds": weighted,
        "gptq_seconds": gptq,
        "hessian_seconds": hessian,
        "routed_gate_up_hessian_seconds": routed_gate_up_hessian,
        "routed_down_hessian_seconds": routed_down_hessian,
        "all_token_gate_up_layers": all_token_gate_up_layers,
        "all_token_down_experts": all_token_down,
        "all_token_down_seconds": all_token_down * RATES["hessian_all_token_down_expert_s"],
        "pack_seconds": pack,
        "oracle_seconds": oracle,
        "oracle_records": sparse_zero_records + sentinel_records + common_records / 16.0,
        "weighted_searches": int(
            2 * (sum(1 for item in per_layer for n in item["counts"] if n > 0))
            + sum(1 for item in per_layer for n in item["counts"] if n > 0)
            + 2 * sum(1 for item in per_layer for n in item["counts"] if n < THRESHOLD_GATE_UP)
            + sum(1 for item in per_layer for n in item["counts"] if n < THRESHOLD_DOWN)
        ),
        "gptq_solves": {"gate_up": 7680, "down": 3840, "total": 11520},
        "total_seconds": total,
        "total_hours": total / 3600.0,
        "range_seconds": [0.75 * total, 1.25 * total],
    }


def audit(args: argparse.Namespace) -> int:
    from tokenizers import Tokenizer

    dc = args.dc
    pins = {
        "config.json": "ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3",
        "model.safetensors.index.json": "907826a6e46ff454272bd6db1fee629d5531a2303be22986d825a0871d7dc7a7",
        "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    }
    for name, expected in pins.items():
        actual = sha_file(dc / name)
        if actual != expected:
            raise RuntimeError(f"{name}: {actual} != {expected}")
    stored, rows = load_calibration(args.calib_pt, args.calib_text, dc / "tokenizer.json")
    tokenizer = Tokenizer.from_file(str(dc / "tokenizer.json"))
    calibration_tokens = tokenizer.encode(args.calib_text.read_bytes().decode("utf-8"), add_special_tokens=False).ids
    calibration_shingles = {tuple(calibration_tokens[i : i + SHINGLE]) for i in range(len(calibration_tokens) - SHINGLE + 1)}
    overlap = {"schema": "dc26b-gptq-wholemodel-overlap/1", "shingle_tokens": SHINGLE, "hits": 0, "corpora": []}
    for manifest_path in args.manifest:
        manifest = read_json(manifest_path)
        for stream in manifest["streams"]:
            tokens = tokenizer.encode((manifest_path.parent / stream["path"]).read_bytes().decode("utf-8"), add_special_tokens=False).ids
            hits = calibration_shingles & {tuple(tokens[i : i + SHINGLE]) for i in range(len(tokens) - SHINGLE + 1)}
            overlap["hits"] += len(hits)
            overlap["corpora"].append({"manifest": str(manifest_path), "id": stream["id"], "domain": stream.get("domain"), "tokens": len(tokens), "hits": len(hits)})
    overlap["ok"] = overlap["hits"] == 0
    write_json(args.results / "overlap.json", overlap)
    if not overlap["ok"]:
        raise RuntimeError(f"calibration/evaluation overlap: {overlap['hits']} hits")
    def _usage(path: Path):
        probe = path.resolve()
        while not probe.exists():
            probe = probe.parent
        return shutil.disk_usage(probe)

    disk_out = _usage(args.out)
    disk_results = _usage(args.results)
    import psutil
    host_free = int(psutil.virtual_memory().available)
    gpu_total, gpu_free = torch.cuda.mem_get_info(0) if torch.cuda.is_available() else (0, 0)
    floors = {
        "out_path_checked": str(args.out),
        "out_free_bytes": int(disk_out.free),
        "results_path_checked": str(args.results),
        "results_free_bytes": int(disk_results.free),
        "host_free_bytes": host_free,
        "gpu_free_bytes": int(gpu_free),
        "out_ok": disk_out.free >= 100 * 2**30,
        "results_ok": disk_results.free >= 10 * 2**30,
        "host_ok": host_free >= 42 * 2**30,
        "gpu_ok": gpu_free >= 29 * 2**30,
    }
    if not (floors["out_ok"] and floors["results_ok"] and floors["host_ok"] and floors["gpu_ok"]):
        raise RuntimeError(f"resource floor: {floors}")
    receipt = {
        "schema": "dc26b-gptq-wholemodel-audit/1",
        "pins": pins,
        "calib_pt": {"path": str(args.calib_pt), "sha256": sha_file(args.calib_pt), "shape": list(stored.shape), "dtype": str(stored.dtype)},
        "capture_rows": {"windows": int(rows.shape[0]), "context": int(rows.shape[1]), "prefix": list(PREFIX), "contiguous": True},
        "overlap": overlap,
        "floors": floors,
        "ok": True,
    }
    write_json(args.out, receipt)
    print(json.dumps({"ok": True, "overlap_hits": 0, "floors": floors}, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--dc", type=Path, required=True, help="Dark Craving 26B-A4B model directory")
        p.add_argument("--calib-pt", type=Path, required=True)
        p.add_argument("--calib-text", type=Path, required=True)
        p.add_argument("--tree", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--results", type=Path, required=True)
        p.add_argument("--shard-windows", type=int, default=SHARD_WINDOWS)

    p_audit = sub.add_parser("audit")
    p_audit.add_argument("--dc", type=Path, required=True, help="Dark Craving 26B-A4B model directory")
    p_audit.add_argument("--calib-pt", type=Path, required=True)
    p_audit.add_argument("--calib-text", type=Path, required=True)
    p_audit.add_argument("--manifest", type=Path, action="append", required=True)
    p_audit.add_argument("--results", type=Path, required=True)
    p_audit.add_argument("--out", type=Path, required=True)

    p_tree = sub.add_parser("build-tree")
    p_tree.add_argument("--model", type=Path, required=True, help="Dark Craving 26B-A4B model directory")
    p_tree.add_argument("--out", type=Path, required=True)
    p_tree.add_argument("--layers", type=int, default=30)

    p_capture = sub.add_parser("capture")
    common(p_capture)
    p_capture.add_argument("--fixture", action="store_true", default=True)
    p_capture.add_argument("--no-fixture", dest="fixture", action="store_false")
    p_capture.add_argument("--resume", action="store_true", default=True)
    p_capture.add_argument("--gpu-cap-gib", type=float, default=28.5)

    p_verify = sub.add_parser("verify")
    common(p_verify)
    p_classes = sub.add_parser("classes")
    common(p_classes)

    args = parser.parse_args(argv)
    if args.command == "audit":
        return audit(args)
    if args.command == "build-tree":
        receipt = build_text_tree_26b(args.model, args.out, layers=args.layers)
        if receipt["layers"] != 30:
            raise RuntimeError("tree did not build 30 layers")
        print(json.dumps(receipt, indent=2), flush=True)
        return 0
    if args.command == "capture":
        return capture(args)
    if args.command == "verify":
        return verify(args)
    if args.command == "classes":
        return classes(args)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())
