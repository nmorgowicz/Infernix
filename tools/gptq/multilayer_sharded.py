"""Atomic, resumable multi-layer DC 26B capture shards for the frozen continuation protocol.

The protocol is the original
``docs/plans/20261202-dc-26b-gptq-multilayer-validation.md`` at 59b2257d54: 320 calibration
windows per corpus, the frozen layers/experts/heldout and unchanged controls. This module only
changes the capture transport: each chunk is written atomically with row/source/schedule/tree/
selection identity and checksums, validated on reuse, and assembled into the original
``{corpus}.pt`` / ``{corpus}-holdout.pt`` layout expected by the solver.

No whole-model conversion, preset change or concurrent GPU work is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gptq import multilayer_validation as mld  # noqa: E402

SCHEMA = "dc26b-gptq-multilayer-shard/1"
CALIB = 320
CHUNK = 20
SELECTION_ENV = "INFERNIX_DC26B_SELECTION_JSON"
HOLDOUT_ENV = "INFERNIX_DC26B_HOLDOUT_JSON"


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


def corpus_rows(corpus: str, split: str) -> tuple[torch.Tensor, list[dict], dict]:
    if split == "calibration":
        source = Path(mld._calib_rows[corpus]) if mld._calib_rows else None
        if source is None:
            raise RuntimeError("calibration rows not configured")
        rows = torch.load(source, map_location="cpu").to(torch.int64)[:CALIB]
        meta = [{"window": i} for i in range(int(rows.shape[0]))]
        return rows, meta, {"kind": "calibration", "source": str(source), "source_sha256": sha_file(source), "windows": int(rows.shape[0])}
    rows, meta, receipt = mld.build_heldout(corpus)
    return rows, meta, {"kind": "heldout", "source": receipt["source"], "manifest_sha256": receipt["manifest_sha256"], "rows_sha256": receipt["rows_sha256"], "windows": int(rows.shape[0])}


def expected_identity(split: str) -> dict:
    return {
        "schema": SCHEMA,
        "tree_config_sha256": sha_file(Path(mld._tree) / "config.json"),
        "tree_index_sha256": sha_file(Path(mld._tree) / "model.safetensors.index.json"),
        "selection_sha256": sha_file(Path(mld.need_env(SELECTION_ENV, "the frozen selection JSON"))),
        "holdout_sha256": sha_file(Path(mld.need_env(HOLDOUT_ENV, "the frozen held-out JSON"))),
        "producer_driver_sha256": sha_file(Path(mld.__file__).resolve()),
        "producer_sharded_sha256": sha_file(Path(__file__).resolve()),
        "layers": list(mld.LAYERS),
        "selected": {str(layer): mld.SELECTED[layer] for layer in mld.LAYERS},
        "context": mld.CONTEXT,
        "split": split,
    }


def shard_path(root: Path, corpus: str, split: str, start: int) -> Path:
    return root / "shards" / corpus / split / f"shard-{start:04d}"


def validate_shard(directory: Path, expected: dict, rows: torch.Tensor, start: int, end: int) -> dict | None:
    manifest = directory / "manifest.json"
    payload = directory / "payload.pt"
    if not manifest.exists() or not payload.exists():
        return None
    try:
        meta = read_json(manifest)
    except Exception:
        return None
    for key, value in expected.items():
        if meta.get(key) != value:
            return None
    if meta.get("start") != start or meta.get("end") != end:
        return None
    if meta.get("payload_sha256") != sha_file(payload):
        return None
    expected_rows = sha_bytes(rows[start:end].numpy().tobytes())
    if meta.get("rows_sha256") != expected_rows:
        return None
    if meta.get("complete") is not True:
        return None
    return meta


def capture_chunk(model, rows, meta, corpus, split, start, end, out_root, source_weights, check_bit, source: dict, expected: dict, chunk_timeout: float) -> dict:
    from transformers.models.gemma4.modeling_gemma4 import ACT2FN

    act_fn = ACT2FN["gelu_pytorch_tanh"]
    device = next(model.parameters()).device
    experts_modules = {layer: model.model.layers[layer].experts for layer in mld.LAYERS}
    selected = {layer: set(mld.SELECTED[layer][corpus].values()) for layer in mld.LAYERS}
    records = {layer: {e: {"window": [], "token": [], "input": [], "down": []} for e in selected[layer]} for layer in mld.LAYERS}
    x_all = {layer: [] for layer in mld.LAYERS}
    router_ids = {layer: [] for layer in mld.LAYERS}
    router_weights = {layer: [] for layer in mld.LAYERS}
    started = time.time()
    last_progress = [started]
    active = [True]

    def watchdog():
        while active[0]:
            time.sleep(5)
            if time.time() - last_progress[0] > chunk_timeout:
                print(f"chunk watchdog: no progress for {chunk_timeout}s", flush=True)
                os._exit(3)

    thread = threading.Thread(target=watchdog, daemon=True)
    thread.start()
    bit = []
    for window in range(start, end):
        last_progress[0] = time.time()
        ids = rows[window : window + 1].to(device)
        attention = torch.ones_like(ids)
        position = torch.arange(mld.CONTEXT, device=device).unsqueeze(0)
        recorded: dict[int, dict[str, torch.Tensor]] = {}
        handles = []
        for layer, module in experts_modules.items():
            def make_pre(layer=layer):
                def pre_hook(module, args, kwargs):
                    recorded[layer] = {"x": args[0].detach(), "ids": args[1].detach(), "weights": args[2].detach()}
                return pre_hook
            handles.append(module.register_forward_pre_hook(make_pre(), with_kwargs=True))
        if check_bit and window == start:
            captured_out: dict[int, torch.Tensor] = {}
            out_handles = []
            for layer, module in experts_modules.items():
                def make_out(layer=layer):
                    def out_hook(module, args, output):
                        captured_out[layer] = output.detach()
                    return out_hook
                out_handles.append(module.register_forward_hook(make_out()))
            try:
                with torch.inference_mode():
                    model(input_ids=ids, attention_mask=attention, position_ids=position, use_cache=False, output_hidden_states=False)
            finally:
                for h in out_handles:
                    h.remove()
            for layer, module in experts_modules.items():
                checks = {e: {"window": [], "token": [], "input": [], "down": []} for e in selected[layer]}
                saved = mld._install_capture_forward(module, mld._capture_experts_forward(module, selected[layer], checks, window))
                try:
                    got = module(recorded[layer]["x"], recorded[layer]["ids"], recorded[layer]["weights"])
                finally:
                    mld._restore_capture_forward(module, saved)
                if not torch.equal(got.detach().cpu(), captured_out[layer].detach().cpu()):
                    raise RuntimeError(f"layer {layer} {corpus} {split}: capture loop not bit-identical")
                bit.append({"layer": layer, "corpus": corpus, "split": split, "window": window, "bit_identical": True})
        saved_forwards = []
        for layer, module in experts_modules.items():
            saved_forwards.append((module, mld._install_capture_forward(module, mld._capture_experts_forward(module, selected[layer], records[layer], window))))
        try:
            with torch.inference_mode():
                model(input_ids=ids, attention_mask=attention, position_ids=position, use_cache=False, output_hidden_states=False)
        finally:
            for module, saved in saved_forwards:
                mld._restore_capture_forward(module, saved)
            for h in handles:
                h.remove()
        for layer in mld.LAYERS:
            x_all[layer].append(recorded[layer]["x"].to("cpu", torch.bfloat16))
            router_ids[layer].append(recorded[layer]["ids"].to("cpu", torch.int32))
            router_weights[layer].append(recorded[layer]["weights"].to("cpu", torch.float32))
    packed = {"corpus": corpus, "split": split, "meta": meta[start:end], "routed": {}}
    for layer in mld.LAYERS:
        packed[f"layer_{layer}"] = {
            "x_all": torch.stack(x_all[layer], dim=0),
            "router_ids": torch.stack(router_ids[layer], dim=0),
            "router_weights": torch.stack(router_weights[layer], dim=0),
        }
        for e, rec in records[layer].items():
            packed["routed"][e] = {
                "window": torch.cat(rec["window"]) if rec["window"] else torch.empty(0, dtype=torch.int32),
                "token": torch.cat(rec["token"]) if rec["token"] else torch.empty(0, dtype=torch.int32),
                "input": torch.cat(rec["input"]) if rec["input"] else torch.empty((0, 2816), dtype=torch.bfloat16),
                "down": torch.cat(rec["down"]) if rec["down"] else torch.empty((0, 704), dtype=torch.bfloat16),
            }
    directory = shard_path(out_root, corpus, split, start)
    directory.mkdir(parents=True, exist_ok=True)
    last_progress[0] = time.time()
    payload_sha = atomic_torch_save(directory / "payload.pt", packed)
    last_progress[0] = time.time()
    manifest = {
        **expected,
        "corpus": corpus,
        "start": start,
        "end": end,
        "windows": end - start,
        "rows_sha256": sha_bytes(rows[start:end].numpy().tobytes()),
        "source": source,
        "payload_sha256": payload_sha,
        "payload_bytes": (directory / "payload.pt").stat().st_size,
        "bit_identity": bit,
        "complete": True,
        "seconds": time.time() - started,
        "tree": str(mld._tree),
    }
    write_json(directory / "manifest.json", manifest)
    active[0] = False
    return manifest


def capture_sharded(tree: Path, out: Path, chunk: int, chunk_timeout: float, corpora: tuple[str, ...], split: str) -> dict:
    mld._tree = tree
    model, load_receipt = mld.load_model(tree, max_gpu_gib=28.5)
    source_weights = mld._load_source_weights(tree)
    out.mkdir(parents=True, exist_ok=True)
    receipt = {"tree": str(tree), "load": load_receipt, "chunk": chunk, "shards": [], "seconds": time.time()}
    for corpus in corpora:
        rows, meta, source = corpus_rows(corpus, split)
        expected = expected_identity(split)
        for start in range(0, int(rows.shape[0]), chunk):
            end = min(int(rows.shape[0]), start + chunk)
            existing = validate_shard(shard_path(out, corpus, split, start), expected, rows, start, end)
            if existing is not None:
                receipt["shards"].append({"corpus": corpus, "split": split, "start": start, "end": end, "reused": True, "seconds": existing.get("seconds")})
                print(f"reused shard {corpus}/{split}/{start}-{end}", flush=True)
                continue
            manifest = capture_chunk(model, rows, meta, corpus, split, start, end, out, source_weights, True, source, expected, chunk_timeout)
            receipt["shards"].append({"corpus": corpus, "split": split, "start": start, "end": end, "reused": False, "seconds": manifest["seconds"], "payload_sha256": manifest["payload_sha256"]})
            print(f"wrote shard {corpus}/{split}/{start}-{end} in {manifest['seconds']:.1f}s", flush=True)
    receipt["seconds"] = time.time() - receipt["seconds"]
    write_json(out / "capture-shard-receipt.json", receipt)
    return receipt


def assemble(out: Path, corpora: tuple[str, ...], splits: tuple[str, ...] = ("calibration", "heldout")) -> dict:
    receipt = {"assembled": {}, "seconds": time.time()}
    targets = {"calibration": lambda c: out / f"{c}.pt", "heldout": lambda c: out / f"{c}-holdout.pt"}
    for corpus in corpora:
        for split in splits:
            target = targets[split](corpus)
            rows, meta, source = corpus_rows(corpus, split)
            expected = expected_identity(split)
            shards = []
            start = 0
            while start < int(rows.shape[0]):
                end = min(int(rows.shape[0]), start + 20)
                # accept any valid shard whose range starts at start; chunk size recorded in manifest
                candidates = sorted((out / "shards" / corpus / split).glob("shard-*"))
                chosen = None
                for candidate in candidates:
                    if not (candidate / "manifest.json").exists():
                        continue
                    manifest = read_json(candidate / "manifest.json")
                    if manifest.get("start") != start:
                        continue
                    end = int(manifest["end"])
                    if validate_shard(candidate, expected, rows, start, end) is None:
                        raise RuntimeError(f"incompatible/incomplete shard {candidate}")
                    chosen = (candidate, manifest)
                    break
                if chosen is None:
                    raise RuntimeError(f"missing shard {corpus}/{split} at {start}")
                shards.append(chosen)
                start = end
            merged = {"corpus": corpus, "split": split, "meta": [], "routed": {}}
            for layer in mld.LAYERS:
                merged[f"layer_{layer}"] = {"x_all": [], "router_ids": [], "router_weights": []}
            for directory, manifest in shards:
                payload = torch.load(directory / "payload.pt", map_location="cpu")
                if sha_file(directory / "payload.pt") != manifest["payload_sha256"]:
                    raise RuntimeError(f"payload hash changed {directory}")
                merged["meta"].extend(payload["meta"])
                for layer in mld.LAYERS:
                    for key in ("x_all", "router_ids", "router_weights"):
                        merged[f"layer_{layer}"][key].append(payload[f"layer_{layer}"][key])
                for e, rec in payload["routed"].items():
                    slot = merged["routed"].setdefault(e, {"window": [], "token": [], "input": [], "down": []})
                    for key in slot:
                        slot[key].append(rec[key])
            for layer in mld.LAYERS:
                for key in ("x_all", "router_ids", "router_weights"):
                    merged[f"layer_{layer}"][key] = torch.cat(merged[f"layer_{layer}"][key], dim=0)
            for e, rec in merged["routed"].items():
                for key in rec:
                    rec[key] = torch.cat(rec[key], dim=0) if rec[key] else rec[key][0]
            if len(merged["meta"]) != int(rows.shape[0]):
                raise RuntimeError(f"{corpus}/{split}: reassembled {len(merged['meta'])} rows, expected {rows.shape[0]}")
            atomic_torch_save(target, merged)
            receipt["assembled"][f"{corpus}/{split}"] = {
                "path": str(target),
                "windows": len(merged["meta"]),
                "shards": len(shards),
                "sha256": sha_file(target),
                "source": source,
            }
            print(f"assembled {target} from {len(shards)} shards", flush=True)
    receipt["seconds"] = time.time() - receipt["seconds"]
    write_json(out / "assembly-receipt.json", receipt)
    return receipt


def fixture(tree: Path, out: Path, chunk_timeout: float) -> dict:
    mld._tree = tree
    rows, meta, source = corpus_rows("en", "calibration")
    expected = expected_identity("calibration")
    model, load_receipt = mld.load_model(tree, max_gpu_gib=28.5)
    source_weights = mld._load_source_weights(tree)
    full_root = out / "fixture" / "full"
    shard_root = out / "fixture" / "sharded"
    full = capture_chunk(model, rows[:4], meta[:4], "en", "calibration", 0, 4, full_root, source_weights, True, source, expected, chunk_timeout)
    two_a = capture_chunk(model, rows[:4], meta[:4], "en", "calibration", 0, 2, shard_root, source_weights, True, source, expected, chunk_timeout)
    two_b = capture_chunk(model, rows[:4], meta[:4], "en", "calibration", 2, 4, shard_root, source_weights, True, source, expected, chunk_timeout)
    payload_full = torch.load(full_root / "shards" / "en" / "calibration" / "shard-0000" / "payload.pt", map_location="cpu")
    payload_a = torch.load(shard_root / "shards" / "en" / "calibration" / "shard-0000" / "payload.pt", map_location="cpu")
    payload_b = torch.load(shard_root / "shards" / "en" / "calibration" / "shard-0002" / "payload.pt", map_location="cpu")
    checks = {}
    for layer in mld.LAYERS:
        for key in ("x_all", "router_ids", "router_weights"):
            joined = torch.cat([payload_a[f"layer_{layer}"][key], payload_b[f"layer_{layer}"][key]], dim=0)
            checks[f"{layer}/{key}"] = torch.equal(joined, payload_full[f"layer_{layer}"][key])
    for e in set(payload_full["routed"]):
        for key in ("window", "token", "input", "down"):
            joined = torch.cat([payload_a["routed"][e][key], payload_b["routed"][e][key]], dim=0) if payload_a["routed"][e][key].numel() or payload_b["routed"][e][key].numel() else payload_a["routed"][e][key]
            checks[f"{e}/{key}"] = torch.equal(joined, payload_full["routed"][e][key])
    if not all(checks.values()):
        raise RuntimeError(f"fixture reassembly mismatch: {checks}")
    receipt = {
        "schema": "dc26b-gptq-multilayer-fixture/1",
        "status": "PASS",
        "tree": str(tree),
        "rows_windows": 4,
        "shard_windows": [2, 2],
        "checks": checks,
        "full_manifest": full,
        "shard_manifests": [two_a, two_b],
        "load": load_receipt,
        "seconds": None,
    }
    write_json(out / "fixture" / "fixture-receipt.json", receipt)
    return receipt


def configure_calibration(parser: argparse.ArgumentParser, args: argparse.Namespace, corpora: tuple[str, ...], splits: tuple[str, ...]) -> None:
    """Register calibration row files for the corpora that a calibration split will read.

    Held-out-only runs read no calibration rows, so they neither need nor register them.
    """
    if "calibration" not in splits:
        return
    paths = {"en": args.calib_en, "rp": args.calib_rp}
    missing = [f"--calib-{c}" for c in corpora if not paths[c]]
    if missing:
        parser.error(f"the calibration split requires {', '.join(missing)}")
    mld._calib_rows.update({c: Path(paths[c]) for c in corpora})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    fixture_p = sub.add_parser("fixture")
    fixture_p.add_argument("--tree", required=True)
    fixture_p.add_argument("--out", required=True)
    fixture_p.add_argument("--calib-en", required=True, help="EN calibration token rows (.pt)")
    fixture_p.add_argument("--chunk-timeout", type=float, default=300)
    cap = sub.add_parser("capture")
    cap.add_argument("--tree", required=True)
    cap.add_argument("--out", required=True)
    cap.add_argument("--chunk", type=int, default=20)
    cap.add_argument("--chunk-timeout", type=float, default=300)
    cap.add_argument("--split", choices=["calibration", "heldout"], required=True)
    cap.add_argument("--corpora", nargs="+", default=["en", "rp"])
    cap.add_argument("--calib-en", help="EN calibration token rows (.pt); required for --split calibration with the en corpus")
    cap.add_argument("--calib-rp", help="RP calibration token rows (.pt); required for --split calibration with the rp corpus")
    assemble_p = sub.add_parser("assemble")
    assemble_p.add_argument("--out", required=True)
    assemble_p.add_argument("--tree", required=True, help="24-layer text capture tree")
    assemble_p.add_argument("--calib-en", help="EN calibration token rows (.pt); required when assembling the calibration split for en")
    assemble_p.add_argument("--calib-rp", help="RP calibration token rows (.pt); required when assembling the calibration split for rp")
    assemble_p.add_argument("--corpora", nargs="+", default=["en", "rp"])
    assemble_p.add_argument("--splits", nargs="+", default=["calibration", "heldout"], choices=["calibration", "heldout"])
    args = parser.parse_args(argv)
    if args.command == "fixture":
        configure_calibration(parser, argparse.Namespace(calib_en=args.calib_en, calib_rp=None), ("en",), ("calibration",))
        print(json.dumps(fixture(Path(args.tree), Path(args.out), args.chunk_timeout), indent=2))
        return 0
    if args.command == "capture":
        configure_calibration(parser, args, tuple(args.corpora), (args.split,))
        print(json.dumps(capture_sharded(Path(args.tree), Path(args.out), args.chunk, args.chunk_timeout, tuple(args.corpora), args.split), indent=2))
        return 0
    if args.command == "assemble":
        configure_calibration(parser, args, tuple(args.corpora), tuple(args.splits))
        mld._tree = Path(args.tree)
        print(json.dumps(assemble(Path(args.out), tuple(args.corpora), tuple(args.splits)), indent=2))
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
