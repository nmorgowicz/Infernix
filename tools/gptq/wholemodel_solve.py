"""Per-layer whole-model GPTQ solve for the DC 26B-A4B comparison.

``--format`` selects the registered bank format (default ``q4_g64_fp16``; ``q4_g32_fp16`` and
``q5_g64_fp16`` use the same scale search and stock LLM Compressor block solve with that group
size/code width). The layer manifest records the format, group size and bits.

This is the production path after the parent accepted the same-route remedy. Down inputs for BOTH
routed and all-token Hessians are produced by ``wholemodel_producer`` on the GPU in BF16 eager
GeGLU semantics; the solver only casts those BF16 results to float32 to accumulate Hessians. It
never recomputes a down input on the CPU.

Per layer it writes two atomic expert-bank files (routed fallback and all-token sparse fallback)
plus an immutable manifest of producer/dependency hashes and class counts. Common records are
solved once and shared. No artifact is assembled and nothing is scored here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.convert.gemma4_experts import expert_bank_contract, verify_expert_bank  # noqa: E402
from tools.gptq import expert_quant as eq  # noqa: E402
from tools.gptq.wholemodel_capture import shard_dir  # noqa: E402
from tools.gptq.wholemodel_producer import (  # noqa: E402
    down_all,
    down_routed,
    producer_sha256,
)

LAYERS = tuple(range(30))
EXPERTS = 128
HIDDEN = 2816
INTERMEDIATE = 704
THRESHOLD_GATE_UP = 2 * HIDDEN
THRESHOLD_DOWN = 2 * INTERMEDIATE
CONTEXT = 512
WINDOWS = 320
DEFAULT_FORMAT = "q4_g64_fp16"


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


def atomic_write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return sha_bytes(data)


def source_tensor(tree: Path, layer: int, role: str) -> torch.Tensor:
    index = json.loads((tree / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    key = f"model.layers.{layer}.experts.{role}"
    if key not in index:
        raise RuntimeError(f"tree is missing {key}")
    with safe_open(str(tree / index[key]), framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def load_layer_capture(capture: Path, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ids = [], []
    for start in range(0, WINDOWS, 20):
        payload = torch.load(shard_dir(capture, layer, start) / "payload.pt", map_location="cpu")
        xs.append(payload["x_all"])
        ids.append(payload["router_ids"])
    x_all = torch.cat(xs, dim=0).contiguous()
    router = torch.cat(ids, dim=0).contiguous()
    if tuple(x_all.shape) != (WINDOWS, CONTEXT, HIDDEN) or x_all.dtype != torch.bfloat16:
        raise RuntimeError(f"layer {layer}: capture x_all shape/dtype")
    if tuple(router.shape) != (WINDOWS, CONTEXT, 8) or router.dtype != torch.int32:
        raise RuntimeError(f"layer {layer}: capture router shape/dtype")
    return x_all, router


def class_of(n: int) -> tuple[str, str]:
    if n == 0:
        return "zero", "zero"
    return ("common" if n >= THRESHOLD_GATE_UP else "sparse",
            "common" if n >= THRESHOLD_DOWN else "sparse")


def all_token_gate_up_stats(x_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hessian = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32)
    importance = torch.zeros(HIDDEN, dtype=torch.float32)
    for window in range(WINDOWS):
        x = x_all[window].to(torch.float32)
        hessian += x.t() @ x
        importance += (x * x).sum(dim=0)
    n = WINDOWS * CONTEXT
    return hessian * (2.0 / n), importance / n


def routed_stats(x_all, router, expert: int, gate_up_gpu, device: str):
    hessian_gu = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32)
    hessian_down = torch.zeros(INTERMEDIATE, INTERMEDIATE, dtype=torch.float32)
    imp_gu = torch.zeros(HIDDEN, dtype=torch.float32)
    imp_down = torch.zeros(INTERMEDIATE, dtype=torch.float32)
    rows = 0
    for window in range(WINDOWS):
        ids = router[window].to(device, torch.int64)
        x = x_all[window].to(device, torch.bfloat16)
        tokens = torch.where(torch.nn.functional.one_hot(ids, num_classes=EXPERTS).permute(2, 1, 0)[expert])[1]
        if tokens.numel() == 0:
            continue
        x_rows = x[tokens]
        x_cpu = x_rows.to("cpu", torch.float32)
        hessian_gu += x_cpu.t() @ x_cpu
        imp_gu += (x_cpu * x_cpu).sum(dim=0)
        down, produced_tokens = down_routed(x, gate_up_gpu, ids, expert)
        if not torch.equal(tokens.to(torch.int64).cpu(), produced_tokens.to(torch.int64).cpu()):
            raise RuntimeError(f"producer row order changed for expert {expert}")
        down_cpu = down.to("cpu", torch.float32)
        hessian_down += down_cpu.t() @ down_cpu
        imp_down += (down_cpu * down_cpu).sum(dim=0)
        rows += int(down_cpu.shape[0])
    if rows == 0:
        raise RuntimeError(f"expert {expert}: routed rows are zero")
    return hessian_gu * (2.0 / rows), hessian_down * (2.0 / rows), imp_gu / rows, imp_down / rows, rows


def all_token_down_stats(x_all, gate_up_gpu, device: str):
    hessian = torch.zeros(INTERMEDIATE, INTERMEDIATE, dtype=torch.float32)
    importance = torch.zeros(INTERMEDIATE, dtype=torch.float32)
    rows = 0
    for window in range(WINDOWS):
        x = x_all[window].to(device, torch.bfloat16)
        down = down_all(x, gate_up_gpu)
        down_cpu = down.to("cpu", torch.float32)
        hessian += down_cpu.t() @ down_cpu
        importance += (down_cpu * down_cpu).sum(dim=0)
        rows += int(down_cpu.shape[0])
    if rows != WINDOWS * CONTEXT:
        raise RuntimeError(f"all-token rows {rows}")
    return hessian * (2.0 / rows), importance / rows


def gptq_or_fallback(weight, weighted, hessian, n: int, fallbacks: list, label: str,
                     *, allow_coarse: bool = False):
    if not eq.hessian_cholesky_ok(hessian):
        fallbacks.append({"matrix": label, "n": n, "reason": "cholesky_failed"})
        return eq.fallback_to_weighted(weighted, "cholesky_failed", n)
    try:
        return eq.gptq(weight, weighted.scales, hessian, format=weighted.format,
                       allow_coarse=allow_coarse)
    except Exception as error:
        raise RuntimeError(f"{label}: GPTQ solve failed after a passing Cholesky check: {error}") from error


def pack_record(contract, gate_q, up_q, down_q) -> bytes:
    gate, _, _ = eq.pack_matrix(
        INTERMEDIATE, HIDDEN, gate_q.codes, gate_q.scales, format=contract.format,
        allow_coarse=True,
    )
    up, _, _ = eq.pack_matrix(
        INTERMEDIATE, HIDDEN, up_q.codes, up_q.scales, format=contract.format,
        allow_coarse=True,
    )
    down, _, _ = eq.pack_matrix(
        HIDDEN, INTERMEDIATE, down_q.codes, down_q.scales, format=contract.down_format
    )
    record = bytearray(contract.record_bytes)
    record[contract.gate_offset : contract.gate_offset + len(gate)] = gate
    record[contract.up_offset : contract.up_offset + len(up)] = up
    record[contract.down_offset : contract.down_offset + len(down)] = down
    return bytes(record)


def word_hash(q) -> str:
    """Digest of the exact logical codes/scales the solver produced for one matrix."""
    digest = hashlib.sha256()
    digest.update(q.codes.detach().to(torch.int8).cpu().contiguous().numpy().tobytes())
    digest.update(q.scales.detach().to(torch.float16).cpu().contiguous().numpy().tobytes())
    digest.update(str(tuple(q.codes.shape)).encode())
    return digest.hexdigest()


def solve_layer(
    layer: int,
    tree: Path,
    capture: Path,
    out: Path,
    results: Path,
    expected_counts: list[int],
    proof_sha: str,
    producer: str,
    driver_sha: str,
    expert_quant_sha: str,
    gemma4_experts_sha: str,
    threads: int,
    gpu_cap_gib: float,
    format: str = DEFAULT_FORMAT,
    down_format: str | None = None,
) -> dict:
    torch.set_num_threads(threads)
    device = "cuda"
    started = time.time()
    contract = expert_bank_contract(
        format, (EXPERTS, HIDDEN, INTERMEDIATE), down_format
    )

    def rtn(weight):
        return eq.quantize_rtn_abs(weight, format=contract.format, allow_coarse=True)

    def weighted(weight, importance):
        return eq.weighted_rtn(
            weight, importance, format=contract.format, allow_coarse=True
        )

    def rtn_down(weight):
        return eq.quantize_rtn_abs(weight, format=contract.down_format)

    def weighted_down(weight, importance):
        return eq.weighted_rtn(weight, importance, format=contract.down_format)

    x_all, router = load_layer_capture(capture, layer)
    counts = torch.bincount(router.flatten().to(torch.int64), minlength=EXPERTS).tolist()
    if counts != expected_counts:
        raise RuntimeError(f"layer {layer}: capture counts differ from class-counts receipt")
    gate_up = source_tensor(tree, layer, "gate_up_proj")
    down = source_tensor(tree, layer, "down_proj")
    if tuple(gate_up.shape) != (EXPERTS, 2 * INTERMEDIATE, HIDDEN) or tuple(down.shape) != (EXPERTS, HIDDEN, INTERMEDIATE):
        raise RuntimeError(f"layer {layer}: source shape")
    gu_all = None
    if any(n < THRESHOLD_GATE_UP for n in counts):
        gu_all = all_token_gate_up_stats(x_all)
    bank_r = bytearray(contract.layer_bytes)
    bank_a = bytearray(contract.layer_bytes)
    solves = {"gptq_gate_up": 0, "gptq_down": 0, "weighted_searches": 0, "shared_records": 0, "arm_records": 0}
    fallbacks: list[dict] = []
    word_hashes = {"routed": {}, "alltoken": {}}
    class_counts = {"gate_up": {"common": 0, "sparse": 0, "zero": 0}, "down": {"common": 0, "sparse": 0, "zero": 0}}
    for expert in range(EXPERTS):
        n = counts[expert]
        gu_class, down_class = class_of(n)
        class_counts["gate_up"][gu_class] += 1
        class_counts["down"][down_class] += 1
        gate_up_e = gate_up[expert]
        gate = gate_up_e[:INTERMEDIATE].to(torch.float32)
        up = gate_up_e[INTERMEDIATE:].to(torch.float32)
        down_e = down[expert].to(torch.float32)
        gate_up_gpu = gate_up_e.to(device, torch.bfloat16)
        if n == 0:
            rtn_gate = rtn(gate)
            rtn_up = rtn(up)
            rtn_down = rtn_down(down_e)
            gate_r = up_r = down_r = None
            gate_r, up_r, down_r = rtn_gate, rtn_up, rtn_down
            down_h_all, down_imp_all = all_token_down_stats(x_all, gate_up_gpu, device)
            gate_a, up_a = weighted(gate, gu_all[1]), weighted(up, gu_all[1])
            down_a = weighted_down(down_e, down_imp_all)
            solves["weighted_searches"] += 3
            gate_a = gptq_or_fallback(gate, gate_a, gu_all[0], WINDOWS * CONTEXT, fallbacks, f"L{layer}E{expert}/gate/all", allow_coarse=True)
            up_a = gptq_or_fallback(up, up_a, gu_all[0], WINDOWS * CONTEXT, fallbacks, f"L{layer}E{expert}/up/all", allow_coarse=True)
            down_a = gptq_or_fallback(down_e, down_a, down_h_all, WINDOWS * CONTEXT, fallbacks, f"L{layer}E{expert}/down/all")
            solves["gptq_gate_up"] += 2
            solves["gptq_down"] += 1
        else:
            h_gu, h_down, imp_gu, imp_down, rows = routed_stats(x_all, router, expert, gate_up_gpu, device)
            if rows != n:
                raise RuntimeError(f"layer {layer} expert {expert}: rows {rows} != counts {n}")
            wg = weighted(gate, imp_gu)
            wu = weighted(up, imp_gu)
            wd = weighted_down(down_e, imp_down)
            solves["weighted_searches"] += 3
            if n >= THRESHOLD_GATE_UP:
                gate_r = gptq_or_fallback(gate, wg, h_gu, n, fallbacks, f"L{layer}E{expert}/gate", allow_coarse=True)
                up_r = gptq_or_fallback(up, wu, h_gu, n, fallbacks, f"L{layer}E{expert}/up", allow_coarse=True)
                solves["gptq_gate_up"] += 2
            else:
                gate_r, up_r = wg, wu
            if n >= THRESHOLD_DOWN:
                down_r = gptq_or_fallback(down_e, wd, h_down, n, fallbacks, f"L{layer}E{expert}/down")
                solves["gptq_down"] += 1
            else:
                down_r = wd
            if n < THRESHOLD_GATE_UP:
                gate_a = gptq_or_fallback(gate, weighted(gate, gu_all[1]), gu_all[0], WINDOWS * CONTEXT, fallbacks, f"L{layer}E{expert}/gate/all", allow_coarse=True)
                up_a = gptq_or_fallback(up, weighted(up, gu_all[1]), gu_all[0], WINDOWS * CONTEXT, fallbacks, f"L{layer}E{expert}/up/all", allow_coarse=True)
                solves["gptq_gate_up"] += 2
                solves["weighted_searches"] += 2
            else:
                gate_a, up_a = gate_r, up_r
                solves["shared_records"] += 2
            if n < THRESHOLD_DOWN:
                h_all, imp_all = all_token_down_stats(x_all, gate_up_gpu, device)
                down_a = gptq_or_fallback(down_e, weighted_down(down_e, imp_all), h_all, WINDOWS * CONTEXT, fallbacks, f"L{layer}E{expert}/down/all")
                solves["gptq_down"] += 1
                solves["weighted_searches"] += 1
            else:
                down_a = down_r
                solves["shared_records"] += 1
        record_r = pack_record(contract, gate_r, up_r, down_r)
        record_a = pack_record(contract, gate_a, up_a, down_a)
        word_hashes["routed"][str(expert)] = {
            "gate": word_hash(gate_r), "up": word_hash(up_r), "down": word_hash(down_r)
        }
        word_hashes["alltoken"][str(expert)] = {
            "gate": word_hash(gate_a), "up": word_hash(up_a), "down": word_hash(down_a)
        }
        offset = contract.record_offset(expert)
        bank_r[offset : offset + contract.record_bytes] = record_r
        bank_a[offset : offset + contract.record_bytes] = record_a
        if record_r == record_a:
            solves["shared_records"] += 1
        else:
            solves["arm_records"] += 1
        if (expert + 1) % 16 == 0:
            print(f"layer {layer}: expert {expert + 1}/128", flush=True)
    verify_expert_bank(bytes(bank_r), contract)
    verify_expert_bank(bytes(bank_a), contract)
    routed_dir = out / "routed"
    alltoken_dir = out / "alltoken"
    routed_path = routed_dir / f"layer-{layer:02d}.bin"
    alltoken_path = alltoken_dir / f"layer-{layer:02d}.bin"
    routed_sha = atomic_write(routed_path, bytes(bank_r))
    alltoken_sha = atomic_write(alltoken_path, bytes(bank_a))
    shards = []
    for start in range(0, WINDOWS, 20):
        directory = shard_dir(capture, layer, start)
        shards.append({"start": start, "payload_sha256": read_json(directory / "manifest.json")["payload_sha256"]})
    manifest = {
        "schema": "dc26b-gptq-wholemodel-layer/1",
        "layer": layer,
        "format": contract.format,
        "group_size": contract.group_size,
        "bits": contract.bits,
        "down_format": contract.down_format,
        "down_group_size": contract.down_group_size,
        "down_bits": contract.down_bits,
        "producer_sha256": producer,
        "proof_sha256": proof_sha,
        "driver_sha256": driver_sha,
        "expert_quant_sha256": expert_quant_sha,
        "gemma4_experts_sha256": gemma4_experts_sha,
        "tree_config_sha256": sha_file(tree / "config.json"),
        "tree_index_sha256": sha_file(tree / "model.safetensors.index.json"),
        "capture_shards": shards,
        "counts": counts,
        "class_counts": class_counts,
        "banks": {
            "routed": {"path": str(routed_path), "sha256": routed_sha, "bytes": len(bank_r)},
            "alltoken": {"path": str(alltoken_path), "sha256": alltoken_sha, "bytes": len(bank_a)},
        },
        "solves": solves,
        "fallbacks": fallbacks,
        "words": word_hashes,
        "seconds": time.time() - started,
        "complete": True,
    }
    manifest_path = out / f"layer-{layer:02d}.json"
    write_json(manifest_path, manifest)
    return manifest


def validate_layer(
    out: Path,
    layer: int,
    producer: str,
    proof_sha: str,
    driver_sha: str,
    expert_quant_sha: str,
    gemma4_experts_sha: str,
    format: str = DEFAULT_FORMAT,
    down_format: str | None = None,
) -> dict | None:
    manifest_path = out / f"layer-{layer:02d}.json"
    if not manifest_path.exists():
        return None
    manifest = read_json(manifest_path)
    if manifest.get("complete") is not True:
        return None
    expected_down = format if down_format is None else down_format
    if (manifest.get("format", DEFAULT_FORMAT) != format or
            manifest.get("down_format", manifest.get("format", DEFAULT_FORMAT)) != expected_down):
        return None
    for key, value in (("producer_sha256", producer), ("proof_sha256", proof_sha), ("driver_sha256", driver_sha), ("expert_quant_sha256", expert_quant_sha), ("gemma4_experts_sha256", gemma4_experts_sha)):
        if manifest.get(key) != value:
            return None
    for arm in ("routed", "alltoken"):
        entry = manifest["banks"][arm]
        path = Path(entry["path"])
        if not path.exists() or path.stat().st_size != entry["bytes"] or sha_file(path) != entry["sha256"]:
            return None
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--layers", default="0-29", help="inclusive layer range, e.g. 0-29")
    parser.add_argument("--gpu-cap-gib", type=float, default=28.5)
    parser.add_argument(
        "--format",
        choices=eq.ALL_BANK_FORMAT_NAMES,
        default=DEFAULT_FORMAT,
        help="expert-bank gate/up format (bits and group size encoded in the name; default q4_g64_fp16)",
    )
    parser.add_argument(
        "--down-format",
        choices=eq.BANK_FORMAT_NAMES,
        default=None,
        help="expert-bank down format (default: --format); coarse groups are refused for down",
    )
    args = parser.parse_args(argv)

    proof = read_json(args.proof)
    if proof.get("producer") != producer_sha256():
        raise RuntimeError("producer-proof producer hash does not match the production module")
    if proof["routed"]["literal_gate_1e-3_ok"] is not True or proof["all_token_off_distribution"]["literal_gate_1e-3_ok"] is not True or proof.get("all_finite") is not True:
        raise RuntimeError("producer proof did not meet the literal gate")
    classes = read_json(args.classes)
    expected = {int(item["layer"]): item["counts"] for item in classes["layers"]}
    start_layer, end_layer = (int(value) for value in args.layers.split("-"))
    producer = producer_sha256()
    driver_sha = sha_file(Path(__file__).resolve())
    expert_quant_sha = sha_file(ROOT / "tools/gptq/expert_quant.py")
    gemma4_experts_sha = sha_file(ROOT / "tools/convert/gemma4_experts.py")
    proof_sha = sha_file(args.proof)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    first = None
    for layer in range(start_layer, end_layer + 1):
        existing = validate_layer(
            args.out, layer, producer, proof_sha, driver_sha, expert_quant_sha,
            gemma4_experts_sha, args.format, args.down_format,
        )
        if existing is not None:
            results.append({"layer": layer, "reused": True, "seconds": existing.get("seconds"), "banks": existing["banks"]})
            print(f"layer {layer}: reused", flush=True)
            continue
        manifest = solve_layer(
            layer, args.tree, args.capture, args.out, args.results, expected[layer], proof_sha,
            producer, driver_sha, expert_quant_sha, gemma4_experts_sha, args.threads, args.gpu_cap_gib,
            args.format, args.down_format,
        )
        results.append({"layer": layer, "reused": False, "seconds": manifest["seconds"], "banks": manifest["banks"]})
        print(f"layer {layer}: {manifest['seconds']:.1f}s", flush=True)
        if first is None:
            first = manifest
            disk = __import__("shutil").disk_usage("D:/")
            receipt = {
                "schema": "dc26b-gptq-wholemodel-first-layer/1",
                "layer": layer,
                "format": manifest["format"],
                "seconds": manifest["seconds"],
                "banks": manifest["banks"],
                "class_counts": manifest["class_counts"],
                "solves": manifest["solves"],
                "disk_free_bytes": int(disk.free),
                "projected_total_seconds": manifest["seconds"] * 30,
                "projected_total_bank_bytes": 2 * manifest["banks"]["routed"]["bytes"] * 30,
            }
            write_json(args.results / "solve-first-layer.json", receipt)
            print(json.dumps(receipt, indent=2), flush=True)
    summary = {
        "schema": "dc26b-gptq-wholemodel-solve/1",
        "format": args.format,
        "down_format": args.down_format,
        "layers": results,
        "producer_sha256": producer,
        "proof_sha256": proof_sha,
        "driver_sha256": driver_sha,
        "expert_quant_sha256": expert_quant_sha,
        "gemma4_experts_sha256": gemma4_experts_sha,
        "first_layer": first,
        "complete": len(results) == (end_layer - start_layer + 1),
    }
    write_json(args.results / "solve-summary.json", summary)
    print(json.dumps({"layers": len(results), "complete": summary["complete"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
