"""Validate the per-layer banks before assembly or native scoring.

For every layer and every arm this checks:
* the whole bank structurally (``verify_expert_bank``);
* every record's exact logical codes/scales against the solver's word hashes, decoded through the
  registered row-split codec (fast, all records);
* an independent NumPy oracle on the frozen proof mask (all differing records, sentinel layers and
  a deterministic 1/16 common sample);
* common-record byte equality and the sparse/zero difference mask, including the K-specific split;
* the class counts against ``class-counts.json``.

It does not solve, assemble or score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.artifact.codecs.row_split import decode_row_split_codes  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402
from tools.convert.gemma4_experts import expert_bank_contract, verify_expert_bank  # noqa: E402
from tools.gptq import expert_quant as eq  # noqa: E402

LAYERS = tuple(range(30))
HIDDEN = 2816
INTERMEDIATE = 704
THRESHOLD_GATE_UP = 2 * HIDDEN
THRESHOLD_DOWN = 2 * INTERMEDIATE
FORMAT = "q4_g64_fp16"
SENTINELS = (0, 14, 29)


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(codes: torch.Tensor, scales: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(codes.detach().to(torch.int8).cpu().contiguous().numpy().tobytes())
    h.update(scales.detach().to(torch.float16).cpu().contiguous().numpy().tobytes())
    h.update(str(tuple(codes.shape)).encode())
    return h.hexdigest()


def record_payloads(record: bytes, contract) -> dict:
    return {
        "gate": record[contract.gate_offset : contract.gate_offset + contract.gate.payload_bytes],
        "up": record[contract.up_offset : contract.up_offset + contract.gate.payload_bytes],
        "down": record[contract.down_offset : contract.down_offset + contract.down.payload_bytes],
    }


def classify(n: int) -> tuple[str, str]:
    if n == 0:
        return "zero", "zero"
    return ("common" if n >= THRESHOLD_GATE_UP else "sparse",
            "common" if n >= THRESHOLD_DOWN else "sparse")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=Path, required=True, help="solver output root")
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True, help="shipped q4_g64 artifact for zero-record equality")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layer-range", default="0-29", help="inclusive layer range, e.g. 0-0")
    args = parser.parse_args(argv)
    start_layer, end_layer = (int(value) for value in args.layer_range.split("-"))
    classes = json.loads(args.classes.read_text(encoding="utf-8"))
    counts_by_layer = {int(item["layer"]): item["counts"] for item in classes["layers"]}
    contract = expert_bank_contract(FORMAT, (128, HIDDEN, INTERMEDIATE))
    receipt = {
        "schema": "dc26b-gptq-wholemodel-bank-validation/1",
        "contract": {"layout": contract.layout, "format": contract.format, "record_bytes": contract.record_bytes, "record_stride": contract.record_stride, "layer_bytes": contract.layer_bytes},
        "layers": [],
        "total_records": 0,
        "fast_code_scale_mismatches": 0,
        "oracle_records": 0,
        "common_differences": 0,
        "unexpected_differences": 0,
        "zero_stock_mismatches": 0,
        "all_pass": True,
    }
    for layer in range(start_layer, end_layer + 1):
        counts = counts_by_layer[layer]
        manifest_path = args.layers / f"layer-{layer:02d}.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("counts") != counts:
            raise RuntimeError(f"layer {layer}: manifest counts != class-counts")
        banks = {}
        for arm in ("routed", "alltoken"):
            path = Path(manifest["banks"][arm]["path"])
            if sha_file(path) != manifest["banks"][arm]["sha256"]:
                raise RuntimeError(f"layer {layer} {arm}: bank SHA")
            data = path.read_bytes()
            verify_expert_bank(data, contract)
            banks[arm] = data
        with Artifact(args.stock) as stock:
            stock_bank = stock.read_object(stock.directory.bindings[f"text/layers/{layer}/experts"]["object"])
        layer_receipt = {
            "layer": layer,
            "matrix_arm_checks": 0,
            "fast_mismatches": 0,
            "oracle": 0,
            "common_differences": 0,
            "unexpected_differences": 0,
            "expert_records_total": 128,
            "expert_records_shared": 0,
            "expert_records_differing": 0,
            "matrix_projections_total": 384,
            "matrix_shared": 0,
            "matrix_differing": 0,
            "zero_experts": 0,
            "zero_stock_matrix_assignments": 0,
            "zero_stock_mismatches": 0,
            "equal_by_coincidence": 0,
            "gptq_fallbacks": len(manifest.get("fallbacks", [])),
            "solver_failures": 0,
            "gate_up_sparse_down_common": 0,
            "all_token_off_distribution_gate_up": 2 * sum(1 for n in counts if n < THRESHOLD_GATE_UP),
            "all_token_off_distribution_down": sum(1 for n in counts if n < THRESHOLD_DOWN),
        }
        for expert in range(128):
            n = counts[expert]
            gu_class, down_class = classify(n)
            if gu_class == "sparse" and down_class == "common":
                layer_receipt["gate_up_sparse_down_common"] += 1
            if n == 0:
                layer_receipt["zero_experts"] += 1
                layer_receipt["zero_stock_matrix_assignments"] += 3
            offset = contract.record_offset(expert)
            record_r = banks["routed"][offset : offset + contract.record_bytes]
            record_a = banks["alltoken"][offset : offset + contract.record_bytes]
            if n == 0 and record_r != stock_bank[offset : offset + contract.record_bytes]:
                layer_receipt["zero_stock_mismatches"] += 1
                receipt["zero_stock_mismatches"] += 1
                receipt["all_pass"] = False
            expected_diff = n < THRESHOLD_GATE_UP
            differs = record_r != record_a
            if not expected_diff and differs:
                layer_receipt["common_differences"] += 1
                receipt["common_differences"] += 1
                receipt["all_pass"] = False
            if expected_diff and not differs:
                layer_receipt["equal_by_coincidence"] += 1
            if differs:
                layer_receipt["expert_records_differing"] += 1
            else:
                layer_receipt["expert_records_shared"] += 1
            payloads_r = record_payloads(record_r, contract)
            payloads_a = record_payloads(record_a, contract)
            for matrix in ("gate", "up", "down"):
                if payloads_r[matrix] == payloads_a[matrix]:
                    layer_receipt["matrix_shared"] += 1
                else:
                    layer_receipt["matrix_differing"] += 1
            oracle_this = differs or layer in SENTINELS
            if not oracle_this:
                key = hashlib.sha256(f"{layer}/{expert}".encode()).digest()
                oracle_this = (key[0] % 16) == 0
            for arm, payloads in (("routed", payloads_r), ("alltoken", payloads_a)):
                for matrix, payload, rows, k in (
                    ("gate", payloads["gate"], INTERMEDIATE, HIDDEN),
                    ("up", payloads["up"], INTERMEDIATE, HIDDEN),
                    ("down", payloads["down"], HIDDEN, INTERMEDIATE),
                ):
                    expected = manifest["words"][arm][str(expert)][matrix]
                    fast_scales, fast_codes = decode_row_split_codes(payload, FORMAT, (rows, k))
                    logical_groups = k // 64
                    fast_codes = fast_codes[:, :logical_groups]
                    fast_scales = fast_scales[:, :logical_groups]
                    if digest(fast_codes, fast_scales) != expected:
                        layer_receipt["fast_mismatches"] += 1
                        receipt["fast_code_scale_mismatches"] += 1
                        receipt["all_pass"] = False
                    if oracle_this:
                        oc, os_, _ = eq.independent_row_split_oracle(payload, rows, k)
                        if digest(oc, os_) != expected:
                            layer_receipt["fast_mismatches"] += 1
                            receipt["fast_code_scale_mismatches"] += 1
                            receipt["all_pass"] = False
                        layer_receipt["oracle"] += 1
                        receipt["oracle_records"] += 1
                    layer_receipt["matrix_arm_checks"] += 1
                    receipt["total_records"] += 1
        receipt["layers"].append(layer_receipt)
        print(json.dumps(layer_receipt, indent=2), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_pass": receipt["all_pass"], "total_records": receipt["total_records"], "oracle_records": receipt["oracle_records"], "common_differences": receipt["common_differences"]}, indent=2), flush=True)
    return 0 if receipt["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
