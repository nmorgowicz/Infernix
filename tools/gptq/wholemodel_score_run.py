"""Run the one pinned native scorer over the three arms and two corpora, sequentially.

The GPU lease wraps this script; every invocation uses the same executable, flag set, corpus
window plan and BF16 NLL reference cache. General and roleplay are separate outputs. It does not
change a preset, engine default or artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--routed", type=Path, required=True)
    parser.add_argument("--alltoken", type=Path, required=True)
    parser.add_argument("--general", type=Path, required=True)
    parser.add_argument("--rp", type=Path, required=True)
    parser.add_argument("--ref-general", type=Path, required=True)
    parser.add_argument("--ref-rp", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--floor-out-gib", type=float, default=100.0, help="minimum free GiB on the --out volume")
    parser.add_argument("--floor-work-gib", type=float, default=10.0, help="minimum free GiB on the volume holding the artifacts")
    args = parser.parse_args(argv)
    arms = {"stock": args.stock, "routed": args.routed, "alltoken": args.alltoken}
    corpora = {
        "general": (args.general, args.ref_general),
        "rp": (args.rp, args.ref_rp),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    receipt_path = args.out / "score-run-receipt.json"
    receipt = {"schema": "dc26b-gptq-wholemodel-score-run/1", "exe": str(args.exe), "exe_sha256": sha_file(args.exe), "out": str(args.out), "cross_drive_paths": [], "spill": "none", "floors": [], "runs": [], "failures": []}

    def write_receipt():
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    def check_floors(label):
        out_disk = shutil.disk_usage(args.out)
        work_disk = shutil.disk_usage(args.stock.parent)
        entry = {
            "at": label,
            "out_path_checked": str(args.out),
            "work_path_checked": str(args.stock.parent),
            "out_free_bytes": int(out_disk.free),
            "work_free_bytes": int(work_disk.free),
            "out_ok": out_disk.free >= args.floor_out_gib * 2**30,
            "work_ok": work_disk.free >= args.floor_work_gib * 2**30,
        }
        receipt["floors"].append(entry)
        if not (entry["out_ok"] and entry["work_ok"]):
            write_receipt()
            raise RuntimeError(f"disk floor at {label}: {entry}")
    for arm, artifact in arms.items():
        if not artifact.exists():
            raise RuntimeError(f"missing artifact {artifact}")
        for corpus, (manifest, reference) in corpora.items():
            check_floors(f"before-{arm}-{corpus}")
            target = args.out / f"{arm}-{corpus}"
            report = target / "report.json"
            if report.exists():
                receipt["runs"].append({"arm": arm, "corpus": corpus, "reused": True, "report_sha256": sha_file(report)})
                print(f"{arm}/{corpus}: reused", flush=True)
                continue
            target.mkdir(parents=True, exist_ok=True)
            command = [
                str(args.exe), str(artifact),
                "--corpus", str(manifest),
                "--context", "512", "--stride", "256",
                "--kv-dtype", "bf16", "--gemma4-qk", "bf16", "--gemma4-sliding-kv", "bf16",
                "--logits-dtype", "bf16", "--prefill-chunk", "128",
                "--full-vocab-reference", str(reference),
                "--full-vocab-prefix-ids", "2,105,2364,107,34230,506,2354,236761,106,107,105,4368,107,100,45518,107,101",
                "--device", str(args.device),
                "--output", str(target),
            ]
            started = time.time()
            print(f"{arm}/{corpus}: {' '.join(command)}", flush=True)
            try:
                subprocess.run(command, check=True)
            except Exception as error:
                receipt["failures"].append({"arm": arm, "corpus": corpus, "command": command, "error": str(error)})
                write_receipt()
                raise
            seconds = time.time() - started
            if not report.exists():
                receipt["failures"].append({"arm": arm, "corpus": corpus, "error": "no report.json"})
                write_receipt()
                raise RuntimeError(f"{arm}/{corpus}: no report.json")
            report_data = json.loads(report.read_text(encoding="utf-8"))
            positions = int(report_data["kl"]["statistics"]["overall"]["positions"])
            positions_path = target / "kl_positions.f32"
            actual_bytes = positions_path.stat().st_size if positions_path.exists() else None
            expected_bytes = positions * 16
            if actual_bytes != expected_bytes:
                receipt["failures"].append({"arm": arm, "corpus": corpus, "error": f"kl_positions bytes {actual_bytes} != {expected_bytes} for {positions} positions"})
                write_receipt()
                raise RuntimeError(f"{arm}/{corpus}: per-position output size mismatch")
            per_position = report_data["kl"].get("per_position_file", {}).get("record")
            receipt["runs"].append({
                "arm": arm,
                "corpus": corpus,
                "reused": False,
                "seconds": seconds,
                "artifact": str(artifact),
                "artifact_sha256": sha_file(artifact),
                "report_sha256": sha_file(report),
                "kl_positions_bytes": actual_bytes,
                "kl_positions_expected_bytes": expected_bytes,
                "positions": positions,
                "per_position_record": per_position,
            })
            write_receipt()
            print(f"{arm}/{corpus}: {seconds:.1f}s, positions {actual_bytes} B", flush=True)
    write_receipt()
    print(json.dumps({"runs": len(receipt["runs"]), "out": str(args.out)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
