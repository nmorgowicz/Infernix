"""Run the one pinned native scorer over the three arms and two corpora, sequentially.

The GPU lease wraps this script; every invocation uses the same executable, flag set, corpus
window plan and BF16 NLL reference cache. General and roleplay are separate outputs. It does not
change a preset, engine default or artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
    args = parser.parse_args(argv)
    arms = {"stock": args.stock, "routed": args.routed, "alltoken": args.alltoken}
    corpora = {
        "general": (args.general, args.ref_general),
        "rp": (args.rp, args.ref_rp),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = {"schema": "dc26b-gptq-wholemodel-score-run/1", "exe": str(args.exe), "exe_sha256": sha_file(args.exe), "runs": []}
    for arm, artifact in arms.items():
        if not artifact.exists():
            raise RuntimeError(f"missing artifact {artifact}")
        for corpus, (manifest, reference) in corpora.items():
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
                "--device", str(args.device),
                "--output", str(target),
            ]
            started = time.time()
            print(f"{arm}/{corpus}: {' '.join(command)}", flush=True)
            subprocess.run(command, check=True)
            seconds = time.time() - started
            if not report.exists():
                raise RuntimeError(f"{arm}/{corpus}: no report.json")
            receipt["runs"].append({
                "arm": arm,
                "corpus": corpus,
                "reused": False,
                "seconds": seconds,
                "artifact": str(artifact),
                "artifact_sha256": sha_file(artifact),
                "report_sha256": sha_file(report),
                "kl_positions_bytes": (target / "kl_positions.f32").stat().st_size if (target / "kl_positions.f32").exists() else None,
            })
            print(f"{arm}/{corpus}: {seconds:.1f}s", flush=True)
    args.out.joinpath("score-run-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(receipt["runs"]), "out": str(args.out)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
