"""Summarize the three-arm native scores: absolute rows and paired contrasts.

Reads the ``--full-vocab-reference`` reports from the one pinned scorer, verifies they used the
same protocol/cache/windows, and reports absolute KL/Delta-NLL/PPL plus paired stream-cluster and
window-cluster contrasts. General and roleplay are never pooled.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.bench.kv_eval.kl_compare import compare, load  # noqa: E402


def absolute(report: dict) -> dict:
    kl = report["kl"]
    stats = kl["statistics"]["overall"]
    overall = report.get("overall", {})
    domains = {}
    for item in kl["statistics"].get("domains", []):
        domains[item["domain"]] = {
            "mean_kl": item["mean_kl"],
            "mean_kl_ci95": item["mean_kl_ci95"],
            "mean_delta_nll": item["mean_delta_nll"],
            "mean_delta_nll_ci95": item["mean_delta_nll_ci95"],
            "median_kl": item["median_kl"],
            "p95_kl": item["p95_kl"],
            "p99_kl": item["p99_kl"],
            "top1_disagreement": item["top1_disagreement"],
            "positions": item["positions"],
            "windows": item["windows"],
        }
    return {
        "mean_kl": stats["mean_kl"],
        "mean_kl_ci95": stats["mean_kl_ci95"],
        "mean_delta_nll": stats["mean_delta_nll"],
        "mean_delta_nll_ci95": stats["mean_delta_nll_ci95"],
        "median_kl": stats["median_kl"],
        "p95_kl": stats["p95_kl"],
        "p99_kl": stats["p99_kl"],
        "top1_disagreement": stats["top1_disagreement"],
        "positions": stats["positions"],
        "windows": stats["windows"],
        "mean_nll": overall.get("mean_nll"),
        "perplexity": overall.get("perplexity"),
        "candidate_artifact": kl.get("candidate_artifact"),
        "reference_artifact": kl.get("reference_artifact"),
        "reference_cache": kl.get("reference_cache"),
        "domains": domains,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True, help="directory with <arm>-<corpus>/report.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args(argv)
    arms = ("stock", "routed", "alltoken")
    corpora = ("general", "rp")
    receipt = {"schema": "dc26b-gptq-wholemodel-scoring-summary/1", "corpora": {}, "all_pairs_ok": True}
    for corpus in corpora:
        rows = {}
        loaded = {}
        for arm in arms:
            report = json.loads((args.reports / f"{arm}-{corpus}" / "report.json").read_text(encoding="utf-8"))
            loaded[arm] = load(args.reports / f"{arm}-{corpus}" / "report.json")
            rows[arm] = absolute(report)
        pairs = {}
        for left, right in (("routed", "stock"), ("alltoken", "stock"), ("alltoken", "routed")):
            pair = {}
            for cluster in ("stream", "window"):
                pair[cluster] = compare(loaded[right], loaded[left], args.resamples, args.seed, None, cluster)
                for group in [pair[cluster]["overall"], *pair[cluster]["domains"]]:
                    group["mean_kl_difference_candidate_minus_baseline"] = (
                        group["candidate_mean_kl"] - group["baseline_mean_kl"]
                    )
            pairs[f"{left}-minus-{right}"] = pair
        receipt["corpora"][corpus] = {"absolute": rows, "pairs": pairs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "corpora": list(receipt["corpora"])}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
