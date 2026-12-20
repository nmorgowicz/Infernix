"""Assert that candidate artifacts differ from the stock artifact only in the 30 expert banks.

``tools.artifact.inspect.compare_artifacts`` compares bindings, Uses and resources by name and
bytes. This wrapper requires every binding outside ``text/layers/<L>/experts`` to be identical,
and every library/resource/Uses set to match. Provenance metadata is reported but not treated as a
tensor-identity difference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.artifact.inspect import compare_artifacts  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402

BANK_BINDINGS = {f"text/layers/{layer}/experts" for layer in range(30)}


def compare(first: Path, second: Path, label: str) -> dict:
    with Artifact(first) as a, Artifact(second) as b:
        result = compare_artifacts(a, b)
        total = len(a.directory.bindings)
    differing = set(result["differing_bindings"])
    non_bank = sorted(differing - BANK_BINDINGS)
    missing_banks = sorted(BANK_BINDINGS - differing)
    ok = (
        result["components_equal"]
        and not result["only_in_first"]
        and not result["only_in_second"]
        and not result["differing_uses"]
        and not result["differing_resources"]
        and not non_bank
        and not missing_banks
    )
    return {
        "label": label,
        "first": str(first),
        "second": str(second),
        "ok": ok,
        "components_equal": result["components_equal"],
        "metadata_equal": result["metadata_equal"],
        "bindings_total": total,
        "differing_bindings": sorted(differing),
        "non_bank_differences": non_bank,
        "missing_bank_differences": missing_banks,
        "only_in_first": result["only_in_first"],
        "only_in_second": result["only_in_second"],
        "differing_uses": result["differing_uses"],
        "differing_resources": result["differing_resources"],
        "resources_only_in_one": result["resources_only_in_one"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--routed", type=Path, required=True)
    parser.add_argument("--alltoken", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = {
        "schema": "dc26b-gptq-wholemodel-artifact-identity/1",
        "comparisons": [
            compare(args.stock, args.routed, "routed-vs-stock"),
            compare(args.stock, args.alltoken, "alltoken-vs-stock"),
            compare(args.routed, args.alltoken, "alltoken-vs-routed"),
        ],
    }
    receipt["all_ok"] = all(item["ok"] for item in receipt["comparisons"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_ok": receipt["all_ok"], "comparisons": [{"label": item["label"], "ok": item["ok"], "non_bank": item["non_bank_differences"]} for item in receipt["comparisons"]]}, indent=2), flush=True)
    return 0 if receipt["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
