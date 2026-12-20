"""Compares two logit sets of the same answer positions (design §6.5): top-1 agreement, mean/max KL(a || b) and the largest
absolute logit difference. Inputs are engine dumps (`<tag>.logits.bin`, float32 [positions, vocab], vocab from the meta
file) or HF dumps (`.npy`).

Usage: gemma4_vision_logit_compare.py A B [--meta META.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(path: Path, meta: dict | None) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.float64)
    assert meta is not None, "a .bin dump needs --meta"
    return np.fromfile(path, dtype=np.float32).reshape(meta["positions"], meta["vocab"]).astype(np.float64)


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--meta", type=Path)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    meta = json.loads(args.meta.read_text()) if args.meta else None
    a, b = load(args.a, meta), load(args.b, meta)
    assert a.shape == b.shape, (a.shape, b.shape)
    la, lb = log_softmax(a), log_softmax(b)
    kl = (np.exp(la) * (la - lb)).sum(axis=-1)
    agree = float((a.argmax(-1) == b.argmax(-1)).mean())
    print(f"{args.label} positions={a.shape[0]} top1_agree={agree:.4f} kl_mean={kl.mean():.6f} kl_max={kl.max():.6f} "
          f"max_abs_logit_diff={np.abs(a - b).max():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
