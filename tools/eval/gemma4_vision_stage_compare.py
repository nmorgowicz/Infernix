"""Compare the C++ --dump-stages BF16 dumps with the HF stage reference .npy files.

The C++ dumps are raw little-endian BF16 whose element order equals HF's row-major layout
([T,768], [T,H], [T,16,D] flattened) for one image (T = the plan's max_patches).
Usage: gemma4_vision_stage_compare.py --cpp DIR --hf DIR [--count T]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

NAMES = ["patch_scaled", "patch_proj", "pos_added", "input_norm", "q", "k", "v",
         "q_normed", "k_normed", "v_normed", "q_rotated", "k_rotated", "attended",
         "o_projected", "post_attn_normed", "attn_residual", "mlp_out", "layer_out"]


def read_bf16(path: Path, count: int) -> np.ndarray:
    bits = np.fromfile(path, dtype="<u2", count=count)
    return (bits.astype(np.uint32) << 16).view(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpp", required=True, type=Path)
    parser.add_argument("--hf", required=True, type=Path)
    parser.add_argument("--count", type=int, default=0, help="elements per file (0 = from the HF shape)")
    args = parser.parse_args()

    print(f"{'stage':<18}{'cosine':>12}{'max|d|':>12}  verdict")
    worst = ("", 1.0)
    for name in NAMES:
        reference = np.load(args.hf / f"{name}.npy").reshape(-1)
        count = args.count if args.count else reference.size
        actual = read_bf16(args.cpp / f"{name}.bin", count)
        if actual.size != reference.size:
            print(f"{name:<18}  size {actual.size} vs {reference.size}  MISMATCH")
            continue
        dot = float(np.dot(actual, reference))
        norm = float(np.linalg.norm(actual) * np.linalg.norm(reference))
        cosine = dot / norm if norm else 0.0
        maxdiff = float(np.max(np.abs(actual - reference)))
        verdict = "OK" if cosine >= 0.9999 else "FAIL"
        if cosine < worst[1]:
            worst = (name, cosine)
        print(f"{name:<18}{cosine:>12.6f}{maxdiff:>12.4g}  {verdict}")
    print(f"worst: {worst[0]} cosine={worst[1]:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
