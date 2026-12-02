#!/usr/bin/env python3
"""Preregistered independent checks (N0, N1, N2, N4) for the 26B native CPU instrument.

These run BEFORE the full 30-layer instrument comparison. They use the retained native one-round
full-column captures at L0 p6 (sliding) and L5 p6 (global), reconstruct Q/K/V from the captured
raw projection with the instrument's own norm/FP32-angle-RoPE, and compare an independent FP64
oracle (rounded once to BF16) and the instrument's FP32 path to the captured native attention.
They also verify the exact A16 expert fold on the captured expert input, the causal/GQA fixtures,
the prope inverse-permutation identity, and a deterministic score-dtype counterexample.

No engine, artifact, default or receipt is modified. Exit non-zero on any failed check.

  python -B gemma4_26b_native_instrument_checks.py \
      --checkpoint D:/AI/CONVERSION/google__gemma-4-26B-A4B-it \
      --artifact <18.8GB .ninfer> \
      --stage-dir D:/AI/CONVERSION/_evidence/gemma4-26b-text-diagnosis-20261202/native-stages-full \
      --out <evidence>/native-instrument-checks.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ENGINE_ROOT = Path(__file__).resolve().parents[3]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gemma4_26b_native_cpu_instrument as inst  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402
from tools.convert.gemma4 import prope_perm  # noqa: E402

WHOLE_PREFIX_REL_L2 = inst.WHOLE_PREFIX_REL_L2
BF16_OUTPUT_RMS_FLOOR = inst.BF16_OUTPUT_RMS_FLOOR
CASES = ((0, 6), (5, 6))


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(1e-30, np.linalg.norm(b)))


def stage_column(directory: Path, layer: int, name: str, rows: int, position: int) -> np.ndarray:
    raw = np.fromfile(directory / f"native_layer{layer}_{name}_full.f32", dtype=np.float32)
    columns = raw.size // rows
    if position >= columns:
        raise ValueError(f"layer {layer} {name}: position {position} outside {columns}")
    return raw[position * rows:(position + 1) * rows].copy()


def stage_ints(directory: Path, layer: int, name: str, rows: int, position: int) -> np.ndarray:
    return stage_column(directory, layer, name, rows, position).astype(np.int64)


def repeat_gqa(values: np.ndarray, q_heads: int, kv_heads: int) -> np.ndarray:
    groups = q_heads // kv_heads
    return np.repeat(values, groups, axis=1)


def attention_oracle(q, k, v, q_heads, kv_heads, mask_mode="causal", gqa="correct"):
    """FP64 scores/softmax/PV rounded once to BF16. q/k/v are [T, heads, D] BF16 values."""
    tokens = q.shape[0]
    qh = q.astype(np.float64).transpose(1, 0, 2)
    if gqa == "correct":
        kh = repeat_gqa(k, q_heads, kv_heads).astype(np.float64).transpose(1, 0, 2)
        vh = repeat_gqa(v, q_heads, kv_heads).astype(np.float64).transpose(1, 0, 2)
    elif gqa == "wrong":
        wrong_map = [h % kv_heads for h in range(q_heads)]
        kh = k[:, wrong_map, :].astype(np.float64).transpose(1, 0, 2)
        vh = v[:, wrong_map, :].astype(np.float64).transpose(1, 0, 2)
    else:
        raise ValueError(gqa)
    scores = np.matmul(qh, kh.transpose(0, 2, 1))
    if mask_mode == "causal":
        allowed = np.tril(np.ones((tokens, tokens), dtype=bool))
    elif mask_mode == "no_self":
        allowed = np.tril(np.ones((tokens, tokens), dtype=bool), k=-1)
    elif mask_mode == "one_future":
        allowed = np.tril(np.ones((tokens, tokens), dtype=bool), k=1)
    else:
        raise ValueError(mask_mode)
    scores = np.where(allowed[None, :, :], scores, -np.inf)
    maximum = scores.max(axis=-1, keepdims=True)
    maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    weights = np.exp(scores - maximum)
    normalizer = weights.sum(axis=-1, keepdims=True)
    normalizer = np.where(normalizer > 0, normalizer, 1.0)
    weights = np.nan_to_num(weights / normalizer)
    out = np.matmul(weights, vh)
    return inst.to_bf16(out.transpose(1, 0, 2))


def hf_eager_attention(q, k, v, q_heads, kv_heads):
    """The installed HF eager dtype path: BF16 q.k result, FP32 softmax, BF16 weights, BF16 P*V."""
    tokens = q.shape[0]
    qh = q.astype(np.float32).transpose(1, 0, 2)
    kh = repeat_gqa(k, q_heads, kv_heads).astype(np.float32).transpose(1, 0, 2)
    vh = repeat_gqa(v, q_heads, kv_heads).astype(np.float32).transpose(1, 0, 2)
    scores = inst.to_bf16(np.matmul(qh, kh.transpose(0, 2, 1)))  # tensor-core BF16 output
    allowed = np.tril(np.ones((tokens, tokens), dtype=bool))
    scores = np.where(allowed[None, :, :], scores, -np.inf)
    maximum = scores.max(axis=-1, keepdims=True)
    maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    weights = np.exp(scores - maximum).astype(np.float32)
    normalizer = weights.sum(axis=-1, keepdims=True)
    normalizer = np.where(normalizer > 0, normalizer, 1.0)
    weights = inst.to_bf16(weights / normalizer)
    out = inst.to_bf16(np.matmul(weights, vh))
    return out.transpose(1, 0, 2)


def reconstruct(case_layer: int, stage_dir: Path, source: inst.Shards, perm, inverse, p: int):
    config = inst.source_config(source.checkpoint)
    global_layer = config["layer_types"][case_layer] == "full_attention"
    head_dim = inst.GLOBAL_DIM if global_layer else inst.SLIDING_DIM
    rotary_dim = inst.GLOBAL_ROTARY if global_layer else inst.SLIDING_DIM
    inv_freq = inst.rope_inv_freq(global_layer)
    tokens = 7
    kv_heads = inst.GLOBAL_KV_HEADS if global_layer else inst.KV_HEADS
    q_rows, k_rows = inst.Q_HEADS * head_dim, kv_heads * head_dim
    qkv_rows = q_rows + (1 if global_layer else 2) * k_rows
    raw = np.stack([
        stage_column(stage_dir, case_layer, "qkv_projection", qkv_rows, t) for t in range(tokens)
    ])                                                                  # [T, qkv_rows]
    q_raw = raw[:, :q_rows].reshape(tokens, inst.Q_HEADS, head_dim)
    k_raw = raw[:, q_rows:q_rows + k_rows].reshape(tokens, kv_heads, head_dim)
    v_raw = k_raw if global_layer else raw[:, q_rows + k_rows:].reshape(
        tokens, kv_heads, head_dim)
    q_gain = inst.source_matrix(source, f"{inst.PREFIX}layers.{case_layer}.self_attn.q_norm.weight")
    k_gain = inst.source_matrix(source, f"{inst.PREFIX}layers.{case_layer}.self_attn.k_norm.weight")
    if global_layer:
        q_gain = q_gain[perm]
        k_gain = k_gain[perm]
    # The captured qkv columns are already in the global prope head order, so the permutation is
    # applied to the norm gain, not again to the values.
    q_normed = inst.head_rmsnorm(q_raw, q_gain)
    k_normed = inst.head_rmsnorm(k_raw, k_gain)
    v_normed = inst.head_rmsnorm(v_raw, None)
    positions = np.arange(tokens, dtype=np.int32)
    q_rope = inst.rope(q_normed, positions, inv_freq, rotary_dim)
    k_rope = inst.rope(k_normed, positions, inv_freq, rotary_dim)
    return {
        "global": global_layer, "tokens": tokens, "head_dim": head_dim,
        "rotary_dim": rotary_dim, "q_rows": q_rows, "k_rows": k_rows, "kv_heads": kv_heads,
        "q_raw": q_raw, "q_rope": q_rope, "k_rope": k_rope, "v": v_normed,
    }


def expert_identity(case_layer: int, position: int, stage_dir: Path, artifact: Artifact) -> dict:
    expert_input = stage_column(stage_dir, case_layer, "expert_input", inst.HIDDEN, position)
    ids = stage_ints(stage_dir, case_layer, "router_ids", inst.TOP_K, position)
    captured = stage_column(stage_dir, case_layer, "expert_outputs",
                            inst.TOP_K * inst.HIDDEN, position).reshape(inst.TOP_K, inst.HIDDEN)
    bank = inst.Bank(artifact, case_layer)
    slots: dict[int, list[int]] = {}
    for slot, expert_id in enumerate(ids):
        slots.setdefault(int(expert_id), []).append(slot)
    outputs = {}
    for expert_id in sorted(slots):
        activation = np.stack([inst.to_bf16(expert_input)])  # one token row
        (gc, gs), (uc, us), (dc, ds) = bank.expert(expert_id)
        gate = inst.exact_fold(activation, gc, gs)
        up = inst.exact_fold(activation, uc, us)
        middle = inst.geglu_bf16(gate, up)
        output = inst.exact_fold(middle, dc, ds)[0]
        for slot in slots[expert_id]:
            outputs[slot] = output
    bank.release()
    per_slot = []
    for slot in range(inst.TOP_K):
        equal = bool(np.array_equal(inst.bf16_bits(outputs[slot]),
                                    inst.bf16_bits(captured[slot])))
        per_slot.append({"slot": slot, "expert": int(ids[slot]), "bit_equal": equal,
                         "rel_l2": rel_l2(outputs[slot], captured[slot])})
    return {"ids": ids.tolist(), "slots": per_slot,
            "all_bit_equal": all(item["bit_equal"] for item in per_slot)}


def counterexample(case_layer, position, stage_dir, source, perm):
    config = inst.source_config(source.checkpoint)
    global_layer = config["layer_types"][case_layer] == "full_attention"
    head_dim = inst.GLOBAL_DIM if global_layer else inst.SLIDING_DIM
    rotary_dim = inst.GLOBAL_ROTARY if global_layer else inst.SLIDING_DIM
    inv_freq = inst.rope_inv_freq(global_layer)
    tokens = 7
    kv_heads = inst.GLOBAL_KV_HEADS if global_layer else inst.KV_HEADS
    q_rows, k_rows = inst.Q_HEADS * head_dim, kv_heads * head_dim
    qkv_rows = q_rows + (1 if global_layer else 2) * k_rows
    raw = np.stack([stage_column(stage_dir, case_layer, "qkv_projection", qkv_rows, t)
                    for t in range(tokens)])
    q_raw = raw[:, :q_rows].reshape(tokens, inst.Q_HEADS, head_dim)
    k_raw = raw[:, q_rows:q_rows + k_rows].reshape(tokens, kv_heads, head_dim)
    q_gain = inst.source_matrix(source, f"{inst.PREFIX}layers.{case_layer}.self_attn.q_norm.weight")
    k_gain = inst.source_matrix(source, f"{inst.PREFIX}layers.{case_layer}.self_attn.k_norm.weight")
    if global_layer:
        q_gain, k_gain = q_gain[perm], k_gain[perm]
    q_rope = inst.rope(inst.head_rmsnorm(q_raw, q_gain), np.arange(tokens, dtype=np.int32),
                       inv_freq, rotary_dim)
    k_rope = inst.rope(inst.head_rmsnorm(k_raw, k_gain), np.arange(tokens, dtype=np.int32),
                       inv_freq, rotary_dim)
    # Deterministic synthetic high-score pair: every lane the same BF16 value 100.1, D=256. The
    # dot is (bf16(100.1))^2 * 256, which is exact in FP32 and rounds in BF16 (not a power of two).
    synthetic_q = inst.to_bf16(np.full((1, 1, 256), 100.1, dtype=np.float32))
    synthetic_k = inst.to_bf16(np.full((1, 256), 100.1, dtype=np.float32))
    synthetic = {
        "fp64": float(np.dot(synthetic_q.astype(np.float64).ravel(),
                             synthetic_k.astype(np.float64).ravel())),
        "fp32": float(np.dot(synthetic_q.astype(np.float32).ravel(),
                             synthetic_k.astype(np.float32).ravel())),
    }
    synthetic["bf16"] = float(inst.to_bf16(np.array([synthetic["fp32"]]))[0])
    synthetic["bf16_vs_fp32_rel"] = abs(synthetic["bf16"] - synthetic["fp32"]) / abs(
        synthetic["fp32"])
    # Real captured score row at the target column/head: the deterministic case the gate cares about.
    head = 0
    scores64 = np.matmul(q_rope[position, head].astype(np.float64),
                         k_rope[:position + 1, head].astype(np.float64).T)
    scores32 = np.matmul(q_rope[position, head].astype(np.float32),
                         k_rope[:position + 1, head].astype(np.float32).T)
    scores_bf16 = inst.to_bf16(scores32)
    return {
        "synthetic": synthetic,
        "captured_score_row": {
            "layer": case_layer, "position": position, "head": head,
            "score_min": float(scores64.min()), "score_max": float(scores64.max()),
            "bf16_vs_fp32_rel_l2": rel_l2(scores_bf16, scores32),
            "bf16_vs_fp64_rel_l2": rel_l2(scores_bf16, scores64),
            "max_abs_bf16_minus_fp32": float(np.max(np.abs(scores_bf16 - scores32))),
        },
    }


def run_case(case_layer: int, position: int, stage_dir: Path, source: inst.Shards,
             artifact: Artifact, perm, inverse) -> dict:
    config = inst.source_config(source.checkpoint)
    global_layer = config["layer_types"][case_layer] == "full_attention"
    data = reconstruct(case_layer, stage_dir, source, perm, inverse, position)
    q_rope, k_rope, v = data["q_rope"], data["k_rope"], data["v"]
    tokens = data["tokens"]
    q_heads, kv_heads = inst.Q_HEADS, data["kv_heads"]
    captured_q = stage_column(stage_dir, case_layer, "q_norm_rope", data["q_rows"], position)
    captured_attention = stage_column(stage_dir, case_layer, "attention",
                                      inst.Q_HEADS * data["head_dim"], position)
    q_rows_d = inst.Q_HEADS * data["head_dim"]
    captured_attention = captured_attention.reshape(inst.Q_HEADS, data["head_dim"])

    instrument_attention = inst.causal_attention(q_rope, k_rope, v, q_heads // kv_heads)
    oracle = attention_oracle(q_rope, k_rope, v, q_heads, kv_heads)
    hf_eager = hf_eager_attention(q_rope, k_rope, v, q_heads, kv_heads)

    last = position
    result = {
        "layer": case_layer, "position": position, "global": bool(global_layer),
        "q_reconstruction_rel_l2": rel_l2(q_rope[last].reshape(-1), captured_q),
        "captured_vs_instrument": rel_l2(instrument_attention[last].reshape(-1),
                                        captured_attention),
        "captured_vs_fp64_oracle": rel_l2(oracle[last].reshape(-1), captured_attention),
        "captured_vs_hf_eager": rel_l2(hf_eager[last].reshape(-1), captured_attention),
        "instrument_vs_fp64_oracle": rel_l2(instrument_attention[last].reshape(-1),
                                            oracle[last].reshape(-1)),
    }

    # Mask/GQA fixtures at a position that has a future token available.
    fixture_position = min(3, tokens - 2)
    fixture_captured = stage_column(stage_dir, case_layer, "attention",
                                    inst.Q_HEADS * data["head_dim"], fixture_position).reshape(
        inst.Q_HEADS, data["head_dim"])
    result["mask_fixtures"] = {
        "position": fixture_position,
        "correct": rel_l2(attention_oracle(q_rope, k_rope, v, q_heads, kv_heads)[fixture_position],
                          fixture_captured),
        "no_self": rel_l2(attention_oracle(q_rope, k_rope, v, q_heads, kv_heads,
                                           mask_mode="no_self")[fixture_position], fixture_captured),
        "one_future": rel_l2(attention_oracle(q_rope, k_rope, v, q_heads, kv_heads,
                                              mask_mode="one_future")[fixture_position],
                             fixture_captured),
        "wrong_gqa": rel_l2(attention_oracle(q_rope, k_rope, v, q_heads, kv_heads,
                                             gqa="wrong")[fixture_position], fixture_captured),
    }

    # Prope: the inverse permutation before o_proj must reproduce the captured o_proj.
    if global_layer:
        o_proj = inst.source_matrix(
            source, f"{inst.PREFIX}layers.{case_layer}.self_attn.o_proj.weight")
        captured_o = stage_column(stage_dir, case_layer, "o_proj", inst.HIDDEN, position)
        unpermuted = captured_attention[:, inverse].reshape(1, -1)
        correct = inst.linear_bf16(unpermuted, o_proj)[0]
        rng = np.random.default_rng(1234)
        random_perm = rng.permutation(data["head_dim"])
        shuffled = captured_attention[:, random_perm].reshape(1, -1)
        wrong = inst.linear_bf16(shuffled, o_proj)[0]
        result["prope"] = {
            "inverse_perm_rel_l2": rel_l2(correct, captured_o),
            "random_perm_rel_l2": rel_l2(wrong, captured_o),
        }

    result["expert_identity"] = expert_identity(case_layer, position, stage_dir, artifact)
    result["counterexample"] = counterexample(case_layer, position, stage_dir, source, perm)
    return result


def _json_default(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    source = inst.Shards(args.checkpoint)
    artifact = Artifact.open(args.artifact)
    perm = prope_perm(inst.GLOBAL_DIM, 0.25).numpy().astype(np.int64)
    inverse = np.argsort(perm)
    passed = True
    report = {"kind": "gemma4-26b-native-instrument-checks",
              "bound": {"whole_prefix_rel_l2": WHOLE_PREFIX_REL_L2,
                        "bf16_output_rms_floor": BF16_OUTPUT_RMS_FLOOR},
              "cases": {}}
    try:
        for layer, position in CASES:
            case = run_case(layer, position, args.stage_dir, source, artifact, perm, inverse)
            checks = {
                "N0_expert_bit_identity": case["expert_identity"]["all_bit_equal"],
                "N1_q_reconstruction": case["q_reconstruction_rel_l2"] <= 1e-4,
                "N1_captured_vs_instrument": case["captured_vs_instrument"]
                <= BF16_OUTPUT_RMS_FLOOR,
                "N1_captured_vs_fp64": case["captured_vs_fp64_oracle"] <= BF16_OUTPUT_RMS_FLOOR,
                "N1_mask_correct": case["mask_fixtures"]["correct"] <= BF16_OUTPUT_RMS_FLOOR,
                "N1_no_self_distinguishable": case["mask_fixtures"]["no_self"] >= 0.1,
                "N1_one_future_distinguishable": case["mask_fixtures"]["one_future"] >= 0.1,
                "N1_wrong_gqa_distinguishable": case["mask_fixtures"]["wrong_gqa"] >= 0.05,
                "N2_bf16_score_differs": case["counterexample"]["synthetic"][
                    "bf16_vs_fp32_rel"] > 0.0,
                "N2_bf16_score_attention_effect": case["captured_vs_hf_eager"]
                > BF16_OUTPUT_RMS_FLOOR,
                "N4_instrument_vs_fp64": case["instrument_vs_fp64_oracle"]
                <= BF16_OUTPUT_RMS_FLOOR,
            }
            if case["global"]:
                checks["N1_prope_inverse"] = case["prope"]["inverse_perm_rel_l2"] <= 1e-3
                checks["N1_prope_random_distinguishable"] = case["prope"][
                    "random_perm_rel_l2"] >= 0.1
            case["checks"] = checks
            case["passed"] = all(checks.values())
            passed = passed and case["passed"]
            report["cases"][f"L{layer}p{position}"] = case
    finally:
        artifact.close()
        source.close()
    report["passed"] = passed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=_json_default))
    summary = {name: {"passed": case["passed"], "checks": case["checks"],
                      "captured_vs_instrument": case["captured_vs_instrument"],
                      "captured_vs_fp64_oracle": case["captured_vs_fp64_oracle"],
                      "captured_vs_hf_eager": case["captured_vs_hf_eager"],
                      "score_bf16_vs_fp32": case["counterexample"]["captured_score_row"][
                          "bf16_vs_fp32_rel_l2"]}
               for name, case in report["cases"].items()}
    print(json.dumps(summary, indent=2, default=_json_default))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
