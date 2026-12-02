#!/usr/bin/env python3
"""Isolate one Gemma-4 26B sliding-layer attention from retained native stage captures.

The paired replay in ``gemma4_26b_paired_replay.py`` starts attention replay from the captured
``input_norm`` and therefore recomputes q/k/v projections, q/k norms and RoPE.  A residual measured
that way cannot be attributed to attention arithmetic.  This script instead holds the operands
fixed:

* q is the captured native ``q_norm_rope`` column (normed and rotated BF16);
* k is rebuilt from the captured raw ``qkv_projection`` K rows with the source k-norm and the
  native FP32-angle rotation, then rounded to BF16 once (the same code path is validated on the
  captured q, which is available);
* v is rebuilt from the captured raw V rows with the source (weightless) v-norm; at position 0
  attention equals V, and that reconstruction is bit-identical to the captured ``attention``
  column, so V is an observed equality.

Only then are the attention arithmetic arms compared:

  * ``oracle``      -- float64 q.k, softmax and p.v;
  * ``native_fp32`` -- FP32 q.k/softmax/p.v, one BF16 output rounding (the native contract);
  * ``hf_eager``    -- the installed ``transformers`` ``eager_attention_forward`` on the same
                       BF16 operands and the real ``create_sliding_window_causal_mask`` output;
  * ``score_bf16``  -- FP32 softmax/p.v, but the q.k result alone rounded to BF16 (the HF
                       ``torch.matmul`` output boundary);
  * ``hf_no_score_round`` -- the HF expression with only the q.k result kept FP32.

The analytical checks are derived from the BF16 format, not from this run's numbers: half an ulp
in [1,2) is 2^-8, so the RMS output-rounding floor is 2^-7/(2*sqrt(3)) = 2.256e-3 relative, and a
q.k result near 22 has a BF16 ulp of 0.125, so rounding alone can move a softmax weight by e^0.0625.
The checks are: the captured operator is reproduced by the native arm to <=1e-3; the HF eager arm
exceeds the BF16 output-rounding floor; the score-only arm reproduces HF within 25%; the installed
mask equals the reference inclusive-causal mask; the correct mask reproduces every captured column
to <=1e-3; a no-self mask and a one-future mask are distinguishable (>=0.1 each); a wrong GQA map
(q head h -> KV head h % 8) is distinguishable (>=0.05).
No production arithmetic is changed by this script.

Usage (CPU only, from the engine root, tooling .venv):
  python -B tests/models/gemma4/gemma4_26b_attention_isolation.py \
      --checkpoint D:/AI/CONVERSION/google__gemma-4-26B-A4B-it \
      --full-dir <evidence>/native-stages-full --layer 0 --position 6 --json out.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open
import transformers
import transformers.models.gemma4.modeling_gemma4 as hf_gemma4
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextConfig,
    Gemma4TextRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.masking_utils import create_sliding_window_causal_mask

PREFIX = "model.language_model."
HIDDEN = 2816
Q_HEADS = 16
KV_HEADS = 8
HEAD_DIM = 256
GROUP = Q_HEADS // KV_HEADS
BF16_OUTPUT_RMS = 2.0 ** -7 / (2.0 * math.sqrt(3.0))  # 2.2556e-3


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().float().numpy().ravel()
    b = b.detach().float().numpy().ravel()
    return float(np.linalg.norm(a - b) / max(1e-30, np.linalg.norm(b)))


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(np.max(np.abs(a.detach().float().numpy() - b.detach().float().numpy())))


class Weights:
    """Checkpoint tensor access; the safe_open handles must stay alive with their tensors."""

    def __init__(self, checkpoint: Path) -> None:
        self.checkpoint = checkpoint
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
        self.weight_map = {name: checkpoint / path for name, path in index["weight_map"].items()}
        self._open: dict[Path, object] = {}

    def tensor(self, name: str) -> torch.Tensor:
        path = self.weight_map[name]
        if path not in self._open:
            self._open[path] = safe_open(str(path), framework="pt", device="cpu")
        return self._open[path].get_tensor(name)


class StageColumns:
    """Column-major retained dumps: column p is raw[p*rows:(p+1)*rows]."""

    def __init__(self, directory: Path, layer: int) -> None:
        self.directory = directory
        self.layer = layer

    def raw(self, name: str) -> np.ndarray:
        return np.fromfile(self.directory / f"native_layer{self.layer}_{name}_full.f32",
                           dtype=np.float32)

    def column(self, name: str, rows: int, position: int) -> torch.Tensor:
        raw = self.raw(name)
        if raw.size % rows != 0:
            raise ValueError(f"{name}: {raw.size} values are not a multiple of {rows}")
        columns = raw.size // rows
        if not 0 <= position < columns:
            raise ValueError(f"{name}: position {position} outside {columns} columns")
        return torch.from_numpy(raw[position * rows:(position + 1) * rows].copy())

    def bf16(self, name: str, rows: int, position: int) -> torch.Tensor:
        return self.column(name, rows, position).to(torch.bfloat16)


def hf_rmsnorm(module: Gemma4RMSNorm, values: torch.Tensor) -> torch.Tensor:
    return module(values)


def native_rmsnorm(values: torch.Tensor, weight: torch.Tensor | None,
                   eps: float) -> torch.Tensor:
    """FP32 sum of squares, one rsqrt, BF16 weight and one BF16 store (native epilogue shape).

    The engine reduces in a warp-specific order; on the captured Q path this reconstruction is
    within one BF16 ulp of the stored ``q_norm_rope``.  Order is not the subject of this arm.
    """
    x = values.float()
    inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    out = x * inv
    if weight is not None:
        out = out * weight.float()
    return out.to(values.dtype)


def rope_native(x: torch.Tensor, position: torch.Tensor, theta: float) -> torch.Tensor:
    """FP32 angles, one BF16 store, half-split pairs (the native qkv_prep rotation)."""
    half = x.shape[-1] // 2
    inv = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    angles = position.float()[:, None] * inv[None, :]
    c = angles.cos()[:, None, :]
    s = angles.sin()[:, None, :]
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)


class DummyAttention:
    head_dim = HEAD_DIM
    num_key_value_groups = GROUP
    training = False


def causal_mask(n: int, keep_self: bool = True, extra_future: int = 0) -> torch.Tensor:
    """Reference BF16 causal mask in the installed HF mask convention (finite -max, BF16)."""
    mask = torch.zeros(1, 1, n, n, dtype=torch.bfloat16)
    keep = torch.tril(torch.ones(n, n, dtype=torch.bool), diagonal=0)
    if not keep_self:
        keep.fill_diagonal_(False)
    if extra_future:
        keep = torch.tril(torch.ones(n, n, dtype=torch.bool), diagonal=extra_future)
    blocked = ~keep
    mask[0, 0][blocked] = -3.3895313892515355e38
    return mask


def hf_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                 mask: torch.Tensor) -> torch.Tensor:
    """Run the installed HF eager attention expression on explicit operands."""
    query = q.permute(1, 0, 2).unsqueeze(0)
    key = k.permute(1, 0, 2).unsqueeze(0)
    value = v.permute(1, 0, 2).unsqueeze(0)
    out, _ = eager_attention_forward(DummyAttention, query, key, value, mask,
                                     dropout=0.0, scaling=1.0)
    return out[0].reshape(q.shape[0], Q_HEADS * HEAD_DIM)


def attention_arm(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor,
                  score_dtype: torch.dtype | None, weights_dtype: torch.dtype | None,
                  pv_float: bool, kv_head: torch.Tensor | None = None) -> torch.Tensor:
    """Manual q.k/softmax/p.v arm with an explicit boundary at each step."""
    n = q.shape[0]
    mapping = kv_head if kv_head is not None else torch.arange(Q_HEADS) // GROUP
    query = q.permute(1, 0, 2).unsqueeze(0)
    key = k.permute(1, 0, 2)[mapping].unsqueeze(0)
    value = v.permute(1, 0, 2)[mapping].unsqueeze(0)
    scores = torch.matmul(query.float(), key.float().transpose(2, 3))
    if score_dtype is not None:
        scores = scores.to(score_dtype).float()
    scores = scores + mask.float().masked_fill(mask.bool(), float("-inf"))
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32)
    if weights_dtype is not None:
        weights = weights.to(weights_dtype)
    if pv_float:
        out = torch.matmul(weights.float(), value.float()).to(torch.bfloat16)
    else:
        out = torch.matmul(weights, value)
    return out[0].permute(1, 0, 2).reshape(n, Q_HEADS * HEAD_DIM)


def oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
           mask: torch.Tensor) -> torch.Tensor:
    n = q.shape[0]
    query = q.permute(1, 0, 2).unsqueeze(0).double()
    key = k.permute(1, 0, 2).repeat_interleave(GROUP, dim=0).unsqueeze(0).double()
    value = v.permute(1, 0, 2).repeat_interleave(GROUP, dim=0).unsqueeze(0).double()
    scores = torch.matmul(query, key.transpose(2, 3))
    scores = scores + mask.double().masked_fill(mask.bool(), float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = torch.matmul(weights, value)
    return out[0].permute(1, 0, 2).reshape(n, Q_HEADS * HEAD_DIM)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--position", type=int, default=6)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    checkpoint = args.checkpoint
    text_config = json.loads((checkpoint / "config.json").read_text())["text_config"]
    config = Gemma4TextConfig(**text_config)
    config._attn_implementation = "eager"  # the retained HF reference arm
    layer = args.layer
    layer_type = config.layer_types[layer]
    if layer_type != "sliding_attention":
        parser.error("this isolation is for sliding layers; global layers use K==V and the "
                     "prope permutation, which are a different contract")
    if args.position >= 7:
        parser.error("the retained captures have 7 processed positions (0..6)")
    eps = float(config.rms_norm_eps)
    theta = float(config.rope_parameters["sliding_attention"]["rope_theta"])

    weights = Weights(checkpoint)
    stem = f"{PREFIX}layers.{layer}.self_attn."
    q_w = weights.tensor(stem + "q_proj.weight").to(torch.bfloat16)
    k_w = weights.tensor(stem + "k_proj.weight").to(torch.bfloat16)
    v_w = weights.tensor(stem + "v_proj.weight").to(torch.bfloat16)
    q_nw = weights.tensor(stem + "q_norm.weight").to(torch.bfloat16)
    k_nw = weights.tensor(stem + "k_norm.weight").to(torch.bfloat16)

    stages = StageColumns(args.full_dir, layer)
    qkv_rows = Q_HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM

    def stack(name: str, rows: int) -> torch.Tensor:
        return torch.from_numpy(np.stack([
            stages.column(name, rows, p).numpy() for p in range(7)
        ])).to(torch.bfloat16)

    input_norm = stack("input_norm", HIDDEN)
    qkv = stack("qkv_projection", qkv_rows)
    q_native = stack("q_norm_rope", Q_HEADS * HEAD_DIM)
    attention_native = stack("attention", Q_HEADS * HEAD_DIM)

    # ---- q path: projection, then norm, then the two rotation boundaries
    q_lin = input_norm @ q_w.T
    q_projection_rel = rel_l2(q_lin, qkv[:, :Q_HEADS * HEAD_DIM])
    q_module = Gemma4RMSNorm(HEAD_DIM, eps=eps)
    q_module.weight.copy_(q_nw)
    rotary = Gemma4TextRotaryEmbedding(config)
    position_ids = torch.arange(7, dtype=torch.long).unsqueeze(0)
    cos, sin = rotary(torch.zeros(1, 7, config.hidden_size, dtype=torch.bfloat16),
                      position_ids, "sliding_attention")
    q_hf = apply_rotary_pos_emb(
        q_module(q_lin.view(1, 7, Q_HEADS, HEAD_DIM)),
        cos, sin, unsqueeze_dim=2)[0].reshape(7, Q_HEADS * HEAD_DIM)
    q_native_rebuilt = rope_native(
        native_rmsnorm(q_lin.view(7, Q_HEADS, HEAD_DIM), q_nw, eps), position_ids[0], theta,
    ).reshape(7, Q_HEADS * HEAD_DIM)
    q_hf_rel = rel_l2(q_hf, q_native)
    q_native_rel = rel_l2(q_native_rebuilt, q_native)

    # ---- k and v from the captured raw projection rows
    k_lin = qkv[:, Q_HEADS * HEAD_DIM:Q_HEADS * HEAD_DIM + KV_HEADS * HEAD_DIM].reshape(
        7, KV_HEADS, HEAD_DIM)
    v_lin = qkv[:, Q_HEADS * HEAD_DIM + KV_HEADS * HEAD_DIM:].reshape(7, KV_HEADS, HEAD_DIM)
    k_native_consistent = rope_native(native_rmsnorm(k_lin, k_nw, eps), position_ids[0], theta)
    v_module = Gemma4RMSNorm(HEAD_DIM, eps=eps, with_scale=False)
    v = v_module(v_lin)
    v_rep = v.repeat_interleave(GROUP, dim=1).reshape(7, Q_HEADS * HEAD_DIM)
    v_p0_rel = rel_l2(v_rep[0], attention_native[0])

    # ---- real HF mask; it is BF16 with a finite -max sentinel, not -inf
    mask = create_sliding_window_causal_mask(config=config, inputs_embeds=torch.zeros(
        1, 7, config.hidden_size, dtype=torch.bfloat16), attention_mask=None,
        past_key_values=None, position_ids=position_ids)
    expected = causal_mask(7)
    mask_equal = bool(torch.equal(mask, expected))

    # ---- attention arms on the SAME q (captured), k (native-consistent), v (observed)
    target = args.position
    n = target + 1
    q = q_native[:n].view(n, Q_HEADS, HEAD_DIM)
    k = k_native_consistent[:n]
    vv = v[:n]
    m = mask[..., :n, :n].contiguous()
    ref = attention_native[target]
    out_oracle = oracle(q, k, vv, m)[target].to(torch.bfloat16)
    out_native = attention_arm(q, k, vv, m, None, None, True)[target]
    out_hf = hf_attention(q, k, vv, m)[target]
    out_score_bf16 = attention_arm(q, k, vv, m, torch.bfloat16, None, True)[target]
    out_hf_no_score = attention_arm(q, k, vv, m, None, torch.bfloat16, False)[target]

    rows = []
    for p in range(7):
        nn = p + 1
        qp, kp, vp = q_native[:nn].view(nn, Q_HEADS, HEAD_DIM), k_native_consistent[:nn], v[:nn]
        mp = mask[..., :nn, :nn].contiguous()
        rows.append({
            "position": p,
            "capture_vs_oracle": rel_l2(
                oracle(qp, kp, vp, mp)[p].to(torch.bfloat16), attention_native[p]),
            "capture_vs_native_fp32": rel_l2(
                attention_arm(qp, kp, vp, mp, None, None, True)[p], attention_native[p]),
            "capture_vs_hf_eager": rel_l2(hf_attention(qp, kp, vp, mp)[p], attention_native[p]),
            "hf_eager_vs_oracle": rel_l2(hf_attention(qp, kp, vp, mp)[p],
                                         oracle(qp, kp, vp, mp)[p].to(torch.bfloat16)),
            "score_bf16_vs_capture": rel_l2(
                attention_arm(qp, kp, vp, mp, torch.bfloat16, None, True)[p],
                attention_native[p]),
        })

    # ---- per-head first divergence at the probed position
    oracle_full = oracle(q, k, vv, m)[target].to(torch.bfloat16).view(Q_HEADS, HEAD_DIM)
    hf_full = hf_attention(q, k, vv, m)[target].view(Q_HEADS, HEAD_DIM)
    per_head = [rel_l2(hf_full[h], oracle_full[h]) for h in range(Q_HEADS)]
    first_head = next((h for h, e in enumerate(per_head) if e > 1e-3), None)

    # ---- off-by-one mask fixtures on a non-trivial prefix (7 tokens)
    q7 = q_native.view(7, Q_HEADS, HEAD_DIM)
    fixture = {}
    for name, mm, positions in (
            ("causal", causal_mask(7), range(7)),
            ("no_self", causal_mask(7, keep_self=False), range(1, 7)),
            ("one_future", causal_mask(7, extra_future=1), range(1, 6))):
        out = attention_arm(q7, k_native_consistent, v, mm, None, None, True)
        errors = [rel_l2(out[p], attention_native[p]) for p in positions]
        fixture[name] = {"max_over_positions": max(errors),
                         "positions": list(positions)}
    fixture["one_future"]["p3"] = rel_l2(out[3], attention_native[3])
    # counterfactual GQA mapping: q head h -> KV head h % 8 instead of h // 2
    wrong_map = torch.arange(Q_HEADS) % KV_HEADS
    out_gqa = attention_arm(q7, k_native_consistent, v, causal_mask(7), None, None, True,
                            kv_head=wrong_map)
    fixture["wrong_gqa_map"] = {"max_over_positions": max(
        rel_l2(out_gqa[p], attention_native[p]) for p in range(7))}

    report = {
        "kind": "gemma4-26b-attention-isolation",
        "provenance": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "modeling_sha256": hashlib.sha256(
                Path(hf_gemma4.__file__).read_bytes()).hexdigest(),
            "checkpoint": str(checkpoint),
            "capture_dir": str(args.full_dir),
        },
        "layer": layer,
        "layer_type": layer_type,
        "position": target,
        "operands": {
            "q": "captured native q_norm_rope (BF16)",
            "k": "captured raw qkv K rows + source k_norm + FP32-angle RoPE (BF16)",
            "v": "captured raw qkv V rows + source weightless v_norm (BF16)",
        },
        "bf16_output_rms_bound": BF16_OUTPUT_RMS,
        "checks": {
            "q_projection_rel": q_projection_rel,
            "q_hf_norm_rope_rel": q_hf_rel,
            "q_native_norm_rope_rel": q_native_rel,
            "v_p0_rel": v_p0_rel,
            "hf_mask_matches_causal": mask_equal,
        },
        "same_qkv": {
            "capture_vs_oracle": rel_l2(out_oracle, ref),
            "capture_vs_native_fp32": rel_l2(out_native, ref),
            "capture_vs_hf_eager": rel_l2(out_hf, ref),
            "hf_eager_vs_oracle": rel_l2(out_hf, out_oracle),
            "native_fp32_vs_oracle": rel_l2(out_native, out_oracle),
            "score_bf16_only_vs_capture": rel_l2(out_score_bf16, ref),
            "hf_no_score_round_vs_capture": rel_l2(out_hf_no_score, ref),
            "hf_max_abs": max_abs(out_hf, ref),
        },
        "per_head": {"first_over_1e-3": first_head, "min": min(per_head),
                     "max": max(per_head)},
        "mask_fixtures": fixture,
        "table": rows,
    }

    # ---- analytical acceptance (derived from BF16 rounding, not tuned to the observed values)
    failures = []
    if q_projection_rel > 1e-4:
        failures.append(f"q projection {q_projection_rel:.2e} > 1e-4")
    if q_native_rel > 1e-4:
        failures.append(f"native q reconstruction {q_native_rel:.2e} > 1e-4")
    if v_p0_rel > 1e-5:
        failures.append(f"v reconstruction {v_p0_rel:.2e} > 1e-5")
    if not mask_equal:
        failures.append("installed HF mask differs from the reference causal mask")
    if rel_l2(out_native, ref) > 1e-3:
        failures.append("native FP32 attention does not reproduce the captured operator")
    if rel_l2(out_hf, ref) <= BF16_OUTPUT_RMS:
        failures.append("HF eager does not exceed the BF16 output-rounding floor")
    ratio = rel_l2(out_score_bf16, ref) / max(1e-30, rel_l2(out_hf, ref))
    if not 0.75 <= ratio <= 1.25:
        failures.append(f"score-only arm does not reproduce HF ({ratio:.2f}x)")
    if fixture["causal"]["max_over_positions"] > 1e-3:
        failures.append("correct causal mask does not reproduce the capture")
    if fixture["no_self"]["max_over_positions"] < 0.1:
        failures.append("no-self mask is not distinguishable (p0-only evidence would be weak)")
    if fixture["one_future"]["p3"] < 0.1:
        failures.append("one-future mask is not distinguishable")
    if fixture["wrong_gqa_map"]["max_over_positions"] < 0.05:
        failures.append("wrong GQA mapping is not distinguishable")
    report["checks"]["score_only_to_hf_ratio"] = ratio
    report["failures"] = failures
    report["verdict"] = "PASS" if not failures else "FAIL"

    if args.json:
        args.json.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in
                      ("layer", "position", "checks", "same_qkv", "per_head",
                       "mask_fixtures", "verdict", "failures")}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
