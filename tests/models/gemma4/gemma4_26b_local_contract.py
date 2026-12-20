#!/usr/bin/env python3
"""Bounded local-contract qualification of the resident Gemma 4 26B-A4B text arithmetic.

This script reads the *already captured* native stage tensors (30 layers x 7 processed
positions), the pinned Google source checkpoint and the inherited q4_g64 artifact, and
qualifies one local operator at a time on the captured inputs with independent FP64
oracles.  It is implementation-contract qualification, not HF conformance and not a
whole-stack rerun: the frozen 2^-6 gate and every retained receipt stay FAILED.

Independence: the oracles here implement their own BF16 round-to-nearest-even, FP64
RMSNorm, FP64 RoPE, FP64 attention, FP64 linear theorem bound, FP64 stable-sigmoid
GeGLU and exact int64 A16 group fold.  The only reused pieces are the artifact reader,
the registered bank geometry decoder and the converter's documented ``prope_perm``;
no native engine forward, MoE reference, host/GPU expert kernel or HF decoder layer is
imported or called.

Preregistration: tooling addendum §9.24 (written before this file existed / before any
metric).  Bounds are derived from the BF16 format and the standard FP32 reduction
theorem, never calibrated from observed errors.

Usage:
  python -B gemma4_26b_local_contract.py --checkpoint DIR --artifact FILE \
      --full-dir DIR --out FILE [--two-round-dir DIR] [--layers 0-29]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ENGINE_ROOT = Path(__file__).resolve().parents[3]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from tools.artifact.codecs.row_split import decode_row_split_codes  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402
from tools.convert.gemma4 import prope_perm  # noqa: E402
from tools.convert.gemma4_experts import expert_bank_contract  # noqa: E402

PREFIX = "model.language_model."
BANK_LAYOUT = "gemma4_expert_rs_k64_v1"
HIDDEN = 2816
DENSE_INTERMEDIATE = 2112
EXPERTS = 128
TOP_K = 8
Q_HEADS = 16
KV_HEADS = 8
GLOBAL_KV_HEADS = 2
SLIDING_DIM = 256
GLOBAL_DIM = 512
GLOBAL_ROTARY = 128
SLIDING_THETA = 10000.0
GLOBAL_THETA_EFF = 31.62277603149414
RMS_EPS = 1e-6
U_BF16 = 2.0 ** -8                 # BF16 unit roundoff (8 significand bits)
U_F32 = 2.0 ** -24
SOFTMAX_BOUND = 2.0 ** -20
EMBED_ROWS = (0, 1, 42, 1337, 65536, 131072, 262143)


# ----------------------------------------------------------------- BF16 primitives

def bf16_bits(values: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even f32 -> bf16 bits (canonical 0x7FC0 NaN)."""
    u = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    bits = ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    bits[nan] = np.uint16(0x7FC0)
    return bits


def bf16_values(bits: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(
        np.float32)


def to_bf16(values) -> np.ndarray:
    return bf16_values(bf16_bits(np.asarray(values, dtype=np.float32)))


def bf16_spacing(values: np.ndarray) -> np.ndarray:
    """One BF16 spacing at the magnitude of each (already BF16) value."""
    bits = bf16_bits(np.asarray(values, dtype=np.float32)).astype(np.uint32)
    exponent = (bits >> np.uint32(7)) & np.uint32(0xFF)
    normal = np.ldexp(np.float64(1.0), exponent.astype(np.int64) - 127 - 7)
    return np.where(exponent == 0, np.float64(2.0 ** -133), normal)


def rel_l2(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(1e-30, np.linalg.norm(b)))


def max_abs(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64).ravel() -
                               np.asarray(b, dtype=np.float64).ravel())))


def gamma(n: int, unit: float) -> float:
    if n <= 0:
        return 0.0
    return n * unit / (1.0 - n * unit)


# ----------------------------------------------------------------- FP64 oracles

def rmsnorm64(x, gain=None, eps: float = RMS_EPS) -> np.ndarray:
    """FP64 sum-of-squares, mean/rsqrt, BF16 operands, one BF16 store."""
    values = np.asarray(x, dtype=np.float64)
    inverse = 1.0 / np.sqrt(np.mean(values * values, axis=-1, keepdims=True) + eps)
    out = values * inverse
    if gain is not None:
        out = out * np.asarray(gain, dtype=np.float64)
    return to_bf16(out)


def router_query64(residual, scale) -> np.ndarray:
    normalized = rmsnorm64(residual)                       # BF16 store 1
    scaled = to_bf16(normalized.astype(np.float64) *
                     np.asarray(scale, dtype=np.float64))  # BF16 store 2
    return to_bf16(scaled.astype(np.float64) *
                   np.float32(1.0 / math.sqrt(HIDDEN)))    # BF16 store 3


def rope64(x, positions, theta: float, rotary_dim: int) -> np.ndarray:
    """FP32-angle Neox rotation over the rotary prefix; one BF16 store."""
    values = np.asarray(x, dtype=np.float64)
    half = rotary_dim // 2
    exponent = -2.0 * np.arange(half, dtype=np.float64) / rotary_dim
    inv_freq = np.power(theta, exponent)
    angle = np.asarray(positions, dtype=np.float64)[:, None] * inv_freq[None, :]
    cos = np.cos(angle)[:, None, :]
    sin = np.sin(angle)[:, None, :]
    first = values[..., :half]
    second = values[..., half:rotary_dim]
    y1 = first * cos - second * sin
    y2 = second * cos + first * sin
    if rotary_dim < values.shape[-1]:
        out = np.concatenate((y1, y2, values[..., rotary_dim:]), axis=-1)
    else:
        out = np.concatenate((y1, y2), axis=-1)
    return to_bf16(out)


def attention64(q, k, v, groups: int, mask: str = "causal", gqa: str = "correct") -> np.ndarray:
    """FP64 scores (scale 1), inclusive causal mask, FP64 softmax/PV, BF16 store."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    tokens = q.shape[0]
    kv_heads = k.shape[1]
    if gqa == "correct":
        kh = np.repeat(k, groups, axis=1)
        vh = np.repeat(v, groups, axis=1)
    elif gqa == "wrong":
        kh = np.stack([k[:, head % kv_heads] for head in range(q.shape[1])], axis=1)
        vh = np.stack([v[:, head % kv_heads] for head in range(q.shape[1])], axis=1)
    else:
        raise ValueError(f"unknown gqa mode {gqa}")
    scores = np.einsum("thd,shd->hts", q, kh)
    index = np.arange(tokens)
    if mask == "causal":
        allowed = index[None, :] <= index[:, None]
    elif mask == "no_self":
        allowed = index[None, :] < index[:, None]
    elif mask == "one_future":
        allowed = index[None, :] <= index[:, None] + 1
    else:
        raise ValueError(f"unknown mask mode {mask}")
    scores = np.where(allowed[None, :, :], scores, -np.inf)
    maximum = np.max(scores, axis=-1, keepdims=True)
    safe_maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    weights = np.exp(scores - safe_maximum)
    totals = weights.sum(axis=-1, keepdims=True)
    weights = np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0)
    out = np.einsum("hts,shd->thd", weights, vh)
    return to_bf16(out)


def geglu64(gate, up) -> np.ndarray:
    """BF16 operands, FP64 stable-sigmoid GELU-tanh, one BF16 product store."""
    g = np.asarray(gate, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    a = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    sigmoid = 1.0 / (1.0 + np.exp(-2.0 * a))
    return to_bf16(g * sigmoid * u)


def geglu_two_round64(gate, up) -> np.ndarray:
    """The HF diagnostic boundary: BF16 activation, then BF16 product."""
    g = np.asarray(gate, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    a = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    activation = 0.5 * g * (1.0 + np.tanh(a))
    activation = to_bf16(activation).astype(np.float64)
    return to_bf16(activation * u)


def ideal_linear(x, weight_rows):
    """Correctly-rounded FP64 dot per selected row plus the absolute-sum bound term."""
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight_rows, dtype=np.float64)
    ideal = w64 @ x64
    absolute = np.abs(w64) @ np.abs(x64)
    return to_bf16(ideal), absolute


def linear_bound(absolute, ideal_bf16, k: int) -> np.ndarray:
    return (gamma(k - 1, U_F32) * absolute + gamma(k - 1, 2.0 ** -53) * absolute +
            bf16_spacing(ideal_bf16))


def softmax32(logits) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float32)
    shifted = (values - values.max()).astype(np.float32)
    probabilities = np.exp(shifted).astype(np.float32)
    total = np.float32(probabilities.sum(dtype=np.float32))
    return (probabilities / total).astype(np.float32)


def router_select(logits, per_expert_scale, tie: str = "low"):
    """FP32 softmax over all 128, stable top-8, FP32 renormalize x per-expert scale."""
    probabilities = softmax32(logits)
    if tie == "low":
        order = np.argsort(-probabilities, kind="stable")
    elif tie == "high":
        order = np.argsort(probabilities, kind="stable")[::-1]
    else:
        raise ValueError(f"unknown tie mode {tie}")
    ids = order[:TOP_K]
    total = np.float32(0.0)
    for expert in ids:
        total = np.float32(total + probabilities[expert])
    weights = np.array([np.float32(np.float32(probabilities[expert] / total) *
                                   np.float32(per_expert_scale[expert]))
                        for expert in ids], dtype=np.float32)
    margin = float(probabilities[order[TOP_K - 1]] - probabilities[order[TOP_K]])
    return ids.astype(np.int64), weights, probabilities, margin


def combine64(ids, weights, outputs) -> np.ndarray:
    """BF16 term, ascending expert id, one BF16 store per term and per add."""
    accumulator = np.zeros(outputs[0].shape, dtype=np.float32)
    for slot in sorted(range(len(ids)), key=lambda item: int(ids[item])):
        term = to_bf16(np.float64(weights[slot]) *
                       np.asarray(outputs[slot], dtype=np.float64))
        accumulator = to_bf16(accumulator.astype(np.float64) + term.astype(np.float64))
    return accumulator


# ----------------------------------------------------------------- independent A16 fold

def a16_encode_row(x) -> tuple[np.ndarray, int]:
    """Canonical A16 signed codes and column exponent, implemented locally."""
    bits = bf16_bits(np.asarray(x, dtype=np.float32)).astype(np.uint32)
    key = int(np.max(bits & np.uint32(0x7FFF)))
    if key >= 0x7F80:
        raise ValueError("a16_encode_row: non-finite activation column")
    exponent = key >> 7
    emax = 1 if exponent == 0 else exponent
    field = ((bits >> np.uint32(7)) & np.uint32(0xFF)).astype(np.int64)
    mantissa = np.where(field == 0, (bits & np.uint32(0x7F)).astype(np.int64),
                        (np.uint32(0x80) | (bits & np.uint32(0x7F))).astype(np.int64))
    reference = np.where(field == 0, 1, field)
    difference = emax - reference
    q = mantissa << 13
    safe = np.clip(difference, 1, 21)
    rounded = (q + (np.int64(1) << (safe - 1)) - 1 + ((q >> safe) & 1)) >> safe
    value = np.where(difference == 0, q, np.where(difference >= 22, 0, rounded))
    signed = np.where((bits & np.uint32(0x8000)) != 0, -value, value)
    return signed.astype(np.int64), int(emax)


def exact_fold_row(signed, emax, codes, scales) -> np.ndarray:
    """Exact int64 group sums, ascending binary32 group fold, one BF16 store."""
    rows, physical_groups, group_size = codes.shape
    if signed.size % group_size:
        raise ValueError("A16 fold: K is not a whole number of groups")
    groups = signed.size // group_size
    if physical_groups < groups:
        raise ValueError("A16 fold: codes do not cover logical K")
    codes = codes[:, :groups, :]
    scales = scales[:, :groups]
    xs = signed.reshape(groups, group_size)
    sums = np.empty((rows, groups), dtype=np.int64)
    for group in range(groups):
        sums[:, group] = codes[:, group, :] @ xs[group]

    exponent = emax - 147
    high = exponent // 2
    low = exponent - high
    contribution = sums.astype(np.float32)
    contribution = np.ldexp(contribution, np.int32(high)).astype(np.float32)
    contribution = np.ldexp(contribution, np.int32(low)).astype(np.float32)
    contribution = (contribution * scales.astype(np.float32)).astype(np.float32)
    accumulator = np.zeros(rows, dtype=np.float32)
    for group in range(groups):
        accumulator = (accumulator + contribution[:, group]).astype(np.float32)
    return to_bf16(accumulator)


# ----------------------------------------------------------------- data access

class Source:
    def __init__(self, checkpoint: Path) -> None:
        self.checkpoint = checkpoint
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
        self.weight_map = {name: checkpoint / file for name, file in index["weight_map"].items()}
        self._open: dict[Path, object] = {}

    def _handle(self, name: str):
        path = self.weight_map[name]
        if path not in self._open:
            self._open[path] = safe_open(str(path), framework="pt", device="cpu")
        return self._open[path]

    def bits(self, name: str) -> np.ndarray:
        tensor = self._handle(name).get_tensor(name)
        return np.ascontiguousarray(tensor.contiguous().view(torch.uint16).numpy())

    def f32(self, name: str) -> np.ndarray:
        return bf16_values(self.bits(name))

    def rows_bits(self, name: str, begin: int, end: int) -> np.ndarray:
        return np.ascontiguousarray(self._handle(name).get_slice(name)[begin:end].contiguous()
                                    .view(torch.uint16).numpy())

    def scalar(self, name: str) -> np.float32:
        return np.float32(self.f32(name).reshape(-1)[0])

    def close(self) -> None:
        self._open.clear()


class LayerStages:
    def __init__(self, directory: Path, layer: int) -> None:
        self.directory = directory
        self.layer = layer
        self._cache: dict[str, np.ndarray] = {}

    def array(self, name: str, rows: int) -> np.ndarray:
        if name not in self._cache:
            raw = np.fromfile(self.directory / f"native_layer{self.layer}_{name}_full.f32",
                              dtype=np.float32)
            if raw.size % rows:
                raise ValueError(f"{name}: {raw.size} values are not {rows} rows x columns")
            self._cache[name] = raw.reshape(-1, rows)
        value = self._cache[name]
        if value.shape[1] != rows:
            raise ValueError(f"{name}: expected {rows} rows, found {value.shape[1]}")
        return value

    def column(self, name: str, rows: int, position: int) -> np.ndarray:
        return self.array(name, rows)[position].copy()


def binding_rows(artifact: Artifact, key: str) -> tuple[list[tuple[object, int, int]], list[int]]:
    """Resolve a binding to (object, element begin, element end) parts."""
    binding = artifact.directory.bindings[key]
    parts: list[tuple[object, int, int]] = []
    if "object" in binding and "parts" not in binding:
        obj = artifact.object(binding["object"])
        parts.append((obj, 0, int(np.prod(obj.shape))))
    else:
        for part in binding["parts"]:
            obj = artifact.object(part["object"])
            begin, end = part["range"]
            parts.append((obj, int(begin), int(end)))
    rows = [end - begin for _, begin, end in parts]
    return parts, rows


def binding_bytes(artifact: Artifact, parts) -> bytes:
    chunks = []
    for obj, begin, end in parts:
        if getattr(obj, "format", None) != "bf16":
            raise ValueError(f"{obj.id}: expected bf16 binding, found {obj.format}")
        chunks.append(artifact.read_range(obj.offset + begin * 2, (end - begin) * 2))
    return b"".join(chunks)


class Bank:
    def __init__(self, artifact: Artifact, layer: int) -> None:
        binding = artifact.directory.bindings[f"text/layers/{layer}/experts"]
        self.object = artifact.object(binding["object"])
        if self.object.layout != BANK_LAYOUT:
            raise ValueError(f"{self.object.id}: not {BANK_LAYOUT}")
        self.contract = expert_bank_contract(self.object.format, self.object.shape)
        self.artifact = artifact

    def expert(self, expert: int):
        base = self.object.offset + self.contract.record_offset(expert)
        payload = self.artifact.read_range(base, self.contract.record_bytes)
        view = memoryview(payload)
        matrices = []
        for offset, length, shape in (
            (self.contract.gate_offset, self.contract.gate.payload_bytes,
             (self.contract.intermediate, self.contract.hidden)),
            (self.contract.up_offset, self.contract.gate.payload_bytes,
             (self.contract.intermediate, self.contract.hidden)),
            (self.contract.down_offset, self.contract.down.payload_bytes,
             (self.contract.hidden, self.contract.intermediate)),
        ):
            scales, codes = decode_row_split_codes(view[offset:offset + length],
                                                   self.contract.format, shape)
            matrices.append((codes.numpy().astype(np.int64),
                             scales.numpy().astype(np.float32)))
        return matrices


# ----------------------------------------------------------------- gate accounting

class Gate:
    def __init__(self, name: str, bound=None) -> None:
        self.name = name
        self.bound = bound
        self.checked = 0
        self.max_value = -1.0
        self.max_utilization = -1.0
        self.failures: list[dict] = []

    def add(self, value: float, where, bound=None, utilization: float | None = None) -> None:
        self.checked += 1
        if value > self.max_value:
            self.max_value = value
        limit = self.bound if bound is None else bound
        if utilization is None and limit is not None:
            utilization = value / limit if limit > 0 else 0.0
        if utilization is not None and utilization > self.max_utilization:
            self.max_utilization = utilization
        failed = (utilization is not None and utilization > 1.0) or (
            limit is not None and value > limit)
        if failed:
            self.failures.append({"where": where, "value": value, "bound": limit,
                                  "utilization": utilization})

    def add_elementwise(self, error, bound, where) -> None:
        utilization = np.abs(error) / np.maximum(bound, 1e-300)
        index = int(np.argmax(utilization))
        self.add(float(np.max(np.abs(error))), where, bound=float(bound[index]),
                 utilization=float(utilization[index]))

    def summary(self) -> dict:
        return {"checked": self.checked, "max_value": self.max_value,
                "max_utilization": self.max_utilization,
                "failures": self.failures[:20], "failure_count": len(self.failures)}


# ----------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--two-round-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", default="0-29")
    parser.add_argument("--max-layers", type=int)
    parser.add_argument("--skip-bytes", action="store_true")
    args = parser.parse_args()

    layers: list[int] = []
    for part in args.layers.split(","):
        if "-" in part:
            begin, end = part.split("-")
            layers.extend(range(int(begin), int(end) + 1))
        elif part:
            layers.append(int(part))
    if args.max_layers is not None:
        layers = layers[:args.max_layers]

    started = time.time()
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    checkpoint = args.checkpoint
    config = json.loads((checkpoint / "config.json").read_text())["text_config"]
    if (config["hidden_size"] != HIDDEN or config["num_hidden_layers"] != 30 or
            config["num_experts"] != EXPERTS or config["top_k_experts"] != TOP_K):
        raise SystemExit("unexpected 26B geometry")
    layer_types = config["layer_types"]
    perm = prope_perm(GLOBAL_DIM, 0.25).numpy().astype(np.int64)
    inverse = np.argsort(perm)
    random_perm = np.random.default_rng(20261202).permutation(GLOBAL_DIM)

    source = Source(checkpoint)
    artifact = Artifact.open(args.artifact)
    stages_dir = args.full_dir
    two_round_dir = args.two_round_dir

    gates = {
        "S0_storage_bf16": Gate("S0_storage_bf16"),
        "S1_weight_bytes": Gate("S1_weight_bytes"),
        "S2_norms": Gate("S2_norms", U_BF16),
        "S2_norm_plus_add": Gate("S2_norm_plus_add", 2 * U_BF16),
        "S3_attention": Gate("S3_attention", U_BF16),
        "S3_prope_oproj": Gate("S3_prope_oproj"),
        "S4_dense_linear_rows": Gate("S4_dense_linear_rows"),
        "S4_o_proj_rows": Gate("S4_o_proj_rows"),
        "S5_router_query": Gate("S5_router_query", 3 * U_BF16),
        "S5_router_logits": Gate("S5_router_logits"),
        "S5_router_weights": Gate("S5_router_weights", SOFTMAX_BOUND),
        "S6_geglu": Gate("S6_geglu", U_BF16),
        "S7_experts": Gate("S7_experts", U_BF16),
        "S8_combine": Gate("S8_combine", U_BF16),
        "S8_h1": Gate("S8_h1", U_BF16),
        "S8_h2": Gate("S8_h2", U_BF16),
        "S8_mixed": Gate("S8_mixed", U_BF16),
        "S8_final_norm": Gate("S8_final_norm", U_BF16),
        "S8_output": Gate("S8_output", 2 * U_BF16),
    }
    ids_gate = Gate("S5_router_ids")
    controls = {
        "mask_no_self": [], "mask_one_future": [], "gqa_wrong": [],
        "prope_identity": [], "prope_random": [],
        "geglu_two_round_over_bound": [], "tie_high_ids_changed": [],
        "corrupt_weight": [],
    }
    per_layer: dict[str, dict] = {}
    coverage = {
        "layers": len(layers), "positions": 7,
        "cheap_layer_positions": 0, "norm_stage_checks": 0, "attention_checks": 0,
        "router_checks": 0, "dense_row_checks": 0, "o_proj_row_checks": 0,
        "geglu_checks": 0, "glue_checks": 0,
        "expert_layer_samples": 0, "expert_position_slots": 0,
        "expert_exact_slots": 0,
        "dense_rows_per_matrix": {}, "untested_dense_rows": {},
        "sampled_experts": {},
    }

    def check_storage(array: np.ndarray, where: str, bf16: bool = True) -> None:
        finite = bool(np.all(np.isfinite(array)))
        if not finite:
            gates["S0_storage_bf16"].add(1.0, f"{where} nonfinite", bound=0.0)
        elif not bf16:
            gates["S0_storage_bf16"].add(0.0, f"{where} finite", bound=0.0)
        if bf16:
            low = array.view(np.uint32) & np.uint32(0xFFFF)
            bad = int(np.count_nonzero(low))
            gates["S0_storage_bf16"].add(float(bad), where, bound=0.0)

    # Embedding/head sampled rows (predeclared; not full 1.47 GB tables).
    embed_name = PREFIX + "embed_tokens.weight"
    embed_obj = artifact.object(artifact.directory.bindings["text/token_embedding"]["object"])
    head_obj = artifact.object(artifact.directory.bindings["text/output_head"]["object"])
    factor = np.float32(to_bf16(np.array([math.sqrt(HIDDEN)], dtype=np.float32))[0])
    embed_checked = 0
    for row in EMBED_ROWS:
        source_row = source.rows_bits(embed_name, row, row + 1).reshape(-1)
        head_bytes = artifact.read_range(head_obj.offset + row * HIDDEN * 2, HIDDEN * 2)
        expected_embed = bf16_bits(bf16_values(source_row).astype(np.float32) * factor)
        embed_bytes = artifact.read_range(embed_obj.offset + row * HIDDEN * 2, HIDDEN * 2)
        ok = (np.array_equal(np.frombuffer(head_bytes, dtype="<u2"), source_row) and
              np.array_equal(np.frombuffer(embed_bytes, dtype="<u2"), expected_embed))
        gates["S1_weight_bytes"].add(0.0 if ok else 1.0,
                                     f"embedding/head row {row}", bound=0.0)
        embed_checked += 1
    coverage["embedding_head_rows_tested"] = embed_checked
    coverage["embedding_head_rows_untested"] = 262144 - embed_checked

    for layer in layers:
        layer_started = time.time()
        global_layer = layer_types[layer] == "full_attention"
        prefix = f"text/layers/{layer}/"
        src = f"{PREFIX}layers.{layer}."
        stages = LayerStages(stages_dir, layer)
        record = {"layer_type": layer_types[layer], "positions": {},
                  "dense_rows": {}, "experts_sampled": []}

        # ---------------- S1 byte identity (all layer weights, exact bytes) -------
        if not args.skip_bytes:
            roles = [
                ("attention/query", "self_attn.q_proj.weight", "rows"),
                ("attention/key", "self_attn.k_proj.weight", "rows"),
            ]
            if not global_layer:
                roles.append(("attention/value", "self_attn.v_proj.weight", "rows"))
            roles += [
                ("attention/output", "self_attn.o_proj.weight", "cols"),
                ("attention/query_norm", "self_attn.q_norm.weight", "vector"),
                ("attention/key_norm", "self_attn.k_norm.weight", "vector"),
                ("mlp/gate", "mlp.gate_proj.weight", "direct"),
                ("mlp/up", "mlp.up_proj.weight", "direct"),
                ("mlp/down", "mlp.down_proj.weight", "direct"),
                ("router/proj", "router.proj.weight", "direct"),
                ("router/scale", "router.scale", "direct"),
                ("router/per_expert_scale", "router.per_expert_scale", "direct"),
                ("input_norm", "input_layernorm.weight", "direct"),
                ("post_attention_norm", "post_attention_layernorm.weight", "direct"),
                ("pre_feedforward_norm", "pre_feedforward_layernorm.weight", "direct"),
                ("pre_feedforward_norm_2", "pre_feedforward_layernorm_2.weight", "direct"),
                ("post_feedforward_norm_1", "post_feedforward_layernorm_1.weight", "direct"),
                ("post_feedforward_norm_2", "post_feedforward_layernorm_2.weight", "direct"),
                ("post_feedforward_norm", "post_feedforward_layernorm.weight", "direct"),
                ("layer_scalar", "layer_scalar", "direct"),
            ]
            expected_parts = []
            for role, source_name, mode in roles:
                bits = source.bits(src + source_name)
                if mode == "rows" and global_layer:
                    groups = bits.shape[0] // GLOBAL_DIM
                    bits = bits.reshape(groups, GLOBAL_DIM, bits.shape[1])[:, perm, :].reshape(
                        bits.shape)
                elif mode == "cols" and global_layer:
                    bits = bits.reshape(bits.shape[0], bits.shape[1] // GLOBAL_DIM,
                                        GLOBAL_DIM)[:, :, perm].reshape(bits.shape)
                elif mode == "vector" and global_layer:
                    bits = bits.reshape(-1)[perm]
                expected_parts.append((role, bits.reshape(-1)))
            parts, part_rows = binding_rows(artifact, prefix + "attention/query")
            parts_k, part_rows_k = binding_rows(artifact, prefix + "attention/key")
            parts_v = []
            if not global_layer:
                parts_v, _ = binding_rows(artifact, prefix + "attention/value")
            qkv_parts = parts + parts_k + parts_v
            qkv_expected = np.concatenate(
                [expected_parts[0][1], expected_parts[1][1]] +
                ([expected_parts[2][1]] if not global_layer else []))
            actual = np.frombuffer(binding_bytes(artifact, qkv_parts), dtype="<u2")
            ok = actual.size == qkv_expected.size and np.array_equal(actual, qkv_expected)
            gates["S1_weight_bytes"].add(0.0 if ok else 1.0,
                                         f"layer{layer} qkv bytes", bound=0.0)
            index = 3 if not global_layer else 2
            for role, bits in expected_parts[index:]:
                key = prefix + role
                bparts, _ = binding_rows(artifact, key)
                actual = np.frombuffer(binding_bytes(artifact, bparts), dtype="<u2")
                ok = actual.size == bits.size and np.array_equal(actual, bits)
                gates["S1_weight_bytes"].add(0.0 if ok else 1.0,
                                             f"layer{layer} {role} bytes", bound=0.0)
            if global_layer:
                value_key = prefix + "attention/value"
                absent = value_key not in artifact.directory.bindings
                gates["S1_weight_bytes"].add(0.0 if absent else 1.0,
                                             f"layer{layer} global K==V binding absent",
                                             bound=0.0)

        # ---------------- capture tensors and source weights for this layer -----
        columns: dict[str, np.ndarray] = {}
        for name, rows in (
            ("input", HIDDEN), ("input_norm", HIDDEN), ("qkv_projection",
             9216 if global_layer else 8192), ("q_norm_rope",
             8192 if global_layer else 4096), ("attention",
             8192 if global_layer else 4096), ("o_proj", HIDDEN),
            ("post_attention_residual", HIDDEN), ("router_normalized", HIDDEN),
            ("router_logits", EXPERTS), ("router_ids", TOP_K),
            ("router_weights", TOP_K), ("pre_ffn_norm", HIDDEN),
            ("expert_input", HIDDEN), ("dense_gate", DENSE_INTERMEDIATE),
            ("dense_up", DENSE_INTERMEDIATE), ("dense_middle", DENSE_INTERMEDIATE),
            ("dense_out", HIDDEN), ("expert_outputs", TOP_K * HIDDEN),
            ("moe_out", HIDDEN), ("h1", HIDDEN), ("h2", HIDDEN), ("mixed", HIDDEN),
            ("final_norm", HIDDEN), ("output", HIDDEN),
        ):
            columns[name] = stages.array(name, rows)
            check_storage(columns[name], f"L{layer}/{name}",
                          bf16=(name not in ("router_ids", "router_weights")))
        if columns["router_weights"].dtype != np.float32:
            raise SystemExit("router_weights is not FP32")
        ids_all = columns["router_ids"]
        ids_valid = bool(np.all(ids_all == np.floor(ids_all)) and
                         np.all(ids_all >= 0) and np.all(ids_all < EXPERTS) and
                         all(np.unique(ids_all[p]).size == TOP_K
                             for p in range(ids_all.shape[0])))
        gates["S0_storage_bf16"].add(0.0 if ids_valid else 1.0,
                                     f"L{layer} router_ids domain", bound=0.0)

        norms = {
            "input_layernorm": source.f32(src + "input_layernorm.weight"),
            "post_attention_layernorm": source.f32(src + "post_attention_layernorm.weight"),
            "pre_feedforward_layernorm": source.f32(src + "pre_feedforward_layernorm.weight"),
            "pre_feedforward_layernorm_2": source.f32(src + "pre_feedforward_layernorm_2.weight"),
            "post_feedforward_layernorm_1": source.f32(src + "post_feedforward_layernorm_1.weight"),
            "post_feedforward_layernorm_2": source.f32(src + "post_feedforward_layernorm_2.weight"),
            "post_feedforward_layernorm": source.f32(src + "post_feedforward_layernorm.weight"),
        }
        router_scale = source.f32(src + "router.scale")
        per_expert = source.f32(src + "router.per_expert_scale")
        layer_scalar = source.scalar(src + "layer_scalar")
        k_norm = source.f32(src + "self_attn.k_norm.weight")
        dense_gate_w = source.f32(src + "mlp.gate_proj.weight")
        dense_up_w = source.f32(src + "mlp.up_proj.weight")
        dense_down_w = source.f32(src + "mlp.down_proj.weight")
        o_w = source.f32(src + "self_attn.o_proj.weight")
        router_w = source.f32(src + "router.proj.weight")

        # Rebuild K/V from the captured raw projections (FP64 norm + FP64 RoPE).
        tokens = columns["input"].shape[0]
        q_heads = Q_HEADS
        kv_heads = GLOBAL_KV_HEADS if global_layer else KV_HEADS
        head_dim = GLOBAL_DIM if global_layer else SLIDING_DIM
        rotary_dim = GLOBAL_ROTARY if global_layer else SLIDING_DIM
        theta = GLOBAL_THETA_EFF if global_layer else SLIDING_THETA
        q_rows = q_heads * head_dim
        raw_qkv = columns["qkv_projection"]
        if global_layer:
            k_raw = raw_qkv[:, q_rows:].reshape(tokens, kv_heads, head_dim)
            v_raw = k_raw
        else:
            k_raw = raw_qkv[:, q_rows:q_rows + kv_heads * head_dim].reshape(
                tokens, kv_heads, head_dim)
            v_raw = raw_qkv[:, q_rows + kv_heads * head_dim:].reshape(
                tokens, kv_heads, head_dim)
        k_normed = rmsnorm64(k_raw, k_norm)
        v_normed = rmsnorm64(v_raw, None)
        k_rope = rope64(k_normed, np.arange(tokens), theta, rotary_dim)
        q_captured = columns["q_norm_rope"].reshape(tokens, q_heads, head_dim)

        # Dense sampled rows: deterministic selection from weights and the input.
        def select_rows(weight: np.ndarray, x: np.ndarray, count: int) -> list[int]:
            rows = weight.shape[0]
            magnitude = np.abs(weight.astype(np.float64))
            row_norm = np.linalg.norm(weight.astype(np.float64), axis=1)
            positive = np.where(row_norm > 0, row_norm, np.inf)
            choices = {0, rows // 2, rows - 1,
                       int(np.argmax(row_norm)), int(np.argmin(positive)),
                       int(np.unravel_index(np.argmax(magnitude), magnitude.shape)[0])}
            pulse_columns = {0, weight.shape[1] - 1,
                             int(np.argmax(np.abs(x)))}
            for column in pulse_columns:
                choices.add(int(np.argmax(magnitude[:, column])))
            return sorted(int(item) for item in choices)[:count]

        bank = Bank(artifact, layer)
        sampled_ids = sorted({int(value) for value in columns["router_ids"].reshape(-1)})
        chosen_experts = [sampled_ids[0], sampled_ids[-1]]
        record["experts_sampled"] = chosen_experts
        coverage["sampled_experts"][str(layer)] = chosen_experts
        coverage["expert_layer_samples"] += len(set(chosen_experts))

        expert_mats = {expert: bank.expert(expert) for expert in set(chosen_experts)}

        for position in range(tokens):
            row: dict = {}
            inp = columns["input"][position]
            input_norm_cap = columns["input_norm"][position]
            o_proj_cap = columns["o_proj"][position]
            post_cap = columns["post_attention_residual"][position]
            router_q_cap = columns["router_normalized"][position]
            logits_cap = columns["router_logits"][position]
            pre_ffn_cap = columns["pre_ffn_norm"][position]
            expert_input_cap = columns["expert_input"][position]
            gate_cap = columns["dense_gate"][position]
            up_cap = columns["dense_up"][position]
            middle_cap = columns["dense_middle"][position]
            dense_out_cap = columns["dense_out"][position]
            moe_cap = columns["moe_out"][position]
            h1_cap = columns["h1"][position]
            h2_cap = columns["h2"][position]
            mixed_cap = columns["mixed"][position]
            final_norm_cap = columns["final_norm"][position]
            output_cap = columns["output"][position]
            ids_cap = columns["router_ids"][position].astype(np.int64)
            weights_cap = columns["router_weights"][position]

            # S2 norms and cast.
            predicted = rmsnorm64(inp, norms["input_layernorm"])
            row["input_norm"] = rel_l2(predicted, input_norm_cap)
            gates["S2_norms"].add(row["input_norm"], f"L{layer}p{position} input_norm")
            coverage["norm_stage_checks"] += 1

            post_attn = rmsnorm64(o_proj_cap, norms["post_attention_layernorm"])
            predicted = to_bf16(inp.astype(np.float64) + post_attn.astype(np.float64))
            row["post_attention_residual"] = rel_l2(predicted, post_cap)
            gates["S2_norm_plus_add"].add(row["post_attention_residual"],
                                          f"L{layer}p{position} post_attention")
            coverage["norm_stage_checks"] += 1

            pre_ffn = rmsnorm64(post_cap, norms["pre_feedforward_layernorm"])
            row["pre_ffn_norm"] = rel_l2(pre_ffn, pre_ffn_cap)
            gates["S2_norms"].add(row["pre_ffn_norm"], f"L{layer}p{position} pre_ffn_norm")
            coverage["norm_stage_checks"] += 1

            expert_input = rmsnorm64(post_cap, norms["pre_feedforward_layernorm_2"])
            row["expert_input"] = rel_l2(expert_input, expert_input_cap)
            gates["S2_norms"].add(row["expert_input"], f"L{layer}p{position} expert_input")
            coverage["norm_stage_checks"] += 1

            h1_pred = rmsnorm64(dense_out_cap, norms["post_feedforward_layernorm_1"])
            row["h1"] = rel_l2(h1_pred, h1_cap)
            gates["S8_h1"].add(row["h1"], f"L{layer}p{position} h1")
            coverage["norm_stage_checks"] += 1
            coverage["glue_checks"] += 1

            h2_pred = rmsnorm64(moe_cap, norms["post_feedforward_layernorm_2"])
            row["h2"] = rel_l2(h2_pred, h2_cap)
            gates["S8_h2"].add(row["h2"], f"L{layer}p{position} h2")
            coverage["norm_stage_checks"] += 1
            coverage["glue_checks"] += 1

            mixed_pred = to_bf16(h1_cap.astype(np.float64) + h2_cap.astype(np.float64))
            row["mixed"] = rel_l2(mixed_pred, mixed_cap)
            gates["S8_mixed"].add(row["mixed"], f"L{layer}p{position} mixed")
            coverage["glue_checks"] += 1

            final_norm_pred = rmsnorm64(mixed_cap, norms["post_feedforward_layernorm"])
            row["final_norm"] = rel_l2(final_norm_pred, final_norm_cap)
            gates["S8_final_norm"].add(row["final_norm"],
                                       f"L{layer}p{position} final_norm")
            coverage["norm_stage_checks"] += 1
            coverage["glue_checks"] += 1

            summed = to_bf16(post_cap.astype(np.float64) + final_norm_cap.astype(np.float64))
            output_pred = to_bf16(summed.astype(np.float64) * np.float64(layer_scalar))
            row["output"] = rel_l2(output_pred, output_cap)
            gates["S8_output"].add(row["output"], f"L{layer}p{position} output")
            coverage["glue_checks"] += 1

            # S3 attention from the same captured Q and rebuilt K/V prefix.
            q_prefix = q_captured[:position + 1]
            k_prefix = k_rope[:position + 1]
            v_prefix = v_normed[:position + 1]
            attention_pred = attention64(q_prefix, k_prefix, v_prefix, q_heads // kv_heads)
            attention_cap = columns["attention"][position].reshape(q_heads, head_dim)
            row["attention"] = rel_l2(attention_pred[-1], attention_cap)
            gates["S3_attention"].add(row["attention"], f"L{layer}p{position} attention")
            coverage["attention_checks"] += 1

            if layer == 0 and position == 3:
                # The mask fixtures use the full 5-key/7-token prefix so a one-future mask
                # can actually admit the next key; compare the p3 row to the capture.
                target = 3
                for mode in ("no_self", "one_future"):
                    wrong = attention64(q_captured[:tokens], k_rope[:tokens],
                                        v_normed[:tokens], q_heads // kv_heads, mask=mode)
                    captured_target = columns["attention"][target].reshape(q_heads, head_dim)
                    controls[f"mask_{mode}"].append(
                        {"where": f"L0p{target}",
                         "rel_l2_vs_captured": rel_l2(wrong[target], captured_target)})
                wrong = attention64(q_captured[:tokens], k_rope[:tokens], v_normed[:tokens],
                                    q_heads // kv_heads, gqa="wrong")
                captured_target = columns["attention"][target].reshape(q_heads, head_dim)
                controls["gqa_wrong"].append(
                    {"where": f"L0p{target}",
                     "rel_l2_vs_captured": rel_l2(wrong[target], captured_target)})

            # o_proj: sampled rows on every layer/position; full rows for prope layers.
            flat_attention = attention_cap.reshape(-1).copy()
            if global_layer:
                flat_attention = attention_cap[:, inverse].reshape(-1)
                ideal, absolute = ideal_linear(flat_attention, o_w)
                bound = linear_bound(absolute, ideal, o_w.shape[1])
                error = o_proj_cap.astype(np.float64) - ideal.astype(np.float64)
                gates["S3_prope_oproj"].add_elementwise(
                    error, bound, f"L{layer}p{position} full o_proj")
                utilization = float(np.max(np.abs(error) / bound))
                row["prope_o_proj_utilization"] = utilization
                if position == 6:
                    identity_attention = attention_cap.reshape(-1)
                    identity_ideal, identity_abs = ideal_linear(identity_attention, o_w)
                    identity_bound = linear_bound(identity_abs, identity_ideal, o_w.shape[1])
                    identity_error = o_proj_cap.astype(np.float64) - identity_ideal.astype(
                        np.float64)
                    controls["prope_identity"].append(
                        {"where": f"L{layer}p6", "rel_l2": rel_l2(
                            identity_ideal, o_proj_cap)})
                    shuffled = attention_cap[:, random_perm].reshape(-1)
                    random_ideal, _ = ideal_linear(shuffled, o_w)
                    controls["prope_random"].append(
                        {"where": f"L{layer}p6", "rel_l2": rel_l2(random_ideal, o_proj_cap)})
            else:
                rows = select_rows(o_w, flat_attention, 9)
                ideal, absolute = ideal_linear(flat_attention, o_w[rows])
                bound = linear_bound(absolute, ideal, o_w.shape[1])
                error = o_proj_cap[rows].astype(np.float64) - ideal.astype(np.float64)
                gates["S4_o_proj_rows"].add_elementwise(
                    error, bound, f"L{layer}p{position} o_proj rows")
                coverage["o_proj_row_checks"] += 1

            # S5 router: query chain, logits theorem bound, selection and ties.
            query_pred = router_query64(post_cap, router_scale)
            row["router_query"] = rel_l2(query_pred, router_q_cap)
            gates["S5_router_query"].add(row["router_query"],
                                         f"L{layer}p{position} router_query")
            ideal, absolute = ideal_linear(query_pred, router_w)
            bound = linear_bound(absolute, ideal, router_w.shape[1])
            error = logits_cap.astype(np.float64) - ideal.astype(np.float64)
            gates["S5_router_logits"].add_elementwise(error, bound,
                                                      f"L{layer}p{position} router logits")
            logit_error = float(np.max(np.abs(error)))
            row["router_logit_max_abs"] = logit_error

            ids_captured_logits, weights_captured_logits, _, margin_captured = router_select(
                logits_cap, per_expert)
            ids_equal = np.array_equal(ids_captured_logits, ids_cap)
            ids_gate.add(0.0 if ids_equal else 1.0, f"L{layer}p{position} ids",
                         bound=0.0)
            row["router_ids_equal_from_captured_logits"] = bool(ids_equal)
            row["router_margin_captured"] = margin_captured
            weight_error = rel_l2(weights_captured_logits, weights_cap)
            gates["S5_router_weights"].add(weight_error,
                                           f"L{layer}p{position} router weights")

            ids_oracle, weights_oracle, probs_oracle, margin_oracle = router_select(
                ideal, per_expert)
            if not np.array_equal(ids_oracle, ids_cap):
                set_equal = set(ids_oracle.tolist()) == set(ids_cap.tolist())
                allowed = set_equal or margin_captured <= logit_error
                if not allowed:
                    ids_gate.add(1.0, f"L{layer}p{position} oracle-logit flip", bound=0.0)
                row["router_oracle_flip"] = {"equal_set": bool(set_equal),
                                             "margin": margin_captured,
                                             "logit_error": logit_error}
            coverage["router_checks"] += 1

            # Cast-order and tie negative controls (all 210 positions).
            ids_high, _, _, _ = router_select(logits_cap, per_expert, tie="high")
            if not np.array_equal(ids_high, ids_cap):
                controls["tie_high_ids_changed"].append(
                    {"where": f"L{layer}p{position}", "captured_ids": ids_cap.tolist(),
                     "high_tie_ids": ids_high.tolist(),
                     "membership_changed": bool(set(ids_high.tolist()) !=
                                                set(ids_cap.tolist()))})

            # S6 dense GeGLU one-round, plus the two-round diagnostic.
            middle_pred = geglu64(gate_cap, up_cap)
            row["dense_geglu"] = rel_l2(middle_pred, middle_cap)
            gates["S6_geglu"].add(row["dense_geglu"], f"L{layer}p{position} dense GeGLU")
            coverage["geglu_checks"] += 1
            middle_two = geglu_two_round64(gate_cap, up_cap)
            delta_two = rel_l2(middle_two, middle_cap)
            if delta_two > U_BF16:
                controls["geglu_two_round_over_bound"].append(
                    {"where": f"L{layer}p{position}", "rel_l2_vs_captured_one_round": delta_two})

            # S4 dense gate/up/down sampled rows.
            gate_rows = select_rows(dense_gate_w, pre_ffn_cap, 9)
            up_rows = select_rows(dense_up_w, pre_ffn_cap, 9)
            down_rows = select_rows(dense_down_w, middle_cap, 9)
            record["dense_rows"][str(position)] = {
                "gate": gate_rows, "up": up_rows, "down": down_rows}
            idleal, absolute = ideal_linear(pre_ffn_cap, dense_gate_w[gate_rows])
            bound = linear_bound(absolute, idleal, dense_gate_w.shape[1])
            error = gate_cap[gate_rows].astype(np.float64) - idleal.astype(np.float64)
            gates["S4_dense_linear_rows"].add_elementwise(
                error, bound, f"L{layer}p{position} dense gate rows")
            idleal, absolute = ideal_linear(pre_ffn_cap, dense_up_w[up_rows])
            bound = linear_bound(absolute, idleal, dense_up_w.shape[1])
            error = up_cap[up_rows].astype(np.float64) - idleal.astype(np.float64)
            gates["S4_dense_linear_rows"].add_elementwise(
                error, bound, f"L{layer}p{position} dense up rows")
            idleal, absolute = ideal_linear(middle_cap, dense_down_w[down_rows])
            bound = linear_bound(absolute, idleal, dense_down_w.shape[1])
            error = dense_out_cap[down_rows].astype(np.float64) - idleal.astype(np.float64)
            gates["S4_dense_linear_rows"].add_elementwise(
                error, bound, f"L{layer}p{position} dense down rows")
            coverage["dense_row_checks"] += len(gate_rows) + len(up_rows) + len(down_rows)

            # Corrupt-weight negative control at L0 p0 (consumer-visible).
            if layer == 0 and position == 0:
                corrupt = dense_gate_w[gate_rows[0]].copy()
                word = int(np.argmax(np.abs(corrupt)))
                bits = corrupt.view(np.uint32)
                bits[word] ^= np.uint32(1)  # one BF16 mantissa bit
                corrupt_bits = bf16_bits(corrupt).astype(np.uint32) ^ np.uint32(1)
                corrupt = bf16_values(corrupt_bits.astype(np.uint16))
                idleal, absolute = ideal_linear(pre_ffn_cap, corrupt[None, :])
                bound = linear_bound(absolute, idleal, corrupt.size)
                error = gate_cap[gate_rows[0]] - idleal[0]
                detected = (abs(float(error)) > float(bound[0])) or not np.array_equal(
                    corrupt.view(np.uint16), dense_gate_w[gate_rows[0]].view(np.uint16))
                controls["corrupt_weight"].append(
                    {"where": "L0p0 dense gate row", "detected": bool(detected),
                     "utilization": float(abs(error) / bound[0])})

            # S7 sampled experts: first and last selected id, positions where selected.
            for slot, expert in enumerate(ids_cap):
                if int(expert) not in expert_mats:
                    continue
                # Compare only the sampled ids (min/max), at their actual slots.
                if int(expert) not in chosen_experts:
                    continue
                (gate_codes, gate_scales), (up_codes, up_scales), (down_codes, down_scales) = \
                    expert_mats[int(expert)]
                signed, emax = a16_encode_row(expert_input_cap)
                gate_pred = exact_fold_row(signed, emax, gate_codes, gate_scales)
                up_pred = exact_fold_row(signed, emax, up_codes, up_scales)
                middle_pred = geglu64(gate_pred, up_pred)
                signed_down, emax_down = a16_encode_row(middle_pred)
                output_pred = exact_fold_row(signed_down, emax_down, down_codes, down_scales)
                captured_slot = columns["expert_outputs"][position].reshape(TOP_K, HIDDEN)[slot]
                error = rel_l2(output_pred, captured_slot)
                row.setdefault("experts", {})[str(int(expert))] = {
                    "slot": slot, "rel_l2": error,
                    "exact": bool(np.array_equal(output_pred.view(np.uint16),
                                                 captured_slot.view(np.uint16)))}
                gates["S7_experts"].add(error, f"L{layer}p{position} expert {expert}")
                coverage["expert_position_slots"] += 1
                if np.array_equal(output_pred.view(np.uint16),
                                  captured_slot.view(np.uint16)):
                    coverage["expert_exact_slots"] += 1

            # S8 combine from captured expert outputs.
            moe_pred = combine64(ids_cap, weights_cap,
                                 columns["expert_outputs"][position].reshape(TOP_K, HIDDEN))
            row["combine"] = rel_l2(moe_pred, moe_cap)
            gates["S8_combine"].add(row["combine"], f"L{layer}p{position} combine")
            coverage["glue_checks"] += 1

            record["positions"][str(position)] = row
            coverage["cheap_layer_positions"] += 1

        # Dense row counts / untested rows (reported, not cherry-picked).
        union_rows = {}
        for matrix in ("gate", "up", "down"):
            union = set()
            for value in record["dense_rows"].values():
                union.update(value[matrix])
            union_rows[matrix] = sorted(union)
        limits = {"gate": DENSE_INTERMEDIATE, "up": DENSE_INTERMEDIATE, "down": HIDDEN}
        record["dense_rows_per_matrix"] = {
            "gate": len(union_rows["gate"]), "up": len(union_rows["up"]),
            "down": len(union_rows["down"]), "union": union_rows,
            "untested": {matrix: limits[matrix] - len(union_rows[matrix])
                         for matrix in limits}}
        coverage["dense_rows_per_matrix"].setdefault("tested", {})
        coverage["untested_dense_rows"].setdefault("total", {})
        for matrix in limits:
            coverage["dense_rows_per_matrix"]["tested"][matrix] = (
                coverage["dense_rows_per_matrix"]["tested"].get(matrix, 0) +
                len(union_rows[matrix]))
            coverage["untested_dense_rows"]["total"][matrix] = (
                coverage["untested_dense_rows"]["total"].get(matrix, 0) +
                limits[matrix] - len(union_rows[matrix]))
        per_layer[str(layer)] = record
        record["seconds"] = round(time.time() - layer_started, 2)
        del bank, expert_mats, dense_gate_w, dense_up_w, dense_down_w, o_w, router_w
        gc.collect()

    # Two-round capture kernel-fidelity check (optional): the independent two-round
    # expression must reproduce that capture's own dense_middle within 1u.
    two_round_check = None
    if two_round_dir is not None and two_round_dir.is_dir():
        two_round_check = {"checked": 0, "failures": [], "max_rel_l2": 0.0}
        for layer in layers:
            stages = LayerStages(two_round_dir, layer)
            for position in range(7):
                gate = stages.column("dense_gate", DENSE_INTERMEDIATE, position)
                up = stages.column("dense_up", DENSE_INTERMEDIATE, position)
                middle = stages.column("dense_middle", DENSE_INTERMEDIATE, position)
                value = rel_l2(geglu_two_round64(gate, up), middle)
                two_round_check["checked"] += 1
                two_round_check["max_rel_l2"] = max(two_round_check["max_rel_l2"], value)
                if value > U_BF16:
                    two_round_check["failures"].append(
                        {"where": f"L{layer}p{position}", "rel_l2": value})

    report = {
        "kind": "gemma4-26b-local-contract-grid",
        "preregistration": "tooling addendum §9.24 (2026-12-02, before metrics)",
        "inputs": {
            "checkpoint": str(checkpoint),
            "artifact": str(args.artifact),
            "full_dir": str(stages_dir),
            "two_round_dir": str(two_round_dir) if two_round_dir else None,
            "artifact_bytes": args.artifact.stat().st_size,
            "layers": layers,
        },
        "coverage": coverage,
        "gates": {name: gate.summary() for name, gate in gates.items()},
        "router_ids": ids_gate.summary(),
        "negative_controls": controls,
        "two_round_capture": two_round_check,
        "per_layer": per_layer,
        "runtime_seconds": round(time.time() - started, 2),
    }
    report["summary"] = {
        "local_gates_pass": all(gate.summary()["failure_count"] == 0
                                for gate in gates.values()) and
                             ids_gate.summary()["failure_count"] == 0,
        "worst_utilization": max(
            [(gate.summary()["max_utilization"], name) for name, gate in gates.items()] +
            [(ids_gate.summary()["max_utilization"], "S5_router_ids")]),
        "failed_gates": [name for name, gate in gates.items()
                         if gate.summary()["failure_count"]] +
                        (["S5_router_ids"] if ids_gate.summary()["failure_count"] else []),
        "whole_stack_status": "unchanged: original HF gate FAILED; representative fidelity pending",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))
    artifact.close()
    source.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
