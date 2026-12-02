#!/usr/bin/env python3
"""Independent native-arithmetic CPU instrument for the Google 26B-A4B text route.

This is a *new* complete implementation of the documented native arithmetic, not a native
operator wrapper and not the HF decoder layer. It streams one source layer at a time, decodes the
pinned q4_g64 expert bank itself, and implements its own projections, head norm, FP32-angle RoPE
(including the global prope coordinate transform and its inverse before o_proj), FP32-score /
softmax / PV attention, router, exact A16 group fold, dense GeGLU branch, ascending-expert-id BF16
combine and block tail. Only two canonical *definitions* are shared: BF16 round-to-nearest-even and
the one-round `geglu_bf16` stable-sigmoid product. It never imports or calls text_forward,
gpu_moe_block, moe_reference, host_expert, the A16 kernels, or Gemma4TextDecoderLayer.forward.

Boundary: implementation-contract qualification. The original frozen HF 2^-6 gate is FAILED and is
not touched by this script; the instrument cannot retroactively pass it. No production default,
artifact, conversion or engine file is modified.

Usage:
  python -B gemma4_26b_native_cpu_instrument.py \
      --checkpoint D:/AI/CONVERSION/google__gemma-4-26B-A4B-it \
      --artifact <18.8GB .ninfer> --out <evidence dir> \
      --stage-dir <native-stages-full> --layers 0-29
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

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
KV_HEADS = 8          # sliding layers
GLOBAL_KV_HEADS = 2   # global layers (attention_k_eq_v)
SLIDING_DIM = 256
GLOBAL_DIM = 512
GLOBAL_ROTARY = 128
SLIDING_THETA = 10000.0
GLOBAL_THETA_EFF = 31.62277603149414  # float32(1e6 ** 0.25), the artifact's prope_theta_eff
RMS_EPS = 1e-6
SOFTCAP = 30.0
VOCAB = 262144
# Frozen acceptance bounds (preregistered in addendum §9.23; reused, not new limits).
WHOLE_PREFIX_REL_L2 = 2.0 ** -6
# BF16 output-rounding RMS floor sqrt(2^-7/(2*sqrt(3))) reported in §9.22.
BF16_OUTPUT_RMS_FLOOR = 2.0 ** -7 / (2.0 * np.sqrt(3.0))


# ---------------------------------------------------------------- BF16 representation primitives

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


def to_bf16(values: np.ndarray) -> np.ndarray:
    """Store f32 values as BF16 (returned as their exact f32 representations)."""
    return bf16_values(bf16_bits(values))


def f32(value) -> np.float32:
    return np.float32(value)


def rel_l2(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64).ravel() -
                                np.asarray(b, dtype=np.float64).ravel()) /
                 max(1e-30, np.linalg.norm(np.asarray(b, dtype=np.float64).ravel())))


# ---------------------------------------------------------------- canonical one-round GeGLU

def geglu_bf16(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """canonical_math.h::geglu_bf16: gelu_tanh_c(g) * up, one BF16 rounding.

    gelu_tanh_c(g) = g * sigmoid(2 * a), a = 0.7978845608028654 * (g + 0.044715 g^3), the
    mathematically identical stable form of g*0.5*(1+tanh(a)). Both operands are BF16 values
    promoted to FP32; the product is rounded once. Torch's FP32 sigmoid is used as the
    transcendental; the BF16 rounding is the canonical RNE above.
    """
    g = torch.from_numpy(np.ascontiguousarray(gate, dtype=np.float32))
    u = torch.from_numpy(np.ascontiguousarray(up, dtype=np.float32))
    with torch.no_grad():
        g3 = g * g * g
        a = f32(0.7978845608028654) * (g + f32(0.044715) * g3)
        product = g * torch.sigmoid(f32(2.0) * a) * u
    return to_bf16(product.numpy())


# ---------------------------------------------------------------- exact A16 expert codec

def a16_encode(x: np.ndarray):
    """Canonical A16 signed codes and per-column exponent of BF16 rows [n, K] (float32 values)."""
    bits = bf16_bits(x)
    key = (bits & np.uint16(0x7FFF)).max(axis=1)
    if np.any(key >= np.uint16(0x7F80)):
        raise ValueError("a16_encode: non-finite activation column")
    exponent = (key >> np.uint16(7)).astype(np.int32)
    emax = np.where(exponent == 0, 1, exponent).astype(np.int32)
    field = ((bits >> np.uint16(7)) & np.uint16(0xFF)).astype(np.int32)
    mantissa = np.where(field == 0, (bits & np.uint16(0x7F)).astype(np.int64),
                        (np.uint16(0x80) | (bits & np.uint16(0x7F))).astype(np.int64))
    reference = np.where(field == 0, 1, field)
    d = emax[:, None] - reference
    q = mantissa << 13
    safe = np.clip(d, 1, 21)
    rne = (q + (np.int64(1) << (safe - 1)) - 1 + ((q >> safe) & 1)) >> safe
    xval = np.where(d == 0, q, np.where(d >= 22, 0, rne))
    signed = np.where((bits & np.uint16(0x8000)) != 0, -xval, xval)
    return signed.astype(np.int64), emax


def exact_fold(x: np.ndarray, codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Exact int64 group sums and the ascending binary32 group fold, one BF16 store.

    x: [n, K] BF16 values; codes: [N, G, g] signed integer codes; scales: [N, G] FP32 (exact
    FP16-widened group scales). Returns [n, N] BF16 values as float32.
    """
    signed, emax = a16_encode(x)
    n = signed.shape[0]
    rows, physical_groups, group_size = codes.shape
    if signed.shape[1] % group_size != 0:
        raise ValueError("exact_fold: K is not a whole number of groups")
    groups = signed.shape[1] // group_size          # logical groups; physical padding unread
    if physical_groups < groups:
        raise ValueError("exact_fold: codes do not cover the logical K")
    codes = codes[:, :groups, :]
    scales = scales[:, :groups]
    xs = signed.reshape(n, groups, group_size)
    sums = np.empty((n, rows, groups), dtype=np.int64)
    for g in range(groups):
        sums[:, :, g] = xs[:, g, :] @ codes[:, g, :].T
    exponent = (emax - 147).astype(np.int32)
    high = exponent // 2
    low = exponent - high
    contribution = np.float32(sums)
    contribution = np.ldexp(contribution, high[:, None, None]).astype(np.float32)
    contribution = np.ldexp(contribution, low[:, None, None]).astype(np.float32)
    contribution = contribution * scales[None, :, :].astype(np.float32)
    accumulator = np.zeros((n, rows), dtype=np.float32)
    for g in range(groups):
        accumulator = accumulator + contribution[:, :, g]
    return to_bf16(accumulator)


# ---------------------------------------------------------------- layer arithmetic

def linear_bf16(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """BF16 operands, FP32 accumulation, one BF16 store. weight is [N, K]."""
    return to_bf16(x.astype(np.float32) @ weight.astype(np.float32).T)


def rmsnorm_bf16(x: np.ndarray, gain: np.ndarray | None, eps: float = RMS_EPS) -> np.ndarray:
    """FP32 sum-of-squares, FP32 mean/rsqrt, BF16 output; gain None is the unweighted norm."""
    values = x.astype(np.float32)
    inverse = f32(1.0) / np.sqrt(np.mean(values * values, axis=-1, keepdims=True, dtype=np.float32)
                                 + f32(eps))
    out = values * inverse
    if gain is not None:
        out = out * gain.astype(np.float32)
    return to_bf16(out)


def router_query(residual: np.ndarray, scale: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    values = residual.astype(np.float32)
    inverse = f32(1.0) / np.sqrt(np.mean(values * values, axis=-1, keepdims=True, dtype=np.float32)
                                 + f32(eps))
    normalized = to_bf16(values * inverse)
    scaled = to_bf16(normalized * scale.astype(np.float32))
    return to_bf16(scaled * f32(1.0 / np.sqrt(float(HIDDEN))))


def rope(x: np.ndarray, positions: np.ndarray, inv_freq: np.ndarray, rotary_dim: int) -> np.ndarray:
    """FP32-angle Neox rotation over the first rotary_dim coordinates; one BF16 store."""
    half = rotary_dim // 2
    angle = positions.astype(np.float32)[:, None] * inv_freq[:half].astype(np.float32)[None, :]
    cos = np.cos(angle).astype(np.float32)
    sin = np.sin(angle).astype(np.float32)
    first = x[..., :half].astype(np.float32)
    second = x[..., half:rotary_dim].astype(np.float32)
    y1 = to_bf16(first * cos[:, None, :] - second * sin[:, None, :])
    y2 = to_bf16(second * cos[:, None, :] + first * sin[:, None, :])
    if rotary_dim < x.shape[-1]:
        return np.concatenate((y1, y2, x[..., rotary_dim:].astype(np.float32)), axis=-1)
    return np.concatenate((y1, y2), axis=-1)


def rope_inv_freq(global_layer: bool) -> np.ndarray:
    if global_layer:
        pairs = GLOBAL_ROTARY // 2
        theta = f32(GLOBAL_THETA_EFF)
        exponent = np.array([f32(-2.0 * p / GLOBAL_ROTARY) for p in range(pairs)], dtype=np.float32)
    else:
        pairs = SLIDING_DIM // 2
        theta = f32(SLIDING_THETA)
        exponent = np.array([f32(-2.0 * p / SLIDING_DIM) for p in range(pairs)], dtype=np.float32)
    return np.array([f32(np.power(np.float64(theta), np.float64(e))) for e in exponent],
                    dtype=np.float32)


def causal_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, groups: int) -> np.ndarray:
    """FP32 q.k, FP32 inclusive-causal softmax, FP32 P*V, one BF16 store. q [T,QH,D]."""
    tokens = q.shape[0]
    qh = q.astype(np.float32).transpose(1, 0, 2)                    # [QH, T, D]
    kh = np.repeat(k.astype(np.float32), groups, axis=1).transpose(1, 0, 2)
    vh = np.repeat(v.astype(np.float32), groups, axis=1).transpose(1, 0, 2)
    scores = np.matmul(qh, kh.transpose(0, 2, 1))                    # [QH, T, T]
    future = np.triu(np.ones((tokens, tokens), dtype=bool), k=1)
    scores = np.where(future[None, :, :], np.float32(-np.inf), scores)
    maximum = scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores - maximum).astype(np.float32)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    out = np.matmul(weights, vh)                                     # [QH, T, D]
    return to_bf16(out.transpose(1, 0, 2))


def head_rmsnorm(x: np.ndarray, gain: np.ndarray | None) -> np.ndarray:
    return rmsnorm_bf16(x, gain)


def combine_token(ids, weights, outputs) -> np.ndarray:
    """FP32 weight * BF16 value rounded BF16, added BF16 in ascending expert id."""
    accumulator = np.zeros(outputs[0].shape, dtype=np.float32)
    for expert_id in sorted(range(len(ids)), key=lambda slot: int(ids[slot])):
        term = to_bf16(f32(weights[expert_id]) * outputs[expert_id].astype(np.float32))
        accumulator = to_bf16(accumulator + term)
    return accumulator


# ---------------------------------------------------------------- artifact and source access

class Shards:
    def __init__(self, checkpoint: Path) -> None:
        self.checkpoint = checkpoint
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
        self.weight_map = {name: checkpoint / file for name, file in index["weight_map"].items()}
        self._open: dict[Path, object] = {}

    def shard(self, path: Path):
        if path not in self._open:
            self._open[path] = safe_open(str(path), framework="pt", device="cpu")
        return self._open[path]

    def tensor(self, name: str):
        return self.shard(self.weight_map[name]).get_tensor(name)

    def slice(self, name: str, begin: int, end: int):
        return self.shard(self.weight_map[name]).get_slice(name)[begin:end]

    def close(self) -> None:
        self._open.clear()


class Bank:
    """The pinned q4_g64 expert bank, decoded by the instrument per selected expert."""

    def __init__(self, artifact: Artifact, layer: int) -> None:
        self.artifact = artifact
        self.layer = layer
        binding = artifact.directory.bindings[f"text/layers/{layer}/experts"]
        self.object_id = binding["object"]
        obj = artifact.object(self.object_id)
        if obj.layout != BANK_LAYOUT:
            raise ValueError(f"{self.object_id}: not a {BANK_LAYOUT} bank")
        self.contract = expert_bank_contract(obj.format, obj.shape)
        self.payload = artifact.read_object(self.object_id)

    def expert(self, expert: int):
        contract = self.contract
        base = contract.record_offset(expert)
        matrices = []
        for offset, bytes_, shape in (
            (contract.gate_offset, contract.gate.payload_bytes,
             (contract.intermediate, contract.hidden)),
            (contract.up_offset, contract.gate.payload_bytes,  # up shares gate's [I,H] shape
             (contract.intermediate, contract.hidden)),
            (contract.down_offset, contract.down.payload_bytes,
             (contract.hidden, contract.intermediate)),
        ):
            scales, codes = decode_row_split_codes(
                memoryview(self.payload)[base + offset:base + offset + bytes_],
                contract.format, shape)
            matrices.append((codes.numpy().astype(np.int64), scales.numpy().astype(np.float32)))
        return matrices

    def release(self) -> None:
        self.payload = b""


def source_matrix(source: Shards, name: str) -> np.ndarray:
    return source.tensor(name).to(torch.float32).numpy()


def source_scalar(source: Shards, name: str) -> np.float32:
    return np.float32(source.tensor(name).to(torch.float32).item())


def source_config(checkpoint: Path) -> dict:
    return json.loads((checkpoint / "config.json").read_text())["text_config"]


# ---------------------------------------------------------------- one full forward

def forward(checkpoint: Path, artifact: Artifact, tokens: list[int], out_dir: Path,
            stage_dir: Path | None, layers: list[int], capture_stages: bool = False,
            restart_stage_dir: Path | None = None, restart_layer: int | None = None) -> dict:
    config = source_config(checkpoint)
    assert config["hidden_size"] == HIDDEN and config["enable_moe_block"]
    layer_types = config["layer_types"]
    source = Shards(checkpoint)
    perm = prope_perm(GLOBAL_DIM, 0.25).numpy().astype(np.int64)
    inverse = np.argsort(perm)
    positions = np.arange(len(tokens), dtype=np.int32)

    # Embedding: BF16 row * BF16(sqrt(H)), a BF16 product (the native gather-with-scale).
    embed = source.tensor(PREFIX + "embed_tokens.weight")
    scale = to_bf16(np.array([np.sqrt(HIDDEN)], dtype=np.float32))[0]  # bf16(sqrt(H))
    hidden = to_bf16(embed[torch.tensor(tokens, dtype=torch.long)].to(torch.float32).numpy()
                     * scale)
    del embed
    gc.collect()

    inv_sliding = rope_inv_freq(False)
    inv_global = rope_inv_freq(True)

    layer_hidden = []
    report = {
        "kind": "gemma4-26b-native-cpu-instrument",
        "instrument": "independent python/numpy/torch, exact own A16 group fold",
        "tokens": tokens,
        "processed_positions": list(range(len(tokens))),
        "layers": {},
        "config": {k: config[k] for k in ("hidden_size", "num_hidden_layers", "num_experts",
                                          "top_k_experts", "moe_intermediate_size", "layer_types")},
    }
    stage_names = ("input", "input_norm", "qkv_projection", "q_norm_rope", "attention", "o_proj",
                   "post_attention_residual", "pre_ffn_norm", "router_normalized", "router_logits",
                   "router_ids", "router_weights", "expert_input", "dense_gate", "dense_up",
                   "dense_middle", "dense_out", "h1", "expert_outputs", "moe_out", "h2", "mixed",
                   "final_norm", "output")
    if capture_stages:
        stages_dir = out_dir / "stages"
        stages_dir.mkdir(parents=True, exist_ok=True)

    def store_stage(layer: int, name: str, value: np.ndarray) -> None:
        if capture_stages:
            np.ascontiguousarray(value.astype(np.float32)).tofile(
                stages_dir / f"instrument_layer{layer}_{name}_full.f32")

    for layer in layers:
        if restart_stage_dir is not None and restart_layer is not None and layer == restart_layer:
            # Same-input local budget: start this layer from the captured native input.
            raw = np.fromfile(restart_stage_dir / f"native_layer{layer}_input_full.f32",
                              dtype=np.float32)
            if raw.size != len(tokens) * HIDDEN:
                raise ValueError("restart input stage is not [tokens, hidden]")
            hidden = raw.reshape(len(tokens), HIDDEN).copy()
        global_layer = layer_types[layer] == "full_attention"
        head_dim = GLOBAL_DIM if global_layer else SLIDING_DIM
        rotary_dim = GLOBAL_ROTARY if global_layer else SLIDING_DIM
        inv_freq = inv_global if global_layer else inv_sliding
        prefix = f"{PREFIX}layers.{layer}."
        w = lambda name: source_matrix(source, prefix + name)  # noqa: E731

        input_hidden = hidden
        store_stage(layer, "input", input_hidden)
        normed = rmsnorm_bf16(input_hidden, w("input_layernorm.weight"))
        store_stage(layer, "input_norm", normed)

        q_raw = linear_bf16(normed, w("self_attn.q_proj.weight")).reshape(len(tokens), Q_HEADS,
                                                                          head_dim)
        kv_heads = GLOBAL_KV_HEADS if global_layer else KV_HEADS
        k_raw = linear_bf16(normed, w("self_attn.k_proj.weight")).reshape(len(tokens), kv_heads,
                                                                         head_dim)
        if global_layer:
            v_raw = k_raw
        else:
            v_raw = linear_bf16(normed, w("self_attn.v_proj.weight")).reshape(len(tokens), kv_heads,
                                                                              head_dim)
        q = head_rmsnorm(q_raw, w("self_attn.q_norm.weight"))
        k = head_rmsnorm(k_raw, w("self_attn.k_norm.weight"))
        v = head_rmsnorm(v_raw, None)
        if global_layer:
            q = q[..., perm]
            k = k[..., perm]
            v = v[..., perm]
        q_rope = rope(q, positions, inv_freq, rotary_dim)
        k_rope = rope(k, positions, inv_freq, rotary_dim)
        if global_layer:
            # The captured global qkv_projection is in the prope head order; the raw source-order
            # projections are permuted for the stage only (the arithmetic above already permutes q/k).
            qkv_stage = np.concatenate((q_raw[..., perm].reshape(len(tokens), -1),
                                        k_raw[..., perm].reshape(len(tokens), -1)), axis=1)
        else:
            qkv_stage = np.concatenate((q_raw.reshape(len(tokens), -1),
                                        k_raw.reshape(len(tokens), -1),
                                        v_raw.reshape(len(tokens), -1)), axis=1)
        store_stage(layer, "qkv_projection", qkv_stage)
        store_stage(layer, "q_norm_rope", q_rope.reshape(-1))
        attention = causal_attention(q_rope, k_rope, v, Q_HEADS // kv_heads)
        if global_layer:
            attention = attention[:, :, inverse]
        store_stage(layer, "attention",
                    (attention[..., perm] if global_layer else attention).reshape(-1))
        projected = linear_bf16(attention.reshape(len(tokens), Q_HEADS * head_dim),
                                w("self_attn.o_proj.weight"))
        store_stage(layer, "o_proj", projected)
        post_attn = rmsnorm_bf16(projected, w("post_attention_layernorm.weight"))
        residual = to_bf16(input_hidden + post_attn)
        store_stage(layer, "post_attention_residual", residual)

        # Router (unweighted norm, two BF16 scale multiplies, BF16 logits, FP32 softmax).
        query = router_query(residual, w("router.scale"))
        router_logits = linear_bf16(query, w("router.proj.weight"))
        store_stage(layer, "router_normalized", query.reshape(-1))
        store_stage(layer, "router_logits", router_logits.reshape(-1))
        ids = np.empty((len(tokens), TOP_K), dtype=np.int32)
        weights = np.empty((len(tokens), TOP_K), dtype=np.float32)
        per_expert = w("router.per_expert_scale").reshape(-1)
        for token in range(len(tokens)):
            probabilities = np.exp(router_logits[token] - router_logits[token].max()).astype(
                np.float32)
            probabilities = probabilities / probabilities.sum(dtype=np.float32)
            remaining = list(range(EXPERTS))
            selected = []
            for _ in range(TOP_K):
                best = max(remaining, key=lambda e: (float(probabilities[e]), -e))
                remaining.remove(best)
                selected.append(best)
            chosen = np.array(selected, dtype=np.int32)
            total = f32(0.0)
            for slot in range(TOP_K):
                total = f32(total + probabilities[chosen[slot]])
            ids[token] = chosen
            for slot in range(TOP_K):
                weights[token, slot] = f32(probabilities[chosen[slot]] / total) * per_expert[
                    chosen[slot]]
            if capture_stages:
                pass
        store_stage(layer, "router_ids", ids.reshape(-1).astype(np.float32))
        store_stage(layer, "router_weights", weights.reshape(-1))

        pre_ffn = rmsnorm_bf16(residual, w("pre_feedforward_layernorm.weight"))
        expert_input = rmsnorm_bf16(residual, w("pre_feedforward_layernorm_2.weight"))
        store_stage(layer, "pre_ffn_norm", pre_ffn)
        store_stage(layer, "expert_input", expert_input)

        # Dense GeGLU branch.
        dense_gate = linear_bf16(pre_ffn, w("mlp.gate_proj.weight"))
        dense_up = linear_bf16(pre_ffn, w("mlp.up_proj.weight"))
        dense_middle = geglu_bf16(dense_gate, dense_up)
        dense_out = linear_bf16(dense_middle, w("mlp.down_proj.weight"))
        store_stage(layer, "dense_gate", dense_gate)
        store_stage(layer, "dense_up", dense_up)
        store_stage(layer, "dense_middle", dense_middle)
        store_stage(layer, "dense_out", dense_out)

        # Experts: decode each selected expert once, exact A16 group fold.
        bank = Bank(artifact, layer)
        expert_outputs = np.zeros((len(tokens), TOP_K, HIDDEN), dtype=np.float32)
        slots_by_expert: dict[int, list[tuple[int, int]]] = {}
        for token in range(len(tokens)):
            for slot in range(TOP_K):
                slots_by_expert.setdefault(int(ids[token, slot]), []).append((token, slot))
        for expert_id in sorted(slots_by_expert):
            targets = slots_by_expert[expert_id]
            rows = np.array([token for token, _ in targets], dtype=np.int64)
            activation = expert_input[rows]
            matrices = bank.expert(expert_id)
            (gate_codes, gate_scales), (up_codes, up_scales), (down_codes, down_scales) = matrices
            gate = exact_fold(activation, gate_codes, gate_scales)
            up = exact_fold(activation, up_codes, up_scales)
            middle = geglu_bf16(gate, up)
            output = exact_fold(middle, down_codes, down_scales)
            for row_index, (token, slot) in enumerate(targets):
                expert_outputs[token, slot] = output[row_index]
        bank.release()
        del bank
        store_stage(layer, "expert_outputs", expert_outputs.reshape(-1))
        moe_out = np.stack([
            combine_token(ids[token], weights[token], expert_outputs[token])
            for token in range(len(tokens))
        ])
        store_stage(layer, "moe_out", moe_out)
        h1 = rmsnorm_bf16(dense_out, w("post_feedforward_layernorm_1.weight"))
        h2 = rmsnorm_bf16(moe_out, w("post_feedforward_layernorm_2.weight"))
        mixed = to_bf16(h1 + h2)
        final_norm = rmsnorm_bf16(mixed, w("post_feedforward_layernorm.weight"))
        summed = to_bf16(residual + final_norm)
        hidden = to_bf16(summed * source_scalar(source, prefix + "layer_scalar"))
        store_stage(layer, "h1", h1)
        store_stage(layer, "h2", h2)
        store_stage(layer, "mixed", mixed)
        store_stage(layer, "final_norm", final_norm)
        store_stage(layer, "output", hidden)

        layer_hidden.append(hidden[-1].copy())  # processed position n-2 == len(tokens)-1
        record = {"layer_type": layer_types[layer], "router_ids": ids.tolist(),
                  "router_slot_weights": weights.tolist()}
        if stage_dir is not None:
            record["stages"] = compare_stages(stage_dir, layer, out_dir, stage_names)
        report["layers"][str(layer)] = record
        del w
        gc.collect()

    # Final norm, head, softcap. Head is the tied embedding table, read in chunks.
    final_weight = source_matrix(source, PREFIX + "norm.weight")
    normed = rmsnorm_bf16(hidden, final_weight)
    logits = np.empty((len(tokens), VOCAB), dtype=np.float32)
    for begin in range(0, VOCAB, 32768):
        end = min(begin + 32768, VOCAB)
        head = source.slice(PREFIX + "embed_tokens.weight", begin, end).to(
            torch.float32).numpy()
        logits[:, begin:end] = linear_bf16(normed, head)
    inv_cap = f32(1.0) / f32(SOFTCAP)
    logits = to_bf16(f32(SOFTCAP) * np.tanh(logits * inv_cap))
    report["logits"] = logits
    report["hidden"] = hidden
    report["layer_hidden"] = layer_hidden
    return report


def read_stage(stage_dir: Path, layer: int, name: str) -> np.ndarray:
    return np.fromfile(stage_dir / f"native_layer{layer}_{name}_full.f32", dtype=np.float32)


def compare_stages(stage_dir: Path, layer: int, out_dir: Path,
                   names) -> dict:
    """Compare the instrument's captured stage columns with the native one-round capture."""
    from pathlib import Path  # noqa: F401
    result = {}
    inst_dir = out_dir / "stages"
    for name in names:
        native = read_stage(stage_dir, layer, name)
        instrument_path = inst_dir / f"instrument_layer{layer}_{name}_full.f32"
        if not instrument_path.exists():
            continue
        instrument = np.fromfile(instrument_path, dtype=np.float32)
        if name == "router_ids":
            native = native.astype(np.int64).reshape(-1, TOP_K)
            instrument = instrument.astype(np.int64).reshape(-1, TOP_K)
            result[name] = {"order_equal": bool(np.array_equal(native, instrument)),
                            "set_equal": bool(all(set(a) == set(b) for a, b in zip(native,
                                                                                    instrument)))}
            continue
        if name == "expert_outputs":
            native_ids_path = stage_dir / f"native_layer{layer}_router_ids_full.f32"
            instrument_ids_path = inst_dir / f"instrument_layer{layer}_router_ids_full.f32"
            native_ids = np.fromfile(native_ids_path, dtype=np.float32).astype(np.int64).reshape(
                -1, TOP_K)
            instrument_ids = np.fromfile(instrument_ids_path, dtype=np.float32).astype(
                np.int64).reshape(-1, TOP_K)
            native_experts = native.reshape(-1, TOP_K, HIDDEN)
            instrument_experts = instrument.reshape(-1, TOP_K, HIDDEN)
            errors = []
            missing = 0
            for token in range(native_ids.shape[0]):
                native_map = {int(native_ids[token, s]): native_experts[token, s]
                              for s in range(TOP_K)}
                instrument_map = {int(instrument_ids[token, s]): instrument_experts[token, s]
                                  for s in range(TOP_K)}
                for expert_id in sorted(set(native_map) & set(instrument_map)):
                    errors.append(rel_l2(instrument_map[expert_id], native_map[expert_id]))
                missing += len(set(native_map) ^ set(instrument_map))
            result[name] = {"by_expert_id_max_rel_l2": float(max(errors)) if errors else 0.0,
                            "missing_expert_slots": int(missing)}
            continue
        if native.size != instrument.size:
            result[name] = {"size_mismatch": [int(native.size), int(instrument.size)]}
            continue
        n = native.astype(np.float64)
        v = instrument.astype(np.float64)
        result[name] = {
            "rel_l2": float(np.linalg.norm(n - v) / max(1e-30, np.linalg.norm(n))),
            "max_abs": float(np.max(np.abs(n - v))),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path,
                        help="native one-round full-column capture to compare against")
    parser.add_argument("--native-dir", type=Path,
                        help="retained native-one capture (hidden.f32/logits.f32)")
    parser.add_argument("--layers", default="0-29")
    parser.add_argument("--tokens", default="818,5279,529,7001,563,9079,236761")
    parser.add_argument("--no-stages", action="store_true")
    parser.add_argument("--restart-stage-dir", type=Path)
    parser.add_argument("--restart-layer", type=int)
    args = parser.parse_args()

    layers = []
    for part in args.layers.split(","):
        if "-" in part:
            begin, end = part.split("-")
            layers.extend(range(int(begin), int(end) + 1))
        elif part:
            layers.append(int(part))
    tokens = [int(t) for t in args.tokens.split(",")]

    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    artifact = Artifact.open(args.artifact)
    try:
        report = forward(args.checkpoint, artifact, tokens, args.out, args.stage_dir, layers,
                         capture_stages=not args.no_stages,
                         restart_stage_dir=args.restart_stage_dir,
                         restart_layer=args.restart_layer)
    finally:
        artifact.close()

    logits = report.pop("logits")
    report.pop("hidden", None)
    hidden = np.stack(report.pop("layer_hidden")).astype(np.float32)  # [layers][hidden] at pos n-2
    np.ascontiguousarray(hidden).tofile(args.out / "instrument_hidden.f32")
    np.ascontiguousarray(logits.astype(np.float32)).tofile(args.out / "instrument_logits.f32")

    summary = {"kind": report["kind"], "tokens": tokens, "layers": len(layers),
               "instrument_hidden_rel_l2": None, "instrument_logits_rel_l2": None}
    if args.native_dir is not None:
        native_hidden = np.fromfile(args.native_dir / "hidden.f32", dtype=np.float32).reshape(
            hidden.shape)
        native_logits = np.fromfile(args.native_dir / "logits.f32", dtype=np.float32).reshape(
            logits.shape)
        hidden_rel = [float(np.linalg.norm(native_hidden[i] - hidden[i]) /
                            max(1e-30, np.linalg.norm(native_hidden[i])))
                      for i in range(min(native_hidden.shape[0], hidden.shape[0]))]
        logits_rel = [float(np.linalg.norm(native_logits[p] - logits[p]) /
                            max(1e-30, np.linalg.norm(native_logits[p])))
                      for p in range(logits.shape[0])]
        summary["instrument_hidden_rel_l2"] = hidden_rel
        summary["instrument_logits_rel_l2"] = logits_rel
        report["hidden_rel_l2"] = hidden_rel
        report["logits_rel_l2"] = logits_rel
    report["summary"] = summary
    (args.out / "instrument_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
