#!/usr/bin/env python3
"""Bounded real-checkpoint HF trace of one Google Gemma 4 26B-A4B MoE block.

This script reads only layer 0 tensors and the routed experts selected by the real checkpoint's
router from the immutable Google checkpoint. It never constructs a model, never loads the whole
checkpoint, and never copies the 49.9 GB shard. The HF modules/ops (transformers 5.15.1,
modeling_gemma4.py SHA-256 4f874549...) are the independent oracle for the adopted tensor
boundaries:

  * Gemma4RMSNorm applies `weight` directly (not 1 + weight) and returns BF16 for BF16 input;
  * the router's no-scale norm, both scale multiplies and the projection are BF16 tensors;
  * the expert products are BF16 and index_add_ed into BF16 in ascending expert-id order;
  * h1 + h2, residual + final_norm and the layer-scalar multiply are BF16 tensor roundings.

Two represented-weight arms are compared:
  * `repr_fp32` decodes the packed RowSplit bank to exactly the FP32 dequantized weights the
    native A16 kernel consumes (same values both sides, independent reduction order);
  * `repr_bf16` rounds those represented weights to BF16, the closest HF-module analogue.
The `source` arm uses the checkpoint's own BF16 expert weights, so its distance to the represented
arms measures weight quantization rather than a kernel error.

Usage:
  python gemma4_26b_hf_block_trace.py --checkpoint DIR --output DIR \
      --reference-exe build-local-main/tests/Release/infernix_gemma4_moe_reference_test.exe
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

ENGINE_ROOT = Path(__file__).resolve().parents[3]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from tools.artifact.codecs.row_split import dequantize_row_split  # noqa: E402
from tools.artifact.layouts import row_split_geometry  # noqa: E402
from tools.convert.gemma4_experts import (  # noqa: E402
    _encode_matrix,
    expert_bank_contract,
    verify_expert_bank,
)

from transformers import __version__ as transformers_version  # noqa: E402
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig  # noqa: E402
from transformers.models.gemma4.modeling_gemma4 import (  # noqa: E402
    Gemma4RMSNorm,
    Gemma4TextMLP,
    Gemma4TextRouter,
)

MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
SHARDS = {
    "model-00001-of-00002.safetensors": (
        49907246508,
        "1127684971bbca40465435a5cad69d67ad603bf5e61c6dfd5561fae4a3bcfdb3",
    ),
    "model-00002-of-00002.safetensors": (
        1704763408,
        "aab47033e1e8a492ef8e581efae1cf36478d0433567e7729b3c1728bc8970db7",
    ),
}
EXPECTED_TENSOR_NAMES = {
    "embed": "model.language_model.embed_tokens.weight",
    "dense_gate": "model.language_model.layers.0.mlp.gate_proj.weight",
    "dense_up": "model.language_model.layers.0.mlp.up_proj.weight",
    "dense_down": "model.language_model.layers.0.mlp.down_proj.weight",
    "pre_ffn_norm": "model.language_model.layers.0.pre_feedforward_layernorm.weight",
    "post_ffn_norm_1": "model.language_model.layers.0.post_feedforward_layernorm_1.weight",
    "pre_ffn_norm_2": "model.language_model.layers.0.pre_feedforward_layernorm_2.weight",
    "post_ffn_norm_2": "model.language_model.layers.0.post_feedforward_layernorm_2.weight",
    "post_ffn_norm": "model.language_model.layers.0.post_feedforward_layernorm.weight",
    "router_proj": "model.language_model.layers.0.router.proj.weight",
    "router_scale": "model.language_model.layers.0.router.scale",
    "per_expert_scale": "model.language_model.layers.0.router.per_expert_scale",
    "layer_scalar": "model.language_model.layers.0.layer_scalar",
    "gate_up": "model.language_model.layers.0.experts.gate_up_proj",
    "down": "model.language_model.layers.0.experts.down_proj",
}
FORMAT = "q4_g64_fp16"
TOKEN_IDS = (2028, 1000)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def words(tensor: torch.Tensor) -> np.ndarray:
    return tensor.contiguous().view(torch.int16).numpy().view(np.uint16).copy()


def tensor_hash(tensor: torch.Tensor) -> str:
    return sha256_bytes(tensor.contiguous().view(torch.uint8).numpy().tobytes())


def write_words(path: Path, tensor: torch.Tensor) -> None:
    np.ascontiguousarray(words(tensor)).tofile(path)


def write_f32(path: Path, tensor: torch.Tensor | np.ndarray) -> None:
    values = tensor.detach().cpu().float().numpy() if isinstance(tensor, torch.Tensor) else tensor
    np.ascontiguousarray(values, dtype=np.float32).tofile(path)


def write_u32(path: Path, tensor: torch.Tensor) -> None:
    values = tensor.detach().cpu().to(torch.int64).numpy().astype(np.uint32)
    np.ascontiguousarray(values).tofile(path)


class Checkpoint:
    def __init__(self, directory: Path):
        self.directory = directory
        self.index = json.loads((directory / "model.safetensors.index.json").read_text())
        self.config = json.loads((directory / "config.json").read_text())
        self.text = self.config["text_config"]
        self.hidden = int(self.text["hidden_size"])
        self.experts = int(self.text["num_experts"])
        self.intermediate = int(self.text["moe_intermediate_size"])
        self.dense = int(self.text["intermediate_size"])
        self.eps = float(self.text["rms_norm_eps"])
        self.weight_map = self.index["weight_map"]
        self._shards: dict[str, object] = {}

    def shard(self, path: Path):
        key = str(path)
        if key not in self._shards:
            self._shards[key] = safe_open(str(path), framework="pt", device="cpu")
        return self._shards[key]

    def tensor(self, name: str) -> torch.Tensor:
        return self.shard(self.directory / self.weight_map[name]).get_tensor(name)

    def expert_slice(self, name: str, expert: int) -> torch.Tensor:
        return self.shard(self.directory / self.weight_map[name]).get_slice(name)[expert]

    def embedding_row(self, token: int) -> torch.Tensor:
        name = EXPECTED_TENSOR_NAMES["embed"]
        return self.shard(self.directory / self.weight_map[name]).get_slice(name)[token]

    def close(self) -> None:
        self._shards.clear()


def make_norm(hidden: int, eps: float, weight: torch.Tensor) -> Gemma4RMSNorm:
    norm = Gemma4RMSNorm(hidden, eps=eps).to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(weight.to(torch.bfloat16))
    norm.eval()
    return norm


def make_modules(checkpoint: Checkpoint, tensors: dict[str, torch.Tensor]):
    config = Gemma4TextConfig(**checkpoint.text)
    mlp = Gemma4TextMLP(config, 0).to(torch.bfloat16).eval()
    with torch.no_grad():
        mlp.gate_proj.weight.copy_(tensors["dense_gate"])
        mlp.up_proj.weight.copy_(tensors["dense_up"])
        mlp.down_proj.weight.copy_(tensors["dense_down"])
    router = Gemma4TextRouter(config).to(torch.bfloat16).eval()
    with torch.no_grad():
        router.proj.weight.copy_(tensors["router_proj"])
        router.scale.copy_(tensors["router_scale"])
        router.per_expert_scale.copy_(tensors["per_expert_scale"])
    norms = {
        "pre": make_norm(checkpoint.hidden, checkpoint.eps, tensors["pre_ffn_norm"]),
        "post_1": make_norm(checkpoint.hidden, checkpoint.eps, tensors["post_ffn_norm_1"]),
        "pre_2": make_norm(checkpoint.hidden, checkpoint.eps, tensors["pre_ffn_norm_2"]),
        "post_2": make_norm(checkpoint.hidden, checkpoint.eps, tensors["post_ffn_norm_2"]),
        "post": make_norm(checkpoint.hidden, checkpoint.eps, tensors["post_ffn_norm"]),
    }
    return config, mlp, router, norms


@torch.no_grad()
def dense_branch(mlp: Gemma4TextMLP, pre: torch.Tensor):
    captured: dict[str, torch.Tensor] = {}
    handles = [
        mlp.gate_proj.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("gate", out)),
        mlp.up_proj.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("up", out)),
    ]
    try:
        dense_out = mlp(pre.reshape(1, -1))[0]
    finally:
        for handle in handles:
            handle.remove()
    gate = captured["gate"]
    up = captured["up"]
    middle = mlp.act_fn(gate) * up
    return gate[0], up[0], middle[0], dense_out


@torch.no_grad()
def router_forward(router: Gemma4TextRouter, residual: torch.Tensor):
    captured: dict[str, torch.Tensor] = {}
    handles = [
        router.norm.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("norm", out)),
        router.proj.register_forward_hook(
            lambda _m, inp, out: captured.__setitem__("q", inp[0])),
        router.proj.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("logits", out)),
    ]
    try:
        probabilities, weights, ids = router(residual.reshape(1, -1))
    finally:
        for handle in handles:
            handle.remove()
    return (
        captured["norm"][0],
        captured["q"][0],
        captured["logits"][0],
        probabilities[0],
        weights[0],
        ids[0],
    )


@torch.no_grad()
def experts_forward(
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    gate_up: dict[int, torch.Tensor],
    down: dict[int, torch.Tensor],
    act_fn,
    floating: str,
) -> torch.Tensor:
    """The body of Gemma4TextExperts.forward over the selected real experts.

    HF's index_add_ order is ascending expert id; each contribution is converted to the BF16
    accumulator dtype first. `floating` selects source/repr-BF16 expert weights (BF16 linear) or
    the exact FP32 dequantized represented weights (same values as the native A16 kernel).
    """
    if hidden.dim() == 1:
        hidden = hidden.reshape(1, -1)
    final = torch.zeros_like(hidden)
    zero_index = torch.zeros(1, dtype=torch.long)
    for expert in sorted({int(value) for value in ids.tolist()}):
        positions = (ids == expert).nonzero(as_tuple=False).flatten().tolist()
        for position in positions:
            current = hidden
            if floating == "fp32":
                # Same declared BF16 storage boundaries as the native expert, with the exact
                # FP32 dequantized represented weights: gate/up output BF16, GeGLU BF16,
                # down output BF16.
                gate_up_out = torch.nn.functional.linear(current.float(), gate_up[expert]).to(
                    torch.bfloat16)
                gate, up = gate_up_out.chunk(2, dim=-1)
                middle = act_fn(gate) * up
                output = torch.nn.functional.linear(middle.float(), down[expert]).to(
                    torch.bfloat16)
            else:
                gate_up_out = torch.nn.functional.linear(current, gate_up[expert])
                gate, up = gate_up_out.chunk(2, dim=-1)
                middle = act_fn(gate) * up
                output = torch.nn.functional.linear(middle, down[expert])
            output = output * weights[position]
            final.index_add_(0, zero_index, output.to(final.dtype))
    return final


@torch.no_grad()
def block_trace(checkpoint, tensors, mlp, router, norms, residual, expert_weights, act_fn):
    pre = norms["pre"](residual.reshape(1, -1))[0]
    dense_gate, dense_up, dense_middle, dense_out = dense_branch(mlp, pre)
    h1 = norms["post_1"](dense_out.reshape(1, -1))[0]

    normed, query, logits, probabilities, weights, ids = router_forward(router, residual)
    expert_input = norms["pre_2"](residual.reshape(1, -1))[0]

    results = {}
    for arm in ("fp32", "bf16", "source"):
        gate_up, down = expert_weights[arm]
        moe = experts_forward(expert_input.reshape(1, -1), ids, weights, gate_up, down,
                              act_fn, arm)[0]
        h2 = norms["post_2"](moe.reshape(1, -1))[0]
        mixed = h1 + h2  # BF16 tensor add
        final_norm = norms["post"](mixed.reshape(1, -1))[0]
        summed = residual + final_norm  # BF16 tensor add before layer_scalar
        out = summed * tensors["layer_scalar"][0]  # BF16 multiply
        results[arm] = {
            "moe": moe,
            "h2": h2,
            "mixed": mixed,
            "final_norm": final_norm,
            "out": out,
        }
    return {
        "normed": normed,
        "query": query,
        "logits": logits,
        "probabilities": probabilities,
        "weights": weights,
        "ids": ids,
        "dense_gate": dense_gate,
        "dense_up": dense_up,
        "dense_middle": dense_middle,
        "dense_out": dense_out,
        "h1": h1,
        "arms": results,
    }


def decode_represented(checkpoint, bank: bytes, contract, expert: int):
    base = contract.record_offset(expert)
    gate = dequantize_row_split(
        memoryview(bank)[base + contract.gate_offset : base + contract.gate_offset + contract.gate.payload_bytes],
        FORMAT, (checkpoint.intermediate, checkpoint.hidden), dtype=torch.float32)
    up = dequantize_row_split(
        memoryview(bank)[base + contract.up_offset : base + contract.up_offset + contract.gate.payload_bytes],
        FORMAT, (checkpoint.intermediate, checkpoint.hidden), dtype=torch.float32)
    down = dequantize_row_split(
        memoryview(bank)[base + contract.down_offset : base + contract.down_offset + contract.down.payload_bytes],
        FORMAT, (checkpoint.hidden, checkpoint.intermediate), dtype=torch.float32)
    return gate, up, down


def build_bank(checkpoint, contract, selected, source_slices):
    bank = bytearray(contract.layer_bytes)
    for expert in selected:
        gate_up, down = source_slices[expert]
        gate = gate_up[: checkpoint.intermediate].to(torch.float32)
        up = gate_up[checkpoint.intermediate :].to(torch.float32)
        matrix = down.to(torch.float32)
        for offset, values, shape in (
            (contract.gate_offset, gate, (checkpoint.intermediate, checkpoint.hidden)),
            (contract.up_offset, up, (checkpoint.intermediate, checkpoint.hidden)),
            (contract.down_offset, matrix, (checkpoint.hidden, checkpoint.intermediate)),
        ):
            part = _encode_matrix(values, FORMAT, "cpu")
            expected_bytes = row_split_geometry(FORMAT, shape).payload_bytes
            if len(part) != expected_bytes:
                raise AssertionError(f"encoded expert {expert} matrix has {len(part)} bytes")
            base = contract.record_offset(expert) + offset
            bank[base : base + len(part)] = part
    return bytes(bank)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-exe", type=Path, required=True)
    parser.add_argument("--verify-shards", action="store_true",
                        help="re-hash the 49.9 GB shards (slow; the pins are verified from the receipt otherwise)")
    args = parser.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(1)
    checkpoint = Checkpoint(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    shard_receipt = {}
    for name, (expected_size, expected_hash) in SHARDS.items():
        path = args.checkpoint / name
        size = path.stat().st_size
        if size != expected_size:
            raise SystemExit(f"{name}: size {size} != pinned {expected_size}")
        actual_hash = sha256_file(path) if args.verify_shards else expected_hash
        if args.verify_shards and actual_hash != expected_hash:
            raise SystemExit(f"{name}: SHA-256 {actual_hash} != pinned {expected_hash}")
        shard_receipt[name] = {"bytes": size, "sha256": actual_hash,
                               "hash_verified_this_run": args.verify_shards}

    names = EXPECTED_TENSOR_NAMES
    tensors = {key: checkpoint.tensor(name) for key, name in names.items() if key not in ("gate_up", "down", "embed")}
    embed_row = checkpoint.embedding_row(TOKEN_IDS[0])
    embed_scale = torch.tensor(math.sqrt(checkpoint.hidden), dtype=torch.bfloat16)
    residuals = {}
    for token in TOKEN_IDS:
        row = embed_row if token == TOKEN_IDS[0] else checkpoint.embedding_row(token)
        residuals[token] = (row * embed_scale).to(torch.bfloat16)

    config, mlp, router, norms = make_modules(checkpoint, tensors)
    router_routes = {}
    for token, residual in residuals.items():
        _, query, _logits, probabilities, weights, ids = router_forward(router, residual)
        mask = torch.ones_like(probabilities, dtype=torch.bool)
        mask[ids] = False
        p9 = probabilities[mask].max()
        router_routes[token] = {
            "ids": [int(value) for value in ids.tolist()],
            "weights": [float(value) for value in weights.tolist()],
            "q_sha256": tensor_hash(query),
            "p7_minus_p9": float(probabilities[ids[7]] - p9),
        }

    selected = sorted({0, checkpoint.experts - 1} | {
        int(value) for route in router_routes.values() for value in route["ids"]
    })
    contract = expert_bank_contract(
        FORMAT, (checkpoint.experts, checkpoint.hidden, checkpoint.intermediate))
    source_slices: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    source_hashes: dict[int, dict[str, str]] = {}
    for expert in selected:
        gate_up = checkpoint.expert_slice(names["gate_up"], expert)
        down = checkpoint.expert_slice(names["down"], expert)
        source_slices[expert] = (gate_up, down)
        source_hashes[str(expert)] = {
            "gate_up_sha256": tensor_hash(gate_up),
            "down_sha256": tensor_hash(down),
        }
    bank = build_bank(checkpoint, contract, selected, source_slices)
    verify_started = time.time()
    receipt = verify_expert_bank(bank, contract)
    print(f"bank: {len(bank)} bytes selected={selected} verify={time.time()-verify_started:.2f}s "
          f"receipt={receipt}", file=sys.stderr)
    (args.output / "bank.bin").write_bytes(bank)

    # Source and represented expert weights for the three arms.
    expert_weights = {"source": ({}, {}), "bf16": ({}, {}), "fp32": ({}, {})}
    for expert in selected:
        gate_up_src, down_src = source_slices[expert]
        gate_f32, up_f32, down_f32 = decode_represented(checkpoint, bank, contract, expert)
        gate_up_f32 = torch.cat((gate_f32, up_f32), dim=0).contiguous()
        expert_weights["source"][0][expert] = gate_up_src.to(torch.bfloat16)
        expert_weights["source"][1][expert] = down_src.to(torch.bfloat16)
        expert_weights["bf16"][0][expert] = gate_up_f32.to(torch.bfloat16)
        expert_weights["bf16"][1][expert] = down_f32.to(torch.bfloat16).contiguous()
        expert_weights["fp32"][0][expert] = gate_up_f32
        expert_weights["fp32"][1][expert] = down_f32.contiguous()

    for name in ("dense_gate", "dense_up", "dense_down", "pre_ffn_norm", "post_ffn_norm_1",
                 "pre_ffn_norm_2", "post_ffn_norm_2", "post_ffn_norm", "router_proj",
                 "router_scale", "per_expert_scale"):
        write_words(args.output / f"{name}.u16", tensors[name])

    tensor_receipt = {key: {"name": names[key], "sha256": tensor_hash(value),
                            "dtype": str(value.dtype), "shape": list(value.shape)}
                      for key, value in tensors.items()}
    tensor_receipt["embed_row"] = {
        "token": TOKEN_IDS[0], "sha256": tensor_hash(embed_row), "dtype": str(embed_row.dtype),
        "shape": list(embed_row.shape)}
    tensor_receipt["experts"] = source_hashes
    layer_scalar_bits = int(words(tensors["layer_scalar"])[0])

    cases = []
    for case_index, (token, residual) in enumerate(residuals.items()):
        result = block_trace(checkpoint, tensors, mlp, router, norms, residual,
                             expert_weights, mlp.act_fn)
        prefix = f"case{case_index}"
        write_words(args.output / f"{prefix}_residual.u16", residual)
        ids = result["ids"]
        write_u32(args.output / f"{prefix}_ids.u32", ids)
        write_f32(args.output / f"{prefix}_logits.f32", result["logits"])
        write_f32(args.output / f"{prefix}_probs.f32", result["probabilities"])
        selected_p = result["probabilities"][ids]
        selected_total = selected_p.sum()
        normalized = selected_p / selected_total
        write_f32(args.output / f"{prefix}_p.f32", selected_p)
        write_f32(args.output / f"{prefix}_normalized.f32", normalized)
        write_f32(args.output / f"{prefix}_weights.f32", result["weights"])
        write_f32(args.output / f"{prefix}_q.f32", result["query"])
        for name in ("dense_gate", "dense_up", "dense_middle"):
            write_f32(args.output / f"{prefix}_{name}.f32", result[name])
        for name, value in (("dense", result["dense_out"]), ("h1", result["h1"])):
            write_f32(args.output / f"{prefix}_{name}.f32", value)
        for arm in ("fp32", "bf16", "source"):
            for name in ("moe", "h2", "mixed", "final_norm", "out"):
                suffix = "" if arm == "fp32" else f"_{'reprbf16' if arm == 'bf16' else 'source'}"
                write_f32(args.output / f"{prefix}_{name}{suffix}.f32", result["arms"][arm][name])
        expert_input = norms["pre_2"](residual.reshape(1, -1))[0]
        for slot, expert in enumerate(ids.tolist()):
            gate_up_fp32, down_fp32 = expert_weights["fp32"][0][expert], expert_weights["fp32"][1][expert]
            gate_up_bf16, down_bf16 = expert_weights["bf16"][0][expert], expert_weights["bf16"][1][expert]
            gate_up_src, down_src = expert_weights["source"][0][expert], expert_weights["source"][1][expert]
            single_ids = torch.tensor([expert], dtype=ids.dtype)
            # Raw expert outputs; the block's moe file already carries the router weight.
            single_weights = torch.ones(1, dtype=result["weights"].dtype)
            for suffix, gu, dn, floating in (
                ("reprfp32", gate_up_fp32, down_fp32, "fp32"),
                ("reprbf16", gate_up_bf16, down_bf16, "bf16"),
                ("source", gate_up_src, down_src, "source"),
            ):
                value = experts_forward(expert_input.reshape(1, -1), single_ids, single_weights,
                                        {expert: gu}, {expert: dn}, mlp.act_fn, floating)[0]
                write_f32(args.output /
                          f"{prefix}_expert{slot}_{suffix}.f32", value)
        cases.append({"token": token, "ids": ids.tolist(),
                      "weights": [float(value) for value in result["weights"].tolist()],
                      "residual_sha256": tensor_hash(residual)})
        print(f"case {case_index}: token={token} ids={ids.tolist()}", file=sys.stderr)

    manifest = "\n".join([
        f"experts={checkpoint.experts}",
        f"hidden={checkpoint.hidden}",
        f"intermediate={checkpoint.intermediate}",
        f"dense_intermediate={checkpoint.dense}",
        f"cases={len(cases)}",
        f"group={contract.group_size}",
        f"bits={contract.bits}",
        f"format={FORMAT}",
        f"eps={checkpoint.eps!r}",
        f"layer_scalar={float(tensors['layer_scalar'][0].float()):.17g}",
        f"layer_scalar_bits={layer_scalar_bits}",
        "",
    ])
    (args.output / "manifest.txt").write_text(manifest)

    modeling = Path(sys.modules[Gemma4RMSNorm.__module__].__file__)
    receipt_doc = {
        "kind": "gemma4-26b-a4b-hf-block-trace",
        "date": "2026-12-02",
        "model_revision": MODEL_REVISION,
        "checkpoint": str(args.checkpoint),
        "checkpoint_config_sha256": sha256_file(args.checkpoint / "config.json"),
        "checkpoint_index_sha256": sha256_file(args.checkpoint / "model.safetensors.index.json"),
        "shards": shard_receipt,
        "transformers_version": transformers_version,
        "modeling_gemma4_sha256": sha256_file(modeling),
        "format": FORMAT,
        "selected_experts": selected,
        "token_ids": list(TOKEN_IDS),
        "router_routes": router_routes,
        "bank_bytes": len(bank),
        "bank_sha256": sha256_bytes(bank),
        "tensor_sha256": tensor_receipt,
        "cases": cases,
        "envelopes": {
            "router_q_and_logits_bf16": {"rel_l2": 2.0 ** -7, "norm_max": 0.1,
                "basis": "BF16 storage boundary; independent FP32 norm/GEMM may flip up to one ulp"},
            "router_p_normalized_weights": {"rel_l2": 1e-3, "norm_max": 5e-3,
                "basis": "softmax over BF16-valued logits; one-ulp logit flips propagate to p"},
            "dense_and_h1_bf16": {"rel_l2": 2.0 ** -7, "norm_max": 5e-2,
                "basis": "same BF16 tensor boundary; independent reduction/activation order"},
            "expert_repr_fp32": {"rel_l2": 2.0 ** -7, "norm_max": 0.1,
                "basis": "one BF16 ulp in a projection output amplified through GeGLU and the 704-wide down sum"},
            "post_expert_moe_to_out": {"rel_l2": 2.0 ** -7,
                "basis": "inherits the expert budget; per-element max is not meaningful on normed outliers"},
        },
        "seconds": time.time() - started,
    }
    (args.output / "hf-receipt.json").write_text(json.dumps(receipt_doc, indent=2) + "\n")
    print(json.dumps(receipt_doc, indent=2))
    checkpoint.close()

    completed = subprocess.run([str(args.reference_exe), "--hf-block", str(args.output)])
    receipt_doc["native_returncode"] = completed.returncode
    receipt_doc["total_seconds"] = time.time() - started
    (args.output / "hf-receipt.json").write_text(json.dumps(receipt_doc, indent=2) + "\n")
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
