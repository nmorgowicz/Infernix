"""Independent Hugging Face reference for the converted Google 26B-A4B text artifact.

The reference runs the actual installed ``Gemma4TextDecoderLayer.forward`` (transformers 5.15.1,
the pinned implementation) one layer at a time, loading that layer's source BF16 tensors from the
checkpoint and the routed experts from the artifact's q4_g64 bank dequantized to BF16. Nothing is
held for more than one layer, so the 50 GB checkpoint is never materialized.

Representation boundary (explicit): native A16 expert kernels consume the exact FP32 dequantized
represented weights; this HF arm can only feed BF16 tensor cores/modules, so its experts are the
represented values rounded to BF16. Dense/router/norm/attention tensors are the checkpoint's exact
BF16 words (the artifact stores them unchanged, apart from the documented global prope permutation
which this script avoids by reading them from the source). A difference therefore includes the
FP32-vs-BF16 expert weight representation, not only reduction order. The tolerance is frozen in
this file before the first comparison; it is not a quality threshold.
"""

from __future__ import annotations

import argparse
import gc
import json
from math import prod
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open

from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextConfig,
    Gemma4TextDecoderLayer,
    Gemma4TextRotaryEmbedding,
)

ENGINE_ROOT = Path(__file__).resolve().parents[3]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from tools.artifact.codecs.row_split import dequantize_row_split  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402
from tools.convert.gemma4_experts import expert_bank_contract  # noqa: E402

# Frozen before the first comparison. The native and HF arms differ by the BF16-rounded represented
# expert weights and by reduction order; this is a bring-up envelope, not a quality claim.
HIDDEN_REL_L2_MAX = 2.0 ** -6
LOGITS_REL_L2_MAX = 2.0 ** -6
PREFIX = "model.language_model."
BANK_LAYOUT = "gemma4_expert_rs_k64_v1"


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

    def tensor(self, name: str) -> torch.Tensor:
        return self.shard(self.weight_map[name]).get_tensor(name)

    def close(self) -> None:
        self._open.clear()


def artifact_tensor(artifact: Artifact, name: str, cache: dict) -> torch.Tensor:
    binding = artifact.directory.bindings[name]
    if "object" in binding:
        parts = [(binding["object"], 0, None)]
    else:
        parts = []
        for part in binding["parts"]:
            begin, end = part["range"]
            parts.append((part["object"], begin, end))
    chunks = []
    for object_id, begin, end in parts:
        obj = artifact.object(object_id)
        if object_id not in cache:
            cache[object_id] = artifact.read_object(object_id)
        width = prod(obj.shape[1:]) if len(obj.shape) > 1 else 1
        start = begin * width if begin else 0
        stop = (end * width) if end is not None else obj.bytes
        chunks.append(cache[object_id][start:stop])
    raw = b"".join(chunks)
    obj = artifact.object(parts[0][0])
    if obj.format == "bf16":
        return torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16)
    if obj.format == "fp32":
        return torch.frombuffer(bytearray(raw), dtype=torch.float32)
    raise ValueError(f"{name}: unsupported direct format {obj.format}")


def bank_to_bf16(artifact: Artifact, layer: int, cache: dict) -> tuple[torch.Tensor, torch.Tensor]:
    binding = artifact.directory.bindings[f"text/layers/{layer}/experts"]
    object_id = binding["object"]
    obj = artifact.object(object_id)
    if obj.layout != BANK_LAYOUT:
        raise ValueError(f"{object_id}: not an expert bank")
    contract = expert_bank_contract(obj.format, obj.shape)
    if object_id not in cache:
        cache[object_id] = artifact.read_object(object_id)
    payload = cache[object_id]
    gate_up = torch.empty(
        (contract.experts, 2 * contract.intermediate, contract.hidden), dtype=torch.bfloat16
    )
    down = torch.empty(
        (contract.experts, contract.hidden, contract.intermediate), dtype=torch.bfloat16
    )
    for expert in range(contract.experts):
        base = contract.record_offset(expert)
        gate = dequantize_row_split(
            memoryview(payload)[base + contract.gate_offset : base + contract.gate_offset + contract.gate.payload_bytes],
            contract.format,
            (contract.intermediate, contract.hidden),
            dtype=torch.bfloat16,
        )
        up = dequantize_row_split(
            memoryview(payload)[base + contract.up_offset : base + contract.up_offset + contract.gate.payload_bytes],
            contract.format,
            (contract.intermediate, contract.hidden),
            dtype=torch.bfloat16,
        )
        down_e = dequantize_row_split(
            memoryview(payload)[base + contract.down_offset : base + contract.down_offset + contract.down.payload_bytes],
            contract.format,
            (contract.hidden, contract.intermediate),
            dtype=torch.bfloat16,
        )
        gate_up[expert, : contract.intermediate] = gate
        gate_up[expert, contract.intermediate :] = up
        down[expert] = down_e
    return gate_up, down


def load_layer(config, source: Shards, artifact: Artifact, layer: int, cache: dict,
               expert_arm: str = "represented"):
    """Load one actual HF decoder layer. ``expert_arm`` is ``source`` (the checkpoint's BF16
    expert tensors) or ``represented`` (the artifact q4_g64 bank dequantized to BF16)."""
    global_layer = config.layer_types[layer] == "full_attention"
    with torch.device("meta"):
        module = Gemma4TextDecoderLayer(config, layer)
    module = module.to_empty(device="cpu").to(torch.bfloat16)
    module.eval()
    prefix = f"{PREFIX}layers.{layer}."
    with torch.no_grad():
        module.self_attn.q_proj.weight.copy_(source.tensor(prefix + "self_attn.q_proj.weight"))
        module.self_attn.k_proj.weight.copy_(source.tensor(prefix + "self_attn.k_proj.weight"))
        if not global_layer:
            module.self_attn.v_proj.weight.copy_(source.tensor(prefix + "self_attn.v_proj.weight"))
        module.self_attn.o_proj.weight.copy_(source.tensor(prefix + "self_attn.o_proj.weight"))
        module.self_attn.q_norm.weight.copy_(source.tensor(prefix + "self_attn.q_norm.weight"))
        module.self_attn.k_norm.weight.copy_(source.tensor(prefix + "self_attn.k_norm.weight"))
        module.mlp.gate_proj.weight.copy_(source.tensor(prefix + "mlp.gate_proj.weight"))
        module.mlp.up_proj.weight.copy_(source.tensor(prefix + "mlp.up_proj.weight"))
        module.mlp.down_proj.weight.copy_(source.tensor(prefix + "mlp.down_proj.weight"))
        module.input_layernorm.weight.copy_(source.tensor(prefix + "input_layernorm.weight"))
        module.post_attention_layernorm.weight.copy_(
            source.tensor(prefix + "post_attention_layernorm.weight")
        )
        module.pre_feedforward_layernorm.weight.copy_(
            source.tensor(prefix + "pre_feedforward_layernorm.weight")
        )
        module.post_feedforward_layernorm.weight.copy_(
            source.tensor(prefix + "post_feedforward_layernorm.weight")
        )
        module.layer_scalar.copy_(source.tensor(prefix + "layer_scalar"))
        if config.enable_moe_block:
            module.router.proj.weight.copy_(source.tensor(prefix + "router.proj.weight"))
            module.router.scale.copy_(source.tensor(prefix + "router.scale"))
            module.router.per_expert_scale.copy_(source.tensor(prefix + "router.per_expert_scale"))
            module.post_feedforward_layernorm_1.weight.copy_(
                source.tensor(prefix + "post_feedforward_layernorm_1.weight")
            )
            module.pre_feedforward_layernorm_2.weight.copy_(
                source.tensor(prefix + "pre_feedforward_layernorm_2.weight")
            )
            module.post_feedforward_layernorm_2.weight.copy_(
                source.tensor(prefix + "post_feedforward_layernorm_2.weight")
            )
            if expert_arm == "source":
                module.experts.gate_up_proj.copy_(source.tensor(prefix + "experts.gate_up_proj"))
                module.experts.down_proj.copy_(source.tensor(prefix + "experts.down_proj"))
            elif expert_arm == "represented":
                gate_up, down = bank_to_bf16(artifact, layer, cache)
                module.experts.gate_up_proj.copy_(gate_up)
                module.experts.down_proj.copy_(down)
                del gate_up, down
            else:
                raise ValueError(f"unknown expert arm: {expert_arm}")
    return module


def rel_l2(reference: np.ndarray, value: np.ndarray) -> float:
    reference = reference.astype(np.float64).ravel()
    value = value.astype(np.float64).ravel()
    return float(np.linalg.norm(reference - value) / max(1e-30, np.linalg.norm(reference)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads((args.native_dir / "manifest.json").read_text())
    tokens = [int(token) for token in manifest["tokens"]]
    raw = json.loads((args.checkpoint / "config.json").read_text())["text_config"]
    config = Gemma4TextConfig(**raw)
    config._attn_implementation = "eager"
    torch.set_grad_enabled(False)

    source = Shards(args.checkpoint)
    artifact = Artifact.open(args.artifact)
    cache: dict = {}
    embedding = source.tensor(PREFIX + "embed_tokens.weight")
    head = source.tensor(PREFIX + "embed_tokens.weight")
    final_norm = Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(torch.bfloat16)
    final_norm.weight.copy_(source.tensor(PREFIX + "norm.weight"))

    ids = torch.tensor([tokens], dtype=torch.long)
    hidden = embedding[ids].to(torch.bfloat16)
    hidden = hidden * torch.tensor(config.hidden_size**0.5, dtype=torch.bfloat16)
    position_ids = torch.arange(len(tokens), dtype=torch.long).unsqueeze(0)
    rotary = Gemma4TextRotaryEmbedding(config)
    position_embeddings = {
        kind: rotary(hidden, position_ids, kind) for kind in set(config.layer_types)
    }
    mask_kwargs = {
        "config": config,
        "inputs_embeds": hidden,
        "attention_mask": None,
        "past_key_values": None,
        "position_ids": position_ids,
    }
    masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
    }
    hidden_states = []
    for layer in range(config.num_hidden_layers):
        module = load_layer(config, source, artifact, layer, cache)
        hidden = module(
            hidden,
            per_layer_input=None,
            shared_kv_states={},
            position_embeddings=position_embeddings[config.layer_types[layer]],
            attention_mask=masks[config.layer_types[layer]],
            position_ids=position_ids,
        )
        # Scoring processes tokens[0:n-1]; tokens[-1] is only a target. Compare the last processed
        # input position, which is the engine's captured residual column.
        hidden_states.append(hidden[0, -2].to(torch.bfloat16))
        del module
        gc.collect()
    normed = final_norm(hidden)
    logits = torch.nn.functional.linear(normed, head)
    softcap = config.final_logit_softcapping
    logits = logits / torch.tensor(softcap, dtype=torch.bfloat16)
    logits = torch.tanh(logits)
    logits = logits * torch.tensor(softcap, dtype=torch.bfloat16)

    args.out.mkdir(parents=True, exist_ok=True)
    positions = manifest["logit_positions"]
    hf_logits = logits[0, positions].to(torch.float32).numpy()
    hf_hidden = torch.stack(hidden_states).to(torch.float32).numpy()
    hf_logits.tofile(args.out / "hf_logits.f32")
    hf_hidden.tofile(args.out / "hf_hidden.f32")

    native_logits = np.fromfile(args.native_dir / "logits.f32", dtype=np.float32).reshape(hf_logits.shape)
    native_hidden = np.fromfile(args.native_dir / "hidden.f32", dtype=np.float32)
    if native_hidden.size != hf_hidden.size:
        raise SystemExit(f"hidden rows differ: {native_hidden.size} vs {hf_hidden.size}")
    native_hidden = native_hidden.reshape(hf_hidden.shape)

    logits_errors = [
        rel_l2(native_logits[row], hf_logits[row]) for row in range(hf_logits.shape[0])
    ]
    hidden_errors = [
        rel_l2(native_hidden[layer], hf_hidden[layer]) for layer in range(hf_hidden.shape[0])
    ]
    native_argmax = native_logits.argmax(axis=1).tolist()
    hf_argmax = hf_logits.argmax(axis=1).tolist()
    agreement = [int(a == b) for a, b in zip(native_argmax, hf_argmax)]
    report = {
        "tokens": tokens,
        "positions": positions,
        "hidden_rel_l2": hidden_errors,
        "logits_rel_l2": logits_errors,
        "hidden_rel_l2_max": max(hidden_errors),
        "logits_rel_l2_max": max(logits_errors),
        "hidden_tolerance": HIDDEN_REL_L2_MAX,
        "logits_tolerance": LOGITS_REL_L2_MAX,
        "native_argmax": native_argmax,
        "hf_argmax": hf_argmax,
        "argmax_agreement": agreement,
        "passed": max(hidden_errors) <= HIDDEN_REL_L2_MAX
        and max(logits_errors) <= LOGITS_REL_L2_MAX,
        "representation": "source BF16 dense/router/norm/attention; artifact q4_g64 bank dequantized to BF16",
        "first_hidden_divergence_layer": int(np.argmax(hidden_errors)),
        "first_logits_divergence_position": positions[int(np.argmax(logits_errors))],
    }
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    artifact.close()
    source.close()
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
