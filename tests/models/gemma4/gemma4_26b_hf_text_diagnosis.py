#!/usr/bin/env python3
"""Matched-weight Hugging Face diagnosis for the converted Google 26B-A4B text artifact.

The retained reference (`gemma4_26b_hf_text_reference.py`) rounds the artifact's q4_g64
represented expert weights to BF16 because the installed HF modules are BF16.  The native A16
kernel consumes the exact FP32 represented weights.  This script adds the matched arm:

  * ``repr_bf16``  -- the retained reference arm (HF module dtype forces BF16 expert weights).
  * ``repr_fp32``  -- the actual HF ``Gemma4TextDecoderLayer.forward`` with a bounded
                      selected-expert functional wrapper that consumes the exact FP32
                      represented weights and keeps the declared BF16 output boundaries.
                      It does not call the unchanged ``Gemma4TextExperts.forward``.

It can also dump per-layer stage tensors at the last processed input position so a native stage
dump can be compared without conflating tensors.

This is a diagnosis tool, not a quality claim.  The original frozen 2^-6 gate and its failed
receipt are retained elsewhere and are never rewritten by this script.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import transformers
import transformers.models.gemma4.modeling_gemma4 as hf_gemma4_modeling
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextConfig,
    Gemma4TextDecoderLayer,
    apply_rotary_pos_emb,
)

ENGINE_ROOT = Path(__file__).resolve().parents[3]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from tools.artifact.codecs.row_split import (  # noqa: E402
    decode_row_split_codes,
    dequantize_row_split,
)
from tools.artifact.reader import Artifact  # noqa: E402
from tools.convert.gemma4 import prope_perm  # noqa: E402
from tools.convert.gemma4_experts import expert_bank_contract  # noqa: E402

PREFIX = "model.language_model."
BANK_LAYOUT = "gemma4_expert_rs_k64_v1"
GLOBAL_PERM = prope_perm(512, 0.25)


def stable_lower_id_topk(probabilities: torch.Tensor, k: int, dim: int = -1):
    """Deterministic lower-expert-id selection on exact ties.

    Identical to `torch.topk` for distinct values (descending order, same indices/values); only exact
    ties resolve by ascending expert id instead of PyTorch's unspecified tie order. The caller keeps
    the unmodified softmax/renormalization/per-expert-scale expressions.
    """
    values, indices = torch.sort(probabilities, dim=dim, descending=True, stable=True)
    return values.narrow(dim, 0, k), indices.narrow(dim, 0, k)


def stable_tie_router_forward(self, hidden_states: torch.Tensor):
    """The installed HF `Gemma4TextRouter.forward`, with only the top-k selection replaced.

    Provenance is recorded by `hf_stable_tie_provenance()`; this function is installed only when the
    explicit `--hf-stable-tie` diagnostic flag is set.
    """
    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    router_probabilities = torch.nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = stable_lower_id_topk(
        router_probabilities, self.config.top_k_experts, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]
    return router_probabilities, top_k_weights, top_k_index


def install_stable_tie_router(module) -> None:
    module.router.forward = types.MethodType(stable_tie_router_forward, module.router)


def hf_stable_tie_provenance() -> dict:
    modeling_path = Path(hf_gemma4_modeling.__file__)
    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "modeling_file": str(modeling_path),
        "modeling_sha256": hashlib.sha256(modeling_path.read_bytes()).hexdigest(),
        "installed_router_forward_sha256": hashlib.sha256(
            inspect.getsource(hf_gemma4_modeling.Gemma4TextRouter.forward).encode()).hexdigest(),
        "override_sha256": hashlib.sha256(
            inspect.getsource(stable_tie_router_forward).encode()).hexdigest(),
    }


def fp32_rotary_forward(self, x, position_ids, layer_type):
    """The installed HF rotary math, returning FP32 cos/sin (no final BF16 cast).

    This is the cos/sin factor only; the caller's rope wrapper casts the rotated q/k back to
    BF16, so the attention operand dtypes are held fixed across the factor arms.
    """
    inv_freq = getattr(self, f"{layer_type}_inv_freq")
    attention_scaling = getattr(self, f"{layer_type}_attention_scaling")
    inv_freq_expanded = inv_freq[None, :, None].expand(
        position_ids.shape[0], -1, 1).to(dtype=torch.float, device=x.device)
    position_ids_expanded = position_ids[:, None, :].float()
    device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * attention_scaling
        sin = emb.sin() * attention_scaling
    return cos, sin


def apply_rope_bf16_output(x, cos, sin, unsqueeze_dim: int = 1):
    """HF rope arithmetic with the rotated operand rounded back to its input dtype.

    With FP32 cos/sin this holds the q/k dtype at BF16 instead of letting the matmul upcast.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return ((x * cos) + (hf_gemma4_modeling.rotate_half(x) * sin)).to(x.dtype)


def eager_attention_fp32_weights(module, query, key, value, attention_mask, dropout: float = 0.0,
                                 scaling=None, softcap=None, **kwargs):
    """The installed HF eager attention, keeping FP32 softmax weights for the P*V matmul.

    The only changes from `eager_attention_forward` are: no `.to(query.dtype)` after softmax, and
    the P*V result is rounded to `query.dtype` (BF16) before returning. Everything else is the
    installed expression.
    """
    if scaling is None:
        scaling = module.head_dim**-0.5
    key_states = hf_gemma4_modeling.repeat_kv(key, module.num_key_value_groups)
    value_states = hf_gemma4_modeling.repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if softcap is not None:
        attn_weights = attn_weights / softcap
        attn_weights = torch.tanh(attn_weights)
        attn_weights = attn_weights * softcap
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states.float()).to(query.dtype)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def install_attention_boundary(mode: str) -> None:
    """Patch only the requested HF eager-attention boundary; one mode per process."""
    if mode not in ("baseline", "cos", "weights", "both"):
        raise ValueError(f"unknown attention boundary mode {mode}")
    if mode in ("cos", "both"):
        hf_gemma4_modeling.apply_rotary_pos_emb = apply_rope_bf16_output
    if mode in ("weights", "both"):
        hf_gemma4_modeling.eager_attention_forward = eager_attention_fp32_weights


def install_cos_rotary(rotary) -> None:
    rotary.forward = types.MethodType(fp32_rotary_forward, rotary)


def attention_boundary_provenance(mode: str) -> dict:
    return {
        "mode": mode,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "modeling_sha256": hf_stable_tie_provenance()["modeling_sha256"],
        "rotary_forward_sha256": hashlib.sha256(
            inspect.getsource(hf_gemma4_modeling.Gemma4TextRotaryEmbedding.forward).encode()).hexdigest(),
        "eager_attention_sha256": hashlib.sha256(
            inspect.getsource(hf_gemma4_modeling.eager_attention_forward).encode()).hexdigest(),
        "cos_override_sha256": hashlib.sha256(
            inspect.getsource(fp32_rotary_forward).encode()).hexdigest()
        if mode in ("cos", "both") else None,
        "rope_override_sha256": hashlib.sha256(
            inspect.getsource(apply_rope_bf16_output).encode()).hexdigest()
        if mode in ("cos", "both") else None,
        "weights_override_sha256": hashlib.sha256(
            inspect.getsource(eager_attention_fp32_weights).encode()).hexdigest()
        if mode in ("weights", "both") else None,
        "dtype_path": {
            "qk": "BF16",
            "cos_sin": "FP32" if mode in ("cos", "both") else "BF16",
            "softmax": "FP32",
            "pv_weights": "FP32" if mode in ("weights", "both") else "BF16",
            "pv_output": "BF16",
        },
    }


def permute_head_rows(values: torch.Tensor, heads: int, perm: torch.Tensor) -> torch.Tensor:
    dim = values.numel() // heads
    return values.reshape(heads, dim)[:, perm].reshape(-1)


def permute_head_matrix(values: torch.Tensor, heads: int, perm: torch.Tensor) -> torch.Tensor:
    # values is a flattened [heads * dim] row or [..., heads, dim]; permute per head.
    dim = perm.numel()
    return values.reshape(-1, heads, dim)[..., perm].reshape(values.shape)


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


def decode_expert(artifact: Artifact, layer: int, expert: int, payload_cache: dict):
    binding = artifact.directory.bindings[f"text/layers/{layer}/experts"]
    object_id = binding["object"]
    obj = artifact.object(object_id)
    if obj.layout != BANK_LAYOUT:
        raise ValueError(f"{object_id}: not an expert bank")
    contract = expert_bank_contract(obj.format, obj.shape)
    if object_id not in payload_cache:
        payload_cache[object_id] = artifact.read_object(object_id)
    payload = payload_cache[object_id]
    base = contract.record_offset(expert)
    gate = dequantize_row_split(
        memoryview(payload)[base + contract.gate_offset : base + contract.gate_offset + contract.gate.payload_bytes],
        contract.format,
        (contract.intermediate, contract.hidden),
        dtype=torch.float32,
    )
    up = dequantize_row_split(
        memoryview(payload)[base + contract.up_offset : base + contract.up_offset + contract.gate.payload_bytes],
        contract.format,
        (contract.intermediate, contract.hidden),
        dtype=torch.float32,
    )
    down = dequantize_row_split(
        memoryview(payload)[base + contract.down_offset : base + contract.down_offset + contract.down.payload_bytes],
        contract.format,
        (contract.hidden, contract.intermediate),
        dtype=torch.float32,
    )
    return torch.cat((gate, up), dim=0).contiguous(), down.contiguous()


def decode_expert_codes(artifact: Artifact, layer: int, expert: int, payload_cache: dict):
    binding = artifact.directory.bindings[f"text/layers/{layer}/experts"]
    object_id = binding["object"]
    obj = artifact.object(object_id)
    contract = expert_bank_contract(obj.format, obj.shape)
    if object_id not in payload_cache:
        payload_cache[object_id] = artifact.read_object(object_id)
    payload = payload_cache[object_id]
    base = contract.record_offset(expert)
    matrices = []
    for offset, shape in (
        (contract.gate_offset, (contract.intermediate, contract.hidden)),
        (contract.up_offset, (contract.intermediate, contract.hidden)),
        (contract.down_offset, (contract.hidden, contract.intermediate)),
    ):
        scales, codes = decode_row_split_codes(
            memoryview(payload)[base + offset : base + offset + contract.gate.payload_bytes
                                if offset != contract.down_offset else base + offset + contract.down.payload_bytes],
            contract.format,
            shape,
        )
        matrices.append((codes.to(torch.int64), scales.float()))
    return matrices


def exact_bank_linear(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The native A16 K64 group dot: exact int64 group sums, one FP32 scale add per group."""
    signed, emax = a16_codes(x)
    rows, groups, group_size = codes.shape
    width = groups * group_size
    if signed.shape[1] < width:
        signed = torch.nn.functional.pad(signed, (0, width - signed.shape[1]))
    grouped = signed.reshape(signed.shape[0], groups, group_size).to(torch.int64)
    sums = (codes.unsqueeze(0) * grouped.unsqueeze(1)).sum(dim=-1)  # [n, N, groups]
    contribution = torch.ldexp(sums.float(), (emax - 147).float()[:, None, None]) * scales.unsqueeze(0)
    accumulator = torch.zeros_like(contribution[:, :, 0])
    for group in range(groups):
        accumulator = accumulator + contribution[:, :, group]
    return accumulator.to(torch.bfloat16)



def a16_codes(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical A16 integer codes and column exponents of BF16 rows [n, K]."""
    words = x.view(torch.int16).to(torch.int32) & 0xFFFF
    magnitude = words & 0x7FFF
    key = magnitude.max(dim=-1).values
    exponent = key >> 7
    emax = torch.where(exponent == 0, torch.ones_like(exponent), exponent)
    field = (words >> 7) & 0xFF
    mantissa = torch.where(field == 0, words & 0x7F, 0x80 | (words & 0x7F))
    reference = torch.where(field == 0, torch.ones_like(field), field)
    shift = emax[:, None] - reference
    q = mantissa << 13
    safe = shift.clamp(min=1, max=21)
    formula = (q + (1 << (safe - 1)) - 1 + ((q >> safe) & 1)) >> safe
    rounded = torch.where(
        shift <= 0,
        q,
        torch.where(shift >= 22, torch.zeros_like(q), formula),
    )
    signed = torch.where((words & 0x8000) != 0, -rounded, rounded)
    return signed, emax


def a16_quantize(x: torch.Tensor) -> torch.Tensor:
    """FP32 values whose integer codes are the native expert kernel's shared-exponent X."""
    signed, emax = a16_codes(x)
    return torch.ldexp(signed.float(), (emax - 147).float()[:, None])



def canonical_bits_np(x):
    if isinstance(x, torch.Tensor):
        a = x.detach().to(torch.float32).cpu().numpy()
    else:
        a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bits_to_f32_np(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def canonical_bf16_tensor(x: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(canonical_bits_np(x)).view(torch.bfloat16)


def one_round_geglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Native canonical GeGLU boundary: one BF16 rounding of gelu_tanh(gate) * up."""
    middle = torch.nn.functional.gelu(gate.float(), approximate="tanh") * up.float()
    return canonical_bf16_tensor(middle)


def canonical_one_round_geglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Exact canonical_math.h::geglu_bf16 product: stable sigmoid act, one BF16 rounding.

    The production 26B experts and dense branch evaluate this form. It is kept separate from
    one_round_geglu (which uses ATen's saturating gelu) so the replay can distinguish the native
    evaluation form from the HF one.
    """
    g = gate.float()
    g3 = g * g * g
    a = 0.7978845608028654 * (g + 0.044715 * g3)
    return canonical_bf16_tensor(g * torch.sigmoid(2.0 * a) * up.float())


def hf_two_round_geglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Pinned HF `Gemma4TextMLP`/`Gemma4TextExperts` boundary, not a native kernel emulation.

    `act_fn(gate)` runs the actual ATen gelu_pytorch_tanh on the BF16 gate (the activation tensor
    is BF16), then the BF16 product with `up` is rounded to BF16. Both roundings are the real
    module's, so this is the independent reference for the native 26B two-round diagnostic.
    """
    if gate.dtype != torch.bfloat16 or up.dtype != torch.bfloat16:
        raise TypeError("the HF two-round reference consumes BF16 operands")
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def canonical_combine_token(terms) -> torch.Tensor:
    """Native combine: FP32 weight times BF16 value, canonical RNE term, ascending expert id."""
    bits = np.zeros(int(terms[0][1].numel()), dtype=np.uint16)  # +0 BF16
    for _expert, term in sorted(terms, key=lambda item: item[0]):
        term_bits = canonical_bits_np(term)
        bits = canonical_bits_np(bits_to_f32_np(bits) + bits_to_f32_np(term_bits))
    return torch.from_numpy(bits).view(torch.bfloat16)



class Fp32Experts(torch.nn.Module):
    """Bounded selected-expert wrapper: exact FP32 represented weights, BF16 boundaries.

    This reproduces the contract stated in docs/maintainer/gemma4-model.md: BF16 expert input,
    BF16 gate/up product output, BF16 GeGLU product, BF16 down output, the router weight product
    rounded to BF16, and the contributions accumulated in BF16 in ascending expert-id order.
    """

    def __init__(self, artifact: Artifact, layer: int, act_fn, a16_activations: bool = False,
                 exact_kernel: bool = False, native_matched: bool = False,
                 geglu_mode: str = "hf_one_round") -> None:
        if geglu_mode not in ("hf_one_round", "hf_two_round", "native_canonical"):
            raise ValueError(f"unknown GeGLU mode {geglu_mode}")
        super().__init__()
        self.artifact = artifact
        self.layer = layer
        self.act_fn = act_fn
        self.a16_activations = a16_activations
        self.exact_kernel = exact_kernel
        self.native_matched = native_matched
        self.geglu_mode = geglu_mode
        self._payload: dict = {}
        self._weights: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._codes: dict[int, list] = {}
        self.last_outputs: dict[tuple[int, int], torch.Tensor] = {}

    def native_middle(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """The diagnostic GeGLU boundary on native A16 outputs."""
        if self.geglu_mode == "hf_two_round":
            return hf_two_round_geglu(gate, up)
        if self.geglu_mode == "native_canonical":
            return canonical_one_round_geglu(gate, up)
        return one_round_geglu(gate, up)

    def weight(self, expert: int):
        if expert not in self._weights:
            self._weights[expert] = decode_expert(self.artifact, self.layer, expert, self._payload)
        return self._weights[expert]

    def codes(self, expert: int):
        if expert not in self._codes:
            self._codes[expert] = decode_expert_codes(self.artifact, self.layer, expert, self._payload)
        return self._codes[expert]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        self.last_outputs = {}
        terms_by_token: dict[int, list] = {}
        for expert in sorted({int(v) for v in top_k_index.reshape(-1).tolist()}):
            mask = top_k_index == expert
            token_index, slot_index = mask.nonzero(as_tuple=True)
            if token_index.numel() == 0:
                continue
            current = hidden_states[token_index]
            if self.exact_kernel:
                gate_codes, gate_scales = self.codes(expert)[0]
                up_codes, up_scales = self.codes(expert)[1]
                down_codes, down_scales = self.codes(expert)[2]
                gate = exact_bank_linear(current, gate_codes, gate_scales)
                up = exact_bank_linear(current, up_codes, up_scales)
                middle = (self.native_middle(gate, up) if self.native_matched
                          else (self.act_fn(gate) * up).to(torch.bfloat16))
                output = exact_bank_linear(middle, down_codes, down_scales)
            else:
                gate_up, down = self.weight(expert)
                current_f32 = a16_quantize(current) if self.a16_activations else current.float()
                gate_up_out = torch.nn.functional.linear(current_f32, gate_up).to(torch.bfloat16)
                gate, up = gate_up_out.chunk(2, dim=-1)
                middle = self.native_middle(gate, up) if self.native_matched else self.act_fn(gate) * up
                if self.a16_activations:
                    middle_f32 = a16_quantize(middle)
                else:
                    middle_f32 = middle.float()
                output = torch.nn.functional.linear(middle_f32, down).to(torch.bfloat16)
            for position in range(token_index.numel()):
                token = int(token_index[position])
                slot = int(slot_index[position])
                product = output[position].float() * top_k_weights[token, slot].float()
                scaled = canonical_bf16_tensor(product) if self.native_matched else product.to(torch.bfloat16)
                if self.native_matched:
                    terms_by_token.setdefault(token, []).append((int(expert), scaled))
                else:
                    final[token] = (final[token].float() + scaled.float()).to(torch.bfloat16)
                self.last_outputs[(token, slot)] = output[position].detach()
        if self.native_matched:
            for token, terms in terms_by_token.items():
                final[token] = canonical_combine_token(terms)
        return final


def load_layer(config, source: Shards, artifact: Artifact, layer: int, cache: dict,
               expert_arm: str, a16_activations: bool = False, exact_kernel: bool = False,
               native_matched: bool = False, geglu_mode: str = "hf_one_round"):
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
            if expert_arm == "repr_fp32":
                module.experts = Fp32Experts(artifact, layer, module.mlp.act_fn, a16_activations,
                                             exact_kernel, native_matched, geglu_mode)
            else:
                from gemma4_26b_hf_text_reference import bank_to_bf16

                gate_up, down = bank_to_bf16(artifact, layer, cache)
                module.experts.gate_up_proj.copy_(gate_up)
                module.experts.down_proj.copy_(down)
                del gate_up, down
    return module



def native_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int) -> torch.Tensor:
    """FP32 angles and one BF16 rounding, matching the native qkv_prep rotation.

    x is [1, T, heads, D] BF16; cos/sin are [1, T, D] FP32 with the HF proportional frequencies.
    """
    half = rotary_dim // 2
    x1 = x[..., :half].float()
    x2 = x[..., half:rotary_dim].float()
    c = cos[..., :half].unsqueeze(-2)
    s = sin[..., :half].unsqueeze(-2)
    y1 = (x1 * c - x2 * s).to(torch.bfloat16)
    y2 = (x2 * c + x1 * s).to(torch.bfloat16)
    if rotary_dim < x.shape[-1]:
        return torch.cat((y1, y2, x[..., rotary_dim:]), dim=-1)
    return torch.cat((y1, y2), dim=-1)


def native_arithmetic_attention(self, hidden_states, position_embeddings, attention_mask,
                                shared_kv_states=None, past_key_values=None, **kwargs):
    """Bounded Gemma4TextAttention replacement: native FP32 QK/softmax/PV and FP32-angle RoPE.

    The production Gemma4 attention kernel keeps the softmax weights in FP32 and rounds only the
    attention output; HF eager casts the weights to BF16 before P*V.  The native qkv_prep rotation
    also uses FP32 angles where HF rounds cos/sin to BF16.  This wrapper mirrors the native side of
    those two boundaries while still using the actual HF projection/norm modules and the actual
    decoder-layer glue.
    """
    config = self._native_config
    rotary = self._native_rotary
    layer_type = self.layer_type
    global_layer = layer_type == "full_attention"
    perm = GLOBAL_PERM
    head_dim = self.head_dim
    q_heads = config.num_attention_heads
    kv_heads = config.per_layer_config[self.layer_idx].num_key_value_heads
    shape = (1, hidden_states.shape[1], q_heads, head_dim)
    kv_shape = (1, hidden_states.shape[1], kv_heads, head_dim)

    q = self.q_proj(hidden_states).view(shape)
    q = self.q_norm(q)
    if global_layer:
        q = q[..., perm]
    k_raw = self.k_proj(hidden_states).view(kv_shape)
    k = self.k_norm(k_raw)
    if global_layer:
        k = k[..., perm]
    if self.v_proj is not None:
        v_raw = self.v_proj(hidden_states).view(kv_shape)
    else:
        v_raw = k_raw
    v = self.v_norm(v_raw)
    if global_layer:
        v = v[..., perm]

    # FP32 cos/sin from the same proportional inverse frequencies HF uses, not the BF16 buffers.
    inv_freq = getattr(rotary, f"{layer_type}_inv_freq")
    position_ids = torch.arange(hidden_states.shape[1], dtype=torch.long).unsqueeze(0)
    freqs = inv_freq[None, :].float() * position_ids[:, :, None].float()
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()
    sin = emb.sin()
    rotary_dim = head_dim if not global_layer else int(
        head_dim * config.rope_parameters["full_attention"].get("partial_rotary_factor", 1.0))
    q = native_rope(q, cos, sin, rotary_dim)
    k = native_rope(k, cos, sin, rotary_dim)

    groups = q_heads // kv_heads
    k = torch.repeat_interleave(k, groups, dim=2)
    v = torch.repeat_interleave(v, groups, dim=2)
    qh = q.transpose(1, 2).float()
    kh = k.transpose(1, 2).float()
    vh = v.transpose(1, 2).float()
    scores = torch.matmul(qh, kh.transpose(-1, -2))
    if attention_mask is not None:
        scores = scores + attention_mask.float()
    weights = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32)
    out = torch.matmul(weights, vh)
    out = out.transpose(1, 2).reshape(1, hidden_states.shape[1], q_heads * head_dim)
    out = out.to(torch.bfloat16)
    if global_layer:
        inverse = torch.argsort(perm)
        out = out.view(1, hidden_states.shape[1], q_heads, head_dim)[..., inverse].reshape(
            1, hidden_states.shape[1], q_heads * head_dim)
    return self.o_proj(out), None


def install_native_arithmetic(module, config, rotary, layer: int) -> None:
    module.self_attn._native_config = config
    module.self_attn._native_rotary = rotary
    module.self_attn.forward = types.MethodType(native_arithmetic_attention, module.self_attn)


class Trace:
    def __init__(self) -> None:
        self.stages: dict[str, torch.Tensor] = {}
        self.raw: dict[str, torch.Tensor] = {}
        self.full: dict[str, torch.Tensor] = {}

    def add(self, name: str, value: torch.Tensor) -> None:
        detached = value.detach()
        self.full[name] = detached
        if detached.dim() >= 2 and detached.shape[0] == 1:
            selected = detached[0, -2]
        elif detached.dim() >= 2:
            selected = detached[-2]
        else:
            selected = detached
        self.raw[name] = selected
        self.stages[name] = selected.to(torch.float32).cpu()

    def at_last_input(self, name: str, value: torch.Tensor) -> None:
        self.add(name, value)


def trace_layer(module, hidden, position_embeddings, attention_mask, position_ids, config,
                layer: int, native_matched: bool = False, geglu_mode: str = "hf_one_round"):
    tracer = Trace()
    handles = []
    global_layer = config.layer_types[layer] == "full_attention"
    perm = GLOBAL_PERM

    def add(name, value):
        tracer.at_last_input(name, value)

    tracer.at_last_input("input", hidden)
    handles.append(module.input_layernorm.register_forward_hook(lambda m, i, o: add("input_norm", o)))

    attn = module.self_attn
    handles.append(attn.q_proj.register_forward_hook(lambda m, i, o: add("q_proj", o)))
    handles.append(attn.k_proj.register_forward_hook(lambda m, i, o: add("k_proj", o)))
    if attn.v_proj is not None:
        handles.append(attn.v_proj.register_forward_hook(lambda m, i, o: add("v_proj", o)))
    handles.append(attn.q_norm.register_forward_hook(lambda m, i, o: add("q_norm", o)))
    handles.append(attn.k_norm.register_forward_hook(lambda m, i, o: add("k_norm", o)))
    handles.append(attn.v_norm.register_forward_hook(lambda m, i, o: add("v_norm", o)))
    handles.append(attn.o_proj.register_forward_pre_hook(lambda m, a: add("attention", a[0])))
    handles.append(attn.o_proj.register_forward_hook(lambda m, i, o: add("o_proj", o)))
    handles.append(module.post_attention_layernorm.register_forward_hook(
        lambda m, i, o: add("post_attention_norm", o)))
    handles.append(module.mlp.gate_proj.register_forward_hook(lambda m, i, o: add("dense_gate", o)))
    handles.append(module.mlp.up_proj.register_forward_hook(lambda m, i, o: add("dense_up", o)))
    handles.append(module.mlp.down_proj.register_forward_hook(lambda m, i, o: add("dense_out", o)))
    handles.append(module.post_feedforward_layernorm_1.register_forward_hook(
        lambda m, i, o: add("h1", o)))
    handles.append(module.router.norm.register_forward_hook(lambda m, i, o: add("router_norm", o)))
    handles.append(module.router.proj.register_forward_pre_hook(lambda m, a: add("router_q", a[0])))
    handles.append(module.router.proj.register_forward_hook(
        lambda m, i, o: add("router_logits", o)))

    def router_out(m, i, o):
        probabilities, weights, ids = o
        add("router_probabilities", probabilities)
        add("router_weights", weights)
        add("router_ids", ids.to(torch.float32))

    handles.append(module.router.register_forward_hook(router_out))
    handles.append(module.pre_feedforward_layernorm_2.register_forward_hook(
        lambda m, i, o: add("expert_input", o)))
    handles.append(module.experts.register_forward_hook(lambda m, i, o: add("moe_out", o)))
    handles.append(module.post_feedforward_layernorm_2.register_forward_hook(
        lambda m, i, o: add("h2", o)))
    handles.append(module.post_feedforward_layernorm.register_forward_hook(
        lambda m, i, o: add("final_norm", o)))
    handles.append(module.post_feedforward_layernorm.register_forward_pre_hook(
        lambda m, a: add("mixed", a[0])))

    residual = hidden
    out = module(
        hidden,
        per_layer_input=None,
        shared_kv_states={},
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )
    for handle in handles:
        handle.remove()

    tracer.at_last_input("output", out)
    tracer.raw["output"] = out.detach()
    tracer.full["output"] = out.detach()

    # Values the decoder composes from the captured boundary tensors, in BF16.
    q_norm = tracer.full["q_norm"]
    k_norm = tracer.full["k_norm"]
    cos, sin = position_embeddings
    q_rope = apply_rotary_pos_emb(q_norm, cos, sin, unsqueeze_dim=2)
    k_rope = apply_rotary_pos_emb(k_norm, cos, sin, unsqueeze_dim=2)
    tracer.add("q_rope", q_rope)
    tracer.add("k_rope", k_rope)

    residual_last = residual[0, -2]
    post_attn = (residual_last + tracer.stages["post_attention_norm"].to(torch.bfloat16)).to(
        torch.bfloat16)
    tracer.add("post_attention_residual", post_attn)
    post_attn_full = (residual + tracer.full["post_attention_norm"].to(torch.bfloat16)).to(
        torch.bfloat16)
    tracer.full["post_attention_residual"] = post_attn_full
    if native_matched:
        dense_middle = ((hf_two_round_geglu if geglu_mode == "hf_two_round"
                         else canonical_one_round_geglu if geglu_mode == "native_canonical"
                         else one_round_geglu)(
            tracer.stages["dense_gate"].to(torch.bfloat16),
            tracer.stages["dense_up"].to(torch.bfloat16)))
    else:
        dense_middle = (module.mlp.act_fn(tracer.stages["dense_gate"].to(torch.bfloat16))
                        * tracer.stages["dense_up"].to(torch.bfloat16)).to(torch.bfloat16)
    tracer.add("dense_middle", dense_middle)
    if native_matched:
        dense_middle_full = ((hf_two_round_geglu if geglu_mode == "hf_two_round"
                              else canonical_one_round_geglu if geglu_mode == "native_canonical"
                              else one_round_geglu)(
            tracer.full["dense_gate"].to(torch.bfloat16),
            tracer.full["dense_up"].to(torch.bfloat16)))
    else:
        dense_middle_full = (module.mlp.act_fn(tracer.full["dense_gate"].to(torch.bfloat16))
                             * tracer.full["dense_up"].to(torch.bfloat16)).to(torch.bfloat16)
    tracer.full["dense_middle"] = dense_middle_full
    h1 = tracer.stages["h1"].to(torch.bfloat16)
    h2 = tracer.stages["h2"].to(torch.bfloat16)
    mixed = (h1 + h2).to(torch.bfloat16)
    tracer.add("mixed_recomputed", mixed)
    mixed_full = (tracer.full["h1"].to(torch.bfloat16)
                  + tracer.full["h2"].to(torch.bfloat16)).to(torch.bfloat16)
    tracer.full["mixed"] = mixed_full
    final_norm = tracer.stages["final_norm"].to(torch.bfloat16)
    layer_scalar = module.layer_scalar
    out_recomputed = ((residual_last + final_norm).to(torch.bfloat16) * layer_scalar).to(
        torch.bfloat16)
    tracer.add("out_recomputed", out_recomputed)
    out_full = ((residual + tracer.full["final_norm"].to(torch.bfloat16)).to(torch.bfloat16)
                * layer_scalar).to(torch.bfloat16)
    tracer.full["out_recomputed"] = out_full

    if global_layer:
        for name in ("q_proj", "q_norm", "q_rope"):
            tracer.stages[name] = permute_head_matrix(tracer.stages[name], 16, perm)
            tracer.full[name] = permute_head_matrix(tracer.full[name], 16, perm)
        for name in ("k_proj", "k_norm", "k_rope"):
            tracer.stages[name] = permute_head_matrix(tracer.stages[name], 2, perm)
            tracer.full[name] = permute_head_matrix(tracer.full[name], 2, perm)
        tracer.stages["attention"] = permute_head_rows(tracer.stages["attention"], 16, perm)
        tracer.full["attention"] = permute_head_matrix(tracer.full["attention"], 16, perm)
        qkv = torch.cat((
            tracer.stages["q_proj"].reshape(-1),
            tracer.stages["k_proj"].reshape(-1),
        ), dim=0)
        qkv_full = torch.cat((tracer.full["q_proj"], tracer.full["k_proj"]), dim=-1)
    else:
        qkv = torch.cat((
            tracer.stages["q_proj"].reshape(-1),
            tracer.stages["k_proj"].reshape(-1),
            tracer.stages["v_proj"].reshape(-1),
        ), dim=0)
        qkv_full = torch.cat((tracer.full["q_proj"], tracer.full["k_proj"],
                              tracer.full["v_proj"]), dim=-1)
    tracer.stages["qkv"] = qkv
    tracer.full["qkv"] = qkv_full

    if isinstance(module.experts, Fp32Experts):
        token = hidden.shape[1] - 2
        values = []
        for slot in range(8):
            value = module.experts.last_outputs.get((token, slot))
            if value is None:
                value = torch.zeros(hidden.shape[-1], dtype=torch.bfloat16)
            tracer.stages[f"expert_slot{slot}"] = value.float().cpu()
            values.append(value)
        per_token = []
        for position in range(hidden.shape[1]):
            parts = []
            for slot in range(8):
                value = module.experts.last_outputs.get((position, slot))
                if value is None:
                    value = torch.zeros(hidden.shape[-1], dtype=torch.bfloat16)
                parts.append(value)
            per_token.append(torch.cat(parts))
        tracer.full["expert_outputs"] = torch.stack(per_token)
    return tracer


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
    parser.add_argument("--expert-arm", choices=("repr_bf16", "repr_fp32"), default="repr_bf16")
    parser.add_argument("--report-name", default="comparison.json")
    parser.add_argument("--stage-dir", type=Path)
    parser.add_argument("--stage-layers", default="0-29")
    parser.add_argument("--stage-full", action="store_true")
    parser.add_argument("--native-arithmetic", action="store_true",
                        help="use FP32-angle RoPE and FP32 attention weights (native boundaries)")
    parser.add_argument("--a16-activations", action="store_true",
                        help="quantize expert inputs to the native A16 activation format")
    parser.add_argument("--exact-expert-kernel", action="store_true",
                        help="use the native A16 K64 group-dot expert kernel in Python")
    parser.add_argument("--native-matched", action="store_true",
                        help="Dprime native-matched diagnostic: one-round GeGLU, canonical RNE combine; "
                             "implies native arithmetic and the exact A16 K64 kernel")
    parser.add_argument("--geglu-contract", choices=("one_round", "two_round"), default="one_round",
                        help="native-matched diagnostic GeGLU boundary: one-round canonical (Dprime) or "
                             "the actual HF two-round activation/product (requires --native-matched)")
    parser.add_argument("--hf-stable-tie", action="store_true",
                        help="HF-arm diagnostic only: keep the actual HF router math but select exact "
                             "top-k ties by lower expert id (stable sort); never used for a native arm "
                             "or the retained original gate")
    parser.add_argument("--attention-boundary", choices=("baseline", "cos", "weights", "both"),
                        default="baseline",
                        help="HF-arm single-factor attention boundary: baseline (BF16 cos/sin and BF16 "
                             "P*V weights), cos (FP32 angles, rope output cast BF16), weights (FP32 "
                             "softmax weights, P*V output cast BF16), both. Requires --hf-stable-tie "
                             "--expert-arm repr_fp32; never combined with --native-arithmetic")
    args = parser.parse_args()
    if args.native_matched:
        args.native_arithmetic = True
        args.exact_expert_kernel = True
    if args.hf_stable_tie and args.native_matched:
        parser.error("--hf-stable-tie is an HF-arm intervention and cannot accompany --native-matched")
    if args.geglu_contract == "two_round" and not args.native_matched:
        parser.error("--geglu-contract two_round requires --native-matched (the HF two-round arm is a "
                     "native-matched diagnostic)")
    if args.attention_boundary != "baseline":
        if args.native_arithmetic or args.native_matched:
            parser.error("--attention-boundary is an HF eager-attention factor and cannot accompany "
                         "--native-arithmetic/--native-matched")
        if not args.hf_stable_tie or args.expert_arm != "repr_fp32":
            parser.error("--attention-boundary factor arms require --hf-stable-tie --expert-arm repr_fp32 "
                         "(the named baseline) so GELU/expert/attention factors are not mixed")

    stage_layers: set[int] = set()
    for part in args.stage_layers.split(","):
        if "-" in part:
            begin, end = part.split("-")
            stage_layers.update(range(int(begin), int(end) + 1))
        elif part:
            stage_layers.add(int(part))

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
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
    rotary = Gemma4TextRotaryEmbedding(config)
    if args.attention_boundary in ("cos", "both"):
        install_cos_rotary(rotary)
    install_attention_boundary(args.attention_boundary)
    position_embeddings = {
        kind: rotary(hidden, position_ids, kind) for kind in set(config.layer_types)
    }
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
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
    if args.stage_dir is not None:
        args.stage_dir.mkdir(parents=True, exist_ok=True)

    hidden_states = []
    for layer in range(config.num_hidden_layers):
        module = load_layer(config, source, artifact, layer, cache, args.expert_arm,
                            args.a16_activations, args.exact_expert_kernel, args.native_matched,
                            "hf_two_round" if args.geglu_contract == "two_round" else "hf_one_round")
        if args.native_arithmetic:
            install_native_arithmetic(module, config, rotary, layer)
        if args.hf_stable_tie:
            install_stable_tie_router(module)
        if layer in stage_layers and args.stage_dir is not None:
            tracer = trace_layer(module, hidden, position_embeddings[config.layer_types[layer]],
                                 masks[config.layer_types[layer]], position_ids, config, layer,
                                 args.native_matched,
                                 "hf_two_round" if args.geglu_contract == "two_round" else "hf_one_round")
            for name, value in tracer.stages.items():
                np.ascontiguousarray(value.numpy(), dtype=np.float32).tofile(
                    args.stage_dir / f"layer{layer:02d}_{name}.f32")
            if args.stage_full:
                for name, value in tracer.full.items():
                    full = value
                    if full.dim() >= 2 and full.shape[0] == 1:
                        full = full[0]
                    np.ascontiguousarray(full.reshape(-1).float().numpy(), dtype=np.float32).tofile(
                        args.stage_dir / f"layer{layer:02d}_{name}_full.f32")
        else:
            hidden = module(
                hidden,
                per_layer_input=None,
                shared_kv_states={},
                position_embeddings=position_embeddings[config.layer_types[layer]],
                attention_mask=masks[config.layer_types[layer]],
                position_ids=position_ids,
            )
        if layer in stage_layers and args.stage_dir is not None:
            hidden = tracer.raw["output"]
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
    np.save(args.out / "hf_logits.npy", hf_logits)
    np.save(args.out / "hf_hidden.npy", hf_hidden)

    native_logits = np.fromfile(args.native_dir / "logits.f32", dtype=np.float32).reshape(hf_logits.shape)
    native_hidden = np.fromfile(args.native_dir / "hidden.f32", dtype=np.float32)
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
    if args.native_matched:
        representation = (
            "native-matched diagnostic: source BF16 dense/router/norm/attention, exact FP32 represented "
            "expert weights, native A16 K64 dot, "
            + ("HF two-round (BF16 activation then BF16 product) GeGLU"
               if args.geglu_contract == "two_round" else "one-round FP32 GeGLU")
            + " and canonical RNE combine; this is not an HF-conformance arm")
    elif args.expert_arm == "repr_fp32":
        representation = ("source BF16 dense/router/norm/attention; exact FP32 represented expert "
                          "weights with BF16 expert output boundaries (bounded selected-expert "
                          "functional wrapper)")
    else:
        representation = ("source BF16 dense/router/norm/attention; artifact q4_g64 bank dequantized "
                          "to BF16")
    if args.hf_stable_tie:
        representation += ("; actual HF router math with exact ties resolved to the lower expert id "
                           "(HF stable-tie diagnostic)")
    report = {
        "tokens": tokens,
        "positions": positions,
        "expert_arm": args.expert_arm,
        "attention_arm": "native-fp32" if args.native_arithmetic else "hf-eager-bf16-weights",
        "expert_activations": "a16" if args.a16_activations else "bf16",
        "expert_kernel": "native-a16-k64" if args.exact_expert_kernel else "torch-linear",
        "oracle": "native-matched-diagnostic" if args.native_matched else "hf-or-native-arm",
        "geglu_contract": args.geglu_contract if args.native_matched else "hf-actual",
        "hf_stable_tie": bool(args.hf_stable_tie),
        "hf_stable_tie_provenance": hf_stable_tie_provenance() if args.hf_stable_tie else None,
        "attention_boundary": args.attention_boundary,
        "attention_boundary_provenance": attention_boundary_provenance(args.attention_boundary),
        "geglu_factor_held": "actual-hf-two-round" if not args.native_matched else "selected-native-diagnostic",
        "native_comparator_geglu": "native-one-round",
        "hidden_rel_l2": hidden_errors,
        "logits_rel_l2": logits_errors,
        "hidden_rel_l2_max": max(hidden_errors),
        "hidden_rel_l2_max_layer": int(np.argmax(hidden_errors)),
        "logits_rel_l2_max": max(logits_errors),
        "logits_rel_l2_max_position": positions[int(np.argmax(logits_errors))],
        "hidden_tolerance": 2.0 ** -6,
        "logits_tolerance": 2.0 ** -6,
        "native_argmax": native_argmax,
        "hf_argmax": hf_argmax,
        "argmax_agreement": agreement,
        "passed": max(hidden_errors) <= 2.0 ** -6 and max(logits_errors) <= 2.0 ** -6,
        "first_hidden_exceed_layer": next(
            (index for index, value in enumerate(hidden_errors) if value > 2.0 ** -6), None
        ),
        "first_logits_exceed_position": next(
            (positions[index] for index, value in enumerate(logits_errors) if value > 2.0 ** -6), None
        ),
        "representation": representation,
    }
    (args.out / args.report_name).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    artifact.close()
    source.close()
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
