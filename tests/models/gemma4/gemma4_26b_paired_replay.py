#!/usr/bin/env python3
"""Paired layer replay on retained native 26B stage captures (CPU only, no model forward).

For each requested layer (and, with ``--positions all``, each processed token position), feed the
captured native stage input to one HF/native-emulated operator at a time and compare that
operator's output with the captured native output.  This separates a local operator error from an
error propagated from an earlier drifted stage.

The GeGLU isolation evaluates three explicit boundaries on the *same* captured gate/up pair:

  * ``native_canonical`` -- canonical_math.h::geglu_bf16, the resident 26B boundary;
  * ``hf_one_round``     -- ATen gelu_tanh(gate)*up, one BF16 product rounding (Dprime);
  * ``hf_two_round``     -- actual HF Gemma4TextMLP/Experts: BF16 activation, then BF16 product.

Nothing here is an HF-conformance arm: the expert weights are the exact FP32 represented values and
the projections use the native A16 K64 emulation.

Usage (30 layers x all 7 processed positions, full-column captures):
  python gemma4_26b_paired_replay.py --checkpoint DIR --artifact FILE \
      --full-dir DIR --positions all --layers 0-29 --output FILE

Legacy capture-column mode:
  python gemma4_26b_paired_replay.py --checkpoint DIR --artifact FILE \
      --native-dir DIR --output FILE --layers 0,7,18
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextConfig,
    Gemma4TextRotaryEmbedding,
)
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

ENGINE_ROOT = Path(__file__).resolve().parents[3]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gemma4_26b_hf_text_diagnosis as diag  # noqa: E402


def rel_l2(a, b) -> float:
    a = a.float().numpy().ravel() if isinstance(a, torch.Tensor) else np.asarray(a).ravel()
    b = b.float().numpy().ravel() if isinstance(b, torch.Tensor) else np.asarray(b).ravel()
    return float(np.linalg.norm(a - b) / max(1e-30, np.linalg.norm(b)))


def max_abs(a, b) -> float:
    a = a.float().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
    b = b.float().numpy() if isinstance(b, torch.Tensor) else np.asarray(b)
    return float(np.max(np.abs(a - b)))


def unpermute_heads(values: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Undo the global-layer prope head permutation on a flat [heads*dim] row."""
    dim = int(perm.numel())
    heads = int(values.numel()) // dim
    return values.view(heads, dim)[:, torch.argsort(perm)].reshape(-1)


class StageColumns:
    """One layer's captured stages, addressed by processed position.

    `full` files are column-major [columns][rows]; column p is flat[p*rows:(p+1)*rows].
    """

    def __init__(self, directory: Path, layer: int, full: bool) -> None:
        self.directory = directory
        self.layer = layer
        self.full = full

    def _raw(self, name: str) -> np.ndarray:
        suffix = "_full.f32" if self.full else ".f32"
        return np.fromfile(self.directory / f"native_layer{self.layer}_{name}{suffix}",
                           dtype=np.float32)

    def column(self, name: str, rows: int, position: int) -> torch.Tensor:
        raw = self._raw(name)
        if self.full:
            if raw.size % rows != 0:
                raise ValueError(f"{name}: {raw.size} values are not a multiple of {rows}")
            columns = raw.size // rows
            if position >= columns:
                raise ValueError(f"{name}: position {position} outside {columns} columns")
            chunk = raw[position * rows:(position + 1) * rows]
        else:
            if raw.size != rows:
                raise ValueError(f"{name}: expected {rows} values, found {raw.size}")
            chunk = raw
        return torch.from_numpy(chunk.copy())

    def bf16(self, name: str, rows: int, position: int) -> torch.Tensor:
        return self.column(name, rows, position).to(torch.bfloat16)

    def float(self, name: str, rows: int, position: int) -> torch.Tensor:
        return self.column(name, rows, position).float()

    def ints(self, name: str, rows: int, position: int) -> torch.Tensor:
        return self.column(name, rows, position).numpy().astype(np.int64)

    @property
    def columns(self) -> int:
        if not self.full:
            return 1
        raw = self._raw("input")
        return raw.size // 2816


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path)
    parser.add_argument("--full-dir", type=Path, help="full-column native stage dir (all positions)")
    parser.add_argument("--positions", choices=("last", "all"), default="last")
    parser.add_argument("--replay-attention", action="store_true",
                        help="recompute attention from the captured prefix (native arithmetic wrapper)")
    parser.add_argument("--attention-boundary", choices=("native-arithmetic", "baseline", "cos",
                                                         "weights", "both"),
                        default="native-arithmetic",
                        help="attention arithmetic for the replay: native-arithmetic (existing wrapper) "
                             "or an HF eager-attention single-factor boundary")
    parser.add_argument("--attention-only", action="store_true",
                        help="replay only attention (all layers/positions) and skip expert/dense work")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", default="0,7,18")
    args = parser.parse_args()

    layers = []
    for part in args.layers.split(","):
        if "-" in part:
            begin, end = part.split("-")
            layers.extend(range(int(begin), int(end) + 1))
        elif part:
            layers.append(int(part))

    if args.positions == "all" and args.full_dir is None:
        parser.error("--positions all requires --full-dir")
    if args.full_dir is None and args.native_dir is None:
        parser.error("supply --native-dir or --full-dir")

    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    checkpoint = args.checkpoint
    raw = json.loads((checkpoint / "config.json").read_text())["text_config"]
    config = Gemma4TextConfig(**raw)
    config._attn_implementation = "eager"
    source = diag.Shards(checkpoint)
    artifact = diag.Artifact.open(args.artifact)
    rotary = Gemma4TextRotaryEmbedding(config)
    if args.attention_boundary in ("cos", "both"):
        diag.install_cos_rotary(rotary)
    if args.attention_boundary != "native-arithmetic":
        diag.install_attention_boundary(args.attention_boundary)
    hidden_size = config.hidden_size
    report = {
        "kind": "gemma4-26b-paired-layer-replay",
        "positions": args.positions,
        "attention_replay": bool(args.replay_attention),
        "layers": {},
        "summary": {},
    }

    first_local_delta = None
    layer_dense_delta = {}
    layer_expert_delta = {}

    for layer in layers:
        module = diag.load_layer(config, source, artifact, layer, {}, "repr_fp32", False, True,
                                 True, "native_canonical")
        if args.attention_boundary == "native-arithmetic":
            diag.install_native_arithmetic(module, config, rotary, layer)
        layer_type = config.layer_types[layer]
        global_layer = layer_type == "full_attention"
        perm = diag.GLOBAL_PERM
        stages = StageColumns(args.full_dir if args.full_dir is not None else args.native_dir,
                              layer, args.full_dir is not None)
        position_count = stages.columns if args.positions == "all" else 1
        local = {}

        def compare(store, name, value, native):
            a = value.float() if isinstance(value, torch.Tensor) else torch.as_tensor(value).float()
            b = native.float() if isinstance(native, torch.Tensor) else torch.as_tensor(native).float()
            store[name] = {"rel_l2": rel_l2(a, b), "max_abs": max_abs(a, b)}

        for position in range(position_count):
            stages_position = position if args.full_dir is not None else 0
            record = {}
            inp = stages.bf16("input", hidden_size, stages_position)
            input_norm = stages.bf16("input_norm", hidden_size, stages_position)

            if args.attention_only:
                if args.full_dir is None:
                    raise SystemExit("--attention-only requires --full-dir")
                prefix = torch.stack([
                    stages.bf16("input_norm", hidden_size, q) for q in range(position + 1)
                ]).unsqueeze(0)
                position_ids = torch.arange(position + 1, dtype=torch.long).unsqueeze(0)
                cos, sin = rotary(torch.zeros(1, position + 1, hidden_size, dtype=torch.bfloat16),
                                  position_ids, layer_type)
                mask_fn = create_causal_mask if global_layer else create_sliding_window_causal_mask
                mask = mask_fn(config=config, inputs_embeds=prefix, attention_mask=None,
                               past_key_values=None, position_ids=position_ids)
                captured = {}
                handle = module.self_attn.o_proj.register_forward_pre_hook(
                    lambda _m, inputs: captured.__setitem__("attention", inputs[0].detach()))
                try:
                    module.self_attn(hidden_states=prefix, position_embeddings=(cos, sin),
                                     attention_mask=mask, position_ids=position_ids,
                                     shared_kv_states={})
                finally:
                    handle.remove()
                q_rows = int(module.self_attn.q_proj.out_features)
                attention_native = stages.bf16("attention", q_rows, stages_position)
                if global_layer:
                    attention_native = unpermute_heads(attention_native, perm)
                compare(record, "attention", captured["attention"][0, -1], attention_native)
                local[str(position)] = record
                continue

            # Isolated qkv projection from the captured input norm.
            q = module.self_attn.q_proj(input_norm[None, :].to(torch.bfloat16))[0]
            k = module.self_attn.k_proj(input_norm[None, :].to(torch.bfloat16))[0]
            if global_layer:
                q = diag.permute_head_matrix(q, 16, perm)
                k = diag.permute_head_matrix(k, 2, perm)
                qkv = torch.cat((q, k), dim=0)
            else:
                v = module.self_attn.v_proj(input_norm[None, :].to(torch.bfloat16))[0]
                qkv = torch.cat((q, k, v), dim=0)
            qkv_native = stages.bf16("qkv_projection", int(qkv.numel()), stages_position)
            compare(record, "qkv_projection", qkv, qkv_native)

            if args.replay_attention and args.full_dir is not None:
                # The captured input_norm for positions 0..p is the prefix the native attention saw.
                prefix = torch.stack([
                    stages.bf16("input_norm", hidden_size, q) for q in range(position + 1)
                ]).unsqueeze(0)
                position_ids = torch.arange(position + 1, dtype=torch.long).unsqueeze(0)
                cos, sin = rotary(torch.zeros(1, position + 1, hidden_size, dtype=torch.bfloat16),
                                  position_ids, layer_type)
                mask_fn = create_causal_mask if global_layer else create_sliding_window_causal_mask
                mask = mask_fn(
                    config=config, inputs_embeds=prefix, attention_mask=None,
                    past_key_values=None, position_ids=position_ids)
                captured = {}
                handle = module.self_attn.o_proj.register_forward_pre_hook(
                    lambda _m, inputs: captured.__setitem__("attention", inputs[0].detach()))
                try:
                    module.self_attn(hidden_states=prefix, position_embeddings=(cos, sin),
                                     attention_mask=mask, position_ids=position_ids,
                                     shared_kv_states={})
                finally:
                    handle.remove()
                q_rows = int(module.self_attn.q_proj.out_features)
                attention_native = stages.bf16("attention", q_rows, stages_position)
                if global_layer:
                    # Global layers rotate q/k/v into the prope head order and keep the attention
                    # output there; the HF wrapper's captured pre-o_proj tensor is unpermuted.
                    attention_native = unpermute_heads(attention_native, perm)
                # captured["attention"] is [1, T, q_heads*dim]; use its last position.
                compare(record, "attention",
                        captured["attention"][0, -1], attention_native)

            q_rows = int(module.self_attn.q_proj.out_features)
            attention_native = stages.bf16("attention", q_rows, stages_position)
            if global_layer:
                attention_native = unpermute_heads(attention_native, perm)
            compare(record, "o_proj", module.self_attn.o_proj(
                attention_native[None, :].to(torch.bfloat16))[0],
                stages.bf16("o_proj", hidden_size, stages_position))
            post_attn_norm = module.post_attention_layernorm(
                stages.bf16("o_proj", hidden_size, stages_position)[None, :].to(torch.bfloat16))[0]
            post_native = stages.bf16("post_attention_residual", hidden_size, stages_position)
            compare(record, "post_attention_norm_plus_add",
                    (inp + post_attn_norm).to(torch.bfloat16), post_native)

            router_q = module.router.norm(post_native[None, :].to(torch.bfloat16))[0] * \
                module.router.scale * module.router.scalar_root_size
            compare(record, "router_q", router_q,
                    stages.bf16("router_normalized", hidden_size, stages_position))
            compare(record, "router_logits",
                    module.router.proj(router_q[None, :].to(torch.bfloat16))[0],
                    stages.bf16("router_logits", int(module.router.proj.out_features),
                                stages_position))
            _, router_weights, router_ids = module.router(post_native[None, :].to(torch.bfloat16))
            ids_native = stages.ints("router_ids", 8, stages_position)
            weights_native = stages.float("router_weights", 8, stages_position)
            record["router_ids_equal"] = bool(router_ids[0].tolist() == ids_native.tolist())
            compare(record, "router_weights", router_weights[0].float(), weights_native)
            expert_input_native = stages.bf16("expert_input", hidden_size, stages_position)
            compare(record, "pre_feedforward_norm_2",
                    module.pre_feedforward_layernorm_2(post_native[None, :].to(torch.bfloat16))[0],
                    expert_input_native)

            # Routed experts under the resident canonical boundary, then the same captured input
            # under the HF two-round boundary. The projections are the exact A16 K64 emulation.
            experts = diag.Fp32Experts(artifact, layer, module.mlp.act_fn, False, True, True,
                                       "native_canonical")
            experts(expert_input_native[None, :].to(torch.bfloat16),
                    torch.from_numpy(ids_native).unsqueeze(0), weights_native.unsqueeze(0))
            expert_slots_native = torch.stack([experts.last_outputs[(0, slot)] for slot in range(8)])
            expert_captured = stages.bf16("expert_outputs", hidden_size * 8,
                                          stages_position).reshape(8, hidden_size)
            compare(record, "expert_outputs_native_canonical", expert_slots_native, expert_captured)
            experts.geglu_mode = "hf_two_round"
            experts(expert_input_native[None, :].to(torch.bfloat16),
                    torch.from_numpy(ids_native).unsqueeze(0), weights_native.unsqueeze(0))
            expert_slots_two = torch.stack([experts.last_outputs[(0, slot)] for slot in range(8)])
            compare(record, "expert_outputs_hf_two_round", expert_slots_two, expert_captured)
            expert_delta = rel_l2(expert_slots_two, expert_slots_native)
            record["expert_geglu_two_round_delta"] = expert_delta
            if expert_delta > 0.0:
                layer_expert_delta.setdefault(layer, {})[str(position)] = expert_delta
                if first_local_delta is None:
                    first_local_delta = {"kind": "expert", "layer": layer, "position": position,
                                         "rel_l2": expert_delta}

            # Combine and the block tail from captured tensors.
            terms = [(int(ids_native[slot]), expert_captured[slot].float() * weights_native[slot])
                     for slot in range(8)]
            moe_native = stages.bf16("moe_out", hidden_size, stages_position)
            compare(record, "combine", diag.canonical_combine_token(terms), moe_native)
            h2_native = stages.bf16("h2", hidden_size, stages_position)
            compare(record, "h2",
                    module.post_feedforward_layernorm_2(moe_native[None, :].to(torch.bfloat16))[0],
                    h2_native)
            pre_ffn_native = stages.bf16("pre_ffn_norm", hidden_size, stages_position)
            compare(record, "pre_feedforward_norm",
                    module.pre_feedforward_layernorm(post_native[None, :].to(torch.bfloat16))[0],
                    pre_ffn_native)

            # Dense branch and the three GeGLU boundaries on the same captured gate/up.
            gate = stages.bf16("dense_gate", int(module.mlp.gate_proj.out_features), stages_position)
            up = stages.bf16("dense_up", int(module.mlp.up_proj.out_features), stages_position)
            middle_native = stages.bf16("dense_middle", int(module.mlp.gate_proj.out_features),
                                        stages_position)
            compare(record, "dense_gate",
                    module.mlp.gate_proj(pre_ffn_native[None, :].to(torch.bfloat16))[0], gate)
            compare(record, "dense_up",
                    module.mlp.up_proj(pre_ffn_native[None, :].to(torch.bfloat16))[0], up)
            canonical_middle = diag.canonical_one_round_geglu(gate, up)
            one_round_middle = diag.one_round_geglu(gate, up)
            two_round_middle = diag.hf_two_round_geglu(gate, up)
            compare(record, "dense_geglu_native_canonical", canonical_middle, middle_native)
            compare(record, "dense_geglu_hf_one_round", one_round_middle, middle_native)
            compare(record, "dense_geglu_hf_two_round", two_round_middle, middle_native)
            record["dense_geglu_two_round_delta"] = rel_l2(two_round_middle, canonical_middle)
            record["dense_geglu_act_form_delta"] = rel_l2(one_round_middle, canonical_middle)
            if record["dense_geglu_two_round_delta"] > 0.0:
                layer_dense_delta.setdefault(layer, {})[str(position)] = \
                    record["dense_geglu_two_round_delta"]
                if first_local_delta is None:
                    first_local_delta = {"kind": "dense_geglu", "layer": layer,
                                         "position": position,
                                         "rel_l2": record["dense_geglu_two_round_delta"]}
            compare(record, "dense_down",
                    module.mlp.down_proj(middle_native[None, :].to(torch.bfloat16))[0],
                    stages.bf16("dense_out", hidden_size, stages_position))
            h1_native = stages.bf16("h1", hidden_size, stages_position)
            compare(record, "h1",
                    module.post_feedforward_layernorm_1(
                        stages.bf16("dense_out", hidden_size, stages_position)[None, :].to(
                            torch.bfloat16))[0],
                    h1_native)
            compare(record, "mixed", (h1_native + h2_native).to(torch.bfloat16).float(),
                    stages.float("mixed", hidden_size, stages_position))
            mixed_native = stages.float("mixed", hidden_size, stages_position)
            final_norm_native = stages.bf16("final_norm", hidden_size, stages_position)
            compare(record, "final_norm",
                    module.post_feedforward_layernorm(
                        mixed_native.to(torch.bfloat16)[None, :])[0], final_norm_native)
            compare(record, "final_scale",
                    ((post_native + final_norm_native).to(torch.bfloat16)
                     * module.layer_scalar).to(torch.bfloat16),
                    stages.bf16("output", hidden_size, stages_position))
            local[str(position)] = record

        report["layers"][str(layer)] = local

    report["summary"] = {
        "first_local_geglu_delta": first_local_delta,
        "dense_geglu_two_round_delta_by_layer": layer_dense_delta,
        "expert_geglu_two_round_delta_by_layer": layer_expert_delta,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))
    artifact.close()
    source.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
