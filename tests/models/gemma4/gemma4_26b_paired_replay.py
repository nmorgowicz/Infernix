#!/usr/bin/env python3
"""Paired layer replay on retained native 26B stage captures (CPU only, no model forward).

For each requested layer, feed the captured native stage input to one HF/native-emulated
operator at a time and compare that operator's output with the captured native output.  This
separates a local operator error from an error propagated from an earlier drifted stage.

The replay uses the native-matched diagnostic boundaries (one-round FP32 GeGLU, canonical BF16
RNE combine, exact A16 K64 expert emulation).  It is not an HF-conformance arm.

Usage:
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
from transformers.masking_utils import create_sliding_window_causal_mask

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


def load_array(directory: Path, layer: int, name: str, full: bool = False, dtype=np.float32):
    suffix = "_full.f32" if full else ".f32"
    return np.fromfile(directory / f"native_layer{layer}_{name}{suffix}", dtype=dtype)


def load_bf(directory: Path, layer: int, name: str, full: bool = False):
    return torch.from_numpy(load_array(directory, layer, name, full)).to(torch.bfloat16)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--full-dir", type=Path, help="optional full-column native stage dir")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", default="0,7,18")
    args = parser.parse_args()

    layers = [int(value) for value in args.layers.split(",") if value]
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    checkpoint = args.checkpoint
    raw = json.loads((checkpoint / "config.json").read_text())["text_config"]
    config = Gemma4TextConfig(**raw)
    config._attn_implementation = "eager"
    source = diag.Shards(checkpoint)
    artifact = diag.Artifact.open(args.artifact)
    rotary = Gemma4TextRotaryEmbedding(config)
    report = {"kind": "gemma4-26b-paired-layer-replay", "layers": {}}

    for layer in layers:
        module = diag.load_layer(config, source, artifact, layer, {}, "repr_fp32", False, True,
                                 True)
        diag.install_native_arithmetic(module, config, rotary, layer)
        layer_type = config.layer_types[layer]
        global_layer = layer_type == "full_attention"
        perm = diag.GLOBAL_PERM
        local = {}

        def record(name, value):
            local[name] = value

        def compare(name, value, native):
            record(name, {"rel_l2": rel_l2(value, native),
                          "max_abs": float(np.max(np.abs(
                              (value.float().numpy() if isinstance(value, torch.Tensor) else value)
                              - (native.float().numpy() if isinstance(native, torch.Tensor) else native))))})

        inp = load_bf(args.native_dir, layer, "input")
        input_norm = load_bf(args.native_dir, layer, "input_norm")
        qkv_native = load_bf(args.native_dir, layer, "qkv_projection")
        o_proj_native = load_bf(args.native_dir, layer, "o_proj")
        post_native = load_bf(args.native_dir, layer, "post_attention_residual")
        router_q_native = load_bf(args.native_dir, layer, "router_normalized")
        router_logits_native = load_bf(args.native_dir, layer, "router_logits")
        ids_native = load_array(args.native_dir, layer, "router_ids", dtype=np.float32).astype(int)
        weights_native = torch.from_numpy(
            load_array(args.native_dir, layer, "router_weights")).float()
        expert_input_native = load_bf(args.native_dir, layer, "expert_input")
        expert_outputs_native = load_bf(args.native_dir, layer, "expert_outputs").reshape(8, 2816)
        moe_native = load_bf(args.native_dir, layer, "moe_out")
        h1_native = load_bf(args.native_dir, layer, "h1")
        h2_native = load_bf(args.native_dir, layer, "h2")
        mixed_native = torch.from_numpy(load_array(args.native_dir, layer, "mixed")).float()
        pre_ffn_native = load_bf(args.native_dir, layer, "pre_ffn_norm")
        dense_gate_native = load_bf(args.native_dir, layer, "dense_gate")
        dense_up_native = load_bf(args.native_dir, layer, "dense_up")
        dense_middle_native = load_bf(args.native_dir, layer, "dense_middle")
        dense_out_native = load_bf(args.native_dir, layer, "dense_out")
        final_norm_native = load_bf(args.native_dir, layer, "final_norm")
        output_native = load_bf(args.native_dir, layer, "output")

        # qkv projection from the captured input norm (one column).
        q = module.self_attn.q_proj(input_norm[None, :].to(torch.bfloat16))[0]
        k = module.self_attn.k_proj(input_norm[None, :].to(torch.bfloat16))[0]
        if global_layer:
            q = diag.permute_head_matrix(q, 16, perm)
            k = diag.permute_head_matrix(k, 2, perm)
            qkv = torch.cat((q, k), dim=0)
        else:
            v = module.self_attn.v_proj(input_norm[None, :].to(torch.bfloat16))[0]
            qkv = torch.cat((q, k, v), dim=0)
        compare("qkv_projection", qkv, qkv_native)

        # Full attention is replayed only when the captured input norm and attention exist.
        if args.full_dir is not None:
            full_path = args.full_dir / f"native_layer{layer}_input_norm_full.f32"
            attn_path = args.full_dir / f"native_layer{layer}_attention_full.f32"
            if full_path.exists() and attn_path.exists():
                full_norm = torch.from_numpy(np.fromfile(full_path, dtype=np.float32)).to(
                    torch.bfloat16).reshape(-1, 2816)
                full_attn = torch.from_numpy(np.fromfile(attn_path, dtype=np.float32)).to(
                    torch.bfloat16).reshape(-1, 4096)
                tokens = full_norm.shape[0]
                position_ids = torch.arange(tokens, dtype=torch.long).unsqueeze(0)
                cos, sin = rotary(torch.zeros(1, tokens, 2816, dtype=torch.bfloat16),
                                  position_ids, layer_type)
                mask = create_sliding_window_causal_mask(
                    config=config, inputs_embeds=full_norm.unsqueeze(0), attention_mask=None,
                    past_key_values=None, position_ids=position_ids)
                captured = {}

                def pre_hook(_module, inputs):
                    captured["attention"] = inputs[0].detach()

                handle = module.self_attn.o_proj.register_forward_pre_hook(pre_hook)
                try:
                    module.self_attn(hidden_states=full_norm.unsqueeze(0),
                                     position_embeddings=(cos, sin), attention_mask=mask,
                                     position_ids=position_ids, shared_kv_states={})
                finally:
                    handle.remove()
                compare("attention", captured["attention"][0], full_attn)
            else:
                local["attention"] = {"status": "absent: capture-column-only native stages"}

        compare("o_proj", module.self_attn.o_proj(
            load_bf(args.native_dir, layer, "attention")[None, :].to(torch.bfloat16))[0],
            o_proj_native)
        post_attn_norm = module.post_attention_layernorm(o_proj_native[None, :].to(torch.bfloat16))[0]
        compare("post_attention_norm_plus_add", (inp + post_attn_norm).to(torch.bfloat16),
                post_native)
        router_q = module.router.norm(post_native[None, :].to(torch.bfloat16))[0] * \
            module.router.scale * module.router.scalar_root_size
        compare("router_q", router_q, router_q_native)
        compare("router_logits", module.router.proj(router_q[None, :].to(torch.bfloat16))[0],
                router_logits_native)
        _, router_weights, router_ids = module.router(post_native[None, :].to(torch.bfloat16))
        record("router_ids_equal", bool(router_ids[0].tolist() == ids_native.tolist()))
        compare("router_weights", router_weights[0].float(), weights_native)
        compare("pre_feedforward_norm_2",
                module.pre_feedforward_layernorm_2(post_native[None, :].to(torch.bfloat16))[0],
                expert_input_native)

        experts = diag.Fp32Experts(artifact, layer, module.mlp.act_fn, False, True, True)
        experts(expert_input_native[None, :].to(torch.bfloat16),
                torch.from_numpy(ids_native).unsqueeze(0), weights_native.unsqueeze(0))
        expert_slots = torch.stack([experts.last_outputs[(0, slot)] for slot in range(8)])
        compare("expert_outputs", expert_slots, expert_outputs_native)
        terms = [(int(ids_native[slot]),
                  expert_outputs_native[slot].float() * weights_native[slot])
                 for slot in range(8)]
        compare("combine", diag.canonical_combine_token(terms), moe_native)
        compare("h2", module.post_feedforward_layernorm_2(moe_native[None, :].to(torch.bfloat16))[0],
                h2_native)
        compare("pre_feedforward_norm",
                module.pre_feedforward_layernorm(post_native[None, :].to(torch.bfloat16))[0],
                pre_ffn_native)
        compare("dense_gate", module.mlp.gate_proj(pre_ffn_native[None, :].to(torch.bfloat16))[0],
                dense_gate_native)
        compare("dense_up", module.mlp.up_proj(pre_ffn_native[None, :].to(torch.bfloat16))[0],
                dense_up_native)
        compare("dense_geglu", diag.one_round_geglu(dense_gate_native, dense_up_native),
                dense_middle_native)
        compare("dense_down", module.mlp.down_proj(
            dense_middle_native[None, :].to(torch.bfloat16))[0], dense_out_native)
        compare("h1", module.post_feedforward_layernorm_1(
            dense_out_native[None, :].to(torch.bfloat16))[0], h1_native)
        compare("mixed", (h1_native + h2_native).to(torch.bfloat16).float(), mixed_native)
        compare("final_norm", module.post_feedforward_layernorm(
            mixed_native.to(torch.bfloat16)[None, :])[0], final_norm_native)
        compare("final_scale", ((post_native + final_norm_native).to(torch.bfloat16)
                                 * module.layer_scalar).to(torch.bfloat16), output_native)
        report["layers"][str(layer)] = local

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    artifact.close()
    source.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
