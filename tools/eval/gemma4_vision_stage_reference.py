"""Per-stage HF reference for the Gemma 4 vision tower's layer-0 parity debugging.

Reads one G4VC case file (patches + positions, exactly the C++ tower's input bytes), runs
transformers' Gemma4VisionModel on the checkpoint's vision weights, and dumps every stage the
C++ tower's --dump-stages captures as float32 .npy files of HF's own layouts:

    patch_scaled   [T, 768]     2*(x-0.5), bf16-rounded
    patch_proj     [T, H]       input_proj output, before the position add
    pos_added      [T, H]       patch_embedder output
    input_norm     [T, H]       layer 0 input_layernorm
    q/k/v          [T, 16, D]   q/k/v_proj outputs
    q/k/v_normed   [T, 16, D]   after q_norm/k_norm/v_norm
    q/k_rotated    [T, 16, D]   after the 2-D RoPE
    attended       [T, 1152]    attention output (o_proj's input, head-major per token)
    o_projected    [T, H]       o_proj output
    post_attn_normed [T, H]     post_attention_layernorm output
    attn_residual  [T, H]       x after the attention residual add
    mlp_out        [T, H]       down_proj output
    layer_out      [T, H]       x after the FF residual add

CPU by default (a light CPU-only torch run: no GPU lease needed). Usage:
    gemma4_vision_stage_reference.py --checkpoint DIR --case case.bin --out-dir DIR [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import Gemma4TextConfig, Gemma4VisionConfig
from transformers.models.gemma4 import modeling_gemma4 as mg
from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

VISION_PREFIX = "model.vision_tower."


def read_case(path: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    with path.open("rb") as handle:
        magic = handle.read(4)
        assert magic == b"G4VC", magic
        version, cols, rows, patches = struct.unpack("<IiiI", handle.read(16))
        assert version == 1, version
        pixels = np.frombuffer(handle.read(patches * 768 * 2), dtype="<u2").copy()
        positions = np.frombuffer(handle.read(patches * 2 * 4), dtype="<i4").copy()
    return pixels.reshape(patches, 768), positions.reshape(patches, 2), cols, rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = json.loads((args.checkpoint / "config.json").read_text())
    vision_config = Gemma4VisionConfig(**config["vision_config"])
    vision_config._attn_implementation = "eager"
    vision_config.attn_implementation = "eager"
    dtype = torch.bfloat16

    patch_bits, positions, _cols, _rows = read_case(args.case)
    T = patch_bits.shape[0]
    pixel_values = torch.from_numpy(patch_bits.astype(np.uint16)).view(torch.bfloat16)
    position_ids = torch.from_numpy(positions.astype(np.int64))

    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    wanted = {key for key in index["weight_map"] if key.startswith(VISION_PREFIX)}
    tensors: dict[str, torch.Tensor] = {}
    opened: dict[Path, object] = {}
    try:
        for key in sorted(wanted):
            shard_path = args.checkpoint / index["weight_map"][key]
            if shard_path not in opened:
                opened[shard_path] = safe_open(shard_path, framework="pt", device="cpu")
            tensors[key] = opened[shard_path].get_tensor(key)
    finally:
        for shard in opened.values():
            del shard

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    vision = Gemma4VisionModel(vision_config).to(device=device, dtype=dtype)
    state = {key[len(VISION_PREFIX):]: value.to(dtype) for key, value in tensors.items()
             if key.endswith(".weight") or key.endswith("std_bias") or key.endswith("std_scale")
             or "position_embedding_table" in key}
    missing, unexpected = vision.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected vision tensors: {unexpected}")
    if missing and any(not name.endswith(("inv_freq", "original_inv_freq")) for name in missing):
        raise RuntimeError(f"missing vision tensors: {missing}")

    out: dict[str, torch.Tensor] = {}

    def save(name: str, tensor: torch.Tensor) -> None:
        out[name] = tensor.detach().to("cpu", torch.float32).contiguous()

    layer0 = vision.encoder.layers[0]
    attention = layer0.self_attn

    def flat_hook(name: str, module):
        def capture(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            save(name, tensor[0])
        return module.register_forward_hook(capture)

    flat_hook("patch_proj", vision.patch_embedder.input_proj)
    flat_hook("pos_added", vision.patch_embedder)
    flat_hook("input_norm", layer0.input_layernorm)
    flat_hook("q", attention.q_proj)
    flat_hook("k", attention.k_proj)
    flat_hook("v", attention.v_proj)
    flat_hook("q_normed", attention.q_norm)
    flat_hook("k_normed", attention.k_norm)
    flat_hook("v_normed", attention.v_norm)
    flat_hook("o_projected", attention.o_proj)
    flat_hook("post_attn_normed", layer0.post_attention_layernorm)
    flat_hook("layer_out", layer0)

    def pre_hook(name: str, module):
        def capture(_module, inputs):
            save(name, inputs[0][0])
        return module.register_forward_pre_hook(capture)

    pre_hook("attended", attention.o_proj.linear)
    pre_hook("attn_residual", layer0.pre_feedforward_layernorm)
    pre_hook("mlp_out", layer0.post_feedforward_layernorm)

    # The RoPE outputs: patch the module-global helper and match the input tensor against the
    # q_normed capture's storage (q is rotated first, then k).
    out_ptrs: dict[str, int] = {}

    def ptr_hook(name: str, module):
        def capture(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            out_ptrs[name] = tensor[0].reshape(-1).data_ptr()
            save(name, tensor[0])
        return module.register_forward_hook(capture)

    ptr_hook("q_normed", attention.q_norm)
    ptr_hook("k_normed", attention.k_norm)

    original_rope = mg.apply_multidimensional_rope

    rope_budget = [2]  # layer 0 only: the first two rope calls are its q then its k

    def rope_wrapper(x, cos, sin, position_ids, unsqueeze_dim=2):
        result = original_rope(x, cos, sin, position_ids, unsqueeze_dim)
        if rope_budget[0] > 0 and x.ndim == 4 and x.shape[0] == 1:
            rope_budget[0] -= 1
            save("k_rotated" if rope_budget[0] == 0 else "q_rotated", result[0])
        return result

    mg.apply_multidimensional_rope = rope_wrapper
    try:
        # patch_scaled, computed exactly as HF's forward does (bf16 in, bf16 out)
        save("patch_scaled", (2 * (pixel_values - 0.5)).to(dtype))
        with torch.no_grad():
            vision(pixel_values=pixel_values.unsqueeze(0).to(device=device, dtype=dtype),
                   pixel_position_ids=position_ids.unsqueeze(0).to(device))
    finally:
        mg.apply_multidimensional_rope = original_rope

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, tensor in out.items():
        np.save(args.out_dir / f"{name}.npy", tensor.numpy())
        print(f"{name}: {tuple(tensor.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
