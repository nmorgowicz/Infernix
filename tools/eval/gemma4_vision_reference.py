"""HF transformers reference for the Gemma 4 vision tower (design §7 V2, §6.2/§6.10).

Reads a source checkpoint's vision tower in BF16 (read-only, no downloads), runs transformers'
own Gemma4VisionModel + Gemma4MultimodalEmbedder on a synthetic image prepared by the checkpoint's
processor, and writes one case file for the C++ tower test (`gemma4_vision_real_test`):

    magic  b"G4VC"
    u32 version = 1
    i32 cols, i32 rows, u32 patches = cols * rows
    u16 patches[patches * 768]          patch row (py, px, c), the processor's 1/255 rescale
    i32 positions[patches * 2]          (x, y) 0-based, no padding
    i32 rows_n, i32 text_hidden
    f32 expected[rows_n * text_hidden]  the projector's rows, row-major [rows_n][text_hidden]
    u32 tap_count
    per tap: u32 layer, u16 taps[patches * hidden]   the layer's output, row-major [patches][hidden]

Usage: gemma4_vision_reference.py --checkpoint DIR --budget 280 --out case.bin [--tap-layers 0,12,26]
                                  [--pattern gradient|noise|checker] [--seed N]
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers import Gemma4ImageProcessor, Gemma4TextConfig, Gemma4VisionConfig, Gemma4VisionModel
from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder

VISION_PREFIX = "model.vision_tower."
EMBED_PREFIX = "model.embed_vision."


def synthetic(pattern: str, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    height, width = 480, 640
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    if pattern == "gradient":
        base = np.stack([xs / width, ys / height, 0.5 + 0.5 * np.sin(xs / 40.0)], axis=-1)
        square = (xs > width * 0.25) & (xs < width * 0.75) & (ys > height * 0.25) & (ys < height * 0.75)
        base[square] = np.array([0.9, 0.2, 0.1], dtype=np.float32)
        base *= 0.9
    elif pattern == "noise":
        base = rng.random((height, width, 3), dtype=np.float32)
    elif pattern == "checker":
        cell = 24
        grid = ((xs // cell).astype(np.int32) + (ys // cell).astype(np.int32)) % 2
        base = np.stack([grid, grid, 1.0 - grid], axis=-1).astype(np.float32)
        base = base * 0.85 + 0.05 * rng.random((height, width, 3), dtype=np.float32)
    else:
        raise ValueError(f"unknown pattern {pattern!r}")
    return Image.fromarray((np.clip(base, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def load_sharded(root: Path, keys: set[str]) -> dict[str, torch.Tensor]:
    index = json.loads((root / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    tensors: dict[str, torch.Tensor] = {}
    opened: dict[Path, object] = {}
    try:
        for key in keys:
            shard = opened.setdefault(root / weight_map[key], None)
            if shard is None:
                shard = safe_open(root / weight_map[key], framework="pt", device="cpu")
                opened[root / weight_map[key]] = shard
            tensors[key] = shard.get_tensor(key)
    finally:
        for shard in opened.values():
            del shard
    return tensors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--budget", type=int, default=280)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pattern", default="gradient")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tap-layers", default="0,12,26")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = json.loads((args.checkpoint / "config.json").read_text())
    vision_config = Gemma4VisionConfig(**config["vision_config"])
    text_config = Gemma4TextConfig(**config["text_config"])
    vision_config._attn_implementation = "eager"
    vision_config.attn_implementation = "eager"
    dtype = torch.bfloat16

    processor = Gemma4ImageProcessor.from_pretrained(args.checkpoint)
    prepared = processor(images=[synthetic(args.pattern, args.seed)], max_soft_tokens=args.budget,
                         return_tensors="pt")
    real = int(prepared["num_soft_tokens_per_image"][0]) * 9
    # The engine's payload is BF16 (the frontend stores the processor's 1/255 rescale as BF16); feed
    # the reference the same bytes so both towers see one input.
    patches = prepared["pixel_values"][0, :real].to(torch.bfloat16)
    positions = prepared["image_position_ids"][0, :real]
    patch_height = int(positions[:, 1].max()) + 1
    patch_width = int(positions[:, 0].max()) + 1

    wanted = {key for key in json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
              if key.startswith(VISION_PREFIX) or key.startswith(EMBED_PREFIX)}
    tensors = load_sharded(args.checkpoint, wanted)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vision = Gemma4VisionModel(vision_config).to(device=device, dtype=dtype)
    state = {key[len(VISION_PREFIX):]: value for key, value in tensors.items() if key.startswith(VISION_PREFIX)}
    missing, unexpected = vision.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected vision tensors: {unexpected}")
    if missing and any(not name.endswith(("inv_freq", "original_inv_freq")) for name in missing):
        raise RuntimeError(f"missing vision tensors: {missing}")
    embedder = Gemma4MultimodalEmbedder(vision_config, text_config).to(device=device, dtype=dtype)
    embed_state = {}
    for key, value in tensors.items():
        if key.startswith(EMBED_PREFIX):
            embed_state[key[len(EMBED_PREFIX):]] = value
    embedder.load_state_dict(embed_state, strict=True)

    taps_requested = [int(value) for value in args.tap_layers.split(",") if value]
    taps: dict[int, torch.Tensor] = {}

    def hook(layer: int):
        def capture(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            taps[layer] = hidden[0].detach().to("cpu", torch.bfloat16).contiguous()
        return capture

    for layer in taps_requested:
        vision.encoder.layers[layer].register_forward_hook(hook(layer))

    with torch.no_grad():
        output = vision(pixel_values=patches.unsqueeze(0).to(device, dtype),
                        pixel_position_ids=positions.unsqueeze(0).to(device))
        # The pooler's boolean mask flattens [1, P, H] to [P, H]; the projector keeps that shape.
        rows = embedder(output.last_hidden_state.to(dtype)).float().cpu()

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as handle:
        handle.write(b"G4VC")
        handle.write(struct.pack("<IiiI", 1, patch_width, patch_height, real))
        handle.write(patches.view(torch.int16).numpy().view(np.uint16).tobytes())
        handle.write(positions.to(torch.int32).numpy().tobytes())
        handle.write(struct.pack("<ii", rows.shape[0], rows.shape[1]))
        handle.write(rows.contiguous().numpy().astype("<f4").tobytes())
        handle.write(struct.pack("<I", len(taps)))
        for layer in sorted(taps):
            handle.write(struct.pack("<I", layer))
            handle.write(taps[layer].view(torch.int16).numpy().view(np.uint16).tobytes())

    print(f"{out}: {patch_width}x{patch_height} patches={real} rows={rows.shape[0]} "
          f"taps={sorted(taps)} last_row_norm={float(rows[-1].norm()):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
