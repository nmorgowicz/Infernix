"""HF transformers LM-side reference for Gemma 4 image prompts (design §6.5, slice V4).

Runs `Gemma4ForConditionalGeneration` (the source checkpoint, read-only) on the token ids infernix scored
(`gemma4_vision_prefill_real_test score` with INFERNIX_VISION_OUT) and the same image, then writes the FP32 logits of the
answer positions in the layout the engine wrote its own:

    <tag>.hf_<dtype>.logits.npy   float32 [positions, vocab], row i = the distribution of token first_target + i

The image goes through the checkpoint's own Gemma4ImageProcessor at the budget the prompt was built with, so the tower
sees the processor's pixels; HF builds the sliding layers' bidirectional image mask from mm_token_type_ids.
`--dtype bf16` is HF's native run; `--dtype fp32` computes in FP32 from the same BF16 weights (the control: the noise
floor of HF's own bf16). Weights beyond the GPU budget stream from CPU RAM and then disk (accelerate offload), so a
26B checkpoint runs on a 32 GB card with 64 GB of RAM. One model load serves every `--tag`; the tag's meta file says
whether it has an image.

Usage: gemma4_vision_logit_reference.py --checkpoint DIR --dir OUTDIR --tag image_bf16_c512 text_bf16_c512 --image bars.png
           [--dtype bf16|fp32] [--budget 280] [--gpu-gib 26] [--cpu-gib 20] [--offload DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Gemma4ForConditionalGeneration, Gemma4ImageProcessor


def run_tag(model, processor, args, tag: str, dtype) -> None:
    meta = json.loads((args.dir / f"{tag}.meta.json").read_text())
    ids = np.fromfile(args.dir / f"{tag}.ids.bin", dtype=np.int32)
    assert ids.size == meta["tokens"], (ids.size, meta)
    first_target, positions = meta["first_target"], meta["positions"]
    input_ids = torch.tensor(ids, dtype=torch.long)[None]
    kwargs = {}
    if not meta["text_only"]:
        prepared = processor(images=[Image.open(args.image or meta["image"]).convert("RGB")],
                             max_soft_tokens=args.budget, return_tensors="pt")
        soft = int(prepared["num_soft_tokens_per_image"][0])
        assert soft == meta["vision_tokens"], (soft, meta["vision_tokens"])
        image_token = model.config.image_token_id
        assert int((input_ids == image_token).sum()) == soft, "the ids hold a different number of image tokens"
        # The tower sees BF16 patches (the engine's payload is the processor's 1/255 rescale rounded to BF16).
        kwargs["pixel_values"] = prepared["pixel_values"].to(dtype)
        kwargs["image_position_ids"] = prepared["image_position_ids"]
        kwargs["mm_token_type_ids"] = (input_ids == image_token).long()
    with torch.no_grad():
        keep = slice(first_target - 1, first_target - 1 + positions)
        out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False,
                    logits_to_keep=keep, **kwargs)
    logits = out.logits[0].float().cpu().numpy()
    assert logits.shape[0] == positions, logits.shape
    target = args.dir / f"{tag}.hf_{args.dtype}.logits.npy"
    np.save(target, logits)
    print(f"wrote {target} {logits.shape}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dir", required=True, type=Path, help="INFERNIX_VISION_OUT directory")
    parser.add_argument("--tag", required=True, nargs="+", help="engine output tags, e.g. image_bf16_c512")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--budget", type=int, default=280)
    parser.add_argument("--gpu-gib", type=float, default=26.0)
    parser.add_argument("--cpu-gib", type=float, default=20.0)
    parser.add_argument("--offload", type=Path, default=Path("C:/AI/CONVERSION/_agent-tmp/vision-v4/offload"))
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    args.offload.mkdir(parents=True, exist_ok=True)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        args.checkpoint, dtype=dtype, device_map="auto",
        max_memory={0: f"{args.gpu_gib}GiB", "cpu": f"{args.cpu_gib}GiB"},
        offload_folder=str(args.offload), attn_implementation="eager")
    model.eval()
    processor = Gemma4ImageProcessor.from_pretrained(args.checkpoint)
    for tag in args.tag:
        run_tag(model, processor, args, tag, dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
