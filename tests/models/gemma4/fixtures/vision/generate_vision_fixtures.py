#!/usr/bin/env python3
"""Regenerate the Gemma 4 vision preprocessing fixtures (image bytes + HF processor expectations).

The images are synthetic and generated here (patterns, gradients, aspect extremes, an alpha plane). The
expectations are transformers' Gemma4ImageProcessor *processor* output:

  * the aspect plan from HF's get_aspect_ratio_preserving_size (the same cap arithmetic),
  * the resized RGB from torchvision's antialiased BICUBIC resize, i.e. the resize the processor's
    backend calls (torchvision is not installed in the tooling venv, so a helper runs in an interpreter
    that has it; see GEMMA4_TORCHVISION_PYTHON),
  * the patch rows and position ids from HF's _preprocess with do_resize=False, fed those RGB bytes.

Hashes (SHA-256, little-endian where the value is not a byte):
  rgb              width * height * 3 bytes, row-major RGB, after the resize.
  positions        patch_count * 2 int32, (x, y) per patch, patch index i = py * cols + px.
  patches_bf16     patch_count * 768 uint16 (BF16 bit patterns), patch row (py, px, c) of the
                   processor's pixel_values (rescaled by 1/255), real patches only (no pad rows).
  patches_f32      the same values as float32, for diagnosing a mismatch.

Reference RGB PNGs are stored for the budgets where the C++ test compares pixels, because the native
resize_bicubic and torchvision's native uint8 kernel are both the Keys a=-0.5 kernel but round
independently (measured at <= 2 LSB); the test allows that and checks the patch stage against the
stored reference exactly.

Run with the tooling venv, no network:

    D:/SCRIPTS/CLAUDE/llama-local-tooling/.venv/Scripts/python.exe generate_vision_fixtures.py

GEMMA4_TORCHVISION_PYTHON overrides the interpreter used for the resize (default: the local
vlm_caption_server venv).
"""
import json
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_torchvision_shim"))

from transformers.models.gemma4.image_processing_gemma4 import (  # noqa: E402
    Gemma4ImageProcessor,
    get_aspect_ratio_preserving_size,
)

BUDGETS = (70, 140, 280, 560, 1120)
PATCH_SIZE = 16
POOLING = 3
# Cases whose resized RGB is stored so the native test can compare pixels, not only hashes.
STORED = {(budget, name) for budget in (70,) for name in
          ("01_white_1x1.png", "02_gradient_64x64.png", "07_alpha_96x144.png",
           "08_chart_240x336.png", "09_odd_123x456.png")}
STORED |= {(280, name) for name in
           ("01_white_1x1.png", "02_gradient_64x64.png", "03_bars_640x480.png",
            "04_noise_1000x137.png", "05_strip_10000x10.png", "06_tall_10x10000.png",
            "07_alpha_96x144.png", "08_chart_240x336.png", "09_odd_123x456.png")}


def gradient(width, height):
    y, x = np.mgrid[0:height, 0:width]
    return np.stack([(x * 4) & 0xFF, (y * 4) & 0xFF, (x * 3 + y * 5) & 0xFF], axis=-1).astype(np.uint8)


def lcg_noise(width, height, seed):
    state = seed & 0xFFFFFFFF
    values = np.empty(width * height * 3, dtype=np.uint8)
    for index in range(values.size):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        values[index] = (state >> 16) & 0xFF
    return values.reshape(height, width, 3)


def bars(width, height):
    image = Image.new("RGB", (width, height), (18, 18, 24))
    draw = ImageDraw.Draw(image)
    step = max(1, width // 7)
    for index in range(7):
        colour = ((index * 37 + 20) & 0xFF, (index * 61 + 90) & 0xFF, (index * 23 + 40) & 0xFF)
        draw.rectangle([index * step, 0, (index + 1) * step - 1, height - 1], fill=colour)
    draw.ellipse([width // 4, height // 4, width // 2, height // 2], fill=(255, 255, 255))
    draw.rectangle([width // 2, height // 2, width - 1, height - 1], outline=(0, 0, 0), width=3)
    return image


def alpha_quadrants(width, height):
    array = np.zeros((height, width, 4), dtype=np.uint8)
    quarter_h, quarter_w = height // 2, width // 2
    array[:quarter_h, :quarter_w] = (240, 20, 20, 0)
    array[:quarter_h, quarter_w:] = (20, 220, 40, 64)
    array[quarter_h:, :quarter_w] = (30, 60, 240, 128)
    array[quarter_h:, quarter_w:] = (250, 250, 250, 255)
    return Image.fromarray(array, "RGBA")


def chart(width, height):
    array = np.zeros((height, width, 3), dtype=np.uint8)
    cell = 12
    for y in range(height):
        for x in range(width):
            if ((x // cell) + (y // cell)) % 2 == 0:
                array[y, x] = (x * 255 // max(1, width - 1), y * 255 // max(1, height - 1), 128)
            else:
                array[y, x] = (40, 200, 60)
    return Image.fromarray(array, "RGB")


def odd_pattern(width, height):
    x = np.arange(width, dtype=np.float64)[None, :]
    y = np.arange(height, dtype=np.float64)[:, None]
    r = (np.sin(x / 7.0) * 0.5 + 0.5) * 255.0
    g = (np.cos(y / 11.0) * 0.5 + 0.5) * 255.0
    b = (np.sin((x + y) / 23.0) * 0.5 + 0.5) * 255.0
    return np.stack(np.broadcast_arrays(r, g, b), axis=-1).round().astype(np.uint8)


IMAGES = {
    "01_white_1x1.png": lambda: Image.new("RGB", (1, 1), (255, 255, 255)),
    "02_gradient_64x64.png": lambda: Image.fromarray(gradient(64, 64), "RGB"),
    "03_bars_640x480.png": lambda: bars(640, 480),
    "04_noise_1000x137.png": lambda: Image.fromarray(lcg_noise(1000, 137, 0x5EED), "RGB"),
    "05_strip_10000x10.png": lambda: Image.fromarray(gradient(10000, 10), "RGB"),
    "06_tall_10x10000.png": lambda: Image.fromarray(np.transpose(gradient(10000, 10), (1, 0, 2)), "RGB"),
    "07_alpha_96x144.png": lambda: alpha_quadrants(96, 144),
    "08_chart_240x336.png": lambda: chart(240, 336),
    "09_odd_123x456.png": lambda: Image.fromarray(odd_pattern(123, 456), "RGB"),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bf16_bytes(values: torch.Tensor) -> bytes:
    return values.to(torch.bfloat16).contiguous().view(torch.int16).numpy().astype("<i2").tobytes()


def main() -> None:
    image_dir = HERE / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for name, factory in IMAGES.items():
        factory().save(image_dir / name)

    # Plan every case first, then resize every case once with the torchvision interpreter.
    cases = []
    jobs = []
    for name, factory in IMAGES.items():
        image = factory()
        for budget in BUDGETS:
            height, width = get_aspect_ratio_preserving_size(
                image.height, image.width, PATCH_SIZE, budget * POOLING * POOLING, POOLING)
            cases.append({"image": name, "budget": budget, "plan": {
                "source_width": image.width,
                "source_height": image.height,
                "width": width,
                "height": height,
                "cols": width // PATCH_SIZE,
                "rows": height // PATCH_SIZE,
                "soft_tokens": (width // PATCH_SIZE) * (height // PATCH_SIZE) // (POOLING * POOLING),
            }})
            jobs.append({"image": str(image_dir / name), "width": width, "height": height})

    torchvision_python = os.environ.get(
        "GEMMA4_TORCHVISION_PYTHON", "D:/AI/apps/vlm_caption_server/venv/Scripts/python.exe")
    if not Path(torchvision_python).is_file():
        raise SystemExit(f"no torchvision interpreter at {torchvision_python}; set GEMMA4_TORCHVISION_PYTHON")
    with tempfile.TemporaryDirectory() as temporary:
        job_file = Path(temporary) / "jobs.json"
        job_file.write_text(json.dumps(jobs), encoding="utf-8")
        result = subprocess.run([torchvision_python, str(HERE / "_torchvision_reference.py"),
                                 str(job_file), temporary], capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(f"resize helper failed ({result.returncode}):\n{result.stdout}\n{result.stderr}")
        processors = {budget: Gemma4ImageProcessor(max_soft_tokens=budget) for budget in BUDGETS}
        reference_dir = HERE / "reference"
        reference_dir.mkdir(parents=True, exist_ok=True)
        for index, case in enumerate(cases):
            plan = case["plan"]
            raw = (Path(temporary) / f"{index}.rgb").read_bytes()
            expected = plan["width"] * plan["height"] * 3
            if len(raw) != expected:
                raise SystemExit(f"resize helper returned {len(raw)} bytes, expected {expected}")
            array = np.frombuffer(raw, dtype=np.uint8).reshape(plan["height"], plan["width"], 3)
            tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
            out = processors[case["budget"]](images=tensor, do_resize=False, return_tensors="pt")
            soft_tokens = int(out["num_soft_tokens_per_image"][0])
            patch_count = soft_tokens * POOLING * POOLING
            if soft_tokens != plan["soft_tokens"]:
                raise SystemExit(f"HF soft tokens {soft_tokens} != plan {plan['soft_tokens']} for {case}")
            patches = out["pixel_values"][0, :patch_count]
            positions = out["image_position_ids"][0, :patch_count].to(torch.int32)
            case["rgb_sha256"] = sha256(raw)
            case["positions_sha256"] = sha256(positions.numpy().astype("<i4").tobytes())
            case["patches_bf16_sha256"] = sha256(bf16_bytes(patches))
            case["patches_f32_sha256"] = sha256(patches.contiguous().numpy().astype("<f4").tobytes())
            if (case["budget"], case["image"]) in STORED:
                relative = f"reference/{case['budget']}_{case['image']}"
                Image.fromarray(array, "RGB").save(reference_dir / f"{case['budget']}_{case['image']}")
                case["rgb_png"] = relative
            print(f"{case['image']} budget {case['budget']}: "
                  f"{plan['width']}x{plan['height']}, {soft_tokens} soft tokens")

    manifest = {
        "note": "Generated by generate_vision_fixtures.py; expectations are transformers Gemma4ImageProcessor "
                "output with torchvision's resize (_torchvision_reference.py).",
        "patch_size": PATCH_SIZE,
        "pooling_kernel_size": POOLING,
        "budgets": list(BUDGETS),
        "images": [{"file": name, "width": factory().width, "height": factory().height}
                   for name, factory in IMAGES.items()],
        "cases": cases,
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} cases to {HERE / 'manifest.json'}")


if __name__ == "__main__":
    main()
