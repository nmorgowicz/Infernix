"""Resize fixture images with real torchvision, for generate_vision_fixtures.py.

Run by the interpreter that has torchvision (the tooling venv has none):

    <torchvision python> _torchvision_reference.py <jobs.json> <output-dir>

jobs.json is [{"image": path, "width": W, "height": H}, ...]. Each job writes <index>.rgb: the
resized RGB as row-major uint8, which is what torchvision's antialiased BICUBIC resize (native uint8
path on CPU) produces from the Pillow-decoded, RGB-converted source. This is the resize transformers'
Gemma4ImageProcessor calls; the fixture generator feeds the result to the HF processor's patchify and
position-id stage with do_resize=False.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as tvF


def main() -> None:
    jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for index, job in enumerate(jobs):
        image = Image.open(job["image"]).convert("RGB")
        tensor = torch.from_numpy(np.asarray(image)).permute(2, 0, 1).contiguous()
        resized = tvF.resize(
            tensor,
            [int(job["height"]), int(job["width"])],
            interpolation=tvF.InterpolationMode.BICUBIC,
            antialias=True,
        )
        rgb = resized.permute(1, 2, 0).contiguous().numpy().astype(np.uint8)
        (out / f"{index}.rgb").write_bytes(rgb.tobytes())
    print(json.dumps({"count": len(jobs)}))


if __name__ == "__main__":
    main()
