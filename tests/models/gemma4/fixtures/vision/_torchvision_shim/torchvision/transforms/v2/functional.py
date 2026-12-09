"""The torchvision.transforms.v2.functional surface Gemma4ImageProcessor and TorchvisionBackend use.

resize() on a uint8 tensor (the path the Gemma 4 processor takes after pil_to_tensor) runs Pillow's
bicubic resampler, i.e. the kernel torchvision's antialiased bicubic resize reproduces. Float tensors
(not used by the Gemma 4 image path) fall back to torch's own interpolation.
"""
from enum import IntEnum

import numpy as np
import torch


class InterpolationMode(IntEnum):
    NEAREST = 0
    NEAREST_EXACT = 0
    LANCZOS = 1
    BILINEAR = 2
    BICUBIC = 3
    BOX = 4
    HAMMING = 5


_PIL_RESAMPLING = {0: "NEAREST", 1: "LANCZOS", 2: "BILINEAR", 3: "BICUBIC", 4: "BOX", 5: "HAMMING"}


def pil_to_tensor(image):
    array = np.array(image)
    if array.ndim == 2:
        array = array[:, :, None]
    return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)


def _resize_uint8(image, height, width, interpolation):
    from PIL import Image

    array = image.permute(1, 2, 0).contiguous().numpy()
    pil = Image.fromarray(np.ascontiguousarray(array))
    resampling = getattr(Image.Resampling, _PIL_RESAMPLING[int(interpolation)])
    pil = pil.resize((int(width), int(height)), resampling)
    out = np.asarray(pil, dtype=np.uint8)
    if out.ndim == 2:
        out = out[:, :, None]
    return torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1)


def resize(image, size, interpolation=InterpolationMode.BILINEAR, antialias=True, **kwargs):
    height, width = int(size[0]), int(size[1])
    if tuple(image.shape[-2:]) == (height, width):
        return image
    if image.dtype == torch.uint8:
        if image.ndim == 3:
            return _resize_uint8(image, height, width, interpolation)
        return torch.stack([_resize_uint8(frame, height, width, interpolation) for frame in image])
    mode = {0: "nearest", 1: "nearest", 2: "bilinear", 3: "bicubic"}.get(int(interpolation), "bilinear")
    return torch.nn.functional.interpolate(image.float(), size=(height, width), mode=mode,
                                           align_corners=False, antialias=bool(antialias))


def normalize(image, mean, std):
    mean = torch.as_tensor(mean, dtype=image.dtype, device=image.device)
    std = torch.as_tensor(std, dtype=image.dtype, device=image.device)
    if mean.ndim == 1:
        mean = mean[:, None, None]
        std = std[:, None, None]
    return (image - mean) / std


def pad(image, padding, fill=0, padding_mode="constant"):
    return torch.nn.functional.pad(image, padding, mode=padding_mode, value=fill)


def crop(image, top, left, height, width):
    return image[..., top:top + height, left:left + width]
