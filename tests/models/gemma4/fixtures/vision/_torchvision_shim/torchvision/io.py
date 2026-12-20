"""The slice of torchvision.io transformers.image_utils imports at module load (path image loading)."""
from enum import IntEnum

import numpy as np
import torch


class ImageReadMode(IntEnum):
    UNCHANGED = 0
    GRAY = 1
    GRAY_ALPHA = 2
    RGB = 3
    RGBA = 4


_MODES = {0: None, 1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}


def _to_tensor(image):
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[:, :, None]
    return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)


def read_image(path, mode=ImageReadMode.UNCHANGED):
    from PIL import Image

    image = Image.open(path)
    if _MODES[int(mode)] is not None:
        image = image.convert(_MODES[int(mode)])
    return _to_tensor(image)


def decode_image(data, mode=ImageReadMode.UNCHANGED):
    import io as _io
    from PIL import Image

    image = Image.open(_io.BytesIO(bytes(data)))
    if _MODES[int(mode)] is not None:
        image = image.convert(_MODES[int(mode)])
    return _to_tensor(image)
