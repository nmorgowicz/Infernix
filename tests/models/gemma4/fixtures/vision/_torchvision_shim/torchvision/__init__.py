"""Minimal torchvision stand-in for the Gemma 4 vision fixture generator.

transformers' Gemma4ImageProcessor imports ``torchvision.transforms.v2.functional`` and uses ``resize``
(and, on other paths, ``normalize``/``pad``/``crop``); ``transformers.image_utils`` imports
``torchvision.io`` and ``torchvision.transforms.functional`` at module load. The tooling venv has no
torchvision, so this shim supplies those names on sys.path. ``resize`` runs Pillow's bicubic resampler,
which is the kernel torchvision's antialiased bicubic path reproduces and the native
``media::decode::resize_bicubic`` is a port of. The aspect plan, patchify and position ids are the real
HF code, so the generated fixtures are HF's output.
"""
__version__ = "0.24.1"

from . import io, transforms  # noqa: F401
