"""Bounded native q4_g64 quantization controls for Gemma 4 MoE experts.

This module is the pure, testable core of the bounded Dark Craving 26B expert-calibration packet
(``docs/plans/20261202-dc-26b-gptq-expert-calibration.md`` in llama-local-tooling). It has no
model or corpus dependency:

* ``rtn_abs`` is the converter's native q4_g64 RTN (max-abs scale, fp16, signed codes).
* ``weighted_rtn`` is the same storage formula with the pinned ``imatrix_mse`` weighted grid scale.
* ``gptq`` is the pinned LLM Compressor GPTQ block solve started from that exact fp16 scale.
* ``pack_matrix`` writes the registered RowSplit payload without re-quantizing.
* ``independent_row_split_oracle`` parses the payload with a separate NumPy implementation.

The default 31B recipe and ``tools/gptq/run_gptq.py`` are untouched; this is an additive,
opt-in proof tool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil

import numpy as np
import torch

FORMAT = "q4_g64_fp16"
GROUP_SIZE = 64
BITS = 4
QMIN = -8
QMAX = 7
K_ALIGNMENT = 128
PLANE_ALIGNMENT = 256
BYTES_PER_GROUP = GROUP_SIZE // 2
FP16_MIN_SUBNORMAL = np.float16(2.0**-24)
_TINY = np.float32(1.1754944e-38)


@dataclass
class QuantizedMatrix:
    """Logical q4_g64 codes/scales plus the control that produced them."""

    codes: torch.Tensor  # int8 [N, K // group_size, group_size], logical K only
    scales: torch.Tensor  # float16 [N, K // group_size], logical K only
    method: str
    n: int
    loss: float | None = None
    fallback: str | None = None

    @property
    def logical_k(self) -> int:
        return self.codes.shape[1] * self.codes.shape[2]

    @property
    def rows(self) -> int:
        return self.codes.shape[0]

    def dequantize(self) -> torch.Tensor:
        return (
            self.codes.to(torch.float32)
            * self.scales.to(torch.float32).unsqueeze(-1)
        ).reshape(self.rows, self.logical_k)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "n": int(self.n),
            "loss": None if self.loss is None else float(self.loss),
            "fallback": self.fallback,
            "rows": int(self.rows),
            "logical_k": int(self.logical_k),
            "groups": int(self.codes.shape[1]),
        }


def _as_fp16_scales(values: np.ndarray) -> torch.Tensor:
    """Round positive float32/float64 scales through binary16 exactly as the native writer does."""
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("scale candidates must be finite")
    raw = values.astype(np.float32).astype(np.float16)
    underflow = (raw == 0) & (values > 0)
    if underflow.any():
        raw = raw.copy()
        raw[underflow] = FP16_MIN_SUBNORMAL
    if np.any((values > 0) & (~np.isfinite(raw) | (raw <= 0))):
        raise ValueError("a scale is not a finite positive binary16 value")
    return torch.from_numpy(raw)


def canonical_max_abs_scales(max_abs: torch.Tensor) -> torch.Tensor:
    """``max_abs / 7`` rounded through binary32 to binary16, zero for a zero group."""
    host = max_abs.detach().cpu().numpy().astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        raw = (host / float(QMAX)).astype(np.float32)
    scales = raw.astype(np.float16)
    underflow = (scales == 0) & (host > 0)
    if underflow.any():
        scales = scales.copy()
        scales[underflow] = FP16_MIN_SUBNORMAL
    return torch.from_numpy(scales)


def codes_from_scale(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Signed native codes for an exact fp16 scale: ``round(w * float32(1/scale))``, clamped."""
    weight = weight.detach().to(torch.float32)
    host_scales = scales.detach().to(torch.float16).cpu().numpy()
    reciprocal = np.zeros(host_scales.shape, dtype=np.float32)
    positive = host_scales != 0
    reciprocal[positive] = (1.0 / host_scales[positive].astype(np.float64)).astype(
        np.float32
    )
    grouped = weight.reshape(weight.shape[0], weight.shape[1] // GROUP_SIZE, GROUP_SIZE)
    codes = np.clip(
        np.rint(grouped.cpu().numpy().astype(np.float32) * reciprocal[:, :, None]),
        QMIN,
        QMAX,
    ).astype(np.int8)
    return torch.from_numpy(codes)


def quantize_rtn_abs(weight: torch.Tensor) -> QuantizedMatrix:
    """The converter's native q4_g64 RTN, logical groups only (padding is added by ``pack_matrix``)."""
    from tools.convert.quantization.groupwise import quantize_matrix

    if weight.dim() != 2 or weight.shape[1] % GROUP_SIZE:
        raise ValueError("RTN q4_g64 needs a rank-2 matrix whose K is a multiple of 64")
    encoded = quantize_matrix(weight, FORMAT, device="cpu")
    logical_groups = weight.shape[1] // GROUP_SIZE
    return QuantizedMatrix(
        codes=encoded.codes[:, :logical_groups].to(torch.int8).clone(),
        scales=encoded.scales[:, :logical_groups].to(torch.float16).clone(),
        method="rtn_abs",
        n=int(weight.shape[0]),
    )


def _grid_scales(
    weight: torch.Tensor,
    importance: torch.Tensor,
    *,
    grid: int = 20,
    maxshrink: float = 0.95,
    patience: int = 5,
    norm: float = 3.0,
) -> torch.Tensor:
    """Pinned ``IMatrixMSEObserver`` grid search, returning per-group fp16 scales.

    The error weights are ``E[x^2]`` per input channel, normalised by their mean, exactly the
    observer's ``_prepare_importance``. The search is the observer's shrink grid over the group
    min/max and its ``fake_quantize`` (group strategy) error, minimised with the p-norm.
    """
    from compressed_tensors.quantization import QuantizationArgs, QuantizationStrategy, fake_quantize

    if importance.numel() != weight.shape[1]:
        raise ValueError("importance must have one value per input channel")
    rows, cols = weight.shape
    groups = cols // GROUP_SIZE
    args = QuantizationArgs(
        num_bits=BITS,
        type="int",
        symmetric=True,
        strategy=QuantizationStrategy.GROUP,
        group_size=GROUP_SIZE,
        actorder=None,
        observer="imatrix_mse",
    )
    observed = weight.detach().to(torch.float32).reshape(1, rows, groups, GROUP_SIZE)
    imp = importance.detach().to(torch.float32).reshape(cols)
    imp = imp / (imp.mean() + _TINY)
    weights = imp.reshape(1, 1, groups, GROUP_SIZE).expand(1, rows, groups, GROUP_SIZE)

    min_val = observed.amin(dim=(0, -1))
    max_val = observed.amax(dim=(0, -1))
    best_error = torch.full(
        min_val.shape, torch.finfo(torch.float32).max, dtype=torch.float32
    )
    best_min = min_val.clone()
    best_max = max_val.clone()
    no_improve = 0
    token_args = QuantizationArgs(
        num_bits=BITS,
        type="int",
        symmetric=True,
        strategy=QuantizationStrategy.TOKEN,
        actorder=None,
        dynamic=True,
    )
    for index in range(max(1, int(maxshrink * grid)) + 1):
        p = 1 - index / grid
        shrink_min = p * min_val
        shrink_max = p * max_val
        scales = torch.maximum(shrink_min.abs(), shrink_max.abs()) / (15.0 / 2.0)
        zero_points = torch.zeros(scales.shape, dtype=torch.int8)
        q = fake_quantize(
            observed, scales.unsqueeze(-1), zero_points.unsqueeze(-1), token_args
        ).float()
        err = (q - observed).abs_().pow_(norm).mul_(weights).sum(dim=(0, -1))
        improved = err < best_error
        if bool(improved.any()):
            best_error[improved] = err[improved]
            best_min[improved] = shrink_min[improved]
            best_max[improved] = shrink_max[improved]
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                break
    max_abs = torch.maximum(best_min.abs(), best_max.abs())
    return canonical_max_abs_scales(max_abs * (float(QMAX) / (15.0 / 2.0)))


def weighted_rtn(
    weight: torch.Tensor,
    importance: torch.Tensor,
    *,
    grid: int = 20,
    maxshrink: float = 0.95,
    patience: int = 5,
    norm: float = 3.0,
) -> QuantizedMatrix:
    """Weighted RTN with the pinned imatrix_mse scale search and exact fp16 code selection."""
    if weight.dim() != 2 or weight.shape[1] % GROUP_SIZE:
        raise ValueError("weighted RTN needs a rank-2 matrix whose K is a multiple of 64")
    scales = _grid_scales(
        weight, importance, grid=grid, maxshrink=maxshrink, patience=patience, norm=norm
    )
    return QuantizedMatrix(
        codes=codes_from_scale(weight, scales),
        scales=scales,
        method="rtn_weighted",
        n=int(weight.shape[0]),
    )


class _StubObserver:
    def __init__(self, scale: torch.Tensor):
        self.scale = scale.to(torch.float32)

    def get_qparams(self) -> dict:
        return {
            "scale": self.scale,
            "zero_point": torch.zeros(self.scale.shape, dtype=torch.int8, device=self.scale.device),
            "global_scale": None,
        }


class _StubModule(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(weight.detach().clone(), requires_grad=False)
        self.weight_observer = _StubObserver(scale)


def hessian_from_inputs(inputs: torch.Tensor) -> torch.Tensor:
    """LLM Compressor's GPTQ Hessian: ``H = 2 * X^T X / n`` in float32.

    ``accumulate_hessian`` scales X by sqrt(2) before the Gram matrix and the runner divides by
    the sample count. This is the same expression; the caller must not divide again.
    """
    if inputs.dim() != 2:
        raise ValueError("Hessian inputs must be rank 2 [tokens, channels]")
    n = inputs.shape[0]
    if n == 0:
        raise ValueError("cannot build a Hessian from zero tokens")
    x = inputs.detach().to(torch.float32)
    return (2.0 / n) * (x.t() @ x)


def hessian_cholesky_ok(hessian: torch.Tensor, percdamp: float = 0.01) -> bool:
    """The pinned solver's damped Cholesky, checked before the solve.

    ``quantize_weight`` catches a Cholesky failure and silently uses an identity inverse (which is
    not the preregistered weighted-RTN fallback). This pre-check makes the declared fallback explicit
    and leaves a solver failure after a passing check as a stop condition.
    """
    h = hessian.detach().clone()
    damp = percdamp * torch.mean(torch.diag(h))
    index = torch.arange(h.shape[0], device=h.device)
    h[index, index] += damp
    try:
        factor = torch.linalg.cholesky(h)
    except torch._C._LinAlgError:
        return False
    return bool(torch.isfinite(factor).all())


def gptq(
    weight: torch.Tensor,
    scale: torch.Tensor,
    hessian: torch.Tensor,
    *,
    blocksize: int = 128,
    percdamp: float = 0.01,
) -> QuantizedMatrix:
    """Pinned LLM Compressor GPTQ block solve started from an exact fp16 scale.

    The stock ``quantize_weight`` is used unchanged; the stub observer returns the already-chosen
    fp16 scale as float32, so code selection and the stored scale are the same quantizer. The
    returned weight is re-expressed as signed codes and checked exactly against ``code * scale``.
    """
    from llmcompressor.modifiers.gptq.gptq_quantize import quantize_weight
    from compressed_tensors.quantization import QuantizationArgs, QuantizationStrategy

    if weight.dim() != 2 or weight.shape[1] % GROUP_SIZE:
        raise ValueError("GPTQ q4_g64 needs a rank-2 matrix whose K is a multiple of 64")
    if scale.shape != (weight.shape[0], weight.shape[1] // GROUP_SIZE):
        raise ValueError("scale shape does not match the logical groups")
    args = QuantizationArgs(
        num_bits=BITS,
        type="int",
        symmetric=True,
        strategy=QuantizationStrategy.GROUP,
        group_size=GROUP_SIZE,
        actorder=None,
    )
    module = _StubModule(weight, scale)
    loss, qdict = quantize_weight(
        module, args, hessian.detach().clone(), blocksize=blocksize, percdamp=percdamp
    )
    solved = qdict["weight"].detach().to(torch.float32).reshape(weight.shape)
    codes = codes_from_scale(solved, scale)
    reconstructed = (
        codes.to(torch.float32) * scale.to(torch.float32).unsqueeze(-1)
    ).reshape(weight.shape)
    if not torch.equal(reconstructed, solved):
        raise RuntimeError(
            "GPTQ solve is not exactly representable by the chosen fp16 scale; "
            "refusing to store a second quantization"
        )
    return QuantizedMatrix(
        codes=codes, scales=scale.to(torch.float16), method="gptq", n=int(weight.shape[0]), loss=float(loss)
    )


def fallback_to_weighted(
    weighted: QuantizedMatrix, reason: str, n: int
) -> QuantizedMatrix:
    """Return the weighted-RTN control labelled with the declared sparse-Hessian fallback."""
    return QuantizedMatrix(
        codes=weighted.codes.clone(),
        scales=weighted.scales.clone(),
        method="gptq",
        n=n,
        loss=None,
        fallback=reason,
    )


def _geometry(rows: int, k: int) -> tuple[int, int, int, int, int, int]:
    """Independent q4_g64 RowSplit geometry: (k_pad, groups, base_bytes, high_offset, scale_offset, payload)."""
    k_pad = int(ceil(k / K_ALIGNMENT) * K_ALIGNMENT)
    if k_pad % GROUP_SIZE:
        raise ValueError("q4_g64 requires a 128-aligned K that is a multiple of 64")
    groups = k_pad // GROUP_SIZE
    base_row = groups * BYTES_PER_GROUP
    base_bytes = rows * base_row
    high_bytes = 0
    high_offset = int(ceil(base_bytes / PLANE_ALIGNMENT) * PLANE_ALIGNMENT)
    scale_offset = high_offset + int(ceil(high_bytes / PLANE_ALIGNMENT) * PLANE_ALIGNMENT)
    scale_bytes = rows * groups * 2
    return k_pad, groups, base_bytes, high_offset, scale_offset, scale_offset + scale_bytes


def pack_matrix(
    rows: int, logical_k: int, codes: torch.Tensor, scales: torch.Tensor
) -> tuple[bytes, torch.Tensor, torch.Tensor]:
    """Write the registered RowSplit payload, adding the registered zero padding group if needed.

    No quantization is performed here. The only write beyond the logical groups is the layout's
    required all-zero padding group (down_proj K=704 -> k_pad 768).
    """
    from tools.artifact.codecs.row_split import encode_row_split
    from tools.artifact.layouts import row_split_geometry

    geometry = row_split_geometry(FORMAT, (rows, logical_k))
    logical_groups = logical_k // GROUP_SIZE
    if tuple(codes.shape) != (rows, logical_groups, GROUP_SIZE):
        raise TypeError(f"codes shape {tuple(codes.shape)} != {(rows, logical_groups, GROUP_SIZE)}")
    if tuple(scales.shape) != (rows, logical_groups):
        raise TypeError(f"scales shape {tuple(scales.shape)} != {(rows, logical_groups)}")
    if codes.dtype != torch.int8 or scales.dtype != torch.float16:
        raise TypeError("codes must be int8 and scales float16")
    pad_groups = geometry.groups_per_row - logical_groups
    if pad_groups < 0:
        raise ValueError("logical groups exceed the registered geometry")
    if pad_groups:
        padded_codes = torch.zeros(
            (rows, geometry.groups_per_row, GROUP_SIZE), dtype=torch.int8
        )
        padded_codes[:, :logical_groups] = codes.cpu()
        padded_scales = torch.zeros((rows, geometry.groups_per_row), dtype=torch.float16)
        padded_scales[:, :logical_groups] = scales.cpu()
    else:
        padded_codes = codes.cpu().contiguous()
        padded_scales = scales.cpu().contiguous()
    payload = encode_row_split(
        padded_codes, padded_scales, FORMAT, (rows, logical_k)
    )
    return payload, padded_codes, padded_scales


def independent_row_split_oracle(
    payload: bytes, rows: int, logical_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Separate NumPy parser of a q4_g64 ``row_split_k128_v1`` payload.

    It deliberately does not import the codec's decode or plane-splitting functions. It reads the
    documented layout: a 256-aligned base nibble plane, no high plane for 4-bit, then the fp16
    scale plane. Nibble 0 is the even element and nibble 1 the odd element; codes are sign-extended
    from 4 bits. Returns logical codes, logical scales and logical dequantized weights (float32).
    """
    k_pad, groups, base_bytes, high_offset, scale_offset, payload_bytes = _geometry(
        rows, logical_k
    )
    if len(payload) != payload_bytes:
        raise ValueError(f"payload is {len(payload)} bytes, expected {payload_bytes}")
    if scale_offset != high_offset:
        raise ValueError("q4_g64 must have no high plane")
    raw = np.frombuffer(payload, dtype=np.uint8)
    if raw.size != payload_bytes:
        raise ValueError("payload is not a contiguous byte buffer")
    base_row = groups * BYTES_PER_GROUP
    base = raw[:base_bytes].reshape(rows, base_row)
    scale_raw = raw[scale_offset:].view("<f2").reshape(rows, groups)
    logical_groups = logical_k // GROUP_SIZE
    codes = np.empty((rows, logical_groups, GROUP_SIZE), dtype=np.int8)
    for row in range(rows):
        packed = base[row].reshape(groups, BYTES_PER_GROUP).astype(np.int16)
        for group in range(logical_groups):
            low = packed[group] & 0x0F
            high = (packed[group] >> 4) & 0x0F
            unsigned = np.empty(GROUP_SIZE, dtype=np.int16)
            unsigned[0::2] = low
            unsigned[1::2] = high
            codes[row, group] = np.where(unsigned >= 8, unsigned - 16, unsigned).astype(
                np.int8
            )
    if np.any(base[:, logical_groups * BYTES_PER_GROUP :]):
        raise ValueError("logical-K padding nibbles are not zero")
    if np.any(scale_raw[:, logical_groups:] != 0):
        raise ValueError("logical-K padding scales are not zero")
    # Plane alignment bytes must be zero too.
    if np.any(raw[base_bytes:scale_offset]):
        raise ValueError("alignment bytes between planes are not zero")
    scales = scale_raw[:, :logical_groups].copy()
    weights = (
        codes.astype(np.float32) * scales.astype(np.float32)[:, :, None]
    ).reshape(rows, logical_k)
    return (
        torch.from_numpy(codes),
        torch.from_numpy(scales),
        torch.from_numpy(weights),
    )


def projection_errors(
    reference_weight: torch.Tensor,
    quantized_weight: torch.Tensor,
    heldout_inputs: torch.Tensor,
) -> dict:
    """Float32 relative Frobenius and MSE of a held-out projection ``X W^T``."""
    x = heldout_inputs.detach().to(torch.float32)
    ref = reference_weight.detach().to(torch.float32)
    quant = quantized_weight.detach().to(torch.float32)
    y = x @ ref.t()
    yq = x @ quant.t()
    diff = y - yq
    sse = float(diff.pow(2).sum())
    energy = float(y.pow(2).sum())
    mse = float(diff.pow(2).mean()) if diff.numel() else float("nan")
    return {
        "relative_frobenius": sse / energy if energy else float("nan"),
        "mse": mse,
        "sse": sse,
        "reference_energy": energy,
        "tokens": int(x.shape[0]),
    }


def weight_errors(reference_weight: torch.Tensor, quantized_weight: torch.Tensor) -> dict:
    ref = reference_weight.detach().to(torch.float32)
    quant = quantized_weight.detach().to(torch.float32)
    diff = ref - quant
    energy = float(ref.pow(2).sum())
    return {
        "relative_frobenius": float(diff.pow(2).sum()) / energy if energy else float("nan"),
        "mse": float(diff.pow(2).mean()),
    }
