"""Shared GPTQ engines for the whole-model expert solve.

Two engines produce the same kind of :class:`expert_quant.QuantizedMatrix` from a
weight, an exact fp16 scale and a pre-accumulated Hessian:

``cpu``
    A bit-identical restatement of LLM Compressor 0.13.0 ``quantize_weight`` for the
    grouped-int, ``actorder=None`` case this packet uses.  The damped Cholesky chain is
    factored out so one Hessian is inverted once and reused by gate/up (and by every
    expert that shares the all-token gate/up Hessian); the per-column loop is inlined
    (the stock path reallocates ``QuantizationArgs`` and dispatches ``fake_quantize`` on
    every column) and can solve gate and up as one stacked matrix.  Arithmetic is kept
    op-for-op, so codes/scales are byte-identical to the stock solver at the same torch
    build and thread count.

``cuda``
    A batched restatement of the same block algorithm on the GPU.  Weights are stacked
    as ``[groups, matrices, rows, columns]``; groups with the same Hessian share one
    inverse under broadcasting.  Reduction order, cuBLAS/cuSOLVER kernels and the
    Hessian accumulation differ from the CPU path, so this engine is *not* bit-identical;
    it is an opt-in speed path measured against the preregistered equivalence report.

The Hessian preparation mirrors ``quantize_weight`` exactly: the zero-diagonal mask pins
the dead block to one (``H[dead, dead] = 1``), damping is ``percdamp * mean(diag(H))``
after that pinning, then ``cholesky -> cholesky_inverse -> cholesky(upper=True)``.  A
first Cholesky that raises (or is non-finite) is the caller's declared weighted fallback;
a later linear-algebra failure becomes the identity inverse, exactly as stock does.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tools.gptq import expert_quant as eq


@dataclass
class PreparedHessian:
    """One inverted Hessian and the dead-column mask that belongs with it."""

    hinv: torch.Tensor | None
    dead: torch.Tensor
    ok: bool
    identity_fallback: bool = False


def prepare_hessian(hessian: torch.Tensor, percdamp: float = 0.01) -> PreparedHessian:
    """The stock ``quantize_weight`` Cholesky chain for one Hessian.

    ``ok`` is False only when the first factor fails or is non-finite, which is when the
    caller must use its preregistered weighted-RTN fallback.  A failure after the first
    factor reproduces stock's identity inverse.
    """
    h = hessian.detach().clone()
    dead = torch.diag(h) == 0
    if bool(dead.any()):
        h[dead, dead] = 1.0
    try:
        damp = percdamp * torch.mean(torch.diag(h))
        index = torch.arange(h.shape[0], device=h.device)
        h[index, index] += damp
        factor = torch.linalg.cholesky(h)
    except torch._C._LinAlgError:
        return PreparedHessian(None, dead, False)
    if not bool(torch.isfinite(factor).all()):
        return PreparedHessian(None, dead, False)
    try:
        hinv = torch.cholesky_inverse(factor)
        hinv = torch.linalg.cholesky(hinv, upper=True)
    except torch._C._LinAlgError:
        hinv = torch.eye(h.shape[0], dtype=h.dtype, device=h.device)
        return PreparedHessian(hinv, dead, True, identity_fallback=True)
    return PreparedHessian(hinv, dead, True)


def prepare_hessians(hessians: list[torch.Tensor], percdamp: float = 0.01) -> list[PreparedHessian]:
    """Prepare several Hessians one at a time (same result as the single-H chain)."""
    return [prepare_hessian(hessian, percdamp) for hessian in hessians]


def _finish_cpu(solved: torch.Tensor, scale: torch.Tensor, spec: eq.ExpertQuantFormat,
                loss: float) -> eq.QuantizedMatrix:
    codes = eq.codes_from_scale(solved, scale, format=spec, allow_coarse=True)
    reconstructed = (
        codes.to(torch.float32) * scale.to(torch.float32).unsqueeze(-1)
    ).reshape(solved.shape)
    if not torch.equal(reconstructed, solved):
        raise RuntimeError(
            "GPTQ solve is not exactly representable by the chosen fp16 scale; "
            "refusing to store a second quantization"
        )
    return eq.QuantizedMatrix(
        codes=codes,
        scales=scale.to(torch.float16),
        method="gptq",
        n=int(solved.shape[0]),
        format=spec.name,
        loss=loss,
    )


def _block_solve_cpu(weights: torch.Tensor, scales: torch.Tensor, hinv: torch.Tensor,
                     dead: torch.Tensor, spec: eq.ExpertQuantFormat,
                     blocksize: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Stock per-column block loop, row-batched and with ``fake_quantize`` inlined.

    ``weights`` is ``[rows, K]`` float32, ``scales`` ``[rows, K // group]``.  Row count does
    not appear in any in-block reduction, so stacking gate and up changes no arithmetic.
    """
    w = weights.detach().to(torch.float32).clone()
    if bool(dead.any()):
        w[:, dead] = 0.0
    scale = scales.to(torch.float32)
    rows, columns = w.shape
    qmin, qmax = float(spec.qmin), float(spec.qmax)
    group_of = torch.arange(columns, dtype=torch.long) // spec.group_size
    losses = torch.zeros(rows, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, columns, blocksize):
            stop = min(start + blocksize, columns)
            count = stop - start
            w1 = w[:, start:stop].clone()
            q1 = torch.zeros_like(w1)
            err1 = torch.zeros_like(w1)
            losses1 = torch.zeros_like(w1)
            hinv1 = hinv[start:stop, start:stop]
            for index in range(count):
                column = start + index
                values = w1[:, index]
                divisor = scale[:, group_of[column]]
                quantized = torch.round(torch.clamp(values / divisor, qmin, qmax)) * divisor
                q1[:, index] = quantized
                diagonal = hinv1[index, index]
                losses1[:, index] = (values - quantized) ** 2 / diagonal ** 2
                error = (values - quantized) / diagonal
                w1[:, index:] -= error.unsqueeze(1) * hinv1[index, index:]
                err1[:, index] = error
            w[:, start:stop] = q1
            losses += torch.sum(losses1, 1) / 2
            if stop < columns:
                w[:, stop:] -= err1.matmul(hinv[start:stop, stop:])
    return w, losses


def solve_cpu(weights: list[torch.Tensor], scales: list[torch.Tensor],
              hessian: torch.Tensor, *, format: str, blocksize: int = 128,
              prepared: PreparedHessian | None = None) -> list[eq.QuantizedMatrix]:
    """Solve one or more matrices that share a Hessian (e.g. gate and up)."""
    spec = eq.expert_format(format, allow_coarse=True)
    prepared = prepare_hessian(hessian) if prepared is None else prepared
    if not prepared.ok:
        raise RuntimeError("solve_cpu called with an unusable Hessian")
    if len(weights) == 1:
        solved, losses = _block_solve_cpu(
            weights[0], scales[0], prepared.hinv, prepared.dead, spec, blocksize
        )
        return [_finish_cpu(solved, scales[0], spec, float(losses.sum()))]
    stacked_w = torch.cat([item.detach().to(torch.float32) for item in weights], dim=0)
    stacked_s = torch.cat([item.to(torch.float32) for item in scales], dim=0)
    solved, losses = _block_solve_cpu(
        stacked_w, stacked_s, prepared.hinv, prepared.dead, spec, blocksize
    )
    results = []
    offset = 0
    for item_w, item_s in zip(weights, scales):
        rows = int(item_w.shape[0])
        results.append(_finish_cpu(
            solved[offset:offset + rows], item_s, spec,
            float(losses[offset:offset + rows].sum()),
        ))
        offset += rows
    return results


# --------------------------------------------------------------------------------------
# CUDA engine


def prepare_hessians_cuda(hessians: torch.Tensor, percdamp: float = 0.01) -> list[PreparedHessian]:
    """Batched equivalent of :func:`prepare_hessians` for ``[experts, K, K]`` cuda input."""
    if hessians.dim() != 3:
        raise ValueError("batched Hessians must be [experts, K, K]")
    count, columns, _ = hessians.shape
    h = hessians.detach().clone()
    diagonal = torch.diagonal(h, dim1=-2, dim2=-1)
    dead = diagonal == 0
    for expert in range(count):
        mask = dead[expert]
        if bool(mask.any()):
            indices = torch.nonzero(mask, as_tuple=False).flatten()
            h[expert][indices[:, None], indices] = 1.0
    diagonal = torch.diagonal(h, dim1=-2, dim2=-1)
    damp = percdamp * diagonal.mean(dim=-1)
    diagonal.add_(damp.unsqueeze(-1))
    try:
        factor = torch.linalg.cholesky(h)
    except torch._C._LinAlgError:
        return [prepare_hessian(hessians[expert], percdamp) for expert in range(count)]
    finite = torch.isfinite(factor).all(dim=(-1, -2))
    try:
        inverse = torch.cholesky_inverse(factor)
        inverse = torch.linalg.cholesky(inverse, upper=True)
    except torch._C._LinAlgError:
        return [
            prepare_hessian(hessians[expert], percdamp) if not bool(finite[expert])
            else _identity_prepared(h[expert], dead[expert])
            for expert in range(count)
        ]
    results: list[PreparedHessian] = []
    for expert in range(count):
        if not bool(finite[expert]):
            results.append(PreparedHessian(None, dead[expert], False))
        else:
            results.append(PreparedHessian(inverse[expert], dead[expert], True))
    return results


def _identity_prepared(h: torch.Tensor, dead: torch.Tensor) -> PreparedHessian:
    identity = torch.eye(h.shape[0], dtype=h.dtype, device=h.device)
    return PreparedHessian(identity, dead, True, identity_fallback=True)


def solve_cuda(weights: torch.Tensor, scales: torch.Tensor, hinv: torch.Tensor,
               dead: torch.Tensor, *, format: str,
               blocksize: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched stock block loop on the GPU.

    ``weights`` ``[G, M, R, K]`` float32; ``scales`` ``[G, M, R, K // group]``;
    ``hinv`` ``[G, K, K]``; ``dead`` ``[G, K]``.  ``G`` groups share a Hessian; the ``M``
    axis holds matrices that are independent per row (gate/up, or many experts that share
    the all-token Hessian).  Returns the quantized float32 weights and per-row losses.
    """
    spec = eq.expert_format(format, allow_coarse=True)
    if weights.dim() != 4 or scales.dim() != 4:
        raise ValueError("cuda solve expects [groups, matrices, rows, columns]")
    groups, matrices, rows, columns = weights.shape
    w = weights.detach().to(torch.float32).clone()
    dead_mask = dead[:, None, None, :]
    if bool(dead.any()):
        w.masked_fill_(dead_mask.expand_as(w), 0.0)
    scale = scales.detach().to(torch.float32)
    qmin, qmax = float(spec.qmin), float(spec.qmax)
    group_of = (torch.arange(columns, device=w.device, dtype=torch.long)
                // spec.group_size)
    losses = torch.zeros(groups, matrices, rows, dtype=torch.float32, device=w.device)
    with torch.no_grad():
        for start in range(0, columns, blocksize):
            stop = min(start + blocksize, columns)
            count = stop - start
            w1 = w[:, :, :, start:stop].clone()
            q1 = torch.zeros_like(w1)
            err1 = torch.zeros_like(w1)
            losses1 = torch.zeros_like(w1)
            hinv1 = hinv[:, start:stop, start:stop]
            diagonal = torch.diagonal(hinv1, dim1=-2, dim2=-1)
            for index in range(count):
                column = start + index
                values = w1[:, :, :, index]
                divisor = scale[:, :, :, group_of[column]]
                quantized = torch.round(
                    torch.clamp(values / divisor, qmin, qmax)
                ) * divisor
                q1[:, :, :, index] = quantized
                errors = (values - quantized)
                losses1[:, :, :, index] = errors ** 2 / diagonal[:, index, None, None] ** 2
                err = errors / diagonal[:, index, None, None]
                w1[:, :, :, index:] -= (
                    err.unsqueeze(-1)
                    * hinv1[:, index, index:].unsqueeze(1).unsqueeze(1)
                )
                err1[:, :, :, index] = err
            w[:, :, :, start:stop] = q1
            losses += losses1.sum(dim=-1) / 2
            if stop < columns:
                w[:, :, :, stop:] -= torch.matmul(err1, hinv[:, start:stop, stop:].unsqueeze(1))
    return w, losses


def finish_cuda(solved: torch.Tensor, scale: torch.Tensor,
                spec: eq.ExpertQuantFormat, loss: float) -> eq.QuantizedMatrix:
    """Move one solved matrix to the host and express it as exact signed codes."""
    return _finish_cpu(solved.detach().to("cpu", torch.float32),
                       scale.detach().to("cpu", torch.float16), spec, loss)
