"""Production GPU eager BF16 down-input producer for the whole-model GPTQ solve.

The validated route is the capture's eager GeGLU: ``F.linear(x_bf16, gate_up_bf16)``, split into
gate/up, then ``act_fn(gelu_pytorch_tanh)(gate) * up`` in BF16. This module is the single producer
used by the solve; it never computes a down input on the CPU in float32.

Routed rows are gathered in the capture's exact order: the capture used
``one_hot(top_k_index, num_experts).permute(2, 1, 0)[expert]`` and ``torch.where``; this module
repeats that order. All-token rows are the full 512-token window in token order; that is
off-distribution for the expert and is labelled so by the caller.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from transformers.models.gemma4.modeling_gemma4 import ACT2FN

ACT = ACT2FN["gelu_pytorch_tanh"]


def producer_sha256() -> str:
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def routed_token_indices(ids: torch.Tensor, expert: int) -> torch.Tensor:
    """Token indices for one expert in the capture forward's order.

    ``ids`` is the window's int [512, 8] top-k index; ``one_hot(...).permute(2,1,0)[expert]`` is
    [8, 512], exactly the tensor the capture forward ran ``torch.where`` on. The returned token
    indices are in that row-major ``(top_k_pos, token)`` order.
    """
    one_hot = F.one_hot(ids.to(torch.long), num_classes=128).permute(2, 1, 0)
    _, tokens = torch.where(one_hot[expert])
    return tokens


def down_routed(x_window: torch.Tensor, gate_up: torch.Tensor, ids: torch.Tensor, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 routed down input and its token indices, in capture order."""
    tokens = routed_token_indices(ids, expert)
    x_rows = x_window[tokens]
    fused = F.linear(x_rows, gate_up)
    gate, up = fused.chunk(2, dim=-1)
    return ACT(gate) * up, tokens


def gate_up_rows(x_window: torch.Tensor, ids: torch.Tensor, expert: int) -> torch.Tensor:
    return x_window[routed_token_indices(ids, expert)]


def down_all(x_window: torch.Tensor, gate_up: torch.Tensor) -> torch.Tensor:
    """BF16 all-token down input for one expert: all 512 rows in token order."""
    fused = F.linear(x_window, gate_up)
    gate, up = fused.chunk(2, dim=-1)
    return ACT(gate) * up
