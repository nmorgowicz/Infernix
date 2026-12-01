"""Converter-side representation of Gemma 4 26B-A4B routed experts (E1 prerequisite).

This module defines, packs and verifies the fused expert matrices a future Q4/Q5
routed-expert bank consumes. It does **not** make 26B text runnable: no layout is
registered in :mod:`tools.artifact.layouts`, no native binder/opener exists, and
:func:`tools.convert.gemma4.text_config` still raises ``Gemma 4 MoE text is not in
this adapter`` before any dense parameter mapping.

Fused source tensors (verified against every pinned checkpoint header):

    experts.gate_up_proj : BF16 [experts, 2 * intermediate, hidden]
    experts.down_proj    : BF16 [experts, hidden, intermediate]

For expert ``e``, gate is rows ``[0, intermediate)`` and up is rows
``[intermediate, 2 * intermediate)`` of ``gate_up_proj[e]``. Basalt
``tools/convert/checkpoint_gemma4.py`` (``_expert_blobs``: ``gu[:ff]`` gate,
``gu[ff:]`` up) and ninfer-all ``tools/reference/gemma4.py``
(``gelu_tanh(gu[:width]) * gu[width:]``) independently pin that order; the header
shape alone does not.

Bank record, layout name ``gemma4_expert_rs_k64_v1`` (contract only; not registered)::

    record   = gate || up || down || zero padding to record_stride (4096 bytes)
    gate/up  = row_split_k128_v1 payload of logical [intermediate, hidden]
    down     = row_split_k128_v1 payload of logical [hidden, intermediate]

A payload is the existing RowSplit triple ``[codes][256-align][high][256-align]
[binary16 scales]``; its traversal is row, then K group. The K axis is physically
aligned to 128. The bank's group size is 32 or 64 (Q4) or 64 (Q5). Coarse Q4
g128/g256 are refused for the whole bank: ``down_proj``'s logical K is
``intermediate`` (704 for 26B), which is not a multiple of 128, and the native
RowSplit loader refuses a coarse group that does not divide K
(``src/core/weight_view.cpp``: "coarse-group q4 weight requires K divisible by its
group size"). At g64, down pads 704 -> 768 = 11 logical + 1 complete padding
group; at g32, 22 logical + 2 complete padding groups. Gate/up (K = hidden =
2816) need no padding.

Padding contract: physical columns ``[intermediate, k_pad)`` are quantized from
exact zeros, so a padding group has scale ``+0.0`` and all codes ``0``; those
bytes are never read as logical values and their decode is exactly zero. The
record tail between ``down``'s end and ``record_stride`` is zero too.

High precision: ``router.proj.weight``, ``router.scale`` and
``router.per_expert_scale`` are never part of a bank. They stay separate direct
BF16 tensors (exact source bits) widened to FP32 at runtime; ``per_expert_scale``
multiplies the renormalized top-k combine weight after routing, never the stored
expert code or scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
import operator
from collections.abc import Mapping

import torch

from tools.artifact.codecs.row_split import (
    decode_row_split_codes,
    encode_row_split,
    split_row_planes,
)
from tools.artifact.formats import QuantFormat, get_format
from tools.artifact.layouts import (
    EXPERT_RECORD_ALIGNMENT,
    RowSplitGeometry,
    align_up,
    row_split_geometry,
)

from .quantization.groupwise import quantize_matrix

BANK_LAYOUT = "gemma4_expert_rs_k64_v1"
# Q4 g32/g64 and Q5 g64: the K64-scaled integer routes. Anything else is refused below.
BANK_FORMATS = frozenset(("q4_g32_fp16", "q4_g64_fp16", "q5_g64_fp16"))
COARSE_GROUP_FORMATS = frozenset(("q4_g128_fp16", "q4_g256_fp16"))
# Never quantized into the bank; stored as their own direct BF16 objects.
HIGH_PRECISION_ROLES = ("router_proj", "router_scale", "per_expert_scale")
_TEXT_PREFIX = "model.language_model."


@dataclass(frozen=True, slots=True)
class ExpertBankContract:
    """Byte arithmetic and group boundaries of one layer's routed-expert bank."""

    layout: str
    format: str
    group_size: int
    bits: int
    experts: int
    hidden: int
    intermediate: int
    gate: RowSplitGeometry
    down: RowSplitGeometry
    record_bytes: int
    record_stride: int
    layer_bytes: int
    high_precision_bytes: int

    @property
    def down_logical_groups(self) -> int:
        return self.intermediate // self.group_size

    @property
    def down_padding_groups(self) -> int:
        return self.down.groups_per_row - self.down_logical_groups

    @property
    def gate_offset(self) -> int:
        return 0

    @property
    def up_offset(self) -> int:
        return self.gate.payload_bytes

    @property
    def down_offset(self) -> int:
        return self.gate.payload_bytes + self.gate.payload_bytes

    def record_offset(self, expert: int) -> int:
        if not 0 <= expert < self.experts:
            raise IndexError(f"expert {expert} is outside [0, {self.experts})")
        return expert * self.record_stride

    def to_dict(self) -> dict:
        return {
            "layout": self.layout,
            "format": self.format,
            "group_size": self.group_size,
            "bits": self.bits,
            "experts": self.experts,
            "hidden": self.hidden,
            "intermediate": self.intermediate,
            "gate": _geometry_dict(self.gate),
            "down": _geometry_dict(self.down),
            "down_logical_groups": self.down_logical_groups,
            "down_padding_groups": self.down_padding_groups,
            "record_bytes": self.record_bytes,
            "record_stride": self.record_stride,
            "layer_bytes": self.layer_bytes,
            "high_precision_bytes": self.high_precision_bytes,
        }


def _geometry_dict(geometry: RowSplitGeometry) -> dict:
    return {
        "n": geometry.n,
        "k": geometry.k,
        "k_pad": geometry.k_pad,
        "groups_per_row": geometry.groups_per_row,
        "base_bytes_per_group": geometry.base_bytes_per_group,
        "high_bytes_per_group": geometry.high_bytes_per_group,
        "base_row_bytes": geometry.base_row_bytes,
        "high_row_bytes": geometry.high_row_bytes,
        "scale_row_bytes": geometry.scale_row_bytes,
        "base_bytes": geometry.base_bytes,
        "high_offset": geometry.high_offset,
        "high_bytes": geometry.high_bytes,
        "scale_offset": geometry.scale_offset,
        "scale_bytes": geometry.scale_bytes,
        "payload_bytes": geometry.payload_bytes,
    }


def _dimension(value, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name}: expected an integer")
    try:
        item = operator.index(value)
    except TypeError:
        raise ValueError(f"{name}: expected an integer") from None
    if item <= 0:
        raise ValueError(f"{name}: expected a positive integer")
    return item


def _expert_shape(shape) -> tuple[int, int, int]:
    dims = tuple(_dimension(dim, "expert bank shape") for dim in shape)
    if len(dims) != 3:
        raise ValueError("an expert bank is [experts, hidden, intermediate]")
    return dims


def bank_format(format: str) -> QuantFormat:
    """The registered grouped format of a supported bank, refusing everything else."""
    spec = get_format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError(f"{format}: an expert bank needs a grouped integer format")
    if format in COARSE_GROUP_FORMATS:
        raise ValueError(
            f"{format}: coarse-group Q4 is refused for a 26B-A4B expert bank: "
            "down_proj's logical K is intermediate=704, which is not a multiple of "
            "the group, and the native RowSplit loader refuses a coarse group that "
            "does not divide K (src/core/weight_view.cpp); use q4_g32_fp16, "
            "q4_g64_fp16 or q5_g64_fp16"
        )
    if format not in BANK_FORMATS:
        raise ValueError(
            f"{format}: an expert bank accepts {sorted(BANK_FORMATS)} at group 32/64"
        )
    return spec


def expert_bank_contract(format: str, shape) -> ExpertBankContract:
    """Validate one layer's expert geometry and return its byte/group contract.

    ``shape`` is the logical bank ``[experts, hidden, intermediate]``. The logical
    widths must be multiples of 64 (the resident/wide expert tile) and of the
    chosen group, so no logical group straddles the padding boundary.
    """
    spec = bank_format(format)
    experts, hidden, intermediate = _expert_shape(shape)
    if hidden % 64 or intermediate % 64:
        raise ValueError(
            "a 26B-A4B expert bank requires hidden and intermediate divisible by 64: "
            "the wide expert tile needs H%64=I%64=0, and at group 32/64 that also puts "
            "every logical group boundary before the 128-aligned padding; got "
            f"hidden={hidden}, intermediate={intermediate}"
        )
    gate = row_split_geometry(spec, (intermediate, hidden))
    down = row_split_geometry(spec, (hidden, intermediate))
    record_bytes = 2 * gate.payload_bytes + down.payload_bytes
    record_stride = align_up(record_bytes, EXPERT_RECORD_ALIGNMENT)
    high_precision_bytes = (experts * hidden + hidden + experts) * 2
    return ExpertBankContract(
        layout=BANK_LAYOUT,
        format=format,
        group_size=spec.group_size,
        bits=spec.bits,
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        gate=gate,
        down=down,
        record_bytes=record_bytes,
        record_stride=record_stride,
        layer_bytes=experts * record_stride,
        high_precision_bytes=high_precision_bytes,
    )


def expert_source_names(layer: int, prefix: str = _TEXT_PREFIX) -> dict[str, str]:
    """Source tensor names of one 26B block's expert bank, router and MoE norms."""
    if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
        raise ValueError("layer index must be a non-negative integer")
    base = f"{prefix}layers.{layer}."
    return {
        "gate_up": base + "experts.gate_up_proj",
        "down": base + "experts.down_proj",
        "router_proj": base + "router.proj.weight",
        "router_scale": base + "router.scale",
        "per_expert_scale": base + "router.per_expert_scale",
        "pre_feedforward_norm_2": base + "pre_feedforward_layernorm_2.weight",
        "post_feedforward_norm_1": base + "post_feedforward_layernorm_1.weight",
        "post_feedforward_norm_2": base + "post_feedforward_layernorm_2.weight",
    }


def split_fused_expert(gate_up: torch.Tensor, down: torch.Tensor, expert: int, contract: ExpertBankContract):
    """One expert's logical ``(gate, up, down)`` FP32 matrices, order-verified by shape."""
    expected = (contract.experts, 2 * contract.intermediate, contract.hidden)
    if tuple(gate_up.shape) != expected:
        raise ValueError(f"gate_up shape {tuple(gate_up.shape)} != {expected}")
    downstream = (contract.experts, contract.hidden, contract.intermediate)
    if tuple(down.shape) != downstream:
        raise ValueError(f"down shape {tuple(down.shape)} != {downstream}")
    if not 0 <= expert < contract.experts:
        raise IndexError(f"expert {expert} is outside [0, {contract.experts})")
    gate = gate_up[expert, : contract.intermediate].to(torch.float32)
    up = gate_up[expert, contract.intermediate :].to(torch.float32)
    matrix = down[expert].to(torch.float32)
    for name, values in (("gate", gate), ("up", up), ("down", matrix)):
        if not bool(torch.isfinite(values).all()):
            raise ValueError(f"expert {expert} {name}: non-finite source value")
    return gate, up, matrix


def _encode_matrix(values: torch.Tensor, format: str, device) -> bytes:
    spec = get_format(format)
    encoded = quantize_matrix(values, spec, device=device)
    return encode_row_split(encoded.codes, encoded.scales, spec, tuple(values.shape))


def pack_expert_bank(
    gate_up: torch.Tensor,
    down: torch.Tensor,
    format: str,
    *,
    expected: tuple[int, int, int] | None = None,
    device: str | torch.device = "cpu",
    verify: bool = True,
) -> bytes:
    """Pack one layer's fused experts into ``gemma4_expert_rs_k64_v1`` record bytes.

    ``expected`` is the trusted logical ``[experts, hidden, intermediate]`` geometry
    (from the config/metadata verifier); when given, a fused tensor that implies a
    different geometry is refused instead of silently repacking a truncated half.

    Deterministic on CPU: the grouped quantizer's scale/code arithmetic is the
    host formula the runtime consumes, and the physical padding columns are
    quantized from exact zeros. ``verify`` re-reads every plane and refuses a
    malformed record; it never substitutes for a native binder, which does not
    exist yet.
    """
    if not isinstance(gate_up, torch.Tensor) or not isinstance(down, torch.Tensor):
        raise TypeError("expert bank sources must be rank-3 tensors")
    if gate_up.dim() != 3 or down.dim() != 3:
        raise TypeError("expert bank sources must be rank-3 tensors")
    experts, fused_rows, hidden = gate_up.shape
    if fused_rows % 2:
        raise ValueError(
            f"gate_up shape {tuple(gate_up.shape)} has an odd fused 2*intermediate row count"
        )
    contract = expert_bank_contract(
        format, (experts, hidden, fused_rows // 2)
    )
    if expected is not None and _expert_shape(expected) != (
        contract.experts,
        contract.hidden,
        contract.intermediate,
    ):
        raise ValueError(
            f"expert bank geometry {(contract.experts, contract.hidden, contract.intermediate)} "
            f"!= trusted {tuple(expected)}"
        )
    if tuple(down.shape) != (contract.experts, contract.hidden, contract.intermediate):
        raise ValueError(
            f"down shape {tuple(down.shape)} != "
            f"{(contract.experts, contract.hidden, contract.intermediate)}"
        )
    payload = bytearray(contract.layer_bytes)
    for expert in range(contract.experts):
        gate, up, matrix = split_fused_expert(gate_up, down, expert, contract)
        offset = contract.record_offset(expert)
        for begin, values, shape in (
            (contract.gate_offset, gate, (contract.intermediate, contract.hidden)),
            (contract.up_offset, up, (contract.intermediate, contract.hidden)),
            (contract.down_offset, matrix, (contract.hidden, contract.intermediate)),
        ):
            part = _encode_matrix(values, format, device)
            if len(part) != _payload_bytes(format, shape):
                raise ValueError(f"expert {expert}: encoded matrix size {len(part)}")
            payload[offset + begin : offset + begin + len(part)] = part
    result = bytes(payload)
    if verify:
        verify_expert_bank(result, contract)
    return result


def _payload_bytes(format: str, shape: tuple[int, int]) -> int:
    return row_split_geometry(format, shape).payload_bytes


def verify_expert_bank(payload: bytes | bytearray | memoryview, contract: ExpertBankContract) -> dict:
    """Structurally verify a packed bank: sizes, round trip, scales and padding.

    Refuses (ValueError) a wrong length, a non-canonical plane encoding, a
    negative/non-finite logical scale, a logical group whose zero scale hides
    nonzero codes, any nonzero padding code or padding scale, and any nonzero
    record-tail byte. Returns counts for the receipt.
    """
    view = memoryview(payload)
    if view.nbytes != contract.layer_bytes:
        raise ValueError(
            f"expert bank has {view.nbytes} bytes, expected {contract.layer_bytes}"
        )
    spec = get_format(contract.format)
    pad_bytes = 0
    pad_groups = 0
    checked = 0
    matrices = (
        (contract.gate_offset, contract.gate),
        (contract.up_offset, contract.gate),
        (contract.down_offset, contract.down),
    )
    for expert in range(contract.experts):
        base = contract.record_offset(expert)
        for begin, geometry in matrices:
            part = view[base + begin : base + begin + geometry.payload_bytes]
            planes = split_row_planes(part, geometry)
            scales, codes = decode_row_split_codes(
                planes, contract.format, (geometry.n, geometry.k)
            )
            logical = geometry.k // contract.group_size
            if not bool(torch.isfinite(scales).all()):
                raise ValueError(f"expert {expert}: a stored scale is not finite")
            if bool((scales < 0).any()):
                raise ValueError(f"expert {expert}: a stored scale is negative")
            zero = scales == 0
            if bool((zero & (codes != 0).any(dim=2)).any()):
                raise ValueError(
                    f"expert {expert}: a zero scale group hides a nonzero code"
                )
            if geometry.groups_per_row > logical:
                padding_scales = scales[:, logical:]
                padding_codes = codes[:, logical:, :]
                if bool((padding_scales != 0).any()) or bool((padding_codes != 0).any()):
                    raise ValueError(
                        f"expert {expert}: padding groups must be zero scale and zero code"
                    )
                pad_groups += padding_scales.numel()
                pad_bytes += (
                    padding_codes.numel() * spec.bits // 8
                    + padding_scales.numel() * 2
                )
            if bool(geometry.high_bytes_per_group) != bool(planes.high.nbytes):
                raise ValueError(f"expert {expert}: high-plane presence disagrees with the format")
            round_trip = encode_row_split(
                codes.to(torch.int8), scales, contract.format, (geometry.n, geometry.k)
            )
            if bytes(part) != round_trip:
                raise ValueError(
                    f"expert {expert}: payload is not a canonical RowSplit encoding"
                )
            checked += 1
        tail_begin = base + contract.down_offset + contract.down.payload_bytes
        tail_end = base + contract.record_stride
        if any(view[tail_begin:tail_end]):
            raise ValueError(f"expert {expert}: record tail is not zero")
    return {
        "layout": contract.layout,
        "experts": contract.experts,
        "matrices": checked,
        "down_logical_groups": contract.down_logical_groups,
        "down_padding_groups": contract.down_padding_groups,
        "padding_groups": pad_groups,
        "padding_bytes": pad_bytes,
        "record_bytes": contract.record_bytes,
        "record_stride": contract.record_stride,
        "layer_bytes": contract.layer_bytes,
    }


def verify_expert_metadata(source, *, prefix: str = _TEXT_PREFIX) -> dict:
    """Check the fused expert/router header shapes of every 26B block, no value reads.

    ``source`` is a :class:`~tools.convert.sources.safetensors.SafetensorsSource`.
    Every indexed tensor's declared byte span must match its shape and dtype, and
    each layer must expose exactly the fused expert geometry the bank consumes.
    """
    raw = source.config.get("text_config")
    if not isinstance(raw, Mapping):
        raise ValueError("expert metadata needs text_config")
    if raw.get("enable_moe_block") is not True:
        raise ValueError("expert metadata needs text_config.enable_moe_block")
    experts = _dimension(raw.get("num_experts"), "text.num_experts")
    hidden = _dimension(raw.get("hidden_size"), "text.hidden_size")
    intermediate = _dimension(raw.get("moe_intermediate_size"), "text.moe_intermediate_size")
    layers = _dimension(raw.get("num_hidden_layers"), "text.num_hidden_layers")
    expected = {
        "gate_up": ((experts, 2 * intermediate, hidden), "BF16"),
        "down": ((experts, hidden, intermediate), "BF16"),
        "router_proj": ((experts, hidden), "BF16"),
        "router_scale": ((hidden,), "BF16"),
        "per_expert_scale": ((experts,), "BF16"),
        "pre_feedforward_norm_2": ((hidden,), "BF16"),
        "post_feedforward_norm_1": ((hidden,), "BF16"),
        "post_feedforward_norm_2": ((hidden,), "BF16"),
    }
    total = 0
    for layer in range(layers):
        names = expert_source_names(layer, prefix)
        for role, (shape, dtype) in expected.items():
            name = names[role]
            if not source.has(name):
                raise ValueError(f"layer {layer}: missing expert tensor {name!r}")
            info = source.describe(name)
            if tuple(info.shape) != shape:
                raise ValueError(
                    f"{name}: shape {tuple(info.shape)} != {shape} (fused order and width)"
                )
            if info.dtype != dtype:
                raise ValueError(f"{name}: dtype {info.dtype} != {dtype}")
            if info.bytes != prod(shape) * 2:
                raise ValueError(f"{name}: declared span {info.bytes} != shape bytes")
            total += info.bytes
    return {
        "layers": layers,
        "experts": experts,
        "hidden": hidden,
        "intermediate": intermediate,
        "tensors_per_layer": len(expected),
        "tensor_bytes": total,
    }
