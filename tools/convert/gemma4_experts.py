"""Converter-side representation of Gemma 4 26B-A4B routed experts (E1 prerequisite).

This module defines, packs and verifies the fused expert matrices a future Q4/Q5
routed-expert bank consumes. The storage identity is registered in
:mod:`tools.artifact.layouts` and mirrored by the native reader, but 26B text is
still not runnable: no native binder/open path exists and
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

Bank record, layout name ``gemma4_expert_rs_k64_v1`` (registered storage identity)::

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
import hashlib
import json
import operator
from collections.abc import Mapping
from pathlib import Path

import torch

from tools.artifact.codecs.row_split import (
    decode_row_split_codes,
    encode_row_split,
    split_row_planes,
)
from tools.artifact.formats import get_format
from tools.artifact.layouts import (
    GEMMA4_EXPERT_RS_K64_V1,
    RowSplitGeometry,
    gemma4_expert_bank_geometry,
    row_split_geometry,
)

from .quantization.groupwise import quantize_matrix

BANK_LAYOUT = GEMMA4_EXPERT_RS_K64_V1.name
# Q4 g32/g64 and Q5 g64: the K64-scaled integer routes. Anything else is refused below.
BANK_FORMATS = frozenset(GEMMA4_EXPERT_RS_K64_V1.formats)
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
    down_format: str
    down_group_size: int
    down_bits: int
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
        return self.intermediate // self.down_group_size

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
            "down_format": self.down_format,
            "down_group_size": self.down_group_size,
            "down_bits": self.down_bits,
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


def expert_bank_contract(
    format: str, shape, down_format: str | None = None
) -> ExpertBankContract:
    """Validate one layer's expert geometry and return its byte/group contract.

    ``shape`` is the logical bank ``[experts, hidden, intermediate]``. Gate and up share
    ``format``; ``down_format`` (default: ``format``) may be a different fine group. The byte
    arithmetic is the registered layout's: ``tools.artifact.layouts`` and the native
    ``weight_view.cpp`` must agree, and the tiny interop pack checks it.
    """
    geometry = gemma4_expert_bank_geometry(format, shape, down_format)
    high_precision_bytes = (
        geometry.experts * geometry.hidden + geometry.hidden + geometry.experts
    ) * 2
    return ExpertBankContract(
        layout=geometry.layout,
        format=geometry.format,
        group_size=geometry.group_size,
        bits=geometry.bits,
        down_format=geometry.down_format,
        down_group_size=geometry.down_group_size,
        down_bits=geometry.down_bits,
        experts=geometry.experts,
        hidden=geometry.hidden,
        intermediate=geometry.intermediate,
        gate=geometry.gate,
        down=geometry.down,
        record_bytes=geometry.record_bytes,
        record_stride=geometry.record_stride,
        layer_bytes=geometry.payload_bytes,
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
    down_format: str | None = None,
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
        format, (experts, hidden, fused_rows // 2), down_format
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
        for begin, values, shape, role_format in (
            (contract.gate_offset, gate, (contract.intermediate, contract.hidden), contract.format),
            (contract.up_offset, up, (contract.intermediate, contract.hidden), contract.format),
            (contract.down_offset, matrix, (contract.hidden, contract.intermediate),
             contract.down_format),
        ):
            part = _encode_matrix(values, role_format, device)
            if len(part) != _payload_bytes(role_format, shape):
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
    down_spec = get_format(contract.down_format)
    pad_bytes = 0
    pad_groups = 0
    checked = 0
    matrices = (
        (contract.gate_offset, contract.gate, contract.format, contract.group_size,
         contract.bits, spec),
        (contract.up_offset, contract.gate, contract.format, contract.group_size,
         contract.bits, spec),
        (contract.down_offset, contract.down, contract.down_format, contract.down_group_size,
         contract.down_bits, down_spec),
    )
    for expert in range(contract.experts):
        base = contract.record_offset(expert)
        for begin, geometry, role_format, role_group, role_bits, role_spec in matrices:
            part = view[base + begin : base + begin + geometry.payload_bytes]
            planes = split_row_planes(part, geometry)
            scales, codes = decode_row_split_codes(
                planes, role_format, (geometry.n, geometry.k)
            )
            logical = geometry.k // role_group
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
                    padding_codes.numel() * role_bits // 8
                    + padding_scales.numel() * 2
                )
            if bool(geometry.high_bytes_per_group) != bool(planes.high.nbytes):
                raise ValueError(f"expert {expert}: high-plane presence disagrees with the format")
            round_trip = encode_row_split(
                codes.to(torch.int8), scales, role_format, (geometry.n, geometry.k)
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


def pack_expert_bank_streaming(
    contract: ExpertBankContract,
    read_expert,
    *,
    device: str | torch.device = "cpu",
) -> bytes:
    """Pack one bank from per-expert readers without materializing the checkpoint tensors.

    ``read_expert(e)`` returns one expert's ``(gate, up, down)`` float32 matrices. Byte placement
    and quantization are ``pack_expert_bank``'s; only the traversal is streaming. The caller
    verifies the produced artifact natively (``verify_gemma4_expert_bank``); this function checks
    the encoded part lengths and the logical shapes, so a truncated or misordered part cannot be
    written silently.
    """
    payload = bytearray(contract.layer_bytes)
    for expert in range(contract.experts):
        gate, up, matrix = read_expert(expert)
        expected = (
            (gate, (contract.intermediate, contract.hidden)),
            (up, (contract.intermediate, contract.hidden)),
            (matrix, (contract.hidden, contract.intermediate)),
        )
        for values, shape in expected:
            if tuple(values.shape) != shape:
                raise ValueError(f"expert {expert}: source matrix {tuple(values.shape)} != {shape}")
            if not bool(torch.isfinite(values).all()):
                raise ValueError(f"expert {expert}: non-finite source value")
        offset = contract.record_offset(expert)
        for begin, values, shape, role_format in (
            (contract.gate_offset, gate, (contract.intermediate, contract.hidden), contract.format),
            (contract.up_offset, up, (contract.intermediate, contract.hidden), contract.format),
            (contract.down_offset, matrix, (contract.hidden, contract.intermediate),
             contract.down_format),
        ):
            part = _encode_matrix(values, role_format, device)
            if len(part) != _payload_bytes(role_format, shape):
                raise ValueError(f"expert {expert}: encoded matrix size {len(part)}")
            payload[offset + begin : offset + begin + len(part)] = part
    return bytes(payload)


def pack_gemma4_expert_bank(request):
    """Recipe method: one ``gemma4_expert_rs_k64_v1`` object from a checkpoint's fused experts.

    ``request.parameters`` carries ``model_dir`` (the checkpoint root); the layer index comes from
    the target id (``text/layers/<i>/experts``). Source reads are per expert, so a 50 GB checkpoint
    is never loaded whole and no FP32 model copy exists.
    """
    import re

    from .sources.safetensors import SafetensorsSource

    name = request.inputs[0].parameter
    match = re.fullmatch(r"text/layers/(\d+)/experts", name)
    if match is None:
        raise ValueError(f"{name}: not a 26B expert-bank parameter")
    layer = int(match.group(1))
    contract = expert_bank_contract(
        request.target.format, request.target.shape, request.target.down_format
    )
    source = SafetensorsSource(request.parameters["model_dir"])
    names = expert_source_names(layer)
    experts, hidden, intermediate = contract.experts, contract.hidden, contract.intermediate
    gate_up_name, down_name = names["gate_up"], names["down"]

    def read_expert(expert: int):
        gu = source.read_flat(
            gate_up_name,
            expert * 2 * intermediate * hidden,
            (expert + 1) * 2 * intermediate * hidden,
        ).to(torch.float32).reshape(2 * intermediate, hidden)
        down = source.read_flat(
            down_name,
            expert * hidden * intermediate,
            (expert + 1) * hidden * intermediate,
        ).to(torch.float32).reshape(hidden, intermediate)
        return gu[:intermediate].contiguous(), gu[intermediate:].contiguous(), down

    def produce(output):
        output.write_bytes(
            0,
            pack_expert_bank_streaming(contract, read_expert, device=request.device),
        )

    return request.job(produce=produce)


def import_gemma4_expert_bank(request):
    """Recipe method: import one prebuilt q4_g64 layer bank byte-for-byte.

    ``request.parameters`` carries ``bank_dir`` (one arm's solver output, e.g.
    ``layers/routed``) and ``arm`` (``routed`` or ``alltoken``). The per-layer manifest written by
    the solver is authoritative for the bank SHA and byte count; the bank is structurally verified
    before it is written into the artifact. No ``quantize_matrix`` call is made.
    """
    import re

    name = request.inputs[0].parameter
    match = re.fullmatch(r"text/layers/(\d+)/experts", name)
    if match is None:
        raise ValueError(f"{name}: not a 26B expert-bank parameter")
    layer = int(match.group(1))
    contract = expert_bank_contract(
        request.target.format, request.target.shape, request.target.down_format
    )
    bank_dir = Path(request.parameters["bank_dir"])
    arm = request.parameters["arm"]
    manifest_path = bank_dir.parent / f"layer-{layer:02d}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_format = manifest.get("format")
    manifest_down = manifest.get("down_format")
    if manifest_format is None:
        # Manifests written before formats were parameterized can only hold q4_g64 banks.
        if contract.format != "q4_g64_fp16" or contract.down_format != "q4_g64_fp16":
            raise ValueError(
                f"layer {layer}: the solver manifest has no format; refusing to import a "
                f"{contract.format}/{contract.down_format} bank"
            )
    elif manifest_format != contract.format or (
        manifest_down is not None and manifest_down != contract.down_format
    ):
        raise ValueError(
            f"layer {layer}: solver manifest formats {manifest_format!r}/"
            f"{manifest_down!r} != requested {contract.format!r}/{contract.down_format!r}"
        )
    entry = manifest["banks"][arm]
    path = Path(entry["path"])
    if path.parent != bank_dir or path.name != f"layer-{layer:02d}.bin":
        raise ValueError(f"layer {layer}: manifest bank path {path} is not {bank_dir}")
    data = path.read_bytes()
    if len(data) != contract.layer_bytes or len(data) != entry["bytes"]:
        raise ValueError(f"layer {layer}: bank bytes {len(data)} != {contract.layer_bytes}")
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"layer {layer}: bank SHA does not match the manifest")
    verify_expert_bank(data, contract)

    def produce(output):
        output.write_bytes(0, data)

    return request.job(produce=produce)
