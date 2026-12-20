"""Converter-side 26B-A4B expert-bank contract: geometry, packing, verification.

These tests exercise the fused source mapping, the Q4/Q5 K64 bank arithmetic and
its fail-closed refusals. They do not load a real checkpoint (the evidence script
does the header-only 26B metadata read) and they do not enable 26B text: the
storage identity is registered, but there is still no native binder/open path.
"""

from __future__ import annotations

import json
import struct

import pytest
from safetensors.torch import save_file
import torch

from tools.artifact.codecs.row_split import decode_row_split_codes, split_row_planes
from tools.artifact.layouts import (
    LAYOUTS,
    gemma4_expert_bank_geometry,
    get_layout,
    row_split_geometry,
)
from tools.convert.gemma4_experts import (
    BANK_FORMATS,
    BANK_LAYOUT,
    HIGH_PRECISION_ROLES,
    expert_bank_contract,
    expert_source_names,
    pack_expert_bank,
    split_fused_expert,
    verify_expert_bank,
    verify_expert_metadata,
)
from tools.convert.sources.safetensors import SafetensorsSource

SMALL = (2, 128, 64)  # experts, hidden, intermediate: I < 128, so down has padding


def _expert_config(layers=2, experts=2, hidden=64, intermediate=64):
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {
            "hidden_size": hidden,
            "num_hidden_layers": layers,
            "num_experts": experts,
            "moe_intermediate_size": intermediate,
            "enable_moe_block": True,
        },
    }


def _expert_source(path, *, layers=2, experts=2, hidden=64, intermediate=64, broken=None):
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(_expert_config(layers, experts, hidden, intermediate))
    )
    tensors = {}
    for layer in range(layers):
        base = f"model.language_model.layers.{layer}."
        tensors[base + "experts.gate_up_proj"] = torch.ones(
            experts, 2 * intermediate, hidden, dtype=torch.bfloat16
        )
        tensors[base + "experts.down_proj"] = torch.ones(
            experts, hidden, intermediate, dtype=torch.bfloat16
        )
        tensors[base + "router.proj.weight"] = torch.ones(
            experts, hidden, dtype=torch.bfloat16
        )
        tensors[base + "router.scale"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[base + "router.per_expert_scale"] = torch.ones(
            experts, dtype=torch.bfloat16
        )
        for role in (
            "pre_feedforward_layernorm_2",
            "post_feedforward_layernorm_1",
            "post_feedforward_layernorm_2",
        ):
            tensors[base + role + ".weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    if broken is not None:
        tensors[broken] = tensors[broken][:-1].clone()
    save_file(tensors, str(path / "model.safetensors"))
    return SafetensorsSource(path)


def _fused(experts, hidden, intermediate, gate, up, down):
    gate_up = torch.empty(experts, 2 * intermediate, hidden, dtype=torch.float32)
    gate_up[:, :intermediate] = gate
    gate_up[:, intermediate:] = up
    return gate_up.to(torch.bfloat16), torch.full(
        (experts, hidden, intermediate), down, dtype=torch.bfloat16
    )


def test_bank_contract_pins_the_26b_group_math():
    g32 = expert_bank_contract("q4_g32_fp16", (128, 2816, 704))
    assert (g32.gate.n, g32.gate.k, g32.gate.k_pad) == (704, 2816, 2816)
    assert (g32.down.n, g32.down.k, g32.down.k_pad) == (2816, 704, 768)
    assert (g32.down_logical_groups, g32.down_padding_groups) == (22, 2)
    assert g32.record_bytes == 2 * 1_115_136 + 1_216_512
    assert g32.record_stride == 3_448_832
    assert g32.layer_bytes == 128 * 3_448_832

    g64 = expert_bank_contract("q4_g64_fp16", (128, 2816, 704))
    assert (g64.down_logical_groups, g64.down_padding_groups) == (11, 1)
    assert g64.record_bytes == 2 * 1_053_184 + 1_148_928
    assert g64.record_stride == 3_256_320
    assert g64.layer_bytes == 416_808_960

    q5 = expert_bank_contract("q5_g64_fp16", (128, 2816, 704))
    assert q5.gate.high_bytes_per_group == 8
    assert q5.gate.payload_bytes == 1_300_992
    assert q5.down.payload_bytes == 1_419_264
    assert q5.layer_bytes == 514_850_816
    # The high-precision router objects are outside the bank: proj + scale + per-expert.
    assert g64.high_precision_bytes == (128 * 2816 + 2816 + 128) * 2


@pytest.mark.parametrize("format", ["q4_g128_fp16", "q4_g256_fp16"])
def test_coarse_group_gate_up_is_admitted_with_a_fine_down(format):
    # Gate/up's K is hidden (2816), which both coarse groups divide.
    contract = expert_bank_contract(format, (128, 2816, 704), "q4_g64_fp16")
    assert contract.format == format
    assert contract.down_format == "q4_g64_fp16"
    assert contract.gate.groups_per_row == 2816 // contract.group_size
    # The down role keeps the fine-group padding contract.
    assert (contract.down_logical_groups, contract.down_padding_groups) == (11, 1)
    # A coarse down is refused: its K is intermediate=704, a partial final group.
    with pytest.raises(ValueError, match="coarse-group down"):
        expert_bank_contract("q4_g64_fp16", (128, 2816, 704), format)
    with pytest.raises(ValueError, match="coarse-group down"):
        expert_bank_contract(format, (128, 2816, 704))


@pytest.mark.parametrize("format", ["bf16", "q8_g32_fp16", "fp8_e4m3fn_row_bf16"])
def test_only_k64_q4_q5_groups_are_admitted(format):
    with pytest.raises(ValueError, match="grouped integer format|gate/up accepts"):
        expert_bank_contract(format, (128, 2816, 704))


def test_the_bank_requires_the_wide_expert_tile_widths():
    with pytest.raises(ValueError, match="divisible by 64"):
        expert_bank_contract("q4_g64_fp16", (128, 2816, 96))
    with pytest.raises(ValueError, match="divisible by 64"):
        expert_bank_contract("q4_g64_fp16", (128, 100, 704))


def test_pack_is_deterministic_and_padding_decodes_to_zero():
    gate_up, down = _fused(1, 128, 64, 0.5, 1.0, 2.0)
    contract = expert_bank_contract("q4_g64_fp16", (1, 128, 64))
    first = pack_expert_bank(gate_up, down, "q4_g64_fp16")
    second = pack_expert_bank(gate_up, down, "q4_g64_fp16")
    assert first == second
    stats = verify_expert_bank(first, contract)
    assert stats["matrices"] == 3
    assert stats["padding_groups"] == contract.down_padding_groups * contract.hidden
    assert stats["padding_bytes"] > 0

    down_part = first[
        contract.down_offset : contract.down_offset + contract.down.payload_bytes
    ]
    planes = split_row_planes(down_part, contract.down)
    scales, codes = decode_row_split_codes(planes, "q4_g64_fp16", (128, 64))
    logical = 64 // 64
    assert bool((scales[:, logical:] == 0).all())
    assert bool((codes[:, logical:, :] == 0).all())
    # Logical group 0 carries the 2.0 weights: nonzero scale, scaled codes within range.
    assert float(scales[0, 0]) > 0
    assert int(codes[:, :logical, :].abs().max()) > 0


def test_verify_refuses_a_nonzero_padding_scale():
    gate_up, down = _fused(1, 128, 64, 0.5, 1.0, 2.0)
    contract = expert_bank_contract("q4_g64_fp16", (1, 128, 64))
    payload = bytearray(pack_expert_bank(gate_up, down, "q4_g64_fp16"))
    # Row 0, group 1 is the complete padding group (logical K is 64, group 64).
    scale_begin = contract.down_offset + contract.down.scale_offset + 2
    payload[scale_begin] = 0x3C  # binary16 1.0
    with pytest.raises(ValueError, match="padding groups must be zero"):
        verify_expert_bank(bytes(payload), contract)


def test_verify_refuses_a_nonzero_padding_code():
    gate_up, down = _fused(1, 128, 64, 0.5, 1.0, 2.0)
    contract = expert_bank_contract("q4_g64_fp16", (1, 128, 64))
    payload = bytearray(pack_expert_bank(gate_up, down, "q4_g64_fp16"))
    # The padding group's 32 code bytes follow the logical group's 32 in row 0.
    code_byte = (
        contract.down_offset + contract.down.base_bytes_per_group
    )
    payload[code_byte] = 0x01
    with pytest.raises(ValueError, match="zero scale group hides a nonzero code"):
        verify_expert_bank(bytes(payload), contract)


@pytest.mark.parametrize(
    "word, message",
    [(0x7C00, "not finite"), (0xBC00, "negative")],
)
def test_verify_refuses_a_nonfinite_or_negative_logical_scale(word, message):
    gate_up, down = _fused(1, 128, 64, 0.5, 1.0, 2.0)
    contract = expert_bank_contract("q4_g64_fp16", (1, 128, 64))
    payload = bytearray(pack_expert_bank(gate_up, down, "q4_g64_fp16"))
    struct.pack_into("<H", payload, contract.down_offset + contract.down.scale_offset, word)
    with pytest.raises(ValueError, match=message):
        verify_expert_bank(bytes(payload), contract)


def test_verify_refuses_a_truncated_bank():
    gate_up, down = _fused(1, 128, 64, 0.5, 1.0, 2.0)
    contract = expert_bank_contract("q4_g64_fp16", (1, 128, 64))
    payload = pack_expert_bank(gate_up, down, "q4_g64_fp16")
    with pytest.raises(ValueError, match="expected"):
        verify_expert_bank(payload[:-1], contract)


def test_verify_refuses_a_nonzero_record_tail():
    gate_up, down = _fused(1, 128, 64, 0.5, 1.0, 2.0)
    contract = expert_bank_contract("q4_g64_fp16", (1, 128, 64))
    payload = bytearray(pack_expert_bank(gate_up, down, "q4_g64_fp16"))
    payload[contract.record_stride - 1] = 1
    with pytest.raises(ValueError, match="record tail is not zero"):
        verify_expert_bank(bytes(payload), contract)


def test_pack_refuses_a_nonfinite_source_value():
    gate_up, down = _fused(1, 128, 64, 0.5, 1.0, 2.0)
    gate_up[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite source value"):
        pack_expert_bank(gate_up, down, "q4_g64_fp16")


def test_pack_refuses_a_mismatched_fused_layout():
    gate_up, down = _fused(1, 128, 64, 0.5, 1.0, 2.0)
    with pytest.raises(ValueError, match="trusted"):
        pack_expert_bank(
            gate_up, down, "q4_g64_fp16", expected=(1, 128, 128)
        )
    with pytest.raises(ValueError, match="down shape"):
        pack_expert_bank(gate_up, down[:, :, :32], "q4_g64_fp16")
    with pytest.raises(ValueError, match="odd fused"):
        pack_expert_bank(gate_up[:, :63], down, "q4_g64_fp16")
    contract = expert_bank_contract("q4_g64_fp16", (1, 128, 64))
    with pytest.raises(ValueError, match="gate_up shape"):
        split_fused_expert(gate_up[:, :63], down, 0, contract)


def test_split_uses_gate_then_up_rows_of_the_fused_tensor():
    gate_up, down = _fused(1, 64, 64, 1.0, 2.0, 3.0)
    contract = expert_bank_contract("q4_g64_fp16", (1, 64, 64))
    gate, up, matrix = split_fused_expert(gate_up, down, 0, contract)
    assert gate.shape == (64, 64) and up.shape == (64, 64) and matrix.shape == (64, 64)
    assert torch.equal(gate, torch.full((64, 64), 1.0))
    assert torch.equal(up, torch.full((64, 64), 2.0))
    assert torch.equal(matrix, torch.full((64, 64), 3.0))


def test_high_precision_router_objects_are_not_banked():
    roles = expert_source_names(7)
    assert set(HIGH_PRECISION_ROLES) == {
        "router_proj",
        "router_scale",
        "per_expert_scale",
    }
    assert roles["router_proj"].endswith("layers.7.router.proj.weight")
    assert roles["per_expert_scale"].endswith("layers.7.router.per_expert_scale")
    with pytest.raises(TypeError, match="rank-3"):
        pack_expert_bank(torch.ones(128, 2816), torch.ones(2816, 704), "q4_g64_fp16")


def test_the_layout_is_registered_but_26b_stays_unrunnable():
    layout = LAYOUTS[BANK_LAYOUT]
    assert layout.alignment == 4096
    assert layout.formats == BANK_FORMATS
    assert get_layout(BANK_LAYOUT) is layout
    assert "q4_g128_fp16" in BANK_FORMATS
    # The fine-group bank pads I=704 to 768; coarse gate/up needs no gate padding.
    fine = sorted(BANK_FORMATS - {"q4_g128_fp16", "q4_g256_fp16"})
    assert all(row_split_geometry(fmt, (1, 704)).k_pad == 768 for fmt in fine)
    assert row_split_geometry("q4_g128_fp16", (1, 2816)).k_pad == 2816
    # The registered identity is the one the converter method and native loader consume.
    from tools.convert.gemma4_experts import pack_gemma4_expert_bank

    assert callable(pack_gemma4_expert_bank)


def test_registry_geometry_equals_the_converter_contract():
    for fmt in ("q4_g32_fp16", "q4_g64_fp16", "q5_g64_fp16"):
        registered = gemma4_expert_bank_geometry(fmt, (128, 2816, 704))
        contract = expert_bank_contract(fmt, (128, 2816, 704))
        assert registered.layout == contract.layout == BANK_LAYOUT
        assert registered.format == contract.format
        assert registered.group_size == contract.group_size
        assert registered.bits == contract.bits
        assert registered.gate == contract.gate
        assert registered.down == contract.down
        assert registered.record_bytes == contract.record_bytes
        assert registered.record_stride == contract.record_stride
        assert registered.payload_bytes == contract.layer_bytes
        assert registered.up_offset == contract.up_offset
        assert registered.down_offset == contract.down_offset
        assert registered.down_logical_groups == contract.down_logical_groups
        assert registered.down_padding_groups == contract.down_padding_groups
    coarse = gemma4_expert_bank_geometry("q4_g128_fp16", (128, 2816, 704), "q4_g64_fp16")
    assert coarse.group_size == 128 and coarse.down_group_size == 64
    assert coarse.format == "q4_g128_fp16" and coarse.down_format == "q4_g64_fp16"


@pytest.mark.parametrize("format", ["q4_g128_fp16", "q4_g256_fp16"])
def test_registry_refuses_coarse_down_only(format):
    with pytest.raises(ValueError, match="coarse-group down"):
        gemma4_expert_bank_geometry(format, (128, 2816, 704))
    assert gemma4_expert_bank_geometry(format, (128, 2816, 704), "q4_g64_fp16").down_format == (
        "q4_g64_fp16"
    )


@pytest.mark.parametrize("format", ["bf16", "q6_g64_fp16", "q8_g32_fp16"])
def test_registry_refuses_other_formats(format):
    with pytest.raises(ValueError, match="grouped integer format|expert bank"):
        gemma4_expert_bank_geometry(format, (128, 2816, 704))


def test_registry_refuses_a_partial_wide_tile():
    with pytest.raises(ValueError, match="divisible by 64"):
        gemma4_expert_bank_geometry("q4_g64_fp16", (128, 2816, 96))


def test_tiny_pack_padding_stats_match_the_registry():
    gate_up, down = _fused(1, 128, 64, 0.5, 1.0, 2.0)
    # Hidden 128 is 128-aligned (no gate/up padding); intermediate 64 pads down to 128.
    registered = gemma4_expert_bank_geometry("q4_g64_fp16", (1, 128, 64))
    assert (registered.gate.k, registered.gate.k_pad) == (128, 128)
    assert (registered.down.k, registered.down.k_pad) == (64, 128)
    assert registered.down_logical_groups == 1
    assert registered.down_padding_groups == 1
    assert registered.record_bytes == 17_408
    assert registered.record_stride == 20_480
    assert registered.payload_bytes == 20_480
    contract = expert_bank_contract("q4_g64_fp16", (1, 128, 64))
    stats = verify_expert_bank(pack_expert_bank(gate_up, down, "q4_g64_fp16"), contract)
    assert stats["padding_groups"] == 128
    assert stats["padding_bytes"] == 128 * (32 + 2)


def test_metadata_verifier_reads_fused_headers(tmp_path):
    with _expert_source(tmp_path / "good") as source:
        receipt = verify_expert_metadata(source)
    assert receipt == {
        "layers": 2,
        "experts": 2,
        "hidden": 64,
        "intermediate": 64,
        "tensors_per_layer": 8,
        "tensor_bytes": 2 * (
            2 * (2 * 64 * 64) * 2  # gate_up per expert-pair layer
            + 2 * 64 * 64 * 2  # down
            + 2 * 64 * 2  # router projection
            + 64 * 2  # router scale
            + 2 * 2  # per-expert scale
            + 3 * 64 * 2  # the three MoE norms
        ),
    }


def test_metadata_verifier_refuses_a_wrong_fused_shape(tmp_path):
    with _expert_source(
        tmp_path / "bad",
        broken="model.language_model.layers.1.experts.gate_up_proj",
    ) as source:
        with pytest.raises(ValueError, match="fused order and width"):
            verify_expert_metadata(source)


def test_metadata_verifier_refuses_a_non_moe_config(tmp_path):
    with _expert_source(tmp_path / "dense") as source:
        source.config["text_config"]["enable_moe_block"] = False
        with pytest.raises(ValueError, match="enable_moe_block"):
            verify_expert_metadata(source)
