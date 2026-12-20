"""Synthetic CPU checks for the 26B expert-bank format variants.

These cover the tooling the quality-per-GB study builds variants with: group 32/64 and Q4/Q5
packing, the recipe grammar and its engine limits, and the mixed-bank assembly layout the native
reader expects. No model, capture, GPU or checkpoint is touched.
"""

from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import pytest
import torch

from tools.artifact.formats import get_format
from tools.artifact.layouts import row_split_geometry
from tools.convert.gemma4_expert_recipe import (
    ENGINE_EXPERT_FORMATS,
    ExpertFormatRecipeError,
    SCHEMA,
    load_recipe,
    parse_recipe,
    recipe_for_uniform_format,
    recipe_from_route_counts,
    resolve_expert_formats,
)
from tools.convert.gemma4_experts import (
    expert_bank_contract,
    import_gemma4_expert_bank,
    pack_expert_bank,
    verify_expert_bank,
)
from tools.gptq import expert_quant as eq

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("format", eq.BANK_FORMAT_NAMES)
def test_rtn_pack_round_trip_exact_for_every_bank_format(format: str):
    spec = eq.expert_format(format)
    generator = torch.Generator().manual_seed(0x26B0 + spec.bits + spec.group_size)
    weight = torch.randn(7, 256, generator=generator) * 0.05
    quantized = eq.quantize_rtn_abs(weight, format=format)
    assert quantized.format == format
    assert tuple(quantized.codes.shape) == (7, 256 // spec.group_size, spec.group_size)
    assert int(quantized.codes.min()) >= spec.qmin
    assert int(quantized.codes.max()) <= spec.qmax

    payload, padded_codes, padded_scales = eq.pack_matrix(
        7, 256, quantized.codes, quantized.scales, format=format
    )
    geometry = row_split_geometry(format, (7, 256))
    assert len(payload) == geometry.payload_bytes
    assert tuple(padded_codes.shape) == (7, geometry.groups_per_row, spec.group_size)
    assert tuple(padded_scales.shape) == (7, geometry.groups_per_row)

    codes, scales, dequantized = eq.independent_row_split_oracle(
        payload, 7, 256, format=format
    )
    assert torch.equal(codes, quantized.codes)
    assert torch.equal(scales, quantized.scales)
    assert torch.equal(dequantized, quantized.dequantize())


@pytest.mark.parametrize("format", eq.BANK_FORMAT_NAMES)
def test_pack_adds_only_the_registered_zero_padding_group(format: str):
    spec = eq.expert_format(format)
    generator = torch.Generator().manual_seed(99)
    weight = torch.randn(3, 64, generator=generator) * 0.05
    quantized = eq.quantize_rtn_abs(weight, format=format)
    payload, padded_codes, padded_scales = eq.pack_matrix(
        3, 64, quantized.codes, quantized.scales, format=format
    )
    # K=64 pads to 128: two physical groups at either group size, one of them all zero.
    assert padded_codes.shape[1] == 128 // spec.group_size
    assert int((padded_codes[:, 64 // spec.group_size :] != 0).sum()) == 0
    assert int((padded_scales[:, 64 // spec.group_size :] != 0).sum()) == 0
    codes, scales, _ = eq.independent_row_split_oracle(payload, 3, 64, format=format)
    assert torch.equal(codes, quantized.codes)
    assert torch.equal(scales, quantized.scales)


def test_group_size_parameter_names_only_registered_bank_formats():
    assert eq.bank_format(4, 32) == "q4_g32_fp16"
    assert eq.bank_format(4, 64) == "q4_g64_fp16"
    assert eq.bank_format(5, 64) == "q5_g64_fp16"
    with pytest.raises(ValueError, match="coarse-group"):
        eq.bank_format(4, 128)
    with pytest.raises(ValueError, match="coarse-group"):
        eq.bank_format(4, 256)
    with pytest.raises(ValueError, match="accepts"):
        eq.bank_format(5, 32)
    with pytest.raises(ValueError, match="accepts"):
        eq.expert_format("q6_g64_fp16")


def test_q5_gptq_solve_is_exact_on_a_tiny_cpu_problem():
    pytest.importorskip("compressed_tensors")
    pytest.importorskip("llmcompressor")
    generator = torch.Generator().manual_seed(4)
    weight = torch.randn(8, 128, generator=generator) * 0.05
    importance = torch.rand(128, generator=generator) + 0.01
    inputs = torch.randn(64, 128, generator=generator)
    hessian = eq.hessian_from_inputs(inputs)
    assert eq.hessian_cholesky_ok(hessian)
    control = eq.weighted_rtn(weight, importance, format="q5_g64_fp16")
    solved = eq.gptq(
        weight, control.scales, hessian, format="q5_g64_fp16"
    )
    assert solved.format == "q5_g64_fp16"
    spec = eq.expert_format("q5_g64_fp16")
    assert int(solved.codes.min()) >= spec.qmin
    assert int(solved.codes.max()) <= spec.qmax
    assert torch.equal(
        solved.dequantize(),
        (solved.codes.to(torch.float32) * solved.scales.to(torch.float32).unsqueeze(-1)).reshape(weight.shape),
    )


def test_coarse_groups_are_admitted_for_gate_up_only():
    assert set(eq.ALL_BANK_FORMAT_NAMES) == set(eq.BANK_FORMAT_NAMES) | {
        "q4_g128_fp16",
        "q4_g256_fp16",
    }
    # Without the gate/up role the coarse formats stay refused (down's K is a partial group).
    with pytest.raises(ValueError, match="gate/up role"):
        eq.expert_format("q4_g128_fp16")
    with pytest.raises(ValueError, match="gate/up role"):
        eq.bank_format(4, 128)
    assert eq.bank_format(4, 128, allow_coarse=True) == "q4_g128_fp16"
    assert eq.bank_format(4, 256, allow_coarse=True) == "q4_g256_fp16"
    for format in ("q4_g128_fp16", "q4_g256_fp16"):
        spec = eq.expert_format(format, allow_coarse=True)
        weight = torch.randn(3, 768)
        quantized = eq.quantize_rtn_abs(weight, format=format, allow_coarse=True)
        payload, _, _ = eq.pack_matrix(
            3, 768, quantized.codes, quantized.scales, format=format, allow_coarse=True
        )
        codes, scales, _ = eq.independent_row_split_oracle(
            payload, 3, 768, format=format, allow_coarse=True
        )
        assert torch.equal(codes, quantized.codes)
        assert torch.equal(scales, quantized.scales)
        assert spec.group_size in (128, 256)
        # The real 26B down_proj K=704 is half a coarse group: refused, not silently truncated.
        with pytest.raises(ValueError, match="partial-final-group"):
            eq.pack_matrix(
                3, 704, quantized.codes[:, : 704 // spec.group_size],
                quantized.scales[:, : 704 // spec.group_size], format=format,
                allow_coarse=True,
            )


def test_q5_uses_the_five_bit_high_plane():
    spec = eq.expert_format("q5_g64_fp16")
    weight = torch.zeros(1, 64)
    # Force every code magnitude so the high plane carries real bits.
    weight[0, 0] = 1.0
    weight[0, 1] = -1.0
    weight[0, 2] = 0.5
    quantized = eq.quantize_rtn_abs(weight, format="q5_g64_fp16")
    assert int(quantized.codes.abs().max()) > 7  # needs the fifth bit
    payload, _, _ = eq.pack_matrix(
        1, 64, quantized.codes, quantized.scales, format="q5_g64_fp16"
    )
    assert payload.count(b"\x00") < len(payload)
    codes, _, _ = eq.independent_row_split_oracle(
        payload, 1, 64, format="q5_g64_fp16"
    )
    assert torch.equal(codes, quantized.codes)
    # The high plane must be exactly spec.group_size // 8 bytes per group.
    assert spec.high_bits == 1 and spec.group_size // 8 == 8


def _tiny_bank(format: str, down_format: str | None = None):
    generator = torch.Generator().manual_seed(7)
    gate = torch.randn(2, 64, 128, generator=generator) * 0.2
    up = torch.randn(2, 64, 128, generator=generator) * 0.2
    down = torch.randn(2, 128, 64, generator=generator) * 0.2
    gate_up = torch.cat((gate, up), dim=1).to(torch.bfloat16)
    bank = pack_expert_bank(
        gate_up, down.to(torch.bfloat16), format, down_format=down_format,
        expected=(2, 128, 64), verify=True,
    )
    return bank


@pytest.mark.parametrize(
    ("format", "down_format"),
    [
        ("q4_g32_fp16", None),
        ("q4_g64_fp16", None),
        ("q5_g64_fp16", None),
        ("q4_g128_fp16", "q4_g64_fp16"),
        ("q4_g128_fp16", "q5_g64_fp16"),
        ("q5_g64_fp16", "q4_g64_fp16"),
    ],
)
def test_bank_assembly_matches_the_registered_record_layout(format, down_format):
    contract = expert_bank_contract(format, (2, 128, 64), down_format)
    bank = _tiny_bank(format, down_format)
    assert len(bank) == contract.layer_bytes == 2 * contract.record_stride
    assert contract.gate_offset == 0
    assert contract.up_offset == contract.gate.payload_bytes
    assert contract.down_offset == 2 * contract.gate.payload_bytes
    assert contract.record_bytes == 2 * contract.gate.payload_bytes + contract.down.payload_bytes
    assert contract.record_stride % 4096 == 0
    assert verify_expert_bank(bank, contract)["experts"] == 2

    gate_spec = eq.expert_format(format, allow_coarse=True)
    down_spec = eq.expert_format(contract.down_format)
    for expert in range(2):
        begin = contract.record_offset(expert)
        for name, offset, geometry, role_format, role_spec in (
            ("gate", contract.gate_offset, contract.gate, contract.format, gate_spec),
            ("up", contract.up_offset, contract.gate, contract.format, gate_spec),
            ("down", contract.down_offset, contract.down, contract.down_format, down_spec),
        ):
            role_coarse = role_format in eq.ALL_BANK_FORMAT_NAMES and role_format in (
                "q4_g128_fp16", "q4_g256_fp16")
            codes, scales, _ = eq.independent_row_split_oracle(
                bank[begin + offset : begin + offset + geometry.payload_bytes],
                geometry.n,
                geometry.k,
                format=role_format,
                allow_coarse=role_coarse,
            )
            assert tuple(codes.shape) == (
                geometry.n,
                geometry.k // role_spec.group_size,
                role_spec.group_size,
            )
            assert torch.isfinite(scales).all()
        tail = bank[
            begin + contract.down_offset + contract.down.payload_bytes :
            begin + contract.record_stride
        ]
        assert not any(tail)


def test_engine_source_admits_exactly_the_recipe_formats():
    source = (ROOT / "src/models/gemma4/load.cpp").read_text(encoding="utf-8")
    types = {
        "q4_g32_fp16": "Q4_G32_FP16",
        "q4_g64_fp16": "Q4_G64_FP16",
        "q4_g128_fp16": "Q4_G128_FP16",
        "q4_g256_fp16": "Q4_G256_FP16",
        "q5_g64_fp16": "Q5_G64_FP16",
    }
    assert set(ENGINE_EXPERT_FORMATS) == set(types)
    for format in ENGINE_EXPERT_FORMATS:
        assert f"QType::{types[format]}" in source, format
    # One workspace is sized by the bank dimensions, so per-layer formats are admitted.
    program = (ROOT / "src/models/gemma4/program/program.cpp").read_text(encoding="utf-8")
    assert "per-layer and per-role formats are admitted" in program
    assert "one expert-bank format and geometry for every layer" not in program
    # The artifact registry and the tooling agree.
    for format in ENGINE_EXPERT_FORMATS:
        assert get_format(format).group_size in (32, 64, 128, 256)


def test_recipe_resolves_a_uniform_engine_format():
    resolved = resolve_expert_formats(
        {"schema": SCHEMA, "default": "q5_g64_fp16"},
        layers=3,
        experts=4,
        hidden=128,
        intermediate=64,
    )
    assert resolved == {
        0: {"gate_up": "q5_g64_fp16", "down": "q5_g64_fp16"},
        1: {"gate_up": "q5_g64_fp16", "down": "q5_g64_fp16"},
        2: {"gate_up": "q5_g64_fp16", "down": "q5_g64_fp16"},
    }


def test_recipe_resolves_coarse_gate_up_with_a_fine_down_per_layer():
    document = {
        "schema": SCHEMA,
        "default": "q4_g128_fp16",
        "roles": {"down": "q4_g64_fp16"},
        "layers": {"1": {"format": "q5_g64_fp16", "roles": {"down": "q5_g64_fp16"}}},
    }
    resolved = resolve_expert_formats(
        document, layers=2, experts=2, hidden=128, intermediate=64
    )
    assert resolved[0] == {"gate_up": "q4_g128_fp16", "down": "q4_g64_fp16"}
    assert resolved[1] == {"gate_up": "q5_g64_fp16", "down": "q5_g64_fp16"}


def test_recipe_refuses_unloadable_and_malformed_documents(tmp_path):
    with pytest.raises(ExpertFormatRecipeError, match="not loadable"):
        parse_recipe({"schema": SCHEMA, "default": "q6_g64_fp16"})
    with pytest.raises(ExpertFormatRecipeError, match="unknown keys"):
        parse_recipe({"schema": SCHEMA, "default": "q4_g64_fp16", "layer": {}})
    with pytest.raises(ExpertFormatRecipeError, match="outside"):
        parse_recipe(
            {"schema": SCHEMA, "default": "q4_g64_fp16", "experts": {"4": "q5_g64_fp16"}},
            experts=4,
        )
    with pytest.raises(ExpertFormatRecipeError, match="down role"):
        parse_recipe({"schema": SCHEMA, "roles": {"down": "q4_g128_fp16"}})
    path = tmp_path / "recipe.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ExpertFormatRecipeError, match="cannot read"):
        load_recipe(path)


def test_recipe_refuses_per_expert_mixing_and_disagreeing_gate_up():
    with pytest.raises(ExpertFormatRecipeError, match="mixed expert-bank formats"):
        resolve_expert_formats(
            {
                "schema": SCHEMA,
                "default": "q4_g64_fp16",
                "experts": {"1": "q5_g64_fp16"},
            },
            layers=1,
            experts=2,
            hidden=128,
            intermediate=64,
        )
    with pytest.raises(ExpertFormatRecipeError, match="gate and up"):
        resolve_expert_formats(
            {
                "schema": SCHEMA,
                "default": "q4_g64_fp16",
                "roles": {"up": "q5_g64_fp16"},
            },
            layers=1,
            experts=2,
            hidden=128,
            intermediate=64,
        )


def test_recipe_admits_mixed_layers_but_refuses_a_coarse_down():
    document = {
        "schema": SCHEMA,
        "default": "q4_g64_fp16",
        "layers": {"1": "q5_g64_fp16"},
    }
    resolved = resolve_expert_formats(
        document, layers=2, experts=2, hidden=128, intermediate=64
    )
    assert resolved[1]["gate_up"] == "q5_g64_fp16"
    assert resolved[0]["gate_up"] == "q4_g64_fp16"
    bad = {
        "schema": SCHEMA,
        "default": "q4_g64_fp16",
        "layers": {"0": {"format": "q4_g128_fp16"}},
    }
    with pytest.raises(ExpertFormatRecipeError, match="coarse"):
        resolve_expert_formats(
            bad, layers=1, experts=2, hidden=128, intermediate=64
        )


def test_route_counts_promote_whole_layers_or_refuse_the_expert_intent():
    counts = {
        "layers": [
            {"layer": 0, "counts": [10, 1, 1, 0]},
            {"layer": 1, "counts": [0, 9, 2, 1]},
            {"layer": 2, "counts": [4, 4, 1, 1]},
        ]
    }
    promoted = recipe_from_route_counts(counts, top_experts=2)
    assert promoted["layers"] == {"0": "q5_g64_fp16", "1": "q5_g64_fp16", "2": "q5_g64_fp16"}
    resolved = resolve_expert_formats(
        promoted, layers=3, experts=4, hidden=128, intermediate=64
    )
    assert {roles["gate_up"] for roles in resolved.values()} == {"q5_g64_fp16"}
    assert {roles["down"] for roles in resolved.values()} == {"q5_g64_fp16"}

    filtered = recipe_from_route_counts(counts, top_experts=2, min_share=0.85)
    assert filtered.get("layers", {}).get("2") is None
    # Layer 0's top two carry 11/12 and layer 1's 11/12; layer 2's 8/10.
    assert filtered["layers"] == {"0": "q5_g64_fp16", "1": "q5_g64_fp16"}

    intent = recipe_from_route_counts(counts, top_experts=1, collapse="expert")
    with pytest.raises(ExpertFormatRecipeError, match="mixed expert-bank formats"):
        resolve_expert_formats(
            intent, layers=3, experts=4, hidden=128, intermediate=64
        )


def test_route_helper_requires_a_real_precision_increase():
    counts = {"layers": [{"layer": 0, "counts": [1, 2]}]}
    with pytest.raises(ExpertFormatRecipeError, match="higher precision"):
        recipe_from_route_counts(
            counts, base="q5_g64_fp16", promoted="q4_g64_fp16", top_experts=1
        )
    with pytest.raises(ExpertFormatRecipeError, match="higher precision"):
        recipe_from_route_counts(
            counts, base="q4_g32_fp16", promoted="q4_g64_fp16", top_experts=1
        )
    # Same bits, finer groups is a precision increase.
    assert recipe_from_route_counts(
        counts, base="q4_g64_fp16", promoted="q4_g32_fp16", top_experts=1
    )["layers"] == {"0": "q4_g32_fp16"}


def test_uniform_recipe_helper_is_engine_loadable():
    document = recipe_for_uniform_format("q4_g32_fp16", layers=2)
    resolved = resolve_expert_formats(
        document, layers=2, experts=2, hidden=128, intermediate=64
    )
    assert resolved == {
        0: {"gate_up": "q4_g32_fp16", "down": "q4_g32_fp16"},
        1: {"gate_up": "q4_g32_fp16", "down": "q4_g32_fp16"},
    }
    coarse = recipe_for_uniform_format("q4_g128_fp16", down_format="q5_g64_fp16", layers=1)
    assert resolve_expert_formats(
        coarse, layers=1, experts=2, hidden=128, intermediate=64
    ) == {0: {"gate_up": "q4_g128_fp16", "down": "q5_g64_fp16"}}


def test_real_26b_coarse_gate_up_geometry_avoids_the_down_partial_group():
    # Real 26B shape: H=2816 (11 groups of 256, 22 of 128), I=704 (11 groups of 64 + one pad).
    contract = expert_bank_contract("q4_g256_fp16", (128, 2816, 704), "q4_g64_fp16")
    assert contract.gate.groups_per_row == 11
    assert contract.down_logical_groups == 11
    assert contract.down_padding_groups == 1  # 704 -> 768 at g64 is 12 physical groups (11 + 1)
    assert contract.gate.payload_bytes < expert_bank_contract(
        "q4_g64_fp16", (128, 2816, 704)
    ).gate.payload_bytes
    with pytest.raises(ValueError, match="coarse"):
        expert_bank_contract("q4_g64_fp16", (128, 2816, 704), "q4_g256_fp16")


class _Target:
    def __init__(self, format: str, shape, down_format: str | None = None):
        self.format = format
        self.shape = shape
        self.down_format = down_format


class _Input:
    def __init__(self, parameter: str):
        self.parameter = parameter


class _Request:
    def __init__(self, format: str, shape, bank_dir: Path, arm: str = "routed",
                 down_format: str | None = None):
        self.inputs = [_Input("text/layers/0/experts")]
        self.target = _Target(format, shape, down_format)
        self.parameters = {"bank_dir": str(bank_dir), "arm": arm}
        self.device = "cpu"

    def job(self, produce):
        return types.SimpleNamespace(produce=produce)


def _write_solver_layer(root: Path, format: str, bank: bytes) -> Path:
    bank_dir = root / "routed"
    bank_dir.mkdir()
    path = bank_dir / "layer-00.bin"
    path.write_bytes(bank)
    manifest = {
        "format": format,
        "down_format": format,
        "banks": {
            "routed": {
                "path": str(path),
                "bytes": len(bank),
                "sha256": hashlib.sha256(bank).hexdigest(),
            }
        },
    }
    (root / "layer-00.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bank_dir


def test_import_bank_checks_the_solver_manifest_format(tmp_path):
    bank = _tiny_bank("q5_g64_fp16")
    bank_dir = _write_solver_layer(tmp_path, "q5_g64_fp16", bank)
    request = _Request("q5_g64_fp16", (2, 128, 64), bank_dir)
    written = bytearray()

    class Output:
        def write_bytes(self, offset, data):
            assert offset == 0
            written.extend(data)

    import_gemma4_expert_bank(request).produce(Output())
    assert bytes(written) == bank

    wrong = _Request("q4_g64_fp16", (2, 128, 64), bank_dir)
    with pytest.raises(ValueError, match="manifest formats"):
        import_gemma4_expert_bank(wrong)


def test_import_bank_refuses_a_legacy_manifest_for_a_non_q4_bank(tmp_path):
    bank = _tiny_bank("q5_g64_fp16")
    bank_dir = _write_solver_layer(tmp_path, "q5_g64_fp16", bank)
    manifest_path = tmp_path / "layer-00.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["format"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    request = _Request("q5_g64_fp16", (2, 128, 64), bank_dir)
    with pytest.raises(ValueError, match="no format"):
        import_gemma4_expert_bank(request)
