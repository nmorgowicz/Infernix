"""Write a tiny two-layer Gemma 4 26B-shaped MoE artifact with the Python packer and open it
with the native experiment-grade binder.

Each layer has four experts and a small H/I that still exercises the registered K64 group and a
logical down K that is not a multiple of 128 (I=192 pads to 256, three logical g64 groups plus
one padding group). The artifact also stores the high-precision router projection, router scale,
per-expert scale and the three feed-forward norms as direct BF16 objects. The script records each
object's SHA-256 and the exact Python bank contract, dumps every expert's gate/up/down payload and
scale plane plus each direct tensor, and requires the native binder to match byte-for-byte.

26B itself remains refused: the artifact's text config sets enable_moe_block, which
src/models/gemma4/config.cpp rejects before the production loader can bind anything.

Usage:
    moe_bind_interop.py <native-test-executable> [--keep <directory>]
    moe_bind_interop.py --output <directory>

`--keep`/`--output` retain the artifact, contract and expected files in a campaign directory;
without it the fixture is built in a temporary directory and removed.
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import torch
except ModuleNotFoundError:
    # The configured build Python need not carry conversion dependencies. The native binder test
    # still runs; this fixture needs the Python packer.
    print("SKIP: torch is not installed in this Python", file=sys.stderr)
    raise SystemExit(77)

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.convert.gemma4_experts import (
    BANK_LAYOUT,
    expert_bank_contract,
    pack_expert_bank,
    verify_expert_bank,
)

HIDDEN = 128
INTERMEDIATE = 192
EXPERTS = 4
PREFIX = "model.language_model."
LAYERS = (
    ("q4_g64_fp16", 2601),
    ("q5_g64_fp16", 2602),
)


def bf16_bytes(tensor: torch.Tensor) -> bytes:
    words = tensor.to(torch.bfloat16).contiguous().reshape(-1).view(torch.int16).tolist()
    return struct.pack(f"<{len(words)}h", *words)


def layer_names(layer: int) -> dict[str, str]:
    base = f"{PREFIX}layers.{layer}."
    return {
        "bank": base + "experts.bank",
        "router_projection": base + "router.proj.weight",
        "router_scale": base + "router.scale",
        "per_expert_scale": base + "router.per_expert_scale",
        "pre_feedforward_norm_2": base + "pre_feedforward_layernorm_2.weight",
        "post_feedforward_norm_1": base + "post_feedforward_layernorm_1.weight",
        "post_feedforward_norm_2": base + "post_feedforward_layernorm_2.weight",
    }


def layer_sources(generator: torch.Generator, layer: int):
    e, h, i = EXPERTS, HIDDEN, INTERMEDIATE
    gate = torch.randn(e, i, h, generator=generator) * 0.25
    up = torch.randn(e, i, h, generator=generator) * 0.25
    down = torch.randn(e, h, i, generator=generator) * 0.25
    gate_up = torch.cat((gate, up), dim=1).to(torch.bfloat16)
    down = down.to(torch.bfloat16)
    router_projection = (torch.randn(e, h, generator=generator) * 0.5).to(torch.bfloat16)
    router_scale = (0.75 + 0.5 * torch.rand(h, generator=generator)).to(torch.bfloat16)
    per_expert_scale = (0.9 + 0.2 * torch.rand(e, generator=generator)).to(torch.bfloat16)
    norms = {
        "pre_feedforward_norm_2": (0.5 + 0.5 * torch.rand(h, generator=generator)).to(torch.bfloat16),
        "post_feedforward_norm_1": (0.5 + 0.5 * torch.rand(h, generator=generator)).to(torch.bfloat16),
        "post_feedforward_norm_2": (0.5 + 0.5 * torch.rand(h, generator=generator)).to(torch.bfloat16),
    }
    return gate_up, down, router_projection, router_scale, per_expert_scale, norms


def contract_dict(format: str) -> dict:
    contract = expert_bank_contract(format, (EXPERTS, HIDDEN, INTERMEDIATE))
    return {
        "layout": BANK_LAYOUT,
        "format": format,
        "experts": contract.experts,
        "hidden": contract.hidden,
        "intermediate": contract.intermediate,
        "group_size": contract.group_size,
        "bits": contract.bits,
        "down_format": contract.down_format,
        "down_group_size": contract.down_group_size,
        "down_bits": contract.down_bits,
        "record_bytes": contract.record_bytes,
        "record_stride": contract.record_stride,
        "layer_bytes": contract.layer_bytes,
        "gate_offset": contract.gate_offset,
        "up_offset": contract.up_offset,
        "down_offset": contract.down_offset,
        "down_k": contract.down.k,
        "down_k_pad": contract.down.k_pad,
        "down_logical_groups": contract.down_logical_groups,
        "down_padding_groups": contract.down_padding_groups,
        "padding_groups": contract.down_padding_groups * contract.down.n * EXPERTS,
        "padding_bytes": contract.down_padding_groups
        * contract.down.n
        * EXPERTS
        * (contract.group_size * contract.bits // 8 + 2),
        "gate": {
            "n": contract.gate.n,
            "k": contract.gate.k,
            "k_pad": contract.gate.k_pad,
            "groups_per_row": contract.gate.groups_per_row,
            "base_bytes_per_group": contract.gate.base_bytes_per_group,
            "high_bytes_per_group": contract.gate.high_bytes_per_group,
            "base_row_bytes": contract.gate.base_row_bytes,
            "high_row_bytes": contract.gate.high_row_bytes,
            "scale_row_bytes": contract.gate.scale_row_bytes,
            "base_bytes": contract.gate.base_bytes,
            "high_offset": contract.gate.high_offset,
            "high_bytes": contract.gate.high_bytes,
            "scale_offset": contract.gate.scale_offset,
            "scale_bytes": contract.gate.scale_bytes,
            "payload_bytes": contract.gate.payload_bytes,
        },
        "down": {
            "n": contract.down.n,
            "k": contract.down.k,
            "k_pad": contract.down.k_pad,
            "groups_per_row": contract.down.groups_per_row,
            "base_bytes_per_group": contract.down.base_bytes_per_group,
            "high_bytes_per_group": contract.down.high_bytes_per_group,
            "base_row_bytes": contract.down.base_row_bytes,
            "high_row_bytes": contract.down.high_row_bytes,
            "scale_row_bytes": contract.down.scale_row_bytes,
            "base_bytes": contract.down.base_bytes,
            "high_offset": contract.down.high_offset,
            "high_bytes": contract.down.high_bytes,
            "scale_offset": contract.down.scale_offset,
            "scale_bytes": contract.down.scale_bytes,
            "payload_bytes": contract.down.payload_bytes,
        },
    }


def write_expected_layer(expected: Path, layer: int, bank: bytes, contract, direct: dict) -> dict:
    names = layer_names(layer)
    payload = {
        "bank": hashlib.sha256(bank).hexdigest(),
    }
    for expert in range(EXPERTS):
        begin = contract.record_offset(expert)
        for name, geometry in (
            ("gate", contract.gate),
            ("up", contract.gate),
            ("down", contract.down),
        ):
            offset = {"gate": contract.gate_offset, "up": contract.up_offset, "down": contract.down_offset}[name]
            body = bank[begin + offset : begin + offset + geometry.payload_bytes]
            assert len(body) == geometry.payload_bytes
            (expected / f"layer{layer}_e{expert}_{name}.bin").write_bytes(body)
            scales = body[geometry.scale_offset : geometry.scale_offset + geometry.scale_bytes]
            assert len(scales) == geometry.scale_bytes
            (expected / f"layer{layer}_e{expert}_{name}.scales.bin").write_bytes(scales)
    for role, (raw, _kind) in direct.items():
        (expected / f"layer{layer}_{role}.bin").write_bytes(raw)
        payload[role] = hashlib.sha256(raw).hexdigest()
    return payload


def build(root: Path) -> Path:
    expected = root / "expected"
    expected.mkdir()
    specs = []
    objects: list[tuple[str, bytes]] = []
    layers = []
    for layer, (format, seed) in enumerate(LAYERS):
        generator = torch.Generator().manual_seed(seed)
        gate_up, down, router_projection, router_scale, per_expert_scale, norms = layer_sources(
            generator, layer
        )
        bank = pack_expert_bank(
            gate_up,
            down,
            format,
            expected=(EXPERTS, HIDDEN, INTERMEDIATE),
            verify=True,
        )
        contract = expert_bank_contract(format, (EXPERTS, HIDDEN, INTERMEDIATE))
        verify_expert_bank(bank, contract)
        names = layer_names(layer)
        direct = {
            "router_projection": (bf16_bytes(router_projection), "direct"),
            "router_scale": (bf16_bytes(router_scale), "direct"),
            "per_expert_scale": (bf16_bytes(per_expert_scale), "direct"),
            **{role: (bf16_bytes(value), "norm") for role, value in norms.items()},
        }
        hashes = write_expected_layer(expected, layer, bank, contract, direct)
        entry = contract_dict(format)
        entry["bank"] = {
            "object": names["bank"],
            "sha256": hashes["bank"],
            **{key: entry[key] for key in (
                "format", "down_format", "experts", "hidden", "intermediate", "group_size", "bits",
                "down_group_size", "down_bits",
                "record_bytes", "record_stride", "layer_bytes", "gate_offset", "up_offset",
                "down_offset", "down_k", "down_k_pad", "down_logical_groups",
                "down_padding_groups", "padding_groups", "padding_bytes",
            )},
        }
        entry["bank"]["gate"] = entry.pop("gate")
        entry["bank"]["down"] = entry.pop("down")
        for role, (_raw, _kind) in direct.items():
            shape = {
                "router_projection": [EXPERTS, HIDDEN],
                "router_scale": [HIDDEN],
                "per_expert_scale": [EXPERTS],
                "pre_feedforward_norm_2": [HIDDEN],
                "post_feedforward_norm_1": [HIDDEN],
                "post_feedforward_norm_2": [HIDDEN],
            }[role]
            entry[role] = {
                "object": names[role],
                "sha256": hashes[role],
                "shape": shape,
            }
        layers.append(entry)
        specs.append(TensorSpec(names["bank"], (EXPERTS, HIDDEN, INTERMEDIATE), format, BANK_LAYOUT))
        objects.append((names["bank"], bank))
        for role, (raw, _kind) in direct.items():
            shape = tuple(entry[role]["shape"])
            specs.append(TensorSpec(names[role], shape, "bf16", "contiguous_le_v1"))
            objects.append((names[role], raw))

    entry_path = root / "gemma4_26b_tiny.ninfer"
    with ArtifactWriter(
        entry_path,
        specs,
        components={
            "text": {
                "config": {
                    "architectures": ["Gemma4ForConditionalGeneration"],
                    "model_type": "gemma4",
                    "enable_moe_block": True,
                }
            }
        },
        bindings={object_id: {"object": object_id} for object_id, _ in objects},
        metadata={"fixture": "gemma4-26b-moe-bind-tiny", "layers": len(LAYERS),
                  "experts": EXPERTS, "hidden": HIDDEN, "intermediate": INTERMEDIATE},
    ) as writer:
        for object_id, raw in objects:
            writer.write_object(object_id, raw)

    contract = {
        "artifact": entry_path.name,
        "layout": BANK_LAYOUT,
        "experts": EXPERTS,
        "hidden": HIDDEN,
        "intermediate": INTERMEDIATE,
        "layers": layers,
    }
    (root / "contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")

    hashes = {
        "artifact_entry_sha256": hashlib.sha256(entry_path.read_bytes()).hexdigest(),
        "objects": {
            object_id: hashlib.sha256(raw).hexdigest() for object_id, raw in objects
        },
    }
    (root / "object-hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return entry_path


def run_native(executable: Path, root: Path) -> int:
    result = subprocess.run(
        [
            str(executable),
            "--interop",
            str(root / "gemma4_26b_tiny.ninfer"),
            str(root / "contract.json"),
            str(root / "expected"),
        ]
    )
    return result.returncode


def main(argv: list[str]) -> int:
    executable: Path | None = None
    output: Path | None = None
    keep: Path | None = None
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--output":
            index += 1
            output = Path(argv[index])
        elif argument == "--keep":
            index += 1
            keep = Path(argv[index])
        elif argument.startswith("-"):
            raise SystemExit(f"unknown option {argument}")
        elif executable is None:
            executable = Path(argument)
        else:
            raise SystemExit(f"unexpected argument {argument}")
        index += 1

    if output is not None or keep is not None:
        target = output if output is not None else keep
        assert target is not None
        target.mkdir(parents=True, exist_ok=True)
        entry = build(target)
        print(f"wrote {entry} and {target / 'contract.json'}")
        if executable is not None:
            return run_native(executable, target)
        return 0

    with tempfile.TemporaryDirectory(prefix="infernix-gemma4-moe-bind-") as temporary:
        entry = build(Path(temporary))
        print(f"built {entry}")
        if executable is None:
            raise SystemExit("usage: moe_bind_interop.py <native-test-executable> [--keep DIR]")
        return run_native(executable, Path(temporary))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
