"""Write a tiny gemma4_expert_rs_k64_v1 bank with the Python packer and let the native reader
open it. The artifact's record arithmetic, padding receipt and every gate/up/down payload must
match the Python contract byte-for-byte; the native test also mutates its own copy to prove the
padding, tail, truncation and scale refusals."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

try:
    import torch
except ModuleNotFoundError:
    # The configured build Python need not carry the conversion dependencies. The native reader's
    # own suite still runs; this fixture needs the Python packer.
    print("SKIP: torch is not installed in this Python", file=sys.stderr)
    raise SystemExit(77)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.convert.gemma4_experts import (
    BANK_LAYOUT,
    expert_bank_contract,
    pack_expert_bank,
    verify_expert_bank,
)

CASES = (
    # object id, gate/up format, down format, experts, hidden, intermediate. down K (I) is 64 or
    # 128, so every case pads to 256; the coarse cases carry one format role each.
    ("experts_q4_g64", "q4_g64_fp16", None, 2, 128, 64),
    ("experts_q4_g32", "q4_g32_fp16", None, 1, 128, 64),
    ("experts_q5_g64", "q5_g64_fp16", None, 1, 128, 64),
    ("experts_g128_down_g64", "q4_g128_fp16", "q4_g64_fp16", 2, 256, 128),
    ("experts_g256_down_g64", "q4_g256_fp16", "q4_g64_fp16", 1, 256, 128),
)


def case_bank(generator, format, down_format, experts, hidden, intermediate):
    scale = 0.5
    gate = torch.randn(experts, intermediate, hidden, generator=generator) * scale
    up = torch.randn(experts, intermediate, hidden, generator=generator) * scale
    down = torch.randn(experts, hidden, intermediate, generator=generator) * scale
    gate_up = torch.cat((gate, up), dim=1).to(torch.bfloat16)
    bank = pack_expert_bank(
        gate_up,
        down.to(torch.bfloat16),
        format,
        down_format=down_format,
        expected=(experts, hidden, intermediate),
        verify=True,
    )
    contract = expert_bank_contract(format, (experts, hidden, intermediate), down_format)
    return bank, contract, verify_expert_bank(bank, contract)


def write_expected(root: Path, object_id: str, format: str, down_format: str | None, bank: bytes,
                   contract, stats: dict) -> None:
    expected = root / object_id
    expected.mkdir()
    for expert in range(contract.experts):
        begin = contract.record_offset(expert)
        for name, offset, length in (
            ("gate", contract.gate_offset, contract.gate.payload_bytes),
            ("up", contract.up_offset, contract.gate.payload_bytes),
            ("down", contract.down_offset, contract.down.payload_bytes),
        ):
            (expected / f"e{expert}_{name}.bin").write_bytes(
                bank[begin + offset : begin + offset + length]
            )
    manifest = {
        "object": object_id,
        "layout": BANK_LAYOUT,
        "format": format,
        "experts": contract.experts,
        "hidden": contract.hidden,
        "intermediate": contract.intermediate,
        "record_bytes": contract.record_bytes,
        "record_stride": contract.record_stride,
        "payload_bytes": contract.layer_bytes,
        "down_offset": contract.down_offset,
        "down_k": contract.down.k,
        "down_k_pad": contract.down.k_pad,
        "down_logical_groups": contract.down_logical_groups,
        "down_padding_groups": contract.down_padding_groups,
        "padding_groups": stats["padding_groups"],
        "padding_bytes": stats["padding_bytes"],
    }
    if down_format is not None:
        manifest["down_format"] = down_format
    (expected / "geometry.json").write_text(json.dumps(manifest, indent=2))


def main() -> int:
    executable = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="infernix-gemma4-expert-interop-") as temporary:
        root = Path(temporary)
        expected = root / "expected"
        expected.mkdir()
        specs = []
        banks = []
        for index, (object_id, format, down_format, experts, hidden, intermediate) in enumerate(CASES):
            generator = torch.Generator().manual_seed(2600 + index)
            bank, contract, stats = case_bank(
                generator, format, down_format, experts, hidden, intermediate
            )
            write_expected(expected, object_id, format, down_format, bank, contract, stats)
            specs.append(TensorSpec(object_id, (experts, hidden, intermediate), format, BANK_LAYOUT,
                                    down_format=down_format))
            banks.append((object_id, bank))

        path = root / "gemma4_experts.ninfer"
        with ArtifactWriter(
            path,
            [TensorSpec("bias", (130,), "bf16", "contiguous_le_v1"), *specs],  # bias misaligns
            components={"text": {"config": {}}},
            bindings={object_id: {"object": object_id} for object_id, _ in banks},
        ) as writer:
            writer.write_object("bias", bytes(260))
            for object_id, bank in banks:
                writer.write_object(object_id, bank)
        for object_id, _ in banks:
            result = subprocess.run([executable, "--interop", str(path), str(expected / object_id)])
            if result.returncode:
                return result.returncode
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
