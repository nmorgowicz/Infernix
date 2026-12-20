"""Mixed-format layers with two or more zero-count experts must solve.

Regression for the producer defect recorded in the DC 26B quant study (preregistration section 15):
the zero-count branch used to reassign the local ``rtn_down`` function, so the *second* zero-count
expert in one layer raised ``TypeError: 'QuantizedMatrix' object is not callable``. DC layer 0 has
three zero-count experts on the RP capture and two on the EN capture, so a mixed q4 gate/up +
q5 down layer could not be solved at all. The branch now keeps the per-role RTN function intact and
the whole layer solves.
"""

from __future__ import annotations

import torch

from tools.convert.gemma4_experts import expert_bank_contract, verify_expert_bank
from tools.gptq import expert_quant as eq
from tools.gptq import gptq_solver as gs
from tools.gptq import wholemodel_solve as ws


def _weights(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=generator) * 0.05).to(torch.bfloat16)


def _capture(windows: int, context: int, hidden: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    x_all = (torch.randn(windows, context, hidden, generator=generator) * 0.1).to(torch.bfloat16)
    # Every position routes to the top 8 experts 2..experts-1 exactly once, so experts 0 and 1 are
    # the two zero-count experts and every other expert has one routed row per position.
    router = torch.empty((windows, context, 8), dtype=torch.int32)
    for slot in range(8):
        router[:, :, slot] = slot + 2
    return x_all, router


def test_mixed_layer_with_two_zero_count_experts_solves(monkeypatch):
    pytest = __import__("pytest")
    pytest.importorskip("compressed_tensors")
    pytest.importorskip("llmcompressor")

    experts, hidden, intermediate = 10, 64, 64
    windows, context = 8, 16
    monkeypatch.setattr(ws, "EXPERTS", experts)
    monkeypatch.setattr(ws, "HIDDEN", hidden)
    monkeypatch.setattr(ws, "INTERMEDIATE", intermediate)
    monkeypatch.setattr(ws, "THRESHOLD_GATE_UP", 1 << 20)
    monkeypatch.setattr(ws, "THRESHOLD_DOWN", 1 << 20)
    monkeypatch.setattr(ws, "WINDOWS", windows)
    monkeypatch.setattr(ws, "CONTEXT", context)
    monkeypatch.setattr(ws, "CPU_EXPERT_CHUNK", experts)

    # A genuinely mixed contract: q4_g32 gate/up, q5_g64 down.
    contract = expert_bank_contract("q4_g32_fp16", (experts, hidden, intermediate), "q5_g64_fp16")
    assert contract.format != contract.down_format

    x_all, router = _capture(windows, context, hidden, seed=7)
    counts = torch.bincount(router.flatten().to(torch.int64), minlength=experts).tolist()
    assert counts[0] == 0 and counts[1] == 0
    assert counts[2] == windows * context and counts[3] == windows * context

    gate_up = _weights((experts, 2 * intermediate, hidden), seed=11)
    down = _weights((experts, hidden, intermediate), seed=12)

    def rtn(weight):
        return eq.quantize_rtn_abs(weight, format=contract.format, allow_coarse=True)

    def weighted(weight, importance):
        return eq.weighted_rtn(weight, importance, format=contract.format, allow_coarse=True)

    def rtn_down(weight):
        return eq.quantize_rtn_abs(weight, format=contract.down_format)

    def weighted_down(weight, importance):
        return eq.weighted_rtn(weight, importance, format=contract.down_format)

    gu_all = ws.all_token_gate_up_stats(x_all)
    gu_prepared = gs.prepare_hessian(gu_all[0])
    solves = {"gptq_gate_up": 0, "gptq_down": 0, "weighted_searches": 0,
              "shared_records": 0, "arm_records": 0}
    fallbacks: list[dict] = []
    word_hashes = {"routed": {}, "alltoken": {}}
    bank_r = bytearray(contract.layer_bytes)
    bank_a = bytearray(contract.layer_bytes)

    ws._solve_experts_cpu(
        0, x_all, x_all.to("cpu"), router.to(torch.int64), counts, gate_up, down, contract,
        rtn, weighted, rtn_down, weighted_down, gu_all, gu_prepared,
        solves, fallbacks, word_hashes, bank_r, bank_a, "cpu",
    )

    assert fallbacks == []
    assert sorted(int(expert) for expert in word_hashes["routed"]) == list(range(experts))
    assert sorted(int(expert) for expert in word_hashes["alltoken"]) == list(range(experts))
    # Every expert solves gate/up on the all-token Hessian; every expert solves all-token down.
    assert solves["gptq_gate_up"] == 2 * experts
    assert solves["gptq_down"] == experts
    assert verify_expert_bank(bytes(bank_r), contract)["matrices"] == 3 * experts
    assert verify_expert_bank(bytes(bank_a), contract)["matrices"] == 3 * experts
    assert bytes(bank_r) != bytes(bank_a)
