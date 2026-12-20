"""The CPU restatement must stay byte-identical to the stock GPTQ solver."""

from __future__ import annotations

import torch

from tools.gptq import expert_quant as eq
from tools.gptq import gptq_solver as gs


def _weight(rows: int, cols: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, cols, generator=generator) * 0.05).to(torch.bfloat16).float()


def _hessian(cols: int, seed: int, rows: int = 64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return eq.hessian_from_inputs(torch.randn(rows, cols, generator=generator))


def test_batched_pair_and_partial_block_match_stock():
    pytest = __import__("pytest")
    pytest.importorskip("compressed_tensors")
    pytest.importorskip("llmcompressor")
    for k, rows in ((192, 8), (704, 4)):
        hessian = _hessian(k, seed=k)
        first = _weight(rows, k, seed=k + 1)
        second = _weight(rows, k, seed=k + 2)
        importance = torch.rand(k, generator=torch.Generator().manual_seed(k + 3)) + 0.01
        for format in ("q4_g64_fp16", "q5_g64_fp16"):
            first_scale = eq.weighted_rtn(first, importance, format=format).scales
            second_scale = eq.weighted_rtn(second, importance, format=format).scales
            stock_first = eq.gptq(first, first_scale, hessian, format=format)
            stock_second = eq.gptq(second, second_scale, hessian, format=format)
            pair = gs.solve_cpu(
                [first, second], [first_scale, second_scale], hessian, format=format
            )
            for stock, result in ((stock_first, pair[0]), (stock_second, pair[1])):
                assert torch.equal(stock.codes, result.codes)
                assert torch.equal(stock.scales, result.scales)
                assert result.loss == stock.loss


def test_prepare_shares_one_inverse_without_changing_the_solve():
    pytest = __import__("pytest")
    pytest.importorskip("compressed_tensors")
    pytest.importorskip("llmcompressor")
    k, rows = 192, 4
    hessian = _hessian(k, seed=11).clone()
    hessian[0, :] = 0.0
    hessian[:, 0] = 0.0
    weight = _weight(rows, k, seed=12)
    scale = eq.weighted_rtn(weight, torch.ones(k)).scales
    stock = eq.gptq(weight, scale, hessian)
    prepared = gs.prepare_hessian(hessian)
    assert prepared.ok
    assert bool(prepared.dead[0])
    result = gs.solve_cpu([weight], [scale], hessian, format="q4_g64_fp16", prepared=prepared)[0]
    assert torch.equal(stock.codes, result.codes)
    assert torch.equal(stock.scales, result.scales)
