#!/usr/bin/env python3
"""Consumer-visible negative controls for the 26B local-contract gates.

Each test drives the same arithmetic/gate primitives used by
``gemma4_26b_local_contract.py`` on a small deterministic fixture and requires the
gate to *detect* a real bug class: an off-by-one causal mask, a wrong GQA map, a
wrong prope direction, a GeGLU cast-order change, a reversed exact-tie policy and a
corrupted weight word.  These are detection tests, not source-string assertions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gemma4_26b_local_contract as C  # noqa: E402


def test_mask_and_gqa_controls_detected() -> None:
    rng = np.random.default_rng(7)
    tokens, q_heads, kv_heads, dim = 7, 4, 2, 8
    q = C.to_bf16(rng.standard_normal((tokens, q_heads, dim)) * 0.5)
    k = C.to_bf16(rng.standard_normal((tokens, kv_heads, dim)) * 0.5)
    v = C.to_bf16(rng.standard_normal((tokens, kv_heads, dim)) * 0.5)
    correct = C.attention64(q, k, v, q_heads // kv_heads)
    for mode in ("no_self", "one_future"):
        wrong = C.attention64(q, k, v, q_heads // kv_heads, mask=mode)
        assert C.rel_l2(wrong, correct) > 0.1
    wrong = C.attention64(q, k, v, q_heads // kv_heads, gqa="wrong")
    assert C.rel_l2(wrong, correct) > 0.1


def test_geglu_cast_order_detected() -> None:
    gate = C.to_bf16(np.array([-3.02], dtype=np.float32))
    up = C.to_bf16(np.array([-3.1], dtype=np.float32))
    one_round = C.geglu64(gate, up)
    two_round = C.geglu_two_round64(gate, up)
    assert not np.array_equal(C.bf16_bits(one_round), C.bf16_bits(two_round))
    assert C.rel_l2(two_round, one_round) > C.U_BF16


def test_router_exact_tie_low_id_and_detection() -> None:
    logits = np.full(128, -10.0, dtype=np.float32)
    logits[10:19] = 5.0                       # exact 8th/9th tie
    low, low_weights, _, low_margin = C.router_select(logits, np.ones(128, np.float32), "low")
    high, high_weights, _, high_margin = C.router_select(logits, np.ones(128, np.float32), "high")
    assert low.tolist() == list(range(10, 18))
    assert set(low.tolist()) != set(high.tolist())
    assert low_margin == 0.0 and high_margin == 0.0
    assert np.allclose(np.sort(low_weights), np.sort(high_weights))


def test_corrupt_weight_detected_by_bytes_and_bound() -> None:
    k = 64
    x = C.to_bf16(np.ones(k, dtype=np.float32))
    row = np.ones(k, dtype=np.float32)
    row[17] = 0.0
    ideal, absolute = C.ideal_linear(x, row[None, :])
    bound = C.linear_bound(absolute, ideal, k)
    assert abs(float(ideal[0]) - float(absolute[0])) < 1e-12

    corrupted = row.copy()
    corrupted[17] = 1.0
    assert not np.array_equal(C.bf16_bits(corrupted), C.bf16_bits(row))
    corrupt_ideal, corrupt_absolute = C.ideal_linear(x, corrupted[None, :])
    corrupt_bound = C.linear_bound(corrupt_absolute, corrupt_ideal, k)
    error = abs(float(corrupt_ideal[0]) - float(ideal[0]))
    assert error > float(corrupt_bound[0])          # the S4 gate would flag it


def test_norm_direct_cast_semantics() -> None:
    rng = np.random.default_rng(3)
    x = C.to_bf16(rng.standard_normal(32) * 2.0)
    gain = C.to_bf16(rng.standard_normal(32) * 0.5)
    out = C.rmsnorm64(x, gain)
    assert np.array_equal(out.view(np.uint32) & 0xFFFF, np.zeros(32, dtype=np.uint32))
    manual = x.astype(np.float64) / np.sqrt(np.mean(x.astype(np.float64) ** 2) + C.RMS_EPS)
    manual = C.to_bf16(manual * gain.astype(np.float64))
    assert np.array_equal(out, manual)


def test_prope_inverse_composition_detected() -> None:
    dim, heads = 8, 2
    perm = np.array([0, 1, 4, 5, 2, 3, 6, 7], dtype=np.int64)
    inverse = np.argsort(perm)
    rng = np.random.default_rng(11)
    attention = C.to_bf16(rng.standard_normal((heads, dim)))
    weight = rng.standard_normal((dim, heads * dim)).astype(np.float32)
    weight_permuted = weight.reshape(dim, heads, dim)[:, :, perm].reshape(dim, -1)

    unpermuted = attention[:, inverse].reshape(-1)
    direct = weight @ unpermuted
    composed = weight_permuted @ attention.reshape(-1)
    assert np.allclose(direct, composed, atol=1e-5)

    identity = weight @ attention.reshape(-1)
    random = weight @ attention[:, np.random.default_rng(5).permutation(dim)].reshape(-1)
    assert C.rel_l2(identity, direct) > 0.1
    assert C.rel_l2(random, direct) > 0.1


def test_a16_fold_representation_zero_and_constant() -> None:
    activation = np.zeros(64, dtype=np.float32)
    signed, emax = C.a16_encode_row(activation)
    assert np.all(signed == 0) and emax == 1
    codes = np.ones((2, 1, 64), dtype=np.int64)
    scales = np.ones((2, 1), dtype=np.float32)
    out = C.exact_fold_row(signed, emax, codes, scales)
    assert np.array_equal(out, np.zeros(2, dtype=np.float32))

    activation = C.to_bf16(np.ones(64, dtype=np.float32))
    signed, emax = C.a16_encode_row(activation)
    out = C.exact_fold_row(signed, emax, codes, scales)
    manual_value = np.float32(np.float32(signed.sum()) * np.float32(2.0 ** (emax - 147)))
    manual = C.to_bf16(np.array([manual_value] * 2, dtype=np.float32))
    assert np.array_equal(out, manual)
