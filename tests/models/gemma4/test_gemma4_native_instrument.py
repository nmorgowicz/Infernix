"""Deterministic unit checks for the independent 26B native arithmetic instrument.

These are numeric fixtures, not code-string assertions. They need no checkpoint or artifact:
BF16 round-to-nearest-even, the exact A16 encode, the exact group fold, the canonical one-round
GeGLU boundary, the score-dtype counterexample, and the native RoPE frequency form.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gemma4_26b_native_cpu_instrument as inst  # noqa: E402


def test_bf16_round_to_nearest_even():
    assert inst.bf16_bits(np.array([1.0], dtype=np.float32))[0] == 0x3F80
    assert inst.bf16_bits(np.array([1.5], dtype=np.float32))[0] == 0x3FC0
    # Exact halfway between 0x3F80 and 0x3F81 -> even low bit (0x3F80).
    halfway = np.array([0x3F808000], dtype=np.uint32).view(np.float32)
    assert inst.bf16_bits(halfway)[0] == 0x3F80
    nan = np.array([np.nan], dtype=np.float32)
    assert inst.bf16_bits(nan)[0] == 0x7FC0


def test_a16_encode_exact():
    x = inst.to_bf16(np.array([[1.0, 0.5]], dtype=np.float32))
    signed, emax = inst.a16_encode(x)
    assert emax.tolist() == [127]
    assert signed.tolist() == [[1048576, 524288]]


def test_exact_group_fold_matches_scalar_float32():
    rng = np.random.default_rng(7)
    x = inst.to_bf16((rng.standard_normal((3, 128)) * 4).astype(np.float32))
    codes = rng.integers(-8, 8, size=(5, 2, 64)).astype(np.int64)
    scales = (rng.random((5, 2)).astype(np.float32) * 0.01 + 1e-5)
    folded = inst.exact_fold(x, codes, scales)
    signed, emax = inst.a16_encode(x)
    for row in range(signed.shape[0]):
        grouped = signed[row].reshape(2, 64)
        for out_row in range(5):
            sums = [int(np.dot(grouped[g], codes[out_row, g])) for g in range(2)]
            accumulator = np.float32(0.0)
            for g in range(2):
                contribution = np.float32(sums[g])
                contribution = np.ldexp(contribution, int(emax[row]) - 147).astype(np.float32)
                contribution = np.float32(contribution * scales[out_row, g])
                accumulator = np.float32(accumulator + contribution)
            assert inst.bf16_bits(folded[row, out_row:out_row + 1])[0] == \
                inst.bf16_bits(np.array([accumulator], dtype=np.float32))[0]


def test_canonical_one_round_geglu_case():
    # Resident canonical_math.h::geglu_bf16 (stable sigmoid form). On this cancellation case it is
    # 0xB679; the ATen float-gelu one-round diagnostic form is 0xB67A (§9.19 correction).
    gate = np.array([-4.625], dtype=np.float32)
    up = np.array([1.5], dtype=np.float32)
    assert inst.bf16_bits(inst.geglu_bf16(gate, up))[0] == 0xB679


def test_score_dtype_counterexample():
    q = inst.to_bf16(np.full((1, 256), 100.1, dtype=np.float32))
    k = inst.to_bf16(np.full((256,), 100.1, dtype=np.float32))
    fp32 = np.float32(np.dot(q.astype(np.float32).ravel(), k.astype(np.float32).ravel()))
    bf16 = inst.to_bf16(np.array([fp32]))[0]
    assert bf16 != fp32
    assert abs(float(bf16) - float(fp32)) / abs(float(fp32)) > 1e-4


def test_rope_frequency_matches_native_form():
    sliding = inst.rope_inv_freq(False)
    global_freq = inst.rope_inv_freq(True)
    assert np.isclose(sliding[1], 10000.0 ** (-2.0 / 256.0), rtol=2e-7)
    assert np.isclose(global_freq[1], 1e6 ** (-1.0 / 256.0), rtol=2e-7)
