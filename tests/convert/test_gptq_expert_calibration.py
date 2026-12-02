"""Bounded q4_g64 expert-calibration proof core (tools/gptq/expert_quant.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tools.gptq import expert_quant as eq


def _weight(rows: int, cols: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, cols, generator=generator) * 0.05).to(torch.bfloat16).float()


def _check_roundtrip(rows: int, k: int, result: eq.QuantizedMatrix) -> None:
    payload, padded_codes, padded_scales = eq.pack_matrix(
        rows, k, result.codes, result.scales
    )
    oracle_codes, oracle_scales, oracle_weights = eq.independent_row_split_oracle(
        payload, rows, k
    )
    assert torch.equal(oracle_codes, result.codes)
    assert torch.equal(oracle_scales, result.scales)
    assert torch.equal(
        oracle_weights, result.dequantize()
    )
    assert padded_codes.shape[1] == padded_scales.shape[1]
    assert bool((padded_codes[:, result.codes.shape[1] :] == 0).all())
    assert bool((padded_scales[:, result.scales.shape[1] :] == 0).all())


def test_rtn_import_exact_and_padding_group():
    rows, k = 8, 192
    weight = _weight(rows, k)
    result = eq.quantize_rtn_abs(weight)
    assert result.codes.dtype == torch.int8
    assert result.scales.dtype == torch.float16
    assert int(result.codes.min()) >= -8 and int(result.codes.max()) <= 7
    _check_roundtrip(rows, k, result)
    payload, _, _ = eq.pack_matrix(rows, k, result.codes, result.scales)
    assert len(payload) == eq._geometry(rows, k)[-1]


def test_down_k704_pads_one_zero_group():
    rows, k = 4, 704
    result = eq.quantize_rtn_abs(_weight(rows, k, seed=1))
    assert result.codes.shape[1] == 11
    payload, padded_codes, padded_scales = eq.pack_matrix(
        rows, k, result.codes, result.scales
    )
    assert padded_codes.shape[1] == 12
    assert bool((padded_codes[:, 11] == 0).all())
    assert bool((padded_scales[:, 11] == 0).all())
    oracle_codes, oracle_scales, _ = eq.independent_row_split_oracle(payload, rows, k)
    assert torch.equal(oracle_codes, result.codes)
    assert torch.equal(oracle_scales, result.scales)


def test_oracle_preserves_signed_codes_and_scales():
    rows, k = 2, 64
    codes = torch.tensor(
        [[[-8, -7, -1, 0, 1, 7] + [0] * 58], [[7, -8, 3, -3, 0, 1] + [0] * 58]],
        dtype=torch.int8,
    )
    scales = torch.tensor([[0.5], [2.0]], dtype=torch.float16)
    payload, _, _ = eq.pack_matrix(rows, k, codes, scales)
    oracle_codes, oracle_scales, oracle_weights = eq.independent_row_split_oracle(
        payload, rows, k
    )
    assert torch.equal(oracle_codes, codes)
    assert torch.equal(oracle_scales, scales)
    expected = (codes.to(torch.float32) * scales.to(torch.float32)[:, :, None]).reshape(rows, k)
    assert torch.equal(oracle_weights, expected)


def test_oracle_refuses_nonzero_padding_and_wrong_length():
    rows, k = 4, 192
    result = eq.quantize_rtn_abs(_weight(rows, k, seed=2))
    payload, padded_codes, padded_scales = eq.pack_matrix(
        rows, k, result.codes, result.scales
    )
    broken = bytearray(payload)
    # The padding group's scale is the last fp16 word of row 0's scale row.
    groups = eq._geometry(rows, k)[1]
    scale_offset = eq._geometry(rows, k)[4]
    padding_word = scale_offset + (groups - 1) * 2
    broken[padding_word : padding_word + 2] = (1).to_bytes(2, "little")
    with pytest.raises(ValueError, match="padding"):
        eq.independent_row_split_oracle(bytes(broken), rows, k)
    with pytest.raises(ValueError, match="bytes"):
        eq.independent_row_split_oracle(payload[:-1], rows, k)


def test_pack_never_quantizes(monkeypatch):
    rows, k = 4, 192
    result = eq.quantize_rtn_abs(_weight(rows, k, seed=3))
    import tools.convert.quantization.groupwise as groupwise

    def refuse(*_args, **_kwargs):
        raise AssertionError("pack must not quantize")

    monkeypatch.setattr(groupwise, "quantize_matrix", refuse)
    monkeypatch.setattr(groupwise, "quantize_matrix_mse", refuse)
    payload, _, _ = eq.pack_matrix(rows, k, result.codes, result.scales)
    assert payload


def test_weighted_and_gptq_are_exact_and_differ_from_rtn():
    pytest.importorskip("compressed_tensors")
    pytest.importorskip("llmcompressor")
    rows, k = 8, 192
    weight = _weight(rows, k, seed=4)
    importance = torch.rand(k, generator=torch.Generator().manual_seed(9)) + 0.01
    rtn = eq.quantize_rtn_abs(weight)
    weighted = eq.weighted_rtn(weight, importance)
    hessian = eq.hessian_from_inputs(
        torch.randn(512, k, generator=torch.Generator().manual_seed(10)) * 0.5
    )
    gptq = eq.gptq(weight, weighted.scales, hessian)
    for result in (weighted, gptq):
        _check_roundtrip(rows, k, result)
    assert weighted.method == "rtn_weighted"
    assert gptq.method == "gptq"
    assert not torch.equal(rtn.codes, weighted.codes)
    assert not torch.equal(weighted.codes, gptq.codes)


def test_sparse_fallback_is_the_weighted_result():
    pytest.importorskip("compressed_tensors")
    rows, k = 4, 192
    weight = _weight(rows, k, seed=5)
    weighted = eq.weighted_rtn(weight, torch.ones(k))
    fallback = eq.fallback_to_weighted(weighted, "sparse_n_lt_2K", n=7)
    assert fallback.method == "gptq"
    assert fallback.fallback == "sparse_n_lt_2K"
    assert fallback.loss is None
    assert torch.equal(fallback.codes, weighted.codes)
    assert torch.equal(fallback.scales, weighted.scales)


def test_projection_error_zero_for_identical_weights():
    rows, k = 4, 64
    weight = _weight(rows, k, seed=6)
    x = torch.randn(32, k, generator=torch.Generator().manual_seed(7))
    error = eq.projection_errors(weight, weight.clone(), x)
    assert error["relative_frobenius"] == 0.0
    assert error["mse"] == 0.0


def test_hessian_matches_accumulate_normalisation():
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(8))
    h = eq.hessian_from_inputs(x)
    expected = (2.0 / x.shape[0]) * (x.t() @ x)
    assert torch.allclose(h, expected, rtol=0, atol=0)
    assert eq.hessian_cholesky_ok(h)
    broken = h.clone()
    broken[0, 0] = -1e6
    assert not eq.hessian_cholesky_ok(broken)


def test_paired_windows_helper_skips_empty_and_reports_both_intervals():
    from tools.gptq.expert_calibration import _paired_windows

    a = {"0": {"sse": 1.0, "energy": 100.0}, "1": {"sse": 2.0, "energy": 100.0}}
    b = {"0": {"sse": 2.0, "energy": 100.0}, "1": {"sse": 3.0, "energy": 100.0}}
    result = _paired_windows(a, b)
    assert result is not None
    assert result["windows"] == 2
    assert result["primary"]["mean"] < 0
    assert result["sensitivity"]["mean"] < 0
    assert result["resolved"] is True
    assert _paired_windows({}, b) is None
    assert _paired_windows({"0": {"sse": 0.0, "energy": 0.0}}, {"0": {"sse": 0.0, "energy": 0.0}}) is None


def test_text_tree_26b_workaround_copies_only_text_language_model(tmp_path):
    from safetensors.torch import save_file

    model = tmp_path / "model"
    model.mkdir()
    config = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 4,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "global_head_dim": 512,
            "num_global_key_value_heads": 2,
            "hidden_size": 8,
            "vocab_size": 16,
            "enable_moe_block": True,
            "num_experts": 2,
            "moe_intermediate_size": 4,
            "top_k_experts": 1,
            "tie_word_embeddings": True,
            "layer_types_extra": "ignored",
        },
    }
    (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (model / "tokenizer.json").write_text("{}", encoding="utf-8")
    shard = model / "shard.safetensors"
    save_file(
        {
            "model.language_model.embed_tokens.weight": torch.zeros(16, 8),
            "model.language_model.layers.0.mlp.down_proj.weight": torch.zeros(8, 8),
            "model.language_model.layers.2.mlp.down_proj.weight": torch.zeros(8, 8),
            "model.vision_tower.encoder.weight": torch.zeros(4, 4),
        },
        str(shard),
    )
    (model / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.embed_tokens.weight": shard.name,
                    "model.language_model.layers.0.mlp.down_proj.weight": shard.name,
                    "model.language_model.layers.2.mlp.down_proj.weight": shard.name,
                    "model.vision_tower.encoder.weight": shard.name,
                }
            }
        ),
        encoding="utf-8",
    )
    from tools.gptq.expert_calibration import build_text_tree_26b

    out = tmp_path / "tree"
    receipt = build_text_tree_26b(model, out, layers=2)
    assert receipt["layers"] == 2
    tree_config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert tree_config["num_hidden_layers"] == 2
    assert tree_config["layer_types"] == ["sliding_attention", "full_attention"]
    assert tree_config["architectures"] == ["Gemma4ForCausalLM"]
    from safetensors import safe_open

    keys: set[str] = set()
    for path in out.glob("*.safetensors"):
        with safe_open(str(path), "pt") as handle:
            keys.update(handle.keys())
    assert "model.embed_tokens.weight" in keys
    assert "model.layers.0.mlp.down_proj.weight" in keys
    assert "model.layers.2.mlp.down_proj.weight" not in keys
    assert all("vision" not in key for key in keys)
