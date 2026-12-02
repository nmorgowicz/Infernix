"""Dtype/behavior audit for the HF eager-attention single-factor overrides.

The attention factor arms must change only one boundary at a time:
  * cos     : FP32 rotary angles, rotated q/k rounded back to BF16;
  * weights : same BF16 cos/sin, FP32 softmax weights for P*V, output rounded to BF16;
  * both    : both of the above.
This test checks the helper dtypes and the arithmetic against explicit references. It does not
modify a model or a native path.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gemma4_26b_hf_text_diagnosis as diag  # noqa: E402
import transformers.models.gemma4.modeling_gemma4 as hf  # noqa: E402


def test_fp32_rotary_and_rope_cast() -> None:
    torch.set_grad_enabled(False)
    inv_freq = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32)
    obj = types.SimpleNamespace(
        sliding_attention_inv_freq=inv_freq,
        sliding_attention_attention_scaling=1.0,
    )
    x = torch.zeros(1, 4, 6, dtype=torch.bfloat16)
    position_ids = torch.arange(4, dtype=torch.long).unsqueeze(0)
    cos, sin = diag.fp32_rotary_forward(obj, x, position_ids, "sliding_attention")
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    freqs = (inv_freq[None, :, None] * position_ids[:, None, :].float()).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)
    assert torch.equal(cos, emb.cos()) and torch.equal(sin, emb.sin())
    q = torch.randn(1, 4, 2, 6, dtype=torch.bfloat16)
    rotated = diag.apply_rope_bf16_output(q, cos, sin, unsqueeze_dim=2)
    assert rotated.dtype == torch.bfloat16
    manual = ((q * cos.unsqueeze(2)) + (hf.rotate_half(q) * sin.unsqueeze(2))).to(torch.bfloat16)
    assert torch.equal(rotated, manual)


def test_weights_override_dtypes_and_arithmetic() -> None:
    torch.set_grad_enabled(False)
    torch.manual_seed(3)
    module = types.SimpleNamespace(head_dim=4, num_key_value_groups=1, training=False)
    q = torch.randn(1, 2, 3, 4, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 3, 4, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 3, 4, dtype=torch.bfloat16)
    baseline_out, baseline_weights = hf.eager_attention_forward(
        module, q, k, v, None, dropout=0.0, scaling=4 ** -0.5)
    out, weights = diag.eager_attention_fp32_weights(
        module, q, k, v, None, dropout=0.0, scaling=4 ** -0.5)
    assert baseline_weights.dtype == q.dtype
    assert weights.dtype == torch.float32
    assert out.dtype == q.dtype and baseline_out.dtype == q.dtype
    scores = torch.matmul(q, k.transpose(2, 3)) * (4 ** -0.5)
    reference = torch.matmul(torch.softmax(scores, dim=-1, dtype=torch.float32), v.float()).to(q.dtype)
    reference = reference.transpose(1, 2).contiguous()
    assert torch.equal(out, reference)
    # The weights-only arm is a real boundary: the BF16-cast baseline differs here.
    assert not torch.equal(out, baseline_out)


def test_install_boundary_patches_only_the_selected_global() -> None:
    original_rope = hf.apply_rotary_pos_emb
    original_eager = hf.eager_attention_forward
    try:
        diag.install_attention_boundary("cos")
        assert hf.apply_rotary_pos_emb is diag.apply_rope_bf16_output
        assert hf.eager_attention_forward is original_eager
        diag.install_attention_boundary("weights")
        # install() is one mode per process in the real arms; here just assert the weights patch.
        assert hf.eager_attention_forward is diag.eager_attention_fp32_weights
    finally:
        hf.apply_rotary_pos_emb = original_rope
        hf.eager_attention_forward = original_eager
    diag.install_attention_boundary("baseline")
    assert hf.apply_rotary_pos_emb is original_rope
    assert hf.eager_attention_forward is original_eager


def main() -> int:
    test_fp32_rotary_and_rope_cast()
    test_weights_override_dtypes_and_arithmetic()
    test_install_boundary_patches_only_the_selected_global()
    print("gemma4 attention-boundary dtype/behavior test passed")
    return 0


def test_attention_boundary_behavior() -> None:
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
