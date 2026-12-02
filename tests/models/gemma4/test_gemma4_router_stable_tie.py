"""Deterministic HF stable-tie router behavior test (diagnostic only).

The 26B HF arm's preregistered stable-tie intervention keeps the actual `Gemma4TextRouter.forward`
math (norm, scaling, projection, FP32 softmax, renormalization, per-expert scale) and replaces only
the top-k selection with a stable descending sort, so exact top-k ties resolve to the lower expert
id. This test checks the three behaviors frozen before the 30-layer factor:

* an exact 8th/9th tie selects the lower expert id;
* a non-tied vector is bit-identical to the unmodified HF forward (ids, weights, probabilities);
* the tie case changes only which equal-probability expert is selected, not the weight multiset.

It is a policy test, not a model-forward or quality test, and it does not modify native code.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gemma4_26b_hf_text_diagnosis import (  # noqa: E402
    install_stable_tie_router,
    stable_lower_id_topk,
)


def _router(top_k: int = 8, experts: int = 16) -> Gemma4TextRouter:
    config = Gemma4TextConfig(
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=1,
        num_kv_shared_layers=0,
        layer_types=["full_attention"],
        hidden_activation="gelu_pytorch_tanh",
        num_experts=experts,
        top_k_experts=top_k,
        enable_moe_block=True,
    )
    return Gemma4TextRouter(config).eval()


def test_tied_eighth_ninth_selects_lower_id() -> None:
    probabilities = torch.zeros(1, 16)
    probabilities[0, :7] = torch.linspace(0.9, 0.3, 7)
    probabilities[0, 7] = 0.2
    probabilities[0, 8] = 0.2
    values, indices = stable_lower_id_topk(probabilities, 8, dim=-1)
    selected = indices[0].tolist()
    assert selected == list(range(8)), selected
    assert values[0, 7] == probabilities[0, 7]
    assert 8 not in selected


def test_non_tied_is_bit_identical_to_topk() -> None:
    torch.manual_seed(7)
    probabilities = torch.softmax(torch.randn(3, 64), dim=-1)
    values, indices = stable_lower_id_topk(probabilities, 8, dim=-1)
    top_values, top_indices = torch.topk(probabilities, k=8, dim=-1)
    assert torch.equal(indices, top_indices)
    assert torch.equal(values, top_values)


def test_actual_router_non_tied_override_is_identical() -> None:
    torch.set_grad_enabled(False)
    router = _router()
    torch.manual_seed(11)
    router.proj.weight.normal_()
    hidden = torch.ones(1, 4, dtype=torch.bfloat16)
    original = router(hidden)
    install_stable_tie_router(types.SimpleNamespace(router=router))
    stable = router(hidden)
    assert torch.equal(original[0], stable[0])  # probabilities
    assert torch.equal(original[2], stable[2])  # ids
    assert torch.equal(original[1], stable[1])  # weights


def test_actual_router_tie_selects_lower_id_and_keeps_weights() -> None:
    torch.set_grad_enabled(False)
    router = _router()
    with torch.no_grad():
        router.proj.weight.zero_()
    hidden = torch.ones(1, 4, dtype=torch.bfloat16)
    original = router(hidden)
    install_stable_tie_router(types.SimpleNamespace(router=router))
    stable = router(hidden)
    assert stable[2][0].tolist() == list(range(8))
    assert torch.equal(original[0], stable[0])
    # Same multiset of selected probabilities/weights, only the tied ids differ.
    assert torch.equal(torch.sort(original[1]).values, torch.sort(stable[1]).values)


def main() -> int:
    test_tied_eighth_ninth_selects_lower_id()
    test_non_tied_is_bit_identical_to_topk()
    test_actual_router_non_tied_override_is_identical()
    test_actual_router_tie_selects_lower_id_and_keeps_weights()
    print("gemma4 HF stable-tie router behavior test passed")
    return 0


def test_stable_tie_behavior() -> None:
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
