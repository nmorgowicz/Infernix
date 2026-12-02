"""Deterministic single-vs-double BF16 GeGLU boundary test.

The pinned HF `Gemma4TextMLP`/`Gemma4TextExperts` compute `act_fn(gate) * up` with two BF16
roundings: the activation tensor is BF16, then the product is rounded to BF16.  The native
`canonical_math.h::geglu_bf16` computes `gelu_tanh_c(gate_f32) * up_f32` in FP32 and rounds the
product once.  This test finds a deterministic half-ULP/cancellation case where the two contracts
differ by one BF16 ulp, exercises the actual HF MLP module, and records both results.  It is a
contract test, not a quality or model-forward test.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP


def canonical_bits(x: torch.Tensor) -> np.ndarray:
    a = x.detach().to(torch.float32).cpu().numpy()
    u = a.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def canonical_bf16(x: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(canonical_bits(x)).view(torch.bfloat16)


def one_round(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return canonical_bf16(torch.nn.functional.gelu(gate.float(), approximate="tanh") * up.float())


def two_round(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (torch.nn.functional.gelu(gate, approximate="tanh") * up).to(torch.bfloat16)


def main() -> int:
    torch.set_grad_enabled(False)
    config = Gemma4TextConfig(
        hidden_size=2,
        intermediate_size=1,
        num_hidden_layers=1,
        num_kv_shared_layers=0,
        layer_types=["full_attention"],
        hidden_activation="gelu_pytorch_tanh",
    )
    mlp = Gemma4TextMLP(config, 0).to(torch.bfloat16).eval()
    # gate_proj selects the first input, up_proj the second, down_proj passes the product.
    mlp.gate_proj.weight.copy_(torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16))
    mlp.up_proj.weight.copy_(torch.tensor([[0.0, 1.0]], dtype=torch.bfloat16))
    mlp.down_proj.weight.fill_(1.0)

    gates = torch.linspace(-8.0, 8.0, 40001, dtype=torch.float32).to(torch.bfloat16)
    ups = torch.tensor([1.0, 0.5, 2.0, -1.0, 1.5], dtype=torch.bfloat16)
    found = None
    for gate in gates:
        for up in ups:
            single = one_round(gate.reshape(1, 1), up.reshape(1, 1))[0, 0]
            double = two_round(gate.reshape(1, 1), up.reshape(1, 1))[0, 0]
            if single.view(torch.int16).item() == double.view(torch.int16).item():
                continue
            module_out = mlp(torch.tensor([[gate.item(), up.item()]],
                                           dtype=torch.bfloat16))[0, 0]
            if module_out.view(torch.int16).item() == double.view(torch.int16).item():
                found = (gate, up, single, double, module_out)
                break
        if found is not None:
            break

    if found is None:
        raise SystemExit("no deterministic single-vs-double BF16 GeGLU case found")
    gate, up, single, double, module_out = found
    single_bits = single.view(torch.int16).item() & 0xFFFF
    double_bits = double.view(torch.int16).item() & 0xFFFF
    ulp = abs(single_bits - double_bits)
    print(
        "gate={!r} up={!r} one_round={!r} (0x{:04x}) two_round_HF={!r} (0x{:04x}) "
        "module_out={!r} bf16_ulp_delta={}".format(
            gate.item(), up.item(), single.item(), single_bits, double.item(), double_bits,
            module_out.item(), ulp
        )
    )
    assert single.item() != double.item(), "the two contracts did not differ"
    assert module_out.view(torch.int16).item() == double.view(torch.int16).item(), \
        "the actual HF MLP did not use the two-round activation boundary"
    assert ulp == 1, f"expected a one-BF16-ulp difference, got {ulp}"
    print("gemma4 GeGLU single-vs-double BF16 boundary test passed")
    return 0


def test_geglu_single_vs_double_bf16() -> None:
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
