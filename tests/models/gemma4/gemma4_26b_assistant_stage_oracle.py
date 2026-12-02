"""Independent stage oracle for the Gemma 4 26B-A4B MTP assistant.

Consumes the evidence written by ``test_gemma4_26b_mtp_stage`` (native target gather, final-normed
carry, target layers 28/29 BF16 K/V history, and the native assistant step) and runs the pinned
Hugging Face ``Gemma4AssistantForCausalLM`` on exactly those inputs:

* ``inputs_embeds = cat([embed_native, carry_native], -1)`` (the checkpoint's pre_projection stem);
* ``shared_kv_states`` rebuilt from the native post-RoPE K / stored V planes;
* ``position_ids = [[last fed index]]`` (the constant query position the assistant contract fixes).

The executable gate is source-backed, not a loose carry threshold:

1. the native gather is bit-equal to the checkpoint's raw BF16 row times the BF16 normalizer (the
   ``Gemma4TextScaledWordEmbedding`` product); the converter's normalizer must equal BF16(sqrt(H));
2. the native draft token equals the HF full-vocabulary argmax, and the HF/native top-1 margins and
   top-k sets are recorded;
3. carry and logits BF16 ULP distributions are recorded diagnostics. Their only difference can be
   summation order across identical BF16 weights/inputs, so a carry mismatch alone is not evidence;
   a token mismatch is the hard failure and is preserved.

It does not run the target model: the target state is the native one, so a mismatch is the assistant
stage's.

    python tests/models/gemma4/gemma4_26b_assistant_stage_oracle.py \
        --stage DIR --assistant D:/AI/CONVERSION/google__gemma-4-26B-A4B-it-assistant \
        --target D:/AI/CONVERSION/ReadyArt__Dark-Craving-26B-A4B-v3.0 [--device auto|cpu|cuda]

Exits 0 only when the normalizer/gather check and the full-vocabulary argmax match.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.gemma4_assistant.modeling_gemma4_assistant import (
    Gemma4AssistantForCausalLM,
)


def prope_perm(head_dim: int, partial_rotary_factor: float) -> torch.Tensor:
    """The converter's source-order -> native prope row order (paired prefix then kept dims)."""
    pairs = int(partial_rotary_factor * head_dim // 2)
    half = head_dim // 2
    rotated = list(range(pairs)) + list(range(half, half + pairs))
    kept = [i for i in range(head_dim) if i not in set(rotated)]
    return torch.tensor(rotated + kept, dtype=torch.int64)


def bf16_ulp_difference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-element distance in the BF16 spacing of `a` (7 explicit mantissa bits)."""
    left, right = a.float(), b.float()
    magnitude = left.abs().clamp_min(torch.finfo(torch.float32).tiny)
    spacing = torch.pow(2.0, torch.floor(torch.log2(magnitude)) - 7.0)
    return (left - right).abs() / spacing


def read_meta(stage: Path) -> dict[str, str]:
    meta: dict[str, str] = {}
    for line in (stage / "stage.txt").read_text(encoding="utf-8").splitlines():
        key, value = line.split(maxsplit=1)
        meta[key] = value
    return meta


def read_bf16(path: Path) -> torch.Tensor:
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.bfloat16)


def read_native_tensor(path: Path, dim: int, kv_heads: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    raw = read_bf16(path)
    pages = (length + 63) // 64
    plane = dim * 64 * kv_heads * pages
    if raw.numel() != 2 * plane:
        raise SystemExit(f"{path}: expected {2 * plane} bf16 values, got {raw.numel()}")
    # The qkv_prep kernel writes physical order [kv_head, page, slot_in_page, D], even though the
    # Tensor view is [D, 64, Hkv, pages]; use the kernel's linear order, not the view's.
    k = raw[:plane].reshape(kv_heads, pages, 64, dim).reshape(kv_heads, pages * 64, dim)[:, :length, :]
    v = raw[plane:].reshape(kv_heads, pages, 64, dim).reshape(kv_heads, pages * 64, dim)[:, :length, :]
    return k.unsqueeze(0).contiguous(), v.unsqueeze(0).contiguous()


def target_embedding_row(target: Path, token: int, hidden: int) -> torch.Tensor:
    key = "model.language_model.embed_tokens.weight"
    index = target / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        shard = target / weight_map[key]
    else:
        shard = target / "model.safetensors"
    with safe_open(shard, framework="pt", device="cpu") as handle:
        row = handle.get_slice(key)[token : token + 1]
    return row.to(torch.bfloat16).reshape(hidden)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--assistant", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    stage = args.stage
    meta = read_meta(stage)
    tokens = int(meta["tokens"])
    position = int(meta["position"])
    hidden = int(meta["hidden"])
    embedding_shared = meta["embedding_shared"] == "1"
    normalizer = float(meta["embed_normalizer"])
    sliding_layer = int(meta["sliding_layer"])
    sliding_dim = int(meta["sliding_dim"])
    sliding_kv = int(meta["sliding_kv"])
    global_layer = int(meta["global_layer"])
    global_dim = int(meta["global_dim"])
    global_kv = int(meta["global_kv"])

    prompt = torch.frombuffer(bytearray((stage / "prompt.i32").read_bytes()), dtype=torch.int32)
    embed = read_bf16(stage / "embed.bin").reshape(hidden)
    carry = read_bf16(stage / "carry.bin").reshape(hidden)
    native_draft = int(torch.frombuffer(bytearray((stage / "draft_token.i32").read_bytes()), dtype=torch.int32)[0])
    native_carry = read_bf16(stage / "draft_carry.bin")

    k_sliding, v_sliding = read_native_tensor(stage / "kv-sliding.bin", sliding_dim, sliding_kv, tokens)
    k_global, v_global = read_native_tensor(stage / "kv-global.bin", global_dim, global_kv, tokens)
    # The artifact's global K/V live in the converter's prope-permuted coordinate order; the pinned
    # HF checkpoint is in source order. Undo the per-head permutation (the rotation was applied in
    # the permuted order, so the inverse is the source tensor after RoPE).
    inverse = torch.argsort(prope_perm(global_dim, float(meta["partial_rotary_factor"])))
    k_global = k_global[:, :, :, inverse].contiguous()
    v_global = v_global[:, :, :, inverse].contiguous()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16

    row = target_embedding_row(args.target, int(prompt[-1]), hidden)
    expected_normalizer = torch.tensor(math.sqrt(hidden), dtype=torch.float32).to(dtype).item()
    # Both artifact policies gather the same value: a shared unscaled table is multiplied by the
    # normalizer, while a separate embedding is the converter's already-scaled BF16 table.
    expected = row * torch.tensor(normalizer, dtype=dtype)
    normalizer_values = int((embed != expected).sum().item())
    normalizer_max = float((embed.float() - expected.float()).abs().max().item())
    normalizer_ok = normalizer_values == 0 and normalizer == expected_normalizer
    native_logits = read_bf16(stage / "draft_logits.bin")
    if native_logits.numel() != int(meta["vocab"]):
        raise SystemExit(f"draft_logits.bin has {native_logits.numel()} values, expected {meta['vocab']}")

    model = Gemma4AssistantForCausalLM.from_pretrained(
        args.assistant,
        torch_dtype=dtype,
        attn_implementation="eager",
    ).to(device).eval()

    inputs = torch.cat([embed.reshape(1, 1, hidden), carry.reshape(1, 1, hidden)], dim=-1).to(device)
    shared = {
        "sliding_attention": (k_sliding.to(device), v_sliding.to(device)),
        "full_attention": (k_global.to(device), v_global.to(device)),
    }
    position_ids = torch.tensor([[position]], dtype=torch.long, device=device)
    attention_mask = torch.ones((1, tokens), dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(
            inputs_embeds=inputs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            shared_kv_states=shared,
            use_cache=False,
        )

    hf_logits = out.logits[0, 0].to(torch.bfloat16).cpu()
    hf_draft = int(hf_logits.float().argmax().item())
    native_argmax = int(native_logits.float().argmax().item())
    hf_carry = out.last_hidden_state[0, 0].to(torch.bfloat16).cpu()

    carry_difference = (native_carry.float() - hf_carry.float()).abs()
    carry_ulp = bf16_ulp_difference(native_carry, hf_carry)
    carry_mismatches = int((native_carry != hf_carry).sum().item())
    carry_max_abs = float(carry_difference.max().item())
    carry_mean_abs = float(carry_difference.mean().item())
    carry_max_ulp = float(carry_ulp.max().item())
    carry_cosine = float(
        torch.nn.functional.cosine_similarity(
            native_carry.float().reshape(1, -1), hf_carry.float().reshape(1, -1)
        ).item()
    )

    logits_ulp = bf16_ulp_difference(native_logits, hf_logits)
    logits_mismatches = int((native_logits != hf_logits).sum().item())
    logits_max_abs = float((native_logits.float() - hf_logits.float()).abs().max().item())
    logits_max_ulp = float(logits_ulp.max().item())

    def margin(values: torch.Tensor) -> tuple[int, int, float]:
        top = torch.topk(values.float(), 2)
        return int(top.indices[0]), int(top.indices[1]), float(top.values[0] - top.values[1])

    native_top1, native_top2, native_margin = margin(native_logits)
    hf_top1, hf_top2, hf_margin = margin(hf_logits)

    print(f"stage: {tokens} tokens, absolute query position {position}")
    print(f"native kv sources: sliding layer {sliding_layer}, global layer {global_layer}")
    print(
        f"embedding boundary: shared={embedding_shared} normalizer={normalizer:.6f} "
        f"(sqrt={expected_normalizer:.6f}); row mismatches {normalizer_values}, max {normalizer_max:.6f}"
    )
    print(
        f"tokens: native file {native_draft}, native argmax {native_argmax}, HF argmax {hf_draft}; "
        f"margin native {native_margin:.6f}, HF {hf_margin:.6f}"
    )
    print(
        f"carry diagnostics: mismatched BF16 {carry_mismatches}/{native_carry.numel()}, max abs "
        f"{carry_max_abs:.6f}, mean abs {carry_mean_abs:.6f}, max ULP {carry_max_ulp:.3f}, "
        f"cosine {carry_cosine:.9f}"
    )
    print(
        f"logits diagnostics: mismatched BF16 {logits_mismatches}/{native_logits.numel()}, max abs "
        f"{logits_max_abs:.6f}, max ULP {logits_max_ulp:.3f}; native top-2 {native_top1}/{native_top2}, "
        f"HF top-2 {hf_top1}/{hf_top2}"
    )
    print(
        f"HF top-5: "
        + ", ".join(
            f"{int(token)} {float(hf_logits[token]):.6f}" for token in torch.topk(hf_logits.float(), 5).indices.tolist()
        )
    )

    receipt = {
        "tokens": tokens,
        "position": position,
        "sliding_layer": sliding_layer,
        "global_layer": global_layer,
        "embedding_shared": embedding_shared,
        "embed_normalizer": normalizer,
        "sqrt_hidden": expected_normalizer,
        "embedding_row_mismatches": normalizer_values,
        "embedding_row_max_abs": normalizer_max,
        "native_file_token": native_draft,
        "native_argmax": native_argmax,
        "hf_draft_token": hf_draft,
        "native_top1": native_top1,
        "native_top2": native_top2,
        "native_margin": native_margin,
        "hf_top1": hf_top1,
        "hf_top2": hf_top2,
        "hf_margin": hf_margin,
        "carry_mismatches": carry_mismatches,
        "carry_elements": int(native_carry.numel()),
        "carry_max_abs": carry_max_abs,
        "carry_mean_abs": carry_mean_abs,
        "carry_max_ulp": carry_max_ulp,
        "carry_cosine": carry_cosine,
        "logits_mismatches": logits_mismatches,
        "logits_max_abs": logits_max_abs,
        "logits_max_ulp": logits_max_ulp,
        "device": device,
    }
    (stage / "oracle.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    # Source-backed gates: the exact BF16 gather/normalizer product and the full-vocabulary token.
    # The native step's own argmax must agree with the logits it wrote; the HF output is the
    # independent implementation. Carry/logit ULP are diagnostics, never a loose pass threshold.
    token_ok = native_draft == native_argmax == hf_draft
    ok = normalizer_ok and token_ok
    print(
        f"{'PASS' if ok else 'FAIL'} stage oracle: embedding/normalizer {'ok' if normalizer_ok else 'FAIL'}, "
        f"full-vocabulary argmax {'ok' if token_ok else 'FAIL'} (native {native_draft}/{native_argmax}, "
        f"HF {hf_draft}); carry/logit ULP recorded, not gated"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
