"""Bounded Dark Craving 26B-A4B q4_g64 GPTQ expert calibration (proof tool).

This is the implementation of the preregistered packet
``llama-local-tooling/docs/plans/20261202-dc-26b-gptq-expert-calibration.md``. It is additive and
opt-in: it does not change the 31B recipe, ``run_gptq.py`` defaults, the converter, or any engine
route.

Stages:

    build-tree  - 26B text-only 12-layer tree (local workaround for the converter's 31B-only
                  ``normalize_config``; the 26B text config already carries the 5.14 keys)
    capture     - load the BF16 tree, run the pinned corpora through layer 6, record the real
                  expert input and the expert's actual GeGLU output (the correct down input)
    quantize    - matched rtn_abs / rtn_weighted / gptq controls, import proof, held-out errors
    all         - build-tree + capture + quantize, with receipts

The GPU path is bounded by the caller's wrapper; this script records its own wall time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.gptq import expert_quant as eq  # noqa: E402

PREFIX = "model.language_model."
TEXT_PREFIX = "model."
SIDE_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")
SELECTED_EXPERTS = (86, 30, 113)
LAYER = 6
CALIB_WINDOWS = 320
TOTAL_WINDOWS = 400
CONTEXT = 512


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_text_tree_26b(model: Path, out: Path, layers: int = 12) -> dict:
    """Write a text-only 12-layer ``Gemma4ForCausalLM`` tree from the 26B-A4B checkpoint.

    The converter's ``normalize_config`` refuses 26B-A4B (it is the 31B dense route). The 26B
    checkpoint's ``text_config`` already carries ``global_head_dim`` and
    ``num_global_key_value_heads`` and has no ``per_layer_config``, so the bounded workaround is to
    use it as the top-level text config and truncate only the layer list. No converter default is
    changed.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    if out.exists():
        raise FileExistsError(f"{out} exists; use a fresh directory")
    raw = json.loads((model / "config.json").read_text(encoding="utf-8"))
    text = dict(raw["text_config"])
    text.pop("per_layer_config", None)
    total = int(text["num_hidden_layers"])
    if not 1 <= layers <= total:
        raise ValueError(f"layers must be in 1..{total}")
    if text["layer_types"][layers - 1] != "full_attention":
        raise ValueError(f"layers {layers} must end on a global layer")
    text["num_hidden_layers"] = layers
    text["layer_types"] = list(text["layer_types"][:layers])
    text["architectures"] = ["Gemma4ForCausalLM"]
    text["tie_word_embeddings"] = True
    for key in ("global_head_dim", "num_global_key_value_heads"):
        if key not in text:
            raise ValueError(f"26B text config is missing {key}; the 5.14 rewrite is needed")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(text, indent=2), encoding="utf-8")
    for name in SIDE_FILES:
        source = model / name
        if source.exists():
            shutil.copy(source, out / name)

    index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for key, shard in index.items():
        if not key.startswith(PREFIX):
            continue
        rest = key[len(PREFIX) :]
        if rest.startswith("layers.") and int(rest.split(".")[1]) >= layers:
            continue
        by_shard.setdefault(shard, []).append(key)
    weight_map: dict[str, str] = {}
    bucket: dict[str, torch.Tensor] = {}
    size = 0
    shards = 0
    shard_bytes = 4 * 2**30

    def flush() -> None:
        nonlocal bucket, size, shards
        if not bucket:
            return
        name = f"model-{shards:05d}.safetensors"
        save_file(bucket, str(out / name), metadata={"format": "pt"})
        weight_map.update({key: name for key in bucket})
        shards += 1
        bucket, size = {}, 0

    copied_keys: list[str] = []
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(model / shard), "pt") as handle:
            for key in keys:
                tensor = handle.get_tensor(key)
                name = TEXT_PREFIX + key[len(PREFIX) :]
                bucket[name] = tensor
                copied_keys.append(name)
                size += tensor.numel() * tensor.element_size()
                if size > shard_bytes:
                    flush()
    flush()
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1), encoding="utf-8"
    )
    text_bytes = sum(
        (out / name).stat().st_size for name in set(weight_map.values())
    )
    receipt = {
        "model": str(model),
        "config_sha256": sha256_file(model / "config.json"),
        "index_sha256": sha256_file(model / "model.safetensors.index.json"),
        "tree": str(out),
        "layers": layers,
        "tensors": len(copied_keys),
        "tensor_data_bytes": text_bytes,
        "weight_map_sha256": sha256_file(out / "model.safetensors.index.json"),
        "normalize_config_refusal": "tools.convert.gemma4_q4.normalize_config: Gemma 4 conversion requires 31B dense BF16; 26B-A4B MoE is unsupported",
    }
    _write_json(out / "build-receipt.json", receipt)
    return receipt


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------


def _capture_experts_forward(experts, selected, window, records):
    """The pinned HF ``Gemma4TextExperts.forward`` loop plus detached recordings.

    It is a line-for-line copy of transformers 5.14.1's loop (same ``one_hot``/``where`` order,
    same ``F.linear``, same GeGLU, same ``index_add_``) so the model output stays bit-identical.
    """

    def forward(hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=experts.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == experts.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = torch.nn.functional.linear(
                current_state, experts.gate_up_proj[expert_idx]
            ).chunk(2, dim=-1)
            current_hidden_states = experts.act_fn(gate) * up
            index = int(expert_idx)
            if index in selected:
                records[index]["input"].append(current_state.detach().to("cpu", torch.bfloat16))
                records[index]["down"].append(
                    current_hidden_states.detach().to("cpu", torch.bfloat16)
                )
                records[index]["window"].append(
                    torch.full((token_idx.numel(),), window, dtype=torch.int32)
                )
                records[index]["token"].append(token_idx.detach().to("cpu", torch.int32))
            current_hidden_states = torch.nn.functional.linear(
                current_hidden_states, experts.down_proj[expert_idx]
            )
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        return final_hidden_states

    return forward


def capture(
    tree: Path,
    calib: dict[str, Path],
    out: Path,
    *,
    layer: int = LAYER,
    experts: tuple[int, ...] = SELECTED_EXPERTS,
    device: str = "cuda",
    windows: int = TOTAL_WINDOWS,
) -> dict:
    from transformers import AutoModelForCausalLM

    started = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261202)
    model = AutoModelForCausalLM.from_pretrained(
        str(tree),
        torch_dtype=torch.bfloat16,
        device_map={"": device},
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        local_files_only=True,
    )
    model.eval()
    original_experts_implementation = getattr(
        model.config, "_experts_implementation", None
    )
    # The 26B config defaults to grouped_mm, whose per-expert gate/up and GeGLU intermediate is not
    # observable. The capture instrument therefore uses the pinned eager loop, which is the same
    # weights and BF16 arithmetic with a per-expert GEMM order; §2 records the choice and the
    # capture-vs-original bit check proves the capture loop is exactly the eager forward.
    model.config._experts_implementation = "eager"
    decoder = model.model.layers[layer]
    if not getattr(decoder, "enable_moe_block", False):
        raise ValueError(f"layer {layer} is not a MoE block")
    experts_module = decoder.experts
    source_weights = {
        int(e): {
            "gate": experts_module.gate_up_proj[e, : experts_module.intermediate_dim]
            .detach()
            .to(torch.float32)
            .cpu(),
            "up": experts_module.gate_up_proj[e, experts_module.intermediate_dim :]
            .detach()
            .to(torch.float32)
            .cpu(),
            "down": experts_module.down_proj[e].detach().to(torch.float32).cpu(),
        }
        for e in experts
    }

    out.mkdir(parents=True, exist_ok=True)
    receipt: dict = {
        "tree": str(tree),
        "layer": layer,
        "experts": list(experts),
        "device": device,
        "model_dtype": "bfloat16",
        "experts_implementation_source": original_experts_implementation,
        "experts_implementation_capture": "eager",
        "corpora": {},
        "source_weights": {
            str(e): {
                name: {
                    "shape": list(t.shape),
                    "sha256": hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest(),
                }
                for name, t in matrices.items()
            }
            for e, matrices in source_weights.items()
        },
    }
    torch.save(source_weights, out / "source-weights.pt")

    for corpus_name, path in calib.items():
        rows = torch.load(path).to(torch.int64)
        if rows.shape[0] < windows or rows.shape[1] != CONTEXT:
            raise ValueError(f"{path}: expected at least [{windows},{CONTEXT}], got {tuple(rows.shape)}")
        records: dict[int, dict[str, list[torch.Tensor]]] = {
            e: {"input": [], "down": [], "window": [], "token": []} for e in experts
        }
        x_all: list[torch.Tensor] = []
        router_ids: list[torch.Tensor] = []
        router_weights: list[torch.Tensor] = []
        checked = False
        for window in range(windows):
            ids = rows[window : window + 1].to(device)
            attention = torch.ones_like(ids)
            position = torch.arange(CONTEXT, device=device).unsqueeze(0)
            recorded: dict[str, torch.Tensor] = {}

            def pre_hook(module, args, kwargs):
                recorded["x"] = args[0].detach()
                recorded["ids"] = args[1].detach()
                recorded["weights"] = args[2].detach()
                return None

            pre = experts_module.register_forward_pre_hook(pre_hook, with_kwargs=True)
            try:
                if not checked:
                    captured_out: dict[str, torch.Tensor] = {}

                    def out_hook(module, args, output):
                        captured_out["out"] = output.detach()

                    out_handle = experts_module.register_forward_hook(out_hook)
                    try:
                        with torch.inference_mode():
                            model(
                                input_ids=ids,
                                attention_mask=attention,
                                position_ids=position,
                                use_cache=False,
                                output_hidden_states=False,
                            )
                    finally:
                        out_handle.remove()
                    x = recorded["x"]
                    ids_t = recorded["ids"]
                    weights_t = recorded["weights"]
                    capture_forward = _capture_experts_forward(
                        experts_module, set(experts), window, records
                    )
                    with torch.inference_mode():
                        capture_out = capture_forward(x, ids_t, weights_t)
                    if not torch.equal(captured_out["out"], capture_out):
                        raise RuntimeError(
                            "capture expert loop is not bit-identical to the pinned HF loop"
                        )
                    checked = True
                else:
                    saved = experts_module.forward
                    experts_module.forward = _capture_experts_forward(
                        experts_module, set(experts), window, records
                    )
                    try:
                        with torch.inference_mode():
                            model(
                                input_ids=ids,
                                attention_mask=attention,
                                position_ids=position,
                                use_cache=False,
                                output_hidden_states=False,
                            )
                    finally:
                        experts_module.forward = saved
            finally:
                pre.remove()
            x_all.append(recorded["x"].to("cpu", torch.bfloat16))
            router_ids.append(recorded["ids"].to("cpu", torch.int32))
            router_weights.append(recorded["weights"].to("cpu", torch.float32))

        stacked_x = torch.stack(x_all, dim=0)
        stacked_ids = torch.stack(router_ids, dim=0)
        stacked_weights = torch.stack(router_weights, dim=0)
        packed = {
            "corpus": corpus_name,
            "x_all": stacked_x,
            "router_ids": stacked_ids,
            "router_weights": stacked_weights,
            "routed": {},
        }
        for e in experts:
            if records[e]["window"]:
                packed["routed"][e] = {
                    "window": torch.cat(records[e]["window"]),
                    "token": torch.cat(records[e]["token"]),
                    "input": torch.cat(records[e]["input"]),
                    "down": torch.cat(records[e]["down"]),
                }
            else:
                packed["routed"][e] = {
                    "window": torch.empty(0, dtype=torch.int32),
                    "token": torch.empty(0, dtype=torch.int32),
                    "input": torch.empty(
                        (0, experts_module.hidden_dim), dtype=torch.bfloat16
                    ),
                    "down": torch.empty(
                        (0, experts_module.intermediate_dim), dtype=torch.bfloat16
                    ),
                }
        torch.save(packed, out / f"{corpus_name}.pt")
        receipt["corpora"][corpus_name] = {
            "calib": str(path),
            "calib_sha256": sha256_file(path),
            "windows": windows,
            "context": CONTEXT,
            "expert_routed": {
                str(e): {
                    "calibration": int((packed["routed"][e]["window"] < CALIB_WINDOWS).sum()),
                    "heldout": int((packed["routed"][e]["window"] >= CALIB_WINDOWS).sum()),
                }
                for e in experts
            },
            "x_all_shape": list(stacked_x.shape),
            "capture_vs_hf_bit_identical": True,
        }
        print(f"captured {corpus_name}: x_all {tuple(stacked_x.shape)}", flush=True)

    receipt["seconds"] = time.time() - started
    _write_json(out / "capture-receipt.json", receipt)
    return receipt


# ---------------------------------------------------------------------------
# quantize / evaluate
# ---------------------------------------------------------------------------


def _geglu_all_expert(x: torch.Tensor, matrices: dict, act_fn) -> torch.Tensor:
    """The expert's own BF16 gate/up + GeGLU for every token, the all-expert down input."""
    fused = torch.nn.functional.linear(x, matrices["gate_up"].to(x.device))
    gate, up = fused.chunk(2, dim=-1)
    return (act_fn(gate) * up).detach().to(torch.float32)


def _per_window_errors(
    reference: torch.Tensor,
    quantized: torch.Tensor,
    rows_by_window: dict[int, torch.Tensor],
) -> dict[int, dict[str, float]]:
    result = {}
    for window in sorted(rows_by_window):
        x = rows_by_window[window].to(torch.float32)
        if x.numel() == 0:
            continue
        y = x @ reference.to(torch.float32).t()
        yq = x @ quantized.to(torch.float32).t()
        diff = y - yq
        result[window] = {
            "sse": float(diff.pow(2).sum()),
            "energy": float(y.pow(2).sum()),
            "tokens": int(x.shape[0]),
        }
    return result


def _paired_windows(rows_a: dict, rows_b: dict) -> dict | None:
    """Paired window bootstrap of pooled relative error and equal-window mean relative error."""
    a = {int(key): value for key, value in rows_a.items()}
    b = {int(key): value for key, value in rows_b.items()}
    common = sorted(set(a) & set(b))
    if not common:
        return None
    sse_a = np.array([a[w]["sse"] for w in common], dtype=np.float64)
    en_a = np.array([a[w]["energy"] for w in common], dtype=np.float64)
    sse_b = np.array([b[w]["sse"] for w in common], dtype=np.float64)
    en_b = np.array([b[w]["energy"] for w in common], dtype=np.float64)
    if np.any(en_a <= 0) or np.any(en_b <= 0):
        return None
    rng = np.random.default_rng(20261202)
    primary = []
    sensitivity = []
    for _ in range(1000):
        pick = rng.integers(0, len(common), size=len(common))
        primary.append(
            sse_a[pick].sum() / en_a[pick].sum() - sse_b[pick].sum() / en_b[pick].sum()
        )
        sensitivity.append(
            np.mean(sse_a[pick] / en_a[pick]) - np.mean(sse_b[pick] / en_b[pick])
        )
    primary.sort()
    sensitivity.sort()

    def interval(values):
        return {
            "mean": float(np.mean(values)),
            "low": float(values[int(0.025 * len(values))]),
            "high": float(values[int(0.975 * len(values)) - 1]),
        }

    p = interval(primary)
    s = interval(sensitivity)
    return {
        "primary": p,
        "sensitivity": s,
        "resolved": (p["low"] > 0 or p["high"] < 0) and (s["low"] > 0 or s["high"] < 0),
        "windows": len(common),
        "replicates": 1000,
        "seed": 20261202,
    }


def quantize(
    captures: Path,
    source_weights: Path,
    out: Path,
    *,
    layer: int = LAYER,
    experts: tuple[int, ...] = SELECTED_EXPERTS,
    calib_windows: int = CALIB_WINDOWS,
) -> dict:
    started = time.time()
    from transformers.models.gemma4.modeling_gemma4 import ACT2FN
    import transformers

    config = json.loads((captures / "capture-receipt.json").read_text(encoding="utf-8"))
    # The activation function is the model's configured one; the checkpoint uses gelu_pytorch_tanh.
    act_fn = ACT2FN["gelu_pytorch_tanh"]
    weights = torch.load(source_weights, map_location="cpu")
    out.mkdir(parents=True, exist_ok=True)
    proof_rows: list[dict] = []
    projection_rows: list[dict] = []
    fallback_rows: list[dict] = []

    def proof_and_pack(matrix_name: str, codes: torch.Tensor, scales: torch.Tensor, rows: int, k: int) -> dict:
        # The packing path must never call the converter's quantizers.
        import tools.convert.quantization.groupwise as groupwise

        original_q = groupwise.quantize_matrix
        original_m = getattr(groupwise, "quantize_matrix_mse", None)
        sentinel = {"called": False}

        def refuse(*_a, **_k):
            sentinel["called"] = True
            raise AssertionError("second quantization in the import path")

        groupwise.quantize_matrix = refuse
        if original_m is not None:
            groupwise.quantize_matrix_mse = refuse
        try:
            payload, padded_codes, padded_scales = eq.pack_matrix(rows, k, codes, scales)
        finally:
            groupwise.quantize_matrix = original_q
            if original_m is not None:
                groupwise.quantize_matrix_mse = original_m
        oracle_codes, oracle_scales, oracle_weights = eq.independent_row_split_oracle(
            payload, rows, k
        )
        exact_codes = torch.equal(oracle_codes, codes)
        exact_scales = torch.equal(oracle_scales, scales)
        dequant = eq.QuantizedMatrix(codes=codes, scales=scales, method="proof", n=rows).dequantize()
        exact_weights = np.array_equal(oracle_weights.numpy(), dequant.numpy())
        padding_zero = bool((padded_codes[:, codes.shape[1] :] == 0).all()) and bool(
            (padded_scales[:, scales.shape[1] :] == 0).all()
        )
        if not (exact_codes and exact_scales and exact_weights and padding_zero) or sentinel["called"]:
            raise RuntimeError(
                f"{matrix_name}: import proof failed (codes={exact_codes}, scales={exact_scales}, "
                f"weights={exact_weights}, padding={padding_zero}, second_quant={sentinel['called']})"
            )
        return {
            "matrix": matrix_name,
            "payload_bytes": len(payload),
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
            "logical_groups": int(codes.shape[1]),
            "stored_groups": int(padded_codes.shape[1]),
            "padding_groups": int(padded_codes.shape[1] - codes.shape[1]),
            "exact_codes": exact_codes,
            "exact_scales": exact_scales,
            "exact_weights": exact_weights,
            "padding_zero": padding_zero,
            "second_quantization_sentinel_fired": sentinel["called"],
        }

    for corpus in ("rp", "en"):
        packed = torch.load(captures / f"{corpus}.pt", map_location="cpu")
        x_all_bf16 = packed["x_all"]
        total_windows = int(x_all_bf16.shape[0])
        if not 0 < calib_windows < total_windows:
            raise ValueError(
                f"{corpus}: calib_windows={calib_windows} must split {total_windows} captured windows"
            )
        routed = packed["routed"]
        for coverage in ("routed", "all_expert_off_distribution"):
            for e in experts:
                matrices = weights[e]
                gate_up_bf16 = torch.cat([matrices["gate"], matrices["up"]], dim=0).to(torch.bfloat16)
                expert_view = {
                    "gate_up": gate_up_bf16,
                    "intermediate": matrices["gate"].shape[0],
                }
                cal_mask = routed[e]["window"] < calib_windows
                hold_mask = routed[e]["window"] >= calib_windows
                routed_x_gu_hold = routed[e]["input"][hold_mask].to(torch.float32)
                routed_x_down_hold = routed[e]["down"][hold_mask].to(torch.float32)
                routed_hold_rows = {
                    int(w): routed[e]["input"][hold_mask & (routed[e]["window"] == w)].to(torch.float32)
                    for w in range(calib_windows, total_windows)
                }
                routed_down_hold_rows = {
                    int(w): routed[e]["down"][hold_mask & (routed[e]["window"] == w)].to(torch.float32)
                    for w in range(calib_windows, total_windows)
                }
                if coverage == "routed":
                    x_gu_cal = routed[e]["input"][cal_mask].to(torch.float32)
                    x_gu_hold = routed_x_gu_hold
                    x_down_cal = routed[e]["down"][cal_mask].to(torch.float32)
                    x_down_hold = routed_x_down_hold
                    hold_rows = routed_hold_rows
                    down_hold_rows = routed_down_hold_rows
                else:
                    x_gu_cal_bf16 = x_all_bf16[:calib_windows].reshape(-1, x_all_bf16.shape[-1])
                    x_gu_hold_bf16 = x_all_bf16[calib_windows:].reshape(-1, x_all_bf16.shape[-1])
                    x_gu_cal = x_gu_cal_bf16.to(torch.float32)
                    x_gu_hold = x_gu_hold_bf16.to(torch.float32)
                    with torch.inference_mode():
                        x_down_cal = _geglu_all_expert(x_gu_cal_bf16, expert_view, act_fn)
                        x_down_hold = _geglu_all_expert(x_gu_hold_bf16, expert_view, act_fn)
                    hold_rows = {
                        w: x_all_bf16[w].to(torch.float32)
                        for w in range(calib_windows, total_windows)
                    }
                    down_hold_rows = {
                        w: _geglu_all_expert(x_all_bf16[w], expert_view, act_fn)
                        for w in range(calib_windows, total_windows)
                    }

                for matrix_name, weight_key, x_cal, x_hold, rows_hold in (
                    ("gate", "gate", x_gu_cal, x_gu_hold, hold_rows),
                    ("up", "up", x_gu_cal, x_gu_hold, hold_rows),
                    ("down", "down", x_down_cal, x_down_hold, down_hold_rows),
                ):
                    source = matrices[weight_key].to(torch.float32)
                    n = int(x_cal.shape[0])
                    k = int(source.shape[1])
                    label = f"{corpus}/{coverage}/E{e}/{matrix_name}"
                    if n == 0:
                        fallback_rows.append({"label": label, "n": 0, "reason": "no_tokens"})
                        continue
                    importance = (x_cal.to(torch.float32).pow(2).mean(dim=0)).to(torch.float32)
                    rtn = eq.quantize_rtn_abs(source)
                    weighted = eq.weighted_rtn(source, importance)
                    if n < 2 * k:
                        gptq = eq.fallback_to_weighted(weighted, "sparse_n_lt_2K", n)
                        fallback_rows.append(
                            {"label": label, "n": n, "k": k, "threshold": 2 * k, "reason": "sparse_n_lt_2K"}
                        )
                    else:
                        hessian = eq.hessian_from_inputs(x_cal)
                        if not eq.hessian_cholesky_ok(hessian):
                            gptq = eq.fallback_to_weighted(weighted, "cholesky_failed", n)
                            fallback_rows.append(
                                {"label": label, "n": n, "k": k, "reason": "cholesky_failed"}
                            )
                        else:
                            gptq = eq.gptq(source, weighted.scales, hessian)
                    for method_name, result in (("rtn_abs", rtn), ("rtn_weighted", weighted), ("gptq", gptq)):
                        proof = proof_and_pack(label, result.codes, result.scales, result.rows, k)
                        merged_proof = {**proof, "corpus": corpus, "coverage": coverage, "expert": e, "method": method_name}
                        proof_rows.append(merged_proof)
                        if method_name != "rtn_abs" and torch.equal(result.codes, rtn.codes) and torch.equal(result.scales, rtn.scales):
                            raise RuntimeError(f"{label}/{method_name}: identical to native RTN; second quantization")
                        dequant = result.dequantize()
                        error = eq.projection_errors(source, dequant, x_hold)
                        weight_error = eq.weight_errors(source, dequant)
                        per_window = _per_window_errors(source, dequant, rows_hold)
                        row = {
                            "label": label,
                            "corpus": corpus,
                            "coverage": coverage,
                            "expert": e,
                            "matrix": matrix_name,
                            "method": method_name,
                            "n_calibration": n,
                            "n_heldout": int(x_hold.shape[0]),
                            "k": k,
                            "fallback": result.fallback,
                            "loss": result.loss,
                            "projection": error,
                            "weight": weight_error,
                            "per_window": {str(w): v for w, v in per_window.items()},
                        }
                        if coverage != "routed":
                            routed_x_hold = (
                                routed_x_down_hold if matrix_name == "down" else routed_x_gu_hold
                            )
                            routed_rows = (
                                routed_down_hold_rows if matrix_name == "down" else routed_hold_rows
                            )
                            row["routed_eval"] = eq.projection_errors(
                                source, dequant, routed_x_hold
                            )
                            row["routed_per_window"] = {
                                str(w): v
                                for w, v in _per_window_errors(
                                    source, dequant, routed_rows
                                ).items()
                            }
                        projection_rows.append(row)
                    print(f"done {label}: n={n} k={k} gptq_fallback={gptq.fallback}", flush=True)

    # Paired bootstrap comparisons within each corpus/coverage/expert/matrix.
    comparisons = []
    grouped: dict[tuple, dict[str, list[dict]]] = {}
    for row in projection_rows:
        key = (row["corpus"], row["coverage"], row["expert"], row["matrix"])
        grouped.setdefault(key, {}).setdefault(row["method"], []).append(row)
    for key, methods in grouped.items():
        if set(methods) != {"rtn_abs", "rtn_weighted", "gptq"}:
            continue
        for name_a, name_b in (
            ("rtn_weighted", "rtn_abs"),
            ("gptq", "rtn_weighted"),
            ("gptq", "rtn_abs"),
        ):
            paired = _paired_windows(
                methods[name_a][0]["per_window"], methods[name_b][0]["per_window"]
            )
            if paired is None:
                continue
            comparisons.append(
                {"corpus": key[0], "coverage": key[1], "expert": key[2], "matrix": key[3], "left": name_a, "right": name_b, **paired}
            )

    # Calibration-coverage comparison: the all-expert weight, evaluated on the same routed
    # held-out rows as the routed-calibrated weight, isolates the coverage effect.
    coverage_comparisons = []
    all_rows = {
        (row["corpus"], row["expert"], row["matrix"], row["method"]): row
        for row in projection_rows
        if row["coverage"] != "routed"
    }
    routed_rows_index = {
        (row["corpus"], row["expert"], row["matrix"], row["method"]): row
        for row in projection_rows
        if row["coverage"] == "routed"
    }
    for key, all_row in all_rows.items():
        routed_row = routed_rows_index.get(key)
        if routed_row is None:
            continue
        paired = _paired_windows(
            all_row.get("routed_per_window", {}), routed_row["per_window"]
        )
        if paired is None:
            continue
        coverage_comparisons.append(
            {
                "corpus": key[0],
                "expert": key[1],
                "matrix": key[2],
                "method": key[3],
                "left": "all_expert_off_distribution",
                "right": "routed",
                **paired,
            }
        )

    summary = {
        "layer": layer,
        "experts": list(experts),
        "capture_receipt": config,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "seconds": time.time() - started,
        "proof": proof_rows,
        "projection": projection_rows,
        "fallbacks": fallback_rows,
        "comparisons": comparisons,
        "coverage_comparisons": coverage_comparisons,
    }
    _write_json(out / "results.json", summary)
    _write_json(out / "proof.json", proof_rows)
    _write_json(out / "fallbacks.json", fallback_rows)
    return summary


def _cmd_all(args: argparse.Namespace) -> int:
    started = time.time()
    work = Path(args.work)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tree = work / "text12"
    if not tree.exists():
        receipt = build_text_tree_26b(Path(args.model), tree, args.layers)
        _write_json(out / "build.json", receipt)
    captures = work / "captures"
    if not (captures / "rp.pt").exists():
        capture(
            tree,
            {"rp": Path(args.calib_rp), "en": Path(args.calib_en)},
            captures,
            layer=args.layer,
            experts=tuple(args.experts),
        )
    summary = quantize(
        captures,
        captures / "source-weights.pt",
        out,
        layer=args.layer,
        experts=tuple(args.experts),
    )
    _write_json(out / "wall.json", {"seconds": time.time() - started})
    print(json.dumps({"proof_rows": len(summary["proof"]), "projection_rows": len(summary["projection"]), "seconds": summary["seconds"]}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    tree = sub.add_parser("build-tree")
    tree.add_argument("--model", required=True)
    tree.add_argument("--out", required=True)
    tree.add_argument("--layers", type=int, default=12)
    cap = sub.add_parser("capture")
    cap.add_argument("--tree", required=True)
    cap.add_argument("--calib-rp", required=True)
    cap.add_argument("--calib-en", required=True)
    cap.add_argument("--out", required=True)
    cap.add_argument("--layer", type=int, default=LAYER)
    cap.add_argument("--experts", type=int, nargs="+", default=list(SELECTED_EXPERTS))
    cap.add_argument("--windows", type=int, default=TOTAL_WINDOWS)
    cap.add_argument("--device", default="cuda")
    run = sub.add_parser("quantize")
    run.add_argument("--captures", required=True)
    run.add_argument("--source-weights", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--layer", type=int, default=LAYER)
    run.add_argument("--experts", type=int, nargs="+", default=list(SELECTED_EXPERTS))
    run.add_argument("--calib-windows", type=int, default=CALIB_WINDOWS)
    allp = sub.add_parser("all")
    allp.add_argument("--model", required=True)
    allp.add_argument("--work", required=True)
    allp.add_argument("--out", required=True)
    allp.add_argument("--calib-rp", required=True)
    allp.add_argument("--calib-en", required=True)
    allp.add_argument("--layers", type=int, default=12)
    allp.add_argument("--layer", type=int, default=LAYER)
    allp.add_argument("--experts", type=int, nargs="+", default=list(SELECTED_EXPERTS))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build-tree":
        receipt = build_text_tree_26b(Path(args.model), Path(args.out), args.layers)
        print(json.dumps(receipt, indent=2))
        return 0
    if args.command == "capture":
        receipt = capture(
            Path(args.tree),
            {"rp": Path(args.calib_rp), "en": Path(args.calib_en)},
            Path(args.out),
            layer=args.layer,
            experts=tuple(args.experts),
            device=args.device,
            windows=args.windows,
        )
        print(json.dumps(receipt, indent=2))
        return 0
    if args.command == "quantize":
        summary = quantize(
            Path(args.captures),
            Path(args.source_weights),
            Path(args.out),
            layer=args.layer,
            experts=tuple(args.experts),
            calib_windows=args.calib_windows,
        )
        print(json.dumps({k: summary[k] for k in ("seconds", "fallbacks")}, indent=2))
        return 0
    if args.command == "all":
        return _cmd_all(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
