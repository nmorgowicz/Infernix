"""Bounded multi-layer DC 26B-A4B routed-GPTQ validation (implementation of the frozen plan).

The preregistration is
``llama-local-tooling/docs/plans/20261202-dc-26b-gptq-multilayer-validation.md``. This driver is
additive and opt-in: it reuses ``tools.gptq.expert_quant`` unchanged, does not touch the 31B recipe,
``run_gptq.py`` defaults, converter defaults or any engine route, and never builds a whole-model
artifact.

Stages:
    heldout      - build/freeze the independent EN/RP held-out rows and verify their hashes
    build-tree   - 24-layer text-only BF16 capture tree (layers 0-23; last layer 23 is global)
    smoke        - load the tree, capture one window, check bit identity and measure resources
    capture      - full 696-window capture (4 selected layers per forward)
    quantize     - matched controls, actual-n classification, byte proofs, matched held-out errors
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gptq import expert_quant as eq  # noqa: E402

PREFIX = [2, 105, 2364, 107, 34230, 506, 2354, 236761, 106, 107, 105, 4368, 107, 100, 45518, 107, 101]
CONTEXT = 512
BODY = CONTEXT - len(PREFIX)
CALIB_WINDOWS = 320
LAYERS = (2, 14, 22, 23)
SELECTED = {
    2: {"en": {"hi": 24, "sparse": 101}, "rp": {"hi": 19, "sparse": 36}},
    14: {"en": {"hi": 40, "sparse": 79}, "rp": {"hi": 40, "sparse": 71}},
    22: {"en": {"hi": 16, "sparse": 75}, "rp": {"hi": 16, "sparse": 69}},
    23: {"en": {"hi": 118, "sparse": 53}, "rp": {"hi": 23, "sparse": 52}},
}
CALIB = {
    "en": r"D:/AI/CONVERSION/ReadyArt__Dark-Craving-26B-A4B-v3.0/variants/reference-bar-20261202/imatrix-cache/local/Dark-Craving-26B-A4B-v3.0/Dark-Craving-26B-A4B-v3.0-own-combined_en_large-400x512-4f3ea386a87c.calibration.txt",
    "rp": r"D:/AI/CONVERSION/ReadyArt__Dark-Craving-26B-A4B-v3.0/variants/reference-bar-20261202/imatrix-cache/local/Dark-Craving-26B-A4B-v3.0/Dark-Craving-26B-A4B-v3.0-own-calibration-source-400x512-7dfee74a5327.calibration.txt",
}
HOLDOUT = {
    "en": {
        "root": r"D:/AI/CONVERSION/ReadyArt__Wicked-Stuff-31B-Final/convert/ninfer-spo/kl-reference-20261105/corpus-x1-en",
        "exclude": set(),
        "rows": 22,
        "sha256": "bfe9f5e646f0a4c07aa3ed9d1d7691c8013021d89f69c6cfbb2756a70f8416c1",
    },
    "rp": {
        "root": r"D:/AI/CONVERSION/ReadyArt__Wicked-Stuff-31B-Final/convert/iq3xs-20261115/fresh-heldout-20261125/corpus",
        "exclude": {"rpf-00", "rpf-07"},
        "rows": 34,
        "sha256": "46cce8651f9f2fc7371d4cd5aeb5ac78b7a22e37a5bc03c70d8c67165c05b989",
    },
}
MODEL = Path(r"D:/AI/CONVERSION/ReadyArt__Dark-Craving-26B-A4B-v3.0")
SEED = 20261202


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def host_free_bytes() -> int:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.ullAvailPhys)


def cuda_free_bytes() -> tuple[int, int]:
    free, total = torch.cuda.mem_get_info()
    return int(free), int(total)


def build_heldout(corpus: str) -> tuple[torch.Tensor, list[dict], dict]:
    from tokenizers import Tokenizer

    spec = HOLDOUT[corpus]
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    root = Path(spec["root"])
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows: list[list[int]] = []
    meta: list[dict] = []
    streams = [s for s in manifest["streams"] if s["id"] not in spec["exclude"]]
    for stream in sorted(streams, key=lambda item: item["id"]):
        ids = tokenizer.encode((root / stream["path"]).read_text(encoding="utf-8"), add_special_tokens=False).ids
        for index, start in enumerate(range(0, len(ids) - BODY + 1, BODY)):
            rows.append(PREFIX + ids[start : start + BODY])
            meta.append({"stream": stream["id"], "window": index, "start": start})
    tensor = torch.tensor(rows, dtype=torch.int32)
    digest = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    if tensor.shape != (spec["rows"], CONTEXT) or digest != spec["sha256"]:
        raise RuntimeError(
            f"{corpus} held-out rows changed: shape {tuple(tensor.shape)} hash {digest}"
        )
    receipt = {
        "corpus": corpus,
        "source": str(root),
        "manifest_sha256": sha256_file(root / "manifest.json"),
        "streams": len(streams),
        "excluded": sorted(spec["exclude"]),
        "rows": int(tensor.shape[0]),
        "positions": int(tensor.numel()),
        "rows_sha256": digest,
        "meta": meta,
    }
    return tensor, meta, receipt


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------


def _capture_experts_forward(experts, selected, records, window):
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
            gate, up = torch.nn.functional.linear(current_state, experts.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = experts.act_fn(gate) * up
            index = int(expert_idx)
            if index in selected:
                records[index]["input"].append(current_state.detach().to("cpu", torch.bfloat16))
                records[index]["down"].append(current_hidden_states.detach().to("cpu", torch.bfloat16))
                records[index]["window"].append(torch.full((token_idx.numel(),), window, dtype=torch.int32))
                records[index]["token"].append(token_idx.detach().to("cpu", torch.int32))
            current_hidden_states = torch.nn.functional.linear(current_hidden_states, experts.down_proj[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states

    return forward


def _install_capture_forward(module, capture_forward):
    """Install the capture loop under accelerate's offload wrapper when present."""
    if hasattr(module, "_old_forward"):
        saved = ("_old_forward", module._old_forward)
        module._old_forward = capture_forward
    else:
        saved = ("forward", module.forward)
        module.forward = capture_forward
    return saved


def _restore_capture_forward(module, saved):
    attribute, original = saved
    setattr(module, attribute, original)


def _layer_devices(model, layer: int) -> set[str]:
    prefix = f"model.layers.{layer}."
    device_map = getattr(model, "hf_device_map", None) or {}
    devices = {str(device) for name, device in device_map.items() if name.startswith(prefix)}
    if not devices:
        device = next(model.model.layers[layer].parameters()).device
        devices = {str(device)}
    return devices


def load_model(tree: Path, max_gpu_gib: float = 28.5):
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(SEED)
    before_host = host_free_bytes()
    before_gpu = cuda_free_bytes()
    model = AutoModelForCausalLM.from_pretrained(
        str(tree),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: f"{max_gpu_gib}GiB", "cpu": "48GiB"},
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        local_files_only=True,
    )
    model.eval()
    model.config._experts_implementation = "eager"
    for layer in LAYERS:
        devices = _layer_devices(model, layer)
        if len(devices) != 1:
            raise RuntimeError(f"layer {layer} is split across devices: {sorted(devices)}")
        if not getattr(model.model.layers[layer], "enable_moe_block", False):
            raise RuntimeError(f"layer {layer} is not a MoE block")
    return model, {
        "host_free_before": before_host,
        "host_free_after_load": host_free_bytes(),
        "gpu_free_before": before_gpu,
        "gpu_free_after_load": cuda_free_bytes(),
        "hf_device_map": {name: str(device) for name, device in (getattr(model, "hf_device_map", None) or {}).items() if name.endswith("experts")},
        "layer_devices": {str(layer): sorted(_layer_devices(model, layer)) for layer in LAYERS},
    }


def capture_corpus(model, rows: torch.Tensor, meta: list[dict], corpus: str, out: Path, source_weights: dict, bit_checks: list, precision: list, smoke_only: bool = False):
    from transformers.models.gemma4.modeling_gemma4 import ACT2FN

    act_fn = ACT2FN["gelu_pytorch_tanh"]
    device = next(model.parameters()).device
    experts_modules = {layer: model.model.layers[layer].experts for layer in LAYERS}
    selected = {layer: set(SELECTED[layer][corpus].values()) for layer in LAYERS}
    accum = {
        layer: {
            "x_all": [],
            "router_ids": [],
            "router_weights": [],
            "routed": {e: {"window": [], "token": [], "input": [], "down": []} for e in selected[layer]},
        }
        for layer in LAYERS
    }
    windows = 1 if smoke_only else int(rows.shape[0])
    started = time.time()
    bit_done = False
    for window in range(windows):
        ids = rows[window : window + 1].to(device)
        attention = torch.ones_like(ids)
        position = torch.arange(CONTEXT, device=device).unsqueeze(0)
        recorded: dict[int, dict[str, torch.Tensor]] = {}
        records = {
            layer: {e: {"window": [], "token": [], "input": [], "down": []} for e in selected[layer]}
            for layer in LAYERS
        }
        pre_handles = []
        for layer, module in experts_modules.items():
            def make_pre(layer=layer):
                def pre_hook(module, args, kwargs):
                    recorded[layer] = {"x": args[0].detach(), "ids": args[1].detach(), "weights": args[2].detach()}
                return pre_hook
            pre_handles.append(module.register_forward_pre_hook(make_pre(), with_kwargs=True))
        if not bit_done:
            captured_out: dict[int, torch.Tensor] = {}
            out_handles = []
            for layer, module in experts_modules.items():
                def make_out(layer=layer):
                    def out_hook(module, args, output):
                        captured_out[layer] = output.detach()
                    return out_hook
                out_handles.append(module.register_forward_hook(make_out()))
            try:
                with torch.inference_mode():
                    model(input_ids=ids, attention_mask=attention, position_ids=position, use_cache=False, output_hidden_states=False)
            finally:
                for handle in out_handles:
                    handle.remove()
            for layer, module in experts_modules.items():
                check_records = {e: {"window": [], "token": [], "input": [], "down": []} for e in selected[layer]}
                saved = _install_capture_forward(module, _capture_experts_forward(module, selected[layer], check_records, window))
                try:
                    check = module(recorded[layer]["x"], recorded[layer]["ids"], recorded[layer]["weights"])
                finally:
                    _restore_capture_forward(module, saved)
                if not torch.equal(check.detach().cpu(), captured_out[layer].detach().cpu()):
                    raise RuntimeError(f"layer {layer} {corpus}: capture loop not bit-identical to eager HF forward")
                bit_checks.append({"layer": layer, "corpus": corpus, "window": window, "bit_identical": True})
            bit_done = True
        handles = []
        for layer, module in experts_modules.items():
            handles.append((module, _install_capture_forward(module, _capture_experts_forward(module, selected[layer], records[layer], window))))
        try:
            with torch.inference_mode():
                model(input_ids=ids, attention_mask=attention, position_ids=position, use_cache=False, output_hidden_states=False)
        finally:
            for module, saved in handles:
                _restore_capture_forward(module, saved)
            for handle in pre_handles:
                handle.remove()
        for layer in LAYERS:
            acc = accum[layer]
            if smoke_only:
                break
            acc["x_all"].append(recorded[layer]["x"].to("cpu", torch.bfloat16))
            acc["router_ids"].append(recorded[layer]["ids"].to("cpu", torch.int32))
            acc["router_weights"].append(recorded[layer]["weights"].to("cpu", torch.float32))
            for e in selected[layer]:
                for key in ("window", "token", "input", "down"):
                    if records[layer][e][key]:
                        acc["routed"][e][key].extend(records[layer][e][key])
        if smoke_only:
            break
        print(f"captured {corpus} window {window + 1}/{windows}", flush=True)
    seconds = time.time() - started
    if smoke_only:
        return {"corpus": corpus, "smoke_windows": windows, "seconds": seconds, "windows_per_second": windows / seconds}
    packed = {"corpus": corpus, "meta": meta, "routed": {}}
    for layer in LAYERS:
        acc = accum[layer]
        packed[f"layer_{layer}"] = {
            "x_all": torch.stack(acc["x_all"], dim=0),
            "router_ids": torch.stack(acc["router_ids"], dim=0),
            "router_weights": torch.stack(acc["router_weights"], dim=0),
        }
        for e, rec in acc["routed"].items():
            packed["routed"][e] = {
                "window": torch.cat(rec["window"]) if rec["window"] else torch.empty(0, dtype=torch.int32),
                "token": torch.cat(rec["token"]) if rec["token"] else torch.empty(0, dtype=torch.int32),
                "input": torch.cat(rec["input"]) if rec["input"] else torch.empty((0, 2816), dtype=torch.bfloat16),
                "down": torch.cat(rec["down"]) if rec["down"] else torch.empty((0, 704), dtype=torch.bfloat16),
            }
    # Precision controls on a deterministic sample of routed rows.
    for layer in LAYERS:
        for e in selected[layer]:
            rec = packed["routed"][e]
            n = int(rec["window"].numel())
            if n == 0:
                precision.append({"layer": layer, "corpus": corpus, "expert": e, "rows": 0, "skip": "no_routed_rows"})
                continue
            take = min(4096, n)
            x = rec["input"][:take].to(torch.float32)
            gate_up = torch.cat([source_weights[layer][e]["gate"], source_weights[layer][e]["up"]], dim=0).to(torch.float32)
            fused = x @ gate_up.t()
            gate, up = fused.chunk(2, dim=-1)
            recomputed = act_fn(gate) * up
            captured = rec["down"][:take].to(torch.float32)
            diff = recomputed - captured
            rel = float(diff.pow(2).sum()) / (float(captured.pow(2).sum()) or float("nan"))
            entry = {
                "layer": layer,
                "corpus": corpus,
                "expert": e,
                "rows": take,
                "mean_abs": float(diff.abs().mean()),
                "max_abs": float(diff.abs().max()),
                "relative_frobenius": rel,
            }
            precision.append(entry)
            if not math.isfinite(rel) or rel > 1e-3:
                raise RuntimeError(f"layer {layer} {corpus} E{e}: down-input precision {rel} > 1e-3")
    torch.save(packed, out)
    return {"corpus": corpus, "windows": windows, "seconds": seconds, "path": str(out), "packed_bytes": out.stat().st_size}


def _load_source_weights(tree: Path) -> dict[int, dict[int, dict[str, torch.Tensor]]]:
    from safetensors import safe_open

    index = json.loads((tree / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    result: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
    for layer in LAYERS:
        result[layer] = {}
        experts = sorted(set(SELECTED[layer]["en"].values()) | set(SELECTED[layer]["rp"].values()))
        gu_key = f"model.layers.{layer}.experts.gate_up_proj"
        down_key = f"model.layers.{layer}.experts.down_proj"
        with safe_open(str(tree / index[gu_key]), "pt") as handle:
            gate_up = handle.get_tensor(gu_key)
        with safe_open(str(tree / index[down_key]), "pt") as handle:
            down = handle.get_tensor(down_key)
        intermediate = gate_up.shape[1] // 2
        for e in experts:
            result[layer][e] = {
                "gate": gate_up[e, :intermediate].detach().to(torch.float32).cpu(),
                "up": gate_up[e, intermediate:].detach().to(torch.float32).cpu(),
                "down": down[e].detach().to(torch.float32).cpu(),
            }
    return result


def capture(tree: Path, out: Path, smoke: bool = False, max_gpu_gib: float = 28.5) -> dict:
    from tools.gptq.expert_calibration import build_text_tree_26b  # noqa: F401  (native builder reuse)

    started = time.time()
    model, load_receipt = load_model(tree, max_gpu_gib=max_gpu_gib)
    source_weights = _load_source_weights(tree)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(source_weights, out / "source-weights.pt")
    bit_checks: list[dict] = []
    precision: list[dict] = []
    receipts: dict[str, object] = {}
    if smoke:
        for corpus in ("en", "rp"):
            rows, meta, heldout_receipt = build_heldout(corpus)
            receipts[f"heldout_{corpus}"] = heldout_receipt
            result = capture_corpus(model, rows, meta, corpus, out / f"smoke-{corpus}.pt", source_weights, bit_checks, precision, smoke_only=True)
            receipts[f"smoke_{corpus}"] = result
    else:
        for corpus in ("en", "rp"):
            rows = torch.load(_calib_rows[corpus], map_location="cpu").to(torch.int64)
            meta = [{"window": i} for i in range(int(rows.shape[0]))]
            receipts[f"calib_{corpus}"] = capture_corpus(
                model, rows[:CALIB_WINDOWS], meta[:CALIB_WINDOWS], corpus, out / f"{corpus}.pt", source_weights, bit_checks, precision
            )
            heldout, heldout_meta, heldout_receipt = build_heldout(corpus)
            receipts[f"heldout_{corpus}"] = heldout_receipt
            receipts[f"heldout_capture_{corpus}"] = capture_corpus(
                model, heldout, heldout_meta, corpus, out / f"{corpus}-holdout.pt", source_weights, bit_checks, precision
            )
    peak_gpu = int(torch.cuda.max_memory_allocated())
    receipt = {
        "tree": str(tree),
        "layers": list(LAYERS),
        "selected": {str(layer): SELECTED[layer] for layer in LAYERS},
        "load": load_receipt,
        "captures": receipts,
        "bit_identity": bit_checks,
        "precision": precision,
        "peak_gpu_bytes": peak_gpu,
        "host_free_after": host_free_bytes(),
        "gpu_free_after": cuda_free_bytes(),
        "seconds": time.time() - started,
    }
    write_json(out / ("smoke-receipt.json" if smoke else "capture-receipt.json"), receipt)
    return receipt


_calib_rows: dict[str, Path] = {}


# ---------------------------------------------------------------------------
# quantization / evaluation
# ---------------------------------------------------------------------------


def _per_stream_errors(reference: torch.Tensor, quantized: torch.Tensor, x: torch.Tensor, window_idx: torch.Tensor, meta: list[dict]) -> dict:
    streams = np.array([meta[int(w)]["stream"] for w in window_idx.tolist()], dtype=object)
    unique, inverse = np.unique(streams, return_inverse=True)
    sse = np.zeros(len(unique), dtype=np.float64)
    energy = np.zeros(len(unique), dtype=np.float64)
    tokens = np.zeros(len(unique), dtype=np.int64)
    ref = reference.to(torch.float32)
    quant = quantized.to(torch.float32)
    for start in range(0, x.shape[0], 8192):
        end = min(x.shape[0], start + 8192)
        chunk = x[start:end].to(torch.float32)
        y = chunk @ ref.t()
        diff = y - chunk @ quant.t()
        idx = inverse[start:end]
        sse += np.bincount(idx, weights=diff.pow(2).sum(dim=1).numpy(), minlength=len(unique))
        energy += np.bincount(idx, weights=y.pow(2).sum(dim=1).numpy(), minlength=len(unique))
        tokens += np.bincount(idx, minlength=len(unique))
    return {
        str(unique[i]): {"sse": float(sse[i]), "energy": float(energy[i]), "tokens": int(tokens[i])}
        for i in range(len(unique))
    }


def _paired_streams(a: dict, b: dict) -> dict | None:
    common = sorted(set(a) & set(b))
    common = [s for s in common if a[s]["energy"] > 0 and b[s]["energy"] > 0]
    if len(common) < 2:
        return None
    sse_a = np.array([a[s]["sse"] for s in common], dtype=np.float64)
    en_a = np.array([a[s]["energy"] for s in common], dtype=np.float64)
    sse_b = np.array([b[s]["sse"] for s in common], dtype=np.float64)
    en_b = np.array([b[s]["energy"] for s in common], dtype=np.float64)
    rng = np.random.default_rng(SEED)
    primary, sensitivity = [], []
    for _ in range(1000):
        pick = rng.integers(0, len(common), size=len(common))
        primary.append(sse_a[pick].sum() / en_a[pick].sum() - sse_b[pick].sum() / en_b[pick].sum())
        sensitivity.append(np.mean(sse_a[pick] / en_a[pick]) - np.mean(sse_b[pick] / en_b[pick]))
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
        "streams": len(common),
        "replicates": 1000,
        "seed": SEED,
    }


def _proof_and_pack(label: str, codes: torch.Tensor, scales: torch.Tensor, rows: int, k: int, extra: dict) -> dict:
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
    oracle_codes, oracle_scales, oracle_weights = eq.independent_row_split_oracle(payload, rows, k)
    dequant = eq.QuantizedMatrix(codes=codes, scales=scales, method="proof", n=rows).dequantize()
    exact_codes = torch.equal(oracle_codes, codes)
    exact_scales = torch.equal(oracle_scales, scales)
    exact_weights = np.array_equal(oracle_weights.numpy(), dequant.numpy())
    padding_zero = bool((padded_codes[:, codes.shape[1] :] == 0).all()) and bool((padded_scales[:, scales.shape[1] :] == 0).all())
    if not (exact_codes and exact_scales and exact_weights and padding_zero) or sentinel["called"]:
        raise RuntimeError(
            f"{label}: proof failed codes={exact_codes} scales={exact_scales} weights={exact_weights} "
            f"padding={padding_zero} sentinel={sentinel['called']}"
        )
    return {
        **extra,
        "label": label,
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


def _geglu_all(x: torch.Tensor, gate_up: torch.Tensor, act_fn) -> torch.Tensor:
    fused = x.to(torch.float32) @ gate_up.to(torch.float32).t()
    gate, up = fused.chunk(2, dim=-1)
    return act_fn(gate) * up


def quantize(captures: Path, out: Path) -> dict:
    from transformers.models.gemma4.modeling_gemma4 import ACT2FN
    import transformers

    started = time.time()
    act_fn = ACT2FN["gelu_pytorch_tanh"]
    source_weights = torch.load(captures / "source-weights.pt", map_location="cpu")
    out.mkdir(parents=True, exist_ok=True)
    proof_rows: list[dict] = []
    projection_rows: list[dict] = []
    fallback_rows: list[dict] = []
    coverage_rows: list[dict] = []
    denominators: dict[str, dict[str, dict[str, int]]] = {}

    def emit(layer, corpus, role, expert, matrix, method, result, n_cal, x_hold, hold_window, hold_meta, source, label, alias=False, unmeasured=False):
        row = {
            "layer": layer,
            "corpus": corpus,
            "role": role,
            "expert": expert,
            "matrix": matrix,
            "method": method,
            "n_calibration": int(n_cal),
            "n_heldout": int(x_hold.shape[0]) if x_hold is not None else 0,
            "k": int(source.shape[1]),
            "fallback": None if result is None else result.fallback,
            "loss": None if result is None else result.loss,
            "alias": alias,
            "unmeasured": unmeasured,
        }
        if result is not None and x_hold is not None and x_hold.shape[0] > 0:
            dequant = result.dequantize()
            per_stream = _per_stream_errors(source, dequant, x_hold, hold_window, hold_meta)
            sse = sum(v["sse"] for v in per_stream.values())
            energy = sum(v["energy"] for v in per_stream.values())
            tokens = sum(v["tokens"] for v in per_stream.values())
            error = {
                "relative_frobenius": sse / energy if energy else float("nan"),
                "mse": sse / (tokens * int(source.shape[0])) if tokens else float("nan"),
                "sse": sse,
                "reference_energy": energy,
                "tokens": tokens,
            }
            weight_error = eq.weight_errors(source, dequant)
            row.update({
                "projection": error,
                "weight": weight_error,
                "per_stream": per_stream,
                "streams_with_rows": sum(1 for v in per_stream.values() if v["tokens"] > 0),
                "rare": error["tokens"] < 32 or sum(1 for v in per_stream.values() if v["tokens"] > 0) < 2,
            })
            if error["tokens"] == 0:
                row["status"] = "missing_zero_matched_heldout"
        elif result is not None:
            row["status"] = "missing_zero_matched_heldout"
        else:
            row["status"] = "unmeasured_budget" if unmeasured else "missing"
        if alias:
            row["status"] = "fallback_alias"
        elif unmeasured:
            row["status"] = "unmeasured_budget"
        projection_rows.append(row)
        dens = denominators.setdefault(corpus, {}).setdefault(method, {"rows": 0, "builds": 0, "solves": 0, "aliases": 0, "unmeasured": 0, "missing": 0})
        dens["rows"] += 1
        if alias:
            dens["aliases"] += 1
        elif unmeasured or result is None:
            dens["unmeasured" if unmeasured else "missing"] += 1
        else:
            dens["builds"] += 1
            if method.endswith("gptq") and result.fallback is None:
                dens["solves"] += 1
        print(f"done {label} n={row['n_calibration']} held={row['n_heldout']} {method} fallback={row['fallback']}", flush=True)
        return row

    for layer in LAYERS:
        for corpus in ("en", "rp"):
            calib = torch.load(captures / f"{corpus}.pt", map_location="cpu")
            hold = torch.load(captures / f"{corpus}-holdout.pt", map_location="cpu")
            # The full capture stores per-layer keys; smoke files do not reach quantize.
            calib_layer = calib[f"layer_{layer}"]
            hold_layer = hold[f"layer_{layer}"]
            x_all_cal_bf16 = calib_layer["x_all"]
            x_all_hold_bf16 = hold_layer["x_all"]
            hold_meta = hold["meta"]
            for role in ("hi", "sparse"):
                e = SELECTED[layer][corpus][role]
                matrices = source_weights[layer][e]
                gate_up_bf16 = torch.cat([matrices["gate"], matrices["up"]], dim=0).to(torch.bfloat16)
                routed_cal = calib["routed"][e]
                routed_hold = hold["routed"][e]
                x_gu_cal = routed_cal["input"].to(torch.float32)
                x_down_cal = routed_cal["down"].to(torch.float32)
                x_gu_hold = routed_hold["input"].to(torch.float32)
                x_down_hold = routed_hold["down"].to(torch.float32)
                hold_window = routed_hold["window"]
                x_all_cal_flat = x_all_cal_bf16.reshape(-1, x_all_cal_bf16.shape[-1]).to(torch.float32)
                x_all_hold_flat = x_all_hold_bf16.reshape(-1, x_all_hold_bf16.shape[-1]).to(torch.float32)
                # All-token down inputs use this expert's own gate/up + GeGLU.
                with torch.inference_mode():
                    x_down_all_cal = _geglu_all(x_all_cal_flat, gate_up_bf16, act_fn)
                    x_down_all_hold = _geglu_all(x_all_hold_flat, gate_up_bf16, act_fn)
                for matrix, key, x_cal, x_hold, x_all_cal, x_all_hold in (
                    ("gate", "gate", x_gu_cal, x_gu_hold, x_all_cal_flat, x_all_hold_flat),
                    ("up", "up", x_gu_cal, x_gu_hold, x_all_cal_flat, x_all_hold_flat),
                    ("down", "down", x_down_cal, x_down_hold, x_down_all_cal, x_down_all_hold),
                ):
                    source = matrices[key].to(torch.float32)
                    n = int(x_cal.shape[0])
                    k = int(source.shape[1])
                    label = f"{layer}/{corpus}/{role}/E{e}/{matrix}"
                    rtn = eq.quantize_rtn_abs(source)
                    proof = _proof_and_pack(label, rtn.codes, rtn.scales, rtn.rows, k, {"layer": layer, "corpus": corpus, "role": role, "expert": e, "matrix": matrix, "method": "rtn_abs"})
                    proof_rows.append(proof)
                    emit(layer, corpus, role, e, matrix, "rtn_abs", rtn, n, x_hold, hold_window, hold_meta, source, label)
                    if n == 0:
                        fallback_rows.append({"label": label, "n": 0, "reason": "no_tokens"})
                        fallback_rows.append({"label": label, "n": 0, "reason": "all_token_only"})
                    else:
                        importance = x_cal.pow(2).mean(dim=0).to(torch.float32)
                        weighted = eq.weighted_rtn(source, importance)
                        proof = _proof_and_pack(label, weighted.codes, weighted.scales, weighted.rows, k, {"layer": layer, "corpus": corpus, "role": role, "expert": e, "matrix": matrix, "method": "routed_weighted"})
                        proof_rows.append(proof)
                        emit(layer, corpus, role, e, matrix, "routed_weighted", weighted, n, x_hold, hold_window, hold_meta, source, label)
                        if n < 2 * k:
                            gptq = eq.fallback_to_weighted(weighted, "sparse_n_lt_2K", n)
                            fallback_rows.append({"label": label, "n": n, "k": k, "threshold": 2 * k, "reason": "sparse_n_lt_2K"})
                        else:
                            hessian = eq.hessian_from_inputs(x_cal)
                            if not eq.hessian_cholesky_ok(hessian):
                                gptq = eq.fallback_to_weighted(weighted, "cholesky_failed", n)
                                fallback_rows.append({"label": label, "n": n, "k": k, "threshold": 2 * k, "reason": "cholesky_failed"})
                            else:
                                gptq = eq.gptq(source, weighted.scales, hessian)
                        if gptq.fallback is not None:
                            proof = proof_rows[-1] | {"method": "routed_gptq_alias", "alias_of": "routed_weighted"}
                            proof_rows.append(proof)
                            emit(layer, corpus, role, e, matrix, "routed_gptq", weighted, n, x_hold, hold_window, hold_meta, source, label, alias=True)
                            fallback_rows.append({"label": label, "n": n, "reason": "routed_gptq_alias", "alias_of": "routed_weighted"})
                        else:
                            proof = _proof_and_pack(label, gptq.codes, gptq.scales, gptq.rows, k, {"layer": layer, "corpus": corpus, "role": role, "expert": e, "matrix": matrix, "method": "routed_gptq"})
                            proof_rows.append(proof)
                            emit(layer, corpus, role, e, matrix, "routed_gptq", gptq, n, x_hold, hold_window, hold_meta, source, label)
                    # All-token arm: weighted control and GPTQ from that exact scale.
                    importance_all = x_all_cal.pow(2).mean(dim=0).to(torch.float32)
                    all_weighted = eq.weighted_rtn(source, importance_all)
                    if role == "sparse":
                        proof = _proof_and_pack(label, all_weighted.codes, all_weighted.scales, all_weighted.rows, k, {"layer": layer, "corpus": corpus, "role": role, "expert": e, "matrix": matrix, "method": "all_token_weighted"})
                        proof_rows.append(proof)
                        emit(layer, corpus, role, e, matrix, "all_token_weighted", all_weighted, int(x_all_cal.shape[0]), x_hold, hold_window, hold_meta, source, label)
                    hessian_all = eq.hessian_from_inputs(x_all_cal)
                    if not eq.hessian_cholesky_ok(hessian_all):
                        raise RuntimeError(f"{label}: all-token Cholesky failed")
                    all_gptq = eq.gptq(source, all_weighted.scales, hessian_all)
                    proof = _proof_and_pack(label, all_gptq.codes, all_gptq.scales, all_gptq.rows, k, {"layer": layer, "corpus": corpus, "role": role, "expert": e, "matrix": matrix, "method": "all_token_gptq"})
                    proof_rows.append(proof)
                    emit(layer, corpus, role, e, matrix, "all_token_gptq", all_gptq, int(x_all_cal.shape[0]), x_hold, hold_window, hold_meta, source, label)

    # Paired stream comparisons.
    grouped: dict[tuple, dict[str, dict]] = {}
    for row in projection_rows:
        if "per_stream" in row:
            grouped.setdefault((row["layer"], row["corpus"], row["role"], row["expert"], row["matrix"]), {})[row["method"]] = row
    contrasts = [
        ("routed_gptq", "routed_weighted"),
        ("all_token_gptq", "routed_gptq"),
        ("all_token_gptq", "routed_weighted"),
        ("all_token_weighted", "routed_weighted"),
        ("all_token_gptq", "all_token_weighted"),
        ("routed_weighted", "rtn_abs"),
        ("routed_gptq", "rtn_abs"),
    ]
    for key, methods in grouped.items():
        for left, right in contrasts:
            if left not in methods or right not in methods:
                continue
            lrow, rrow = methods[left], methods[right]
            if lrow.get("alias") or rrow.get("alias") or lrow.get("unmeasured") or rrow.get("unmeasured"):
                coverage_rows.append({"layer": key[0], "corpus": key[1], "role": key[2], "expert": key[3], "matrix": key[4], "left": left, "right": right, "resolved": False, "status": "alias_or_unmeasured"})
                continue
            paired = _paired_streams(lrow["per_stream"], rrow["per_stream"])
            if paired is None:
                coverage_rows.append({"layer": key[0], "corpus": key[1], "role": key[2], "expert": key[3], "matrix": key[4], "left": left, "right": right, "resolved": False, "status": "insufficient_streams"})
            else:
                rare = bool(lrow.get("rare") or rrow.get("rare"))
                coverage_rows.append({"layer": key[0], "corpus": key[1], "role": key[2], "expert": key[3], "matrix": key[4], "left": left, "right": right, **paired, "resolved": bool(paired["resolved"] and not rare), "rare": rare})

    summary = {
        "layers": list(LAYERS),
        "selected": {str(layer): SELECTED[layer] for layer in LAYERS},
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "seconds": time.time() - started,
        "proof": proof_rows,
        "projection": projection_rows,
        "fallbacks": fallback_rows,
        "comparisons": coverage_rows,
        "denominators": denominators,
    }
    write_json(out / "results.json", summary)
    write_json(out / "proof.json", proof_rows)
    write_json(out / "fallbacks.json", fallback_rows)
    write_json(out / "denominators.json", denominators)
    _write_summary(out, summary)
    return summary


def _write_summary(out: Path, summary: dict) -> None:
    rows = summary["projection"]
    lines = ["# DC 26B multi-layer routed-GPTQ validation", "", f"seconds: {summary['seconds']:.1f}", ""]
    for corpus in ("en", "rp"):
        lines += [f"## {corpus.upper()}", "", "| layer | role | expert | matrix | method | n_cal | n_held | rel Frobenius | fallback |", "| ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |"]
        for row in rows:
            if row["corpus"] != corpus:
                continue
            rel = row.get("projection", {}).get("relative_frobenius")
            lines.append(
                f"| {row['layer']} | {row['role']} | {row['expert']} | {row['matrix']} | {row['method']} | "
                f"{row['n_calibration']} | {row['n_heldout']} | "
                f"{'' if rel is None else f'{rel:.6f}'} | {row['fallback'] or row.get('status', '')} |"
            )
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "summary.json", {"seconds": summary["seconds"], "rows": len(rows), "proofs": len(summary["proof"]), "fallbacks": len(summary["fallbacks"]), "comparisons": len(summary["comparisons"]), "denominators": summary["denominators"]})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    held = sub.add_parser("heldout")
    held.add_argument("--out", required=True)
    tree = sub.add_parser("build-tree")
    tree.add_argument("--model", default=str(MODEL))
    tree.add_argument("--out", required=True)
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--tree", required=True)
    smoke.add_argument("--out", required=True)
    smoke.add_argument("--max-gpu-gib", type=float, default=28.5)
    cap = sub.add_parser("capture")
    cap.add_argument("--tree", required=True)
    cap.add_argument("--out", required=True)
    cap.add_argument("--calib-en", default=CALIB["en"])
    cap.add_argument("--calib-rp", default=CALIB["rp"])
    cap.add_argument("--max-gpu-gib", type=float, default=28.5)
    quant = sub.add_parser("quantize")
    quant.add_argument("--captures", required=True)
    quant.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "heldout":
        out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
        receipts = {}
        for corpus in ("en", "rp"):
            rows, meta, receipt = build_heldout(corpus)
            torch.save({"rows": rows, "meta": meta}, out / f"{corpus}.pt")
            receipts[corpus] = receipt
        write_json(out / "heldout-receipt.json", receipts)
        print(json.dumps({k: {"rows": v["rows"], "sha256": v["rows_sha256"]} for k, v in receipts.items()}, indent=2))
        return 0
    if args.command == "build-tree":
        from tools.gptq.expert_calibration import build_text_tree_26b
        receipt = build_text_tree_26b(Path(args.model), Path(args.out), 24)
        print(json.dumps(receipt, indent=2))
        return 0
    if args.command == "smoke":
        receipt = capture(Path(args.tree), Path(args.out), smoke=True, max_gpu_gib=args.max_gpu_gib)
        print(json.dumps({"seconds": receipt["seconds"], "peak_gpu_bytes": receipt["peak_gpu_bytes"], "captures": receipt["captures"], "bit_identity": len(receipt["bit_identity"]), "precision": receipt["precision"]}, indent=2))
        return 0
    if args.command == "capture":
        _calib_rows.update({"en": Path(args.calib_en), "rp": Path(args.calib_rp)})
        receipt = capture(Path(args.tree), Path(args.out), smoke=False, max_gpu_gib=args.max_gpu_gib)
        print(json.dumps({"seconds": receipt["seconds"], "peak_gpu_bytes": receipt["peak_gpu_bytes"], "bit_identity": len(receipt["bit_identity"]), "precision": receipt["precision"]}, indent=2))
        return 0
    if args.command == "quantize":
        summary = quantize(Path(args.captures), Path(args.out))
        print(json.dumps({"seconds": summary["seconds"], "rows": len(summary["projection"]), "proofs": len(summary["proof"]), "fallbacks": len(summary["fallbacks"])}, indent=2))
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
