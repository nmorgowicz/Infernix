"""Per-layer whole-model GPTQ solve for the DC 26B-A4B comparison.

``--format`` selects the registered bank format (default ``q4_g64_fp16``; ``q4_g32_fp16`` and
``q5_g64_fp16`` use the same scale search and stock LLM Compressor block solve with that group
size/code width). The layer manifest records the format, group size and bits.

This is the production path after the parent accepted the same-route remedy. Down inputs for BOTH
routed and all-token Hessians are produced by ``wholemodel_producer`` on the GPU in BF16 eager
GeGLU semantics; the solver only casts those BF16 results to float32 to accumulate Hessians. It
never recomputes a down input on the CPU.

``--solver-device cuda`` (default) is the batched GPU engine: it stacks weights as
``[groups, matrices, rows, columns]``, keeps the capture, Hessians, inverses and column loop on the
device, and is the documented production route for the DC 26B (33 min versus 5.1 h on the full
30-layer F64/C_EN cell, peak 9.20 GiB VRAM; paired KL versus the CPU solve is indistinguishable with
every 95% interval including 0). It is not bit-identical to the CPU solve; the equivalence report is
``llama-local-tooling/docs/plans/20261206-dc-26b-gptq-solver-speed.md``.

``--solver-device cpu`` is the explicit exact opt-in: every Hessian, Cholesky and GPTQ column stays
on the host and the result is byte-identical to the stock solve (window uploads are reused,
one_hot/token lists are built once per window for a chunk of experts, GPU->host copies are batched,
Hessian products go into one reusable buffer, and one damped Cholesky inverse is shared by gate/up
and by every expert that shares the all-token gate/up Hessian). It is still the byte-identity
reference and runs ~1.75x faster than the old CPU solver.

Requesting ``cuda`` without a CUDA device fails immediately and names ``--solver-device cpu`` as the
next action; there is no silent fallback. Resume never mixes devices within a cell: a manifest
without a ``solver_device`` field was solved on ``cpu``, and resuming it under the new default
refuses instead of re-solving the layer on another device.

Per layer it writes two atomic expert-bank files (routed fallback and all-token sparse fallback)
plus an immutable manifest of producer/dependency hashes and class counts. Common records are
solved once and shared. No artifact is assembled and nothing is scored here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.convert.gemma4_experts import expert_bank_contract, verify_expert_bank  # noqa: E402
from tools.gptq import expert_quant as eq  # noqa: E402
from tools.gptq import gptq_solver as gs  # noqa: E402
from tools.gptq.wholemodel_capture import shard_dir  # noqa: E402
from tools.gptq.wholemodel_producer import (  # noqa: E402
    ACT,
    down_all,
    producer_sha256,
)

LAYERS = tuple(range(30))
EXPERTS = 128
HIDDEN = 2816
INTERMEDIATE = 704
THRESHOLD_GATE_UP = 2 * HIDDEN
THRESHOLD_DOWN = 2 * INTERMEDIATE
CONTEXT = 512
WINDOWS = 320
DEFAULT_FORMAT = "q4_g64_fp16"
DEFAULT_SOLVER_DEVICE = "cuda"
CPU_EXPERT_CHUNK = 8


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return sha_bytes(data)


def source_tensor(tree: Path, layer: int, role: str) -> torch.Tensor:
    index = json.loads((tree / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    key = f"model.layers.{layer}.experts.{role}"
    if key not in index:
        raise RuntimeError(f"tree is missing {key}")
    with safe_open(str(tree / index[key]), framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def load_layer_capture(capture: Path, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ids = [], []
    for start in range(0, WINDOWS, 20):
        payload = torch.load(shard_dir(capture, layer, start) / "payload.pt", map_location="cpu")
        xs.append(payload["x_all"])
        ids.append(payload["router_ids"])
    x_all = torch.cat(xs, dim=0).contiguous()
    router = torch.cat(ids, dim=0).contiguous()
    if tuple(x_all.shape) != (WINDOWS, CONTEXT, HIDDEN) or x_all.dtype != torch.bfloat16:
        raise RuntimeError(f"layer {layer}: capture x_all shape/dtype")
    if tuple(router.shape) != (WINDOWS, CONTEXT, 8) or router.dtype != torch.int32:
        raise RuntimeError(f"layer {layer}: capture router shape/dtype")
    return x_all, router


def class_of(n: int) -> tuple[str, str]:
    if n == 0:
        return "zero", "zero"
    return ("common" if n >= THRESHOLD_GATE_UP else "sparse",
            "common" if n >= THRESHOLD_DOWN else "sparse")


def _down_routed_rows(x_window: torch.Tensor, gate_up: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """``wholemodel_producer.down_routed`` with the token list already built."""
    x_rows = x_window[tokens]
    fused = F.linear(x_rows, gate_up)
    gate, up = fused.chunk(2, dim=-1)
    return ACT(gate) * up


def all_token_gate_up_stats(x_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hessian = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32)
    importance = torch.zeros(HIDDEN, dtype=torch.float32)
    buffer = torch.empty(HIDDEN, HIDDEN, dtype=torch.float32)
    for window in range(WINDOWS):
        x = x_all[window].to(torch.float32)
        torch.mm(x.t(), x, out=buffer)
        hessian.add_(buffer)
        importance += (x * x).sum(dim=0)
    n = WINDOWS * CONTEXT
    return hessian * (2.0 / n), importance / n


def routed_stats_batch(x_all_gpu, router_gpu, experts, gate_up_gpu, device: str,
                       need_gu: dict[int, bool], need_down: dict[int, bool]):
    """Routed Hessians/importances for a chunk of experts in one window pass.

    Every per-expert accumulation keeps the original window order, per-window product shape and
    summation into the accumulator, so the CPU result is bit-identical to the per-expert loop.
    """
    stats = {}
    for expert in experts:
        stats[expert] = {
            "h_gu": torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32) if need_gu[expert] else None,
            "h_down": torch.zeros(INTERMEDIATE, INTERMEDIATE, dtype=torch.float32) if need_down[expert] else None,
            "imp_gu": torch.zeros(HIDDEN, dtype=torch.float32),
            "imp_down": torch.zeros(INTERMEDIATE, dtype=torch.float32),
            "rows": 0,
            "sizes": [],
            "x_rows": [],
            "down": [],
        }
    for window in range(WINDOWS):
        ids = router_gpu[window]
        x = x_all_gpu[window]
        one_hot = F.one_hot(ids, num_classes=EXPERTS).permute(2, 1, 0)
        for expert in experts:
            tokens = torch.where(one_hot[expert])[1]
            if tokens.numel() == 0:
                continue
            x_rows = x[tokens]
            down = _down_routed_rows(x, gate_up_gpu[expert], tokens)
            entry = stats[expert]
            entry["x_rows"].append(x_rows)
            entry["down"].append(down)
            entry["sizes"].append(int(tokens.numel()))
            entry["rows"] += int(tokens.numel())
    buffer_gu = torch.empty(HIDDEN, HIDDEN, dtype=torch.float32)
    buffer_down = torch.empty(INTERMEDIATE, INTERMEDIATE, dtype=torch.float32)
    for expert in experts:
        entry = stats[expert]
        if entry["rows"] == 0:
            entry["x_rows"] = entry["down"] = entry["sizes"] = None
            continue
        x_cpu = torch.cat(entry["x_rows"], dim=0).to("cpu", torch.float32)
        down_cpu = torch.cat(entry["down"], dim=0).to("cpu", torch.float32)
        entry["x_rows"] = entry["down"] = None
        offset = 0
        for size in entry["sizes"]:
            stop = offset + size
            x_window = x_cpu[offset:stop]
            down_window = down_cpu[offset:stop]
            if entry["h_gu"] is not None:
                torch.mm(x_window.t(), x_window, out=buffer_gu)
                entry["h_gu"].add_(buffer_gu)
            entry["imp_gu"] += (x_window * x_window).sum(dim=0)
            if entry["h_down"] is not None:
                torch.mm(down_window.t(), down_window, out=buffer_down)
                entry["h_down"].add_(buffer_down)
            entry["imp_down"] += (down_window * down_window).sum(dim=0)
            offset = stop
        rows = entry["rows"]
        if entry["h_gu"] is not None:
            entry["h_gu"] *= (2.0 / rows)
        if entry["h_down"] is not None:
            entry["h_down"] *= (2.0 / rows)
        entry["imp_gu"] /= rows
        entry["imp_down"] /= rows
        entry["sizes"] = None
    return stats


def all_token_down_stats(x_all_gpu, gate_up_gpu, device: str):
    hessian = torch.zeros(INTERMEDIATE, INTERMEDIATE, dtype=torch.float32)
    importance = torch.zeros(INTERMEDIATE, dtype=torch.float32)
    down_windows = []
    for window in range(WINDOWS):
        down_windows.append(down_all(x_all_gpu[window], gate_up_gpu))
    down_cpu = torch.cat(down_windows, dim=0).to("cpu", torch.float32)
    down_windows = None
    buffer = torch.empty(INTERMEDIATE, INTERMEDIATE, dtype=torch.float32)
    for window in range(WINDOWS):
        start = window * CONTEXT
        stop = start + CONTEXT
        down_window = down_cpu[start:stop]
        torch.mm(down_window.t(), down_window, out=buffer)
        hessian.add_(buffer)
        importance += (down_window * down_window).sum(dim=0)
    rows = WINDOWS * CONTEXT
    return hessian * (2.0 / rows), importance / rows


def all_token_gate_up_stats_cuda(x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x_flat.to(torch.float32)
    rows = x.shape[0]
    hessian = (2.0 / rows) * (x.t() @ x)
    importance = (x * x).sum(dim=0) / rows
    return hessian, importance


def routed_stats_cuda(x_flat: torch.Tensor, router_flat: torch.Tensor, expert: int,
                      gate_up: torch.Tensor, need_gu: bool, need_down: bool):
    tokens = torch.nonzero(router_flat == expert, as_tuple=False)[:, 0]
    rows = int(tokens.numel())
    x_rows = x_flat[tokens]
    x = x_rows.to(torch.float32)
    hessian_gu = (2.0 / rows) * (x.t() @ x) if need_gu else None
    imp_gu = (x * x).sum(dim=0) / rows
    fused = F.linear(x_rows, gate_up)
    gate, up = fused.chunk(2, dim=-1)
    down = ACT(gate) * up
    d = down.to(torch.float32)
    hessian_down = (2.0 / rows) * (d.t() @ d) if need_down else None
    imp_down = (d * d).sum(dim=0) / rows
    return hessian_gu, hessian_down, imp_gu, imp_down, rows


def all_token_down_stats_cuda(x_flat: torch.Tensor, gate_up: torch.Tensor):
    down = down_all(x_flat, gate_up)
    d = down.to(torch.float32)
    rows = d.shape[0]
    return (2.0 / rows) * (d.t() @ d), (d * d).sum(dim=0) / rows


def _chunked(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _rss_bytes() -> int | None:
    try:
        import psutil
    except Exception:
        return None
    try:
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def _gpu_chunk(rows: int, columns: int, budget_bytes: int, matrices_per_item: int = 1) -> int:
    per_matrix = rows * columns * 4
    budget = max(1, min(int(6 * (1 << 30)), int(budget_bytes * 0.30)))
    return max(1, budget // max(1, per_matrix * matrices_per_item))


def pack_record(contract, gate_q, up_q, down_q) -> bytes:
    gate, _, _ = eq.pack_matrix(
        INTERMEDIATE, HIDDEN, gate_q.codes, gate_q.scales, format=contract.format,
        allow_coarse=True,
    )
    up, _, _ = eq.pack_matrix(
        INTERMEDIATE, HIDDEN, up_q.codes, up_q.scales, format=contract.format,
        allow_coarse=True,
    )
    down, _, _ = eq.pack_matrix(
        HIDDEN, INTERMEDIATE, down_q.codes, down_q.scales, format=contract.down_format
    )
    record = bytearray(contract.record_bytes)
    record[contract.gate_offset : contract.gate_offset + len(gate)] = gate
    record[contract.up_offset : contract.up_offset + len(up)] = up
    record[contract.down_offset : contract.down_offset + len(down)] = down
    return bytes(record)


def word_hash(q) -> str:
    """Digest of the exact logical codes/scales the solver produced for one matrix."""
    digest = hashlib.sha256()
    digest.update(q.codes.detach().to(torch.int8).cpu().contiguous().numpy().tobytes())
    digest.update(q.scales.detach().to(torch.float16).cpu().contiguous().numpy().tobytes())
    digest.update(str(tuple(q.codes.shape)).encode())
    return digest.hexdigest()


def _store_expert(contract, bank_r, bank_a, expert, gate_r, up_r, down_r,
                  gate_a, up_a, down_a, word_hashes, solves) -> None:
    record_r = pack_record(contract, gate_r, up_r, down_r)
    record_a = pack_record(contract, gate_a, up_a, down_a)
    word_hashes["routed"][str(expert)] = {
        "gate": word_hash(gate_r), "up": word_hash(up_r), "down": word_hash(down_r)
    }
    word_hashes["alltoken"][str(expert)] = {
        "gate": word_hash(gate_a), "up": word_hash(up_a), "down": word_hash(down_a)
    }
    offset = contract.record_offset(expert)
    bank_r[offset : offset + contract.record_bytes] = record_r
    bank_a[offset : offset + contract.record_bytes] = record_a
    if record_r == record_a:
        solves["shared_records"] += 1
    else:
        solves["arm_records"] += 1


# --------------------------------------------------------------------------------------
# CPU orchestration


def _solve_experts_cpu(layer, x_all, x_all_gpu, router_gpu, counts, gate_up, down,
                       contract, rtn, weighted, rtn_down, weighted_down,
                       gu_all, gu_prepared, solves, fallbacks, word_hashes,
                       bank_r, bank_a, device: str = "cuda"):
    for chunk in _chunked(range(EXPERTS), CPU_EXPERT_CHUNK):
        gate_up_gpu = {
            expert: gate_up[expert].to(device, torch.bfloat16) for expert in chunk
        }
        experts = [expert for expert in chunk if counts[expert] > 0]
        need_gu = {expert: counts[expert] >= THRESHOLD_GATE_UP for expert in experts}
        need_down = {expert: counts[expert] >= THRESHOLD_DOWN for expert in experts}
        stats = routed_stats_batch(
            x_all_gpu, router_gpu, experts, gate_up_gpu, device, need_gu, need_down
        )
        for expert in chunk:
            n = counts[expert]
            gate_up_e = gate_up[expert]
            gate = gate_up_e[:INTERMEDIATE].to(torch.float32)
            up = gate_up_e[INTERMEDIATE:].to(torch.float32)
            down_e = down[expert].to(torch.float32)
            entry = stats.get(expert)
            if n == 0:
                rtn_gate = rtn(gate)
                rtn_up = rtn(up)
                rtn_down_q = rtn_down(down_e)
                gate_r = up_r = down_r = None
                gate_r, up_r, down_r = rtn_gate, rtn_up, rtn_down_q
                down_h_all, down_imp_all = all_token_down_stats(
                    x_all_gpu, gate_up_gpu[expert], device
                )
                gate_a, up_a = weighted(gate, gu_all[1]), weighted(up, gu_all[1])
                down_a = weighted_down(down_e, down_imp_all)
                solves["weighted_searches"] += 3
                gate_a, up_a = _solve_pair_or_fallback(
                    gate, gate_a, up, up_a, gu_all[0], gu_prepared, WINDOWS * CONTEXT,
                    fallbacks, f"L{layer}E{expert}/gate/all", f"L{layer}E{expert}/up/all",
                )
                down_prepared = gs.prepare_hessian(down_h_all)
                down_a = _solve_single_or_fallback(
                    down_e, down_a, down_h_all, down_prepared, WINDOWS * CONTEXT,
                    fallbacks, f"L{layer}E{expert}/down/all",
                )
                solves["gptq_gate_up"] += 2
                solves["gptq_down"] += 1
            else:
                rows = entry["rows"]
                if rows != n:
                    raise RuntimeError(f"layer {layer} expert {expert}: rows {rows} != counts {n}")
                imp_gu = entry["imp_gu"]
                imp_down = entry["imp_down"]
                wg = weighted(gate, imp_gu)
                wu = weighted(up, imp_gu)
                wd = weighted_down(down_e, imp_down)
                solves["weighted_searches"] += 3
                if n >= THRESHOLD_GATE_UP:
                    prepared = gs.prepare_hessian(entry["h_gu"])
                    gate_r, up_r = _solve_pair_or_fallback(
                        gate, wg, up, wu, entry["h_gu"], prepared, n, fallbacks,
                        f"L{layer}E{expert}/gate", f"L{layer}E{expert}/up",
                    )
                    solves["gptq_gate_up"] += 2
                else:
                    gate_r, up_r = wg, wu
                if n >= THRESHOLD_DOWN:
                    down_r = _solve_single_or_fallback(
                        down_e, wd, entry["h_down"], gs.prepare_hessian(entry["h_down"]),
                        n, fallbacks, f"L{layer}E{expert}/down",
                    )
                    solves["gptq_down"] += 1
                else:
                    down_r = wd
                if n < THRESHOLD_GATE_UP:
                    gate_a, up_a = _solve_pair_or_fallback(
                        gate, weighted(gate, gu_all[1]), up, weighted(up, gu_all[1]),
                        gu_all[0], gu_prepared, WINDOWS * CONTEXT, fallbacks,
                        f"L{layer}E{expert}/gate/all", f"L{layer}E{expert}/up/all",
                    )
                    solves["gptq_gate_up"] += 2
                    solves["weighted_searches"] += 2
                else:
                    gate_a, up_a = gate_r, up_r
                    solves["shared_records"] += 2
                if n < THRESHOLD_DOWN:
                    h_all, imp_all = all_token_down_stats(
                        x_all_gpu, gate_up_gpu[expert], device
                    )
                    down_a = _solve_single_or_fallback(
                        down_e, weighted_down(down_e, imp_all), h_all,
                        gs.prepare_hessian(h_all), WINDOWS * CONTEXT, fallbacks,
                        f"L{layer}E{expert}/down/all",
                    )
                    solves["gptq_down"] += 1
                    solves["weighted_searches"] += 1
                else:
                    down_a = down_r
                    solves["shared_records"] += 1
            _store_expert(contract, bank_r, bank_a, expert, gate_r, up_r, down_r,
                          gate_a, up_a, down_a, word_hashes, solves)
        gate_up_gpu = {}
    return


def _solve_pair_or_fallback(gate, gate_w, up, up_w, hessian, prepared, n, fallbacks,
                            gate_label, up_label):
    if prepared is None or not prepared.ok:
        fallbacks.append({"matrix": gate_label, "n": n, "reason": "cholesky_failed"})
        fallbacks.append({"matrix": up_label, "n": n, "reason": "cholesky_failed"})
        return (eq.fallback_to_weighted(gate_w, "cholesky_failed", n),
                eq.fallback_to_weighted(up_w, "cholesky_failed", n))
    gate_q, up_q = gs.solve_cpu(
        [gate, up], [gate_w.scales, up_w.scales], hessian,
        format=gate_w.format, prepared=prepared,
    )[:2]
    return gate_q, up_q


def _solve_single_or_fallback(weight, weighted_q, hessian, prepared, n, fallbacks, label):
    if prepared is None or not prepared.ok:
        fallbacks.append({"matrix": label, "n": n, "reason": "cholesky_failed"})
        return eq.fallback_to_weighted(weighted_q, "cholesky_failed", n)
    return gs.solve_cpu(
        [weight], [weighted_q.scales], hessian, format=weighted_q.format, prepared=prepared,
    )[0]


# --------------------------------------------------------------------------------------
# CUDA orchestration


def _budget_bytes(cap_gib: float) -> int:
    free, total = torch.cuda.mem_get_info()
    cap = int(cap_gib * (1 << 30))
    budget = min(cap, int(free * 0.85), int(total * 0.85))
    if budget < (2 << 30):
        raise RuntimeError(f"--gpu-cap-gib {cap_gib}: only {budget / (1 << 30):.2f} GiB usable")
    return budget


def _solve_experts_cuda(layer, x_all, router, counts, gate_up, down, contract,
                        weighted, weighted_down, budget_bytes, solves, fallbacks,
                        word_hashes, bank_r, bank_a, device: str = "cuda"):
    x_all_gpu = x_all.to(device, torch.bfloat16)
    gate_up_gpu = gate_up.to(device, torch.bfloat16)
    fixed = x_all_gpu.numel() * x_all_gpu.element_size() + gate_up_gpu.numel() * gate_up_gpu.element_size()
    if fixed + (1 << 30) > budget_bytes:
        raise RuntimeError(
            f"layer {layer}: fixed cuda residency {fixed / (1 << 30):.2f} GiB exceeds "
            f"the --gpu-cap-gib budget"
        )
    router_flat = router.to(device, torch.int64).reshape(-1, 8)
    x_flat = x_all_gpu.reshape(-1, HIDDEN)

    gu_all = None
    gu_prepared = None
    if any(n < THRESHOLD_GATE_UP for n in counts):
        hessian, importance = all_token_gate_up_stats_cuda(x_flat)
        gu_all = (hessian, importance.to("cpu"))
        gu_prepared = gs.prepare_hessian(hessian)

    hgu: dict[int, torch.Tensor] = {}
    hdn: dict[int, torch.Tensor] = {}
    impgu: dict[int, torch.Tensor] = {}
    impdn: dict[int, torch.Tensor] = {}
    for expert in range(EXPERTS):
        n = counts[expert]
        if n == 0:
            continue
        hessian_gu, hessian_down, importance_gu, importance_down, rows = routed_stats_cuda(
            x_flat, router_flat, expert, gate_up_gpu[expert],
            n >= THRESHOLD_GATE_UP, n >= THRESHOLD_DOWN,
        )
        if rows != n:
            raise RuntimeError(f"layer {layer} expert {expert}: rows {rows} != counts {n}")
        if hessian_gu is not None:
            hgu[expert] = hessian_gu
        if hessian_down is not None:
            hdn[expert] = hessian_down
        impgu[expert] = importance_gu.to("cpu")
        impdn[expert] = importance_down.to("cpu")

    # Scale search and routed weighted controls stay on the CPU (same scalars as the CPU path).
    wgu: dict[int, tuple] = {}
    wdn: dict[int, object] = {}
    for expert in range(EXPERTS):
        n = counts[expert]
        gate = gate_up[expert, :INTERMEDIATE].to(torch.float32)
        up = gate_up[expert, INTERMEDIATE:].to(torch.float32)
        down_e = down[expert].to(torch.float32)
        if n == 0:
            wgu[expert] = (weighted(gate, gu_all[1]), weighted(up, gu_all[1]))
            wdn[expert] = None
            continue
        wgu[expert] = (weighted(gate, impgu[expert]), weighted(up, impgu[expert]))
        wdn[expert] = weighted_down(down_e, impdn[expert])
    wga = {}
    for expert in range(EXPERTS):
        if counts[expert] < THRESHOLD_GATE_UP:
            gate = gate_up[expert, :INTERMEDIATE].to(torch.float32)
            up = gate_up[expert, INTERMEDIATE:].to(torch.float32)
            wga[expert] = (weighted(gate, gu_all[1]), weighted(up, gu_all[1]))
    solves["weighted_searches"] += 3 * EXPERTS
    for expert, n in enumerate(counts):
        if 0 < n < THRESHOLD_GATE_UP:
            solves["weighted_searches"] += 2
        if 0 < n < THRESHOLD_DOWN:
            solves["weighted_searches"] += 1

    spec_gate = eq.expert_format(contract.format, allow_coarse=True)
    spec_down = eq.expert_format(contract.down_format)
    records = {expert: {} for expert in range(EXPERTS)}

    def _fallback_pair(expert, n, all_token: bool = False):
        wg, wu = (wga[expert] if all_token else wgu[expert])
        suffix = "/all" if all_token else ""
        fallbacks.append({"matrix": f"L{layer}E{expert}/gate{suffix}", "n": n, "reason": "cholesky_failed"})
        fallbacks.append({"matrix": f"L{layer}E{expert}/up{suffix}", "n": n, "reason": "cholesky_failed"})
        return (eq.fallback_to_weighted(wg, "cholesky_failed", n),
                eq.fallback_to_weighted(wu, "cholesky_failed", n))

    # Routed gate/up (each expert has its own all-routed Hessian).
    common_gu = [expert for expert in range(EXPERTS) if counts[expert] >= THRESHOLD_GATE_UP]
    chunk = min(16, _gpu_chunk(INTERMEDIATE, HIDDEN, budget_bytes, 2))
    for block in _chunked(common_gu, chunk):
        prepared = gs.prepare_hessians_cuda(torch.stack([hgu[expert] for expert in block]))
        ok = [index for index, item in enumerate(prepared) if item.ok]
        for index, expert in enumerate(block):
            if not prepared[index].ok:
                gate_q, up_q = _fallback_pair(expert, counts[expert])
                records[expert]["gate_r"] = gate_q
                records[expert]["up_r"] = up_q
                solves["gptq_gate_up"] += 2
        if not ok:
            continue
        selected = [block[index] for index in ok]
        chosen = [prepared[index] for index in ok]
        weights = gate_up[selected].to(device, torch.float32).reshape(
            len(selected), 2, INTERMEDIATE, HIDDEN
        )
        scales = torch.stack([
            torch.stack([wgu[expert][0].scales, wgu[expert][1].scales], dim=0)
            for expert in selected
        ]).to(device, torch.float32)
        hinv = torch.stack([item.hinv for item in chosen])
        dead = torch.stack([item.dead for item in chosen])
        solved, losses = gs.solve_cuda(weights, scales, hinv, dead, format=contract.format)
        for row, expert in enumerate(selected):
            records[expert]["gate_r"] = gs.finish_cuda(
                solved[row, 0], scales[row, 0], spec_gate, float(losses[row, 0].sum())
            )
            records[expert]["up_r"] = gs.finish_cuda(
                solved[row, 1], scales[row, 1], spec_gate, float(losses[row, 1].sum())
            )
        solves["gptq_gate_up"] += 2 * len(selected)

    # All-token gate/up: every sparse/zero expert shares one Hessian, so one column loop.
    alltoken_gu = [expert for expert in range(EXPERTS) if counts[expert] < THRESHOLD_GATE_UP]
    if alltoken_gu:
        if gu_prepared is None or not gu_prepared.ok:
            for expert in alltoken_gu:
                gate_q, up_q = _fallback_pair(expert, WINDOWS * CONTEXT, all_token=True)
                records[expert]["gate_a"] = gate_q
                records[expert]["up_a"] = up_q
            solves["gptq_gate_up"] += 2 * len(alltoken_gu)
        else:
            chunk_matrices = min(64, _gpu_chunk(INTERMEDIATE, HIDDEN, budget_bytes))
            for block in _chunked(alltoken_gu, max(1, chunk_matrices // 2)):
                weights = gate_up[block].to(device, torch.float32).reshape(
                    len(block), 2, INTERMEDIATE, HIDDEN
                )
                scales = torch.stack([
                    torch.stack([wga[expert][0].scales, wga[expert][1].scales], dim=0)
                    for expert in block
                ]).to(device, torch.float32)
                hinv = gu_prepared.hinv.unsqueeze(0)
                dead = gu_prepared.dead.unsqueeze(0)
                matrices = len(block) * 2
                weights = weights.reshape(1, matrices, INTERMEDIATE, HIDDEN)
                scales = scales.reshape(1, matrices, INTERMEDIATE, HIDDEN // spec_gate.group_size)
                solved, losses = gs.solve_cuda(
                    weights, scales, hinv, dead, format=contract.format,
                )
                for row, expert in enumerate(block):
                    records[expert]["gate_a"] = gs.finish_cuda(
                        solved[0, row * 2], scales[0, row * 2], spec_gate,
                        float(losses[0, row * 2].sum()),
                    )
                    records[expert]["up_a"] = gs.finish_cuda(
                        solved[0, row * 2 + 1], scales[0, row * 2 + 1], spec_gate,
                        float(losses[0, row * 2 + 1].sum()),
                    )
            solves["gptq_gate_up"] += 2 * len(alltoken_gu)

    # Routed down (n >= 2K); solved for the common experts and the routed-sparse down records.
    common_down = [expert for expert in range(EXPERTS) if counts[expert] >= THRESHOLD_DOWN]
    chunk = _gpu_chunk(HIDDEN, INTERMEDIATE, budget_bytes)
    for block in _chunked(common_down, chunk):
        prepared = gs.prepare_hessians_cuda(torch.stack([hdn[expert] for expert in block]))
        ok = [index for index, item in enumerate(prepared) if item.ok]
        for index, expert in enumerate(block):
            if not prepared[index].ok:
                fallbacks.append({"matrix": f"L{layer}E{expert}/down", "n": counts[expert],
                                  "reason": "cholesky_failed"})
                records[expert]["down_r"] = eq.fallback_to_weighted(
                    wdn[expert], "cholesky_failed", counts[expert]
                )
                solves["gptq_down"] += 1
        if not ok:
            continue
        selected = [block[index] for index in ok]
        chosen = [prepared[index] for index in ok]
        weights = down[selected].to(device, torch.float32).unsqueeze(1)
        scales = torch.stack([wdn[expert].scales for expert in selected]).unsqueeze(1).to(
            device, torch.float32
        )
        hinv = torch.stack([item.hinv for item in chosen])
        dead = torch.stack([item.dead for item in chosen])
        solved, losses = gs.solve_cuda(weights, scales, hinv, dead, format=contract.down_format)
        for row, expert in enumerate(selected):
            records[expert]["down_r"] = gs.finish_cuda(
                solved[row, 0], scales[row, 0], spec_down, float(losses[row, 0].sum())
            )
        solves["gptq_down"] += len(selected)

    # All-token down for down-sparse and zero experts (a different Hessian per expert).
    alltoken_down = [expert for expert in range(EXPERTS) if counts[expert] < THRESHOLD_DOWN]
    chunk = _gpu_chunk(HIDDEN, INTERMEDIATE, budget_bytes)
    for expert in alltoken_down:
        hessian, importance = all_token_down_stats_cuda(x_flat, gate_up_gpu[expert])
        down_e = down[expert].to(torch.float32)
        weighted_down_q = weighted_down(down_e, importance.to("cpu"))
        prepared = gs.prepare_hessian(hessian)
        if not prepared.ok:
            fallbacks.append({"matrix": f"L{layer}E{expert}/down/all", "n": WINDOWS * CONTEXT,
                              "reason": "cholesky_failed"})
            records[expert]["down_a"] = eq.fallback_to_weighted(
                weighted_down_q, "cholesky_failed", WINDOWS * CONTEXT
            )
            continue
        # Small matrix but a 2816x2816 Hessian; solve one expert at a time.
        weights = down_e.to(device, torch.float32).reshape(1, 1, HIDDEN, INTERMEDIATE)
        scales = weighted_down_q.scales.unsqueeze(0).unsqueeze(0).to(device, torch.float32)
        hinv = prepared.hinv.unsqueeze(0)
        dead = prepared.dead.unsqueeze(0)
        solved, losses = gs.solve_cuda(weights, scales, hinv, dead, format=contract.down_format)
        records[expert]["down_a"] = gs.finish_cuda(
            solved[0, 0], scales[0, 0], spec_down, float(losses[0, 0].sum())
        )
        solves["gptq_down"] += 1

    # Assemble the two arms exactly like the CPU branch.
    for expert in range(EXPERTS):
        n = counts[expert]
        gate = gate_up[expert, :INTERMEDIATE].to(torch.float32)
        up = gate_up[expert, INTERMEDIATE:].to(torch.float32)
        down_e = down[expert].to(torch.float32)
        entry = records[expert]
        if n == 0:
            gate_r = eq.quantize_rtn_abs(gate, format=contract.format, allow_coarse=True)
            up_r = eq.quantize_rtn_abs(up, format=contract.format, allow_coarse=True)
            down_r = eq.quantize_rtn_abs(down_e, format=contract.down_format)
            gate_a, up_a = entry["gate_a"], entry["up_a"]
            down_a = entry["down_a"]
        else:
            wg, wu = wgu[expert]
            gate_r = entry.get("gate_r", wg)
            up_r = entry.get("up_r", wu)
            down_r = entry.get("down_r", wdn[expert])
            if n < THRESHOLD_GATE_UP:
                gate_a, up_a = entry["gate_a"], entry["up_a"]
                solves["shared_records"] += 0
            else:
                gate_a, up_a = gate_r, up_r
                solves["shared_records"] += 2
            if n < THRESHOLD_DOWN:
                down_a = entry["down_a"]
            else:
                down_a = down_r
                solves["shared_records"] += 1
        _store_expert(contract, bank_r, bank_a, expert, gate_r, up_r, down_r,
                      gate_a, up_a, down_a, word_hashes, solves)
    return


def solve_layer(
    layer: int,
    tree: Path,
    capture: Path,
    out: Path,
    results: Path,
    expected_counts: list[int],
    proof_sha: str,
    producer: str,
    driver_sha: str,
    expert_quant_sha: str,
    gemma4_experts_sha: str,
    threads: int,
    gpu_cap_gib: float,
    format: str = DEFAULT_FORMAT,
    down_format: str | None = None,
    solver_device: str = DEFAULT_SOLVER_DEVICE,
    device: str = "cuda",
) -> dict:
    torch.set_num_threads(threads)
    if solver_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "--solver-device cuda (the default) needs a CUDA device; "
                "pass --solver-device cpu for the exact, byte-identical route"
            )
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    contract = expert_bank_contract(
        format, (EXPERTS, HIDDEN, INTERMEDIATE), down_format
    )

    def rtn(weight):
        return eq.quantize_rtn_abs(weight, format=contract.format, allow_coarse=True)

    def weighted(weight, importance):
        return eq.weighted_rtn(
            weight, importance, format=contract.format, allow_coarse=True
        )

    def rtn_down(weight):
        return eq.quantize_rtn_abs(weight, format=contract.down_format)

    def weighted_down(weight, importance):
        return eq.weighted_rtn(weight, importance, format=contract.down_format)

    x_all, router = load_layer_capture(capture, layer)
    counts = torch.bincount(router.flatten().to(torch.int64), minlength=EXPERTS).tolist()
    if counts != expected_counts:
        raise RuntimeError(f"layer {layer}: capture counts differ from class-counts receipt")
    gate_up = source_tensor(tree, layer, "gate_up_proj")
    down = source_tensor(tree, layer, "down_proj")
    if tuple(gate_up.shape) != (EXPERTS, 2 * INTERMEDIATE, HIDDEN) or tuple(down.shape) != (EXPERTS, HIDDEN, INTERMEDIATE):
        raise RuntimeError(f"layer {layer}: source shape")
    bank_r = bytearray(contract.layer_bytes)
    bank_a = bytearray(contract.layer_bytes)
    solves = {"gptq_gate_up": 0, "gptq_down": 0, "weighted_searches": 0, "shared_records": 0, "arm_records": 0}
    fallbacks: list[dict] = []
    word_hashes = {"routed": {}, "alltoken": {}}
    class_counts = {"gate_up": {"common": 0, "sparse": 0, "zero": 0}, "down": {"common": 0, "sparse": 0, "zero": 0}}
    for expert, n in enumerate(counts):
        gu_class, down_class = class_of(n)
        class_counts["gate_up"][gu_class] += 1
        class_counts["down"][down_class] += 1
    if solver_device == "cuda":
        budget = _budget_bytes(gpu_cap_gib)
        _solve_experts_cuda(
            layer, x_all, router, counts, gate_up, down, contract,
            weighted, weighted_down, budget, solves, fallbacks, word_hashes, bank_r, bank_a,
        )
    else:
        gu_all = None
        gu_prepared = None
        if any(n < THRESHOLD_GATE_UP for n in counts):
            gu_all = all_token_gate_up_stats(x_all)
            gu_prepared = gs.prepare_hessian(gu_all[0])
        x_all_gpu = x_all.to(device, torch.bfloat16)
        router_gpu = router.to(device, torch.int64)
        _solve_experts_cpu(
            layer, x_all, x_all_gpu, router_gpu, counts, gate_up, down, contract,
            rtn, weighted, rtn_down, weighted_down, gu_all, gu_prepared,
            solves, fallbacks, word_hashes, bank_r, bank_a, device,
        )
        del x_all_gpu, router_gpu
    if solver_device == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated())
    else:
        peak_vram = None
    verify_expert_bank(bytes(bank_r), contract)
    verify_expert_bank(bytes(bank_a), contract)
    routed_dir = out / "routed"
    alltoken_dir = out / "alltoken"
    routed_path = routed_dir / f"layer-{layer:02d}.bin"
    alltoken_path = alltoken_dir / f"layer-{layer:02d}.bin"
    routed_sha = atomic_write(routed_path, bytes(bank_r))
    alltoken_sha = atomic_write(alltoken_path, bytes(bank_a))
    shards = []
    for start in range(0, WINDOWS, 20):
        directory = shard_dir(capture, layer, start)
        shards.append({"start": start, "payload_sha256": read_json(directory / "manifest.json")["payload_sha256"]})
    manifest = {
        "schema": "dc26b-gptq-wholemodel-layer/1",
        "layer": layer,
        "format": contract.format,
        "group_size": contract.group_size,
        "bits": contract.bits,
        "down_format": contract.down_format,
        "down_group_size": contract.down_group_size,
        "down_bits": contract.down_bits,
        "producer_sha256": producer,
        "proof_sha256": proof_sha,
        "driver_sha256": driver_sha,
        "expert_quant_sha256": expert_quant_sha,
        "gemma4_experts_sha256": gemma4_experts_sha,
        "solver_device": solver_device,
        "tree_config_sha256": sha_file(tree / "config.json"),
        "tree_index_sha256": sha_file(tree / "model.safetensors.index.json"),
        "solver_sha256": sha_file(Path(__file__).resolve().parent / "gptq_solver.py"),
        "capture_shards": shards,
        "counts": counts,
        "class_counts": class_counts,
        "banks": {
            "routed": {"path": str(routed_path), "sha256": routed_sha, "bytes": len(bank_r)},
            "alltoken": {"path": str(alltoken_path), "sha256": alltoken_sha, "bytes": len(bank_a)},
        },
        "solves": solves,
        "fallbacks": fallbacks,
        "words": word_hashes,
        "seconds": time.time() - started,
        "peak_vram_bytes": peak_vram,
        "rss_bytes": _rss_bytes(),
        "complete": True,
    }
    manifest_path = out / f"layer-{layer:02d}.json"
    write_json(manifest_path, manifest)
    return manifest


def validate_layer(
    out: Path,
    layer: int,
    producer: str,
    proof_sha: str,
    driver_sha: str,
    expert_quant_sha: str,
    gemma4_experts_sha: str,
    format: str = DEFAULT_FORMAT,
    down_format: str | None = None,
    solver_device: str = DEFAULT_SOLVER_DEVICE,
) -> dict | None:
    manifest_path = out / f"layer-{layer:02d}.json"
    if not manifest_path.exists():
        return None
    manifest = read_json(manifest_path)
    if manifest.get("complete") is not True:
        return None
    expected_down = format if down_format is None else down_format
    if (manifest.get("format", DEFAULT_FORMAT) != format or
            manifest.get("down_format", manifest.get("format", DEFAULT_FORMAT)) != expected_down):
        return None
    if manifest.get("solver_device", "cpu") != solver_device:
        return None
    for key, value in (("producer_sha256", producer), ("proof_sha256", proof_sha), ("driver_sha256", driver_sha), ("expert_quant_sha256", expert_quant_sha), ("gemma4_experts_sha256", gemma4_experts_sha)):
        if manifest.get(key) != value:
            return None
    for arm in ("routed", "alltoken"):
        entry = manifest["banks"][arm]
        path = Path(entry["path"])
        if not path.exists() or path.stat().st_size != entry["bytes"] or sha_file(path) != entry["sha256"]:
            return None
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--layers", default="0-29", help="inclusive layer range, e.g. 0-29")
    parser.add_argument("--gpu-cap-gib", type=float, default=28.5)
    parser.add_argument(
        "--solver-device",
        choices=("cpu", "cuda"),
        default=DEFAULT_SOLVER_DEVICE,
        help="cuda (default) is the batched GPU engine; cpu is the explicit exact route and stays "
             "byte-identical to the stock solve",
    )
    parser.add_argument(
        "--format",
        choices=eq.ALL_BANK_FORMAT_NAMES,
        default=DEFAULT_FORMAT,
        help="expert-bank gate/up format (bits and group size encoded in the name; default q4_g64_fp16)",
    )
    parser.add_argument(
        "--down-format",
        choices=eq.BANK_FORMAT_NAMES,
        default=None,
        help="expert-bank down format (default: --format); coarse groups are refused for down",
    )
    args = parser.parse_args(argv)
    if args.solver_device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "--solver-device cuda (the default) needs a CUDA device; "
            "pass --solver-device cpu for the exact, byte-identical route"
        )

    proof = read_json(args.proof)
    if proof.get("producer") != producer_sha256():
        raise RuntimeError("producer-proof producer hash does not match the production module")
    if proof["routed"]["literal_gate_1e-3_ok"] is not True or proof["all_token_off_distribution"]["literal_gate_1e-3_ok"] is not True or proof.get("all_finite") is not True:
        raise RuntimeError("producer proof did not meet the literal gate")
    classes = read_json(args.classes)
    expected = {int(item["layer"]): item["counts"] for item in classes["layers"]}
    start_layer, end_layer = (int(value) for value in args.layers.split("-"))
    producer = producer_sha256()
    driver_sha = sha_file(Path(__file__).resolve())
    expert_quant_sha = sha_file(ROOT / "tools/gptq/expert_quant.py")
    gemma4_experts_sha = sha_file(ROOT / "tools/convert/gemma4_experts.py")
    proof_sha = sha_file(args.proof)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    first = None
    for layer in range(start_layer, end_layer + 1):
        manifest_path = args.out / f"layer-{layer:02d}.json"
        if manifest_path.exists():
            existing_manifest = read_json(manifest_path)
            if existing_manifest.get("complete") is True:
                solved_on = existing_manifest.get("solver_device", "cpu")
                if solved_on != args.solver_device:
                    raise SystemExit(
                        f"layer {layer}: this run was solved with --solver-device {solved_on} "
                        f"(a manifest without solver_device means cpu) and cannot resume on "
                        f"{args.solver_device}; pass --solver-device {solved_on}. Devices are "
                        f"never mixed within a cell"
                    )
        existing = validate_layer(
            args.out, layer, producer, proof_sha, driver_sha, expert_quant_sha,
            gemma4_experts_sha, args.format, args.down_format, args.solver_device,
        )
        if existing is not None:
            results.append({"layer": layer, "reused": True, "seconds": existing.get("seconds"), "banks": existing["banks"]})
            print(f"layer {layer}: reused", flush=True)
            continue
        manifest = solve_layer(
            layer, args.tree, args.capture, args.out, args.results, expected[layer], proof_sha,
            producer, driver_sha, expert_quant_sha, gemma4_experts_sha, args.threads, args.gpu_cap_gib,
            args.format, args.down_format, args.solver_device,
        )
        results.append({"layer": layer, "reused": False, "seconds": manifest["seconds"], "banks": manifest["banks"]})
        print(f"layer {layer}: {manifest['seconds']:.1f}s", flush=True)
        if first is None:
            first = manifest
            disk = __import__("shutil").disk_usage(args.out)
            receipt = {
                "schema": "dc26b-gptq-wholemodel-first-layer/1",
                "layer": layer,
                "format": manifest["format"],
                "solver_device": manifest["solver_device"],
                "seconds": manifest["seconds"],
                "banks": manifest["banks"],
                "class_counts": manifest["class_counts"],
                "solves": manifest["solves"],
                "peak_vram_bytes": manifest["peak_vram_bytes"],
                "rss_bytes": manifest["rss_bytes"],
                "disk_free_bytes": int(disk.free),
                "projected_total_seconds": manifest["seconds"] * 30,
                "projected_total_bank_bytes": 2 * manifest["banks"]["routed"]["bytes"] * 30,
            }
            write_json(args.results / "solve-first-layer.json", receipt)
            print(json.dumps(receipt, indent=2), flush=True)
    summary = {
        "schema": "dc26b-gptq-wholemodel-solve/1",
        "format": args.format,
        "down_format": args.down_format,
        "solver_device": args.solver_device,
        "layers": results,
        "producer_sha256": producer,
        "proof_sha256": proof_sha,
        "driver_sha256": driver_sha,
        "expert_quant_sha256": expert_quant_sha,
        "gemma4_experts_sha256": gemma4_experts_sha,
        "first_layer": first,
        "complete": len(results) == (end_layer - start_layer + 1),
    }
    write_json(args.results / "solve-summary.json", summary)
    print(json.dumps({"layers": len(results), "complete": summary["complete"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
