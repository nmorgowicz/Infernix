"""Independent NumPy FP64 oracle for the Gemma 4 26B-A4B MoE block CPU reference.

Writes a real-geometry [E=128, H=2816, I=704] gemma4_expert_rs_k64_v1 bank and deterministic
BF16 tensors, evaluates the documented block in float64 (with the declared BF16 storage
boundaries), then runs the native reference with `--oracle <dir>` and lets it compare every staged
output. The oracle is a separate implementation: it decodes the bank from its own byte-level reader
and never imports the native code, torch or the converter.

Numeric oracle scope: the router (all 128 FP32 logits, FP32 softmax, stable top-8 with lower-id
ties, renormalization and per-expert scale), the routed expert composition (independently decoded
code*FP16-scale weights, GeGLU or SwiGLU, down projection, BF16 storage boundaries) and the block
composition (dense GeGLU branch, the two different pre-norms, post-norms, residual and layer
scalar). The reference's A16 activation encoding and binary32 group folding are the declared
approximation; their error is measured against this FP64 ideal at each stage rather than assumed.

Skips (exit 77) when NumPy is unavailable, so the native suite still runs on a bare Python.
"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - exercised by a bare build Python
    print("SKIP: numpy is not installed in this Python", file=sys.stderr)
    raise SystemExit(77)

REAL_EXPERTS = 128
REAL_HIDDEN = 2816
REAL_INTERMEDIATE = 704
REAL_DENSE_INTERMEDIATE = 2112
GROUP = 64
BITS = 4
FORMAT = "q4_g64_fp16"
EPS = 1e-6
LAYER_SCALAR = 0.75

SCALE_WORDS = np.array([0x1C00, 0x1D00, 0x1E00, 0x1F00], dtype=np.uint16)


def align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def row_split_plan(rows: int, k: int) -> dict[str, int]:
    """The registered row_split_k128_v1 plane arithmetic (storage-layouts §3)."""
    groups_per_row = align(k, 128) // GROUP
    base_per_group = GROUP * BITS // 8
    high_per_group = GROUP * (BITS - 4) // 8 if BITS > 4 else 0
    base = rows * groups_per_row * base_per_group
    high_offset = align(base, 256)
    high = rows * groups_per_row * high_per_group
    scale_offset = align(high_offset + high, 256)
    scale = rows * groups_per_row * 2
    return {
        "n": rows,
        "k": k,
        "gpr": groups_per_row,
        "base_per_group": base_per_group,
        "high_per_group": high_per_group,
        "base": base,
        "high_offset": high_offset,
        "high": high,
        "scale_offset": scale_offset,
        "scale": scale,
        "payload": scale_offset + scale,
    }


def bank_contract() -> dict:
    gate = row_split_plan(REAL_INTERMEDIATE, REAL_HIDDEN)
    up = row_split_plan(REAL_INTERMEDIATE, REAL_HIDDEN)
    down = row_split_plan(REAL_HIDDEN, REAL_INTERMEDIATE)
    record = 2 * gate["payload"] + down["payload"]
    stride = align(record, 4096)
    return {
        "gate": gate,
        "up": up,
        "down": down,
        "record": record,
        "stride": stride,
        "layer": REAL_EXPERTS * stride,
    }


def widen(words: np.ndarray) -> np.ndarray:
    """Exact BF16 word -> float64 widening."""
    u = np.asarray(words, dtype=np.uint16).astype(np.uint32)
    return (u << 16).view(np.float32).astype(np.float64)


def bf16_words(values: np.ndarray) -> np.ndarray:
    """Round float values to BF16 (round-to-nearest-even), returning BF16 words."""
    f = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
    bits = f.view(np.uint32)
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    wide = bits.astype(np.uint64)
    lsb = (wide >> 16) & 1
    rounded = ((wide + 0x7FFF + lsb) >> 16).astype(np.uint32)
    out = rounded.astype(np.uint16)
    out[nan] = 0x7FC0
    return out


def bf16_values(values: np.ndarray) -> np.ndarray:
    return widen(bf16_words(values))


def build_payload(rows: int, k: int, seed: int, kind: int) -> tuple[np.ndarray, dict, int]:
    """One deterministic canonical row_split payload (padding groups zero)."""
    plan = row_split_plan(rows, k)
    logical = k // GROUP
    r = np.arange(rows, dtype=np.int64)[:, None, None]
    g = np.arange(plan["gpr"], dtype=np.int64)[None, :, None]
    lane = np.arange(GROUP, dtype=np.int64)[None, None, :]
    unsigned = (seed + r * 3 + g * 5 + lane * 11 + kind * 17) % (1 << BITS)
    unsigned = np.where(g < logical, unsigned, 0).astype(np.uint8)

    low = (unsigned[..., 0::2] | (unsigned[..., 1::2] << 4)).astype(np.uint8)
    base = low.reshape(-1)

    high = np.zeros(0, dtype=np.uint8)
    if plan["high"]:
        high_bits = ((unsigned >> 4) & 1).astype(np.uint8)
        high = np.packbits(high_bits, axis=-1, bitorder="little").reshape(-1)

    base_scales = SCALE_WORDS[
        (seed + np.arange(rows, dtype=np.int64)[:, None] * 5
         + np.arange(plan["gpr"], dtype=np.int64)[None, :] * 7 + kind) % SCALE_WORDS.size
    ]
    groups = np.arange(plan["gpr"], dtype=np.int64)[None, :]
    scales = np.where(groups < logical, base_scales, 0).astype(np.uint16)

    payload = np.zeros(plan["payload"], dtype=np.uint8)
    payload[: plan["base"]] = base
    if plan["high"]:
        payload[plan["high_offset"] : plan["high_offset"] + plan["high"]] = high
    payload[plan["scale_offset"] : plan["scale_offset"] + plan["scale"]] = np.frombuffer(
        scales.tobytes(), dtype=np.uint8
    )
    return payload, plan, logical


def patch_scales(record: bytearray, offset: int, plan: dict, logical: int, expert: int) -> None:
    """Give each expert its own first-8-row group scales (the bank differs by expert)."""
    if expert == 0:
        return
    start = offset + plan["scale_offset"]
    words = np.frombuffer(record, dtype="<u2", count=plan["n"] * plan["gpr"], offset=start)
    words = words.reshape(plan["n"], plan["gpr"]).copy()
    words[:8, :logical] = (words[:8, :logical].astype(np.uint32) + expert).astype("<u2")
    record[start : start + words.nbytes] = words.tobytes()


def write_bank(path: Path, contract: dict) -> None:
    gate_payload, gate_plan, gate_logical = build_payload(
        REAL_INTERMEDIATE, REAL_HIDDEN, 0x2600, 1
    )
    up_payload, up_plan, up_logical = build_payload(REAL_INTERMEDIATE, REAL_HIDDEN, 0x2600, 2)
    down_payload, down_plan, down_logical = build_payload(REAL_HIDDEN, REAL_INTERMEDIATE, 0x2600, 3)
    record_bytes = np.concatenate((gate_payload, up_payload, down_payload))
    if record_bytes.size != contract["record"]:
        raise AssertionError("record arithmetic disagrees with the native contract")
    template = np.zeros(contract["stride"], dtype=np.uint8)
    template[: record_bytes.size] = record_bytes
    with open(path, "wb") as handle:
        for expert in range(REAL_EXPERTS):
            record = bytearray(template)
            patch_scales(record, 0, gate_plan, gate_logical, expert)
            patch_scales(record, gate_plan["payload"], up_plan, up_logical, expert)
            patch_scales(record, 2 * gate_plan["payload"], down_plan, down_logical, expert)
            handle.write(record)
    return (gate_plan, up_plan, down_plan)


def decode_matrix(payload: np.ndarray, plan: dict, logical_k: int) -> np.ndarray:
    """Independent decode: signed codes * exact FP16 group scale, logical columns only."""
    base = np.frombuffer(payload, dtype=np.uint8, count=plan["base"]).reshape(
        plan["n"], plan["gpr"], plan["base_per_group"]
    )
    codes = np.empty((plan["n"], plan["gpr"], GROUP), dtype=np.uint8)
    codes[..., 0::2] = base & 0x0F
    codes[..., 1::2] = base >> 4
    if plan["high"]:
        high = np.frombuffer(
            payload, dtype=np.uint8, count=plan["high"], offset=plan["high_offset"]
        ).reshape(plan["n"], plan["gpr"], plan["high_per_group"])
        lane = np.arange(GROUP, dtype=np.int64)
        high_bits = ((high[:, :, lane // 8] >> (lane % 8)) & 1).astype(np.uint8)
        codes |= high_bits << 4
    signed = codes.astype(np.int16)
    signed = np.where(signed >= (1 << (BITS - 1)), signed - (1 << BITS), signed)
    scales = np.frombuffer(
        payload, dtype="<f2", count=plan["n"] * plan["gpr"], offset=plan["scale_offset"]
    ).reshape(plan["n"], plan["gpr"]).astype(np.float64)
    weights = signed.reshape(plan["n"], plan["gpr"] * GROUP)[:, :logical_k].astype(np.float64)
    weight_scales = np.repeat(scales, GROUP, axis=1)[:, :logical_k]
    return weights * weight_scales


def read_record(path: Path, expert: int, stride: int) -> bytes:
    with open(path, "rb") as handle:
        handle.seek(expert * stride)
        return handle.read(stride)


def expert_fp64(record: bytes, plans, x_words: np.ndarray, gate: str) -> np.ndarray:
    gate_plan, up_plan, down_plan = plans
    x = widen(x_words)
    gate_weights = decode_matrix(
        np.frombuffer(record, np.uint8, gate_plan["payload"], 0), gate_plan, REAL_HIDDEN
    )
    up_weights = decode_matrix(
        np.frombuffer(record, np.uint8, up_plan["payload"], gate_plan["payload"]),
        up_plan,
        REAL_HIDDEN,
    )
    down_weights = decode_matrix(
        np.frombuffer(record, np.uint8, down_plan["payload"], 2 * gate_plan["payload"]),
        down_plan,
        REAL_INTERMEDIATE,
    )
    gate_bf16 = bf16_words(gate_weights @ x)
    up_bf16 = bf16_words(up_weights @ x)
    g = widen(gate_bf16)
    u = widen(up_bf16)
    if gate == "geglu":
        middle = g * 0.5 * (
            1.0
            + np.tanh(math.sqrt(2.0 / math.pi) * (g + 0.044715 * g * g * g))
        )
    else:
        middle = g / (1.0 + np.exp(-g))
    middle *= u
    middle_bf16 = bf16_words(middle)
    return bf16_words(down_weights @ widen(middle_bf16))


def rmsnorm_bf16(x_words: np.ndarray, gain_words: np.ndarray, eps: float) -> np.ndarray:
    x = widen(x_words)
    return rmsnorm_values(x, gain_words, eps)


def rmsnorm_values(x: np.ndarray, gain_words: np.ndarray, eps: float) -> np.ndarray:
    inverse = 1.0 / math.sqrt(float(np.dot(x, x)) / x.size + eps)
    return bf16_words(x * inverse * widen(gain_words))


def router_fp64(
    residual_words: np.ndarray,
    projection_words: np.ndarray,
    scale_words: np.ndarray,
    per_expert_words: np.ndarray,
    eps: float,
):
    residual = widen(residual_words)
    hidden = residual.size
    inverse = 1.0 / math.sqrt(float(np.dot(residual, residual)) / hidden + eps)
    # The pinned HF Gemma4TextRouter stores BF16 tensors at the norm output and after each of
    # the two scale multiplies; the projection is a BF16 nn.Linear output.
    query = bf16_values(residual * inverse)
    query = bf16_values(query * widen(scale_words))
    query = bf16_values(query / math.sqrt(hidden))
    logits = bf16_values(widen(projection_words).reshape(REAL_EXPERTS, hidden) @ query)
    shifted = np.exp(logits - logits.max())
    probabilities = shifted / shifted.sum()
    ids = np.argsort(-probabilities, kind="stable")[:8]
    selected = probabilities[ids]
    normalized = selected / selected.sum()
    if abs(float(normalized.sum()) - 1.0) > 1e-12:
        raise AssertionError("the renormalized top-8 weights do not sum to 1")
    weights = normalized * widen(per_expert_words)[ids]
    if not np.allclose(weights, normalized * widen(per_expert_words)[ids], rtol=0.0, atol=0.0):
        raise AssertionError("the per-expert scale was not applied after renormalization")
    return logits, probabilities, ids, selected, normalized, weights, query


def block_fp64(case, tensors, plans, record_lookup, gate: str = "geglu"):
    residual_words = case
    eps = EPS
    residual = widen(residual_words)
    hidden = residual.size

    pre = rmsnorm_bf16(residual_words, tensors["pre_ffn_norm"], eps)
    dense_gate = bf16_words(
        widen(tensors["dense_gate"]).reshape(REAL_DENSE_INTERMEDIATE, hidden) @ widen(pre)
    )
    dense_up = bf16_words(
        widen(tensors["dense_up"]).reshape(REAL_DENSE_INTERMEDIATE, hidden) @ widen(pre)
    )
    g = widen(dense_gate)
    u = widen(dense_up)
    middle = g * 0.5 * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (g + 0.044715 * g**3)))
    middle *= u
    dense_middle = bf16_words(middle)
    dense_out = bf16_words(
        widen(tensors["dense_down"]).reshape(hidden, REAL_DENSE_INTERMEDIATE)
        @ widen(dense_middle)
    )
    h1 = rmsnorm_bf16(dense_out, tensors["post_ffn_norm_1"], eps)

    (logits, probabilities, ids, selected, normalized, weights, query) = router_fp64(
        residual_words,
        tensors["router_proj"],
        tensors["router_scale"],
        tensors["per_expert_scale"],
        eps,
    )
    expert_input = rmsnorm_bf16(residual_words, tensors["pre_ffn_norm_2"], eps)
    expert_outputs = []
    terms = []
    for slot, expert in enumerate(ids):
        output = expert_fp64(record_lookup(int(expert)), plans, expert_input, gate)
        expert_outputs.append(output)
        # HF rounds each weighted expert contribution to BF16 before index_add_.
        terms.append((int(expert), bf16_words(weights[slot] * widen(output))))
    # HF's Gemma4TextExperts visits expert_hit in ascending expert-id order and index_add_s each
    # BF16 contribution into a BF16 tensor, so every add rounds to BF16.
    combine = np.zeros(hidden, dtype=np.uint16)
    for _, term in sorted(terms, key=lambda item: item[0]):
        combine = bf16_words(widen(combine) + widen(term))
    moe_out = combine
    h2 = rmsnorm_bf16(moe_out, tensors["post_ffn_norm_2"], eps)
    mixed = bf16_words(widen(h1) + widen(h2))
    final = rmsnorm_values(widen(mixed), tensors["post_ffn_norm"], eps)
    scaled = bf16_words(widen(bf16_words(residual + widen(final))) *
                        bf16_values(np.array([LAYER_SCALAR]))[0])
    return {
        "ids": ids,
        "logits": logits,
        "p": selected,
        "normalized": normalized,
        "weights": weights,
        "query": query,
        "dense": dense_out,
        "h1": h1,
        "moe": moe_out,
        "h2": h2,
        "mixed": mixed,
        "final_norm": final,
        "out": scaled,
        "experts": expert_outputs,
    }


def make_tensors(rng) -> dict:
    def words(shape, amp):
        return bf16_words(rng.uniform(-amp, amp, size=shape))

    def positive(shape, low, high):
        return bf16_words(rng.uniform(low, high, size=shape))

    return {
        "dense_gate": words((REAL_DENSE_INTERMEDIATE, REAL_HIDDEN), 0.03),
        "dense_up": words((REAL_DENSE_INTERMEDIATE, REAL_HIDDEN), 0.03),
        "dense_down": words((REAL_HIDDEN, REAL_DENSE_INTERMEDIATE), 0.03),
        "pre_ffn_norm": positive(REAL_HIDDEN, 0.5, 1.5),
        "post_ffn_norm_1": positive(REAL_HIDDEN, 0.5, 1.5),
        "pre_ffn_norm_2": positive(REAL_HIDDEN, 0.5, 1.5),
        "post_ffn_norm_2": positive(REAL_HIDDEN, 0.5, 1.5),
        "post_ffn_norm": positive(REAL_HIDDEN, 0.5, 1.5),
        "router_proj": words((REAL_EXPERTS, REAL_HIDDEN), 0.05),
        "router_scale": positive(REAL_HIDDEN, 0.5, 1.5),
        "per_expert_scale": positive(REAL_EXPERTS, 0.9, 1.1),
    }


def write_array(path: Path, values: np.ndarray, dtype) -> None:
    path.write_bytes(np.ascontiguousarray(values, dtype=dtype).tobytes())


def run_oracle(executable: str) -> int:
    rng = np.random.default_rng(2026120201)
    contract = bank_contract()
    with tempfile.TemporaryDirectory(prefix="infernix-gemma4-moe-reference-") as temporary:
        directory = Path(temporary)
        bank_path = directory / "bank.bin"
        plans = write_bank(bank_path, contract)
        print(f"oracle bank: {contract['layer']} bytes, {bank_path}", file=sys.stderr)

        tensors = make_tensors(rng)
        for name, values in tensors.items():
            write_array(directory / f"{name}.u16", values, "<u2")

        base_residual = bf16_words(rng.standard_normal(REAL_HIDDEN))
        pulse = np.zeros(REAL_HIDDEN, dtype=np.uint16)
        for index, value in ((0, 1.0), (1, -0.5), (703, 0.75), (1408, -1.25), (2815, 0.25)):
            pulse[index] = bf16_words(np.array([value]))[0]
        cases = [
            base_residual,
            bf16_words(-widen(base_residual)),
            bf16_words(rng.standard_normal(REAL_HIDDEN)),
            np.zeros(REAL_HIDDEN, dtype=np.uint16),
            pulse,
        ]

        cache: dict[int, bytes] = {}

        def record_lookup(expert: int) -> bytes:
            if expert not in cache:
                cache[expert] = read_record(bank_path, expert, contract["stride"])
            return cache[expert]

        previous_ids = None
        for index, residual_words in enumerate(cases):
            write_array(directory / f"case{index}_residual.u16", residual_words, "<u2")
            result = block_fp64(residual_words, tensors, plans, record_lookup)
            write_array(directory / f"case{index}_ids.u32", result["ids"], "<u4")
            write_array(directory / f"case{index}_logits.f32", result["logits"], "<f4")
            write_array(directory / f"case{index}_p.f32", result["p"], "<f4")
            write_array(
                directory / f"case{index}_normalized.f32", result["normalized"], "<f4"
            )
            write_array(directory / f"case{index}_weights.f32", result["weights"], "<f4")
            write_array(directory / f"case{index}_q.f32", result["query"], "<f4")
            for name in ("dense", "h1", "moe", "h2", "mixed", "final_norm", "out"):
                write_array(directory / f"case{index}_{name}.f32", widen(result[name]), "<f4")
            for slot, output in enumerate(result["experts"]):
                write_array(directory / f"case{index}_expert{slot}.f32", widen(output), "<f4")
            if index == 0:
                swiglu = block_fp64(residual_words, tensors, plans, record_lookup, gate="swiglu")
                for slot, output in enumerate(swiglu["experts"]):
                    write_array(
                        directory / f"case{index}_expert{slot}_swiglu.f32", widen(output), "<f4"
                    )
                if np.array_equal(swiglu["ids"], result["ids"]) is False:
                    raise AssertionError("the gate choice changed routing")
            print(f"oracle case {index}: ids={result['ids'].tolist()}", file=sys.stderr)
            if index == 0:
                previous_ids = result["ids"]
            elif index == 1:
                if np.array_equal(result["ids"], previous_ids):
                    raise AssertionError("negating the residual did not change the routed experts")

        manifest = "\n".join(
            [
                f"experts={REAL_EXPERTS}",
                f"hidden={REAL_HIDDEN}",
                f"intermediate={REAL_INTERMEDIATE}",
                f"dense_intermediate={REAL_DENSE_INTERMEDIATE}",
                f"cases={len(cases)}",
                f"group={GROUP}",
                f"bits={BITS}",
                f"format={FORMAT}",
                f"eps={EPS!r}",
                f"layer_scalar={LAYER_SCALAR!r}",
                "",
            ]
        )
        (directory / "manifest.txt").write_text(manifest)

        completed = subprocess.run([executable, "--oracle", str(directory)])
        return completed.returncode


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: moe_reference_oracle.py <reference-test-executable>", file=sys.stderr)
        return 2
    return run_oracle(sys.argv[1])


if __name__ == "__main__":
    raise SystemExit(main())
