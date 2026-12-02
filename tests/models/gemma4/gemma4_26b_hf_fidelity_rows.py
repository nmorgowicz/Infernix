"""Write full-vocabulary next-token rows for the actual Hugging Face 26B decoder layer.

This is the reference producer for the bounded representative-fidelity pilot. It runs the
installed ``transformers`` ``Gemma4TextDecoderLayer.forward`` one layer at a time (never a
whole-model construction) over the frozen windows of a ``common-fidelity-schedule/1`` file,
and writes ``NKLREF01`` F32 natural-log rows for the scheduled targets.

Two provenance arms:
  source       -- dense/router/norm/attention/embedding/head and the experts are the pinned
                  checkpoint's BF16 tensors (the unchanged HF model);
  represented  -- the same actual HF layer, but experts are the artifact q4_g64 bank
                  dequantized to BF16 (quantization attribution only; no KL subtraction).

The HF attention and GeGLU boundaries are the installed ones (BF16 q.k scores, BF16 softmax
weights/PV, BF16 cos/sin, two-round GeGLU). This script does not import or call the native
engine, ``text_forward``, ``moe_reference``, ``host_expert`` or the A16 kernels.

Usage:
  python -B tests/models/gemma4/gemma4_26b_hf_fidelity_rows.py \
    --checkpoint D:/AI/CONVERSION/google__gemma-4-26B-A4B-it \
    --artifact <artifact.ninfer> --artifact-sha256 <sha> \
    --schedule <schedule.json> --protocol-source <native.nklref> \
    --expert-arm source|represented --out <rows.nklref>
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import struct
from pathlib import Path
import sys

import numpy as np
import torch

ENGINE_ROOT = Path(__file__).resolve().parents[3]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from tools.artifact.reader import Artifact  # noqa: E402

from gemma4_26b_hf_text_reference import (  # noqa: E402
    PREFIX,
    Shards,
    load_layer,
)

from transformers.masking_utils import (  # noqa: E402
    create_causal_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.gemma4.modeling_gemma4 import (  # noqa: E402
    Gemma4RMSNorm,
    Gemma4TextConfig,
    Gemma4TextRotaryEmbedding,
)

SCHEDULE_SCHEMA = "common-fidelity-schedule/1"
NKLREF_MAGIC = b"NKLREF01"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_nklref_header(path: Path) -> dict:
    with path.open("rb") as handle:
        fixed = handle.read(40)
        magic, version, vocab, count, length, offset = struct.unpack("<8sIIQQQ", fixed)
        if magic != NKLREF_MAGIC or version != 1 or count == 0:
            raise SystemExit(f"{path}: not a finished NKLREF01 cache")
        size = path.stat().st_size
        if size != offset + count * vocab * 4:
            raise SystemExit(f"{path}: NKLREF01 byte/count mismatch")
        body = handle.read(length)
    metadata = json.loads(body.decode("utf-8"))
    return {"protocol": metadata["protocol"], "reference": metadata["reference"],
            "vocab": vocab, "positions": count}


def validate_schedule(schedule: dict) -> None:
    if schedule.get("schema") != SCHEDULE_SCHEMA:
        raise SystemExit("unsupported schedule schema")
    vocab = schedule["vocab_identity"]["size"]
    positions = 0
    for index, window in enumerate(schedule["windows"]):
        ids = window["ids"]
        if window["window"] != index or not (1 <= window["first_target"] < len(ids)):
            raise SystemExit(f"window {index}: invalid order/ids/first_target")
        if any(not isinstance(token, int) or not 0 <= token < vocab for token in ids):
            raise SystemExit(f"window {index}: input id outside vocabulary")
        expected = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
        if window["input_ids_sha256"] != expected:
            raise SystemExit(f"window {index}: input ID hash mismatch")
        positions += len(ids) - window["first_target"]
    if positions != schedule["positions"]:
        raise SystemExit("schedule position count mismatch")


def write_nklref(path: Path, protocol: dict, reference: dict, rows: np.ndarray) -> str:
    if rows.dtype != np.float32:
        rows = rows.astype(np.float32)
    positions, vocab = rows.shape
    body = json.dumps({"protocol": protocol, "reference": reference},
                      sort_keys=True, separators=(",", ":")).encode("utf-8")
    offset = ((40 + len(body) + 4095) // 4096) * 4096
    if offset - 40 < len(body):
        raise SystemExit("NKLREF01 header does not fit its alignment")
    payload = rows.astype("<f4", copy=False).tobytes()
    with path.open("xb") as handle:
        handle.write(struct.pack("<8sIIQQQ", NKLREF_MAGIC, 1, vocab, positions, len(body), offset))
        handle.write(body)
        handle.write(b"\0" * (offset - 40 - len(body)))
        handle.write(payload)
    return sha256(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--artifact-sha256", required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--protocol-source", type=Path, required=True)
    parser.add_argument("--expert-arm", choices=("source", "represented"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    validate_schedule(schedule)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    native = read_nklref_header(args.protocol_source)
    protocol = dict(native["protocol"])
    # Only the four runtime keys may differ between the native candidate and this HF arm; the
    # common_fidelity reader strips exactly these before comparing token/window identity.
    protocol["kv_dtype"] = "hf-eager-bf16-kv"
    protocol["gemma4_qk"] = "hf-bf16-scores"
    protocol["prefill_chunk_tokens"] = None
    protocol.pop("scoring_schedule", None)

    raw = json.loads((args.checkpoint / "config.json").read_text())["text_config"]
    config = Gemma4TextConfig(**raw)
    config._attn_implementation = "eager"
    torch.set_grad_enabled(False)

    source = Shards(args.checkpoint)
    artifact = Artifact.open(args.artifact)
    embedding = source.tensor(PREFIX + "embed_tokens.weight")
    head = embedding
    final_norm = Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(torch.bfloat16)
    final_norm.weight.copy_(source.tensor(PREFIX + "norm.weight"))
    scale = torch.tensor(config.hidden_size**0.5, dtype=torch.bfloat16)

    states = []
    for window in schedule["windows"]:
        ids = torch.tensor([window["ids"]], dtype=torch.long)
        hidden = embedding[ids].to(torch.bfloat16) * scale
        position_ids = torch.arange(len(window["ids"]), dtype=torch.long).unsqueeze(0)
        rotary = Gemma4TextRotaryEmbedding(config)
        position_embeddings = {
            kind: rotary(hidden, position_ids, kind) for kind in set(config.layer_types)
        }
        mask_kwargs = {"config": config, "inputs_embeds": hidden, "attention_mask": None,
                       "past_key_values": None, "position_ids": position_ids}
        masks = {"full_attention": create_causal_mask(**mask_kwargs),
                 "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs)}
        states.append({"window": window, "hidden": hidden, "position_ids": position_ids,
                       "position_embeddings": position_embeddings, "masks": masks})

    cache: dict = {}
    for layer in range(config.num_hidden_layers):
        module = load_layer(config, source, artifact, layer, cache, args.expert_arm)
        kind = config.layer_types[layer]
        for state in states:
            state["hidden"] = module(
                state["hidden"],
                per_layer_input=None,
                shared_kv_states={},
                position_embeddings=state["position_embeddings"][kind],
                attention_mask=state["masks"][kind],
                position_ids=state["position_ids"],
            )
        del module
        gc.collect()

    softcap = torch.tensor(config.final_logit_softcapping, dtype=torch.bfloat16)
    rows = []
    for state in states:
        window = state["window"]
        normed = final_norm(state["hidden"])
        logits = torch.nn.functional.linear(normed, head)
        logits = torch.tanh(logits / softcap) * softcap
        log_probs = torch.log_softmax(logits.double(), dim=-1).float()[0]
        for target in range(window["first_target"], len(window["ids"])):
            rows.append(log_probs[target - 1].numpy())
    rows_array = np.stack(rows).astype(np.float32)
    if rows_array.shape != (schedule["positions"], schedule["vocab_identity"]["size"]):
        raise SystemExit(f"row shape {rows_array.shape} does not match the schedule")

    reference = {
        "name": "gemma4-26b-hf-actual-decoder-layer",
        "expert_arm": args.expert_arm,
        "checkpoint": str(args.checkpoint),
        "config_sha256": sha256(args.checkpoint / "config.json"),
        "index_sha256": sha256(args.checkpoint / "model.safetensors.index.json"),
        "artifact": str(args.artifact),
        "artifact_sha256": args.artifact_sha256,
        "artifact_sha256_source": "frozen-windows.json",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "modeling_gemma4_sha256": hashlib.sha256(Path(inspect.getsourcefile(
            __import__("transformers.models.gemma4.modeling_gemma4", fromlist=["x"])
        )).read_bytes()).hexdigest(),
        "attention": "installed eager HF: BF16 q.k scores, BF16 softmax weights/PV, BF16 cos/sin",
        "geglu": "installed HF two-round GeGLU",
        "log_softmax": "FP64 over BF16 logits, narrowed to F32 rows",
        "schedule_sha256": schedule["schedule_sha256"],
        "script_sha256": sha256(Path(__file__)),
    }
    digest = write_nklref(args.out, protocol, reference, rows_array)
    print(json.dumps({"out": str(args.out), "sha256": digest, "positions": schedule["positions"],
                      "expert_arm": args.expert_arm}, indent=2))
    artifact.close()
    source.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
