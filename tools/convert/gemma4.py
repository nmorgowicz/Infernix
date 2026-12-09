"""Gemma 4 architecture adapter: text config, source axes, and packing groups.

Global layers store proportional RoPE as a standard partial neox rotation. The
converter permutes q, k, q_norm, k_norm, and o_proj so rotated dims are
contiguous. The embedding table is pre-multiplied by bf16(sqrt(hidden)).

The artifact embeds the chat template: `DEFAULT_CHAT_TEMPLATE` (this checkout's
tools/chat_templates/gemma4_fixed.jinja) unless the caller passes
`--resource chat_template.jinja=PATH`. generation_config.json comes from the checkpoint.
"""

from __future__ import annotations

from math import isfinite, prod
from pathlib import Path
import json
import struct
from typing import Mapping

import torch

from .model import Model, Parameter
from .resources import TEXT_RESOURCES, load_resources
from .sources.compressed_tensors import matrix_source
from .sources.logical import LogicalSource, array_source
from .sources.safetensors import SafetensorsSource, tensor_source

DEFAULT_CHAT_TEMPLATE = Path(__file__).resolve().parents[1] / "chat_templates" / "gemma4_fixed.jinja"


def resource_paths(
    model_dir: str | Path, overrides: Mapping[str, str | Path] | None = None
) -> dict[str, Path]:
    """Source file of every text resource: its override, else DEFAULT_CHAT_TEMPLATE for the chat
    template, else the checkpoint's own file."""
    paths = {role: Path(model_dir) / role for role in TEXT_RESOURCES}
    paths["chat_template.jinja"] = DEFAULT_CHAT_TEMPLATE
    paths.update({role: Path(path) for role, path in (overrides or {}).items()})
    return paths


def _positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name}: expected a positive integer")
    return value


def _f32(value, name):
    if type(value) not in (float, int):
        raise ValueError(f"{name}: expected a real value")
    try:
        result = struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError(f"{name}: not representable as F32") from error
    if not isfinite(result):
        raise ValueError(f"{name}: expected finite F32")
    return result


def _nonneg(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name}: expected a non-negative integer")
    return value


def prope_perm(head_dim: int, partial_rotary_factor: float) -> torch.Tensor:
    """Map proportional RoPE pairs (j, j+head_dim/2) onto a contiguous prefix."""
    if head_dim % 2:
        raise ValueError("proportional RoPE requires an even head dim")
    pairs = int(partial_rotary_factor * head_dim // 2)
    if pairs <= 0 or pairs * 2 > head_dim:
        raise ValueError("proportional RoPE pair count is outside the head")
    half = head_dim // 2
    rotated = list(range(pairs)) + list(range(half, half + pairs))
    kept = [i for i in range(head_dim) if i not in set(rotated)]
    return torch.tensor(rotated + kept, dtype=torch.int64)


def theta_eff(rope_theta: float, partial_rotary_factor: float) -> float:
    return rope_theta**partial_rotary_factor


def embed_normalizer(hidden_size: int) -> float:
    """bf16(sqrt(hidden)), the value Hugging Face multiplies in bf16."""
    scale = torch.tensor(hidden_size, dtype=torch.float32).sqrt().to(torch.bfloat16)
    return float(scale.float())


def text_config(source: dict) -> dict:
    architectures = source.get("architectures")
    if (
        not isinstance(architectures, list)
        or len(architectures) != 1
        or architectures[0] != "Gemma4ForConditionalGeneration"
    ):
        raise ValueError(f"unsupported Gemma 4 architecture {architectures!r}")
    raw = source.get("text_config")
    if not isinstance(raw, dict):
        raise ValueError("Gemma 4 requires text_config")
    if raw.get("hidden_activation") != "gelu_pytorch_tanh":
        raise ValueError("Gemma 4 text MLP must be gelu_pytorch_tanh")
    moe = raw.get("enable_moe_block")
    if moe not in (None, False, True):
        raise ValueError("text.enable_moe_block must be a boolean")
    moe = bool(moe)
    layers = raw.get("layer_types")
    count = _positive(raw.get("num_hidden_layers"), "text.num_hidden_layers")
    if (
        not isinstance(layers, list)
        or len(layers) != count
        or any(kind not in ("sliding_attention", "full_attention") for kind in layers)
    ):
        raise ValueError("text.layer_types must describe every block")
    hidden = _positive(raw.get("hidden_size"), "text.hidden_size")
    heads = _positive(raw.get("num_attention_heads"), "text.num_attention_heads")
    sliding_dim = _positive(raw.get("head_dim"), "text.head_dim")
    global_dim = _positive(
        raw.get("global_head_dim", sliding_dim), "text.global_head_dim"
    )
    sliding_kv = _positive(raw.get("num_key_value_heads"), "text.num_key_value_heads")
    global_kv = _positive(
        raw.get("num_global_key_value_heads", sliding_kv),
        "text.num_global_key_value_heads",
    )
    rope = raw.get("rope_parameters")
    if not isinstance(rope, dict):
        raise ValueError("text.rope_parameters must be an object")
    full = rope.get("full_attention", {})
    sliding = rope.get("sliding_attention", {})
    if full.get("rope_type") != "proportional":
        raise ValueError("full attention must use proportional RoPE")
    factor = _f32(full.get("partial_rotary_factor", 0.25), "partial_rotary_factor")
    if factor <= 0 or factor > 1:
        raise ValueError("partial_rotary_factor must be in (0, 1]")
    pairs = int(factor * global_dim // 2)
    result = {
        "architectures": ["Gemma4ForCausalLM"],
        "model_type": "gemma4_text",
        "hidden_size": hidden,
        "vocab_size": _positive(raw.get("vocab_size"), "text.vocab_size"),
        "num_hidden_layers": count,
        "max_position_embeddings": _positive(
            raw.get("max_position_embeddings"), "text.max_position_embeddings"
        ),
        "intermediate_size": _positive(
            raw.get("intermediate_size"), "text.intermediate_size"
        ),
        "num_attention_heads": heads,
        "head_dim": sliding_dim,
        "global_head_dim": global_dim,
        "num_key_value_heads": sliding_kv,
        "num_global_key_value_heads": global_kv,
        "layer_types": list(layers),
        "sliding_window": _positive(raw.get("sliding_window"), "text.sliding_window"),
        "rms_norm_eps": _f32(raw.get("rms_norm_eps", 1e-6), "text.rms_norm_eps"),
        "final_logit_softcapping": _f32(
            raw.get("final_logit_softcapping", 30.0), "text.final_logit_softcapping"
        ),
        "tie_word_embeddings": True,
        "hidden_activation": "gelu_pytorch_tanh",
        "attention_scale": 1.0,
        "embed_normalizer": embed_normalizer(hidden),
        "rope_sliding_theta": _f32(
            sliding.get("rope_theta", 10000.0), "sliding.rope_theta"
        ),
        "rope_global_theta": _f32(full.get("rope_theta", 1e6), "full.rope_theta"),
        "partial_rotary_factor": factor,
        "prope_pairs": pairs,
        "prope_rotary_dim": pairs * 2,
        "prope_theta_eff": _f32(
            theta_eff(float(full.get("rope_theta", 1e6)), factor), "prope_theta_eff"
        ),
        "global_k_norm_scalar": {},
    }
    if moe:
        num_experts = _positive(raw.get("num_experts"), "text.num_experts")
        moe_intermediate = _positive(
            raw.get("moe_intermediate_size"), "text.moe_intermediate_size"
        )
        top_k = _positive(raw.get("top_k_experts"), "text.top_k_experts")
        if top_k != 8:
            raise ValueError("26B MoE text requires top_k_experts == 8")
        if num_experts < 8:
            raise ValueError("26B MoE text requires at least eight experts")
        if hidden % 64 or moe_intermediate % 64:
            raise ValueError("26B MoE expert geometry requires hidden and moe_intermediate divisible by 64")
        if raw.get("attention_k_eq_v") is not True:
            raise ValueError("26B MoE text requires attention_k_eq_v")
        result.update(
            enable_moe_block=True,
            attention_k_eq_v=True,
            num_experts=num_experts,
            moe_intermediate_size=moe_intermediate,
            top_k_experts=top_k,
        )
    if result["prope_theta_eff"] <= 0:
        raise ValueError("proportional RoPE theta must be positive")
    return result


def vision_config(source: dict, text: dict) -> dict:
    raw = source.get("vision_config")
    if not isinstance(raw, dict):
        raise ValueError("Gemma 4 vision requires vision_config")
    if raw.get("hidden_activation") != "gelu_pytorch_tanh":
        raise ValueError("Gemma 4 vision MLP must be gelu_pytorch_tanh")
    if raw.get("attention_bias"):
        raise ValueError("Gemma 4 vision attention is bias-free")
    if raw.get("standardize") is not True:
        raise ValueError("Gemma 4 vision requires standardize")
    hidden = _positive(raw.get("hidden_size"), "vision.hidden_size")
    heads = _positive(raw.get("num_attention_heads"), "vision.num_attention_heads")
    kv = _positive(raw.get("num_key_value_heads"), "vision.num_key_value_heads")
    dim = _positive(raw.get("head_dim"), "vision.head_dim")
    if hidden != heads * dim or kv != heads:
        raise ValueError("vision heads, dim, and hidden_size must match")
    if dim % 4:
        raise ValueError("vision.head_dim must be divisible by 4 for 2-D RoPE")
    patch = _positive(raw.get("patch_size"), "vision.patch_size")
    rope = raw.get("rope_parameters")
    if not isinstance(rope, dict):
        raise ValueError("vision.rope_parameters is required")
    output = source.get("vision_soft_tokens_per_image", raw.get("default_output_length"))
    return {
        "model_type": "gemma4_vision",
        "hidden_size": hidden,
        "text_hidden_size": text["hidden_size"],
        "intermediate_size": _positive(
            raw.get("intermediate_size"), "vision.intermediate_size"
        ),
        "num_hidden_layers": _positive(
            raw.get("num_hidden_layers"), "vision.num_hidden_layers"
        ),
        "num_attention_heads": heads,
        "num_key_value_heads": kv,
        "head_dim": dim,
        "patch_size": patch,
        "patch_pixels": 3 * patch * patch,
        "pooling_kernel_size": _positive(
            raw.get("pooling_kernel_size"), "vision.pooling_kernel_size"
        ),
        "position_embedding_size": _positive(
            raw.get("position_embedding_size"), "vision.position_embedding_size"
        ),
        "default_output_length": _positive(output, "vision.default_output_length"),
        "rope_theta": _f32(rope.get("rope_theta", 100.0), "vision.rope_theta"),
        "rms_norm_eps": _f32(raw.get("rms_norm_eps", 1e-6), "vision.rms_norm_eps"),
        "standardize": True,
        "hidden_activation": "gelu_pytorch_tanh",
        "attention_scale": 1.0,
        "boi_token_id": _nonneg(source.get("boi_token_id"), "boi_token_id"),
        "eoi_token_id": _nonneg(source.get("eoi_token_id"), "eoi_token_id"),
        "image_token_id": _nonneg(source.get("image_token_id"), "image_token_id"),
    }


# The assistant reads the target's K/V, so its attention geometry and RoPE must match.
_ASSISTANT_SAME_KEYS = (
    "head_dim",
    "global_head_dim",
    "num_key_value_heads",
    "num_global_key_value_heads",
    "sliding_window",
    "vocab_size",
)


def assistant_config(source: dict, target_source: dict, text: dict) -> dict:
    """Config of the MTP assistant (`Gemma4AssistantForCausalLM`) for a target text config.

    Every assistant layer is query-only and attends to the K/V of the target's last layer of
    the same type. Draft steps reuse the target's RoPE at the last target position.
    """
    if source.get("architectures") != ["Gemma4AssistantForCausalLM"]:
        raise ValueError(
            f"unsupported Gemma 4 assistant architecture {source.get('architectures')!r}"
        )
    if source.get("use_ordered_embeddings"):
        raise ValueError("the assistant's centroid head is not in this adapter")
    if source.get("backbone_hidden_size") != text["hidden_size"]:
        raise ValueError("assistant backbone_hidden_size differs from the target hidden size")
    if source.get("tie_word_embeddings") is False:
        raise ValueError("the assistant head must be tied to its embedding")
    if target_source.get("text_config", {}).get("num_kv_shared_layers", 0):
        raise ValueError("a target with KV-shared layers is not in this adapter")
    raw = source.get("text_config")
    if not isinstance(raw, dict):
        raise ValueError("the assistant requires text_config")
    if raw.get("hidden_activation") != "gelu_pytorch_tanh":
        raise ValueError("assistant MLP must be gelu_pytorch_tanh")
    if raw.get("final_logit_softcapping") is not None:
        raise ValueError("assistant logit softcap is not in this adapter")
    if raw.get("enable_moe_block") or raw.get("hidden_size_per_layer_input"):
        raise ValueError("assistant MoE or per-layer inputs are not in this adapter")
    count = _positive(raw.get("num_hidden_layers"), "assistant.num_hidden_layers")
    layers = raw.get("layer_types")
    if (
        not isinstance(layers, list)
        or len(layers) != count
        or any(kind not in ("sliding_attention", "full_attention") for kind in layers)
    ):
        raise ValueError("assistant.layer_types must describe every block")
    if raw.get("num_kv_shared_layers") != count:
        raise ValueError("every assistant layer must read the target's K/V")
    for key in _ASSISTANT_SAME_KEYS:
        value = raw.get(key)
        if value != text[key]:
            raise ValueError(f"assistant {key} {value!r} differs from the target")
    heads = _positive(raw.get("num_attention_heads"), "assistant.num_attention_heads")
    if heads % text["num_key_value_heads"] or heads % text["num_global_key_value_heads"]:
        raise ValueError("assistant heads must group over the target's KV heads")
    rope = raw.get("rope_parameters")
    if not isinstance(rope, dict):
        raise ValueError("assistant.rope_parameters must be an object")
    full, sliding = rope.get("full_attention", {}), rope.get("sliding_attention", {})
    if (
        full.get("rope_type") != "proportional"
        or _f32(full.get("partial_rotary_factor", 0.25), "partial_rotary_factor")
        != text["partial_rotary_factor"]
        or _f32(full.get("rope_theta", 1e6), "full.rope_theta") != text["rope_global_theta"]
        or _f32(sliding.get("rope_theta", 10000.0), "sliding.rope_theta")
        != text["rope_sliding_theta"]
    ):
        raise ValueError("assistant RoPE differs from the target")
    eps = _f32(raw.get("rms_norm_eps", 1e-6), "assistant.rms_norm_eps")
    last = {kind: i for i, kind in enumerate(text["layer_types"])}
    if any(kind not in last for kind in layers):
        raise ValueError("the target has no layer of an assistant layer's type")
    return {
        "architectures": ["Gemma4Assistant"],
        "hidden_size": _positive(raw.get("hidden_size"), "assistant.hidden_size"),
        "backbone_hidden_size": text["hidden_size"],
        "intermediate_size": _positive(
            raw.get("intermediate_size"), "assistant.intermediate_size"
        ),
        "num_hidden_layers": count,
        "num_attention_heads": heads,
        "head_dim": text["head_dim"],
        "global_head_dim": text["global_head_dim"],
        "num_key_value_heads": text["num_key_value_heads"],
        "num_global_key_value_heads": text["num_global_key_value_heads"],
        "layer_types": list(layers),
        "kv_source_layers": [last[kind] for kind in layers],
        "sliding_window": text["sliding_window"],
        "rms_norm_eps": eps,
        "vocab_size": text["vocab_size"],
        "rope_sliding_theta": text["rope_sliding_theta"],
        "prope_rotary_dim": text["prope_rotary_dim"],
        "prope_theta_eff": text["prope_theta_eff"],
    }


def _scale_bf16(source: LogicalSource, scale: float) -> LogicalSource:
    factor = torch.tensor(scale, dtype=torch.float32).to(torch.bfloat16)

    def read(begin: int, end: int) -> torch.Tensor:
        values = source.read_values(begin, end).to(torch.bfloat16)
        return values * factor

    return LogicalSource(source.shape, f"bf16_scale({source.label},{scale})", read)


def _permute_rows(source: LogicalSource, heads: int, perm: torch.Tensor) -> LogicalSource:
    dim = int(perm.numel())

    def read(begin: int, end: int) -> torch.Tensor:
        rows, cols = source.shape
        if rows != heads * dim:
            raise ValueError(f"{source.label}: row permutation shape {source.shape}")
        row0, row1 = begin // cols, (end + cols - 1) // cols
        head0, head1 = row0 // dim, (row1 + dim - 1) // dim
        block = source.rows(head0 * dim, head1 * dim)
        block = block.reshape(-1, dim, cols)[:, perm, :].reshape(-1, cols)
        flat = block.reshape(-1)
        start = begin - head0 * dim * cols
        return flat[start : start + (end - begin)]

    return LogicalSource(source.shape, f"prope_rows({source.label})", read)


def _permute_cols(source: LogicalSource, heads: int, perm: torch.Tensor) -> LogicalSource:
    dim = int(perm.numel())

    def read(begin: int, end: int) -> torch.Tensor:
        rows, cols = source.shape
        if cols != heads * dim:
            raise ValueError(f"{source.label}: column permutation shape {source.shape}")
        row0, row1 = begin // cols, (end + cols - 1) // cols
        block = source.rows(row0, row1)
        block = block.reshape(-1, heads, dim)[:, :, perm].reshape(-1, cols)
        flat = block.reshape(-1)
        start = begin - row0 * cols
        return flat[start : start + (end - begin)]

    return LogicalSource(source.shape, f"prope_cols({source.label})", read)


def _permute_vector(source: LogicalSource, perm: torch.Tensor) -> LogicalSource:
    def read(begin: int, end: int) -> torch.Tensor:
        values = source.values().reshape(-1)
        if values.numel() != perm.numel():
            raise ValueError(f"{source.label}: vector permutation length")
        return values[perm][begin:end]

    return LogicalSource(source.shape, f"prope_vec({source.label})", read)


_SAME_SHAPE_KEYS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "vocab_size",
)


class _Builder:
    def __init__(self, model: Model, base: SafetensorsSource):
        self.model = model
        self.base = base

    def _validate(self, selected: SafetensorsSource, name: str) -> None:
        if selected is self.base:
            return
        theirs = text_config(selected.config)
        for key in _SAME_SHAPE_KEYS:
            if theirs[key] != self.model.config[key]:
                raise ValueError(f"{name}: source {selected.path} differs in {key}")

    def add(self, name, source_name, shape, *, transform=None, inputs=(), direct="bf16"):
        """Register a parameter whose source can be reopened in another checkpoint.

        A transform needs value access, so transformed parameters import values only.
        """

        def factory(selected, format=None):
            self._validate(selected, name)
            if len(shape) == 2 and transform is None:
                return matrix_source(selected, source_name, shape, format)
            if format is not None:
                raise ValueError(f"{name}: encoded import needs an untransformed matrix")
            source = tensor_source(selected, source_name, shape)
            return source if transform is None else transform(source)

        self.model.add(
            Parameter(
                name,
                tuple(shape),
                factory(self.base),
                factory,
                tuple(inputs),
                direct,
                residency=name.split("/", 1)[0],
            )
        )

    def add_source(self, name, source, *, direct="bf16", inputs=()):
        """Register a logical parameter whose source is supplied directly (a fused expert bank)."""
        self.model.add(
            Parameter(
                name,
                tuple(source.shape),
                source,
                None,
                tuple(inputs),
                direct,
                residency=name.split("/", 1)[0],
            )
        )

    def add_constant(self, name, values, *, direct="fp32"):
        data = values.detach().cpu().contiguous()
        source = array_source(data, name)

        def factory(selected, format=None):
            if format is not None:
                raise ValueError(f"{name}: encoded import needs a matrix")
            return source

        self.model.add(
            Parameter(
                name,
                tuple(data.shape),
                source,
                factory,
                (),
                direct,
                residency=name.split("/", 1)[0],
            )
        )

    def group(self, *names):
        self.model.packing_groups.append(tuple(names))


def _annotate_k_norm(model: Model) -> None:
    config = model.config
    scalars = {}
    for index, kind in enumerate(config["layer_types"]):
        if kind != "full_attention":
            continue
        weight = model.parameters[
            f"text/layers/{index}/attention/key_norm"
        ].source.values()
        unique = torch.unique(weight.float())
        if unique.numel() == 1:
            scalars[str(index)] = float(unique[0])
    config["global_k_norm_scalar"] = scalars


def _add_assistant(builder: _Builder, config: dict, perm: torch.Tensor) -> None:
    """MTP assistant parameters. The query side of global layers takes the target's permutation."""
    hidden = config["hidden_size"]
    backbone = config["backbone_hidden_size"]
    heads = config["num_attention_heads"]
    intermediate = config["intermediate_size"]
    builder.add(
        "mtp/input_projection",
        "pre_projection.weight",
        (hidden, 2 * backbone),
        inputs=("mtp/stem_input",),
    )
    builder.add(
        "mtp/output_projection",
        "post_projection.weight",
        (backbone, hidden),
        inputs=("mtp/final_hidden",),
    )
    builder.add(
        "mtp/output_head",
        "model.embed_tokens.weight",
        (config["vocab_size"], hidden),
        inputs=("mtp/final_hidden",),
    )
    builder.add("mtp/final_norm", "model.norm.weight", (hidden,))
    for index, kind in enumerate(config["layer_types"]):
        global_layer = kind == "full_attention"
        dim = config["global_head_dim"] if global_layer else config["head_dim"]
        stem = f"mtp/layers/{index}/"
        src = f"model.layers.{index}."
        builder.add(
            stem + "attention/query",
            src + "self_attn.q_proj.weight",
            (heads * dim, hidden),
            transform=(
                (lambda source: _permute_rows(source, heads, perm)) if global_layer else None
            ),
            inputs=(stem + "mixer_input",),
        )
        builder.add(
            stem + "attention/query_norm",
            src + "self_attn.q_norm.weight",
            (dim,),
            transform=(lambda source: _permute_vector(source, perm)) if global_layer else None,
        )
        builder.add(
            stem + "attention/output",
            src + "self_attn.o_proj.weight",
            (hidden, heads * dim),
            transform=(
                (lambda source: _permute_cols(source, heads, perm)) if global_layer else None
            ),
            inputs=(stem + "attention_output",),
        )
        for role in ("gate", "up"):
            builder.add(
                stem + "mlp/" + role,
                src + f"mlp.{role}_proj.weight",
                (intermediate, hidden),
                inputs=(stem + "ffn_input",),
            )
        builder.add(
            stem + "mlp/down",
            src + "mlp.down_proj.weight",
            (hidden, intermediate),
            inputs=(stem + "mlp/product",),
        )
        if config.get("enable_moe_block"):
            experts = config["num_experts"]
            moe_intermediate = config["moe_intermediate_size"]
            bank_shape = (experts, hidden, moe_intermediate)

            def _bank_unread(begin, end):
                raise ValueError("the expert bank is packed by its conversion method, not read as a dense tensor")

            builder.add_source(
                stem + "experts",
                LogicalSource(bank_shape, f"gemma4_expert_bank(layer={index})", _bank_unread),
                direct="q4_g64_fp16",
            )
            builder.add(
                stem + "router/proj",
                src + "router.proj.weight",
                (experts, hidden),
            )
            builder.add(stem + "router/scale", src + "router.scale", (hidden,))
            builder.add(stem + "router/per_expert_scale", src + "router.per_expert_scale", (experts,))
            builder.add(
                stem + "post_feedforward_norm_1",
                src + "post_feedforward_layernorm_1.weight",
                (hidden,),
            )
            builder.add(
                stem + "pre_feedforward_norm_2",
                src + "pre_feedforward_layernorm_2.weight",
                (hidden,),
            )
            builder.add(
                stem + "post_feedforward_norm_2",
                src + "post_feedforward_layernorm_2.weight",
                (hidden,),
            )
        for role, source_name in (
            ("input_norm", "input_layernorm"),
            ("post_attention_norm", "post_attention_layernorm"),
            ("pre_feedforward_norm", "pre_feedforward_layernorm"),
            ("post_feedforward_norm", "post_feedforward_layernorm"),
        ):
            builder.add(stem + role, src + source_name + ".weight", (hidden,))
        builder.add(stem + "layer_scalar", src + "layer_scalar", (1,), direct="fp32")
        builder.group(stem + "mlp/gate", stem + "mlp/up")


def _add_vision(builder: _Builder, config: dict) -> None:
    """Vision tower, 2-D position table, post-pool standardize, and the 1152→text projection.

    HF stores ClippableLinear as `.linear.weight`. layer_scalar is not in the checkpoint
    (SGLang defaults it to 1). v_norm is weightless, so it is not a parameter.
    """
    hidden = config["hidden_size"]
    text_hidden = config["text_hidden_size"]
    heads = config["num_attention_heads"]
    dim = config["head_dim"]
    intermediate = config["intermediate_size"]
    pixels = config["patch_pixels"]
    positions = config["position_embedding_size"]
    q_rows = heads * dim
    builder.add(
        "vision/patch_projection",
        "model.vision_tower.patch_embedder.input_proj.weight",
        (hidden, pixels),
        inputs=("vision/patch_input",),
    )
    builder.add(
        "vision/position_table",
        "model.vision_tower.patch_embedder.position_embedding_table",
        (2, positions, hidden),
    )
    builder.add("vision/std_bias", "model.vision_tower.std_bias", (hidden,))
    builder.add("vision/std_scale", "model.vision_tower.std_scale", (hidden,))
    builder.add(
        "vision/embedding_projection",
        "model.embed_vision.embedding_projection.weight",
        (text_hidden, hidden),
        inputs=("vision/pooled_norm",),
    )
    for index in range(config["num_hidden_layers"]):
        stem = f"vision/layers/{index}/"
        src = f"model.vision_tower.encoder.layers.{index}."
        for role, source_name, rows, input_name in (
            ("query", "q_proj", q_rows, "mixer_input"),
            ("key", "k_proj", q_rows, "mixer_input"),
            ("value", "v_proj", q_rows, "mixer_input"),
            ("output", "o_proj", hidden, "attention_output"),
        ):
            shape = (hidden, q_rows) if role == "output" else (rows, hidden)
            builder.add(
                stem + "attention/" + role,
                src + f"self_attn.{source_name}.linear.weight",
                shape,
                inputs=(stem + input_name,),
            )
        for role, source_name in (("query_norm", "q_norm"), ("key_norm", "k_norm")):
            builder.add(
                stem + "attention/" + role,
                src + f"self_attn.{source_name}.weight",
                (dim,),
            )
        for role in ("gate", "up"):
            builder.add(
                stem + "mlp/" + role,
                src + f"mlp.{role}_proj.linear.weight",
                (intermediate, hidden),
                inputs=(stem + "ffn_input",),
            )
        builder.add(
            stem + "mlp/down",
            src + "mlp.down_proj.linear.weight",
            (hidden, intermediate),
            inputs=(stem + "mlp/product",),
        )
        for role, source_name in (
            ("input_norm", "input_layernorm"),
            ("post_attention_norm", "post_attention_layernorm"),
            ("pre_feedforward_norm", "pre_feedforward_layernorm"),
            ("post_feedforward_norm", "post_feedforward_layernorm"),
        ):
            builder.add(stem + role, src + source_name + ".weight", (hidden,))
        builder.add_constant(
            stem + "layer_scalar", torch.ones(1, dtype=torch.float32), direct="fp32"
        )
        builder.group(
            stem + "attention/query",
            stem + "attention/key",
            stem + "attention/value",
        )
        builder.group(stem + "mlp/gate", stem + "mlp/up")


# The vision tower's stored encodings (design 4.4). `q8` is the shipped default: Q8_G32 RowSplit for every
# matrix whose K is a multiple of 128, FP8 per-row for `mlp/down` (K = 4304 is not a multiple of 32), BF16
# for the norms, standardize and the position lookup table. `fp8` stores the whole tower per-row; `bf16` is
# the reference build the quantized-tower parity gate compares against.
VISION_TOWERS = ("bf16", "q8", "fp8")


def _vision_matrix_kind(name: str) -> str:
    """`q8` or `fp8` for one vision matrix parameter id (the only class that cannot be Q8 is `mlp/down`)."""
    if name.endswith("/mlp/down"):
        return "fp8"
    return "q8"


def vision_tower_recipe(model, recipe, tower: str = "q8") -> None:
    """Assign the vision tower's per-class encodings (`VISION_TOWERS`) to an otherwise composed recipe.

    A grafted component has no logical parameters and is stored as its source artifact has it; `bf16`
    leaves every vision parameter on its `direct_format` (the checkpoint's bits) and so is a no-op.
    """
    if tower not in VISION_TOWERS:
        raise ValueError(f"--vision-tower must be one of {VISION_TOWERS}, got {tower!r}")
    if tower == "bf16" or "vision" in model.grafted:
        return
    from .official_recipes import FP8, Q8, fp8_row_maxabs, grouped_absmax

    for name, parameter in model.parameters.items():
        if not name.startswith("vision/") or not parameter.projection or len(parameter.shape) != 2:
            continue
        kind = "fp8" if tower == "fp8" else _vision_matrix_kind(name)
        if kind == "fp8":
            recipe.assign(name, format=FP8, method=fp8_row_maxabs, activation_policy="A16Only")
        else:
            recipe.assign(name, format=Q8, method=grouped_absmax, activation_policy="A16Only")


class _Unread:
    """The store of parameters whose names, shapes and inputs are wanted but whose values are never read
    (the builder's sources are lazy)."""

    path = "(unread)"
    config: dict = {}


def vision_parameters(config: dict, text: dict | None = None) -> dict[str, Parameter]:
    """The logical parameters (names, shapes and inputs) of the vision tower of `config`, without sources:
    what a grafted component's bindings and Uses must cover."""
    scratch = Model(
        {"text": {"config": text or {"hidden_size": config["text_hidden_size"]}},
         "vision": {"config": config}}
    )
    _add_vision(_Builder(scratch, _Unread()), config)
    return scratch.parameters


def build_vision_model(
    base: SafetensorsSource, *, resource_overrides: Mapping[str, str | Path] | None = None
) -> Model:
    """The vision component alone, as a graft source (``tools.convert.graft``).

    Built through the same ``_add_vision``/resource path as a full conversion, then the text parameters
    and resources are dropped: no text weight is read and the micro-artifact stores no text bytes.
    """
    model = build_model(base, components=("text", "vision"), resource_overrides=resource_overrides)
    model.parameters = {name: p for name, p in model.parameters.items() if name.startswith("vision/")}
    model.packing_groups = [
        group for group in model.packing_groups if all(name.startswith("vision/") for name in group)
    ]
    model.resources = {name: value for name, value in model.resources.items() if name.startswith("resource/vision/")}
    model.components = {"vision": model.components["vision"]}
    return model


def _grafted_vision_record(record: dict, source_config: dict, text: dict) -> dict:
    """A vision record copied from another artifact, checked against this checkpoint's `vision_config`."""
    if not isinstance(record, dict) or "config" not in record or set(record) - {"config", "resources"}:
        raise ValueError("grafted vision: expected a component record with its config and resources")
    expected = vision_config(source_config, text)
    if record["config"] != expected:
        raise ValueError("grafted vision: its config is not the normalized tower of this checkpoint")
    return {"config": record["config"], "resources": dict(record.get("resources", {}))}


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
    grafted: Mapping[str, dict] | None = None,
) -> Model:
    """``grafted``: component records (vision) whose objects are copied from another artifact
    (tools/convert/graft.py) instead of converted; the vision record carries its own resources."""
    selected = set(components)
    if "text" not in selected or selected - {"text", "mtp", "vision"}:
        raise ValueError("Gemma 4 supports the text, mtp, and vision components")
    companions = {} if companions is None else dict(companions)
    grafted = {} if grafted is None else dict(grafted)
    if set(grafted) - {"vision"} or set(grafted) & selected:
        raise ValueError("Gemma 4 grafts only the vision component, and not one it also converts")
    if set(companions) - {"mtp"} or ("mtp" in selected) != ("mtp" in companions):
        raise ValueError("Gemma 4 mtp requires --source mtp=ASSISTANT and nothing else")
    config = text_config(base.config)
    records = {"text": {"config": config}}
    if "mtp" in selected:
        records["mtp"] = {
            "config": assistant_config(companions["mtp"].config, base.config, config),
            "target": "text",
        }
    if "vision" in selected:
        records["vision"] = {"config": vision_config(base.config, config)}
    elif "vision" in grafted:
        records["vision"] = _grafted_vision_record(grafted["vision"], base.config, config)
    template = resource_paths(base.root, resource_overrides)["chat_template.jinja"]
    if not template.is_file():
        raise ValueError(f"chat template not found: {template}; pass --resource chat_template.jinja=PATH")
    overrides = {**dict(resource_overrides or {}), "chat_template.jinja": template}
    refs, resources, count, special = load_resources(
        base.root,
        vocab_size=config["vocab_size"],
        architecture=config["architectures"][0],
        overrides=overrides,
    )
    records["text"]["resources"] = refs["text"]
    if "vision" in selected:
        processor = base.root / "processor_config.json"
        data = processor.read_bytes()
        if not data:
            raise ValueError(f"{processor}: resource is empty")
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"{processor}: resource must contain a JSON object")
        image = parsed.get("image_processor")
        vision = records["vision"]["config"]
        if (
            not isinstance(image, dict)
            or image.get("patch_size") != vision["patch_size"]
            or image.get("pooling_kernel_size") != vision["pooling_kernel_size"]
        ):
            raise ValueError(f"{processor}: patch or pool size differs from vision_config")
        object_id = "resource/vision/processor_config.json"
        records["vision"]["resources"] = {"processor_config.json": object_id}
        resources[object_id] = data
    model = Model(
        records,
        resources=resources,
        token_count=count,
        special_token_ids=special,
        grafted=tuple(component for component in ("vision",) if component in grafted),
    )
    builder = _Builder(model, base)
    hidden = config["hidden_size"]
    vocab = config["vocab_size"]
    heads = config["num_attention_heads"]
    intermediate = config["intermediate_size"]
    prefix = "model.language_model."
    normalizer = config["embed_normalizer"]
    builder.add(
        "text/token_embedding",
        prefix + "embed_tokens.weight",
        (vocab, hidden),
        transform=lambda source: _scale_bf16(source, normalizer),
    )
    builder.add(
        "text/output_head",
        prefix + "embed_tokens.weight",
        (vocab, hidden),
        inputs=("text/final_hidden",),
    )
    builder.add("text/final_norm", prefix + "norm.weight", (hidden,))
    perm = prope_perm(config["global_head_dim"], config["partial_rotary_factor"])
    for index, kind in enumerate(config["layer_types"]):
        global_layer = kind == "full_attention"
        dim = config["global_head_dim"] if global_layer else config["head_dim"]
        kv = (
            config["num_global_key_value_heads"]
            if global_layer
            else config["num_key_value_heads"]
        )
        stem = f"text/layers/{index}/"
        src = prefix + f"layers.{index}."
        q_rows, k_rows = heads * dim, kv * dim
        for role, rows, groups, source_name in (
            ("query", q_rows, heads, "q_proj"),
            ("key", k_rows, kv, "k_proj"),
        ):
            builder.add(
                stem + "attention/" + role,
                src + f"self_attn.{source_name}.weight",
                (rows, hidden),
                transform=(
                    (lambda source, groups=groups: _permute_rows(source, groups, perm))
                    if global_layer
                    else None
                ),
                inputs=(stem + "mixer_input",),
            )
        if not global_layer:
            builder.add(
                stem + "attention/value",
                src + "self_attn.v_proj.weight",
                (k_rows, hidden),
                inputs=(stem + "mixer_input",),
            )
        for role, source_name in (("query_norm", "q_norm"), ("key_norm", "k_norm")):
            builder.add(
                stem + "attention/" + role,
                src + f"self_attn.{source_name}.weight",
                (dim,),
                transform=(
                    (lambda source: _permute_vector(source, perm))
                    if global_layer
                    else None
                ),
            )
        builder.add(
            stem + "attention/output",
            src + "self_attn.o_proj.weight",
            (hidden, q_rows),
            transform=(
                (lambda source: _permute_cols(source, heads, perm))
                if global_layer
                else None
            ),
            inputs=(stem + "attention_output",),
        )
        for role in ("gate", "up"):
            builder.add(
                stem + "mlp/" + role,
                src + f"mlp.{role}_proj.weight",
                (intermediate, hidden),
                inputs=(stem + "ffn_input",),
            )
        builder.add(
            stem + "mlp/down",
            src + "mlp.down_proj.weight",
            (hidden, intermediate),
            inputs=(stem + "mlp/product",),
        )
        if config.get("enable_moe_block"):
            experts = config["num_experts"]
            moe_intermediate = config["moe_intermediate_size"]
            bank_shape = (experts, hidden, moe_intermediate)

            def _bank_unread(begin, end):
                raise ValueError("the expert bank is packed by its conversion method, not read as a dense tensor")

            builder.add_source(
                stem + "experts",
                LogicalSource(bank_shape, f"gemma4_expert_bank(layer={index})", _bank_unread),
                direct="q4_g64_fp16",
            )
            builder.add(
                stem + "router/proj",
                src + "router.proj.weight",
                (experts, hidden),
            )
            builder.add(stem + "router/scale", src + "router.scale", (hidden,))
            builder.add(stem + "router/per_expert_scale", src + "router.per_expert_scale", (experts,))
            builder.add(
                stem + "post_feedforward_norm_1",
                src + "post_feedforward_layernorm_1.weight",
                (hidden,),
            )
            builder.add(
                stem + "pre_feedforward_norm_2",
                src + "pre_feedforward_layernorm_2.weight",
                (hidden,),
            )
            builder.add(
                stem + "post_feedforward_norm_2",
                src + "post_feedforward_layernorm_2.weight",
                (hidden,),
            )
        for role, source_name in (
            ("input_norm", "input_layernorm"),
            ("post_attention_norm", "post_attention_layernorm"),
            ("pre_feedforward_norm", "pre_feedforward_layernorm"),
            ("post_feedforward_norm", "post_feedforward_layernorm"),
        ):
            builder.add(stem + role, src + source_name + ".weight", (hidden,))
        builder.add(
            stem + "layer_scalar",
            src + "layer_scalar",
            (1,),
            direct="bf16" if config.get("enable_moe_block") else "fp32",
        )
        qkv = [stem + "attention/query", stem + "attention/key"]
        if not global_layer:
            qkv.append(stem + "attention/value")
        builder.group(*qkv)
        builder.group(stem + "mlp/gate", stem + "mlp/up")
    if "mtp" in selected:
        _add_assistant(_Builder(model, companions["mtp"]), records["mtp"]["config"], perm)
    if "vision" in selected:
        _add_vision(builder, records["vision"]["config"])
    _annotate_k_norm(model)
    if prod(model.parameters["text/token_embedding"].shape) <= 0:
        raise ValueError("empty Gemma 4 embedding")
    return model
