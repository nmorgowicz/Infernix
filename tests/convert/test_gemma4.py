from __future__ import annotations

import json
from pathlib import Path

import pytest
from safetensors.torch import save_file
import torch

from tools.artifact.reader import Artifact
from tools.convert.gemma4 import build_model, embed_normalizer, prope_perm
from tools.convert.official_recipes import gemma4_31b_bf16
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource


# Every packed parent needs N % 128 and K % 128 (row_split_k128_v1 pads K to 128).
DIMS = {"hidden": 128, "inter": 64, "dim": 128}


def _config(hidden=16, inter=32, dim=8, vision=False, vision_dims=None):
    config = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "hidden_size": hidden,
            "vocab_size": 8,
            "num_hidden_layers": 2,
            "max_position_embeddings": 128,
            "intermediate_size": inter,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "head_dim": dim,
            "global_head_dim": dim,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 32,
            "hidden_activation": "gelu_pytorch_tanh",
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "tie_word_embeddings": True,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        },
    }
    if vision:
        v_hidden, v_inter, v_dim, patch, pos = vision_dims or (8, 16, 4, 2, 8)
        config.update(
            {
                "boi_token_id": 5,
                "eoi_token_id": 6,
                "image_token_id": 7,
                "vision_soft_tokens_per_image": 4,
                "vision_config": {
                    "hidden_size": v_hidden,
                    "intermediate_size": v_inter,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": v_dim,
                    "patch_size": patch,
                    "pooling_kernel_size": 3,
                    "position_embedding_size": pos,
                    "hidden_activation": "gelu_pytorch_tanh",
                    "rms_norm_eps": 1e-6,
                    "standardize": True,
                    "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
                },
            }
        )
    return config


def _checkpoint(path, hidden=16, inter=32, dim=8, vision=False, vision_dims=None):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(_config(hidden, inter, dim, vision=vision, vision_dims=vision_dims)))
    vocab = 8
    tensors = {
        "model.language_model.embed_tokens.weight": torch.arange(vocab * hidden)
        .reshape(vocab, hidden)
        .to(torch.bfloat16),
        "model.language_model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
    }
    for index, global_layer in ((0, False), (1, True)):
        src = f"model.language_model.layers.{index}."
        kv = 1 if global_layer else 2
        q_rows, k_rows = 2 * dim, kv * dim
        tensors[src + "self_attn.q_proj.weight"] = torch.arange(q_rows * hidden).reshape(
            q_rows, hidden
        ).to(torch.bfloat16)
        tensors[src + "self_attn.k_proj.weight"] = (
            torch.arange(k_rows * hidden).reshape(k_rows, hidden) + 3
        ).to(torch.bfloat16)
        if not global_layer:
            tensors[src + "self_attn.v_proj.weight"] = torch.arange(
                k_rows * hidden
            ).reshape(k_rows, hidden).to(torch.bfloat16)
        tensors[src + "self_attn.o_proj.weight"] = torch.arange(hidden * q_rows).reshape(
            hidden, q_rows
        ).to(torch.bfloat16)
        tensors[src + "self_attn.q_norm.weight"] = torch.arange(dim).to(torch.bfloat16)
        key_norm = (
            torch.full((dim,), 0.5, dtype=torch.bfloat16)
            if global_layer
            else torch.arange(dim).to(torch.bfloat16)
        )
        tensors[src + "self_attn.k_norm.weight"] = key_norm
        for role in ("gate", "up"):
            tensors[src + f"mlp.{role}_proj.weight"] = torch.ones(
                inter, hidden, dtype=torch.bfloat16
            )
        tensors[src + "mlp.down_proj.weight"] = torch.ones(
            hidden, inter, dtype=torch.bfloat16
        )
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            tensors[src + name + ".weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[src + "layer_scalar"] = torch.tensor([0.25], dtype=torch.float32)
    if vision:
        v_hidden, v_inter, v_dim, patch, pos = vision_dims or (8, 16, 4, 2, 8)
        pixels = 3 * patch * patch
        q_rows = 2 * v_dim
        tensors["model.embed_vision.embedding_projection.weight"] = torch.arange(
            hidden * v_hidden
        ).reshape(hidden, v_hidden).to(torch.bfloat16)
        tensors["model.vision_tower.patch_embedder.input_proj.weight"] = torch.arange(
            v_hidden * pixels
        ).reshape(v_hidden, pixels).to(torch.bfloat16)
        tensors["model.vision_tower.patch_embedder.position_embedding_table"] = torch.arange(
            2 * pos * v_hidden
        ).reshape(2, pos, v_hidden).to(torch.bfloat16)
        tensors["model.vision_tower.std_bias"] = torch.arange(v_hidden).to(torch.bfloat16)
        tensors["model.vision_tower.std_scale"] = (torch.arange(v_hidden) + 1).to(
            torch.bfloat16
        )
        src = "model.vision_tower.encoder.layers.0."
        tensors[src + "self_attn.q_proj.linear.weight"] = torch.arange(
            q_rows * v_hidden
        ).reshape(q_rows, v_hidden).to(torch.bfloat16)
        tensors[src + "self_attn.k_proj.linear.weight"] = (
            torch.arange(q_rows * v_hidden).reshape(q_rows, v_hidden) + 1
        ).to(torch.bfloat16)
        tensors[src + "self_attn.v_proj.linear.weight"] = (
            torch.arange(q_rows * v_hidden).reshape(q_rows, v_hidden) + 2
        ).to(torch.bfloat16)
        tensors[src + "self_attn.o_proj.linear.weight"] = torch.arange(
            v_hidden * q_rows
        ).reshape(v_hidden, q_rows).to(torch.bfloat16)
        tensors[src + "self_attn.q_norm.weight"] = torch.arange(v_dim).to(torch.bfloat16)
        tensors[src + "self_attn.k_norm.weight"] = torch.arange(v_dim).to(torch.bfloat16)
        for role in ("gate", "up"):
            tensors[src + f"mlp.{role}_proj.linear.weight"] = torch.ones(
                v_inter, v_hidden, dtype=torch.bfloat16
            )
        tensors[src + "mlp.down_proj.linear.weight"] = torch.ones(
            v_hidden, v_inter, dtype=torch.bfloat16
        )
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            tensors[src + name + ".weight"] = torch.ones(v_hidden, dtype=torch.bfloat16)
    save_file(tensors, path / "model.safetensors")
    for role, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(8)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {"eos_token_id": 1},
    }.items():
        (path / role).write_text(json.dumps(value))
    (path / "chat_template.jinja").write_text("{{ messages }}")
    if vision:
        (path / "processor_config.json").write_text(
            json.dumps(
                {
                    "image_processor": {
                        "patch_size": patch,
                        "pooling_kernel_size": 3,
                        "image_seq_length": 4,
                        "image_processor_type": "Gemma4ImageProcessor",
                    }
                }
            )
        )
    return SafetensorsSource(path)


def _values(model, name):
    parameter = model.parameters[name]
    return parameter.source.values().reshape(parameter.shape)


def test_mapping_scales_embedding_and_permutes_global_rope(tmp_path):
    with _checkpoint(tmp_path / "source") as source:
        model = build_model(source)
        scale = torch.tensor(embed_normalizer(16), dtype=torch.float32).to(
            torch.bfloat16
        )
        raw = source.read_flat(
            "model.language_model.embed_tokens.weight", 0, 8 * 16
        ).reshape(8, 16)
        assert torch.equal(_values(model, "text/token_embedding"), raw.to(torch.bfloat16) * scale)
        assert torch.equal(_values(model, "text/output_head"), raw)
        perm = prope_perm(8, 0.25)
        q = source.read_flat(
            "model.language_model.layers.1.self_attn.q_proj.weight", 0, 16 * 16
        ).reshape(2, 8, 16)
        got = _values(model, "text/layers/1/attention/query").reshape(2, 8, 16)
        assert torch.equal(got, q[:, perm, :])
        restored = got[:, torch.argsort(perm), :].reshape(16, 16)
        assert torch.equal(restored, q.reshape(16, 16))
        o = source.read_flat(
            "model.language_model.layers.1.self_attn.o_proj.weight", 0, 16 * 16
        ).reshape(16, 2, 8)
        got_o = _values(model, "text/layers/1/attention/output").reshape(16, 2, 8)
        assert torch.equal(got_o, o[:, :, perm])
        sliding = source.read_flat(
            "model.language_model.layers.0.self_attn.q_proj.weight", 0, 16 * 16
        ).reshape(16, 16)
        assert torch.equal(_values(model, "text/layers/0/attention/query"), sliding)
        assert "text/layers/1/attention/value" not in model.parameters
        assert model.config["global_k_norm_scalar"] == {"1": 0.5}
        assert model.config["prope_rotary_dim"] == 2
        assert model.parameters["text/layers/0/layer_scalar"].direct_format == "fp32"


def test_bf16_recipe_rereads_scaled_embedding(tmp_path):
    with _checkpoint(tmp_path / "source") as source:
        model = build_model(source)
        recipe = Recipe(model)
        gemma4_31b_bf16(model, recipe, {"base": source})
        out = tmp_path / "gemma.ninfer"
        convert(model, recipe, out, device="cpu", rows_per_chunk=4)
    with Artifact(out) as artifact:
        assert artifact.directory.components["text"]["config"]["embed_normalizer"] == (
            embed_normalizer(16)
        )
        binding = artifact.directory.bindings["text/token_embedding"]
        obj = artifact.by_id[binding["object"]]
        raw = artifact.read_object(obj.id)
        stored = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(
            obj.shape
        )
        scale = torch.tensor(embed_normalizer(16), dtype=torch.float32).to(
            torch.bfloat16
        )
        expect = (
            torch.arange(8 * 16).reshape(8, 16).to(torch.bfloat16) * scale
        )
        assert torch.equal(stored, expect)


def _objects(artifact, name):
    binding = artifact.directory.bindings[name]
    if "object" in binding:
        return [(binding["object"], None)]
    return [(part["object"], tuple(part["range"])) for part in binding["parts"]]


def _packed(artifact, names):
    """Assert `names` fill one stored object in order and return that object."""
    parts = [_objects(artifact, name) for name in names]
    assert all(len(part) == 1 for part in parts)
    objects = {part[0][0] for part in parts}
    assert len(objects) == 1
    cursor = 0
    for part in parts:
        begin, end = part[0][1]
        assert begin == cursor
        cursor = end
    obj = artifact.by_id[objects.pop()]
    assert cursor == obj.shape[0] * obj.shape[1]
    return obj


def test_fp8_recipe_packs_qkv_and_gate_up_and_shares_the_vocabulary(tmp_path):
    from tools.convert.official_recipes import gemma4_31b_fp8

    trunk = "fp8_e4m3fn_row_bf16"
    with _checkpoint(tmp_path / "source", **DIMS) as source:
        model = build_model(source)
        recipe = Recipe(model)
        gemma4_31b_fp8(model, recipe, {"base": source})
        out = tmp_path / "gemma.ninfer"
        convert(model, recipe, out, device="cpu", rows_per_chunk=128)
    with Artifact(out) as artifact:
        sliding = "text/layers/0/"
        qkv = _packed(artifact, [sliding + "attention/" + r for r in ("query", "key", "value")])
        assert qkv.format == trunk and tuple(qkv.shape) == (768, 128)
        global_qk = _packed(artifact, ["text/layers/1/attention/query", "text/layers/1/attention/key"])
        assert global_qk.format == trunk and tuple(global_qk.shape) == (384, 128)
        for layer in (0, 1):
            gate_up = _packed(artifact, [f"text/layers/{layer}/mlp/gate", f"text/layers/{layer}/mlp/up"])
            assert gate_up.format == trunk and tuple(gate_up.shape) == (128, 128)
            down = artifact.by_id[_objects(artifact, f"text/layers/{layer}/mlp/down")[0][0]]
            assert down.format == trunk
        for edge in ("text/token_embedding", "text/output_head"):
            assert artifact.by_id[_objects(artifact, edge)[0][0]].format == "fp8_e4m3fn_row_bf16"
        # One vocabulary table: the embedding binds the head's object.
        assert _objects(artifact, "text/token_embedding") == _objects(artifact, "text/output_head")
        norm = artifact.by_id[_objects(artifact, "text/final_norm")[0][0]]
        assert norm.format == "bf16"
        scalar = artifact.by_id[_objects(artifact, "text/layers/0/layer_scalar")[0][0]]
        assert scalar.format == "fp32" and tuple(scalar.shape) == (1,)


def test_the_chat_template_is_embedded_by_default_and_overridable(tmp_path):
    from tools.convert.gemma4 import DEFAULT_CHAT_TEMPLATE

    with _checkpoint(tmp_path / "source") as source:
        model = build_model(source)
        default = model.resources["resource/text/chat_template.jinja"]
        assert default == DEFAULT_CHAT_TEMPLATE.read_bytes()
        assert default != (source.root / "chat_template.jinja").read_bytes()
        assert model.components["text"]["resources"]["chat_template.jinja"] == "resource/text/chat_template.jinja"
        assert model.resources["resource/text/generation_config.json"] == b'{"eos_token_id": 1}'
        own = tmp_path / "own.jinja"
        own.write_bytes(b"{{ bos_token }}")
        model = build_model(source, resource_overrides={"chat_template.jinja": own})
        assert model.resources["resource/text/chat_template.jinja"] == b"{{ bos_token }}"
        with pytest.raises(ValueError, match="chat template not found"):
            build_model(source, resource_overrides={"chat_template.jinja": tmp_path / "missing.jinja"})


def test_a8_override_allows_a8_on_fp8_layer_projections(tmp_path):
    from tools.convert.official_recipes import gemma4_31b_fp8, gemma4_fp8_a8

    with _checkpoint(tmp_path / "source", **DIMS) as source:
        model = build_model(source)
        recipe = Recipe(model)
        sources = {"base": source}
        gemma4_31b_fp8(model, recipe, sources)
        gemma4_fp8_a8(model, recipe, sources)
        out = tmp_path / "gemma.ninfer"
        convert(model, recipe, out, device="cpu", rows_per_chunk=128)
    with Artifact(out) as artifact:
        uses = artifact.directory.uses
        for use in uses:
            a8 = use["parameter"].startswith("text/layers/")
            assert use["activation_policy"] == ("AllowA8" if a8 else "A16Only")
            assert not use.get("auxiliaries")
        assert any(use["parameter"] == "text/output_head" for use in uses)


def _assistant_config(hidden=8, backbone=16, dim=8, window=32):
    return {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": backbone,
        "use_ordered_embeddings": False,
        "tie_word_embeddings": True,
        "text_config": {
            "hidden_size": hidden,
            "intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "num_kv_shared_layers": 2,
            "head_dim": dim,
            "global_head_dim": dim,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": window,
            "vocab_size": 8,
            "hidden_activation": "gelu_pytorch_tanh",
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": None,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        },
    }


def _assistant(path, **config):
    path.mkdir()
    settings = _assistant_config(**config)
    (path / "config.json").write_text(json.dumps(settings))
    text = settings["text_config"]
    hidden, dim = text["hidden_size"], text["head_dim"]
    backbone = settings["backbone_hidden_size"]
    tensors = {
        "model.embed_tokens.weight": torch.arange(8 * hidden).reshape(8, hidden).to(torch.bfloat16),
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "pre_projection.weight": torch.ones(hidden, 2 * backbone, dtype=torch.bfloat16),
        "post_projection.weight": torch.ones(backbone, hidden, dtype=torch.bfloat16),
    }
    for index in range(2):
        src = f"model.layers.{index}."
        q_rows = 2 * dim
        tensors[src + "self_attn.q_proj.weight"] = torch.arange(q_rows * hidden).reshape(
            q_rows, hidden
        ).to(torch.bfloat16)
        tensors[src + "self_attn.q_norm.weight"] = torch.arange(dim).to(torch.bfloat16)
        tensors[src + "self_attn.o_proj.weight"] = torch.arange(hidden * q_rows).reshape(
            hidden, q_rows
        ).to(torch.bfloat16)
        for role in ("gate", "up"):
            tensors[src + f"mlp.{role}_proj.weight"] = torch.ones(16, hidden, dtype=torch.bfloat16)
        tensors[src + "mlp.down_proj.weight"] = torch.ones(hidden, 16, dtype=torch.bfloat16)
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            tensors[src + name + ".weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[src + "layer_scalar"] = torch.tensor([0.5], dtype=torch.bfloat16)
    save_file(tensors, path / "model.safetensors")
    return SafetensorsSource(path)


def test_assistant_reads_target_kv_and_permutes_global_queries(tmp_path):
    from tools.convert.official_recipes import gemma4_31b_fp8, gemma4_fp8_a8

    with _checkpoint(tmp_path / "source", **DIMS) as source, _assistant(
        tmp_path / "assistant", dim=128, backbone=128
    ) as assistant:
        model = build_model(source, components=("text", "mtp"), companions={"mtp": assistant})
        config = model.components["mtp"]["config"]
        assert config["kv_source_layers"] == [0, 1]
        assert config["backbone_hidden_size"] == 128
        assert config["prope_rotary_dim"] == model.config["prope_rotary_dim"]
        perm = prope_perm(128, 0.25)
        q = assistant.read_flat("model.layers.1.self_attn.q_proj.weight", 0, 256 * 8).reshape(
            2, 128, 8
        )
        got = _values(model, "mtp/layers/1/attention/query").reshape(2, 128, 8)
        assert torch.equal(got, q[:, perm, :])
        o = assistant.read_flat("model.layers.1.self_attn.o_proj.weight", 0, 8 * 256).reshape(
            8, 2, 128
        )
        got_o = _values(model, "mtp/layers/1/attention/output").reshape(8, 2, 128)
        assert torch.equal(got_o, o[:, :, perm])
        sliding = assistant.read_flat("model.layers.0.self_attn.q_proj.weight", 0, 256 * 8)
        assert torch.equal(_values(model, "mtp/layers/0/attention/query").reshape(-1), sliding)
        head = assistant.read_flat("model.embed_tokens.weight", 0, 64)
        assert torch.equal(_values(model, "mtp/output_head").reshape(-1), head)
        recipe = Recipe(model)
        sources = {"base": source, "mtp": assistant}
        gemma4_31b_fp8(model, recipe, sources)
        gemma4_fp8_a8(model, recipe, sources)
        out = tmp_path / "gemma.ninfer"
        convert(model, recipe, out, device="cpu", rows_per_chunk=128)
    with Artifact(out) as artifact:
        assert artifact.directory.components["mtp"]["target"] == "text"
        assert artifact.by_id[_objects(artifact, "mtp/input_projection")[0][0]].format == "bf16"
        assert artifact.by_id[_objects(artifact, "mtp/output_head")[0][0]].format == (
            "fp8_e4m3fn_row_bf16"
        )
        assert artifact.by_id[_objects(artifact, "mtp/layers/1/attention/query")[0][0]].format == (
            "bf16"
        )
        _packed(artifact, ["mtp/layers/0/mlp/gate", "mtp/layers/0/mlp/up"])
        for use in artifact.directory.uses:
            if use["parameter"].startswith("mtp/"):
                assert use["activation_policy"] == "A16Only"


def test_assistant_must_match_target_attention(tmp_path):
    with _checkpoint(tmp_path / "source") as source, _assistant(
        tmp_path / "assistant", window=16
    ) as assistant:
        with pytest.raises(ValueError, match="sliding_window"):
            build_model(source, components=("text", "mtp"), companions={"mtp": assistant})


def test_mtp_component_requires_assistant_source(tmp_path):
    with _checkpoint(tmp_path / "source") as source:
        with pytest.raises(ValueError, match="source mtp"):
            build_model(source, components=("text", "mtp"))


def test_vision_maps_clippable_linears_and_constant_scalar(tmp_path):
    with _checkpoint(tmp_path / "source", vision=True) as source:
        model = build_model(source, components=("text", "vision"))
        cfg = model.components["vision"]["config"]
        assert cfg["patch_pixels"] == 12
        assert cfg["image_token_id"] == 7
        assert cfg["boi_token_id"] == 5
        assert cfg["eoi_token_id"] == 6
        assert cfg["attention_scale"] == 1.0
        assert cfg["text_hidden_size"] == 16
        raw = source.read_flat(
            "model.vision_tower.patch_embedder.input_proj.weight", 0, 8 * 12
        )
        assert torch.equal(_values(model, "vision/patch_projection").reshape(-1), raw)
        table = source.read_flat(
            "model.vision_tower.patch_embedder.position_embedding_table", 0, 2 * 8 * 8
        )
        assert torch.equal(_values(model, "vision/position_table").reshape(-1), table)
        q = source.read_flat(
            "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
            0,
            8 * 8,
        )
        assert torch.equal(_values(model, "vision/layers/0/attention/query").reshape(-1), q)
        proj = source.read_flat("model.embed_vision.embedding_projection.weight", 0, 16 * 8)
        assert torch.equal(_values(model, "vision/embedding_projection").reshape(-1), proj)
        scale = source.read_flat("model.vision_tower.std_scale", 0, 8)
        assert torch.equal(_values(model, "vision/std_scale").reshape(-1), scale)
        assert torch.equal(_values(model, "vision/layers/0/layer_scalar"), torch.ones(1))
        assert model.parameters["vision/layers/0/layer_scalar"].direct_format == "fp32"
        assert "vision/layers/0/attention/value" in model.parameters
        assert (
            "vision/layers/0/attention/query",
            "vision/layers/0/attention/key",
            "vision/layers/0/attention/value",
        ) in model.packing_groups
        assert (
            model.components["vision"]["resources"]["processor_config.json"]
            == "resource/vision/processor_config.json"
        )
        recipe = Recipe(model)
        gemma4_31b_bf16(model, recipe, {"base": source})
        out = tmp_path / "gemma.ninfer"
        convert(model, recipe, out, device="cpu", rows_per_chunk=4)
    with Artifact(out) as artifact:
        assert artifact.directory.components["vision"]["config"]["head_dim"] == 4
        stored = torch.frombuffer(
            bytearray(artifact.read_object(artifact.directory.bindings["vision/patch_projection"]["object"])),
            dtype=torch.bfloat16,
        ).reshape(8, 12)
        assert torch.equal(stored, torch.arange(8 * 12).reshape(8, 12).to(torch.bfloat16))
        scalar = torch.frombuffer(
            bytearray(artifact.read_object(artifact.directory.bindings["vision/layers/0/layer_scalar"]["object"])),
            dtype=torch.float32,
        )
        assert torch.equal(scalar, torch.ones(1))
        _packed(
            artifact,
            [
                "vision/layers/0/attention/query",
                "vision/layers/0/attention/key",
                "vision/layers/0/attention/value",
            ],
        )
        _packed(artifact, ["vision/layers/0/mlp/gate", "vision/layers/0/mlp/up"])


def test_vision_component_requires_processor(tmp_path):
    with _checkpoint(tmp_path / "source", vision=True) as source:
        (source.root / "processor_config.json").unlink()
        with pytest.raises(FileNotFoundError):
            build_model(source, components=("text", "vision"))


def test_vision_without_text_is_rejected(tmp_path):
    with _checkpoint(tmp_path / "source", vision=True) as source:
        with pytest.raises(ValueError, match="text, mtp, and vision"):
            build_model(source, components=("vision",))


def test_26b_config_moe_route_is_admitted_only_with_explicit_k_equals_v():
    from tools.convert.gemma4 import text_config

    source = _config(hidden=2816, inter=2112, dim=256)
    source["text_config"].update(
        enable_moe_block=True,
        attention_k_eq_v=True,
        num_experts=128,
        top_k_experts=8,
        moe_intermediate_size=704,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        global_head_dim=512,
        num_hidden_layers=30,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 5,
    )
    config = text_config(source)
    assert config["enable_moe_block"] is True
    assert config["attention_k_eq_v"] is True
    assert config["num_experts"] == 128

    source["text_config"]["attention_k_eq_v"] = False
    with pytest.raises(ValueError, match="attention_k_eq_v"):
        text_config(source)


@pytest.mark.parametrize("ordered", [False, True])
def test_assistant_centroid_fields_follow_ordered_embedding_flag(tmp_path, ordered):
    with _checkpoint(tmp_path / "source") as source, _assistant(tmp_path / "assistant") as assistant:
        assistant.config.update(
            num_centroids=2048, centroid_intermediate_top_k=32, use_ordered_embeddings=ordered
        )
        if ordered:
            with pytest.raises(ValueError, match="centroid head is not in this adapter"):
                build_model(source, components=("text", "mtp"), companions={"mtp": assistant})
        else:
            model = build_model(source, components=("text", "mtp"), companions={"mtp": assistant})
            assert model.components["mtp"]["config"]["kv_source_layers"] == [0, 1]
            assert torch.equal(
                _values(model, "mtp/output_head").reshape(-1),
                assistant.read_flat("model.embed_tokens.weight", 0, 64),
            )


# A tower whose hidden size is a Q8 group multiple: hidden 32 = 2 heads x head_dim 16, patch 16 (K = 768),
# intermediate 64. The published tower's shapes are in `VISION_TOWER_DIMS`.
VISION_Q8_DIMS = (32, 64, 16, 16, 8)
VISION_TOWER_DIMS = {
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_hidden_layers": 27,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "head_dim": 72,
    "patch_size": 16,
    "pooling_kernel_size": 3,
    "position_embedding_size": 10240,
    "hidden_activation": "gelu_pytorch_tanh",
    "rms_norm_eps": 1e-6,
    "standardize": True,
    "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
}


def _text_artifact(tmp_path, source, name="text"):
    model = build_model(source)
    recipe = Recipe(model)
    gemma4_31b_bf16(model, recipe, {"base": source})
    out = tmp_path / f"{name}.ninfer"
    convert(model, recipe, out, device="cpu", rows_per_chunk=4)
    return out


def _tower_artifact(tmp_path, source, tower):
    from tools.convert.gemma4 import build_vision_model, vision_tower_recipe

    model = build_vision_model(source)
    recipe = Recipe(model)
    vision_tower_recipe(model, recipe, tower)
    out = tmp_path / f"tower-{tower}.ninfer"
    convert(model, recipe, out, device="cpu", rows_per_chunk=4)
    return out


def test_vision_tower_q8_recipe_uses_the_documented_classes(tmp_path):
    from tools.convert.gemma4 import vision_tower_recipe

    with _checkpoint(tmp_path / "source", hidden=32, inter=64, dim=16, vision=True,
                     vision_dims=VISION_Q8_DIMS) as source:
        model = build_model(source, components=("text", "vision"))

        def stored(recipe, name):
            return recipe.selections[name][0].format

        recipe = Recipe(model)
        vision_tower_recipe(model, recipe, "q8")
        for role in ("query", "key", "value", "output"):
            assert stored(recipe, f"vision/layers/0/attention/{role}") == "q8_g32_fp16"
        for role in ("gate", "up"):
            assert stored(recipe, f"vision/layers/0/mlp/{role}") == "q8_g32_fp16"
        assert stored(recipe, "vision/layers/0/mlp/down") == "fp8_e4m3fn_row_bf16"
        assert stored(recipe, "vision/patch_projection") == "q8_g32_fp16"
        assert stored(recipe, "vision/embedding_projection") == "q8_g32_fp16"
        for name in ("vision/position_table", "vision/std_bias", "vision/std_scale",
                     "vision/layers/0/input_norm", "vision/layers/0/attention/query_norm",
                     "vision/layers/0/layer_scalar"):
            assert stored(recipe, name) == model.parameters[name].direct_format
        for name, parameter in model.parameters.items():
            if name.startswith("vision/") and parameter.projection:
                for input_name in parameter.inputs:
                    assert recipe.policies[(name, input_name)] == "A16Only"

        # bf16 is a no-op: every parameter keeps the checkpoint's stored format.
        recipe = Recipe(model)
        vision_tower_recipe(model, recipe, "bf16")
        for name, parameter in model.parameters.items():
            if name.startswith("vision/"):
                assert stored(recipe, name) == parameter.direct_format

        # fp8 stores every tower matrix per-row, `mlp/down` included.
        recipe = Recipe(model)
        vision_tower_recipe(model, recipe, "fp8")
        for name, parameter in model.parameters.items():
            if name.startswith("vision/") and parameter.projection:
                assert stored(recipe, name) == "fp8_e4m3fn_row_bf16"

        with pytest.raises(ValueError, match="--vision-tower"):
            vision_tower_recipe(model, Recipe(model), "q4")


def test_graft_appends_vision_without_touching_the_text_bytes(tmp_path):
    from tools.artifact.schema import binding_parts
    from tools.convert.graft import Graft, graft_artifacts

    with _checkpoint(tmp_path / "source", hidden=32, inter=64, dim=16, vision=True,
                     vision_dims=VISION_Q8_DIMS) as source:
        text = _text_artifact(tmp_path, source)
        tower = _tower_artifact(tmp_path, source, "q8")
    grafted = tmp_path / "text-vision.ninfer"
    with Artifact(text) as base, Artifact(tower) as tower_artifact:
        graft_artifacts(base, [Graft.read(tower_artifact, "vision")], grafted)
    with Artifact(text) as base, Artifact(tower) as tower_artifact, Artifact(grafted) as after:
        assert set(after.directory.components) == {"text", "vision"}
        assert after.directory.components["text"] == base.directory.components["text"]
        assert after.directory.components["vision"] == tower_artifact.directory.components["vision"]
        vision_ids = {
            object_id
            for name, binding in after.directory.bindings.items() if name.startswith("vision/")
            for object_id, _, _ in binding_parts(binding, after.by_id, name)
        }
        resource_id = after.directory.components["vision"]["resources"]["processor_config.json"]
        assert resource_id == "resource/vision/processor_config.json"
        vision_ids.add(resource_id)
        # Every pre-existing object's bytes and offset survive; the new objects follow them.
        for obj in base.directory.objects:
            assert obj.id not in vision_ids
            assert after.read_object(obj.id) == base.read_object(obj.id)
            assert after.by_id[obj.id].offset == obj.offset
        assert after.read_object(resource_id) == tower_artifact.read_object(resource_id)
        # The appended tower is the micro-artifact's stored bytes under fresh ids.
        for name, binding in after.directory.bindings.items():
            if not name.startswith("vision/"):
                continue
            got = [(after.read_object(o), b, e) for o, b, e in binding_parts(binding, after.by_id, name)]
            want = [
                (tower_artifact.read_object(o), b, e)
                for o, b, e in binding_parts(tower_artifact.directory.bindings[name], tower_artifact.by_id, name)
            ]
            assert got == want
        assert {after.by_id[o].format for o, _, _ in binding_parts(
            after.directory.bindings["vision/layers/0/attention/query"], after.by_id, "q")} == {"q8_g32_fp16"}
        assert {after.by_id[o].format for o, _, _ in binding_parts(
            after.directory.bindings["vision/layers/0/mlp/down"], after.by_id, "d")} == {"fp8_e4m3fn_row_bf16"}
        assert {after.by_id[o].format for o, _, _ in binding_parts(
            after.directory.bindings["vision/position_table"], after.by_id, "p")} == {"bf16"}
        # The text bindings, Uses and metadata are the source artifact's, byte for byte.
        for name in base.directory.bindings:
            assert after.directory.bindings[name] == base.directory.bindings[name]
        assert [u for u in after.directory.uses if not u["parameter"].startswith("vision/")] == list(
            base.directory.uses)
        assert after.directory.metadata == base.directory.metadata
        assert after.directory.payload_bytes > base.directory.payload_bytes


def test_graft_refuses_a_tower_for_another_text_hidden(tmp_path):
    from tools.convert.graft import Graft, graft_artifacts

    with _checkpoint(tmp_path / "source", hidden=32, inter=64, dim=16, vision=True,
                     vision_dims=VISION_Q8_DIMS) as source:
        tower = _tower_artifact(tmp_path, source, "bf16")
    with _checkpoint(tmp_path / "narrow", hidden=64, inter=64, dim=16) as source:
        text = _text_artifact(tmp_path, source)
    out = tmp_path / "refused.ninfer"
    with Artifact(text) as base, Artifact(tower) as tower_artifact:
        with pytest.raises(ValueError, match="projects to 32"):
            graft_artifacts(base, [Graft.read(tower_artifact, "vision")], out)
    assert not out.exists()


def test_vision_only_micro_artifact_stores_one_component(tmp_path, monkeypatch):
    from tools.convert import gemma4_q4_cli

    # The CLI stamps the artifact with the checkout's HEAD and refuses tracked modifications; in-process
    # there is no receipt to stamp, so the revision is stubbed.
    monkeypatch.setattr(gemma4_q4_cli, "checkout_revision", lambda: "test")
    with _checkpoint(tmp_path / "source", hidden=32, inter=64, dim=16, vision=True,
                     vision_dims=VISION_Q8_DIMS):
        out = tmp_path / "tower.ninfer"
        args = gemma4_q4_cli.build_parser().parse_args([
            "convert", "--model", str(tmp_path / "source"), "--out", str(out), "--no-mtp",
            "--vision-only", "--vision-tower", "q8", "--device", "cpu", "--rows-per-chunk", "4",
        ])
        assert gemma4_q4_cli.convert_model(args) is None
    with Artifact(out) as artifact:
        assert set(artifact.directory.components) == {"vision"}
        assert artifact.directory.components["vision"]["resources"]["processor_config.json"] == \
            "resource/vision/processor_config.json"
        assert {obj.id for obj in artifact.directory.objects if obj.id.startswith("resource/")} == {
            "resource/vision/processor_config.json"}
        # No text weight is read or stored.
        assert not any(name.startswith("text/") for name in artifact.directory.bindings)
        assert not any(name.startswith("weight/") for name in artifact.directory.bindings)


def test_vision_tower_size_budget_matches_the_design():
    from tools.artifact.layouts import encoded_size
    from tools.convert.gemma4 import _Builder, _Unread, _add_vision, vision_tower_recipe
    from tools.convert.model import Model
    from tools.convert.recipe import Recipe, default_layout

    def total(text_hidden, tower):
        model = Model({"text": {"config": {"hidden_size": text_hidden}},
                       "vision": {"config": {"model_type": "gemma4_vision", **VISION_TOWER_DIMS,
                                             "text_hidden_size": text_hidden, "patch_pixels": 768,
                                             "default_output_length": 280}}})
        _add_vision(_Builder(model, _Unread()), model.components["vision"]["config"])
        recipe = Recipe(model)
        vision_tower_recipe(model, recipe, tower)
        payload = 0
        for name, parameter in model.parameters.items():
            selection = recipe.selections[name][0]
            layout = selection.layout or default_layout(selection.format)
            payload += encoded_size(layout, selection.format, parameter.shape)
        return payload

    # Design 4.1: 0.626 / 0.599 / 1.151 GB on the 31B and 0.622 / 0.596 / 1.145 GB on the 26B. The Q8 tower
    # is Q8_G32 words for everything but `mlp/down`, which is per-row FP8 because K = 4304 is not a multiple
    # of 32; the position table stays BF16, so MiB are 596.7 / 572.4 / 1098.1 (and 593.7 / 569.6 / 1092.5).
    q8, fp8, bf16 = total(5376, "q8"), total(5376, "fp8"), total(5376, "bf16")
    assert (q8, fp8, bf16) == (625663692, 600256140, 1151487180)
    assert (total(2816, "q8"), total(2816, "fp8"), total(2816, "bf16")) == (
        622530252, 597301900, 1145588940)
    assert round(q8 / 2**20) == 597 and round(fp8 / 2**20) == 572 and round(bf16 / 2**20) == 1098
    assert fp8 < q8 < bf16


def _convert_cli(arguments):
    import os
    import subprocess
    import sys

    return subprocess.run(
        [sys.executable, "-B", "-m", "tools.convert", *arguments],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def test_cli_grafts_the_vision_component_into_a_text_conversion(tmp_path):
    from tools.artifact.schema import binding_parts
    from tools.convert.graft import Graft

    with _checkpoint(tmp_path / "source", hidden=32, inter=64, dim=16, vision=True,
                     vision_dims=VISION_Q8_DIMS) as source:
        tower = _tower_artifact(tmp_path, source, "bf16")
        out = tmp_path / "grafted.ninfer"
        result = _convert_cli([
            "--model", str(source.root), "--recipe", "gemma4_31b_bf16", "--device", "cpu",
            "--graft", f"vision={tower}", "--out", str(out),
        ])
        assert result.returncode == 0, result.stderr
        refused = _convert_cli([
            "--model", str(source.root), "--recipe", "gemma4_31b_bf16", "--device", "cpu",
            "--components", "text,vision", "--graft", f"vision={tower}", "--out",
            str(tmp_path / "both.ninfer"),
        ])
        assert refused.returncode != 0
        assert "not also converted" in refused.stderr, refused.stderr
    with Artifact(out) as artifact, Artifact(tower) as tower_artifact:
        assert set(artifact.directory.components) == {"text", "vision"}
        assert artifact.directory.components["vision"] == tower_artifact.directory.components["vision"]
        assert artifact.read_object("resource/vision/processor_config.json") == \
            tower_artifact.read_object("resource/vision/processor_config.json")
        for name, binding in artifact.directory.bindings.items():
            if not name.startswith("vision/"):
                continue
            got = [(artifact.read_object(o), b, e) for o, b, e in binding_parts(binding, artifact.by_id, name)]
            want = [
                (tower_artifact.read_object(o), b, e)
                for o, b, e in binding_parts(tower_artifact.directory.bindings[name], tower_artifact.by_id, name)
            ]
            assert got == want
        assert artifact.directory.provenance["grafts"]["vision"]["artifact_id"] == \
            tower_artifact.artifact_id.hex()
