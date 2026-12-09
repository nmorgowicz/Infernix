"""26B text conversion contract: config keys, fused source mapping and streaming pack equality."""

from __future__ import annotations

import pytest
import torch

from tools.convert.gemma4 import assistant_config, text_config
from tools.convert.gemma4_experts import (
    expert_bank_contract,
    pack_expert_bank,
    pack_expert_bank_streaming,
)


def _raw(**moe):
    config = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {
            "hidden_activation": "gelu_pytorch_tanh",
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "hidden_size": 128,
            "vocab_size": 256,
            "max_position_embeddings": 1024,
            "intermediate_size": 192,
            "num_attention_heads": 4,
            "head_dim": 64,
            "global_head_dim": 128,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "sliding_window": 64,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "tie_word_embeddings": True,
            "rope_parameters": {
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1e6,
                    "partial_rotary_factor": 0.25,
                },
                "sliding_attention": {"rope_theta": 10000.0},
            },
        },
    }
    config["text_config"].update(moe)
    return config


def test_moe_text_config_requires_the_implemented_route():
    config = text_config(
        _raw(
            enable_moe_block=True,
            attention_k_eq_v=True,
            num_experts=8,
            moe_intermediate_size=64,
            top_k_experts=8,
        )
    )
    assert config["enable_moe_block"] is True
    assert config["attention_k_eq_v"] is True
    assert config["num_experts"] == 8
    assert config["moe_intermediate_size"] == 64
    assert config["top_k_experts"] == 8

    for broken in (
        {"top_k_experts": 7},
        {"num_experts": 7},
        {"attention_k_eq_v": False},
        {"moe_intermediate_size": 63},
    ):
        values = {
            "enable_moe_block": True,
            "attention_k_eq_v": True,
            "num_experts": 8,
            "moe_intermediate_size": 64,
            "top_k_experts": 8,
        }
        values.update(broken)
        with pytest.raises(ValueError):
            text_config(_raw(**values))


def test_streaming_packer_matches_the_batch_packer():
    torch.manual_seed(26)
    experts, hidden, intermediate = 3, 128, 64
    gate = torch.randn(experts, intermediate, hidden)
    up = torch.randn(experts, intermediate, hidden)
    down = torch.randn(experts, hidden, intermediate)
    gate_up = torch.cat((gate, up), dim=1).to(torch.bfloat16)
    down = down.to(torch.bfloat16)
    batch = pack_expert_bank(gate_up, down, "q4_g64_fp16", expected=(experts, hidden, intermediate))
    contract = expert_bank_contract("q4_g64_fp16", (experts, hidden, intermediate))

    def read_expert(expert):
        return (
            gate_up[expert, :intermediate].to(torch.float32).contiguous(),
            gate_up[expert, intermediate:].to(torch.float32).contiguous(),
            down[expert].to(torch.float32).contiguous(),
        )

    streamed = pack_expert_bank_streaming(contract, read_expert)
    assert streamed == batch


def _26b_target():
    config = _raw(
        enable_moe_block=True,
        attention_k_eq_v=True,
        num_experts=128,
        moe_intermediate_size=704,
        top_k_experts=8,
    )
    config["text_config"].update(
        hidden_size=2816,
        vocab_size=262144,
        num_hidden_layers=30,
        intermediate_size=2112,
        num_attention_heads=16,
        head_dim=256,
        global_head_dim=512,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        sliding_window=1024,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 5,
    )
    return config


def _26b_assistant(**overrides):
    assistant = {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 2816,
        "use_ordered_embeddings": False,
        "num_centroids": 2048,
        "centroid_intermediate_top_k": 32,
        "tie_word_embeddings": True,
        "text_config": {
            "hidden_size": 1024,
            "intermediate_size": 8192,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "head_dim": 256,
            "global_head_dim": 512,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "num_kv_shared_layers": 4,
            "sliding_window": 1024,
            "vocab_size": 262144,
            "rms_norm_eps": 1e-6,
            "hidden_activation": "gelu_pytorch_tanh",
            "final_logit_softcapping": None,
            "enable_moe_block": False,
            "rope_parameters": {
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1e6,
                    "partial_rotary_factor": 0.25,
                },
                "sliding_attention": {"rope_theta": 10000.0},
            },
        },
    }
    assistant.update(overrides)
    return assistant


def test_26b_assistant_maps_each_layer_to_the_last_target_kv_of_its_kind():
    target = text_config(_26b_target())
    assert target["layer_types"][28] == "sliding_attention"
    assert target["layer_types"][29] == "full_attention"

    config = assistant_config(_26b_assistant(), _26b_target(), target)
    assert config["kv_source_layers"] == [28, 28, 28, 29]
    assert config["hidden_size"] == 1024
    assert config["backbone_hidden_size"] == 2816
    assert config["prope_rotary_dim"] == 128
    # The checkpoint's centroid metadata is inert while the ordered head is off; the plain head is
    # the one the artifact binds.
    assert config["architectures"] == ["Gemma4Assistant"]

    ordered = _26b_assistant(use_ordered_embeddings=True)
    with pytest.raises(ValueError, match="centroid head"):
        assistant_config(ordered, _26b_target(), target)


def test_26b_assistant_refuses_a_foreign_or_mismatched_checkpoint():
    target = text_config(_26b_target())
    with pytest.raises(ValueError, match="assistant architecture"):
        assistant_config(_26b_assistant(architectures=["Other"]), _26b_target(), target)
    with pytest.raises(ValueError, match="backbone_hidden_size"):
        assistant_config(_26b_assistant(backbone_hidden_size=1024), _26b_target(), target)
    mismatch = _26b_assistant()
    mismatch["text_config"]["num_kv_shared_layers"] = 3
    with pytest.raises(ValueError, match="read the target's K/V"):
        assistant_config(mismatch, _26b_target(), target)


def _mtp_recipe_model():
    from tools.convert.model import Model, Parameter
    from tools.convert.sources.logical import array_source

    model = Model(
        components={
            "text": {"config": {"enable_moe_block": True, "num_hidden_layers": 0}},
            "mtp": {"config": {}},
        }
    )

    def add(name, shape, inputs=()):
        values = torch.randn(*shape).to(torch.bfloat16)
        model.add(Parameter(name, shape, array_source(values, name), inputs=inputs))

    add("text/output_head", (512, 256), inputs=("text/final_hidden",))
    add("mtp/input_projection", (256, 512), inputs=("mtp/stem_input",))
    add("mtp/output_projection", (256, 256), inputs=("mtp/final_hidden",))
    add("mtp/output_head", (512, 256), inputs=("mtp/final_hidden",))
    add("mtp/final_norm", (256,))
    for role, shape in (
        ("attention/query", (256, 256)),
        ("attention/output", (256, 256)),
        ("mlp/gate", (512, 256)),
        ("mlp/up", (512, 256)),
        ("mlp/down", (256, 512)),
    ):
        add(f"mtp/layers/0/{role}", shape, inputs=(f"mtp/layers/0/{role}/input",))
    add("mtp/layers/0/input_norm", (256,))
    return model


def _selection(recipe, name):
    assert len(recipe.selections[name]) == 1
    return recipe.selections[name][0]


def test_26b_mtp_defaults_to_fp8_layers_and_head_and_leaves_the_outer_weights_alone():
    from tools.convert.gemma4_26b import artifact_name, build_recipe

    model = _mtp_recipe_model()
    recipe = build_recipe(model, None)
    layers = [
        name
        for name, parameter in model.parameters.items()
        if name.startswith("mtp/layers/") and parameter.projection
    ]
    assert len(layers) == 5
    for name in layers:
        selection = _selection(recipe, name)
        assert (selection.format, selection.method.__name__) == (
            "fp8_e4m3fn_row_bf16",
            "fp8_row_maxabs",
        )
    head = _selection(recipe, "mtp/output_head")
    assert (head.format, head.method.__name__) == ("fp8_e4m3fn_row_bf16", "fp8_row_maxabs")
    # Outer projections, the assistant norm and the target's own head stay direct BF16.
    for name in (
        "mtp/input_projection",
        "mtp/output_projection",
        "mtp/final_norm",
        "mtp/layers/0/input_norm",
        "text/output_head",
    ):
        selection = _selection(recipe, name)
        assert (selection.format, selection.method.__name__) == ("bf16", "cast_direct")
    assert artifact_name(True, "fp8", "fp8") == (
        "Gemma 4 26B-A4B text + MTP assistant (layers fp8, head fp8; q4_g64 experts)"
    )
    assert artifact_name(False, "bf16", "bf16") == (
        "Gemma 4 26B-A4B text (q4_g64 experts, BF16 rest)"
    )


def test_26b_mtp_bf16_opt_out_restores_the_old_layout():
    from tools.convert.gemma4_26b import build_recipe

    model = _mtp_recipe_model()
    recipe = build_recipe(model, None, mtp_weights="bf16", mtp_head="bf16")
    for name in recipe.selections:
        if name.startswith("mtp/"):
            assert _selection(recipe, name).format == "bf16"
    # The layers and the head are independent, exactly as on the 31B route.
    mixed = build_recipe(_mtp_recipe_model(), None, mtp_weights="bf16", mtp_head="fp8")
    for name in mixed.selections:
        if name.startswith("mtp/layers/"):
            assert _selection(mixed, name).format == "bf16"
    assert _selection(mixed, "mtp/output_head").format == "fp8_e4m3fn_row_bf16"


def test_26b_mtp_q4_g32_is_an_opt_in_for_layers_and_head():
    from tools.convert.gemma4_26b import build_recipe

    model = _mtp_recipe_model()
    recipe = build_recipe(model, None, mtp_weights="q4_g32", mtp_head="q4_g32")
    for name, parameter in model.parameters.items():
        if not name.startswith("mtp/layers/") or not parameter.projection:
            continue
        selection = _selection(recipe, name)
        assert (selection.format, selection.method.__name__) == ("q4_g32_fp16", "grouped_absmax")
    head = _selection(recipe, "mtp/output_head")
    assert (head.format, head.method.__name__) == ("q4_g32_fp16", "grouped_absmax")
    assert _selection(recipe, "text/output_head").format == "bf16"


def test_26b_mtp_payload_follows_the_requested_encoding():
    from tools.artifact.layouts import encoded_size
    from tools.convert.gemma4_26b import build_recipe

    sizes = {}
    for weights, head in (("bf16", "bf16"), ("fp8", "fp8"), ("q4_g32", "q4_g32")):
        prepared = build_recipe(
            _mtp_recipe_model(), None, mtp_weights=weights, mtp_head=head
        ).prepare(device="cpu", rows_per_chunk=64)
        sizes[weights] = sum(
            encoded_size(job.spec.layout, job.spec.format, job.spec.shape)
            for job in prepared.weights
            if any(name.startswith("mtp/layers/") for name in job.parameters)
            or "mtp/output_head" in job.parameters
        )
    assert sizes["q4_g32"] < sizes["fp8"] < sizes["bf16"]


def test_26b_mtp_flags_need_the_assistant_and_names_are_stable():
    import argparse

    from tools.convert.gemma4_26b import (
        MTP_HEADS,
        MTP_WEIGHTS,
        parse_args,
        resolve_mtp_encoding,
    )

    assert MTP_WEIGHTS == ("bf16", "fp8", "q4_g32")
    assert MTP_HEADS == ("bf16", "fp8", "q4_g32")
    assert resolve_mtp_encoding(True) == ("fp8", "fp8")
    assert resolve_mtp_encoding(True, "bf16") == ("bf16", "bf16")
    assert resolve_mtp_encoding(True, "bf16", "fp8") == ("bf16", "fp8")
    with pytest.raises(ValueError, match="needs the mtp component"):
        resolve_mtp_encoding(False, "fp8")
    with pytest.raises(ValueError, match="needs the mtp component"):
        resolve_mtp_encoding(False, "bf16", "q4_g32")
    with pytest.raises(ValueError, match="--mtp-weights"):
        resolve_mtp_encoding(True, "q4")
    with pytest.raises(ValueError, match="--mtp-head"):
        resolve_mtp_encoding(True, "fp8", "q4_g256")


def test_26b_cli_accepts_the_mtp_encoding_flags_only_with_the_assistant(tmp_path, capsys):
    from tools.convert.gemma4_26b import parse_args

    with pytest.raises(SystemExit) as error:
        parse_args(["checkpoint", "output.ninfer", "--mtp-weights", "fp8"])
    assert error.value.code == 2 and "--mtp-weights needs --mtp-assistant" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        parse_args(["checkpoint", "output.ninfer", "--mtp-head", "q4_g32"])
    assert error.value.code == 2 and "--mtp-head needs --mtp-assistant" in capsys.readouterr().err

    assistant = tmp_path / "assistant"
    assistant.mkdir()
    (assistant / "config.json").write_text("{}", encoding="utf-8")
    (assistant / "model.safetensors").write_bytes(b"")
    args = parse_args(
        [
            "checkpoint",
            "output.ninfer",
            "--mtp-assistant",
            str(assistant),
            "--mtp-weights",
            "q4_g32",
            "--mtp-head",
            "bf16",
        ]
    )
    assert (args.mtp_weights, args.mtp_head) == ("q4_g32", "bf16")


def test_26b_provenance_defaults_are_unchanged():
    from tools.convert.gemma4_26b import parse_args

    default = parse_args(["checkpoint", "output.ninfer"])
    assert default.mtp_weights is None
    assert default.mtp_head is None
    assert default.source == "google/gemma-4-26B-A4B-it"
    assert default.revision == "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    assert default.license == "Apache-2.0"
    assert default.mtp_assistant is None
    assert default.no_mtp is False
    assert default.assistant_revision == "6e5aaaf4c42b98394530b8fda2e95cadd65c151c"

    finetune = parse_args(
        [
            "checkpoint",
            "output.ninfer",
            "--source",
            "ReadyArt/Dark-Craving-26B-A4B-v3.0",
            "--revision",
            "01437b663090df07d296547031497dbda4f290d1",
            "--license",
            "personal use only",
        ]
    )
    assert finetune.source == "ReadyArt/Dark-Craving-26B-A4B-v3.0"
    assert finetune.revision == "01437b663090df07d296547031497dbda4f290d1"
    assert finetune.license == "personal use only"


def test_26b_vision_flags_parse_and_name_the_tower(tmp_path):
    from tools.convert import gemma4_26b

    args = gemma4_26b.parse_args([str(tmp_path / "ckpt"), str(tmp_path / "out.ninfer"),
                                  "--no-mtp", "--with-vision", "--vision-tower", "fp8"])
    assert args.with_vision and args.vision_tower == "fp8"
    assert gemma4_26b.artifact_name(
        False, "bf16", "bf16", "q4_g64_fp16", vision_tower="fp8").endswith("+ vision (fp8)")
    default = gemma4_26b.parse_args([str(tmp_path / "ckpt"), str(tmp_path / "out.ninfer")])
    assert not default.with_vision and default.vision_tower == "q8"
    assert "vision" not in gemma4_26b.artifact_name(False, "bf16", "bf16", "q4_g64_fp16")
