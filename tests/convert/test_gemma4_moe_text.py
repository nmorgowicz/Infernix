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

    streamed = pack_expert_bank_streaming(contract, "q4_g64_fp16", read_expert)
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


def test_26b_provenance_defaults_are_unchanged():
    from tools.convert.gemma4_26b import parse_args

    default = parse_args(["checkpoint", "output.ninfer"])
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
