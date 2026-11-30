from __future__ import annotations

import json

import pytest

from tools.convert.resources import STD_QWEN_SPLIT_PATTERN, load_resources, token_domain


def _write_text_resources(tmp_path, tokenizer, config):
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    (tmp_path / "generation_config.json").write_text("{}")


def test_final_resources_override_defaults_without_hash_pinning(tmp_path):
    (tmp_path / "tokenizer.json").write_text("invalid default")
    selected = tmp_path / "custom-tokenizer.json"
    selected.write_text(
        json.dumps({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}})
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {"added_tokens_decoder": {"2": {"content": "<end>", "special": True}}}
        )
    )
    (tmp_path / "generation_config.json").write_text(
        '{"eos_token_id":2,"temperature":1.0}'
    )
    template = tmp_path / "custom.jinja"
    template.write_text("custom {{ messages }}")
    references, payloads, count, special = load_resources(
        tmp_path,
        vocab_size=4,
        architecture="Qwen3_5ForCausalLM",
        overrides={"tokenizer.json": selected, "chat_template.jinja": template},
    )
    assert count == 3 and special == (2,)
    assert set(references) == {"text"}
    assert payloads[references["text"]["chat_template.jinja"]] == template.read_bytes()
    assert (
        payloads[references["text"]["generation_config.json"]]
        == (tmp_path / "generation_config.json").read_bytes()
    )


def test_final_resources_keep_one_chat_template_authority(tmp_path):
    """An override must not leave the superseded template readable inside the artifact.

    Upstream ships the template twice and the Frontend binds only chat_template.jinja, so the
    tokenizer_config.json field is inert and stale after any recipe that overrides the object.
    """
    tokenizer = {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}}
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": {},
                "chat_template": "upstream {{ messages }}",
                "chat_template.jinja": "upstream {{ messages }}",
            }
        )
    )
    (tmp_path / "generation_config.json").write_text("{}")
    template = tmp_path / "maintained.jinja"
    template.write_text("maintained {{ messages }}")
    (tmp_path / "chat_template.jinja").write_text("checkpoint {{ messages }}")

    references, payloads, _, _ = load_resources(
        tmp_path, vocab_size=2, architecture="Qwen3_5ForCausalLM",
        overrides={"chat_template.jinja": template}
    )

    stored = json.loads(payloads[references["text"]["tokenizer_config.json"]])
    assert "chat_template" not in stored and "chat_template.jinja" not in stored
    assert payloads[references["text"]["chat_template.jinja"]] == template.read_bytes()
    assert stored["added_tokens_decoder"] == {}


def test_special_tokens_merge_both_resources_with_consistent_flags():
    tokenizer = {
        "model": {"vocab": {"a": 0}},
        "added_tokens": [{"id": 1, "content": "<start>", "special": True}],
    }
    config = {"added_tokens_decoder": {"2": {"content": "<end>", "special": True}}}
    assert token_domain(tokenizer, config, 4) == (3, (1, 2))
    config["added_tokens_decoder"]["1"] = {"content": "<start>", "special": False}
    with pytest.raises(ValueError, match="special flag"):
        token_domain(tokenizer, config, 4)


def test_missing_added_tokens_decoder_is_built_from_added_tokens(tmp_path):
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}},
        "added_tokens": [
            {
                "id": 2,
                "content": "<start>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
    }
    _write_text_resources(tmp_path, tokenizer, {"bos_token": "a"})
    references, payloads, count, special = load_resources(
        tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM")
    stored = json.loads(payloads[references["text"]["tokenizer_config.json"]])
    assert stored["added_tokens_decoder"] == {
        "2": {
            "content": "<start>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    }
    assert (count, special) == (3, (2,))


def test_drifted_split_pattern_is_normalized_to_standard(tmp_path):
    drifted = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}]+"
        r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0}},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": drifted},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
        },
    }
    _write_text_resources(tmp_path, tokenizer, {})
    references, payloads, _, _ = load_resources(
        tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM")
    stored = json.loads(payloads[references["text"]["tokenizer.json"]])
    assert (
        stored["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        == STD_QWEN_SPLIT_PATTERN
    )


def test_standard_tokenizer_assets_are_not_reserialized(tmp_path):
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0}},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": STD_QWEN_SPLIT_PATTERN},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
        },
    }
    tok_bytes = json.dumps(tokenizer).encode("utf-8")
    cfg_bytes = json.dumps(
        {
            "add_bos_token": False,
            "add_prefix_space": False,
            "pad_token": "<|endoftext|>",
            "added_tokens_decoder": {},
        }
    ).encode("utf-8")
    (tmp_path / "tokenizer.json").write_bytes(tok_bytes)
    (tmp_path / "tokenizer_config.json").write_bytes(cfg_bytes)
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    (tmp_path / "generation_config.json").write_text("{}")
    references, payloads, _, _ = load_resources(
        tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM")
    assert payloads[references["text"]["tokenizer.json"]] == tok_bytes
    assert payloads[references["text"]["tokenizer_config.json"]] == cfg_bytes


def test_defective_prefix_semantics_are_normalized(tmp_path):
    # Mimics the NVIDIA NVFP4 export tokenizer_config.json: add_prefix_space is
    # correct, pad_token is the non-official <|im_end|>, and add_bos_token and
    # added_tokens_decoder are absent.
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0}},
        "added_tokens": [
            {
                "id": 1,
                "content": "<start>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
    }
    config = {
        "add_prefix_space": False,
        "pad_token": "<|im_end|>",
        "bos_token": None,
        "eos_token": "<|im_end|>",
        "tokenizer_class": "Qwen2Tokenizer",
    }
    _write_text_resources(tmp_path, tokenizer, config)
    references, payloads, _, _ = load_resources(
        tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM")
    stored = json.loads(payloads[references["text"]["tokenizer_config.json"]])
    # Every C++-required invariant now holds.
    assert stored["add_bos_token"] is False
    assert stored["add_prefix_space"] is False
    assert stored["pad_token"] == "<|endoftext|>"
    assert isinstance(stored["added_tokens_decoder"], dict)
    # Untouched source fields are preserved, not dropped.
    assert stored["eos_token"] == "<|im_end|>"
    assert stored["tokenizer_class"] == "Qwen2Tokenizer"


@pytest.mark.parametrize("architecture,cap", [
    ("Gemma4ForCausalLM", 64),
    ("Qwen3_5ForCausalLM", 20),
    ("Qwen3_5MoeForCausalLM", 20),
    ("Qwen4ExpForCausalLM", 20),
])
def test_sampling_resource_uses_architecture_ceiling(tmp_path, architecture, cap):
    tokenizer = {"model": {"type": "BPE", "vocab": {"a": 0}}}
    config = {"add_bos_token": True, "pad_token": "<pad>"}
    _write_text_resources(tmp_path, tokenizer, config)
    preset = dict(temperature=1.0, top_k=cap, top_p=0.95, min_p=0.0,
                  presence_penalty=0.0, frequency_penalty=0.0)
    sampling = tmp_path / "sampling.json"
    sampling.write_text(json.dumps({"thinking": preset, "non_thinking": preset}))
    refs, payloads, _, _ = load_resources(
        tmp_path, vocab_size=1, architecture=architecture,
        overrides={"sampling.json": sampling})
    assert json.loads(payloads[refs["text"]["sampling.json"]])["thinking"]["top_k"] == cap
    if architecture == "Gemma4ForCausalLM":
        # Gemma's BOS/padding semantics must not be rewritten as Qwen's.
        assert json.loads(payloads[refs["text"]["tokenizer_config.json"]]) == config
    for invalid in (0, cap + 1, True):
        preset["top_k"] = invalid
        sampling.write_text(json.dumps({"thinking": preset, "non_thinking": preset}))
        with pytest.raises(ValueError, match=rf"top_k must be an integer in \[1,{cap}\]"):
            load_resources(tmp_path, vocab_size=1, architecture=architecture,
                           overrides={"sampling.json": sampling})


@pytest.fixture
def sampling_resource(tmp_path):
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"hello": 0, "world": 1}},
        "added_tokens": [{"id": 2, "content": "<bos>", "special": True}],
    }
    config = {
        "add_bos_token": True,
        "bos_token": "<bos>",
        "pad_token": "<pad>",
        "added_tokens_decoder": {"2": {"content": "<bos>", "special": True}},
    }
    _write_text_resources(tmp_path, tokenizer, config)
    presets = {
        "source": "Fine-tuned checkpoint model card",
        "thinking": dict(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                         presence_penalty=0.0, frequency_penalty=0.0),
        "non_thinking": dict(temperature=0.7, top_k=20, top_p=0.8, min_p=0.05,
                             presence_penalty=1.5, frequency_penalty=0.1),
    }
    return tmp_path / "sampling.json", presets


@pytest.mark.parametrize("repetition", [0.01, 0.5, 1, 1.05, 5.0, 100.0])
def test_gemma_sampling_resource_preserves_repetition_presets(
    tmp_path, sampling_resource, repetition
):
    sampling, presets = sampling_resource
    for mode in ("thinking", "non_thinking"):
        presets[mode]["top_k"] = 64
        presets[mode]["repetition_penalty"] = repetition
    data = json.dumps(presets).encode("utf-8")
    sampling.write_bytes(data)
    refs, payloads, count, special = load_resources(
        tmp_path, vocab_size=3, architecture="Gemma4ForCausalLM",
        overrides={"sampling.json": sampling})
    assert payloads[refs["text"]["sampling.json"]] == data
    assert (count, special) == (3, (2,))


@pytest.mark.parametrize("mode", ["thinking", "non_thinking"])
@pytest.mark.parametrize("repetition", [
    True, False, None, "1.1", [], {},
    0, -1, 0.009, 100.01, float("inf"), float("-inf"), float("nan"),
])
def test_gemma_sampling_resource_rejects_invalid_repetition(
    tmp_path, sampling_resource, mode, repetition
):
    sampling, presets = sampling_resource
    presets[mode]["repetition_penalty"] = repetition
    sampling.write_text(json.dumps(presets))
    with pytest.raises(ValueError, match=rf"{mode}\.repetition_penalty must be"):
        load_resources(
            tmp_path, vocab_size=3, architecture="Gemma4ForCausalLM",
            overrides={"sampling.json": sampling})


@pytest.mark.parametrize("architecture", [
    "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM", "Qwen4ExpForCausalLM",
])
@pytest.mark.parametrize("repetition", [1, 1.0])
def test_qwen_sampling_resource_accepts_neutral_repetition(
    tmp_path, sampling_resource, architecture, repetition
):
    sampling, presets = sampling_resource
    for mode in ("thinking", "non_thinking"):
        presets[mode]["repetition_penalty"] = repetition
    sampling.write_text(json.dumps(presets))
    refs, payloads, _, _ = load_resources(
        tmp_path, vocab_size=3, architecture=architecture,
        overrides={"sampling.json": sampling})
    assert json.loads(payloads[refs["text"]["sampling.json"]]) == presets


@pytest.mark.parametrize("architecture", [
    "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM", "Qwen4ExpForCausalLM",
])
@pytest.mark.parametrize("mode", ["thinking", "non_thinking"])
@pytest.mark.parametrize("repetition", [0.01, 0.9, 1.1, 100.0])
def test_qwen_sampling_resource_rejects_nonneutral_repetition(
    tmp_path, sampling_resource, architecture, mode, repetition
):
    sampling, presets = sampling_resource
    presets[mode]["repetition_penalty"] = repetition
    sampling.write_text(json.dumps(presets))
    with pytest.raises(ValueError, match=rf"{mode}\.repetition_penalty must be 1"):
        load_resources(
            tmp_path, vocab_size=3, architecture=architecture,
            overrides={"sampling.json": sampling})
