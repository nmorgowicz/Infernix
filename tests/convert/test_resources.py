from __future__ import annotations

import json

import pytest

from tools.convert.resources import STD_QWEN_SPLIT_PATTERN, load_resources, token_domain


def _write_text_resources(tmp_path, tokenizer, config):
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": 0}')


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
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": 0}')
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


def test_added_token_overlay_of_a_vocabulary_entry_matches_the_runtime_loader():
    # The same synthetic vocabulary as tests/text/test_tokenizer_added_tokens.cpp (vocabulary_overlay).
    vocab = {"a": 0, "b": 1, "c": 2}

    def tokenizer(*added):
        return {"model": {"vocab": vocab}, "added_tokens": list(added)}

    # An exact overlay (same ID, same spelling) marks the entry special; both resources may say so.
    assert token_domain(tokenizer({"id": 1, "content": "b", "special": True}), {}, 4) == (3, (1,))
    config = {"added_tokens_decoder": {"2": {"content": "c", "special": True}}}
    assert token_domain(tokenizer(), config, 4) == (3, (2,))
    # A conflicting ID or spelling is rejected, as the runtime constructor does.
    with pytest.raises(ValueError, match="disagree"):
        token_domain(tokenizer({"id": 1, "content": "c", "special": True}), {}, 4)
    with pytest.raises(ValueError, match="spelling"):
        token_domain(tokenizer({"id": 3, "content": "b", "special": True}), {}, 4)
    with pytest.raises(ValueError, match="spelling"):
        token_domain(tokenizer(), {"added_tokens_decoder": {"3": {"content": "a"}}}, 4)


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


@pytest.mark.parametrize(
    "split_fields, expected_invert",
    [
        ({"behavior": "Removed", "invert": False}, False),
        ({"invert": False}, False),  # a missing behavior fails the runtime
        ({"behavior": "Isolated", "invert": True}, False),
        ({"behavior": "Isolated"}, None),  # a missing invert is false: left as it is
    ],
)
def test_a_correct_regex_with_other_split_fields_is_normalized(tmp_path, split_fields, expected_invert):
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0}},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": STD_QWEN_SPLIT_PATTERN}, **split_fields},
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
        },
    }
    _write_text_resources(tmp_path, tokenizer, {})
    references, payloads, _, _ = load_resources(tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM")
    split = json.loads(payloads[references["text"]["tokenizer.json"]])["pre_tokenizer"]["pretokenizers"][0]
    assert split["pattern"]["Regex"] == STD_QWEN_SPLIT_PATTERN
    assert split["behavior"] == "Isolated"
    assert split.get("invert") is expected_invert


def _preset(**extra):
    return {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0,
            "frequency_penalty": 0.0, **extra}


@pytest.mark.parametrize(
    "penalty, accepted",
    [(1, True), (1.0, True), (True, False), (False, False), ("1", False), (1.5, False), (None, False)],
)
def test_repetition_penalty_must_be_the_number_one(tmp_path, penalty, accepted):
    _write_text_resources(tmp_path, {"model": {"type": "BPE", "vocab": {"a": 0}}}, {})
    sampling = tmp_path / "sampling.json"
    sampling.write_text(
        json.dumps({"thinking": _preset(repetition_penalty=penalty), "non_thinking": _preset()})
    )
    if accepted:
        load_resources(tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM", overrides={"sampling.json": sampling})
    else:
        with pytest.raises(ValueError, match="repetition_penalty"):
            load_resources(tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM", overrides={"sampling.json": sampling})


def test_standard_tokenizer_assets_are_not_reserialized(tmp_path):
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}, "added_tokens": [],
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
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": 0}')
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
        # Gemma's BOS/padding semantics must not be rewritten as Qwen's. The loader-required empty
        # merges / added_tokens arrays and a built added_tokens_decoder are value-preserving fills.
        stored = json.loads(payloads[refs["text"]["tokenizer_config.json"]])
        assert stored["add_bos_token"] is True and stored["pad_token"] == "<pad>"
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
    with pytest.raises(ValueError, match=rf"({mode}\.repetition_penalty must be|is not valid JSON)"):
        load_resources(
            tmp_path, vocab_size=3, architecture="Gemma4ForCausalLM",
            overrides={"sampling.json": sampling})


def test_gemma_tokenizer_keeps_sentencepiece_pipeline_and_byte_fallback(tmp_path):
    """Gemma's compiled tokenizer (src/models/gemma4/frontend/tokenizer.cpp) reads only the vocabulary, merges and
    added tokens, so a checkpoint's SentencePiece pipeline description and byte_fallback pass through unchanged."""
    tokenizer = {
        "version": "1.0",
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False},
        "post_processor": {"type": "TemplateProcessing", "single": [], "special_tokens": {}},
        "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}]},
        "added_tokens": [{"id": 4, "content": "<bos>", "special": True}],
        "model": {
            "type": "BPE",
            "byte_fallback": True,
            "ignore_merges": False,
            "dropout": None,
            "fuse_unk": True,
            "vocab": {"h": 0, "ello": 1, "hello": 2, "<0x41>": 3},
            "merges": [["h", "ello"]],
        },
    }
    _write_text_resources(tmp_path, tokenizer, {"eos_token": "<bos>"})
    refs, payloads, count, special = load_resources(
        tmp_path, vocab_size=5, architecture="Gemma4ForCausalLM")
    stored = json.loads(payloads[refs["text"]["tokenizer.json"]])
    assert stored["normalizer"] == tokenizer["normalizer"]
    assert stored["pre_tokenizer"] == tokenizer["pre_tokenizer"]
    assert stored["decoder"] == tokenizer["decoder"]
    assert stored["post_processor"] == tokenizer["post_processor"]
    assert stored["model"]["byte_fallback"] is True
    assert stored["model"]["merges"] == [["h", "ello"]]
    assert (count, special) == (5, (4,))


@pytest.mark.parametrize("architecture", [
    "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM", "Qwen4ExpForCausalLM",
])
def test_non_gemma_tokenizer_refuses_unimplemented_model_options(tmp_path, architecture):
    # The normalizer is pipeline-dependent (NFC for Qwen, null otherwise), which the native loader validates; the
    # conversion-side refusal covers the pipeline-independent model options.
    for field, value in (
        ("byte_fallback", {"model": {"vocab": {"a": 0}, "byte_fallback": True}}),
        ("dropout", {"model": {"vocab": {"a": 0}, "dropout": 0.1}}),
    ):
        tokenizer = {"added_tokens": [], "model": {"vocab": {"a": 0, "b": 1, "c": 2}}}
        tokenizer.update(value)
        _write_text_resources(tmp_path, tokenizer, {})
        with pytest.raises(ValueError, match=rf"tokenizer\.json model\.{field} is not supported"):
            load_resources(tmp_path, vocab_size=3, architecture=architecture)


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
    with pytest.raises(ValueError, match=rf"{mode}\.repetition_penalty must be the number 1"):
        load_resources(
            tmp_path, vocab_size=3, architecture=architecture,
            overrides={"sampling.json": sampling})

@pytest.mark.parametrize("temperature, accepted", [(0.6, True), (0, True), (1.4e-45, True), (1e-50, False), (5e-46, False)])
def test_a_temperature_must_survive_narrowing_to_fp32(tmp_path, temperature, accepted):
    _write_text_resources(tmp_path, {"model": {"type": "BPE", "vocab": {"a": 0}}}, {})
    sampling = tmp_path / "sampling.json"
    sampling.write_text(json.dumps({"thinking": _preset(temperature=temperature), "non_thinking": _preset()}))
    if accepted:
        load_resources(tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM", overrides={"sampling.json": sampling})
    else:
        with pytest.raises(ValueError, match="rounds to 0 in FP32"):
            load_resources(tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM", overrides={"sampling.json": sampling})


@pytest.mark.parametrize("field", ["single_word", "lstrip", "rstrip", "normalized"])
@pytest.mark.parametrize("where", ["tokenizer.json", "tokenizer_config.json"])
def test_added_token_boundary_flags_the_runtime_tokenizer_rejects_are_refused(tmp_path, field, where):
    token = {"content": "<end>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
    tokenizer = {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}}
    config = {}
    if where == "tokenizer.json":
        tokenizer["added_tokens"] = [{"id": 2, **token}]
        tokenizer["added_tokens"][0][field] = True
        config["added_tokens_decoder"] = {"2": dict(token)}
    else:
        config["added_tokens_decoder"] = {"2": {**token, field: "yes"}}
    _write_text_resources(tmp_path, tokenizer, config)
    with pytest.raises(ValueError, match=f"{field} is"):
        load_resources(tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM")


def test_bpe_merges_must_be_unique_pairs_inside_the_vocabulary(tmp_path):
    vocabulary = {"a": 0, "b": 1, "ab": 2, "abb": 3}
    for merges, message in (
        ([["a", "b"], ["a", "b"]], "repeats the pair"),
        (["a b", ["a", "b"]], "repeats the pair"),
        ([["a", "c"]], "outside the vocabulary"),
        ([["a", "a"]], "outside the vocabulary"),  # "aa" is no token
        (["a  b"], "not a pair"),
        ([["a", "b", "x"]], "not a pair"),
    ):
        _write_text_resources(tmp_path, {"model": {"type": "BPE", "vocab": vocabulary, "merges": merges}}, {})
        with pytest.raises(ValueError, match=message):
            load_resources(tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM")
    _write_text_resources(tmp_path, {"model": {"type": "BPE", "vocab": vocabulary, "merges": [["a", "b"], "ab b"]}}, {})
    load_resources(tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM")


def _tokenizer(**model):
    return {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": [], **model}, "added_tokens": []}


def test_absent_merges_and_added_tokens_become_the_empty_arrays_the_loader_requires(tmp_path):
    """RX-734: Qwen resources get canonical empty structures; resources kept byte for byte are refused instead."""
    _write_text_resources(tmp_path, {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": None}, "added_tokens": None}, {})
    references, payloads, _, _ = load_resources(tmp_path, vocab_size=2, architecture="Qwen3_5ForCausalLM")
    stored = json.loads(payloads[references["text"]["tokenizer.json"]])
    assert stored["model"]["merges"] == [] and stored["added_tokens"] == []
    _write_text_resources(tmp_path, {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}}, {})
    with pytest.raises(ValueError, match="merges must be an array"):
        load_resources(tmp_path, vocab_size=2, architecture="Qwen3_5ForCausalLM", qwen_normalizers=False)


@pytest.mark.parametrize("config, tokenizer_extra, message", [
    ({"added_tokens_decoder": {"01": {"content": "<x>"}}}, {}, "canonical decimal"),
    ({"added_tokens_decoder": {"2": {"content": "<x>"}, "3": {"content": "<x>"}}}, {}, "repeats the spelling"),
    ({}, {"added_tokens": [{"id": 2, "content": "<x>"}, {"id": 2, "content": "<x>"}]}, "repeats token"),
])
def test_noncanonical_decoder_keys_and_repeated_added_tokens_are_refused(tmp_path, config, tokenizer_extra, message):
    """RX-735."""
    _write_text_resources(tmp_path, {**_tokenizer(), **tokenizer_extra}, config)
    with pytest.raises(ValueError, match=message):
        load_resources(tmp_path, vocab_size=8, architecture="Qwen3_5ForCausalLM")


@pytest.mark.parametrize("model", [{"byte_fallback": True}, {"dropout": 0.1}, {"end_of_word_suffix": "</w>"}])
def test_pipeline_options_the_native_loader_refuses_are_refused(tmp_path, model):
    """RX-736."""
    _write_text_resources(tmp_path, _tokenizer(**model), {})
    with pytest.raises(ValueError, match="not supported"):
        load_resources(tmp_path, vocab_size=2, architecture="Qwen3_5ForCausalLM")
    tokenizer = _tokenizer()
    tokenizer["decoder"] = {"type": "WordPiece"}
    _write_text_resources(tmp_path, tokenizer, {})
    with pytest.raises(ValueError, match="decoder is not supported"):
        load_resources(tmp_path, vocab_size=2, architecture="Qwen3_5ForCausalLM")


@pytest.mark.parametrize("eos", [None, "x", True, [], [5], [0, -1], 2.0])
def test_unusable_stop_ids_are_refused(tmp_path, eos):
    """RX-747: generation_config.json's eos_token_id as the native loader reads it, against the final tokenizer."""
    _write_text_resources(tmp_path, _tokenizer(), {})
    (tmp_path / "generation_config.json").write_text(json.dumps({} if eos is None else {"eos_token_id": eos}))
    with pytest.raises(ValueError, match="eos_token_id"):
        load_resources(tmp_path, vocab_size=2, architecture="Qwen3_5ForCausalLM")


def test_a_required_stop_token_must_be_among_the_stop_ids(tmp_path):
    tokenizer = {**_tokenizer(), "added_tokens": [{"id": 2, "content": "<end>", "special": True}]}
    _write_text_resources(tmp_path, tokenizer, {"added_tokens_decoder": {"2": {"content": "<end>", "special": True}}})
    for eos, accepted in ((2, True), ([0, 2], True), (0, False)):
        (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": eos}))
        if accepted:
            load_resources(tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM", qwen_normalizers=False, required_stop_token="<end>")
        else:
            with pytest.raises(ValueError, match="must include <end>"):
                load_resources(tmp_path, vocab_size=4, architecture="Qwen3_5ForCausalLM", qwen_normalizers=False, required_stop_token="<end>")


def test_nonfinite_json_constants_and_repeated_sampling_members_are_refused(tmp_path):
    """RX-838, RX-862."""
    _write_text_resources(tmp_path, _tokenizer(), {"bos_token": None, "future_field": 1})
    (tmp_path / "tokenizer_config.json").write_text('{"added_tokens_decoder": {}, "x": NaN}')
    with pytest.raises(ValueError, match="NaN"):
        load_resources(tmp_path, vocab_size=2, architecture="Qwen3_5ForCausalLM")
    _write_text_resources(tmp_path, _tokenizer(), {})
    sampling = tmp_path / "sampling.json"
    preset = '{"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}'
    sampling.write_text('{"thinking": {"temperature": 0.1, "temperature": 0.7, "top_k": 20, "top_p": 0.95, '
                        '"min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}, "non_thinking": ' + preset + "}")
    with pytest.raises(ValueError, match="repeated member"):
        load_resources(tmp_path, vocab_size=2, architecture="Qwen3_5ForCausalLM", overrides={"sampling.json": sampling})


def test_vision_resources_must_match_the_compiled_preprocessing(tmp_path):
    """RX-836."""
    from tools.convert.resources import validate_vision_resource

    good = {"patch_size": 16, "do_resize": True, "resample": 3, "image_mean": [0.5] * 3, "image_std": [0.5] * 3,
            "rescale_factor": 1 / 255, "size": {"shortest_edge": 1, "longest_edge": 2}}
    validate_vision_resource(good, tmp_path / "p.json", video=False)
    validate_vision_resource({**good, "fps": 2.0, "min_frames": 4, "max_frames": 768}, tmp_path / "v.json", video=True)
    for change, message in (({"resample": 2}, "bicubic"), ({"do_normalize": False}, "do_normalize"),
                            ({"image_mean": [0.48, 0.45, 0.4]}, "image_mean"), ({"image_std": [0.5]}, "image_std"),
                            ({"rescale_factor": 0.5}, "rescale_factor"), ({"size": {"shortest_edge": 1}}, "longest_edge"),
                            ({"fps": 24.0}, "fps"), ({"max_frames": 100}, "max_frames")):
        with pytest.raises(ValueError, match=message):
            validate_vision_resource({**good, **change}, tmp_path / "x.json", video=True)


def test_qwen4_requires_the_video_processor_class_the_frontend_binds_its_wrapper_to(tmp_path):
    """RX-837 (handoff from text-media): the frontend picks Qwen4's video wrapper from processor_class alone."""
    pixels = {"image_mean": [0.5] * 3, "image_std": [0.5] * 3, "size": {"shortest_edge": 1, "longest_edge": 2},
              "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2}
    vision = {"patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2}
    _write_text_resources(tmp_path, _tokenizer(), {})
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(pixels))
    video = tmp_path / "video_preprocessor_config.json"
    for extra, accepted in (({}, False), ({"processor_class": "Qwen3VLProcessor"}, False),
                            ({"processor_class": "Qwen4VLProcessor"}, True)):
        video.write_text(json.dumps({**pixels, **extra}))
        kwargs = dict(vocab_size=2, architecture="Qwen3_5ForCausalLM", vision_config=vision, video_processor_class="Qwen4VLProcessor")
        if accepted:
            load_resources(tmp_path, **kwargs)
        else:
            with pytest.raises(ValueError, match="processor_class must be"):
                load_resources(tmp_path, **kwargs)
        load_resources(tmp_path, vocab_size=2, architecture="Qwen3_5ForCausalLM", vision_config=vision)  # another family does not name one
