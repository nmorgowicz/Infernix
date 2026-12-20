"""`python -m tools.convert.gemma4_build`: preset commands, preflight, resume, launcher, serve-check; runs nothing heavy."""

from __future__ import annotations

from functools import partial
import hashlib
import io
import json
import os
import re
import socket
from pathlib import Path
import struct
import subprocess
import sys
import time

import pytest

from tools.convert import gemma4_build as build
from tools.eval.roleplay_heldout import pins as heldout_pins
from tools.convert import gemma4_build_checks as checks
from tools.convert import gemma4_build_cli as cli
from tools.convert import gemma4_build_estimates as estimates
from tools.convert import gemma4_build_launcher as launcher
from tools.convert import gemma4_build_inputs as inputs

PY = "PY"
PREFIX = "2,105,2364,107,34230,506,2354,236761,106,107,105,4368,107,100,45518,107,101"
PINS = checks.parse_pins(build.REPO_ROOT / "tools" / "gptq" / "requirements.txt", checks.GPTQ_PINS)


# ---------------------------------------------------------------- fixtures


def write_safetensors(path: Path, dtype: str = "BF16") -> None:
    header = json.dumps({"w": {"dtype": dtype, "shape": [1], "data_offsets": [0, 2]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0")


def gemma_config(hidden: int = 5376, layers: int = 60) -> dict:
    types = (["sliding_attention"] * 5 + ["full_attention"]) * 10
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "hidden_size": hidden, "vocab_size": 8, "num_hidden_layers": layers, "max_position_embeddings": 262144,
            "intermediate_size": 21504, "num_attention_heads": 32, "num_key_value_heads": 16,
            "num_global_key_value_heads": 4, "head_dim": 256, "global_head_dim": 512,
            "layer_types": types[:layers], "sliding_window": 1024, "hidden_activation": "gelu_pytorch_tanh",
            "rms_norm_eps": 1e-6, "final_logit_softcapping": 30.0, "tie_word_embeddings": True,
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        },
    }


def make_model(path: Path, *, dtype: str = "BF16", config: dict | None = None) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config or gemma_config()))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.language_model.norm.weight": "model-00001-of-00001.safetensors"}})
    )
    write_safetensors(path / "model-00001-of-00001.safetensors", dtype)
    (path / "tokenizer.json").write_text("{}")
    return path


def make_assistant(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"architectures": ["Gemma4AssistantForCausalLM"],
                                                  "backbone_hidden_size": 5376}))
    (path / "model.safetensors").write_bytes(b"x")
    return path


class FakeProbes:
    """Machine probes with healthy defaults; tests override one fact at a time."""

    def __init__(self, **over):
        self.facts = {
            "gpu": checks.GpuInfo("NVIDIA GeForce RTX 5090", 32607, 30000, "12.0"),
            "ram": (64 * 2**30, 60 * 2**30),
            "disk": 500e9,
            "git": ("a" * 40, []),
            "gptq_versions": dict(PINS),
            "cuda": True,
            "formats": True,
            "dlls": [],
            "missing_packages": (),
        }
        self.facts.update(over)

    def gpu(self):
        return self.facts["gpu"]

    def ram(self):
        return self.facts["ram"]

    def disk_free(self, path):
        return self.facts["disk"]

    def device_of(self, path):
        return 1

    def python_info(self, python, packages, cuda=False):
        versions = {name: self.facts["gptq_versions"].get(name, "1.0") for name in packages}
        for name in self.facts["missing_packages"]:
            if name in versions:
                versions[name] = None
        return {"python": "3.13.1", "packages": versions, "cuda": self.facts["cuda"]}

    def git_state(self):
        return self.facts["git"]

    def tool_version(self, exe):
        return "version: test"

    def scan_binary(self, path, needles):
        return {needle: self.facts["formats"] for needle in needles}

    def missing_dlls(self, exe):
        return self.facts["dlls"]


class Env:
    """A tiny but valid set of inputs and fake tools under `tmp_path`."""

    def __init__(self, tmp_path: Path):
        self.root = tmp_path
        self.model = make_model(tmp_path / "model")
        self.assistant = make_assistant(tmp_path / "assistant")
        self.out = tmp_path / "out"
        self.server = tmp_path / "bin" / launcher.exe_name("infernix-serve")
        self.server.parent.mkdir()
        self.server.write_bytes(b"q4_g32_fp16 q4_g256_fp16")
        self.perplexity = self.server.with_name(launcher.exe_name("infernix-perplexity"))
        self.perplexity.write_bytes(b"x")
        self.gptq_python = tmp_path / "gptq-venv" / "python.exe"
        self.gptq_python.parent.mkdir()
        self.gptq_python.write_bytes(b"x")
        self.calibration = tmp_path / "calibration.txt"
        self.calibration.write_text("public text")
        self.llama_cpp = tmp_path / "llama-bin"
        self.llama_cpp.mkdir()
        for name in ("llama-quantize", "llama-imatrix"):
            (self.llama_cpp / launcher.exe_name(name)).write_bytes(b"tool")
        self.llama_source = tmp_path / "llama-src"
        self.llama_source.mkdir()
        (self.llama_source / "convert_hf_to_gguf.py").write_text("# converter")
        (self.llama_source / "gguf-py" / "gguf").mkdir(parents=True)
        (self.llama_source / "gguf-py" / "gguf" / "__init__.py").write_text("# gguf")
        self.rp_raw = tmp_path / "rp-raw"
        self.rp_raw.mkdir()
        self.forum_sources = []
        for number in range(2):  # a tiny stand-in for the six pinned raw forum files
            data = f"forum parquet {number}".encode()
            name = f"forum-{number}.parquet"
            (self.rp_raw / name).write_bytes(data)
            self.forum_sources.append(heldout_pins.Source(f"stratum-{number}", name, "xenforo", len(data),
                                                          hashlib.sha256(data).hexdigest()))
        self.rp_against = tmp_path / "heldout.txt"
        self.rp_against.write_text("held-out evaluation text")
        self.feedback_tooling = tmp_path / "tooling"
        for relative in (build.FEEDBACK_TOOL, build.FEEDBACK_SOLVER, build.FEEDBACK_STAGE0_EVIDENCE):
            path = self.feedback_tooling / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if relative == build.FEEDBACK_STAGE0_EVIDENCE:  # the real record wraps the gate under `stage0_result`
                path.write_text(json.dumps({"stage0_result": {"gate": {"passed": True}, "note": "caf\u00e9"},
                                            "result_raw_sha256": "provenance"}))
            else:
                path.write_text("research tool fixture")
        codec = self.llama_cpp / ("ggml-base.dll" if os.name == "nt" else "libggml-base.so")
        codec.write_bytes(b"ggml")

    def argv(self, preset: str, *extra: str, mtp: bool = True) -> list[str]:
        argv = ["--preset", preset, "--model", str(self.model), "--out-dir", str(self.out),
                "--serve", str(self.server), "--gptq-python", str(self.gptq_python),
                "--llama-cpp", str(self.llama_cpp), "--llama-cpp-source", str(self.llama_source)]
        preset_object = build.PRESETS.get(preset)
        if preset_object is not None and (preset_object.imatrix_corpus == "roleplay" or preset_object.feedback):
            # --calibration-text is refused for these; the imatrix comes from the roleplay corpus.
            argv += ["--rp-raw", str(self.rp_raw), "--rp-against", str(self.rp_against)]
        else:
            argv += ["--calibration-text", str(self.calibration)]
        if preset_object is not None and preset_object.feedback:
            argv += ["--feedback-tooling", str(self.feedback_tooling)]
        argv += ["--assistant", str(self.assistant)] if mtp else ["--no-mtp"]
        return argv + list(extra)

    def config(self, preset: str, **over) -> build.BuildConfig:
        values = dict(
            preset=build.PRESETS[preset], model=self.model, assistant=self.assistant, with_vision=False,
            out_dir=self.out, work_dir=self.out / "work", name="m-" + preset, python=PY,
            gptq_python=self.gptq_python, calibration_text=self.calibration, perplexity_exe=self.perplexity,
            llama_cpp=self.llama_cpp, llama_cpp_source=self.llama_source,
            rp_raw=self.rp_raw, rp_against=(self.rp_against,),
            feedback_tooling=self.feedback_tooling,
        )
        values.update(over)
        return build.BuildConfig(**values)


@pytest.fixture
def env(tmp_path, monkeypatch):
    value = Env(tmp_path)
    monkeypatch.setattr(inputs, "forum_sources", lambda: tuple(value.forum_sources))
    return value


def serve_settings(env: Env, **over) -> build.ServeSettings:
    return build.ServeSettings(server_exe=env.server, **over)


def preflight(env: Env, cfg: build.BuildConfig, probes=None, **over) -> checks.Report:
    identity = build.build_identity(cfg)
    return checks.preflight(cfg, serve_settings(env, **over), env.server, probes or FakeProbes(),
                            build.fingerprint_of(identity), identity)


def finding(report: checks.Report, what: str) -> checks.Finding:
    matches = [item for item in report.findings if item.what == what]
    assert matches, f"no finding {what!r}: {[item.what for item in report.findings]}"
    return matches[0]


# ---------------------------------------------------------------- preset -> commands


def w(cfg: build.BuildConfig, *parts: str) -> str:
    return str(cfg.work(*parts))


def convert_expected(cfg: build.BuildConfig, *recipe: str, mtp: bool = True, text_only: bool = True) -> list[str]:
    argv = [PY, "-m", "tools.convert.gemma4_q4", "convert", "--model", str(cfg.model), "--weights", "q4_g32", *recipe]
    argv += ["--text-only"] if text_only else ["--vision-tower", cfg.vision_tower]
    argv += ["--mtp-assistant", str(cfg.assistant)] if mtp else ["--no-mtp"]
    return argv + ["--name", cfg.name, "--out", str(cfg.artifact)]


def plan_by_id(cfg: build.BuildConfig) -> dict[str, build.Step]:
    return {step.id: step for step in build.build_plan(cfg)}


def test_every_preset_has_the_documented_recipe_flags(env):
    expected = {
        "best-small": ("--gptq-source", str(env.out / "work" / "gptq"), "--native-groups"),
        "best-medium": ("--gptq-source", str(env.out / "work" / "gptq")),
        "draft": (),
    }
    for preset, recipe in expected.items():
        cfg = env.config(preset, calibration_text=None)
        assert plan_by_id(cfg)["convert"].argv == convert_expected(cfg, *recipe), preset


def test_gptq_and_draft_preserve_their_recipes():
    small, medium = build.PRESETS["best-small"], build.PRESETS["best-medium"]
    assert (small.format_name, small.group_size, small.native_groups, small.method) == ("q4_g256_fp16", 256, True, "gptq")
    assert (medium.format_name, medium.group_size, medium.native_groups, medium.method) == (
        "q4_g32_fp16", 32, False, "gptq")
    assert build.PRESETS["draft"].method == "plain"
    assert round(small.file_gb * 1e9, -7) == 16.85e9 and round(medium.file_gb * 1e9, -7) == 18.41e9
    assert small.kl > medium.kl
    assert build.PRESETS["draft"].group_size == 32


def test_gptq_steps_are_the_documented_commands(env):
    for preset, group in (("best-small", "256"), ("best-medium", "32")):
        cfg = env.config(preset)
        steps = plan_by_id(cfg)
        gptq_dir = build.REPO_ROOT / "tools" / "gptq"
        gpy = str(env.gptq_python)
        tok = str(env.model / "tokenizer.json")
        assert list(steps) == ["calibration-render", "calibration-tokens", "text-tree", "gptq", "gptq-check",
                               "convert", "receipt-check", "finalize"]
        assert steps["calibration-render"].argv == [
            PY, "-m", "tools.convert.gemma4_q4", "calibration-text", "--tokenizer", tok, "--source",
            str(env.calibration), "--prefix-ids", PREFIX, "--chunks", "400", "--ctx-size", "512", "--out",
            w(cfg, "calibration", "templated.txt")]
        # The GPTQ scripts run in the GPTQ interpreter, the converter in the builder's own.
        assert steps["calibration-render"].argv[0] == PY
        assert steps["calibration-tokens"].argv == [
            gpy, str(gptq_dir / "make_calib.py"), "--text", w(cfg, "calibration", "templated.txt"),
            "--tokenizer", tok, "--out", w(cfg, "calib.pt"), "--context", "512", "--prefix-ids", PREFIX]
        assert steps["text-tree"].argv == [
            gpy, str(gptq_dir / "make_text_tree.py"), "--model", str(env.model), "--out", w(cfg, "text60")]
        assert steps["gptq"].argv == [
            gpy, str(gptq_dir / "run_gptq.py"), "--tree", w(cfg, "text60"), "--calib", w(cfg, "calib.pt"),
            "--out", w(cfg, "gptq"), "--recipe", "gemma4_31b", "--observer", "imatrix_mse", "--group-size", group,
            "--max-cpu-gb", "32", "--offload-dir", w(cfg, "offload"), "--peak-log", w(cfg, "gptq.peak.jsonl")]
        assert steps["gptq-check"].argv == [
            gpy, str(gptq_dir / "check_checkpoint.py"), "--gptq", w(cfg, "gptq"), "--tree", w(cfg, "text60")]
        assert steps["gptq"].prune_always == (cfg.work("offload"),)
        assert steps["gptq-check"].prune_if_short == (cfg.work("text60"),)


@pytest.mark.parametrize("preset, quant", [("iq3-xs", "IQ3_XS"), ("iq3-xxs", "IQ3_XXS")])
def test_iq3_uses_own_q8_imatrix_and_imports_blocks_with_assistant(env, preset, quant):
    cfg = env.config(preset)
    steps = plan_by_id(cfg)
    assert list(steps) == ["calibration-render", "gguf-bf16", "gguf-q8", "imatrix", "gguf-quantize",
                           "convert", "receipt-check", "finalize"]
    assert steps["gguf-bf16"].argv == [
        PY, str(env.llama_source / "convert_hf_to_gguf.py"), str(env.model), "--outtype", "bf16",
        "--outfile", w(cfg, "model-bf16.gguf")]
    tool = str(env.llama_cpp / launcher.exe_name("llama-quantize"))
    assert steps["gguf-q8"].argv == [tool, w(cfg, "model-bf16.gguf"), w(cfg, "model-q8_0.gguf"), "Q8_0"]
    assert steps["imatrix"].argv == [
        str(env.llama_cpp / launcher.exe_name("llama-imatrix")), "-m", w(cfg, "model-q8_0.gguf"),
        "-o", w(cfg, "imatrix.gguf"), "--output-format", "gguf", "--no-ppl", "--ctx-size", "512",
        "--no-op-offload", "--file", w(cfg, "calibration", "templated.txt"), "--chunks", "400",
        "--parse-special"]
    argv = steps["gguf-quantize"].argv
    assert argv[:3] == [tool, "--imatrix", w(cfg, "imatrix.gguf")]
    assert argv[-3:] == [w(cfg, "model-bf16.gguf"), w(cfg, f"model-{quant}.gguf"), quant]
    pins = argv[3:-3]
    assert pins[::2] == ["--tensor-type"] * len(pins[1::2])
    assert "attn_output=IQ3_S" in pins
    if quant == "IQ3_XS":
        assert "attn_v=IQ3_S" in pins and "ffn_down=IQ3_S" in pins
        assert r"blk\.([0-6]|5[2-9])\.ffn_(gate|up)=IQ3_S" in pins
    else:
        assert "attn_q=IQ2_S" in pins and "attn_k=IQ2_S" in pins
    assert steps["convert"].argv == convert_expected(cfg, "--gguf-source", w(cfg, f"model-{quant}.gguf"))
    assert not any("gptq" in step for step in steps)
    assert steps["imatrix"].prune_always == (cfg.work("model-q8_0.gguf"),)
    assert steps["gguf-quantize"].prune_always == (cfg.work("model-bf16.gguf"),)


@pytest.mark.parametrize("preset", ["iq3-xs", "iq3-xxs"])
def test_iq3_score_uses_default_policy_not_the_q4_experiment_switch(env, preset):
    cfg = env.config(preset, score=True)
    steps = plan_by_id(cfg)
    assert steps["score-run"].env == {}
    assert "GGUF AllowA8" in steps["score-run"].title
    twin = steps["score-candidate"].argv
    assert "--gguf-source" in twin and "--no-mtp" in twin and "--mtp-assistant" not in twin


def test_a_gptq_build_downloads_the_pinned_corpus_without_a_text_file(env):
    cfg = env.config("best-small", calibration_text=None)
    steps = plan_by_id(cfg)
    assert list(steps)[:2] == ["calibration-source", "calibration-render"]
    assert build.CALIBRATION_URL in steps["calibration-source"].note
    assert build.CALIBRATION_REVISION in build.CALIBRATION_URL


def test_draft_is_a_plain_convert_and_no_mtp_vision_variants(env):
    cfg = env.config("draft", assistant=None, with_vision=True)
    steps = plan_by_id(cfg)
    assert list(steps) == ["convert", "receipt-check", "finalize"]
    assert steps["convert"].argv == convert_expected(cfg, mtp=False, text_only=False)


def test_score_steps_use_the_native_full_vocabulary_kl_and_explicit_exact_route(env):
    cfg = env.config("best-small", score=True)
    steps = plan_by_id(cfg)
    assert list(steps)[-6:] == ["score-corpus", "score-reference", "score-reference-write", "score-candidate",
                                "score-run", "score-report"]
    root = cfg.work("score")
    common = ["--corpus", str(root / "corpus" / "manifest.json"), "--context", "512", "--stride", "256",
              "--prefill-chunk", "128", "--kv-dtype", "fp8", "--logits-dtype", "bf16",
              "--full-vocab-prefix-ids", PREFIX]
    assert steps["score-reference-write"].argv == [
        str(env.perplexity), str(root / "ref-fp8row.ninfer")] + common + [
        "--output", str(root / "ref-run"), "--full-vocab-reference-write", str(root / "ref.nklref")]
    assert steps["score-run"].argv == [str(env.perplexity), str(root / "candidate.ninfer")] + common + [
        "--full-vocab-reference", str(root / "ref.nklref"), "--output", str(root / "run")]
    assert steps["score-run"].env == {build.EXACT_ROUTE_ENV: "1"} and "NINFER" not in build.EXACT_ROUTE_ENV
    assert not steps["score-reference-write"].env
    twin = steps["score-candidate"].argv
    assert "--no-mtp" in twin and "--text-only" in twin and "--mtp-assistant" not in twin
    assert steps["score-reference"].argv[-4:-2] == ["--weights", "fp8_row"]
    assert steps["gptq-check"].prune_if_short == (cfg.work("text60"),)


def test_score_report_reads_the_native_report_structure(env):
    cfg = env.config("best-small", score=True)
    builder, _, _ = make_builder(env, cfg)
    builder.open_work_dir()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.artifact.write_bytes(b"abc")
    write_receipt(cfg)
    run = cfg.work("score", "run")
    run.mkdir(parents=True)
    (run / "report.json").write_text(json.dumps({
        "kl": {"statistics": {"overall": {"mean_kl": 0.12, "mean_delta_nll": 0.03, "top1_disagreement": 0.2}}},
        "overall": {"perplexity": 7.5},
    }))
    build.score_report(builder)
    assert builder.score == {"mean_kl": 0.12, "mean_delta_nll": 0.03, "top1_disagreement": 0.2, "perplexity": 7.5}
    assert "Mean KL vs FP8-row reference: 0.1200" in (env.out / "BUILD-SUMMARY.md").read_text()


# ---------------------------------------------------------------- dry run through the command line


@pytest.mark.parametrize("preset", list(build.PRESETS))
def test_dry_run_prints_the_plan_for_every_preset_and_writes_nothing(env, capsys, preset):
    before = sorted(path for path in env.root.rglob("*"))
    code = cli.main(env.argv(preset, "--dry-run", "--yes"), probes=FakeProbes())
    out = capsys.readouterr().out
    assert code == 0
    assert "Dry run: nothing was written." in out and "[FAIL]" not in out
    assert build.PRESETS[preset].summary in out and "tools.convert.gemma4_q4 convert" in out
    assert " min  " in out
    assert sorted(path for path in env.root.rglob("*")) == before
    assert not env.out.exists()


@pytest.mark.parametrize("preset, reason", [("lite-medium", "q4_g32_s6_fp16"), ("lite-small", "llama.cpp"),
                                             ("nonsense", "choose one of")])
def test_unavailable_and_unknown_presets_are_refused_with_the_reason(env, capsys, preset, reason):
    assert cli.main(env.argv(preset, "--dry-run"), probes=FakeProbes()) == 1
    assert reason in capsys.readouterr().err
    assert not env.out.exists()


def test_dry_run_exits_zero_even_when_checks_would_stop_a_real_run(env, capsys):
    probes = FakeProbes(gpu=None)
    assert cli.main(env.argv("draft", "--dry-run"), probes=probes) == 0
    out = capsys.readouterr().out
    assert "[FAIL] GPU" in out and "would stop a real run" in out


def test_check_exit_code_follows_the_checks(env, capsys):
    assert cli.main(env.argv("best-small", "--check"), probes=FakeProbes()) == 0
    assert "All checks passed." in capsys.readouterr().out
    assert cli.main(env.argv("best-small", "--check"), probes=FakeProbes(gpu=None)) == 1
    assert "1 check(s) failed." in capsys.readouterr().out


def test_real_run_stops_on_failed_checks_without_writing(env, capsys):
    assert cli.main(env.argv("draft", "--yes"), probes=FakeProbes(ram=(1, 1), gpu=None)) == 1
    assert not env.out.exists()
    assert "Not starting" in capsys.readouterr().err


def test_confirmation_is_required_without_yes(env, capsys, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert cli.main(env.argv("draft"), probes=FakeProbes()) == 1
    assert "pass --yes" in capsys.readouterr().err
    assert not env.out.exists()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert cli.main(env.argv("draft"), probes=FakeProbes()) == 1
    assert not env.out.exists()


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--alias", "bad alias"], "--alias"),
        (["--port", "70000"], "--port"),
        (["--host", 'a"b'], "--host"),
        (["--top-k", "65"], "--top-k"),
        (["--host-context-mib", "0"], "--host-context-mib"),
        (["--draft-tokens", "9"], "--draft-tokens"),
    ],
)
def test_argument_mistakes_are_refused_before_any_probe(env, capsys, extra, message):
    assert cli.main(env.argv("draft", "--dry-run", *extra), probes=FakeProbes()) == 1
    assert message in capsys.readouterr().err


def test_mtp_choice_is_required_and_exclusive(env, capsys):
    argv = env.argv("draft", "--no-mtp")  # assistant and --no-mtp together
    assert cli.main(argv, probes=FakeProbes()) == 1
    assert "--assistant" in capsys.readouterr().err
    neither = [a for a in env.argv("draft", mtp=False) if a != "--no-mtp"]
    assert cli.main(neither, probes=FakeProbes()) == 1
    assert "explicitly --no-mtp" in capsys.readouterr().err


def test_help_names_infernix_the_presets_and_the_fp8_profile(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for token in (*build.PRESETS, "infernix-serve", "FP8", "--assistant", "--no-mtp", "--out-dir", "--work-dir",
                  "--calibration-text", "--gptq-python", "--score", "--serve", "setup-gptq", "launcher",
                  "serve-check"):
        assert token in text


def test_module_entry_point_runs_from_the_repository_root():
    result = subprocess.run(
        [sys.executable, "-m", "tools.convert.gemma4_build", "--list-presets"], cwd=build.REPO_ROOT,
        capture_output=True, text=True, check=True,
    )
    assert "best-small" in result.stdout and "best-medium" in result.stdout and "lite-" not in result.stdout


def test_the_gptq_interpreter_comes_from_the_argument_then_the_environment(env, monkeypatch):
    monkeypatch.delenv(build.GPTQ_PYTHON_ENV, raising=False)
    default = build.default_gptq_python()
    assert default.parent.parent == build.REPO_ROOT / ".venv-gptq"
    monkeypatch.setenv(build.GPTQ_PYTHON_ENV, str(env.gptq_python))
    assert build.default_gptq_python() == env.gptq_python
    args = cli.build_parser().parse_args([a for a in env.argv("best-small") if a not in
                                          ("--gptq-python", str(env.gptq_python))])
    assert cli.resolve_config(args)[0].gptq_python == env.gptq_python.absolute()
    explicit = cli.build_parser().parse_args(env.argv("best-small", "--gptq-python", str(env.root / "other.exe")))
    assert cli.resolve_config(explicit)[0].gptq_python == (env.root / "other.exe").absolute()


def test_llama_cpp_paths_use_explicit_arguments_then_environment(env, monkeypatch):
    monkeypatch.setenv(build.LLAMA_CPP_ENV, str(env.root / "env-bin"))
    monkeypatch.setenv(build.LLAMA_CPP_SOURCE_ENV, str(env.root / "env-src"))
    cfg = cli.resolve_config(cli.build_parser().parse_args(env.argv("iq3-xs")))[0]
    assert cfg.llama_cpp == env.llama_cpp.resolve() and cfg.llama_cpp_source == env.llama_source.resolve()
    argv = env.argv("iq3-xs")
    for flag in ("--llama-cpp", "--llama-cpp-source"):
        index = argv.index(flag)
        del argv[index:index + 2]
    cfg = cli.resolve_config(cli.build_parser().parse_args(argv))[0]
    assert cfg.llama_cpp == (env.root / "env-bin").resolve()
    assert cfg.llama_cpp_source == (env.root / "env-src").resolve()
    monkeypatch.delenv(build.LLAMA_CPP_ENV)
    monkeypatch.delenv(build.LLAMA_CPP_SOURCE_ENV)
    cfg = cli.resolve_config(cli.build_parser().parse_args(argv))[0]
    assert cfg.llama_cpp is None and cfg.llama_cpp_source is None


# ---------------------------------------------------------------- preflight with fake probes


def test_healthy_machine_passes_every_preset(env):
    for preset in build.PRESETS:
        report = preflight(env, env.config(preset))
        assert not report.failed, [item.render() for item in report.failed]


@pytest.mark.parametrize(
    "preset, probes, what, cause, action",
    [
        ("best-small", FakeProbes(gpu=checks.GpuInfo("RTX", 32607, 8000, "12.0")), "GPU memory", "needs 12 GiB",
         "nvidia-smi"),
        ("best-small", FakeProbes(gpu=None), "GPU", "no NVIDIA GPU", "driver"),
        ("best-small", FakeProbes(ram=(64 * 2**30, 20 * 2**30)), "RAM", "20 GiB available", "close other programs"),
        ("best-small", FakeProbes(disk=30e9), "disk, work dir and output (same drive)", "30 GB free", "--work-dir"),
        ("best-small", FakeProbes(git=("b" * 40, [" M tools/x.py"])), "infernix checkout", "tracked file",
         "commit or stash"),
        ("best-small", FakeProbes(formats=False), "infernix-serve", "does not know the q4_g256_fp16", "rebuild"),
        ("best-small", FakeProbes(cuda=False), "converter Python", "CUDA", "CUDA build of torch"),
        ("best-small", FakeProbes(missing_packages=("tokenizers",)), "converter Python packages", "tokenizers",
         "pip install tokenizers"),
        ("best-small", FakeProbes(gptq_versions={"transformers": "99.0.0"}), "GPTQ environment",
         f"transformers 99.0.0 (pinned {PINS['transformers']})", "setup-gptq"),
    ],
)
def test_preflight_failures_name_the_cause_and_the_next_action(env, preset, probes, what, cause, action):
    item = finding(preflight(env, env.config(preset), probes), what)
    assert item.level == "fail" and cause in item.detail + item.what and action in item.action


def test_comfortable_disk_threshold_warns_instead_of_failing(env):
    item = finding(preflight(env, env.config("best-small"), FakeProbes(disk=90e9)), "disk, work dir and output (same drive)")
    assert item.level == "warn" and "103 GB" in item.detail


def test_missing_gptq_environment_points_at_setup_gptq(env, tmp_path):
    cfg = env.config("best-medium", gptq_python=tmp_path / "missing" / "python.exe")
    item = finding(preflight(env, cfg), "GPTQ environment")
    assert item.level == "fail" and "setup-gptq --venv" in item.action and build.GPTQ_PYTHON_ENV in item.action


def test_iq3_missing_tools_are_actionable_and_do_not_require_gptq(env):
    cfg = env.config("iq3-xs", llama_cpp=None, llama_cpp_source=None, gptq_python=None)
    report = preflight(env, cfg)
    assert "--llama-cpp" in finding(report, "llama-quantize").action
    assert "--llama-cpp" in finding(report, "llama-imatrix").action
    assert "--llama-cpp-source" in finding(report, "llama.cpp source").action
    assert not any(item.what == "GPTQ environment" for item in report.findings)


def test_iq3_needs_gguf_conversion_dependencies(env):
    item = finding(preflight(env, env.config("iq3-xs"), FakeProbes(missing_packages=("gguf",))),
                   "converter Python packages")
    assert item.level == "fail" and "pip install gguf" in item.action


def test_model_checks_reuse_the_converter_and_name_the_fix(tmp_path):
    for label, kwargs in (
        ("fp16", dict(dtype="F16")),
        ("moe", dict(config=gemma_config(hidden=2816))),
        ("short", dict(config=gemma_config(layers=30))),
    ):
        folder = make_model(tmp_path / label, **kwargs)
        with pytest.raises(ValueError):
            checks.inspect_model(folder)
    folder = make_model(tmp_path / "ok")
    facts = checks.inspect_model(folder)
    assert facts["shards"] == 1 and facts["vision"] is False
    (folder / "model-00001-of-00001.safetensors").unlink()
    with pytest.raises(ValueError, match="missing weight files"):
        checks.inspect_model(folder)


def test_bad_model_and_assistant_report_actions(env):
    (env.model / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
    (env.assistant / "config.json").write_text(json.dumps({"architectures": ["Other"]}))
    report = preflight(env, env.config("draft"))
    assert "Hugging Face directory" in finding(report, "model").action
    assert "--no-mtp" in finding(report, "MTP assistant").action


def test_server_missing_dlls_and_missing_binary(env):
    warn = finding(preflight(env, env.config("draft"), FakeProbes(dlls=["avcodec-*.dll"])), "server DLLs")
    assert warn.level == "warn" and "--cuda-bin" in warn.action
    report = checks.preflight(env.config("draft"), build.ServeSettings(), None, FakeProbes(), "x", {})
    assert "--serve" in finding(report, "infernix-serve").action
    skipped = checks.preflight(env.config("draft"), build.ServeSettings(launcher=False), None, FakeProbes(), "x", {})
    assert finding(skipped, "launcher").level == "ok"


def test_score_prerequisites_are_checked(env):
    env.perplexity.unlink()
    cfg = env.config("draft", score=True)
    item = finding(preflight(env, cfg), "--score prerequisites")
    assert item.level == "fail" and "infernix-perplexity" in item.detail and "drop --score" in item.action


def test_out_and_work_dirs_must_stay_outside_the_source(env):
    cfg = env.config("draft", out_dir=env.model / "out", work_dir=env.model / "work")
    report = preflight(env, cfg)
    assert finding(report, "--out-dir").level == "fail" and finding(report, "--work-dir").level == "fail"


# ---------------------------------------------------------------- runner, resume, receipts


def write_receipt(cfg: build.BuildConfig, status: str = "storage-verified; runtime-and-quality-unverified") -> None:
    data = cfg.artifact.read_bytes()
    receipt = {"status": status, "revision": "r" * 40, "recipe": "test", "seconds": 1.0,
               "artifact": {"file_bytes": len(data), "file_sha256": {cfg.artifact.name: hashlib.sha256(data).hexdigest()}}}
    Path(str(cfg.artifact) + ".build.json").write_text(json.dumps(receipt))


class FakeRunner:
    """Stands in for the child processes: records commands and creates each step's declared outputs."""

    def __init__(self, cfg: build.BuildConfig, steps: list[build.Step], fail: set[str] = frozenset()):
        self.cfg, self.fail, self.calls = cfg, set(fail), []
        self.by_argv = {tuple(step.argv): step for step in steps if step.argv}

    def __call__(self, argv, log_path, env, cwd, status):
        step = self.by_argv[tuple(argv)]
        self.calls.append(step.id)
        assert cwd == build.REPO_ROOT
        log_path.write_text(f"ran {step.id}\n")
        if step.id in self.fail:
            return 3
        for path in step.outputs:
            if path.suffix in (".ninfer",):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"artifact bytes")
                write_receipt(self.cfg)
            elif path.name.endswith((".json", ".jsonl")) or path.suffix in (".txt", ".pt", ".gguf", ".nklref"):
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_text("x")
            elif not str(path).endswith((".build.json", ".conversion.json")):
                path.mkdir(parents=True, exist_ok=True)
                (path / "blob").write_bytes(b"x" * 10)
        return 0


def make_builder(env, cfg, *, fail=(), disk_free=None, out=None, **serve):
    steps = build.build_plan(cfg)
    runner = FakeRunner(cfg, steps, set(fail))
    identity = build.build_identity(cfg)
    messages = [] if out is None else out
    builder = build.Builder(
        cfg, steps, identity, serve_settings(env, **serve), server_exe=env.server, runner=runner,
        out=messages.append, disk_free=disk_free or (lambda path: 10**13),
        artifact_info=launcher.ArtifactInfo(True, False, 262144),
    )
    return builder, runner, messages


def test_failure_names_the_log_and_a_rerun_skips_finished_steps(env):
    cfg = env.config("best-small")
    builder, runner, messages = make_builder(env, cfg, fail={"gptq"})
    with pytest.raises(build.BuildError) as error:
        builder.run()
    assert "step gptq failed (exit code 3)" in str(error.value)
    assert str(cfg.work("logs", "04-gptq.log")) in str(error.value) and "rerun the same command" in str(error.value)
    assert runner.calls == ["calibration-render", "calibration-tokens", "text-tree", "gptq"]
    state = json.loads(cfg.work("build-state.json").read_text())
    assert state["steps"]["gptq"]["status"] == "failed" and state["steps"]["text-tree"]["status"] == "done"

    again, second, messages = make_builder(env, cfg)
    again.run()
    assert second.calls == ["gptq", "gptq-check", "convert"]
    assert sum("already done, skipped" in line for line in messages) == 3
    assert not cfg.work("offload").exists()  # scratch is removed as soon as GPTQ is done
    assert cfg.work("text60").exists()  # the tree stays while disk is plentiful


def test_a_third_run_after_success_skips_everything(env):
    cfg = env.config("draft")
    first, runner, _ = make_builder(env, cfg)
    first.run()
    second, rerun, messages = make_builder(env, cfg)
    second.run()
    assert runner.calls == ["convert"] and rerun.calls == []
    assert sum("already done" in line for line in messages) == 3


def test_deliverables_summary_and_the_launcher_carry_the_operator_profile(env):
    cfg = env.config("best-small")
    builder, _, _ = make_builder(env, cfg)
    builder.run()
    assert builder.cleanup() is True and not cfg.work_dir.exists()
    names = sorted(path.name for path in env.out.iterdir())
    assert names == sorted([cfg.artifact.name, cfg.artifact.name + ".build.json",
                            cfg.artifact.name + ".conversion.json", f"serve-{cfg.name}.cmd", "BUILD-SUMMARY.md",
                            f"{cfg.name}.gemma4-build.json"])
    summary = (env.out / "BUILD-SUMMARY.md").read_text()
    digest = hashlib.sha256(b"artifact bytes").hexdigest()
    assert digest in summary and "best-small" in summary and "infernix-serve" in summary
    assert "FP8 KV cache and FP8 attention QK" in summary and "--any-model-name" in summary
    assert "`131k`" in summary and "mean KL 0.1213" in summary
    receipt = json.loads((env.out / f"{cfg.name}.gemma4-build.json").read_text())
    assert receipt["schema"] == build.BUILD_SCHEMA and receipt["sha256"] == digest and receipt["mtp"] is True
    assert receipt["serve"] == {"kv": "fp8", "qk": "fp8", "sliding_kv": "fp8"}
    plan = build.parse_launcher(env.out / f"serve-{cfg.name}.cmd")
    assert plan.server == env.server.resolve() and plan.artifact == cfg.artifact.resolve()
    assert plan.effective_profile() == {
        "host": "0.0.0.0", "port": 8001, "model_id": "131k", "model_match": "any", "max_context": 131072,
        "kv_dtype": "fp8", "gemma4_qk": "fp8", "prefill_chunk": "auto", "draft_tokens": "3", "spec_min_p": "0.9",
        "logits_dtype": "bf16", "host_context_mib": 8192, "device_snapshot_slots": 0,
        "gemma4_sliding_kv": "fp8",
    }
    flags = list(plan.flags)
    assert flags[flags.index("--spec") + 1] == "mtp" and flags[flags.index("--max-concurrency") + 1] == "1"
    assert "--no-prefix-reuse" not in flags and "--vision" not in flags


def test_keep_work_and_protected_directories(env):
    cfg = env.config("draft", keep_work=True)
    builder, _, _ = make_builder(env, cfg)
    builder.run()
    assert builder.cleanup() is False and cfg.work_dir.exists()
    for bad in (env.out, env.out.parent, env.model, build.REPO_ROOT):
        guarded = env.config("draft", work_dir=bad)
        other, _, _ = make_builder(env, guarded)
        other.state = {}
        with pytest.raises(build.BuildError, match="refusing to delete"):
            other.cleanup()


def test_a_work_dir_made_with_other_arguments_is_refused(env):
    cfg = env.config("best-small")
    builder, _, _ = make_builder(env, cfg, fail={"gptq"})
    with pytest.raises(build.BuildError):
        builder.run()
    other = env.config("best-medium", name=cfg.name)
    again, _, _ = make_builder(env, other)
    with pytest.raises(build.BuildError, match=r"different arguments \(.*preset"):
        again.run()
    assert "different arguments" in finding(preflight(env, other), "work dir").detail


def test_calibration_file_change_changes_the_identity(env):
    cfg = env.config("best-small")
    before = build.fingerprint_of(build.build_identity(cfg))
    env.calibration.write_text("other text")
    assert build.fingerprint_of(build.build_identity(cfg)) != before


@pytest.mark.parametrize("preset", ["iq3-xs", "iq3-xxs"])
def test_iq3_runner_resumes_after_quantizer_failure_and_records_its_representation(env, preset):
    cfg = env.config(preset)
    builder, first, _ = make_builder(env, cfg, fail={"gguf-quantize"})
    with pytest.raises(build.BuildError, match="step gguf-quantize failed"):
        builder.run()
    assert first.calls == ["calibration-render", "gguf-bf16", "gguf-q8", "imatrix", "gguf-quantize"]
    assert not cfg.work("model-q8_0.gguf").exists()
    assert cfg.work("model-bf16.gguf").exists()
    again, resumed, _ = make_builder(env, cfg)
    again.run()
    assert resumed.calls == ["gguf-quantize", "convert"]
    assert not cfg.work("model-bf16.gguf").exists()
    summary = (cfg.out_dir / "BUILD-SUMMARY.md").read_text()
    assert "IQ3 GGUF blocks, AllowA8 for prefill and decode" in summary
    assert "own Q8_0 reference" in summary
    assert "4-bit weights" not in summary
    profile = build.parse_launcher(cfg.out_dir / f"serve-{cfg.name}.cmd")
    assert (profile.draft_tokens, profile.spec_min_p) == ("3", "0.9") and profile.prefill_chunk == "auto"
    third, rerun, _ = make_builder(env, cfg)
    third.run()
    assert not rerun.calls


def test_iq3_build_identity_pins_llama_source_and_allocation(env):
    before = build.build_identity(env.config("iq3-xs"))
    assert before["gguf_recipe"]["type"] == "IQ3_XS"
    after = build.build_identity(env.config("iq3-xs", llama_cpp_source=env.root / "other-source"))
    assert build.fingerprint_of(before) != build.fingerprint_of(after)


IQ3_LLAMA_PRESETS = ["iq3-xs", "iq3-xxs", "forum-iq3-16gb", "forum-iq3-16gb-compact", "forum-iq3-16gb-quality",
                   "iq3-xxs-feedback"]

# every llama.cpp IQ3 preset passes --no-op-offload under the fit default (2026-12-18): without it the
# CPU-resident layers' projection tensors were not all reported (F2 recovery: 362 of 410 projection sets)


@pytest.mark.parametrize("preset", IQ3_LLAMA_PRESETS)
def test_the_default_imatrix_argv_fits_and_legacy_keeps_the_frozen_gpu_layers_flag(env, preset):
    default, legacy = env.config(preset), env.config(preset, imatrix_placement="legacy")
    fitted = plan_by_id(default)["imatrix"].argv
    assert "--gpu-layers" not in fitted  # the fit default (2026-11-29) omits the flag: llama.cpp places the layers itself
    assert fitted.count("--no-op-offload") == 1  # every llama.cpp IQ3 preset: it collects every tensor llama.cpp reports
    frozen = plan_by_id(legacy)["imatrix"].argv
    at = frozen.index("--gpu-layers")
    assert frozen[at:at + 2] == ["--gpu-layers", "999"] and frozen.count("--gpu-layers") == 1
    assert "--no-op-offload" not in frozen  # legacy is the frozen pre-flip argv, byte-identical
    assert fitted == frozen[:at] + ["--no-op-offload"] + frozen[at + 2:]
    assert fitted[-3:] == ["--chunks", "400", "--parse-special"]
    default_steps, legacy_steps = build.build_plan(default), build.build_plan(legacy)
    assert [step.id for step in default_steps] == [step.id for step in legacy_steps]
    for before, after in zip(default_steps, legacy_steps):
        if before.id != "imatrix":  # allocation, damping, Hessian text, assistant, vocabulary: every other command is equal
            assert (before.argv, before.outputs, before.env) == (after.argv, after.outputs, after.env), before.id


def test_the_imatrix_placement_joins_the_work_dir_identity_only_when_it_is_fit(env):
    legacy, fit = env.config("iq3-xxs", imatrix_placement="legacy"), env.config("iq3-xxs", imatrix_placement="fit")
    before, after = build.build_identity(legacy), build.build_identity(fit)
    assert "imatrix_placement" not in before  # a legacy build keeps the pre-2026-11-29 identity, fingerprint, step keys
    assert after["imatrix_placement"] == "fit+no-op-offload"  # every llama.cpp IQ3 preset passes --no-op-offload under fit
    assert build.fingerprint_of(before) != build.fingerprint_of(after)
    plain, _, _ = make_builder(env, legacy)
    fitted, _, _ = make_builder(env, fit)
    assert plain.fingerprint != fitted.fingerprint
    assert all(plain.step_key(one) != fitted.step_key(two) for one, two in zip(plain.steps, fitted.steps))
    assert "imatrix_placement" not in build.build_identity(env.config("best-small", imatrix_placement="fit"))
    assert build.fingerprint_of(build.build_identity(env.config("iq3-xxs", imatrix_placement="default"))) \
        == build.fingerprint_of(before)  # the pre-flip flag value `default` still means the legacy recipe


@pytest.mark.parametrize("first, second", [("fit", "legacy"), ("legacy", "fit")])
def test_fit_and_legacy_work_dirs_never_resume_each_other(env, first, second):
    cfg = env.config("iq3-xxs", imatrix_placement=first)
    builder, ran, _ = make_builder(env, cfg, fail={"gguf-quantize"})
    with pytest.raises(build.BuildError, match="step gguf-quantize failed"):
        builder.run()
    assert "imatrix" in ran.calls
    other = env.config("iq3-xxs", imatrix_placement=second)
    again, rerun, _ = make_builder(env, other)
    with pytest.raises(build.BuildError, match=r"different arguments \(.*imatrix_placement"):
        again.run()
    assert rerun.calls == []
    assert "imatrix_placement" in finding(preflight(env, other), "work dir").detail
    same, resumed, _ = make_builder(env, cfg)
    same.run()
    assert resumed.calls == ["gguf-quantize", "convert"]  # the original placement still resumes


def test_a_no_op_offload_work_dir_resumes_only_a_same_marker_fit(env):
    """The fit+no-op-offload identity never resumes an older fit work dir (the pre-2026-12-18 recipe)."""
    cfg = env.config("iq3-xxs")
    builder, ran, _ = make_builder(env, cfg, fail={"gguf-quantize"})
    with pytest.raises(build.BuildError, match="step gguf-quantize failed"):
        builder.run()
    assert "imatrix" in ran.calls
    state = build.read_json(cfg.work("build-state.json"))
    assert state["identity"]["imatrix_placement"] == "fit+no-op-offload"
    stale = {**state["identity"], "imatrix_placement": "fit"}  # the pre-2026-12-18 identity of the same recipe
    state["identity"] = stale
    state["fingerprint"] = build.fingerprint_of(stale)
    build.write_json(cfg.work("build-state.json"), state)
    refused, rerun, _ = make_builder(env, cfg)
    with pytest.raises(build.BuildError, match=r"different arguments \(.*imatrix_placement"):
        refused.run()
    assert rerun.calls == []
    state["identity"] = build.build_identity(cfg)
    state["fingerprint"] = build.fingerprint_of(state["identity"])
    build.write_json(cfg.work("build-state.json"), state)
    same, resumed, _ = make_builder(env, cfg)
    same.run()
    assert resumed.calls == ["gguf-quantize", "convert"]


def test_a_pre_flip_work_dir_and_receipt_interpret_as_legacy(env):
    """Receipts and work dirs written before the 2026-11-29 flip carry no placement key or the value `default`."""
    legacy = env.config("iq3-xxs", imatrix_placement="legacy")
    builder, _, _ = make_builder(env, legacy, fail={"gguf-quantize"})
    with pytest.raises(build.BuildError, match="step gguf-quantize failed"):
        builder.run()
    state = build.read_json(legacy.work("build-state.json"))
    assert "imatrix_placement" not in state["identity"]  # exactly what the pre-flip code wrote
    assert build.fingerprint_of(state["identity"]) == build.fingerprint_of(build.build_identity(legacy))
    fitted, rerun, _ = make_builder(env, env.config("iq3-xxs"))  # today's fit default is a different recipe
    with pytest.raises(build.BuildError, match=r"different arguments \(.*imatrix_placement"):
        fitted.run()
    assert rerun.calls == []
    aliased, resumed, _ = make_builder(env, env.config("iq3-xxs", imatrix_placement="default"))  # the old flag value
    aliased.run()
    assert resumed.calls == ["gguf-quantize", "convert"]  # `default` still resumes the pre-flip work dir: legacy
    cfg = env.config("iq3-xxs", out_dir=env.root / "out-b", work_dir=env.root / "out-b" / "work", name="m-iq3-xxs-b")
    summary_builder, _, _ = make_builder(env, cfg)
    summary_builder.run()
    info = json.loads((cfg.out_dir / f"{cfg.name}.gemma4-build.json").read_text())
    assert info["imatrix_placement"] == "fit"
    old_receipt = {**info, "imatrix_placement": "default"}  # the value a pre-flip receipt recorded
    summary = build.render_summary(old_receipt)
    assert "Importance-matrix placement: `default`" in summary and "--gpu-layers 999" in summary
    assert "record this value as `default`" in summary and "the default since 2026-11-29" not in summary


@pytest.mark.parametrize("placement", ["fit", "legacy"])
def test_the_receipt_and_summary_state_the_imatrix_placement(env, placement):
    cfg = env.config("iq3-xxs", imatrix_placement=placement, work_dir=env.root / "out" / f"work-{placement}",
                     name=f"m-iq3-xxs-{placement}")
    builder, _, _ = make_builder(env, cfg)
    builder.run()
    receipt = json.loads((cfg.out_dir / f"{cfg.name}.gemma4-build.json").read_text())
    summary = (cfg.out_dir / "BUILD-SUMMARY.md").read_text()
    assert receipt["imatrix_placement"] == placement
    if placement == "fit":
        assert "Importance-matrix placement: `fit`" in summary and "the default since 2026-11-29" in summary
        assert "negligible paired KL effect" in summary
    else:
        assert "Importance-matrix placement: `legacy`" in summary and "--gpu-layers 999" in summary
    draft = env.config("draft", out_dir=env.root / "out-draft", work_dir=env.root / "out-draft" / "work", name="d")
    plain, _, _ = make_builder(env, draft)
    plain.run()
    assert json.loads((draft.out_dir / "d.gemma4-build.json").read_text())["imatrix_placement"] is None
    assert "Importance-matrix placement" not in (draft.out_dir / "BUILD-SUMMARY.md").read_text()


def test_a_foreign_non_empty_work_dir_is_refused(env):
    cfg = env.config("draft")
    cfg.work_dir.mkdir(parents=True)
    (cfg.work_dir / "precious.txt").write_text("mine")
    builder, runner, _ = make_builder(env, cfg)
    with pytest.raises(build.BuildError, match="not a gemma4_build work dir"):
        builder.run()
    assert runner.calls == [] and (cfg.work_dir / "precious.txt").exists()


def test_an_existing_output_is_never_overwritten(env):
    cfg = env.config("draft")
    cfg.out_dir.mkdir(parents=True)
    cfg.artifact.write_bytes(b"someone else's file")
    builder, runner, _ = make_builder(env, cfg)
    with pytest.raises(build.BuildError, match="Output already exists"):
        builder.run()
    assert runner.calls == [] and cfg.artifact.read_bytes() == b"someone else's file"
    assert finding(preflight(env, cfg), "output").level == "fail"


def test_big_intermediates_are_removed_only_when_disk_is_short(env):
    cfg = env.config("best-small")
    short, _, messages = make_builder(env, cfg, disk_free=lambda path: 1e9)
    short.run()
    assert not cfg.work("text60").exists() and any("disk is short" in line for line in messages)
    roomy = env.config("best-small", out_dir=env.root / "out2", work_dir=env.root / "out2" / "work", name="roomy")
    ample, _, _ = make_builder(env, roomy, disk_free=lambda path: 10**13)
    ample.run()
    assert roomy.work("text60").exists()
    # a pruned tree does not make the next run redo the step that wrote it
    rerun, runner, _ = make_builder(env, cfg, disk_free=lambda path: 1e9)
    rerun.run()
    assert runner.calls == []


def test_receipt_check_refuses_an_unverified_or_mismatched_receipt(env):
    cfg = env.config("draft")
    builder, _, _ = make_builder(env, cfg)
    cfg.out_dir.mkdir(parents=True)
    cfg.artifact.write_bytes(b"abc")
    builder.open_work_dir()
    builder._log_path = None
    with pytest.raises(RuntimeError, match="receipt missing"):
        build.check_receipt(builder)
    write_receipt(cfg, status="failed")
    with pytest.raises(RuntimeError, match="status is 'failed'"):
        build.check_receipt(builder)
    write_receipt(cfg)
    cfg.artifact.write_bytes(b"abcd")
    with pytest.raises(RuntimeError, match="4 bytes"):
        build.check_receipt(builder)


def test_main_builds_end_to_end_with_a_fake_runner(env, capsys, monkeypatch):
    cfg = env.config("best-medium", name="m-medium", work_dir=env.out / "work-m-medium", python=sys.executable)
    plan = build.build_plan(cfg)
    runner = FakeRunner(cfg, plan)
    monkeypatch.setattr(cli, "Builder", partial(build.Builder, runner=runner, disk_free=lambda path: 10**13))
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144))
    argv = env.argv("best-medium", "--name", "m-medium", "--yes")
    assert cli.main(argv, probes=FakeProbes()) == 0
    out = capsys.readouterr().out
    assert "Done. Artifact:" in out and "Work dir removed." in out
    assert runner.calls == ["calibration-render", "calibration-tokens", "text-tree", "gptq", "gptq-check", "convert"]
    assert (env.out / "BUILD-SUMMARY.md").is_file() and not (env.out / "work-m-medium").exists()


# ---------------------------------------------------------------- child processes


def test_run_child_streams_to_the_log_and_returns_the_exit_code(tmp_path):
    log = tmp_path / "child.log"
    seen = []
    code = build.run_child([sys.executable, "-c", "print('hello'); import sys; print('oops', file=sys.stderr)"],
                           log, {}, tmp_path, seen.append)
    assert code == 0 and "hello" in log.read_text() and "oops" in log.read_text()
    assert build.run_child([sys.executable, "-c", "raise SystemExit(7)"], log, {}, tmp_path, seen.append) == 7
    assert build.tail_line(log).startswith("$ ")


def test_batch_files_run_through_cmd_on_windows(monkeypatch):
    monkeypatch.setattr(build.os, "name", "nt")
    assert build.popen_argv(["C:/x/tool.cmd", "a"]) == ["cmd", "/c", "C:/x/tool.cmd", "a"]
    assert build.popen_argv(["C:/x/tool.exe", "a"]) == ["C:/x/tool.exe", "a"]


# ---------------------------------------------------------------- calibration text


def test_calibration_export_reproduces_the_authors_file_layout(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    source = tmp_path / "c.parquet"
    content = "Don\u2019t panic.\nSecond line \u00e9\n"
    pq.write_table(pa.table({"content": [content]}), source)
    out = tmp_path / "source.txt"
    digest = build.export_author_text(source, out, expected_sha256=None)
    data = out.read_bytes()
    assert data.startswith(b"\xef\xbb\xbf") and b"\r\n" in data and data.endswith(b"\r\n")
    assert data.decode("utf-8-sig").replace("\r\n", "\n") == content.encode("utf-8").decode("cp437") + "\n"
    assert digest == hashlib.sha256(data).hexdigest()
    with pytest.raises(RuntimeError, match="expected"):
        build.export_author_text(source, tmp_path / "other.txt", expected_sha256="0" * 64)
    assert not (tmp_path / "other.txt").exists()


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_download_is_hash_pinned_and_never_silent(tmp_path, monkeypatch):
    payload = b"parquet bytes"
    monkeypatch.setattr(build.urllib.request, "urlopen", lambda request, timeout: FakeResponse(payload))
    out = tmp_path / "f.parquet"
    messages = []
    build.download_pinned("https://example.invalid/f", out, hashlib.sha256(payload).hexdigest(), messages.append)
    assert out.read_bytes() == payload and messages
    with pytest.raises(RuntimeError, match="refusing the download"):
        build.download_pinned("https://example.invalid/f", tmp_path / "bad", "0" * 64, messages.append)
    assert not (tmp_path / "bad").exists() and not (tmp_path / "bad.part").exists()

    def broken(request, timeout):
        raise OSError("network down")

    monkeypatch.setattr(build.urllib.request, "urlopen", broken)
    with pytest.raises(RuntimeError, match="--calibration-text"):
        build.download_pinned("https://example.invalid/f", tmp_path / "x", "0" * 64, messages.append)


# ---------------------------------------------------------------- launcher


def lines_profile(lines: list[str], tmp_path: Path) -> build.LauncherCommand:
    """Write generated launcher lines to a file and parse them back, as serve-check does."""
    cmd = tmp_path / "serve.cmd"
    cmd.write_text("\r\n".join(lines), encoding="utf-8", newline="")
    return build.parse_launcher(cmd)


def test_the_default_launcher_is_the_operator_roleplay_profile(tmp_path):
    lines = launcher.launcher_lines("C:/bin/infernix-serve.exe", "D:/models/a.ninfer", launcher.ServeProfile(),
                                    mtp=True, vision=False)
    plan = lines_profile(lines, tmp_path)
    assert plan.server == Path("C:/bin/infernix-serve.exe") and plan.artifact == Path("D:/models/a.ninfer")
    assert plan.effective_profile() == {
        "host": "0.0.0.0", "port": 8001, "model_id": "131k", "model_match": "any", "max_context": 131072,
        "kv_dtype": "fp8", "gemma4_qk": "fp8", "prefill_chunk": "auto", "draft_tokens": "3", "spec_min_p": "0.9",
        "logits_dtype": "bf16", "host_context_mib": 8192, "device_snapshot_slots": 0,
        "gemma4_sliding_kv": "fp8",
    }
    flags = list(plan.flags)
    assert flags[flags.index("--kv-capacity") + 1] == "auto" and flags[flags.index("--vram-headroom-mib") + 1] == "1024"
    assert flags[flags.index("--max-concurrency") + 1] == "1"
    for fork_only in ("--model-match", "--kv-headroom-mib", "--device-state-slots", "--no-prefix-reuse", "--top-k",
                      "--chat-template"):
        assert fork_only not in flags
    assert "infernix-serve" in lines[2] and "FP8 KV cache, FP8 attention QK" in lines[2]


def test_model_match_exact_emits_no_flag_and_any_emits_any_model_name():
    exact = "\n".join(launcher.launcher_lines("S", "A", launcher.ServeProfile(model_match="exact"), mtp=True,
                                             vision=False))
    assert "--any-model-name" not in exact and "--model-match" not in exact
    anyname = "\n".join(launcher.launcher_lines("S", "A", launcher.ServeProfile(), mtp=True, vision=False))
    assert "--any-model-name" in anyname
    with pytest.raises(ValueError, match="--model-match"):
        launcher.check_serve_settings(launcher.ServeProfile(model_match="none"))


def test_launcher_settings_flow_into_the_parsed_profile(tmp_path):
    profile = launcher.ServeProfile(host="127.0.0.1", port=8080, alias="160k", context=65536, kv_dtype="bf16",
                                    gemma4_qk="bf16", prefill_chunk="2048", draft_tokens="2", logits_dtype="fp32",
                                    host_context_mib=4096, vram_headroom_mib=512, top_k=64)
    plan = lines_profile(launcher.launcher_lines("S", "A", profile, mtp=True, vision=True, cuda_bin="C:\\cuda\\bin"),
                         tmp_path)
    assert plan.effective_profile() == {
        "host": "127.0.0.1", "port": 8080, "model_id": "160k", "model_match": "any", "max_context": 65536,
        "kv_dtype": "bf16", "gemma4_qk": "bf16", "prefill_chunk": "2048", "draft_tokens": "2",
        "logits_dtype": "fp32", "host_context_mib": 4096, "device_snapshot_slots": 0,
        "gemma4_sliding_kv": "bf16",
    }
    assert "--gemma4-qk" not in plan.flags and "--vision" in plan.flags
    assert plan.flags[plan.flags.index("--top-k") + 1] == "64"
    assert plan.env == {"PATH": "C:\\cuda\\bin"}
    assert launcher.default_alias(131072) == "131k" and launcher.default_alias(262144) == "262k"


def test_without_an_assistant_the_launcher_does_not_speculate():
    lines = launcher.launcher_lines("S", "A", launcher.ServeProfile(), mtp=False, vision=False)
    assert not any("--spec" in line or "--draft-tokens" in line for line in lines)


def test_serve_argv_matches_the_launcher_flags():
    profile = launcher.ServeProfile(draft_tokens="3")
    argv = launcher.serve_argv(Path("S"), Path("A"), profile, mtp=True, vision=True)
    assert argv[:2] == ["S", "A"] and argv[argv.index("--draft-tokens") + 1] == "3" and "--vision" in argv
    plain = launcher.serve_argv(Path("S"), Path("A"), profile, mtp=False, vision=False)
    assert "--spec" not in plain and "--vision" not in plain


@pytest.mark.parametrize("draft", ["1", "2", "7", "auto"])
def test_launcher_accepts_valid_drafts(draft):
    launcher.check_serve_settings(launcher.ServeProfile(draft_tokens=draft))


@pytest.mark.parametrize("draft", ["0", "8", "-1", "six", ""])
def test_launcher_rejects_invalid_drafts(draft):
    with pytest.raises(ValueError, match="--draft-tokens must be"):
        launcher.launcher_lines("S", "A", launcher.ServeProfile(draft_tokens=draft), mtp=True, vision=False)


def test_gemma4_qk_fp8_is_refused_without_fp8_kv_and_bad_values_are_named():
    with pytest.raises(ValueError, match=r"--gemma4-qk fp8 needs --kv-dtype fp8 .*bf16 KV"):
        launcher.launcher_lines("S", "A", launcher.ServeProfile(kv_dtype="bf16", gemma4_qk="fp8"), mtp=False,
                                vision=False)
    bf16 = launcher.launcher_lines("S", "A", launcher.ServeProfile(kv_dtype="bf16", gemma4_qk="bf16"), mtp=False,
                                   vision=False)
    assert "--gemma4-qk" not in "\n".join(bf16)
    with pytest.raises(ValueError, match="--gemma4-qk must be bf16 or fp8"):
        launcher.check_serve_settings(launcher.ServeProfile(gemma4_qk="int8"))


@pytest.mark.parametrize("chunk", ["128", "256", "2048", "16384", "auto"])
def test_prefill_chunk_accepts_multiples_of_128_and_auto(chunk):
    launcher.check_serve_settings(launcher.ServeProfile(prefill_chunk=chunk))


@pytest.mark.parametrize("chunk", ["", "0", "64", "100", "129", "16512", "-128", "Auto", "2048k"])
def test_prefill_chunk_refuses_everything_else(chunk):
    with pytest.raises(ValueError, match="--prefill-chunk must be 'auto' or a multiple of 128 in 128..16384"):
        launcher.check_serve_settings(launcher.ServeProfile(prefill_chunk=chunk))


@pytest.mark.parametrize(
    "bad, message",
    [
        (dict(top_k=65), "--top-k"), (dict(top_k=-1), "--top-k"), (dict(host_context_mib=0), "--host-context-mib"),
        (dict(vram_headroom_mib=-1), "--vram-headroom-mib"), (dict(logits_dtype="fp16"), "--logits-dtype"),
        (dict(kv_dtype="int8"), "--kv-dtype"), (dict(port=0), "--port"), (dict(context=0), "--context"),
    ],
)
def test_other_settings_are_refused_with_the_flag_name(bad, message):
    with pytest.raises(ValueError, match=message):
        launcher.check_serve_settings(launcher.ServeProfile(**bad))


def test_thinking_control_flags_are_optional_and_flow_into_the_launcher(tmp_path):
    default = "\n".join(launcher.launcher_lines("S", "A", launcher.ServeProfile(), mtp=True, vision=False))
    for flag in ("--default-thinking-budget", "--thinking-budget-message", "--reasoning-loop",
                 "--default-max-tokens"):
        assert flag not in default  # the operator profile is unchanged unless asked
    profile = launcher.ServeProfile(default_thinking_budget=6000, thinking_budget_message="Time to act now: <channel|>",
                                    reasoning_loop="conclude")
    plan = lines_profile(launcher.launcher_lines("S", "A", profile, mtp=True, vision=False), tmp_path)
    assert plan.flags[plan.flags.index("--default-thinking-budget") + 1] == "6000"
    # A message with spaces and CMD metacharacters is one quoted word and reads back whole.
    assert plan.flags[plan.flags.index("--thinking-budget-message") + 1] == "Time to act now: <channel|>"
    assert plan.flags[plan.flags.index("--reasoning-loop") + 1] == "conclude"
    assert plan.effective_profile()["draft_tokens"] == "3" and plan.effective_profile()["spec_min_p"] == "0.9"
    only_loop = lines_profile(
        launcher.launcher_lines("S", "A", launcher.ServeProfile(reasoning_loop="stop"), mtp=False, vision=False),
        tmp_path)
    assert only_loop.flags[only_loop.flags.index("--reasoning-loop") + 1] == "stop"
    assert "--default-thinking-budget" not in only_loop.flags


@pytest.mark.parametrize(
    "bad, message",
    [
        (dict(default_thinking_budget=0), "--default-thinking-budget"),
        (dict(default_max_tokens=0), "--default-max-tokens"),
        (dict(thinking_budget_message=""), "--thinking-budget-message"),
        (dict(thinking_budget_message='say "go"'), "--thinking-budget-message"),
        (dict(thinking_budget_message="100% done"), "--thinking-budget-message"),
        (dict(thinking_budget_message="two\nlines"), "--thinking-budget-message"),
        (dict(reasoning_loop="off"), "--reasoning-loop"),
    ],
)
def test_thinking_control_settings_are_refused_with_the_flag_name(bad, message):
    with pytest.raises(ValueError, match=message):
        launcher.check_serve_settings(launcher.ServeProfile(**bad))


def test_launcher_refuses_quotes_and_neutralizes_percent():
    with pytest.raises(ValueError, match="quotes"):
        launcher.cmd_path(Path('C:/a"b'))
    with pytest.raises(ValueError, match="quotes"):
        launcher.cmd_path(Path("C:/a\nb"))
    assert "%%PATH%%" in launcher.cmd_path(Path("C:/a%PATH%b"))
    for bad in ("bad alias", 'a"b', "%x%", "-lead"):
        with pytest.raises(ValueError, match="--alias"):
            launcher.check_serve_settings(launcher.ServeProfile(alias=bad))
    with pytest.raises(ValueError, match="--host"):
        launcher.check_serve_settings(launcher.ServeProfile(host="a b"))


def test_write_launcher_detects_components_and_never_overwrites(tmp_path):
    server = tmp_path / "s.exe"
    artifact = tmp_path / "a.ninfer"
    template = tmp_path / "my template.jinja"
    for path in (server, artifact, template):
        path.write_bytes(b"x")
    out = tmp_path / "serve.cmd"
    info = launcher.ArtifactInfo(mtp=True, vision=True, max_context=262144)
    # Vision is opt-in: the artifact carries the tower, the generated launcher still starts text-only.
    launcher.write_launcher(out, artifact, server, launcher.ServeProfile(chat_template=template), info=info)
    data = out.read_bytes()
    assert b"\r\n" in data and data.rstrip().endswith(b"%errorlevel%")
    plan = build.parse_launcher(out)
    assert "--vision" not in plan.flags and (plan.draft_tokens, plan.spec_min_p) == ("3", "0.9")
    assert Path(plan.flags[plan.flags.index("--chat-template") + 1]) == template.resolve()  # a path with a space
    vision_out = tmp_path / "serve-vision.cmd"
    launcher.write_launcher(vision_out, artifact, server, launcher.ServeProfile(), info=info, vision=True)
    vision = build.parse_launcher(vision_out)
    assert "--vision" in vision.flags and "--vision-max-soft-tokens" not in vision.flags
    budget_out = tmp_path / "serve-vision-1120.cmd"
    launcher.write_launcher(
        budget_out, artifact, server,
        launcher.ServeProfile(vision_max_soft_tokens=1120, vision_offload="on", prefill_chunk="2048"),
        info=info, vision=True)
    budget = build.parse_launcher(budget_out)
    assert budget.flags[budget.flags.index("--vision-max-soft-tokens") + 1] == "1120"
    assert budget.flags[budget.flags.index("--vision-offload") + 1] == "on"
    with pytest.raises(FileExistsError):
        launcher.write_launcher(out, artifact, server, info=info)
    with pytest.raises(ValueError, match="position limit"):
        launcher.write_launcher(tmp_path / "x.cmd", artifact, server, launcher.ServeProfile(context=300000), info=info)
    with pytest.raises(ValueError, match="--chat-template file not found"):
        launcher.write_launcher(tmp_path / "y.cmd", artifact, server,
                                launcher.ServeProfile(chat_template=tmp_path / "none.jinja"), info=info)
    off = tmp_path / "nomtp.cmd"
    launcher.write_launcher(off, artifact, server, info=info, no_mtp=True)
    assert b"--spec" not in off.read_bytes()
    with pytest.raises(ValueError, match="vision component"):
        launcher.write_launcher(tmp_path / "text-only.cmd", artifact, server,
                                launcher.ServeProfile(), info=launcher.ArtifactInfo(True, False, 262144),
                                vision=True)


def test_launcher_vision_budget_refusals():
    with pytest.raises(ValueError, match="does not fit"):
        launcher.check_serve_settings(
            launcher.ServeProfile(vision=True, vision_max_soft_tokens=1120, prefill_chunk="512"))
    with pytest.raises(ValueError, match="needs --vision"):
        launcher.check_serve_settings(launcher.ServeProfile(vision_max_soft_tokens=280))
    with pytest.raises(ValueError, match="needs --vision"):
        launcher.check_serve_settings(launcher.ServeProfile(vision_offload="on"))
    with pytest.raises(ValueError, match="one of 70, 140, 280, 560 or 1120"):
        launcher.check_serve_settings(launcher.ServeProfile(vision=True, vision_max_soft_tokens=300))
    # 280 plus boi/eoi fits a 512-token chunk; 560 does not.
    launcher.check_serve_settings(launcher.ServeProfile(vision=True, vision_max_soft_tokens=280, prefill_chunk="512"))
    with pytest.raises(ValueError, match="does not fit"):
        launcher.check_serve_settings(
            launcher.ServeProfile(vision=True, vision_max_soft_tokens=560, prefill_chunk="512"))


def test_launcher_subcommand(tmp_path, monkeypatch, capsys):
    server, artifact = tmp_path / "s.exe", tmp_path / "a.ninfer"
    server.write_bytes(b"x")
    artifact.write_bytes(b"x")
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(False, False, 262144))
    out = tmp_path / "serve.cmd"
    code = cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(out),
                     "--port", "8002", "--alias", "262k", "--context", "262144", "--host", "127.0.0.1"])
    assert code == 0 and "MTP off" in capsys.readouterr().out
    plan = build.parse_launcher(out)
    assert (plan.host, plan.port, plan.alias, plan.context) == ("127.0.0.1", 8002, "262k", 262144)
    assert "--spec" not in plan.flags
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(out)]) == 1


def test_launcher_subcommand_vision_is_opt_in(tmp_path, monkeypatch, capsys):
    server, artifact = tmp_path / "s.exe", tmp_path / "a.ninfer"
    server.write_bytes(b"x")
    artifact.write_bytes(b"x")
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, True, 262144))
    base = ["launcher", "--artifact", str(artifact), "--serve", str(server)]
    plain = tmp_path / "plain.cmd"
    assert cli.main(base + ["--out", str(plain)]) == 0
    assert "--vision" not in build.parse_launcher(plain).flags
    vision = tmp_path / "vision.cmd"
    assert cli.main(base + ["--out", str(vision), "--vision", "--vision-max-soft-tokens", "560",
                            "--vision-offload", "on", "--prefill-chunk", "1024"]) == 0
    flags = build.parse_launcher(vision).flags
    assert "--vision" in flags and flags[flags.index("--vision-max-soft-tokens") + 1] == "560"
    assert flags[flags.index("--vision-offload") + 1] == "on"
    refused = tmp_path / "refused.cmd"
    capsys.readouterr()
    assert cli.main(base + ["--out", str(refused), "--vision", "--prefill-chunk", "512",
                            "--vision-max-soft-tokens", "1120"]) == 1
    assert "does not fit" in capsys.readouterr().err and not refused.exists()


def test_launcher_subcommand_defaults_and_overrides(tmp_path, monkeypatch, capsys):
    server, artifact = tmp_path / "s.exe", tmp_path / "a.ninfer"
    server.write_bytes(b"x")
    artifact.write_bytes(b"x")
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144))
    base = ["launcher", "--artifact", str(artifact), "--serve", str(server)]
    default = tmp_path / "default.cmd"
    assert cli.main(base + ["--out", str(default)]) == 0
    profile = build.parse_launcher(default).effective_profile()
    assert (profile["host"], profile["port"], profile["gemma4_qk"], profile["prefill_chunk"]) == (
        "0.0.0.0", 8001, "fp8", "auto")
    exact = tmp_path / "exact.cmd"
    bf16 = tmp_path / "bf16.cmd"
    assert cli.main(base + ["--out", str(exact), "--model-match", "exact"]) == 0
    assert cli.main(base + ["--out", str(bf16), "--gemma4-qk", "bf16", "--prefill-chunk", "512",
                            "--draft-tokens", "3", "--top-k", "64"]) == 0
    assert build.parse_launcher(exact).model_match == "exact"
    other = build.parse_launcher(bf16)
    assert (other.gemma4_qk, other.prefill_chunk, other.draft_tokens) == ("bf16", "512", "3")
    refused = tmp_path / "refused.cmd"
    capsys.readouterr()
    assert cli.main(base + ["--out", str(refused), "--gemma4-qk", "fp8", "--kv-dtype", "bf16"]) == 1
    assert "--gemma4-qk fp8 needs --kv-dtype fp8" in capsys.readouterr().err and not refused.exists()
    assert cli.main(base + ["--out", str(refused), "--prefill-chunk", "100"]) == 1
    assert "multiple of 128" in capsys.readouterr().err and not refused.exists()
    with pytest.raises(SystemExit):
        cli.main(base + ["--out", str(refused), "--model-match", "some"])


def test_build_summary_and_launcher_follow_the_serve_settings(env):
    cfg = env.config("draft", out_dir=env.root / "o2", work_dir=env.root / "o2" / "w", name="ex")
    builder, _, _ = make_builder(env, cfg, model_match="exact", gemma4_qk="bf16", prefill_chunk="1024",
                                 host="127.0.0.1", port=8080)
    builder.run()
    summary = (env.root / "o2" / "BUILD-SUMMARY.md").read_text()
    assert "--any-model-name" not in summary and "BF16 attention QK" in summary and "--prefill-chunk 1024" in summary
    plan = build.parse_launcher(env.root / "o2" / "serve-ex.cmd")
    assert (plan.model_match, plan.gemma4_qk, plan.prefill_chunk, plan.host, plan.port) == (
        "exact", "bf16", "1024", "127.0.0.1", 8080)


def test_one_command_build_passes_the_serve_arguments_to_the_settings(env, capsys):
    args = cli.build_parser().parse_args(env.argv("draft", "--gemma4-qk", "bf16", "--prefill-chunk", "2048",
                                                  "--host-context-mib", "4096", "--top-k", "64"))
    serve = cli.resolve_config(args)[1]
    assert (serve.gemma4_qk, serve.prefill_chunk, serve.host_context_mib, serve.top_k) == ("bf16", "2048", 4096, 64)
    assert cli.resolve_config(cli.build_parser().parse_args(env.argv("draft")))[1].gemma4_qk == "fp8"
    for extra, message in ((("--gemma4-qk", "fp8", "--kv-dtype", "bf16"), "--gemma4-qk fp8 needs --kv-dtype fp8"),
                           (("--prefill-chunk", "100"), "--prefill-chunk must be")):
        assert cli.main(env.argv("draft", *extra, "--dry-run", "--yes"), probes=FakeProbes()) == 1
        assert message in capsys.readouterr().err


def test_find_server_exe_looks_in_apps_release_and_prefers_a_build_that_knows_the_format(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    exe = launcher.exe_name("infernix-serve")
    old, new = checkout / "build-old" / "apps" / "Release", checkout / "apps" / "Release"
    for folder, payload in ((old, b"q4_g256_fp16"), (new, b"q4_g32_fp16 only")):
        folder.mkdir(parents=True)
        (folder / exe).write_bytes(payload)
    os.utime(old / exe, (1, 1))
    assert launcher.find_server_exe(checkout) == new / exe
    assert launcher.find_server_exe(checkout, ("q4_g256_fp16",)) == old / exe
    assert launcher.find_server_exe(tmp_path / "nowhere") is None


def test_missing_dlls_lists_patterns_not_found(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    exe = tmp_path / "s.exe"
    exe.write_bytes(b"x")
    (tmp_path / "avcodec-63.dll").write_bytes(b"x")
    missing = launcher.missing_dlls(exe)
    assert "avcodec-*.dll" not in missing and "cublas64_*.dll" in missing


# ---------------------------------------------------------------- setup-gptq


def test_setup_gptq_dry_run_prints_the_documented_commands(tmp_path, capsys):
    code = cli.main(["setup-gptq", "--venv", str(tmp_path / "v"), "--dry-run"])
    out = capsys.readouterr().out
    assert code == 0 and not (tmp_path / "v").exists()
    assert "venv --python 3.13" in out and "https://download.pytorch.org/whl/cu130" in out
    assert "--extra-index-url https://pypi.org/simple" in out and "--index-strategy unsafe-best-match" in out
    assert str(Path("tools") / "gptq" / "requirements.txt") in out and "-r" in out


def test_setup_gptq_needs_uv_and_verifies_versions(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert cli.main(["setup-gptq", "--venv", str(tmp_path / "v")]) == 1
    assert "uv is not installed" in capsys.readouterr().err
    monkeypatch.setattr(cli.shutil, "which", lambda name: "uv")
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **kw: calls.append(command) or subprocess.CompletedProcess(command, 0))
    assert cli.main(["setup-gptq", "--venv", str(tmp_path / "v")], probes=FakeProbes()) == 0
    assert calls[0][:2] == ["uv", "venv"] and calls[1][:3] == ["uv", "pip", "install"] and "--python" in calls[1]
    assert "Ready." in capsys.readouterr().out
    wrong = FakeProbes(gptq_versions={"transformers": "99.0.0"})
    assert cli.main(["setup-gptq", "--venv", str(tmp_path / "v")], probes=wrong) == 1
    assert f"transformers 99.0.0 (pinned {PINS['transformers']})" in capsys.readouterr().err
    assert cli.main(["setup-gptq", "--venv", str(tmp_path / "v")], probes=FakeProbes(cuda=False)) == 1
    assert "CUDA" in capsys.readouterr().err


def test_requirements_pin_every_package_the_environment_check_compares():
    assert set(PINS) == set(checks.GPTQ_PINS)


# ---------------------------------------------------------------- serve-check


FAKE_SERVER_SCRIPT = '''
"""Fake infernix-serve for the serve-check tests: the OpenAI endpoints only, no GPU, no model."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--model-id", required=True)
parser.add_argument("--any-model-name", action="store_true")
parser.add_argument("--max-context", type=int)
parser.add_argument("--break-check", action="append", default=[])
args, _ = parser.parse_known_args()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            data = [] if "models" in args.break_check else [
                {"id": args.model_id, "object": "model", "max_model_len": args.max_context}]
            self._send(200, {"object": "list", "data": data})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError:
            body = {}
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
        elif "chat" in args.break_check:
            self._send(500, {"error": "broken on purpose"})
        elif "bearer" in args.break_check and self.headers.get("Authorization"):
            self._send(401, {"error": "unauthorized"})
        elif "model" not in body:
            self._send(200 if "missing" in args.break_check else 400, {"error": "model is required"})
        elif not args.any_model_name and body["model"] != args.model_id:
            self._send(404, {"error": {"message": "model '" + str(body["model"]) + "' not found",
                                       "code": "model_not_found"}})
        else:
            self._send(200, {"object": "chat.completion", "model": body["model"],
                             "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"},
                                          "finish_reason": "stop"}]})

    def log_message(self, *parts):
        pass


print("fake KV server on {}:{} model {} any {}".format(args.host, args.port, args.model_id, args.any_model_name),
      flush=True)
ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
'''


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def write_fake_launcher(tmp_path: Path, *, alias: str = "131k", match: str = "any", breaks: tuple = (),
                        host: str = "127.0.0.1", server: Path | None = None) -> Path:
    """A .cmd shaped like a generated launcher whose server is the fake script under this Python."""
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER_SCRIPT, encoding="utf-8")
    break_flags = [word for name in breaks for word in ("--break-check", name)]
    lines = [
        "@echo off",
        "rem fake launcher for the serve-check tests",
        f'"{server or sys.executable}" "{script}" ^',
        "  --host {} --port {} --model-id {}{} ^".format(host, free_port(), alias,
                                                          " --any-model-name" if match == "any" else ""),
        "  --max-context 131072 --kv-capacity auto --kv-dtype fp8 --gemma4-qk fp8 ^",
        "  --max-concurrency 1 --prefill-chunk auto --logits-dtype bf16 ^",
        "  --spec mtp --draft-tokens 1 ^",
        "  --device-snapshot-slots 0 --host-context-mib 8192 " + " ".join(break_flags),
        "exit /b %errorlevel%",
        "",
    ]
    cmd = tmp_path / "serve-m.cmd"
    cmd.write_text("\r\n".join(lines), encoding="utf-8", newline="")
    return cmd


def process_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_serve_check_help_prints_usage(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["serve-check", "--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    assert text.startswith("usage:") and "--launcher" in text and "--serve" in text and "--out" in text


def test_serve_check_passes_every_check_and_writes_a_receipt(tmp_path, capsys):
    cmd = write_fake_launcher(tmp_path)
    out = tmp_path / "receipt.json"
    assert cli.main(["serve-check", "--launcher", str(cmd), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.count("PASS") == 6 and "FAIL" not in text and f"Receipt: {out}" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == build.SERVE_CHECK_SCHEMA
    assert [item["status"] for item in data["checks"]] == ["pass"] * 6
    assert data["checks"][0]["name"] == "ready" and data["checks"][0]["http_code"] == 200
    names = {item["name"]: item for item in data["checks"]}
    assert names["chat with another model name"]["http_code"] == 200
    assert names["chat without a model field"]["http_code"] == 400
    assert names["chat with an arbitrary bearer token"]["http_code"] == 200
    assert data["launcher"].endswith("serve-m.cmd") and data["url"].startswith("http://127.0.0.1:")
    assert data["artifact"]["size"] == (tmp_path / "fake_server.py").stat().st_size
    assert data["started"].endswith("Z") and data["finished"] >= data["started"]
    engine = data["engine"]
    assert (engine["model_id"], engine["model_match"], engine["context"], engine["kv_dtype"]) == (
        "131k", "any", 131072, "fp8")
    assert engine["kv_line"].startswith("fake KV server")
    assert engine["profile"]["gemma4_qk"] == "fp8" and engine["profile"]["host_context_mib"] == 8192
    assert engine["profile"]["device_snapshot_slots"] == 0 and engine["profile"]["draft_tokens"] == "1"
    assert engine["profile"]["gemma4_sliding_kv"] == "bf16"  # omitted flag keeps the native default


def test_serve_check_probes_loopback_when_the_launcher_binds_all_interfaces(tmp_path, capsys):
    cmd = write_fake_launcher(tmp_path, host="0.0.0.0")
    out = tmp_path / "receipt.json"
    assert cli.main(["serve-check", "--launcher", str(cmd), "--out", str(out)]) == 0
    assert "FAIL" not in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["url"].startswith("http://127.0.0.1:")


def test_serve_check_exact_match_wants_404_for_another_model_name(tmp_path):
    cmd = write_fake_launcher(tmp_path, match="exact")
    out = tmp_path / "receipt.json"
    assert cli.main(["serve-check", "--launcher", str(cmd), "--out", str(out)]) == 0
    result = {item["name"]: item for item in json.loads(out.read_text(encoding="utf-8"))["checks"]}
    assert result["chat with another model name"]["http_code"] == 404
    assert result["chat with another model name"]["status"] == "pass"


def test_serve_check_failure_exits_nonzero_and_names_the_check(tmp_path, capsys):
    cmd = write_fake_launcher(tmp_path, breaks=("chat",))
    out = tmp_path / "receipt.json"
    assert cli.main(["serve-check", "--launcher", str(cmd), "--out", str(out)]) == 1
    captured = capsys.readouterr()
    assert "FAIL chat with the launcher model id" in captured.out
    assert "-> the server refuses its own --model-id" in captured.out
    assert "serve-check failed: chat with the launcher model id" in captured.err
    assert json.loads(out.read_text(encoding="utf-8"))["checks"][2]["status"] == "fail"


def test_serve_check_takes_the_server_from_serve_when_given(tmp_path):
    cmd = write_fake_launcher(tmp_path, server=tmp_path / "missing" / "infernix-serve.exe")
    out = tmp_path / "receipt.json"
    assert cli.main(["serve-check", "--launcher", str(cmd), "--serve", sys.executable, "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["server_exe"] == str(Path(sys.executable).resolve())
    assert cli.main(["serve-check", "--launcher", str(cmd), "--serve", str(tmp_path / "nope.exe")]) == 1


def test_serve_check_refuses_another_engines_launcher_and_a_missing_server(tmp_path, capsys, monkeypatch):
    other = write_fake_launcher(tmp_path, server=tmp_path / "ninfer-spo-serve.exe")
    assert cli.main(["serve-check", "--launcher", str(other)]) == 1
    assert "another engine's server" in capsys.readouterr().err
    monkeypatch.setattr(build.launcher_tools, "find_server_exe", lambda root, required=(): None)
    gone = write_fake_launcher(tmp_path, server=tmp_path / "missing" / "infernix-serve.exe")
    assert cli.main(["serve-check", "--launcher", str(gone)]) == 1
    assert "--serve" in capsys.readouterr().err


def test_serve_check_discovers_the_checkout_build_when_the_launcher_server_is_gone(tmp_path, monkeypatch):
    found = Path(sys.executable)
    monkeypatch.setattr(build.launcher_tools, "find_server_exe", lambda root, required=(): found)
    cmd = write_fake_launcher(tmp_path, server=tmp_path / "missing" / "infernix-serve.exe")
    out = tmp_path / "receipt.json"
    assert cli.main(["serve-check", "--launcher", str(cmd), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["server_exe"] == str(found)


def test_serve_check_refuses_a_missing_launcher(tmp_path, capsys):
    assert cli.main(["serve-check", "--launcher", str(tmp_path / "nope.cmd")]) == 1
    assert "launcher not found" in capsys.readouterr().err


def test_serve_check_stops_the_child_process(tmp_path):
    cmd = write_fake_launcher(tmp_path)
    out = tmp_path / "receipt.json"
    assert cli.main(["serve-check", "--launcher", str(cmd), "--out", str(out)]) == 0
    pid = json.loads(out.read_text(encoding="utf-8"))["pid"]
    deadline = time.monotonic() + 10
    while process_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not process_alive(pid), f"child {pid} still runs after serve-check"


def test_memory_profile_reuses_iq3_xxs_builder_and_does_not_change_default(env):
    argv = env.argv("iq3-xxs", "--profile", "memory-16gb")
    index = argv.index("--preset")
    del argv[index:index + 2]
    cfg, profile, _ = cli.resolve_config(cli.build_parser().parse_args(argv))
    assert cfg.preset is build.PRESETS["iq3-xxs"]
    assert profile.context == "auto" and profile.prefill_chunk == "128"
    assert profile.gemma4_key_only_kv and profile.model_id == "gemma4-16gb"
    assert profile.vram_headroom_mib == 64 and profile.mtp_fallback
    default = cli.resolve_config(cli.build_parser().parse_args(env.argv("iq3-xxs")))[1]
    assert default.context == 131072 and default.prefill_chunk == "auto"
    assert not default.gemma4_key_only_kv and default.vram_headroom_mib == 1024 and not default.mtp_fallback


@pytest.mark.parametrize("preset", ["forum-iq3-16gb", "forum-iq3-16gb-quality"])
def test_forum_16gb_presets_build_the_measured_16gb_profile_by_default(env, preset):
    """The 16 GB forum presets are measured on memory-16gb; their launchers default to it (adaptive 3/0.9, key-only, chunk 128)."""
    cfg, profile, _ = cli.resolve_config(cli.build_parser().parse_args(env.argv(preset)))
    assert cfg.preset is build.PRESETS[preset] and profile.profile == "memory-16gb"
    assert (profile.draft_tokens, profile.spec_min_p, profile.prefill_chunk) == ("3", "0.9", "128")
    assert profile.context == "auto" and profile.gemma4_key_only_kv and profile.vram_headroom_mib == 64
    explicit = cli.resolve_config(cli.build_parser().parse_args(env.argv(preset, "--profile", "memory-16gb")))[1]
    assert explicit.profile == "memory-16gb" and (explicit.draft_tokens, explicit.spec_min_p) == ("3", "0.9")
    general = cli.resolve_config(cli.build_parser().parse_args(env.argv(preset, "--profile", "default")))[1]
    assert general.context == 131072 and general.prefill_chunk == "auto" and general.draft_tokens == "3"
    assert not general.gemma4_key_only_kv


@pytest.mark.parametrize("extra, message", [
    (["--preset", "best-small"], "iq3-xxs, forum-iq3-16gb"),
    (["--prefill-chunk", "auto"], "--prefill-chunk"),
    (["--prefill-chunk", "1024"], "--prefill-chunk"),
    (["--context", "8192"], "at least 9216"),
    (["--kv-dtype", "bf16"], "--kv-dtype fp8"),
    (["--spec-min-p", "0.9"], "--spec-min-p needs --draft-tokens 3"),
    (["--spec-min-p", "0.9", "--draft-tokens", "auto"], "--spec-min-p"),
    (["--spec-min-p", "0.9", "--draft-tokens", "6"], "--spec-min-p"),
    (["--no-gemma4-key-only-kv"], "requires --gemma4-key-only-kv"),
])
def test_memory_profile_refuses_outside_qualified_settings(env, extra, message):
    args = cli.build_parser().parse_args(env.argv("iq3-xxs", "--profile", "memory-16gb", *extra))
    with pytest.raises(ValueError, match=message):
        cli.resolve_config(args)


def test_memory_profile_accepts_vision_with_the_offload_route(env):
    # The 1.15 GB BF16 tower is what used to refuse --with-vision here; the Q8 tower plus --vision-offload
    # answers the fit question at start (design 4.3), so the builder no longer refuses the flag.
    args = cli.build_parser().parse_args(env.argv("iq3-xxs", "--profile", "memory-16gb", "--with-vision",
                                                  "--vision-tower", "bf16"))
    config, _, _ = cli.resolve_config(args)
    assert config.with_vision and config.vision_tower == "bf16"


def test_memory_profile_generated_launcher_roundtrip(tmp_path, monkeypatch):
    server, artifact = tmp_path / "s.exe", tmp_path / "iq3.ninfer"
    server.write_bytes(b"x")
    artifact.write_bytes(b"x")
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144, True))
    out = tmp_path / "memory.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(out),
                     "--profile", "memory-16gb", "--no-mtp"]) == 0
    plan = build.parse_launcher(out)
    assert plan.context == "auto" and plan.prefill_chunk == "128"
    assert plan.gemma4_key_only_kv and plan.effective_profile()["gemma4_key_only_kv"]
    assert "--gemma4-key-only-kv" in plan.flags and "--spec" not in plan.flags
    assert not plan.env
    wrong = tmp_path / "wrong.cmd"
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144, False))
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(wrong),
                     "--profile", "memory-16gb"]) == 1
    assert not wrong.exists()


def test_memory_profile_launcher_plans_with_mtp_then_falls_back_without_it(tmp_path, monkeypatch):
    server, artifact = tmp_path / "s.exe", tmp_path / "iq3.ninfer"
    server.write_bytes(b"x")
    artifact.write_bytes(b"x")
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144, True))
    out = tmp_path / "memory.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(out),
                     "--profile", "memory-16gb"]) == 0
    text = out.read_text(encoding="utf-8")
    lines = text.splitlines()
    plan_at = next(i for i, line in enumerate(lines) if " --plan " in line)
    assert lines[plan_at].endswith(">nul 2>nul") and "--spec" in " ".join(lines[:plan_at + 1])
    assert "if errorlevel 3 goto :no_mtp" in lines and ":no_mtp" in lines
    after = " ".join(lines[lines.index(":no_mtp"):])
    assert "--spec" not in after and "--max-context auto" in after and "--vram-headroom-mib 64" in after
    parsed = build.parse_launcher(out)
    assert "--plan" not in parsed.flags and (parsed.draft_tokens, parsed.spec_min_p) == ("3", "0.9") and not parsed.env
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(tmp_path / "off.cmd"),
                     "--profile", "memory-16gb", "--no-mtp"]) == 0
    assert ":no_mtp" not in (tmp_path / "off.cmd").read_text(encoding="utf-8")


def _simulate_plan_branch(lines, plan_at, code):
    """Interpret the CMD lines after the plan command with Windows `if errorlevel` (signed >=) semantics."""
    i = plan_at + 1
    while True:
        line = lines[i]
        if line.startswith("if errorlevel "):
            n, action = line[len("if errorlevel "):].split(" ", 1)
            hit = code >= int(n)
        elif line.startswith("if not errorlevel "):
            n, action = line[len("if not errorlevel "):].split(" ", 1)
            hit = not code >= int(n)
        else:
            return "run"
        if hit:
            if action == "exit /b":
                return "return"
            assert action.startswith("goto :")
            return action[len("goto :"):]
        i += 1


@pytest.mark.parametrize("allow_shared", [False, True])
def test_memory_profile_only_plan_exit_3_triggers_fallback(tmp_path, monkeypatch, allow_shared):
    server, artifact = tmp_path / "s.exe", tmp_path / "iq3.ninfer"
    server.write_bytes(b"x")
    artifact.write_bytes(b"x")
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144, True))
    out = tmp_path / "m.cmd"
    extra = ["--allow-shared-memory"] if allow_shared else []
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(out),
                     "--profile", "memory-16gb", *extra]) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    assert "if errorlevel 1 goto" not in text
    plans = [i for i, line in enumerate(lines) if " --plan " in line]
    assert len(plans) == (2 if allow_shared else 1)
    targets = ["no_mtp", "shared_memory"] if allow_shared else ["no_mtp"]
    for at, target in zip(plans, targets):
        for code in (-2147483648, -1, 1, 2, 4, 5, 255, 2147483647):
            assert _simulate_plan_branch(lines, at, code) == "return", code
        assert _simulate_plan_branch(lines, at, 3) == target
        assert _simulate_plan_branch(lines, at, 0) == "run"
    assert "%errorlevel%" not in "\n".join(line for at in plans for line in lines[at + 1:at + 5])


def test_memory_profile_shared_memory_option_is_the_last_resort_stage(tmp_path, monkeypatch):
    server, artifact = tmp_path / "s.exe", tmp_path / "iq3.ninfer"
    server.write_bytes(b"x")
    artifact.write_bytes(b"x")
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144, True))
    out = tmp_path / "spill.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(out),
                     "--profile", "memory-16gb", "--allow-shared-memory"]) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    shared_at = lines.index(":shared_memory")
    before, after = " ".join(lines[:shared_at]), " ".join(lines[shared_at:])
    assert "--allow-shared-memory" not in before and "--allow-shared-memory" in after
    assert "--spec" in before.split(":no_mtp")[0] and "--spec" not in after
    assert before.count(" --plan ") == 2 and "WARNING" in after
    parsed = build.parse_launcher(out)
    assert "--allow-shared-memory" not in parsed.flags and (parsed.draft_tokens, parsed.spec_min_p) == ("3", "0.9")
    plain = tmp_path / "plain.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(plain),
                     "--profile", "memory-16gb"]) == 0
    assert "--allow-shared-memory" not in plain.read_text(encoding="utf-8")


@pytest.mark.parametrize("profile", ["default", "memory-16gb", "q5-quality", "q5-long-context"])
@pytest.mark.parametrize("selection", [None, "bf16", "fp8"])
@pytest.mark.parametrize("qk", ["bf16", "fp8"])
def test_sliding_ring_profile_selection_survives_all_stages(env, tmp_path, monkeypatch, profile, selection, qk):
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144, True))
    artifact = tmp_path / "iq3.ninfer"
    artifact.write_bytes(b"x")
    out = tmp_path / "ring.cmd"
    option = ([] if selection is None else ["--gemma4-sliding-kv", selection]) + ["--gemma4-qk", qk]
    expected = selection or ("bf16" if profile == "q5-quality" else "fp8")  # the fidelity pin, operator 2026-11-28
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(env.server), "--out", str(out),
                     "--profile", profile, *option, "--allow-shared-memory"]) == 0
    parsed = build.parse_launcher(out)
    assert parsed.gemma4_sliding_kv == expected
    assert parsed.effective_profile()["gemma4_sliding_kv"] == expected
    assert parsed.gemma4_qk == qk
    direct = launcher.ServeProfile(profile=profile, gemma4_sliding_kv=selection, gemma4_qk=qk)
    argv = launcher.serve_argv(env.server, artifact, direct, mtp=True, vision=False)
    assert argv[argv.index("--gemma4-sliding-kv") + 1] == expected
    text = out.read_text(encoding="utf-8")
    for command in text.split(f'"{env.server.resolve()}" "{artifact.resolve()}"')[1:]:
        assert f"--gemma4-sliding-kv {expected}" in command
    preset = "q5-g64" if profile.startswith("q5-") else "iq3-xxs"
    args = cli.build_parser().parse_args(env.argv(preset, "--profile", profile, *option))
    assert cli.resolve_config(args)[1].gemma4_sliding_kv == expected


@pytest.mark.parametrize("profile, expected", [
    ("default", "fp8"), ("memory-16gb", "fp8"), ("q5-long-context", "fp8"), ("q5-quality", "bf16"),
])
def test_fidelity_profile_pins_the_bf16_ring_and_other_tiers_keep_the_fp8_ring(
        env, tmp_path, monkeypatch, profile, expected):
    """Operator 2026-11-28: the q5-quality fidelity tier pins BF16 ring storage; roleplay/balanced/context
    tiers keep the adopted FP8 ring; an explicit --gemma4-sliding-kv wins over both."""
    monkeypatch.setattr(launcher, "artifact_info",
                        lambda path: launcher.ArtifactInfo(True, False, 262144, True, True))
    artifact = tmp_path / "tier.ninfer"
    artifact.write_bytes(b"x")
    out = tmp_path / "tier.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(env.server), "--out", str(out),
                     "--profile", profile]) == 0
    parsed = build.parse_launcher(out)
    assert parsed.kv_dtype == "fp8" and parsed.gemma4_sliding_kv == expected
    assert parsed.effective_profile()["gemma4_sliding_kv"] == expected
    assert f"--gemma4-sliding-kv {expected}" in out.read_text(encoding="utf-8")
    flipped = "fp8" if expected == "bf16" else "bf16"
    override = tmp_path / "override.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(env.server), "--out", str(override),
                     "--profile", profile, "--gemma4-sliding-kv", flipped]) == 0
    assert build.parse_launcher(override).gemma4_sliding_kv == flipped
    preset = "iq3-xxs" if profile == "memory-16gb" else "q5-g64"
    args = cli.build_parser().parse_args(env.argv(preset, "--profile", profile))
    assert cli.resolve_config(args)[1].gemma4_sliding_kv == expected


def test_q5_quality_launcher_documents_the_bf16_ring_pin(tmp_path):
    lines = launcher.launcher_lines("S", "A", launcher.ServeProfile(profile="q5-quality"), mtp=True, vision=False)
    text = "\n".join(lines)
    assert "--gemma4-sliding-kv bf16" in text
    assert "BF16 sliding K/V ring" in text and "--gemma4-sliding-kv fp8 restores" in text
    assert "rem FP8 sliding K/V ring" not in text


@pytest.mark.parametrize("profile", ["default", "q5-quality", "q5-long-context"])
@pytest.mark.parametrize("selection", [None, "bf16"])
def test_bf16_global_kv_defaults_to_bf16_ring_across_consumers(env, tmp_path, monkeypatch, profile, selection):
    options = ["--profile", profile, "--kv-dtype", "bf16", "--gemma4-qk", "bf16"]
    options += [] if selection is None else ["--gemma4-sliding-kv", selection]
    preset = "q5-g64" if profile.startswith("q5-") else "draft"
    settings = cli.resolve_config(cli.build_parser().parse_args(env.argv(preset, *options)))[1]
    direct = build.ServeSettings(profile=profile, kv_dtype="bf16", gemma4_qk="bf16",
                                 gemma4_sliding_kv=selection, server_exe=env.server)
    assert settings == direct and settings.gemma4_sliding_kv == "bf16"
    artifact = tmp_path / "model.ninfer"
    artifact.write_bytes(b"x")
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144, q5=True))
    out = tmp_path / "bf16.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(env.server),
                     "--out", str(out), *options]) == 0
    parsed = build.parse_launcher(out)
    assert parsed.gemma4_sliding_kv == "bf16" and parsed.kv_dtype == "bf16" and parsed.gemma4_qk == "bf16"
    assert parsed.effective_profile()["gemma4_sliding_kv"] == "bf16"
    assert list(parsed.flags) == launcher.serve_argv(env.server, artifact, direct, mtp=True, vision=False)[2:]


def test_native_omitted_ring_and_explicit_storage_have_unambiguous_profile_identities(tmp_path):
    out = tmp_path / "native.cmd"
    out.write_text('"S" "A" --kv-dtype fp8 --gemma4-qk bf16\n', encoding="utf-8")
    native = build.parse_launcher(out)
    assert native.gemma4_sliding_kv == "bf16"
    profiles = {}
    for ring in ("bf16", "fp8"):
        plan = lines_profile(launcher.launcher_lines(
            "S", "A", launcher.ServeProfile(gemma4_sliding_kv=ring, gemma4_qk="bf16"),
            mtp=False, vision=False), tmp_path)
        profiles[ring] = plan.effective_profile()
        assert profiles[ring]["gemma4_sliding_kv"] == ring
    assert build.fingerprint_of(profiles["bf16"]) != build.fingerprint_of(profiles["fp8"])
    assert {k: v for k, v in profiles["bf16"].items() if k != "gemma4_sliding_kv"} == {
        k: v for k, v in profiles["fp8"].items() if k != "gemma4_sliding_kv"}


@pytest.mark.parametrize("profile,preset", [
    ("default", "draft"), ("memory-16gb", "iq3-xxs"),
    ("q5-quality", "q5-g64"), ("q5-long-context", "q5-g64"),
])
def test_resumed_builder_rewrites_ring_profile_without_reconverting_artifact(env, profile, preset):
    cfg = env.config(preset)
    initial, _, _ = make_builder(env, cfg, profile=profile, gemma4_sliding_kv="bf16", gemma4_qk="bf16")
    initial.run()
    artifact_bytes = cfg.artifact.read_bytes()
    omitted = "bf16" if profile == "q5-quality" else "fp8"  # the fidelity pin, operator 2026-11-28
    for selection, expected in ((None, omitted), ("bf16", "bf16")):
        resumed, runner, _ = make_builder(env, cfg, profile=profile, gemma4_sliding_kv=selection, gemma4_qk="bf16")
        assert resumed.fingerprint == initial.fingerprint  # launch policy does not change artifact identity
        resumed.run()
        assert not runner.calls and cfg.artifact.read_bytes() == artifact_bytes
        parsed = build.parse_launcher(cfg.out_dir / f"serve-{cfg.name}.cmd")
        assert parsed.gemma4_sliding_kv == expected and parsed.gemma4_qk == "bf16"
        receipt = json.loads((cfg.out_dir / f"{cfg.name}.gemma4-build.json").read_text())
        assert receipt["serve"]["sliding_kv"] == expected
        assert f"--gemma4-sliding-kv {expected}" in receipt["serve_command"]
        assert f"{expected.upper()} sliding K/V storage" in (cfg.out_dir / "BUILD-SUMMARY.md").read_text()


@pytest.mark.parametrize("profile", ["default", "q5-quality", "q5-long-context"])
def test_fp8_sliding_ring_launcher_refuses_bf16_globals(env, capsys, profile):
    preset = "q5-g64" if profile.startswith("q5-") else "draft"
    assert cli.main(env.argv(preset, "--profile", profile, "--dry-run", "--gemma4-qk", "bf16",
                             "--kv-dtype", "bf16", "--gemma4-sliding-kv", "fp8"), probes=FakeProbes()) == 1
    assert "--gemma4-sliding-kv fp8 needs --kv-dtype fp8" in capsys.readouterr().err
    with pytest.raises(ValueError, match="--gemma4-sliding-kv must be"):
        launcher.check_serve_settings(launcher.ServeProfile(gemma4_sliding_kv="int8"))


@pytest.mark.parametrize("profile", ["default", "memory-16gb"])
@pytest.mark.parametrize("selection", [None, "a16", "fp8", "int8-g32", "int8-g64"])
def test_q5_prefill_selection_is_opt_in_and_in_every_serve_command(env, tmp_path, monkeypatch, profile, selection):
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144, True))
    artifact = tmp_path / "iq3.ninfer"
    artifact.write_bytes(b"x")
    out = tmp_path / "q5.cmd"
    option = [] if selection is None else ["--gemma4-q5-prefill", selection]
    expected = selection or "a16"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(env.server), "--out", str(out),
                     "--profile", profile, *option, "--allow-shared-memory"]) == 0
    parsed = build.parse_launcher(out)
    assert parsed.gemma4_q5_prefill == expected
    assert parsed.effective_profile().get("gemma4_q5_prefill", "a16") == expected
    assert ("gemma4_q5_prefill" in parsed.effective_profile()) == (expected != "a16")
    text = out.read_text(encoding="utf-8")
    commands = text.split(f'"{env.server.resolve()}" "{artifact.resolve()}"')[1:]
    assert commands
    for command in commands:
        assert ("--gemma4-q5-prefill " + expected in command) == (expected != "a16")
        assert (" --gemma4-q5-prefill" in command) == (expected != "a16")
    args = cli.build_parser().parse_args(env.argv("iq3-xxs", "--profile", profile, *option))
    assert cli.resolve_config(args)[1].gemma4_q5_prefill == expected


def test_q5_prefill_refuses_unknown_values(env):
    with pytest.raises(ValueError, match="--gemma4-q5-prefill must be a16, fp8, int8-g32 or int8-g64"):
        launcher.check_serve_settings(launcher.ServeProfile(gemma4_q5_prefill="int8"))
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(env.argv("iq3-xxs", "--gemma4-q5-prefill", "int8"))

def test_q5_preset_builds_own_hessians_and_one_a16_artifact(env):
    cfg = env.config("q5-g64", score=True)
    steps = plan_by_id(cfg)
    quant = steps["gptq"].argv
    assert quant[quant.index("--tree") + 1] == w(cfg, "text60")
    assert quant[quant.index("--bits") + 1] == "5"
    assert quant[quant.index("--group-size") + 1] == "64"
    assert quant[quant.index("--observer") + 1] == "imatrix_mse"
    assert steps["gptq-check"].argv[-2:] == ["--bits", "5"]
    convert = steps["convert"].argv
    assert convert[convert.index("--weights") + 1] == "q5_g64_a16"
    assert convert[convert.index("--mtp-assistant") + 1] == str(cfg.assistant)
    assert "--native-groups" not in convert
    assert steps["score-run"].env == {}
    assert "Q5 A16" in steps["score-run"].title


@pytest.mark.parametrize("profile", ["q5-quality", "q5-long-context"])
def test_q5_profiles_recommend_int8_and_preserve_explicit_ring_choices(env, profile):
    args = cli.build_parser().parse_args(env.argv("q5-g64", "--profile", profile))
    cfg, serve, _ = cli.resolve_config(args)
    assert cfg.preset.bits == 5
    assert serve.gemma4_sliding_kv == ("bf16" if profile == "q5-quality" else "fp8")
    assert serve.gemma4_q5_prefill == "int8-g64" and not serve.gemma4_key_only_kv
    assert serve.context == "auto" and serve.prefill_chunk == "2048"
    assert (serve.draft_tokens, serve.spec_min_p) == ("3", "0.9") and not serve.mtp_fallback
    args = cli.build_parser().parse_args(env.argv(
        "q5-g64", "--profile", profile, "--gemma4-sliding-kv", "bf16",
        "--gemma4-q5-prefill", "a16", "--alias", "own", "--top-k", "64"))
    _, serve, _ = cli.resolve_config(args)
    assert serve.gemma4_sliding_kv == "bf16" and serve.gemma4_q5_prefill == "a16"
    assert serve.alias == "own" and serve.top_k == 64 and not serve.gemma4_key_only_kv


@pytest.mark.parametrize("profile", [None, "default", "q5-quality", "q5-long-context"])
@pytest.mark.parametrize("compute", [None, "a16", "fp8", "int8-g32", "int8-g64"])
def test_q5_defaults_and_overrides_agree_for_build_api_and_launcher(env, tmp_path, monkeypatch, profile, compute):
    options = ([] if profile is None else ["--profile", profile])
    options += [] if compute is None else ["--gemma4-q5-prefill", compute]
    _, settings, _ = cli.resolve_config(cli.build_parser().parse_args(env.argv("q5-g64", *options)))
    selected = profile or "q5-quality"
    direct = build.ServeSettings(profile=selected, gemma4_q5_prefill=compute, server_exe=env.server)
    assert settings == direct
    expected = compute or ("a16" if selected == "default" else "int8-g64")
    assert settings.gemma4_q5_prefill == expected
    assert settings.top_k == (None if selected == "default" else 64)
    assert settings.context == (131072 if selected == "default" else "auto")
    assert settings.prefill_chunk == ("auto" if selected == "default" else "2048")
    assert settings.vram_headroom_mib == 1024 and not settings.gemma4_key_only_kv
    artifact = tmp_path / "arbitrary-name.ninfer"
    artifact.write_bytes(b"x")
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144, q5=True))
    out = tmp_path / "serve-q5.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(env.server),
                     "--out", str(out), *options]) == 0
    plan = build.parse_launcher(out)
    assert plan.gemma4_q5_prefill == expected and plan.context == settings.context
    assert plan.gemma4_sliding_kv == settings.gemma4_sliding_kv
    assert list(plan.flags) == launcher.serve_argv(
        env.server, artifact, direct, mtp=True, vision=False)[2:]
    api_out = tmp_path / "api.cmd"
    launcher.write_launcher(api_out, artifact, env.server)
    assert build.parse_launcher(api_out).gemma4_q5_prefill == "int8-g64"
    assert build.parse_launcher(api_out).gemma4_sliding_kv == "bf16"  # q5-quality fidelity pin


@pytest.mark.parametrize("profile", ["q5-quality", "q5-long-context"])
def test_q5_profile_explicit_fidelity_and_memory_choices_survive_generation(env, tmp_path, profile):
    args = cli.build_parser().parse_args(env.argv(
        "q5-g64", "--profile", profile, "--gemma4-qk", "bf16", "--gemma4-sliding-kv", "bf16",
        "--gemma4-q5-prefill", "a16", "--context", "16384", "--prefill-chunk", "1536",
        "--vram-headroom-mib", "512", "--top-k", "20", "--gemma4-key-only-kv",
        "--allow-shared-memory", "--alias", "coding"))
    _, settings, _ = cli.resolve_config(args)
    direct = build.ServeSettings(
        profile=profile, server_exe=env.server, gemma4_qk="bf16", gemma4_sliding_kv="bf16",
        gemma4_q5_prefill="a16", context=16384, prefill_chunk="1536", vram_headroom_mib=512,
        top_k=20, gemma4_key_only_kv=True, allow_shared_memory=True, alias="coding")
    assert settings == direct
    plan = lines_profile(launcher.launcher_lines("S", "A", settings, mtp=False, vision=False), tmp_path)
    assert plan.gemma4_qk == "bf16" and plan.gemma4_sliding_kv == "bf16"
    assert plan.gemma4_q5_prefill == "a16" and plan.context == 16384 and plan.alias == "coding"
    assert plan.prefill_chunk == "1536" and "--spec" not in plan.flags
    assert "--gemma4-key-only-kv" in plan.flags and "--allow-shared-memory" in plan.flags
    assert plan.flags[plan.flags.index("--top-k") + 1] == "20"
    assert plan.flags[plan.flags.index("--vram-headroom-mib") + 1] == "512"


@pytest.mark.parametrize("preset", ["best-small", "best-medium", "draft", "iq3-xs", "iq3-xxs"])
def test_non_q5_presets_keep_the_general_profile(env, preset):
    settings = cli.resolve_config(cli.build_parser().parse_args(env.argv(preset)))[1]
    assert settings == build.ServeSettings(server_exe=env.server)
    assert settings.gemma4_q5_prefill == "a16" and settings.gemma4_sliding_kv == "fp8"


@pytest.mark.parametrize("parameter, q5", [
    ("text/layers/0/mlp/down", True),
    ("mtp/layers/0/mlp/down", False),
    ("text/output_head", False),
])
@pytest.mark.parametrize("split", [False, True])
def test_launcher_detects_native_q5_trunk_from_directory_not_names_or_receipts(tmp_path, parameter, q5, split):
    from tools.artifact.schema import TensorSpec, plan_objects
    from tools.artifact.writer import ArtifactWriter

    artifact = tmp_path / "looks-like-iq3.ninfer"
    spec = TensorSpec("unrelated-object-name", (1, 128), "q5_g64_fp16", "row_split_k128_v1")
    binding = {"parts": [{"object": spec.id, "range": [0, 64]}, {"object": spec.id, "range": [64, 128]}]} if split else {
        "object": spec.id}
    components = {"text": {"config": {"architectures": ["Gemma4ForCausalLM"], "max_position_embeddings": 262144}}}
    if parameter.startswith("mtp/"):
        components["mtp"] = {"config": {}}
    with ArtifactWriter(artifact, [spec], components=components, bindings={parameter: binding}, uses=[]) as writer:
        writer.write_object(spec.id, bytes(plan_objects([spec])[0].bytes))
    info = launcher.artifact_info(artifact)
    assert info.q5 == q5
    server = tmp_path / "infernix-serve.exe"
    server.write_bytes(b"x")
    out = tmp_path / "detected.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(out)]) == 0
    plan = build.parse_launcher(out)
    assert plan.gemma4_q5_prefill == ("int8-g64" if q5 else "a16")
    assert plan.context == ("auto" if q5 else 131072)
    assert plan.gemma4_sliding_kv == ("bf16" if q5 else "fp8")  # plain Q5 keeps the fidelity pin; no Q4 cells here
    assert not info.mixed_q4q5


def test_launcher_on_a_mixed_q4_q5_artifact_detects_native_q5_and_keeps_the_explicit_general_profile(tmp_path):
    from tools.artifact.schema import TensorSpec, plan_objects
    from tools.artifact.writer import ArtifactWriter

    specs = [TensorSpec("q4-cell", (1, 128), "q4_g32_fp16", "row_split_k128_v1"),
             TensorSpec("q5-cell", (1, 128), "q5_g64_fp16", "row_split_k128_v1")]
    bindings = {"text/layers/0/self_attn/qkv": {"object": "q4-cell"}, "text/layers/0/mlp/down": {"object": "q5-cell"}}
    components = {"text": {"config": {"architectures": ["Gemma4ForCausalLM"], "max_position_embeddings": 262144}},
                  "mtp": {"config": {}}}
    artifact = tmp_path / "mixed.ninfer"
    with ArtifactWriter(artifact, specs, components=components, bindings=bindings, uses=[]) as writer:
        for obj in plan_objects(specs):
            writer.write_object(obj.id, bytes(obj.bytes))
    info = launcher.artifact_info(artifact)
    assert info.q5 and info.q4 and info.mixed_q4q5
    server = tmp_path / "infernix-serve.exe"
    server.write_bytes(b"x")

    def generated(*flags):
        out = tmp_path / f"mixed-{'_'.join(flags).replace('-', '') or 'detected'}.cmd"
        assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(out), *flags]) == 0
        return build.parse_launcher(out)

    detected = generated()
    assert detected.gemma4_q5_prefill == "int8-g64" and detected.context == "auto" and detected.prefill_chunk == "2048"
    assert detected.gemma4_sliding_kv == "fp8" and detected.kv_dtype == "fp8"  # mixed-A keeps its 64k class-B ring
    assert "--gemma4-sliding-kv fp8" in (tmp_path / "mixed-detected.cmd").read_text(encoding="utf-8")
    assert generated("--gemma4-sliding-kv", "bf16").gemma4_sliding_kv == "bf16"
    bf16_globals = generated("--kv-dtype", "bf16", "--gemma4-qk", "bf16")
    assert bf16_globals.gemma4_sliding_kv == "bf16" and bf16_globals.kv_dtype == "bf16"
    assert generated("--profile", "q5-quality").gemma4_sliding_kv == "bf16"  # an explicit fidelity profile pins BF16
    general = generated("--profile", "default")
    assert general.gemma4_q5_prefill == "a16" and general.context == 131072
    chosen = generated("--profile", "default", "--gemma4-q5-prefill", "int8-g64", "--context", "auto")
    assert chosen.gemma4_q5_prefill == "int8-g64" and chosen.context == "auto"


@pytest.mark.parametrize("q5, q4, profile, kv, expected", [
    (True, True, None, "fp8", "fp8"),    # mixed-A with FP8 globals: the FP8 ring keeps its 64,256-token class-B capacity
    (True, True, None, "bf16", "bf16"),  # BF16 globals cannot carry an FP8 ring
    (True, False, None, "fp8", "bf16"),  # plain Q5 g64 keeps the q5-quality fidelity pin
    (True, False, None, "bf16", "bf16"),
    (True, True, "q5-quality", "fp8", "bf16"),  # an explicit fidelity profile is never rewritten
    (True, False, "q5-long-context", "fp8", "fp8"),
    (False, True, None, "fp8", "fp8"),   # Q4-only roleplay tiers unchanged
    (False, False, None, "fp8", "fp8"),
    (False, False, "default", "fp8", "fp8"),
])
def test_artifact_profile_ring_pin_applies_to_plain_q5_only(q5, q4, profile, kv, expected):
    info = launcher.ArtifactInfo(True, False, 262144, q5=q5, q4=q4)
    resolved = launcher.artifact_profile(info, profile=profile, kv_dtype=kv, gemma4_qk=kv)
    assert resolved.gemma4_sliding_kv == expected
    assert resolved.profile == (profile or ("q5-quality" if q5 else "default"))
    for ring in ("bf16", "fp8"):  # an explicit ring always wins, wherever the artifact would have pinned another
        if ring == "fp8" and kv != "fp8":
            continue
        assert launcher.artifact_profile(
            info, profile=profile, kv_dtype=kv, gemma4_qk=kv, gemma4_sliding_kv=ring).gemma4_sliding_kv == ring


@pytest.mark.parametrize("q4, expected", [(True, "fp8"), (False, "bf16")])
def test_write_launcher_without_a_profile_encodes_the_artifact_ring_in_the_command(tmp_path, q4, expected):
    artifact, server, out = tmp_path / "m.ninfer", tmp_path / "s.exe", tmp_path / "m.cmd"
    artifact.write_bytes(b"x")
    server.write_bytes(b"x")
    info = launcher.ArtifactInfo(True, False, 262144, q5=True, q4=q4)
    launcher.write_launcher(out, artifact, server, info=info)
    parsed = build.parse_launcher(out)
    assert parsed.gemma4_sliding_kv == expected and parsed.effective_profile()["gemma4_sliding_kv"] == expected
    assert parsed.kv_dtype == "fp8" and parsed.gemma4_q5_prefill == "int8-g64"


def test_mixed_a_build_serve_settings_resolve_an_fp8_ring_and_plain_q5_a_bf16_ring(env):
    def ring(preset, *options):
        return cli.resolve_config(cli.build_parser().parse_args(env.argv(preset, *options)))[1].gemma4_sliding_kv

    assert ring("q4q5-mixed-a") == "fp8" and ring("q4q5-mixed-a", "--gemma4-qk", "bf16") == "fp8"
    assert ring("q4q5-mixed-a", "--gemma4-sliding-kv", "bf16") == "bf16"
    assert ring("q4q5-mixed-a", "--kv-dtype", "bf16", "--gemma4-qk", "bf16") == "bf16"
    assert ring("q5-g64") == "bf16" and ring("q5-g64", "--gemma4-sliding-kv", "fp8") == "fp8"
    assert ring("best-medium") == "fp8" and ring("q5-g64", "--profile", "q5-long-context") == "fp8"


MIXED_RECIPE = ("--q5-gptq-source", "gptq-q5", "--q5-unit", "o", "--q5-unit", "down")


def mixed_convert(cfg: build.BuildConfig, *, mtp: bool = True) -> list[str]:
    q5 = [w(cfg, part) if part == "gptq-q5" else part for part in MIXED_RECIPE]
    return convert_expected(cfg, "--gptq-source", w(cfg, "gptq"), *q5, mtp=mtp)


def test_mixed_preset_is_best_medium_plus_q5_o_and_down_and_carries_its_evidence():
    mixed, medium = build.PRESETS["q4q5-mixed-a"], build.PRESETS["best-medium"]
    assert mixed.evidence and not medium.evidence
    assert (mixed.method, mixed.bits, mixed.group_size, mixed.native_groups) == ("gptq", 4, 32, False)
    assert mixed.q5_units == ("o", "down") and mixed.formats == ("q4_g32_fp16", "q5_g64_fp16")
    assert medium.formats == ("q4_g32_fp16",)
    # Q5 over Q4 costs 0.75 bit/weight: o 289,017,856 B + down 650,285,056 B over the 60 layers.
    assert abs(mixed.file_gb - (medium.file_gb + (289_017_856 + 650_285_056) / 1e9)) < 0.02
    assert medium.file_gb < mixed.file_gb < build.PRESETS["q5-g64"].file_gb
    assert medium.kl > mixed.kl > build.PRESETS["q5-g64"].kl


def test_mixed_preset_runs_two_gptq_passes_on_one_tree_and_converts_with_q5_units(env):
    cfg = env.config("q4q5-mixed-a", score=True)
    steps = plan_by_id(cfg)
    assert list(steps)[:9] == ["calibration-render", "calibration-tokens", "text-tree", "gptq", "gptq-check",
                               "gptq-q5", "gptq-q5-check", "convert", "receipt-check"]
    gptq_dir = build.REPO_ROOT / "tools" / "gptq"
    gpy = str(env.gptq_python)
    assert steps["gptq"].argv == [
        gpy, str(gptq_dir / "run_gptq.py"), "--tree", w(cfg, "text60"), "--calib", w(cfg, "calib.pt"),
        "--out", w(cfg, "gptq"), "--recipe", "gemma4_31b", "--observer", "imatrix_mse", "--group-size", "32",
        "--max-cpu-gb", "32", "--offload-dir", w(cfg, "offload"), "--peak-log", w(cfg, "gptq.peak.jsonl")]
    assert steps["gptq-q5"].argv == [
        gpy, str(gptq_dir / "run_gptq.py"), "--tree", w(cfg, "text60"), "--calib", w(cfg, "calib.pt"),
        "--out", w(cfg, "gptq-q5"), "--recipe", "gemma4_31b", "--observer", "imatrix_mse", "--group-size", "64",
        "--max-cpu-gb", "32", "--offload-dir", w(cfg, "offloadq5"), "--peak-log", w(cfg, "gptq.q5.peak.jsonl"),
        "--bits", "5"]
    assert steps["gptq-check"].argv == [
        gpy, str(gptq_dir / "check_checkpoint.py"), "--gptq", w(cfg, "gptq"), "--tree", w(cfg, "text60")]
    assert steps["gptq-q5-check"].argv == [
        gpy, str(gptq_dir / "check_checkpoint.py"), "--gptq", w(cfg, "gptq-q5"), "--tree", w(cfg, "text60"),
        "--bits", "5"]
    # The shared tree is only ever freed after the second pass has read it.
    assert steps["gptq-check"].prune_if_short == () and steps["gptq-q5-check"].prune_if_short == (cfg.work("text60"),)
    assert steps["gptq"].prune_always == (cfg.work("offload"),)
    assert steps["gptq-q5"].prune_always == (cfg.work("offloadq5"),)
    assert steps["convert"].argv == mixed_convert(cfg)
    assert "--native-groups" not in steps["convert"].argv and "q5_g64_a16" not in steps["convert"].argv
    assert steps["score-candidate"].argv[-2:] == ["--out", w(cfg, "score", "candidate.ninfer")]
    twin = steps["score-candidate"].argv
    assert twin[twin.index("--q5-gptq-source") + 1] == w(cfg, "gptq-q5")
    assert [twin[i + 1] for i, item in enumerate(twin) if item == "--q5-unit"] == ["o", "down"]
    assert steps["score-run"].env == {build.EXACT_ROUTE_ENV: "1"} and "Q5 cells A16" in steps["score-run"].title


def test_other_gptq_presets_plan_no_second_pass(env):
    for preset in ("best-small", "best-medium", "q5-g64"):
        steps = plan_by_id(env.config(preset))
        assert "gptq-q5" not in steps and "--q5-unit" not in steps["convert"].argv
        assert steps["gptq-check"].prune_if_short == (env.out / "work" / "text60",)


def test_mixed_preset_keeps_general_compute_with_auto_context_and_refuses_other_profiles(env):
    args = cli.build_parser().parse_args(env.argv("q4q5-mixed-a"))
    cfg, serve, _ = cli.resolve_config(args)
    assert cfg.preset.id == "q4q5-mixed-a" and serve == build.ServeSettings(server_exe=env.server, context="auto")
    assert serve.gemma4_q5_prefill == "a16" and serve.context == "auto"
    args = cli.build_parser().parse_args(env.argv("q4q5-mixed-a", "--gemma4-q5-prefill", "int8-g64"))
    assert cli.resolve_config(args)[1].gemma4_q5_prefill == "int8-g64"
    for profile, message in (("q5-quality", "builds --preset q5-g64 only"),
                             ("q5-long-context", "builds --preset q5-g64 only"),
                             ("memory-16gb", "builds --preset iq3-xxs, forum-iq3-16gb")):
        args = cli.build_parser().parse_args(env.argv("q4q5-mixed-a", "--profile", profile))
        with pytest.raises(ValueError, match=message):
            cli.resolve_config(args)


def test_mixed_preset_needs_a_server_that_knows_both_tensor_formats(env):
    class Probes(FakeProbes):
        def scan_binary(self, path, needles):
            return {needle: needle == "q4_g32_fp16" for needle in needles}

    item = finding(preflight(env, env.config("q4q5-mixed-a"), Probes()), launcher.SERVER_NAME)
    assert item.level == "fail" and "q5_g64_fp16" in item.detail and "q4_g32_fp16" not in item.detail
    assert finding(preflight(env, env.config("best-medium"), Probes()), launcher.SERVER_NAME).level == "ok"
    ok = finding(preflight(env, env.config("q4q5-mixed-a")), launcher.SERVER_NAME)
    assert ok.level == "ok" and "q4_g32_fp16, q5_g64_fp16" in ok.detail


def test_mixed_preset_is_a_supported_non_default_option_in_every_user_facing_text(env):
    table = cli.preset_table().splitlines()
    row = next(line for line in table if line.lstrip().startswith("q4q5-mixed-a"))
    assert "supported option" in row and "not the default" in row and "0.74x" in row and "19.34 GB" in row
    assert not any("supported option" in line for line in table if "q4q5-mixed-a" not in line)
    assert "q4q5-mixed-a is a supported option" in cli.EPILOG and "36 of 36" in cli.EPILOG
    cfg = env.config("q4q5-mixed-a")
    plan = "\n".join(build.describe_plan(cfg, build.build_plan(cfg)))
    assert "supported option" in plan and "gptq-q5" in plan
    plain = env.config("best-medium")
    assert "supported option" not in "\n".join(build.describe_plan(plain, build.build_plan(plain)))
    assert not any("xperimental" in text for text in (*table, cli.EPILOG, plan, build.PRESETS["q4q5-mixed-a"].summary,
                                                      build.PRESETS["q4q5-mixed-a"].meaning))


def test_mixed_build_runs_both_passes_and_the_summary_states_the_evidence_and_limits(env):
    cfg = env.config("q4q5-mixed-a")
    builder, runner, _ = make_builder(env, cfg)
    builder.run()
    assert runner.calls == ["calibration-render", "calibration-tokens", "text-tree", "gptq", "gptq-check", "gptq-q5",
                            "gptq-q5-check", "convert"]
    assert not cfg.work("offload").exists() and not cfg.work("offloadq5").exists()
    summary = (env.out / "BUILD-SUMMARY.md").read_text()
    assert "Supported option, not the default" in summary and "0.740" in summary and "36 of 36" in summary
    assert "long-context and incremental-decode KL are not measured" in summary and "xperimental" not in summary
    assert "GPTQ5 g64 Q5 (A16Only" in summary and "o, down" in summary and "mean KL 0.0458" in summary
    assert "default route with int8-g64 Q5 prefill" in summary


@pytest.mark.parametrize("profile", [None, "default"])
@pytest.mark.parametrize("context", [None, "auto", "65536", "131072"])
@pytest.mark.parametrize("compute", [None, "int8-g64"])
def test_mixed_build_launcher_and_receipt_preserve_context_precedence(env, monkeypatch, profile, context, compute):
    options = [] if profile is None else ["--profile", profile]
    options += [] if context is None else ["--context", context]
    options += [] if compute is None else ["--gemma4-q5-prefill", compute]
    argv = env.argv("q4q5-mixed-a", "--yes", *options)
    cfg, settings, server = cli.resolve_config(cli.build_parser().parse_args(argv))
    expected_context = (int(context) if context != "auto" else "auto") if context is not None else (
        131072 if profile == "default" else "auto")
    expected = build.ServeSettings(server_exe=env.server, context=expected_context, gemma4_q5_prefill=compute)
    assert settings == expected
    steps = build.build_plan(cfg)
    runner = FakeRunner(cfg, steps)
    monkeypatch.setattr(cli, "Builder", partial(build.Builder, runner=runner, disk_free=lambda path: 10**13))
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, False, 262144, q5=True))

    assert cli.main(argv, probes=FakeProbes()) == 0
    assert runner.calls == ["calibration-render", "calibration-tokens", "text-tree", "gptq", "gptq-check", "gptq-q5",
                            "gptq-q5-check", "convert"]
    plan = build.parse_launcher(cfg.out_dir / f"serve-{cfg.name}.cmd")
    assert plan.context == expected_context and plan.gemma4_q5_prefill == (compute or "a16")
    assert plan.prefill_chunk == "auto" and plan.draft_tokens == "3" and plan.spec_min_p == "0.9"
    assert plan.gemma4_sliding_kv == "fp8"
    assert not plan.gemma4_key_only_kv and "--top-k" not in plan.flags and "--allow-shared-memory" not in plan.flags
    expected_argv = launcher.serve_argv(server, cfg.artifact, expected, mtp=True, vision=False)
    assert list(plan.flags) == expected_argv[2:]
    receipt = json.loads((cfg.out_dir / f"{cfg.name}.gemma4-build.json").read_text())
    assert receipt["serve_command"] == build.format_command(expected_argv)



# ---------------------------------------------------------------- C-M2 (q4q5-cm2) opt-in preset and profiles

CM2_UNITS = ("o", "down", "qkv@20-39", "gate_up@20-39")
CM2_RECIPE = ("--q5-gptq-source", "gptq-q5", "--q5-unit", "o", "--q5-unit", "down", "--q5-unit", "qkv@20-39",
              "--q5-unit", "gate_up@20-39")


def test_cm2_preset_plans_the_retained_artifact_bytes_and_states_its_limits():
    cm2, medium, mixed = build.PRESETS["q4q5-cm2"], build.PRESETS["best-medium"], build.PRESETS["q4q5-mixed-a"]
    assert cm2.q5_units == CM2_UNITS and cm2.formats == ("q4_g32_fp16", "q5_g64_fp16")
    # The retained r4s3-C-M2 artifact is 19,946,556,420 B; the plan differs by the same 4,096 B alignment as mixed-A.
    assert build.preset_file_bytes(cm2) - 19_946_556_420 == 4_096
    assert build.preset_file_bytes(mixed) - 19_344_788_484 == 4_096
    assert medium.file_gb < mixed.file_gb < cm2.file_gb < build.PRESETS["q5-g64"].file_gb and cm2.file_gb == 19.95
    # qkv has no global attn_v tensor: 20 layers of q/k/v minus the global layers' v.
    assert build._q5_unit_params("qkv@20-39") == sum(
        shape[0] * shape[1] for layer in range(20, 40) for role in ("attn_q", "attn_k", "attn_v")
        if (shape := build.TEXT_GEOMETRY.shape(layer, role)))
    with pytest.raises(ValueError, match="qkv, o, gate_up or down"):
        build._q5_unit_params("nope")
    assert cm2.kl is None and "opt-in" in cm2.label and "not a default" in cm2.label
    for fact in ("19,946,556,420", "0.8014 [0.7759, 0.8282]", "0.8305", "not measured", "not 65,536", "18.5 GiB"):
        assert fact.lower() in cm2.evidence.lower(), fact
    assert "0.01634" not in cm2.evidence  # the mis-normalised stored delta must never be quoted


def test_cm2_convert_recipe_and_two_gptq_passes(env):
    cfg = env.config("q4q5-cm2")
    steps = plan_by_id(cfg)
    assert list(steps)[:9] == ["calibration-render", "calibration-tokens", "text-tree", "gptq", "gptq-check",
                               "gptq-q5", "gptq-q5-check", "convert", "receipt-check"]
    q5 = [w(cfg, part) if part == "gptq-q5" else part for part in CM2_RECIPE]
    assert steps["convert"].argv == convert_expected(cfg, "--gptq-source", w(cfg, "gptq"), *q5)
    assert steps["gptq-q5-check"].prune_if_short == (cfg.work("text60"),)


def test_cm2_preset_is_listed_as_opt_in_everywhere_and_needs_both_tensor_formats(env):
    table = cli.preset_table().splitlines()
    row = next(line for line in table if line.lstrip().startswith("q4q5-cm2"))
    assert "n/a" in row and "19.95 GB" in row and "opt-in" in row and "not a default" in row
    assert "supported option" not in row and "q4q5-cm2 is an opt-in recipe" in cli.EPILOG
    cfg = env.config("q4q5-cm2")
    plan = "\n".join(build.describe_plan(cfg, build.build_plan(cfg)))
    assert "no historical KL hint" in plan and "gptq-q5" in plan and "opt-in" in plan

    class Probes(FakeProbes):
        def scan_binary(self, path, needles):
            return {needle: needle == "q4_g32_fp16" for needle in needles}

    item = finding(preflight(env, cfg, Probes()), launcher.SERVER_NAME)
    assert item.level == "fail" and "q5_g64_fp16" in item.detail


def test_cm2_build_summary_states_the_evidence_without_a_historical_hint(env):
    cfg = env.config("q4q5-cm2")
    builder, runner, _ = make_builder(env, cfg)
    builder.run()
    assert runner.calls == ["calibration-render", "calibration-tokens", "text-tree", "gptq", "gptq-check", "gptq-q5",
                            "gptq-q5-check", "convert"]
    summary = (env.out / "BUILD-SUMMARY.md").read_text()
    assert "Historical hint: none for this recipe" in summary and "mean KL" not in summary
    assert "opt-in" in summary and "0.8014 [0.7759, 0.8282]" in summary and "Supported option" not in summary
    assert "o, down, qkv@20-39, gate_up@20-39" in summary and "in the named layers" in summary


def serve_flags(profile: launcher.ServeProfile, *, mtp: bool = True) -> list[str]:
    return launcher.serve_argv(Path("serve.exe"), Path("a.ninfer"), profile, mtp=mtp, vision=False)[2:]


def test_cm2_32gb_profile_pins_the_bf16_ring_and_keeps_roleplay_compute_defaults():
    profile = launcher.ServeProfile(profile="cm2-32gb")
    assert (profile.context, profile.prefill_chunk, profile.vram_headroom_mib, profile.top_k, profile.alias) == (
        "auto", "2048", 1024, 64, "gemma4-cm2")
    assert (profile.gemma4_sliding_kv, profile.gemma4_qk, profile.gemma4_q5_prefill, profile.draft_tokens) == (
        "bf16", "fp8", "int8-g64", "3")
    assert not profile.gemma4_key_only_kv and not profile.allow_shared_memory
    # Unlike cm2-24gb, this tier keeps ordinary global K/V: the BF16 ring pin already holds 131,072 here, so it
    # takes no change measured only through 65k.
    flags = serve_flags(profile)
    assert flags[flags.index("--max-context") + 1] == "auto" and "--gemma4-key-only-kv" not in flags
    assert flags[flags.index("--gemma4-sliding-kv") + 1] == "bf16" and "--gemma4-qk" in flags
    assert flags[flags.index("--gemma4-q5-prefill") + 1] == "int8-g64" and flags[flags.index("--prefill-chunk") + 1] == "2048"
    assert flags[flags.index("--vram-headroom-mib") + 1] == "1024" and flags[flags.index("--top-k") + 1] == "64"
    assert flags[flags.index("--spec") + 1] == "mtp" and flags[flags.index("--draft-tokens") + 1] == "3"
    assert flags[flags.index("--spec-min-p") + 1] == "0.9"
    # The roleplay defaults: model-origin thinking capped at 8192 (the measured band is 600-1,400; headroom
    # for heavy world-building reasoning), output limit 16384 for requests without max_tokens.
    assert profile.default_thinking_budget == launcher.ROLEPLAY_DEFAULT_THINKING_BUDGET == 8192
    assert profile.default_max_tokens == launcher.ROLEPLAY_DEFAULT_MAX_TOKENS == 16384
    assert flags[flags.index("--default-thinking-budget") + 1] == "8192"
    assert flags[flags.index("--default-max-tokens") + 1] == "16384"


def test_cm2_24gb_profile_enables_key_only_global_kv_with_the_class_b_settings():
    profile = launcher.ServeProfile(profile="cm2-24gb")
    assert (profile.context, profile.prefill_chunk, profile.vram_headroom_mib, profile.top_k) == ("auto", "512", 64, 64)
    assert (profile.gemma4_sliding_kv, profile.gemma4_q5_prefill, profile.gemma4_qk) == ("fp8", "int8-g64", "fp8")
    # Key-only global KV is the measured 65k lever on this tier: 1,290 MiB less global KV at 65,536, with no
    # measured 65k quality cost (C14: KONLY - ORD -0.00114, resolved).
    assert profile.gemma4_key_only_kv
    assert launcher.ServeProfile(profile="cm2-24gb", kv_dtype="bf16", gemma4_qk="bf16",
                                 gemma4_key_only_kv=False).gemma4_sliding_kv == "bf16"
    flags = serve_flags(profile)
    assert "--gemma4-key-only-kv" in flags
    assert flags[flags.index("--vram-headroom-mib") + 1] == "64" and flags[flags.index("--prefill-chunk") + 1] == "512"
    assert flags[flags.index("--gemma4-sliding-kv") + 1] == "fp8"
    assert profile.default_thinking_budget == 8192 and profile.default_max_tokens == 16384
    assert flags[flags.index("--default-thinking-budget") + 1] == "8192"
    assert flags[flags.index("--default-max-tokens") + 1] == "16384"
    # The opt-out restores ordinary global K/V (the engine flag has no negation; the launcher drops it).
    opted_out = launcher.ServeProfile(profile="cm2-24gb", gemma4_key_only_kv=False)
    assert not opted_out.gemma4_key_only_kv and "--gemma4-key-only-kv" not in serve_flags(opted_out)
    with pytest.raises(ValueError, match="--kv-dtype fp8"):
        launcher.check_serve_settings(launcher.ServeProfile(profile="cm2-24gb", kv_dtype="bf16", gemma4_qk="bf16"))


@pytest.mark.parametrize("name", launcher.CM2_PROFILES)
def test_cm2_profiles_let_every_explicit_setting_win(name):
    explicit = launcher.ServeProfile(
        profile=name, gemma4_sliding_kv="fp8", gemma4_qk="bf16", gemma4_q5_prefill="a16", context=65536,
        prefill_chunk="1024", vram_headroom_mib=512, draft_tokens="2", gemma4_key_only_kv=True, top_k=40, alias="mine",
        default_thinking_budget=64, default_max_tokens=4096)
    assert (explicit.gemma4_sliding_kv, explicit.gemma4_qk, explicit.gemma4_q5_prefill) == ("fp8", "bf16", "a16")
    assert (explicit.context, explicit.prefill_chunk, explicit.vram_headroom_mib) == (65536, "1024", 512)
    assert (explicit.draft_tokens, explicit.gemma4_key_only_kv, explicit.top_k, explicit.alias) == ("2", True, 40, "mine")
    assert (explicit.default_thinking_budget, explicit.default_max_tokens) == (64, 4096)
    bf16 = launcher.ServeProfile(profile=name, gemma4_sliding_kv="bf16")
    assert bf16.gemma4_sliding_kv == "bf16"
    flags = serve_flags(explicit, mtp=False)
    assert "--spec" not in flags and "--gemma4-q5-prefill" not in flags and "--gemma4-qk" not in flags
    assert "--gemma4-key-only-kv" in flags
    assert flags[flags.index("--default-thinking-budget") + 1] == "64"
    assert flags[flags.index("--default-max-tokens") + 1] == "4096"


def test_cm2_profiles_never_change_the_existing_tiers():
    for name, expected in (("q5-quality", ("bf16", "2048", 1024, "gemma4-q5")), ("q5-long-context", ("fp8", "2048", 1024, "gemma4-q5"))):
        profile = launcher.ServeProfile(profile=name)
        assert (profile.gemma4_sliding_kv, profile.prefill_chunk, profile.vram_headroom_mib, profile.alias) == expected
        # Fidelity-first and generic tiers set no thinking budget and no output cap: the answer room decides.
        assert profile.default_thinking_budget is None and profile.default_max_tokens is None
    default = launcher.ServeProfile()
    assert (default.context, default.prefill_chunk, default.gemma4_sliding_kv, default.gemma4_q5_prefill) == (
        131072, "auto", "fp8", "a16")
    assert default.default_thinking_budget is None and default.default_max_tokens is None
    assert launcher.FIDELITY_PROFILES == ("q5-quality", "cm2-32gb")


@pytest.mark.parametrize("q5, q4", [(True, False), (False, True), (False, False)])
@pytest.mark.parametrize("name", launcher.CM2_PROFILES)
def test_cm2_profiles_are_refused_on_an_artifact_that_is_not_mixed_q4_q5(name, q5, q4):
    info = launcher.ArtifactInfo(True, False, 262144, q5=q5, q4=q4)
    with pytest.raises(ValueError, match=f"--profile {name} needs a mixed Q4/Q5 artifact"):
        launcher.artifact_profile(info, profile=name)


def test_cm2_profiles_are_opt_in_on_a_mixed_artifact(tmp_path):
    info = launcher.ArtifactInfo(True, False, 262144, q5=True, q4=True)
    assert launcher.artifact_profile(info).profile == "q5-quality"  # detection never selects C-M2
    assert launcher.artifact_profile(info).gemma4_sliding_kv == "fp8"
    chosen = launcher.artifact_profile(info, profile="cm2-32gb")
    assert chosen.profile == "cm2-32gb" and chosen.gemma4_sliding_kv == "bf16"
    assert launcher.artifact_profile(info, profile="cm2-32gb", gemma4_sliding_kv="fp8").gemma4_sliding_kv == "fp8"
    assert launcher.artifact_profile(info, profile="cm2-24gb").gemma4_sliding_kv == "fp8"
    artifact, server, out = tmp_path / "m.ninfer", tmp_path / "s.exe", tmp_path / "m.cmd"
    artifact.write_bytes(b"x")
    server.write_bytes(b"x")
    launcher.write_launcher(out, artifact, server, launcher.artifact_profile(info, profile="cm2-32gb"), info=info)
    text = out.read_text(encoding="utf-8")
    parsed = build.parse_launcher(out)
    assert parsed.gemma4_sliding_kv == "bf16" and parsed.gemma4_q5_prefill == "int8-g64" and parsed.context == "auto"
    assert parsed.prefill_chunk == "2048" and (parsed.draft_tokens, parsed.spec_min_p) == ("3", "0.9")
    assert not parsed.gemma4_key_only_kv
    assert "cm2-32gb fidelity default" in text and "131,072 tokens were measured with this ring and MTP d1" in text
    out24 = tmp_path / "m24.cmd"
    launcher.write_launcher(out24, artifact, server, launcher.artifact_profile(info, profile="cm2-24gb"), info=info)
    parsed24 = build.parse_launcher(out24)
    assert parsed24.gemma4_sliding_kv == "fp8" and parsed24.prefill_chunk == "512"
    assert parsed24.gemma4_key_only_kv and "--gemma4-key-only-kv" in parsed24.flags
    assert parsed24.flags[parsed24.flags.index("--vram-headroom-mib") + 1] == "64"
    assert "ballast-emulated 24 GB card" in out24.read_text(encoding="utf-8") and "never 65,536" in out24.read_text(encoding="utf-8")


def test_cm2_cli_launcher_command_writes_the_profile(tmp_path):
    from tools.artifact.schema import TensorSpec, plan_objects
    from tools.artifact.writer import ArtifactWriter

    specs = [TensorSpec("q4-cell", (1, 128), "q4_g32_fp16", "row_split_k128_v1"),
             TensorSpec("q5-cell", (1, 128), "q5_g64_fp16", "row_split_k128_v1")]
    bindings = {"text/layers/0/self_attn/qkv": {"object": "q4-cell"}, "text/layers/0/mlp/down": {"object": "q5-cell"}}
    components = {"text": {"config": {"architectures": ["Gemma4ForCausalLM"], "max_position_embeddings": 262144}},
                  "mtp": {"config": {}}}
    mixed = tmp_path / "mixed.ninfer"
    with ArtifactWriter(mixed, specs, components=components, bindings=bindings, uses=[]) as writer:
        for obj in plan_objects(specs):
            writer.write_object(obj.id, bytes(obj.bytes))
    server = tmp_path / "infernix-serve.exe"
    server.write_bytes(b"x")
    out = tmp_path / "cm2.cmd"
    assert cli.main(["launcher", "--artifact", str(mixed), "--serve", str(server), "--out", str(out),
                     "--profile", "cm2-24gb", "--no-mtp"]) == 0
    plan = build.parse_launcher(out)
    assert plan.prefill_chunk == "512" and plan.gemma4_key_only_kv and plan.gemma4_sliding_kv == "fp8"
    assert "--spec" not in plan.flags
    opt_out = tmp_path / "cm2-ordinary.cmd"
    assert cli.main(["launcher", "--artifact", str(mixed), "--serve", str(server), "--out", str(opt_out),
                     "--profile", "cm2-24gb", "--no-gemma4-key-only-kv", "--no-mtp"]) == 0
    ordinary = build.parse_launcher(opt_out)
    assert not ordinary.gemma4_key_only_kv and "--gemma4-key-only-kv" not in ordinary.flags
    assert ordinary.gemma4_sliding_kv == "fp8" and ordinary.prefill_chunk == "512"


def test_cm2_build_defaults_to_the_class_c_profile_and_refuses_other_pairings(env):
    def resolved(*options, preset="q4q5-cm2"):
        args = cli.build_parser().parse_args(env.argv(preset, *options))
        return cli.resolve_config(args)

    cfg, serve, _ = resolved()
    assert cfg.preset.id == "q4q5-cm2" and serve.profile == "cm2-32gb"
    assert (serve.gemma4_sliding_kv, serve.context, serve.prefill_chunk, serve.vram_headroom_mib) == ("bf16", "auto", "2048", 1024)
    assert not serve.gemma4_key_only_kv
    cfg24, serve24, _ = resolved("--profile", "cm2-24gb")
    assert cfg24.preset.id == "q4q5-cm2" and serve24.profile == "cm2-24gb" and serve24.prefill_chunk == "512"
    assert serve24.gemma4_key_only_kv
    # The launcher-level opt-out parses and wins over the cm2-24gb default.
    assert not resolved("--profile", "cm2-24gb", "--no-gemma4-key-only-kv")[1].gemma4_key_only_kv
    assert resolved("--gemma4-sliding-kv", "fp8")[1].gemma4_sliding_kv == "fp8"
    assert resolved("--context", "65536")[1].context == 65536
    for profile in launcher.CM2_PROFILES:
        for preset in ("q4q5-mixed-a", "best-medium", "q5-g64"):
            with pytest.raises(ValueError, match=f"--profile {profile} builds --preset q4q5-cm2 only"):
                resolved("--profile", profile, preset=preset)
    for profile, message in (("q5-quality", "builds --preset q5-g64 only"),
                             ("memory-16gb", "builds --preset iq3-xxs, forum-iq3-16gb")):
        with pytest.raises(ValueError, match=message):
            resolved("--profile", profile)
    # the existing mixed presets keep the general profile
    assert resolved(preset="q4q5-mixed-a")[1].profile == "default"

# ---------------------------------------------------------------- research recipes (forum F2/F1, mixed-B)


# ---------------------------------------------------------------- DC 26B-A4B launcher profiles (2026-12-07)


def test_dc26b_general_profile_asks_for_the_model_ceiling_with_the_bf16_ring():
    """Operator 2026-12-09: the 32 GB tiers adopt chunk 2048 (id-identical to 512 after the partial-chunk tail fix)."""
    profile = launcher.ServeProfile(profile="dc26b-general")
    assert (profile.context, profile.kv_dtype, profile.gemma4_sliding_kv, profile.gemma4_key_only_kv) == (
        262144, "fp8", "bf16", False)
    assert (profile.prefill_chunk, profile.draft_tokens, profile.vram_headroom_mib, profile.alias) == (
        "2048", "6", 1024, "gemma4-26b")
    assert profile.spec_min_p == "0.9"
    flags = serve_flags(profile)
    assert flags[flags.index("--max-context") + 1] == "262144"
    assert flags[flags.index("--prefill-chunk") + 1] == "2048"
    assert flags[flags.index("--kv-capacity") + 1] == "auto" and "--gemma4-key-only-kv" not in flags
    assert flags[flags.index("--kv-dtype") + 1] == "fp8"
    assert flags[flags.index("--gemma4-sliding-kv") + 1] == "bf16"
    # The roleplay tier is a 32 GB tier too: same adopted chunk, both at its default and at the 262k opt-in.
    for context in (131072, 262144):
        roleplay = launcher.ServeProfile(profile="dc26b-rp-quality", context=context)
        assert roleplay.prefill_chunk == "2048"


def test_dc26b_rp_quality_profile_pins_the_bf16_ring_and_keeps_the_roleplay_context():
    """Operator 2026-12-07: the BF16 ring stays in the quality tier (the mirrored q5-quality pin); roleplay keeps
    its 131,072 default and 262,144 is the explicit opt-in."""
    profile = launcher.ServeProfile(profile="dc26b-rp-quality")
    assert (profile.context, profile.kv_dtype, profile.gemma4_sliding_kv, profile.gemma4_key_only_kv) == (
        131072, "fp8", "bf16", False)
    assert serve_flags(profile)[serve_flags(profile).index("--gemma4-sliding-kv") + 1] == "bf16"
    assert launcher.ServeProfile(profile="dc26b-rp-quality", context=262144).context == 262144
    text = "\n".join(launcher.launcher_lines("S", "A", profile, mtp=True, vision=False))
    assert "--context 262144" in text and "BF16 sliding K/V ring" in text and "0.0096 general" in text


def test_dc26b_tight_tiers_start_vision_with_the_tower_in_pinned_ram():
    """Operator 2026-12-09 (provisional until V7 measures the fit): on 24/16 GB the Q8 tower (~0.6 GiB) and its
    encoder workspace do not fit the free-VRAM floor, so a vision-on launcher names --vision-offload auto."""
    for name in ("dc26b-24gb", "dc26b-16gb"):
        profile = launcher.ServeProfile(profile=name, vision=True)
        flags = launcher.serve_groups(profile, mtp=True, vision=True)
        flat = [flag for group in flags for flag in group]
        assert "--vision" in flat
        assert flat[flat.index("--vision-offload") + 1] == "auto", f"{name} vision did not overlay"
        assert launcher.vision_offload_mode(profile, True) == "auto"
        # An explicit on is the same overlay route and is kept; off is refused rather than silently changed.
        assert launcher.vision_offload_mode(launcher.ServeProfile(profile=name, vision=True, vision_offload="on"),
                                            True) == "on"
        with pytest.raises(ValueError, match="free-VRAM floor"):
            launcher.vision_offload_mode(launcher.ServeProfile(profile=name, vision=True, vision_offload="off"), True)
    # The 32 GB tiers keep the server default (no flag).
    general = launcher.ServeProfile(profile="dc26b-general", vision=True)
    flat = [flag for group in launcher.serve_groups(general, mtp=True, vision=True) for flag in group]
    assert "--vision" in flat and "--vision-offload" not in flat


def test_dc26b_launcher_documents_the_bf16_ring_default_and_the_16gb_fp8_exception():
    """Operator 2026-12-07 follow-up: the 26B ring is BF16 on every tier but 16 GB, where it is a space choice."""
    for name in ("dc26b-general", "dc26b-24gb"):
        text = "\n".join(launcher.launcher_lines("S", "A", launcher.ServeProfile(profile=name), mtp=True,
                                                 vision=False))
        assert "BF16 sliding K/V ring (26B default outside dc26b-16gb" in text
        assert "70-150 MiB" in text and "--gemma4-sliding-kv fp8 restores" in text
        assert "rem FP8 sliding K/V ring" not in text
    tight = "\n".join(launcher.launcher_lines("S", "A", launcher.ServeProfile(profile="dc26b-16gb"), mtp=True,
                                              vision=False))
    assert "FP8 sliding K/V ring (dc26b-16gb 16 GB default" in tight
    assert "BF16 sliding" not in tight


def test_dc26b_tight_profiles_store_key_only_global_kv_and_revert_on_request():
    expected_ring = {"dc26b-24gb": "bf16", "dc26b-16gb": "fp8"}
    # 262,144 uses chunk 2048 plus embedding-host on 24 GB; the 16 GB auto fit retains its frame route.
    expected_chunk = {"dc26b-24gb": "2048", "dc26b-16gb": "2048"}
    for name, context in (("dc26b-24gb", 262144), ("dc26b-16gb", "auto")):
        profile = launcher.ServeProfile(profile=name)
        assert (profile.context, profile.kv_dtype, profile.gemma4_sliding_kv, profile.gemma4_key_only_kv) == (
            context, "fp8", expected_ring[name], True)
        assert (profile.prefill_chunk, profile.draft_tokens, profile.vram_headroom_mib) == (
            expected_chunk[name], "6" if name == "dc26b-24gb" else "2", 64)
        assert profile.spec_min_p == ("0.9" if name == "dc26b-24gb" else None)
        flags = serve_flags(profile)
        assert "--gemma4-key-only-kv" in flags and flags[flags.index("--kv-dtype") + 1] == "fp8"
        assert flags[flags.index("--gemma4-sliding-kv") + 1] == expected_ring[name]
        assert flags[flags.index("--prefill-chunk") + 1] == expected_chunk[name]
        assert profile.gemma4_embedding_host is True
        assert "--embedding-host" in flags
        reverted = launcher.ServeProfile(profile=name, gemma4_key_only_kv=False)
        assert not reverted.gemma4_key_only_kv and "--gemma4-key-only-kv" not in serve_flags(reverted)
    assert launcher.ServeProfile(profile="dc26b-16gb").mtp_fallback
    assert not launcher.ServeProfile(profile="dc26b-24gb").mtp_fallback
    # Explicit settings win over every 26B default, including the ring on each side of it.
    for name, ring in (("dc26b-general", "fp8"), ("dc26b-general", "bf16"), ("dc26b-16gb", "bf16"),
                       ("dc26b-16gb", "fp8")):
        chosen = launcher.ServeProfile(profile=name, gemma4_sliding_kv=ring)
        assert chosen.gemma4_sliding_kv == ring
        assert serve_flags(chosen)[serve_flags(chosen).index("--gemma4-sliding-kv") + 1] == ring
    explicit = launcher.ServeProfile(profile="dc26b-general", context=65536, gemma4_sliding_kv="fp8",
                                     gemma4_key_only_kv=True, prefill_chunk="1024", draft_tokens="2",
                                     vram_headroom_mib=512, alias="mine")
    assert (explicit.context, explicit.gemma4_sliding_kv, explicit.gemma4_key_only_kv) == (65536, "fp8", True)
    assert (explicit.prefill_chunk, explicit.draft_tokens, explicit.vram_headroom_mib, explicit.alias) == (
        "1024", "2", 512, "mine")


def test_dc26b_24gb_uses_embedding_host_above_131k_and_auto():
    """Auto and explicit contexts above 131k use embedding-host; lower contexts do not."""
    name = "dc26b-24gb"
    for context in (131072, 65536, 32768):
        profile = launcher.ServeProfile(profile=name, context=context)
        assert profile.prefill_chunk == "2048", (name, context)
        assert "--embedding-host" not in serve_flags(profile)
    for context in (131073, 262144, "auto"):
        profile = launcher.ServeProfile(profile=name, context=context)
        flags = serve_flags(profile)
        assert profile.prefill_chunk == "2048", (name, context)
        assert flags[flags.index("--prefill-chunk") + 1] == "2048"
        assert "--embedding-host" in flags
    assert launcher.ServeProfile(profile=name, context=131072, prefill_chunk="512").prefill_chunk == "512"
    assert launcher.ServeProfile(profile=name, context=262144, prefill_chunk="512").prefill_chunk == "512"
    assert not launcher.ServeProfile(profile=name, context=262144, gemma4_embedding_host=False).gemma4_embedding_host
    for context in (32768, 131072, 131073, 262144, "auto"):
        profile = launcher.ServeProfile(profile="dc26b-16gb", context=context)
        assert profile.prefill_chunk == "2048", context
        assert serve_flags(profile)[serve_flags(profile).index("--prefill-chunk") + 1] == "2048"
    assert launcher.ServeProfile(profile="dc26b-16gb", context=131072, prefill_chunk="512").prefill_chunk == "512"
    for name in ("dc26b-general", "dc26b-rp-quality"):
        for context in (32768, 131072, 262144, "auto"):
            assert launcher.ServeProfile(profile=name, context=context).prefill_chunk == "2048"
    assert launcher.ServeProfile().prefill_chunk == "auto"
    assert launcher.ServeProfile(profile="cm2-24gb").prefill_chunk == "512"
    assert launcher.ServeProfile(profile="cm2-32gb").prefill_chunk == "2048"
    assert launcher.ServeProfile(profile="memory-16gb").prefill_chunk == "128"


def test_dc26b_launcher_notes_the_width_invariant_decode_default():
    """Operator 2026-12-09: mtp is the engine default for a 26B-A4B text artifact, so the launcher emits no flag."""
    for name in launcher.DC26B_PROFILES:
        settings = launcher.ServeProfile(profile=name)
        text = "\n".join(launcher.launcher_lines("S", "A", settings, mtp=True, vision=False))
        assert "Width-invariant decode and verification" in text
        assert "--gemma4-decode-invariant off restores" in text
        assert "--gemma4-decode-invariant" not in serve_flags(settings)
    # The 31B and every other profile keep the width-dispatched default and document nothing.
    for settings in (launcher.ServeProfile(), launcher.ServeProfile(profile="q5-quality")):
        text = "\n".join(launcher.launcher_lines("S", "A", settings, mtp=True, vision=False))
        assert "Width-invariant decode" not in text
        assert "--gemma4-decode-invariant" not in serve_flags(settings)


def test_dc26b_16gb_launcher_emits_the_expert_frame_offload_route():
    """A 16 GB start needs the frame tier: the engine's cold auto + eager route + embedding in RAM, no fixed frames."""
    profile = launcher.ServeProfile(profile="dc26b-16gb")
    assert profile.gemma4_embedding_host is True
    assert profile.gemma4_prefill_cold is None and profile.gemma4_offload_frames is None
    assert profile.gemma4_prefill_cold_auto == launcher.DC26B_COLD_PROFILE_DIR
    flags = serve_flags(profile)
    assert flags[flags.index("--gemma4-prefill-cold") + 1] == "auto:" + str(launcher.DC26B_COLD_PROFILE_DIR)
    assert "--gemma4-offload-frames" not in flags
    assert "--no-cuda-graph" in flags and "--embedding-host" in flags
    text = "\n".join(launcher.launcher_lines("S", "A", profile, mtp=True, vision=False))
    assert "auto:" + str(launcher.DC26B_COLD_PROFILE_DIR) in text and "--gemma4-offload-frames" not in text
    # The shipped ladder is the generator's cold-64/72/80 rungs: 30 layers, N cold experts each.
    for cold in (64, 72, 80):
        assert launcher.cold_profile_shape(launcher.DC26B_COLD_PROFILE_DIR / f"dc26b-cold-{cold}.txt") == (30, cold)
    # An explicit cold file replaces auto; the shipped cold-56 profile asks for 2,160 frames, derived not hand-written.
    cold56 = launcher.DC26B_COLD_PROFILE_DIR / "dc26b-cold-56.txt"
    faster = launcher.ServeProfile(profile="dc26b-16gb", gemma4_prefill_cold=cold56)
    assert faster.gemma4_offload_frames == 2160 and faster.gemma4_prefill_cold_auto is None
    assert serve_flags(faster)[serve_flags(faster).index("--gemma4-offload-frames") + 1] == "2160"
    assert "auto:" not in " ".join(serve_flags(faster))
    with pytest.raises(ValueError, match="does not match"):
        launcher.ServeProfile(profile="dc26b-16gb", gemma4_offload_frames=1920, gemma4_prefill_cold=cold56)
    # Explicit frames alone keep the old cold-64 pairing (and must match it); auto never mixes with either.
    pinned = launcher.ServeProfile(profile="dc26b-16gb", gemma4_offload_frames=1920)
    assert pinned.gemma4_prefill_cold == launcher.DC26B_DEFAULT_COLD_PROFILE and pinned.gemma4_prefill_cold_auto is None
    with pytest.raises(ValueError, match="does not match"):
        launcher.ServeProfile(profile="dc26b-16gb", gemma4_offload_frames=1680)
    with pytest.raises(ValueError, match="derives the cold list"):
        launcher.ServeProfile(profile="dc26b-16gb", gemma4_prefill_cold_auto=launcher.DC26B_COLD_PROFILE_DIR,
                              gemma4_offload_frames=1920)
    # Only dc26b-16gb defaults the cold route; dc26b-24gb adds embedding-host above its cutoff.
    for name in ("dc26b-general", "dc26b-rp-quality", "dc26b-24gb"):
        resident = launcher.ServeProfile(profile=name)
        assert resident.gemma4_offload_frames is None and resident.gemma4_prefill_cold is None
        expected_embedding_host = name == "dc26b-24gb"
        assert resident.gemma4_prefill_cold_auto is None
        assert resident.gemma4_embedding_host is expected_embedding_host
        text = "\n".join(launcher.launcher_lines("S", "A", resident, mtp=True, vision=False))
        assert ("--embedding-host" in text) is expected_embedding_host
        assert "--gemma4-offload-frames" not in text and "--gemma4-prefill-cold" not in text
        assert "--no-cuda-graph" not in text


def test_dc26b_16gb_cold_level_is_the_engines_choice_at_every_context():
    """Operator 2026-12-10 (ledger DC23): the 16 GB tier names the cold ladder and chunk 2048 at every context; the
    engine picks cold 64/72/80 from the free VRAM, so the launcher emits no context-dependent cold list or frames."""
    lines = {}
    for context in (32768, 131072, 131073, 262144, "auto"):
        profile = launcher.ServeProfile(profile="dc26b-16gb", context=context)
        assert profile.gemma4_prefill_cold is None and profile.gemma4_offload_frames is None, context
        assert profile.gemma4_prefill_cold_auto == launcher.DC26B_COLD_PROFILE_DIR and profile.prefill_chunk == "2048"
        flags = serve_flags(profile)
        assert flags[flags.index("--gemma4-prefill-cold") + 1] == "auto:" + str(launcher.DC26B_COLD_PROFILE_DIR)
        assert flags[flags.index("--prefill-chunk") + 1] == "2048" and "--gemma4-offload-frames" not in flags
        lines[context] = [line for line in launcher.launcher_lines("S", "A", profile, mtp=True, vision=True)
                          if "--max-context" not in line and "--model-id" not in line]
    # Nothing but the context line differs between contexts (auto adds its own fitted-at-startup note), so the web UI
    # and every other launcher get the same pick.
    assert all(value == lines[32768] for context, value in lines.items() if context != "auto")
    # An explicit cold list wins; its frames still have to match.
    explicit = launcher.ServeProfile(profile="dc26b-16gb", context=262144,
                                     gemma4_prefill_cold=launcher.DC26B_COLD_PROFILE_DIR / "dc26b-cold-72.txt")
    assert explicit.gemma4_offload_frames == 1680
    assert serve_flags(explicit)[serve_flags(explicit).index("--gemma4-prefill-cold") + 1].endswith("dc26b-cold-72.txt")
    # Every resident 26B tier keeps its cold route off at 262,144.
    for name in ("dc26b-general", "dc26b-rp-quality", "dc26b-24gb"):
        resident = launcher.ServeProfile(profile=name, context=262144)
        assert resident.gemma4_prefill_cold is None and resident.gemma4_offload_frames is None
        assert resident.gemma4_prefill_cold_auto is None


def test_dc26b_profiles_are_detected_on_a_routed_artifact_and_refused_elsewhere():
    routed = launcher.ArtifactInfo(True, False, 262144, moe=True)
    assert launcher.artifact_profile(routed).profile == "dc26b-general"
    # An explicit profile still wins on a 26B artifact.
    assert launcher.artifact_profile(routed, profile="default").profile == "default"
    # The 31B default is unchanged, and the 26B profiles are refused on a non-routed artifact.
    assert launcher.artifact_profile(launcher.ArtifactInfo(True, False, 262144)).profile == "default"
    with pytest.raises(ValueError, match="26B-A4B routed-expert artifact"):
        launcher.artifact_profile(launcher.ArtifactInfo(True, False, 262144), profile="dc26b-general")


def test_dc26b_launcher_cmd_names_the_26b_artifact_and_its_flags(tmp_path):
    artifact, server = tmp_path / "dc.ninfer", tmp_path / "infernix-serve.exe"
    artifact.write_bytes(b"x")
    server.write_bytes(b"x")
    info = launcher.ArtifactInfo(mtp=True, vision=False, max_context=262144, moe=True)
    expected = {
        "dc26b-general": (262144, "bf16", False, "2048"),
        "dc26b-rp-quality": (131072, "bf16", False, "2048"),
        "dc26b-24gb": (262144, "bf16", True, "2048"),
        "dc26b-16gb": ("auto", "fp8", True, "2048"),
    }
    for name, (context, ring, key_only, chunk) in expected.items():
        out = tmp_path / f"{name}.cmd"
        launcher.write_launcher(out, artifact, server, launcher.ServeProfile(profile=name), info=info)
        parsed = build.parse_launcher(out)
        assert (parsed.context, parsed.kv_dtype, parsed.gemma4_sliding_kv, parsed.gemma4_key_only_kv) == (
            context, "fp8", ring, key_only)
        assert parsed.prefill_chunk == chunk
        want_draft, want_floor = ("2", None) if name == "dc26b-16gb" else ("6", "0.9")
        assert parsed.alias == "gemma4-26b" and parsed.draft_tokens == want_draft and parsed.spec_min_p == want_floor
        text = out.read_text(encoding="utf-8")
        assert "Gemma 4 26B-A4B profile" in text and "Gemma 4 31B profile" not in text


def test_resident_26b_profiles_default_to_adaptive_mtp_and_keep_every_explicit_choice():
    """Adaptive MTP (--draft-tokens 6 --spec-min-p 0.9) is the default of the resident 26B profiles only."""
    for name in ("dc26b-general", "dc26b-rp-quality", "dc26b-24gb"):
        profile = launcher.ServeProfile(profile=name)
        assert (profile.draft_tokens, profile.spec_min_p) == ("6", "0.9"), name
        flags = serve_flags(profile)
        assert flags[flags.index("--spec") + 1] == "mtp"
        assert flags[flags.index("--draft-tokens") + 1] == "6" and flags[flags.index("--spec-min-p") + 1] == "0.9"
        # An explicit depth is a fixed depth (2 is the opt-out) and never inherits the floor.
        for depth in ("1", "2", "3", "7", "auto"):
            fixed = launcher.ServeProfile(profile=name, draft_tokens=depth)
            assert fixed.draft_tokens == depth and fixed.spec_min_p is None
            assert "--spec-min-p" not in serve_flags(fixed)
            assert serve_flags(fixed)[serve_flags(fixed).index("--draft-tokens") + 1] == depth
        # '0.90' is the same decimal as '0.9' beside an explicit six; a floor without a depth is refused (as natively).
        floor = launcher.ServeProfile(profile=name, draft_tokens="6", spec_min_p="0.90")
        assert (floor.draft_tokens, floor.spec_min_p) == ("6", "0.90")
        launcher.check_serve_settings(floor)
        with pytest.raises(ValueError, match="--spec-min-p needs --draft-tokens 6"):
            launcher.ServeProfile(profile=name, spec_min_p="0.9")
        # A raw expert-frame override keeps the fixed d2 default (frames are not qualified for the cut).
        framed = launcher.ServeProfile(profile=name, gemma4_offload_frames=1920)
        assert (framed.draft_tokens, framed.spec_min_p) == ("2", None)
    # The frame tier keeps fixed d2.
    frames = launcher.ServeProfile(profile="dc26b-16gb")
    assert (frames.draft_tokens, frames.spec_min_p) == ("2", None)
    assert "--spec-min-p" not in serve_flags(frames)
    # Every unqualified spelling of the cut is refused with the flag named.
    for kwargs in (
        {"profile": "dc26b-16gb", "spec_min_p": "0.9", "draft_tokens": "6"},
        {"profile": "dc26b-general", "spec_min_p": "0.5", "draft_tokens": "6"},
        {"profile": "dc26b-general", "spec_min_p": "0.91", "draft_tokens": "6"},
        {"profile": "dc26b-general", "spec_min_p": "nan", "draft_tokens": "6"},
        {"profile": "dc26b-general", "spec_min_p": "0.9", "draft_tokens": "2"},
        {"profile": "dc26b-general", "spec_min_p": "0.9", "draft_tokens": "auto"},
        {"profile": "dc26b-general", "spec_min_p": "0.9", "draft_tokens": "6", "gemma4_offload_frames": 1920},
    ):
        with pytest.raises(ValueError, match="--spec-min-p"):
            launcher.check_serve_settings(launcher.ServeProfile(**kwargs))


@pytest.mark.parametrize("name", launcher.DENSE_ADAPTIVE_PROFILES)
def test_dense_profiles_default_to_adaptive_mtp_three_and_keep_every_explicit_choice(name):
    """The 31B/Q5/C-M2/memory-16gb profiles draft --draft-tokens 3 --spec-min-p 0.9 unless the caller chooses."""
    profile = launcher.ServeProfile(profile=name)
    assert (profile.draft_tokens, profile.spec_min_p) == ("3", "0.9")
    flags = serve_flags(profile)
    assert flags[flags.index("--spec") + 1] == "mtp"
    assert flags[flags.index("--draft-tokens") + 1] == "3" and flags[flags.index("--spec-min-p") + 1] == "0.9"
    # No assistant: no speculation flags at all.
    plain = launcher.launcher_lines("S", "A", profile, mtp=False, vision=False)
    assert not any("--spec" in line or "--draft-tokens" in line for line in plain if not line.startswith("rem "))
    # An explicit depth (d1 recovery, d2, auto) is fixed and never inherits the floor.
    for depth in ("1", "2", "3", "6", "auto"):
        fixed = launcher.ServeProfile(profile=name, draft_tokens=depth)
        assert (fixed.draft_tokens, fixed.spec_min_p) == (depth, None)
        fixed_flags = serve_flags(fixed)
        assert "--spec-min-p" not in fixed_flags and fixed_flags[fixed_flags.index("--draft-tokens") + 1] == depth
    explicit = launcher.ServeProfile(profile=name, draft_tokens="3", spec_min_p="0.90")
    launcher.check_serve_settings(explicit)
    assert (explicit.draft_tokens, explicit.spec_min_p) == ("3", "0.90")
    # A raw expert-frame override keeps a fixed depth instead of the cut.
    framed = launcher.ServeProfile(profile=name, gemma4_offload_frames=1920)
    assert framed.spec_min_p is None and framed.draft_tokens == ("1" if name == "memory-16gb" else "2")
    # Every unqualified spelling is refused, never downgraded silently.
    with pytest.raises(ValueError, match="--spec-min-p needs --draft-tokens 3"):
        launcher.ServeProfile(profile=name, spec_min_p="0.9")
    for kwargs in ({"spec_min_p": "0.5", "draft_tokens": "3"}, {"spec_min_p": "0.91", "draft_tokens": "3"},
                   {"spec_min_p": "0.9", "draft_tokens": "6"}, {"spec_min_p": "0.9", "draft_tokens": "2"},
                   {"spec_min_p": "0.9", "draft_tokens": "auto"},
                   {"spec_min_p": "0.9", "draft_tokens": "3", "gemma4_offload_frames": 1920}):
        with pytest.raises(ValueError, match="--spec-min-p"):
            launcher.check_serve_settings(launcher.ServeProfile(profile=name, **kwargs))


def test_memory_16gb_accepts_an_explicit_fixed_depth_beside_the_adaptive_default():
    for depth in ("1", "2", "4", "auto"):
        profile = launcher.ServeProfile(profile="memory-16gb", draft_tokens=depth)
        launcher.check_serve_settings(profile)
        assert (profile.draft_tokens, profile.spec_min_p) == (depth, None)
    lines = launcher.launcher_lines("S", "A", launcher.ServeProfile(profile="memory-16gb"), mtp=True, vision=False)
    fallback = " ".join(line for line in lines[lines.index(":no_mtp"):] if not line.startswith("rem "))
    assert "--spec" not in fallback and "--spec-min-p" not in fallback


def test_dc26b_cli_launcher_writes_each_profile_and_detects_the_omitted_one(tmp_path, monkeypatch):
    artifact, server = tmp_path / "dc.ninfer", tmp_path / "infernix-serve.exe"
    artifact.write_bytes(b"x")
    server.write_bytes(b"x")
    monkeypatch.setattr(launcher, "artifact_info",
                        lambda path: launcher.ArtifactInfo(True, False, 262144, moe=True))
    for name, context in (("dc26b-general", 262144), ("dc26b-rp-quality", 131072), ("dc26b-24gb", 262144),
                          ("dc26b-16gb", "auto")):
        out = tmp_path / f"{name}.cmd"
        assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(out),
                         "--profile", name]) == 0
        parsed = build.parse_launcher(out)
        assert parsed.context == context and parsed.kv_dtype == "fp8"
    auto = tmp_path / "auto.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(auto)]) == 0
    detected = build.parse_launcher(auto)
    assert detected.context == 262144 and detected.gemma4_sliding_kv == "bf16" and not detected.gemma4_key_only_kv
    revert = tmp_path / "revert.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(revert),
                     "--profile", "dc26b-24gb", "--no-gemma4-key-only-kv"]) == 0
    assert not build.parse_launcher(revert).gemma4_key_only_kv


def test_dc26b_launcher_profiles_are_refused_by_the_build_command(env):
    for name in launcher.DC26B_PROFILES:
        args = cli.build_parser().parse_args(env.argv("best-medium", "--profile", name))
        with pytest.raises(ValueError, match="launcher profile for an existing Gemma 4 26B-A4B artifact"):
            cli.resolve_config(args)


def test_research_byte_plans_reproduce_the_campaign_artifacts():
    """The compose plan arithmetic must match the exact measured diode artifacts before anyone runs a GPU."""
    f2 = build.PRESETS["forum-iq3-16gb"]
    assert build.preset_file_bytes(f2, "fp8") == 12_630_891_524
    assert build.preset_file_bytes(f2, "q4-g32") == 12_431_956_996
    assert build.preset_file_bytes(f2, "q4-g256") == 12_407_184_388
    # F1/mixed-B: the retained campaign artifacts are 4,096 B larger (storage alignment the plan does not model).
    assert abs(build.preset_file_bytes(build.PRESETS["forum-iq3-16gb-quality"]) - 13_173_656_580) == 4_096
    assert abs(build.preset_file_bytes(build.PRESETS["q4q5-mixed-b"]) - 20_139_576_324) == 4_096
    # The same arithmetic reproduces the retained single-recipe artifacts to within its rounding.
    for preset, exact in ((build.PRESETS["best-medium"], 18_405_559_556), (build.PRESETS["q4q5-mixed-a"], 19_344_788_484),
                          (build.PRESETS["q5-g64"], 21_151_124_484)):
        assert abs(build.preset_file_bytes(preset) - exact) < 100_000, preset.id
    assert round(build.PRESETS["q4q5-mixed-b"].file_gb, 2) == 20.14
    assert f2.assistant_encodings == ("fp8", "q4-g32", "q4-g256")


def test_allocation_resolution_and_pins_cover_the_registered_maps():
    f2 = build.resolve_allocation(build.GGUF_ALLOCATIONS["forum-iq3-16gb"])
    assert f2[(7, "attn_k")] == "IQ3_XXS" and f2[(5, "attn_k")] == "IQ2_S"  # sliding K, global K fused with Q
    assert f2[(3, "attn_v")] == "IQ3_S" and f2[(25, "ffn_down")] == "IQ3_S" and f2[(45, "ffn_down")] == "IQ3_XXS"
    assert f2[(0, "attn_q")] == "IQ2_S" and f2[(0, "attn_output")] == "IQ3_S"
    f1 = build.resolve_allocation(build.GGUF_ALLOCATIONS["forum-iq3-16gb-quality"])
    assert f1[(0, "attn_q")] == "IQ3_XXS" and f1[(0, "attn_k")] == "IQ3_XXS" and f1[(3, "attn_v")] == "IQ3_S"
    assert f1[(25, "ffn_down")] == "IQ3_S" and f1[(45, "ffn_down")] == "IQ4_XS"
    # The pins match exactly the tensors the allocation pins: every pinned tensor agrees with the resolved map,
    # and every tensor that deviates from the deployed XXS base mix is covered by a pin (the rest stay the
    # quantizer's own IQ3_XXS mix).
    import re
    for allocation in ("forum-iq3-16gb", "forum-iq3-16gb-quality"):
        pins = [pin.split("=", 1) for pin in build.GGUF_TENSOR_TYPES[allocation]]
        resolved = build.resolve_allocation(build.GGUF_ALLOCATIONS[allocation])
        covered = set()
        for pattern, typ in pins:
            for (layer, role), want in resolved.items():
                name = f"blk.{layer}.{role}.weight"
                if re.search(pattern, name):
                    assert want == typ, (name, pattern, typ, want)
                    covered.add((layer, role))
        base = build.ALLOCATION_BASE_TYPES
        expected = {(i, r) for (i, r), t in resolved.items() if t != base.get(r) or r in ("attn_q", "attn_k", "attn_output")}
        assert covered == expected, (allocation, sorted(expected - covered), sorted(covered - expected))


COMPACT = "forum-iq3-16gb-compact"


def compact_expected_type(layer: int, role: str) -> str:
    """The compact recipe written out independently of the allocation spec."""
    if role in ("attn_q", "attn_k"):
        return "IQ2_S"
    if role in ("attn_v", "attn_output"):
        return "IQ3_XXS"
    if role == "ffn_down":
        return "IQ2_S" if layer < 20 or layer >= 40 else "IQ3_XXS"
    return "IQ2_S" if layer < 20 or 40 <= layer < 50 else "IQ3_XXS"  # gate / up


def test_compact_allocation_bytes_are_exact_and_independent_of_the_spec():
    block = {"IQ2_S": 82, "IQ3_XXS": 98}
    tensors = [(i, r) for i in range(60) for r in build.GGUF_ROLES if build.TEXT_GEOMETRY.shape(i, r)]
    assert len(tensors) == 410
    resolved = build.resolve_allocation(build.GGUF_ALLOCATIONS[COMPACT])
    assert resolved == {key: compact_expected_type(*key) for key in tensors}
    trunk = sum(build.TEXT_GEOMETRY.shape(i, r)[0] * (build.TEXT_GEOMETRY.shape(i, r)[1] // 256)
                * block[compact_expected_type(i, r)] for i, r in tensors)
    assert trunk == build.allocation_trunk_bytes(build.GGUF_ALLOCATIONS[COMPACT]) == 10_220_421_120
    r4_trunk = 10_364_928_000  # R4 (no gate/up 40-49): ten layers x (gate + up) x 7,225,344 B smaller here
    assert r4_trunk - trunk == 10 * 2 * 7_225_344
    preset = build.PRESETS[COMPACT]
    assert build.preset_file_bytes(preset, "q4-g256") == 11_311_340_548
    assert build.preset_file_bytes(preset, "q4-g32") == 11_336_113_156
    assert build.preset_file_bytes(preset, "fp8") == 11_535_047_684
    assert build.preset_file_bytes(preset, None) == 11_048_241_652  # explicit --no-mtp carries no assistant
    assert preset.default_assistant_encoding == "q4-g256" and round(preset.file_gb, 2) == 11.31
    assert preset.formats == ("ggml_iq3_xxs", "ggml_iq2_s") and preset.vocab_weights == "q4_g32"
    assert preset.imatrix_corpus == "roleplay" and "UNMEASURED" in preset.evidence


def test_compact_pins_cover_every_projected_tensor_exactly_once_and_match_the_allocation():
    pins = [pin.split("=", 1) for pin in build.GGUF_TENSOR_TYPES[COMPACT]]
    stock = {"ffn_gate": "IQ3_XXS", "ffn_up": "IQ3_XXS", "ffn_down": "IQ3_XXS"}  # the quantizer's own mix, unpinned
    resolved = build.resolve_allocation(build.GGUF_ALLOCATIONS[COMPACT])
    for (layer, role), want in resolved.items():
        name = f"blk.{layer}.{role}.weight"
        hits = [typ for pattern, typ in pins if re.search(pattern, name)]
        assert len(hits) <= 1, (name, hits)  # first match wins in llama-quantize: pins must never overlap
        if role in ("attn_q", "attn_k", "attn_v", "attn_output"):
            assert hits == [want], name  # explicit pins, notably V and O (stock IQ3_XXS would give O IQ3_S)
        else:
            assert (hits[0] if hits else stock[role]) == want, name
            assert bool(hits) == (want == "IQ2_S"), name  # FFN is pinned exactly where it leaves the stock mix
    assert build.GGUF_ALLOCATIONS[COMPACT]["base"] == "xxs"


def test_compact_preset_defaults_to_the_g256_assistant_and_allows_explicit_choices_and_no_mtp(env):
    parse = cli.build_parser().parse_args
    cfg, profile, _ = cli.resolve_config(parse(env.argv(COMPACT)))
    assert cfg.preset is build.PRESETS[COMPACT] and cfg.assistant_encoding == "q4-g256"
    assert profile.profile == "memory-16gb"
    convert = plan_by_id(cfg)["convert"].argv
    assert convert[convert.index("--mtp-weights") + 1] == "q4_g256"
    assert convert[convert.index("--vocab-weights") + 1] == "q4_g32"
    assert plan_by_id(cfg)["gguf-quantize"].argv[3:-3][1::2] == list(build.GGUF_TENSOR_TYPES[COMPACT])
    for encoding in ("fp8", "q4-g32"):
        chosen = cli.resolve_config(parse(env.argv(COMPACT, "--assistant-encoding", encoding)))[0]
        assert chosen.assistant_encoding == encoding
        argv = plan_by_id(chosen)["convert"].argv
        if encoding == "q4-g32":
            assert argv[argv.index("--mtp-weights") + 1] == "q4"
            assert argv[argv.index("--mtp-head") + 1] == "q4_g32"
        else:
            assert "--mtp-weights" not in argv and "--mtp-head" not in argv
    no_mtp, _, _ = cli.resolve_config(parse(env.argv(COMPACT, mtp=False)))
    argv = plan_by_id(no_mtp)["convert"].argv
    assert "--no-mtp" in argv and "--mtp-assistant" not in argv and "--mtp-weights" not in argv
    with pytest.raises(ValueError, match="--assistant-encoding applies to"):
        cli.resolve_config(parse(env.argv("forum-iq3-16gb-quality", "--assistant-encoding", "fp8")))


def test_compact_imatrix_collects_every_projection_and_no_other_preset_changes(env):
    """Every llama.cpp IQ3 preset passes --no-op-offload under `fit`; its work-dir identity never resumes an older fit dir."""
    compact = env.config(COMPACT, assistant_encoding="q4-g256")
    fitted = plan_by_id(compact)["imatrix"].argv
    assert fitted.count("--no-op-offload") == 1 and "--gpu-layers" not in fitted and "--no-repack" not in fitted
    assert plan_by_id(compact)["imatrix"].argv[-3:] == ["--chunks", "400", "--parse-special"]
    assert build.build_identity(compact)["imatrix_placement"] == "fit+no-op-offload"
    for preset in IQ3_LLAMA_PRESETS:
        argv = plan_by_id(env.config(preset))["imatrix"].argv
        assert argv.count("--no-op-offload") == 1 and "--gpu-layers" not in argv, preset
        assert build.build_identity(env.config(preset))["imatrix_placement"] == "fit+no-op-offload", preset
    legacy = plan_by_id(env.config(COMPACT, imatrix_placement="legacy"))["imatrix"].argv
    assert "--no-op-offload" not in legacy and legacy.count("--gpu-layers") == 1  # legacy is the frozen argv


def test_compact_16gb_vision_launcher_defaults_to_the_offloaded_tower_and_adaptive_mtp(env, tmp_path, monkeypatch, capsys):
    parse = cli.build_parser().parse_args
    cfg, _, _ = cli.resolve_config(parse(env.argv(COMPACT, "--with-vision")))
    assert cfg.with_vision and cfg.vision_tower == "q8"
    argv = plan_by_id(cfg)["convert"].argv
    assert argv[argv.index("--vision-tower") + 1] == "q8" and "--text-only" not in argv
    assert cli.resolve_config(parse(env.argv(COMPACT)))[1].spec_min_p == "0.9"
    omitted = cli.serve_kwargs(parse(env.argv(COMPACT, "--with-vision", "--vision")))
    assert "vision_offload" not in omitted and omitted["vision"]  # the launcher resolves the profile's offload
    explicit = cli.serve_kwargs(parse(env.argv(COMPACT, "--with-vision", "--vision", "--vision-offload", "auto")))
    assert explicit["vision_offload"] == "auto"
    with pytest.raises(ValueError, match="--with-vision"):
        cli.resolve_config(parse(env.argv(COMPACT, "--vision")))
    # A vision-capable IQ3_XXS artifact takes the memory-16gb launcher; its console line names the real MTP state and
    # says nothing about a Q5 prefill route the IQ3 artifact does not have.
    server, artifact = tmp_path / "s.exe", tmp_path / "iq3.ninfer"
    server.write_bytes(b"x")
    artifact.write_bytes(b"x")
    monkeypatch.setattr(launcher, "artifact_info", lambda path: launcher.ArtifactInfo(True, True, 262144, True))
    out = tmp_path / "vision.cmd"
    assert cli.main(["launcher", "--artifact", str(artifact), "--serve", str(server), "--out", str(out),
                     "--profile", "memory-16gb", "--vision"]) == 0
    printed = capsys.readouterr().out
    assert "MTP on (adaptive 3/0.9), the launcher starts without it when the plan says only that fits" in printed
    assert "Q5 prefill" not in printed
    flags = build.parse_launcher(out).flags
    assert flags[flags.index("--vision-offload") + 1] == "on" and flags[flags.index("--vision-max-soft-tokens") + 1] == "70"
    assert (flags[flags.index("--draft-tokens") + 1], flags[flags.index("--spec-min-p") + 1]) == ("3", "0.9")


def test_the_26b_profiles_refuse_the_dense_adaptive_cut_and_the_frame_tier_stays_fixed():
    for name in ("dc26b-general", "dc26b-rp-quality", "dc26b-24gb", "dc26b-16gb"):
        profile = launcher.ServeProfile(profile=name)
        expected = ("2", None) if name == "dc26b-16gb" else ("6", "0.9")
        assert (profile.draft_tokens, profile.spec_min_p) == expected, name
        # The dense pair (3, 0.9) is never qualified on a 26B profile.
        with pytest.raises(ValueError, match="--spec-min-p"):
            launcher.check_serve_settings(launcher.ServeProfile(profile=name, draft_tokens="3", spec_min_p="0.9"))


def test_compact_preset_is_listed_and_documented_in_help(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert COMPACT in out and "UNMEASURED" in out and "11,311,340,548" in out and "q4-g256" in out
    assert COMPACT in cli.MEMORY_16GB_PRESETS and COMPACT in cli.FORUM_16GB_PRESETS


def test_forum_plan_collects_the_roleplay_imatrix_with_provenance(env):
    cfg = env.config("forum-iq3-16gb", assistant_encoding="q4-g256")
    steps = plan_by_id(cfg)
    assert list(steps) == ["rp-corpus", "calibration-render", "gguf-bf16", "gguf-q8", "imatrix", "gguf-quantize",
                           "convert", "receipt-check", "finalize"]
    corpus = w(cfg, "calibration", "rp-corpus")
    assert steps["rp-corpus"].argv == [
        PY, "-m", "tools.eval.roleplay_calibration", "build", "--raw", str(env.rp_raw), "--out", corpus,
        "--against", str(env.rp_against), "--tokenizer", str(env.model / "tokenizer.json"), "--chunks", "400",
        "--ctx-size", "512", "--prefix-tokens", "17"]
    assert steps["calibration-render"].argv[steps["calibration-render"].argv.index("--source") + 1] == \
        str(cfg.work("calibration", "rp-corpus", build.RP_SOURCE_NAME))
    assert steps["imatrix"].argv.count("--no-op-offload") == 1  # every llama.cpp IQ3 preset under fit
    tool = str(env.llama_cpp / launcher.exe_name("llama-quantize"))
    assert steps["gguf-quantize"].argv[3:-3][1::2] == list(build.GGUF_TENSOR_TYPES["forum-iq3-16gb"])
    convert = steps["convert"].argv
    assert convert[convert.index("--vocab-weights") + 1] == "q4_g32"
    assert convert[convert.index("--vocab-scale-search") + 1] == "absmax"
    assert convert[convert.index("--mtp-weights") + 1] == "q4_g256"
    assert convert[convert.index("--mtp-head") + 1] == "q4_g256"
    identity = build.build_identity(cfg)
    assert identity["calibration"]["corpus"].startswith("tools.eval.roleplay_calibration")
    assert identity["calibration"]["raw"] == str(env.rp_raw.resolve())
    assert identity["calibration"]["against"] == [str(env.rp_against.resolve())]
    assert identity["assistant_encoding"] == "q4-g256" and identity["vocab_weights"] == "q4_g32"
    assert identity["gguf_recipe"]["allocation"] == "forum-iq3-16gb"
    assert steps["rp-corpus"].outputs == (cfg.work("calibration", "rp-corpus", build.RP_SOURCE_NAME),
                                          cfg.work("calibration", "rp-corpus", "provenance.json"))


def argv_index(argv: list[str], flag: str) -> int:
    return argv.index(flag)


def test_forum_quality_plan_and_encoding_defaults(env):
    cfg = env.config("forum-iq3-16gb-quality")
    steps = plan_by_id(cfg)
    pins = steps["gguf-quantize"].argv[3:-3][1::2]
    assert "attn_q=IQ3_XXS" in pins and "attn_k=IQ3_XXS" in pins and "attn_v=IQ3_S" in pins
    assert r"blk\.(4[0-9]|5[0-9])\.ffn_down=IQ4_XS" in pins
    convert = steps["convert"].argv
    assert "--mtp-weights" not in convert  # the FP8 assistant is the converter default (no extra flags)
    assert steps["imatrix"].argv.count("--no-op-offload") == 1  # every llama.cpp IQ3 preset under fit
    cfg_fp8 = env.config("forum-iq3-16gb")
    assert "--mtp-weights" not in plan_by_id(cfg_fp8)["convert"].argv


def test_forum_builds_require_the_own_roleplay_corpus_and_refuse_public_text(env, capsys):
    argv = [item for item in env.argv("forum-iq3-16gb") if item not in ("--rp-raw", str(env.rp_raw))]
    assert cli.main(argv + ["--dry-run"], probes=FakeProbes()) == 1
    assert "--rp-raw" in capsys.readouterr().err
    assert cli.main(env.argv("forum-iq3-16gb", "--calibration-text", str(env.calibration), "--dry-run"),
                    probes=FakeProbes()) == 1
    assert "--calibration-text" in capsys.readouterr().err
    assert cli.main(env.argv("best-small", "--assistant-encoding", "q4-g32", "--dry-run"), probes=FakeProbes()) == 1
    assert "--assistant-encoding" in capsys.readouterr().err


def test_research_labels_and_evidence_are_surface(env):
    for preset in ("forum-iq3-16gb", "forum-iq3-16gb-quality", "q4q5-mixed-b"):
        assert "research-only" in build.PRESETS[preset].label and "not a default" in build.PRESETS[preset].label
        assert "diode" in build.PRESETS[preset].evidence
    assert build.PRESETS["best-medium"].label == ""


def test_forum_quality_launcher_defaults_to_mtp_off_with_explicit_override(env):
    cfg = env.config("forum-iq3-16gb-quality")
    # The 16 GB quality bundle (build.PROFILE_BUNDLES["16gb"]["quality"]) serves this preset with memory-16gb:
    # its qualified layout is d1-only, so the override launcher starts with --draft-tokens 1.
    builder, runner, _ = make_builder(env, cfg, profile="memory-16gb")
    provenance = cfg.work("calibration", "rp-corpus", "provenance.json")
    base_runner = builder.runner

    def seeded(argv, log_path, run_env, cwd, status):
        code = base_runner(argv, log_path, run_env, cwd, status)
        if code == 0 and "ran rp-corpus" in log_path.read_text():
            provenance.write_text(json.dumps({
                "corpus_id": "ninfer-rp-forum-calibration-v1", "corpus_sha256": "c" * 64,
                "selection": {"seed": "20261130"}, "totals": {"excerpts": 384}}))
        return code

    builder.runner = seeded
    builder.run()
    builder.cleanup()
    names = sorted(path.name for path in env.out.iterdir())
    assert f"serve-{cfg.name}-mtp.cmd" in names
    main = build.parse_launcher(env.out / f"serve-{cfg.name}.cmd")
    assert "--spec" not in main.flags and "--allow-shared-memory" not in main.flags
    override = build.parse_launcher(env.out / f"serve-{cfg.name}-mtp.cmd")
    flags = list(override.flags)
    assert flags[flags.index("--spec") + 1] == "mtp"
    assert flags[flags.index("--draft-tokens") + 1] == "3" and flags[flags.index("--spec-min-p") + 1] == "0.9"
    # The memory-16gb override is staged: an MTP resident start, then MTP off, and only that last resort adds
    # --allow-shared-memory. The parsed command is the resident MTP start, so the flag stays off it.
    assert "--allow-shared-memory" not in flags
    lines = (env.out / f"serve-{cfg.name}-mtp.cmd").read_text(encoding="utf-8").splitlines()
    shared_at = lines.index(":shared_memory")
    assert "--allow-shared-memory" not in " ".join(lines[:shared_at])
    assert "--allow-shared-memory" in " ".join(lines[shared_at:])
    summary = (env.out / "BUILD-SUMMARY.md").read_text()
    assert "MTP override launcher" in summary and "--allow-shared-memory" in summary
    assert "ninfer-rp-forum-calibration-v1" in summary and "Roleplay calibration provenance" in summary
    assert "research-only" in summary
    receipt = json.loads((env.out / f"{cfg.name}.gemma4-build.json").read_text())
    assert receipt["roleplay_calibration"]["corpus_sha256"] == "c" * 64
    assert receipt["launchers"]["mtp_override"].endswith("mtp.cmd")


def test_forum_balanced_build_keeps_the_assistant_enabled(env):
    cfg = env.config("forum-iq3-16gb", assistant_encoding="q4-g32")
    builder, _, _ = make_builder(env, cfg)
    builder.run()
    builder.cleanup()
    plan = build.parse_launcher(env.out / f"serve-{cfg.name}.cmd")
    flags = list(plan.flags)
    assert flags[flags.index("--spec") + 1] == "mtp" and "--allow-shared-memory" not in flags
    assert not any(path.name.endswith("-mtp.cmd") for path in env.out.iterdir())
    assert "research-only" in (env.out / "BUILD-SUMMARY.md").read_text()


def test_mixed_b_runs_two_gptq_passes_and_marks_research(env):
    cfg = env.config("q4q5-mixed-b")
    steps = plan_by_id(cfg)
    assert [step_id for step_id in steps if step_id.startswith("gptq")] == ["gptq", "gptq-check", "gptq-q5", "gptq-q5-check"]
    convert = steps["convert"].argv
    assert convert[convert.index("--q5-unit") + 1] == "gate_up"
    assert convert[convert.index("--q5-unit", convert.index("--q5-unit") + 1) + 1] == "down@20-59"
    assert "--vocab-weights" not in convert
    identity = build.build_identity(cfg)
    assert "assistant_encoding" not in identity and identity["preset"] == "q4q5-mixed-b"


# ---------------------------------------------------------------- bundled recommendations and context refusals


def test_bundles_resolve_to_concrete_combinations_with_measured_anchors():
    balanced = build.resolve_bundle("16gb", "balanced")
    assert balanced["preset"] == "forum-iq3-16gb" and balanced["profile"] == "memory-16gb"
    assert balanced["assistant_encoding"] == "q4-g32" and balanced["resolved_context"] == 32768
    assert build.resolve_bundle("16gb", "context")["assistant_encoding"] == "q4-g256"
    quality = build.resolve_bundle("16gb", "quality")
    assert quality["preset"] == "forum-iq3-16gb-quality" and quality["max_context"] == 38912
    assert build.resolve_bundle("24gb", "context")["preset"] == "best-small"
    assert build.resolve_bundle("32gb", "balanced")["preset"] == "best-medium"
    assert build.resolve_bundle("32gb", "quality")["preset"] == "q4q5-mixed-a"
    assert build.resolve_bundle("24gb", "balanced", 49152)["resolved_context"] == 49152
    assert build.resolve_bundle("16gb", "context", "auto")["resolved_context"] == "auto"  # startup fits, read /v1/models


def test_bundles_refuse_impossible_explicit_contexts_with_the_shortfall():
    for card, bundle, requested in (("16gb", "balanced", 49152), ("16gb", "context", 65536),
                                    ("16gb", "quality", 65536), ("24gb", "quality", 131072),
                                    ("32gb", "context", 262144)):
        with pytest.raises(ValueError) as error:
            build.resolve_bundle(card, bundle, requested)
        assert str(requested) in str(error.value) and "measured anchor" in str(error.value)
    with pytest.raises(ValueError):
        build.resolve_bundle("8gb", "balanced")
    with pytest.raises(ValueError):
        build.resolve_bundle("16gb", "cheapest")


def test_bundle_profiles_construct_and_the_requested_context_is_surfaced(tmp_path):
    """Every bundle resolves to a valid launcher profile; explicit refusals live in the bundle and launcher paths."""
    for card in build.CARD_CLASSES:
        for name in build.BUNDLE_NAMES:
            combo = build.resolve_bundle(card, name)
            profile = launcher.ServeProfile(
                profile=combo["profile"], context=combo["resolved_context"],
                kv_dtype="fp8", logits_dtype="bf16", prefill_chunk="128" if combo["profile"] == "memory-16gb" else None,
            )
            launcher.check_serve_settings(profile)
            flat = [flag for group in launcher.serve_groups(profile, mtp=True, vision=False) for flag in group]
            assert "--kv-dtype" in flat
            if combo["preset"].startswith("forum"):
                assert "--gemma4-key-only-kv" in flat  # key-only stays explicit
    # Existing explicit-context refusals (kept, covered here): below the memory-profile minimum and beyond the
    # artifact position limit.
    with pytest.raises(ValueError):
        launcher.ServeProfile(profile="memory-16gb", context=4096)
    server, artifact = tmp_path / "s.exe", tmp_path / "a.ninfer"
    for path in (server, artifact):
        path.write_bytes(b"x")
    info = launcher.ArtifactInfo(mtp=True, vision=False, max_context=262144)
    with pytest.raises(ValueError, match="position limit"):
        launcher.write_launcher(tmp_path / "x.cmd", artifact, server, launcher.ServeProfile(context=300000),
                                info=info)


def test_help_and_list_presets_surface_the_bundles(env, capsys):
    cli.main(["--list-presets"], probes=FakeProbes())
    out = capsys.readouterr().out
    assert "forum-iq3-16gb" in out and "bundled recommendations" in out and "q4-g256" in out
    assert "research-only" in out


# ---------------------------------------------------------------- iq3-xxs-feedback (the registered X5 recipe)

FEEDBACK_STEP_IDS = ["rp-corpus", "calibration-source", "calibration-render", "hessian-render",
                     "gguf-bf16", "gguf-q8", "imatrix",
                     "feedback-config", "feedback-prepare", "feedback-register", "feedback-baseline",
                     "feedback-capture", "feedback-pack", "convert", "receipt-check", "finalize"]


def test_feedback_preset_plan_is_the_registered_x5_pipeline(env):
    cfg = env.config("iq3-xxs-feedback", calibration_text=None)
    steps = plan_by_id(cfg)
    assert list(steps) == FEEDBACK_STEP_IDS
    tool = str(env.feedback_tooling / build.FEEDBACK_TOOL)
    config = w(cfg, "feedback", "config.json")
    commands = {"feedback-prepare": "prepare", "feedback-baseline": "full-baseline",
                "feedback-capture": "full-feedback", "feedback-pack": "full-pack"}
    for step_id, command in commands.items():
        interpreter = cfg.python if command == "prepare" else str(env.gptq_python)
        assert steps[step_id].argv == [interpreter, tool, command, "--config", config], step_id
        assert steps[step_id].env["PYTHONPATH"] == str(env.llama_source / "gguf-py"), step_id  # the GPTQ env has no gguf
    assert steps["convert"].argv == convert_expected(
        cfg, "--gguf-source", w(cfg, "feedback", "stage1", "feedback-XXS.gguf"))
    assert steps["imatrix"].prune_always == ()  # the Q8_0 copy stays: it is the metadata template
    assert steps["imatrix"].argv.count("--no-op-offload") == 1  # every llama.cpp IQ3 preset under fit
    assert steps["feedback-config"].prune_always == (cfg.work("model-bf16.gguf"),)
    assert steps["feedback-baseline"].prune_always == (cfg.work("feedback", "stage1", "source-BF16.gguf"),)
    assert steps["feedback-pack"].prune_always == (cfg.work("feedback", "stage1", "raw"),
                                                 cfg.work("model-q8_0.gguf"))


def test_feedback_byte_plan_matches_the_registered_x5_container():
    preset = build.PRESETS["iq3-xxs-feedback"]
    trunk = build.allocation_trunk_bytes(build.GGUF_ALLOCATIONS["xxs-feedback"])
    assert trunk == build.FEEDBACK_PROJECTION_BYTES == 11_087_462_400
    assert build.preset_file_bytes(preset) == 13_019_175_940  # the deployed XXS .ninfer bytes, FP8 vocab + assistant
    assert (build.preset_file_bytes(preset, "q4-g32"), build.preset_file_bytes(preset, "q4-g256")) == \
        (12_820_241_412, 12_795_468_804)
    assert build.FEEDBACK_REGISTERED_CONTAINER_BYTES - trunk == 15_808_544  # campaign metadata overhead (observed)
    resolved = build.resolve_allocation(build.GGUF_ALLOCATIONS["xxs-feedback"])
    assert {role for _, role in resolved} == set(build.FEEDBACK_ROLE_TYPES)
    counts: dict[float, int] = {}
    for role, damping in build.FEEDBACK_ROLE_DAMPING.items():
        counts[damping] = counts.get(damping, 0) + sum(1 for _, r in resolved if r == role)
    assert counts == {0.01: 120, 0.03: 230, 0.1: 60}  # the frozen stage1 damping counts


def test_feedback_roleplay_option_swaps_corpus_and_labels_unmeasured_stack(env):
    roleplay = env.config("iq3-xxs-feedback", calibration_text=None, imatrix_corpus="roleplay")
    steps = plan_by_id(roleplay)
    assert list(steps)[:4] == ["rp-corpus", "calibration-render", "hessian-render", "gguf-bf16"]
    assert any("UNMEASURED" in line for line in build.describe_plan(roleplay, build.build_plan(roleplay)))
    assert build.build_identity(roleplay)["imatrix_corpus"] == "roleplay"
    public = env.config("iq3-xxs-feedback", calibration_text=None)
    assert build.build_identity(public)["imatrix_corpus"] == "public"
    assert not any("UNMEASURED" in line for line in build.describe_plan(public, build.build_plan(public)))


def feedback_fixtures(env: Env, cfg: build.BuildConfig) -> None:
    """Fabricate the upstream outputs the feedback config step reads."""
    cfg.work("calibration").mkdir(parents=True, exist_ok=True)
    (cfg.work("calibration", "templated.txt")).write_text("templated body")
    build.write_json(cfg.work("calibration", "hessian.json"),
                     {"source": str(cfg.work("calibration", "rp-corpus", build.RP_SOURCE_NAME)),
                      "prefix_ids": [1, 2, 3], "stride_tokens": 17})
    rp = cfg.work("calibration", "rp-corpus")
    (rp / "data").mkdir(parents=True, exist_ok=True)
    excerpts = [{"id": f"rpc-{index:03d}", "thread_url": f"https://example.test/{index}"} for index in range(40)]
    build.write_json(rp / "provenance.json", {"excerpts": excerpts})
    for record in excerpts:
        (rp / "data" / f"{record['id']}.txt").write_text("thread text")


def test_stage0_gate_is_rebuilt_as_the_campaign_raw_file(env, monkeypatch):
    evidence = env.feedback_tooling / build.FEEDBACK_STAGE0_EVIDENCE
    raw = build.registered_stage0_gate(evidence)
    assert raw == b'{\r\n  "gate": {\r\n    "passed": true\r\n  },\r\n  "note": "caf\\u00e9"\r\n}\r\n'
    cfg = env.config("iq3-xxs-feedback", calibration_text=None)
    feedback_fixtures(env, cfg)
    from tools.eval.roleplay_calibration import corpus
    monkeypatch.setattr(corpus, "build", lambda *args, **kwargs:
                        build.read_json(cfg.work("calibration", "rp-corpus", "provenance.json")))
    monkeypatch.setattr(build, "FEEDBACK_STAGE0_RESULT_SHA256", hashlib.sha256(raw).hexdigest())
    build.write_feedback_config(make_builder(env, cfg)[0])
    assert cfg.work("feedback", "stage0-result.json").read_bytes() == raw  # byte-exact: the tool hashes this file
    evidence.write_text(json.dumps({"stage0_result": {"gate": {"passed": False}, "note": "caf\u00e9"}}))
    with pytest.raises(RuntimeError, match="does not reproduce the frozen sha256"):
        build.write_feedback_config(make_builder(env, cfg)[0])


def test_registered_stage0_gate_matches_the_tooling_checkout_record():
    tooling = os.environ.get(build.FEEDBACK_TOOLING_ENV)
    if not tooling or not (Path(tooling) / build.FEEDBACK_STAGE0_EVIDENCE).is_file():
        pytest.skip(f"{build.FEEDBACK_TOOLING_ENV} names no llama-local-tooling checkout")
    raw = build.registered_stage0_gate(Path(tooling) / build.FEEDBACK_STAGE0_EVIDENCE)
    assert hashlib.sha256(raw).hexdigest() == build.FEEDBACK_STAGE0_RESULT_SHA256


def test_feedback_config_pins_the_frozen_policy_and_registration_inputs(env, monkeypatch):
    cfg = env.config("iq3-xxs-feedback", calibration_text=None)
    feedback_fixtures(env, cfg)
    monkeypatch.setattr(build, "FEEDBACK_STAGE0_RESULT_SHA256", hashlib.sha256(build.registered_stage0_gate(
        env.feedback_tooling / build.FEEDBACK_STAGE0_EVIDENCE)).hexdigest())
    from tools.eval.roleplay_calibration import corpus
    monkeypatch.setattr(corpus, "build", lambda *args, **kwargs:
                        build.read_json(cfg.work("calibration", "rp-corpus", "provenance.json")))
    builder = make_builder(env, cfg)[0]
    build.write_feedback_config(builder)
    config = build.read_json(cfg.work("feedback", "config.json"))
    assert config["hessian_dtype"] == "float64" and config["seed"] == build.FEEDBACK_SEED
    assert config["stage1_directory"] == "stage1" and len(config["prior_thread_records"]) == 2
    assert config["quantizer"].endswith(launcher.exe_name("llama-quantize"))
    assert config["codec_library"].endswith("ggml-base.dll") or config["codec_library"].endswith("libggml-base.so")
    policy = build.read_json(cfg.work("feedback", "stage1-policy.json"))
    assert policy["role_types"] == build.FEEDBACK_ROLE_TYPES
    assert policy["role_damping"] == build.FEEDBACK_ROLE_DAMPING
    assert policy["stage0_result_sha256"] == build.FEEDBACK_STAGE0_RESULT_SHA256
    manifest = build.read_json(cfg.work("feedback", "dev-corpus", "manifest.json"))
    assert len(manifest["streams"]) == 40 and manifest["streams"][0]["path"].endswith("rpc-000.txt")
    metadata = build.read_json(cfg.work("feedback", "calibration-metadata.json"))
    assert metadata["prefix_ids"] == [1, 2, 3] and metadata["stride_tokens"] == 17
    assert Path(metadata["source"]) == cfg.work("calibration", "rp-corpus", build.RP_SOURCE_NAME)
    assert Path(metadata["source"]) != cfg.work("calibration", "templated.txt")
    cfg.work("model-q8_0.gguf").write_bytes(b"q8 template")
    build.register_feedback_amendment(builder)
    amendment = build.read_json(cfg.work("feedback", "implementation-amendment.json"))
    assert amendment["driver_sha256"] == build.sha256_file(env.feedback_tooling / build.FEEDBACK_TOOL)
    assert amendment["solver_sha256"] == build.sha256_file(env.feedback_tooling / build.FEEDBACK_SOLVER)
    assert amendment["active_config_sha256"] == build.sha256_file(cfg.work("feedback", "config.json"))
    assert amendment["metadata_template"] == str(cfg.work("model-q8_0.gguf"))
    assert amendment["additional_input_sha256"] == {str(cfg.work("model-q8_0.gguf")):
                                                    build.sha256_file(cfg.work("model-q8_0.gguf"))}


def test_feedback_receipt_check_enforces_the_same_bytes_facts(env):
    cfg = env.config("iq3-xxs-feedback", calibration_text=None)
    feedback_fixtures(env, cfg)
    stage1 = cfg.work("feedback", "stage1")
    stage1.mkdir(parents=True)
    (stage1 / "stock-XXS.gguf").write_bytes(b"s" * 37)
    build.write_json(stage1 / "feedback.json", {"tensors": [{"t": index} for index in range(410)],
                                                "encoded_bytes": build.FEEDBACK_PROJECTION_BYTES})
    build.write_json(stage1 / "candidate.json", {"sha256": "c" * 64, "bytes": 37, "stock_sha256": "s" * 64,
                                                 "projections": 410, "same_types_shapes_bytes": True,
                                                 "encoded_bytes": build.FEEDBACK_PROJECTION_BYTES})
    build.write_json(cfg.work("feedback", "stage1-policy.json"),
                     {"role_types": build.FEEDBACK_ROLE_TYPES, "role_damping": build.FEEDBACK_ROLE_DAMPING})
    builder = make_builder(env, cfg)[0]
    planned = build.preset_file_bytes(cfg.preset)
    build.check_feedback_receipt(builder, planned)  # the registered facts pass
    feedback = build.read_json(stage1 / "feedback.json")
    feedback["encoded_bytes"] += 1
    build.write_json(stage1 / "feedback.json", feedback)
    with pytest.raises(RuntimeError, match="same-bytes"):
        build.check_feedback_receipt(builder, planned)
    build.write_json(stage1 / "feedback.json", {"tensors": [{"t": index} for index in range(410)],
                                                "encoded_bytes": build.FEEDBACK_PROJECTION_BYTES})
    with pytest.raises(RuntimeError, match="preset plan"):
        build.check_feedback_receipt(builder, planned - 1)
    candidate = build.read_json(stage1 / "candidate.json")
    candidate["same_types_shapes_bytes"] = False
    build.write_json(stage1 / "candidate.json", candidate)
    with pytest.raises(RuntimeError, match="byte-identical"):
        build.check_feedback_receipt(builder, planned)


class FeedbackRunner(FakeRunner):
    """FakeRunner plus the JSON receipts the feedback steps and finalize read back."""

    def __call__(self, argv, log_path, env_, cwd, status):
        step = self.by_argv[tuple(argv)]
        code = super().__call__(argv, log_path, env_, cwd, status)
        cfg = self.cfg
        if step.id in ("feedback-capture", "feedback-pack"):
            amendment = build.read_json(cfg.work("feedback", "implementation-amendment.json"))
            for path, digest in amendment["additional_input_sha256"].items():
                assert build.sha256_file(Path(path)) == digest
        if step.id in ("calibration-render", "hessian-render"):
            build.write_json(step.outputs[1], {"prefix_ids": [1, 2, 3], "stride_tokens": 17,
                                               "source": argv[argv.index("--source") + 1]})
        elif step.id == "rp-corpus":
            build.write_json(step.outputs[1], {"excerpts": [
                {"id": f"rpc-{index:03d}", "thread_url": f"https://example.test/{index}"} for index in range(40)]})
        elif step.id == "feedback-prepare":
            build.write_json(cfg.work("feedback", "registration.json"), {
                "config": build.read_json(cfg.work("feedback", "config.json")),
                "input_sha256": {str(cfg.work("imatrix.gguf")): "i" * 64},
            })
        elif step.id == "feedback-capture":
            build.write_json(cfg.work("feedback", "stage1", "feedback.json"),
                             {"tensors": [{"t": index} for index in range(410)],
                              "encoded_bytes": build.FEEDBACK_PROJECTION_BYTES})
        elif step.id == "feedback-pack":
            stock = cfg.work("feedback", "stage1", "stock-XXS.gguf")
            build.write_json(cfg.work("feedback", "stage1", "candidate.json"),
                             {"sha256": "c" * 64, "bytes": stock.stat().st_size, "stock_sha256": "s" * 64,
                              "projections": 410, "same_types_shapes_bytes": True,
                              "encoded_bytes": build.FEEDBACK_PROJECTION_BYTES})
        return code


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("corpus", ["public", "roleplay"])
def test_feedback_imatrix_and_hessian_inputs_remain_independent(env, explicit, corpus):
    if explicit and corpus == "roleplay":
        with pytest.raises(ValueError, match="--calibration-text"):
            cli.resolve_config(cli.build_parser().parse_args(env.argv(
                "iq3-xxs-feedback", "--imatrix-corpus", corpus,
                "--calibration-text", str(env.calibration))))
        return
    cfg = env.config("iq3-xxs-feedback", imatrix_corpus=corpus,
                     calibration_text=env.calibration if explicit else None)
    steps = plan_by_id(cfg)
    imatrix_argv, hessian_argv = steps["calibration-render"].argv, steps["hessian-render"].argv
    assert steps["imatrix"].argv.count("--no-op-offload") == 1  # every llama.cpp IQ3 preset under fit
    imatrix_source = Path(imatrix_argv[imatrix_argv.index("--source") + 1])
    hessian_source = Path(hessian_argv[hessian_argv.index("--source") + 1])
    assert hessian_source == cfg.work("calibration", "rp-corpus", build.RP_SOURCE_NAME)
    assert imatrix_source == (hessian_source if corpus == "roleplay" else
                              env.calibration if explicit else cfg.work("calibration", "source.txt"))


def test_feedback_rp_step_never_removes_explicit_shared_calibration(env):
    cfg = env.config("iq3-xxs-feedback")
    original = env.calibration.read_bytes()
    step = plan_by_id(cfg)["rp-corpus"]
    runner = FakeRunner(cfg, [step])
    builder = build.Builder(cfg, [step], build.build_identity(cfg), serve_settings(env),
                            runner=runner, out=lambda message: None)
    builder.open_work_dir()
    builder.run_step(1, step)
    assert env.calibration.read_bytes() == original
    assert cfg.work("calibration", "rp-corpus", build.RP_SOURCE_NAME).is_file()
    assert cfg.work("calibration", "rp-corpus", "provenance.json").is_file()


def test_feedback_build_end_to_end_records_the_provenance(env, monkeypatch):
    cfg = env.config("iq3-xxs-feedback", name="m-feedback",
                     work_dir=env.out / "work-fb", python=sys.executable)
    monkeypatch.setattr(build, "FEEDBACK_STAGE0_RESULT_SHA256", hashlib.sha256(build.registered_stage0_gate(
        env.feedback_tooling / build.FEEDBACK_STAGE0_EVIDENCE)).hexdigest())
    from tools.eval.roleplay_calibration import corpus
    monkeypatch.setattr(corpus, "build", lambda *args, **kwargs:
                        build.read_json(cfg.work("calibration", "rp-corpus", "provenance.json")))
    recorded: list[int] = []
    monkeypatch.setattr(build, "check_feedback_receipt", lambda builder, size: recorded.append(size))
    steps = build.build_plan(cfg)
    runner = FeedbackRunner(cfg, steps)
    builder = build.Builder(cfg, steps, build.build_identity(cfg), serve_settings(env), server_exe=env.server,
                            runner=runner, out=lambda message: None, disk_free=lambda path: 10**13,
                            artifact_info=launcher.ArtifactInfo(True, False, 262144))
    builder.run()
    # runner.calls records argv steps only; the call steps ran as callables
    assert runner.calls == [step for step in FEEDBACK_STEP_IDS
                            if step not in ("calibration-source", "feedback-config", "feedback-register",
                                            "receipt-check", "finalize")]
    assert recorded == [14]  # the fake artifact's size; the planned-bytes guard itself is covered above
    receipt = build.read_json(env.out / "m-feedback.gemma4-build.json")
    assert receipt["preset"]["feedback"] is True and receipt["hessian_feedback"]["imatrix_corpus"] == "public"
    hessian = receipt["hessian_feedback"]
    assert hessian["role_damping"] == build.FEEDBACK_ROLE_DAMPING
    assert hessian["tool_sha256"] == build.sha256_file(env.feedback_tooling / build.FEEDBACK_TOOL)
    assert hessian["imatrix_sha256"] == "i" * 64
    assert hessian["projection_bytes"] == build.FEEDBACK_PROJECTION_BYTES
    assert hessian["registered_container_bytes"] == build.FEEDBACK_REGISTERED_CONTAINER_BYTES
    assert receipt["imatrix_placement"] == "fit"
    summary = (env.out / "BUILD-SUMMARY.md").read_text()
    assert "Hessian-feedback provenance" in summary and "research-only" in summary
    profile = build.parse_launcher(env.out / "serve-m-feedback.cmd")
    assert (profile.draft_tokens, profile.spec_min_p) == ("3", "0.9")  # dense MTP adaptive default


def test_feedback_defaults_auto_context_and_is_labelled(env, capsys):
    args = cli.build_parser().parse_args(env.argv("iq3-xxs-feedback"))
    cfg, serve, _ = cli.resolve_config(args)
    assert serve.context == "auto"  # mixed-A-style auto context with the default profile
    assert cfg.imatrix_corpus == "public" and cfg.feedback_tooling == env.feedback_tooling
    assert cli.main(["--list-presets"], probes=FakeProbes()) == 0
    out = capsys.readouterr().out
    assert "iq3-xxs-feedback" in out and "measured on the diode finetune at XXS bytes" in out
    assert "UNMEASURED" in cli.build_parser().format_help()  # the epilog names the roleplay option's unmeasured stack
    args = cli.build_parser().parse_args(env.argv("iq3-xxs-feedback", "--imatrix-corpus", "roleplay"))
    cfg, _, _ = cli.resolve_config(args)
    assert cfg.imatrix_corpus == "roleplay"
    assert build.PRESETS["iq3-xxs-feedback"].label in cli.preset_table()


def test_feedback_argument_mistakes_are_refused(env, capsys):
    assert cli.main(env.argv("best-small", "--imatrix-corpus", "roleplay"), probes=FakeProbes()) == 1
    assert "apply to iq3-xxs-feedback" in capsys.readouterr().err
    assert cli.main(env.argv("best-small", "--feedback-tooling", str(env.feedback_tooling)),
                    probes=FakeProbes()) == 1
    assert "apply to iq3-xxs-feedback" in capsys.readouterr().err
    argv = env.argv("iq3-xxs-feedback")
    without_tooling = argv[:argv.index("--feedback-tooling")]
    assert cli.main(without_tooling, probes=FakeProbes()) == 1
    assert "INFERNIX_FEEDBACK_TOOLING" in capsys.readouterr().err
    assert cli.main(env.argv("iq3-xs", "--rp-raw", str(env.rp_raw)), probes=FakeProbes()) == 1  # untouched presets


def test_feedback_preflight_names_missing_tooling(env):
    cfg = env.config("iq3-xxs-feedback", calibration_text=None, feedback_tooling=None)
    report = preflight(env, cfg)
    tooling = finding(report, "research tooling")
    assert tooling.level == "fail" and tooling.detail == "no checkout given"
    cfg = env.config("iq3-xxs-feedback", calibration_text=None)
    report = preflight(env, cfg)
    assert finding(report, "research tooling").level == "ok"
    assert finding(report, "research Python").level == "ok"
    assert finding(report, "ggml library").level == "ok"
    tight = FakeProbes(ram=(40 * 2**30, 20 * 2**30))
    assert finding(preflight(env, cfg, tight), "feedback RAM").level == "warn"


# ---------------------------------------------------------------- shared inputs: ownership, verification, self-heal


def tree_hashes(*roots: Path) -> dict[str, str]:
    """SHA-256 of every file under the given files and directories."""
    found: dict[str, str] = {}
    for root in roots:
        files = [root] if root.is_file() else sorted(path for path in root.rglob("*") if path.is_file())
        found.update({str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files})
    return found


def explicit_inputs(env: Env) -> tuple[Path, ...]:
    return (env.calibration, env.rp_raw, env.rp_against, env.model, env.assistant, env.feedback_tooling, env.llama_cpp,
            env.llama_source, env.gptq_python, env.perplexity)


def run_whole_plan(env: Env, monkeypatch, cfg: build.BuildConfig) -> build.Builder:
    """Run every step of the preset's real plan against fake children, including the feedback chain."""
    if cfg.preset.feedback:
        monkeypatch.setattr(build, "FEEDBACK_STAGE0_RESULT_SHA256", hashlib.sha256(build.registered_stage0_gate(
            env.feedback_tooling / build.FEEDBACK_STAGE0_EVIDENCE)).hexdigest())
        from tools.eval.roleplay_calibration import corpus
        monkeypatch.setattr(corpus, "build", lambda *args, **kwargs:
                            build.read_json(cfg.work("calibration", "rp-corpus", "provenance.json")))
        monkeypatch.setattr(build, "check_feedback_receipt", lambda builder, size: None)
    steps = build.build_plan(cfg)
    runner = FeedbackRunner(cfg, steps) if cfg.preset.feedback else FakeRunner(cfg, steps)
    builder = build.Builder(cfg, steps, build.build_identity(cfg), serve_settings(env), server_exe=env.server,
                            runner=runner, out=lambda message: None, disk_free=lambda path: 10**13,
                            artifact_info=launcher.ArtifactInfo(True, False, 262144))
    builder.run()
    return builder


@pytest.mark.parametrize("explicit_text", [True, False])
@pytest.mark.parametrize("preset", list(build.PRESETS))
def test_no_step_of_any_preset_removes_or_rewrites_an_explicit_or_cached_shared_input(env, monkeypatch, preset,
                                                                                      explicit_text):
    """Every input the user names (calibration text, raw forum files, evaluation texts, model, assistant, tooling,
    llama.cpp, interpreters) is byte-identical after the whole plan; the builder-owned cache is the only thing it replaces."""
    pinned = b"pinned public text"
    monkeypatch.setattr(build, "CALIBRATION_TEXT_SHA256", hashlib.sha256(pinned).hexdigest())

    def fake_fetch(builder):
        folder = builder.cfg.work("calibration")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "source.txt").write_bytes(pinned)

    monkeypatch.setattr(build, "fetch_calibration", fake_fetch)
    cfg = env.config(preset, calibration_text=env.calibration if explicit_text else None)
    before = tree_hashes(*explicit_inputs(env))
    builder = run_whole_plan(env, monkeypatch, cfg)
    assert tree_hashes(*explicit_inputs(env)) == before
    assert not list(env.rp_raw.glob("*.rejected-*"))
    assert builder.cleanup() is True
    assert tree_hashes(*explicit_inputs(env)) == before


def test_a_plan_that_would_own_an_explicit_input_is_refused_before_anything_is_written(env):
    cfg = env.config("iq3-xs", work_dir=env.rp_raw / "work")  # the work dir sits inside an explicit input directory
    before = tree_hashes(env.rp_raw)
    builder, runner, _ = make_builder(env, cfg)
    with pytest.raises(build.BuildError, match="explicit input"):
        builder.run()
    assert runner.calls == [] and tree_hashes(env.rp_raw) == before and not cfg.work_dir.exists()

    hostile = build.Step("hostile", "writes where the user's calibration text lives", 1, argv=["tool"],
                         outputs=(env.calibration,))
    cfg = env.config("iq3-xs")
    builder = build.Builder(cfg, [hostile], build.build_identity(cfg), serve_settings(env), runner=lambda *args: 0,
                            out=lambda message: None)
    with pytest.raises(build.BuildError, match="never removes or rewrites its inputs"):
        builder.run()
    assert env.calibration.read_text() == "public text"
    prune = build.Step("prune", "removes the raw directory", 1, call=lambda builder: None, prune_always=(env.rp_raw,))
    builder = build.Builder(cfg, [prune], build.build_identity(cfg), serve_settings(env), out=lambda message: None)
    with pytest.raises(build.BuildError, match="explicit input"):
        builder.run()
    assert (env.rp_raw / "forum-0.parquet").is_file()


def test_a_damaged_cached_public_text_is_regenerated_from_its_pin_on_resume(env, monkeypatch):
    pinned = b"pinned public text"
    monkeypatch.setattr(build, "CALIBRATION_TEXT_SHA256", hashlib.sha256(pinned).hexdigest())
    fetched: list[int] = []

    def fake_fetch(builder):
        fetched.append(1)
        folder = builder.cfg.work("calibration")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "source.txt").write_bytes(pinned)

    monkeypatch.setattr(build, "fetch_calibration", fake_fetch)
    cfg = env.config("best-small", calibration_text=None)
    first, _, _ = make_builder(env, cfg)
    first.run()
    source = cfg.work("calibration", "source.txt")
    assert fetched == [1] and source.read_bytes() == pinned
    second, _, _ = make_builder(env, cfg)
    second.run()
    assert fetched == [1]  # an intact cache is verified and reused
    source.write_bytes(b"bit rot")
    third, _, _ = make_builder(env, cfg)
    third.run()
    assert fetched == [1, 1] and source.read_bytes() == pinned  # the wrong cache is rebuilt from the pin


def test_a_wrong_cached_calibration_parquet_is_kept_aside_and_downloaded_again(env, monkeypatch):
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    from types import SimpleNamespace
    sample = env.root / "pinned.parquet"
    pq.write_table(pa.table({"content": ["one", "two"]}), sample)
    expected = build.export_author_text(sample, env.root / "expected.txt", expected_sha256=None)
    monkeypatch.setattr(build, "CALIBRATION_PARQUET_SHA256", hashlib.sha256(sample.read_bytes()).hexdigest())
    monkeypatch.setattr(build, "CALIBRATION_TEXT_SHA256", expected)
    monkeypatch.setattr(build.urllib.request, "urlopen", lambda request, timeout: FakeResponse(sample.read_bytes()))
    cfg = env.config("best-small", calibration_text=None)
    folder = cfg.work("calibration")
    folder.mkdir(parents=True)
    (folder / build.CALIBRATION_FILE).write_bytes(b"partial download")
    messages: list[str] = []
    build.fetch_calibration(SimpleNamespace(cfg=cfg, log=messages.append))
    assert hashlib.sha256((folder / "source.txt").read_bytes()).hexdigest() == expected
    assert [path.read_bytes() for path in folder.glob(build.CALIBRATION_FILE + ".rejected-*")] == [b"partial download"]
    assert any("kept as" in message for message in messages)


def test_every_start_rehydrates_pinned_raw_files_records_every_input_and_labels_the_receipt(env, monkeypatch):
    payloads = {source.filename: f"forum parquet {index}".encode() for index, source in enumerate(env.forum_sources)}
    (env.rp_raw / env.forum_sources[0].filename).unlink()
    (env.rp_raw / env.forum_sources[1].filename).write_bytes(b"bit rot")

    def urlopen(request, *args, **kwargs):
        url = request if isinstance(request, str) else request.full_url
        return FakeResponse(payloads[url.rsplit("/", 1)[1]])

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    cfg = env.config("forum-iq3-16gb")
    builder, _, _ = make_builder(env, cfg)
    builder.run()
    record = build.read_json(cfg.work("inputs-manifest.json"))
    assert [item["state"] for item in record["forum_raw"]] == ["rehydrated", "rehydrated"]
    assert [path.read_bytes() for path in env.rp_raw.glob("*.rejected-*")] == [b"bit rot"]
    assert {item["path"] for item in record["against"]} == {str(env.rp_against)}
    assert record["manifest_sha256"] == build.sha256_file(inputs.MANIFEST_FILE)
    receipt = json.loads((env.out / f"{cfg.name}.gemma4-build.json").read_text())
    assert receipt["shared_inputs"]["forum_raw"] == record["forum_raw"]
    summary = (env.out / "BUILD-SUMMARY.md").read_text()
    assert "Shared calibration and evaluation inputs" in summary and "2 restored from the pinned revision" in summary


def test_resume_refuses_an_evaluation_text_that_changed_after_the_corpus_was_drawn(env):
    cfg = env.config("forum-iq3-16gb")
    first, _, _ = make_builder(env, cfg, fail={"imatrix"})
    with pytest.raises(build.BuildError):
        first.run()
    original = env.rp_against.read_text()
    env.rp_against.write_text("edited after the draw")
    again, runner, _ = make_builder(env, cfg)
    with pytest.raises(build.BuildError, match="evaluation text changed"):
        again.run()
    assert runner.calls == []
    env.rp_against.write_text(original)
    resumed, runner, _ = make_builder(env, cfg)
    resumed.run()
    assert "imatrix" in runner.calls


def test_preflight_classifies_the_calibration_text_and_the_cached_forum_files_without_writing(env, monkeypatch):
    item = finding(preflight(env, env.config("best-small", calibration_text=env.root / "gone.txt")), "calibration text")
    assert item.level == "fail" and "fetch --public-calibration" in item.action
    custom = finding(preflight(env, env.config("best-small")), "calibration text")
    assert custom.level == "warn" and "custom text" in custom.detail and "never modified" in custom.detail
    monkeypatch.setattr(build, "CALIBRATION_TEXT_SHA256", hashlib.sha256(env.calibration.read_bytes()).hexdigest())
    assert finding(preflight(env, env.config("best-small")), "calibration text").level == "ok"

    cfg = env.config("forum-iq3-16gb")
    assert finding(preflight(env, cfg), "raw forum files").level == "ok"
    damaged = env.rp_raw / env.forum_sources[0].filename
    damaged.write_bytes(b"bit rot")
    (env.rp_raw / env.forum_sources[1].filename).unlink()
    before = tree_hashes(env.rp_raw)
    raw = finding(preflight(env, cfg), "raw forum files")
    assert raw.level == "warn" and "(wrong)" in raw.detail and "(missing)" in raw.detail
    assert "rejected" in raw.action and "fetch --rp-raw" in raw.action
    assert tree_hashes(env.rp_raw) == before  # preflight reads only
    assert finding(preflight(env, cfg), "evaluation texts").level == "ok"
    gone = env.config("forum-iq3-16gb", rp_against=(env.root / "gone",))
    assert finding(preflight(env, gone), "evaluation texts").level == "fail"


# ---------------------------------------------------------------- estimates and small-card messaging


def card(free_mib: int, total_mib: int) -> checks.GpuInfo:
    return checks.GpuInfo("NVIDIA test card", total_mib, free_mib, "12.0")


def test_the_imatrix_placement_model_follows_the_measured_card_and_degrades_on_smaller_cards():
    measured = estimates.imatrix_plan(estimates.MEASURED_FREE_MIB)
    assert measured.fit_layers == 54 and measured.on_measured_budget and not measured.all_resident
    assert measured.spill_mib == estimates.IMATRIX_ALL_MIB - estimates.MEASURED_FREE_MIB
    assert measured.builder_seconds_per_pass == estimates.IMATRIX_SPILL_SECONDS
    plans = [estimates.imatrix_plan(free) for free in (30_991, 22_500, 14_800, 6_000)]
    assert [plan.spill_mib for plan in plans] == sorted(plan.spill_mib for plan in plans)
    assert [plan.fit_layers for plan in plans] == sorted((plan.fit_layers for plan in plans), reverse=True)
    assert [plan.fit_seconds_per_pass for plan in plans] == sorted(plan.fit_seconds_per_pass for plan in plans)
    assert all(not plan.on_measured_budget for plan in plans[1:])
    big = estimates.imatrix_plan(40_000)
    assert big.all_resident and big.spill_mib == 0 and big.builder_seconds_per_pass[0] == big.builder_seconds_per_pass[1]
    assert estimates.imatrix_plan(0).fit_layers == 0


def test_the_imatrix_preflight_says_when_the_legacy_pass_spills_and_what_that_costs(env):
    cfg = env.config("iq3-xxs", imatrix_placement="legacy")
    big = finding(preflight(env, cfg, FakeProbes(gpu=card(46_000, 49_140))), "imatrix GPU memory")
    assert big.level == "ok" and "every layer stays resident" in big.detail
    for free, total, measured in ((30_991, 32_607, True), (22_500, 24_564, False), (14_800, 16_303, False)):
        item = finding(preflight(env, cfg, FakeProbes(gpu=card(free, total))), "imatrix GPU memory")
        assert item.level == "warn" and "--gpu-layers 999" in item.detail and "overflow" in item.detail
        assert "18.7 s/pass" in item.detail and "83.6 s/pass" in item.detail and "numerically different imatrix" in item.detail
        assert ("[INFERENCE for your card]" in item.detail) is (not measured)
        assert "larger overflow" in item.detail and "fit default since 2026-11-29" in item.detail
        assert "record it as `default`" in item.detail
    low_ram = FakeProbes(gpu=card(14_800, 16_303), ram=(64 * 2**30, 12 * 2**30))
    ram = finding(preflight(env, cfg, low_ram), "imatrix RAM")
    assert ram.level == "warn" and "33-36 GiB" in ram.detail and "[INFERENCE" in ram.action
    assert not any(item.what == "imatrix RAM" for item in preflight(env, cfg, FakeProbes()).findings)
    assert not any(item.what == "imatrix GPU memory" for item in preflight(env, env.config("best-small")).findings)


def test_the_plan_prints_time_vram_ram_and_disk_per_step_and_the_card_specific_cost(env, capsys):
    sixteen = FakeProbes(gpu=card(14_800, 16_303))
    assert cli.main(env.argv("iq3-xxs-feedback", "--dry-run"), probes=sixteen) == 0
    out = capsys.readouterr().out
    assert "Work drive  up to 102 GB" in out and "disk 102.3 GB held" in out
    assert "VRAM 32.6 GiB; RAM ~36 GiB" in out and "this GPU:" in out and "Estimate    about " in out
    assert "needs: disk 35.2 GB held" in out  # the feedback preset keeps its stock container at convert
    assert cli.main(env.argv("iq3-xs", "--dry-run"), probes=FakeProbes(gpu=card(46_000, 49_140))) == 0
    out = capsys.readouterr().out
    assert "needs: disk 24.1 GB held" in out and "Work drive  up to 95 GB" in out
    assert "this GPU:" in out and "every layer stays resident" in out  # the fit default always sizes the card
    assert cli.main(env.argv("best-small", "--dry-run"), probes=FakeProbes()) == 0
    assert "needs:" not in capsys.readouterr().out  # GPTQ presets have no measured resource table


def test_the_work_drive_floors_cover_the_measured_peak_of_every_gguf_preset(env):
    for name, preset in build.PRESETS.items():
        if preset.method != "gguf":
            continue
        steps = [step.id for step in build.build_plan(env.config(name))]
        peak = estimates.peak_disk_gb(steps, feedback=preset.feedback)
        assert peak <= preset.work_hard_gb <= peak * 1.15, name
    feedback = estimates.peak_disk_gb([step.id for step in build.build_plan(env.config("iq3-xxs-feedback"))], feedback=True)
    assert abs(feedback - 102.3) < 0.1  # baseline: Q8_0 + projection BF16 GGUF + stock container (free-space minimum 450.4 GB)
    low_disk = preflight(env, env.config("iq3-xxs-feedback"), FakeProbes(disk=100e9))
    assert finding(low_disk, "disk, work dir and output (same drive)").level == "fail"


def test_the_cli_accepts_the_imatrix_placement_only_for_the_llama_cpp_presets(env, capsys):
    assert cli.main(env.argv("best-small", "--imatrix-placement", "fit", "--dry-run"), probes=FakeProbes()) == 1
    assert "applies to the IQ3 presets" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(env.argv("iq3-xxs", "--imatrix-placement", "spill", "--dry-run"), probes=FakeProbes())
    capsys.readouterr()
    assert cli.main(env.argv("iq3-xxs", "--imatrix-placement", "legacy", "--dry-run"), probes=FakeProbes()) == 0
    assert cli.main(env.argv("iq3-xxs", "--imatrix-placement", "default", "--dry-run"), probes=FakeProbes()) == 0  # old name


def test_dry_run_prints_both_imatrix_placements_with_their_own_estimates(env, capsys):
    measured = FakeProbes(gpu=card(30_991, 32_607))
    assert cli.main(env.argv("iq3-xxs-feedback", "--dry-run"), probes=measured) == 0  # the fit default since 2026-11-29
    fit_out = capsys.readouterr().out
    assert cli.main(env.argv("iq3-xxs-feedback", "--imatrix-placement", "legacy", "--dry-run"), probes=measured) == 0
    legacy_out = capsys.readouterr().out
    flat = lambda text: " ".join(text.split())  # noqa: E731 - the plan wraps long findings
    commands = lambda text: [line for line in text.splitlines() if "llama-imatrix" in line and "--chunks" in line]  # noqa: E731
    assert len(commands(fit_out)) == len(commands(legacy_out)) == 1
    assert "--gpu-layers 999" in commands(legacy_out)[0] and "--gpu-layers" not in commands(fit_out)[0]
    assert "Placement   imatrix fit: the default since 2026-11-29" in fit_out
    assert "Placement   imatrix legacy: the pre-2026-11-29 recipe" in legacy_out
    assert re.search(r"imatrix\s+~31-139 min", legacy_out) and re.search(r"imatrix\s+~11 min", fit_out)
    assert "18.7 s/pass" in flat(legacy_out) and "fit default since 2026-11-29" in flat(legacy_out)
    assert "about 54 of 61 layers stay resident" in flat(fit_out) and "6.6 s/pass, 11 min" in flat(fit_out)
    assert "numerically different imatrix" in flat(fit_out) and "(measured)" in flat(fit_out)
    assert "Dry run: nothing was written." in fit_out and "[FAIL]" not in fit_out


def test_the_fit_preflight_says_what_llama_cpp_places_and_labels_other_cards_as_inference(env):
    cfg = env.config("iq3-xxs")  # the fit default since 2026-11-29
    measured = finding(preflight(env, cfg, FakeProbes(gpu=card(30_991, 32_607))), "imatrix GPU memory")
    assert measured.level == "ok" and "Expect about 6.6 s/pass, 11 min" in measured.detail and "(measured)" in measured.detail
    assert "different imatrix than the legacy full-offload recipe" in measured.detail and "No overflow is requested" in measured.detail
    small = finding(preflight(env, cfg, FakeProbes(gpu=card(14_800, 16_303))), "imatrix GPU memory")
    assert small.level == "warn" and "[INFERENCE for your card]" in small.detail and "about 23 of 61 layers" in small.detail
    big = finding(preflight(env, cfg, FakeProbes(gpu=card(46_000, 49_140))), "imatrix GPU memory")
    assert big.level == "ok" and "every layer stays resident" in big.detail and "[INFERENCE: all layers resident" in big.detail
    legacy = finding(preflight(env, env.config("iq3-xxs", imatrix_placement="legacy"),
                              FakeProbes(gpu=card(30_991, 32_607))), "imatrix GPU memory")
    assert legacy.level == "warn" and "overflow" in legacy.detail and "Expect about" not in legacy.detail
    plan = estimates.imatrix_plan(30_991)
    assert estimates.imatrix_seconds_per_pass(plan, "fit") == (plan.fit_seconds_per_pass,) * 2
    assert estimates.imatrix_seconds_per_pass(plan, "legacy") == estimates.IMATRIX_SPILL_SECONDS
    assert estimates.imatrix_seconds_per_pass(plan, "default") == estimates.IMATRIX_SPILL_SECONDS  # the old value too


@pytest.mark.parametrize("depth", [None, "2"])
def test_fixed_d2_profile_refuses_spec_min_p_before_the_missing_depth_hint(depth):
    kwargs = {"draft_tokens": depth} if depth else {}
    with pytest.raises(ValueError, match=r"unsupported on dc26b-16gb.*fixed d2.*adaptive pairs are unsupported"):
        launcher.ServeProfile(profile="dc26b-16gb", spec_min_p="0.9", **kwargs)
