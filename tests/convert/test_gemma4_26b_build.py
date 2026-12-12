"""`python -m tools.convert.gemma4_26b_build`: the one-command 26B-A4B builder's orchestration contract.

Deterministic tiny fixtures only: the plan's ordered stages and their exact child commands, the
calibration-input refusals, the foreign-capture refusal, resume after an interrupted stage, the
failed-stage behaviour, the source-protection and no-clobber rules, and the RTN route. No stage runs
for real here; the runner is replaced.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.convert import gemma4_26b_build as b26
from tools.convert.gemma4_26b_build import (
    Build26Config,
    Builder26,
    build_identity,
    build_plan,
    build26_parser,
    resolve_config,
    verify_capture_identity,
)
from tools.convert.gemma4_build import BuildError


# ---------------------------------------------------------------- fixtures


def moe_config(layers: int = 30) -> dict:
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "enable_moe_block": True, "num_hidden_layers": layers, "num_experts": 128,
            "hidden_size": 2816, "moe_intermediate_size": 704, "vocab_size": 8,
        },
    }


def make_model(path: Path, *, layers: int = 30, moe: bool = True) -> Path:
    path.mkdir(parents=True)
    config = moe_config(layers)
    if not moe:
        config["text_config"]["enable_moe_block"] = False
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors"}}),
        encoding="utf-8")
    (path / "model-00001.safetensors").write_bytes(b"\0\0")
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    return path


def make_assistant(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(
        {"architectures": ["Gemma4AssistantForCausalLM"], "backbone_hidden_size": 2816}), encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"x")
    return path


def make_args(tmp_path: Path, **over) -> object:
    model = over.pop("model", None) or make_model(tmp_path / "26b 樹木")
    argv = ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp", "--yes"]
    argv += over.pop("extra", [])
    if "--calibration-text" not in argv and "--rtn" not in argv:
        argv += ["--calibration-text", str(tmp_path / "calib.txt")]
        (tmp_path / "calib.txt").write_text("calibration text\n", encoding="utf-8")
    return build26_parser().parse_args(argv)


def cfg_for(tmp_path: Path, **over) -> Build26Config:
    args = make_args(tmp_path, **over)
    cfg, _ = resolve_config(args)
    return cfg


# ---------------------------------------------------------------- plan


def test_the_fresh_calibrated_plan_runs_the_supported_chain_in_order(tmp_path):
    cfg = cfg_for(tmp_path)
    steps = build_plan(cfg)
    ids = [step.id for step in steps]
    assert ids == ["make-calib", "tree", "capture", "capture-verify", "classes", "producer-proof", "solve",
                   "convert", "stock", "postcheck", "receipt-check", "verify", "finalize"]
    by_id = {step.id: step for step in steps}
    capture = by_id["capture"].argv
    assert capture[:4] == [str(cfg.gptq_python), "-m", "tools.gptq.wholemodel_capture", "capture"]
    assert "--calib-text" in capture and str(cfg.calibration_text) in capture
    solve = by_id["solve"].argv
    assert solve[:3] == [str(cfg.gptq_python), "-m", "tools.gptq.wholemodel_solve"]
    assert "--tree" in solve
    assert "--layers" in solve and solve[solve.index("--layers") + 1] == "0-29"
    convert = by_id["convert"].argv
    assert convert[:3] == [cfg.python, "-m", "tools.convert.gemma4_26b"]
    assert str(cfg.model) in convert and str(cfg.artifact) in convert
    assert "--expert-bank-dir" in convert
    bank_dir = convert[convert.index("--expert-bank-dir") + 1]
    assert bank_dir == str(cfg.work("banks", "routed"))
    assert "--expert-arm" in convert and convert[convert.index("--expert-arm") + 1] == "routed"
    assert "--no-mtp" in convert
    postcheck = by_id["postcheck"].argv
    assert postcheck[:3] == [cfg.python, "-m", "tools.gptq.wholemodel_postcheck"]
    assert postcheck[postcheck.index("--stock") + 1] == str(cfg.work("stock") / f"{cfg.name}-stock.ninfer")
    assert postcheck[postcheck.index("--routed") + 1] == str(cfg.artifact)
    verify = by_id["verify"].argv
    assert verify[:3] == [cfg.python, "-m", "tools.convert.gemma4_q4"]
    assert "verify" in verify
    assert verify[verify.index("--artifact") + 1] == str(cfg.artifact)


def test_the_rtn_plan_skips_calibration_and_the_postcheck(tmp_path):
    cfg = cfg_for(tmp_path, extra=["--rtn"])
    steps = build_plan(cfg)
    ids = [step.id for step in steps]
    assert ids == ["convert", "receipt-check", "verify", "finalize"]
    convert = steps[0].argv
    assert "--expert-bank-dir" not in convert and "--expert-arm" not in convert
    assert "--no-mtp" in convert


def test_the_cached_capture_plan_reuses_the_directory_and_still_verifies(tmp_path):
    capture = tmp_path / "cache"
    capture.mkdir()
    (capture / "capture-receipt.json").write_text(json.dumps({"complete": True}), encoding="utf-8")
    cfg = cfg_for(tmp_path, extra=["--capture-dir", str(capture)])
    steps = build_plan(cfg)
    ids = [step.id for step in steps]
    assert "make-calib" not in ids and "tree" not in ids
    assert ids.index("capture") < ids.index("capture-verify") < ids.index("classes")
    capture_argv = next(step for step in steps if step.id == "capture").argv
    assert capture_argv[capture_argv.index("--out") + 1] == str(capture)
    assert capture_argv[capture_argv.index("--calib-pt") + 1] == str(capture / "calib.pt")


def test_the_format_and_recipe_flags_reach_the_solver_and_converter(tmp_path):
    cfg = cfg_for(tmp_path, extra=["--format", "q5_g64_fp16", "--down-format", "q4_g32_fp16"])
    steps = {step.id: step for step in build_plan(cfg)}
    solve = steps["solve"].argv
    assert solve[solve.index("--format") + 1] == "q5_g64_fp16"
    assert solve[solve.index("--down-format") + 1] == "q4_g32_fp16"
    convert = steps["convert"].argv
    assert convert[convert.index("--format") + 1] == "q5_g64_fp16"
    assert convert[convert.index("--down-format") + 1] == "q4_g32_fp16"
    assert convert[convert.index("--expert-method-label") + 1] == "gptq_q5_g64_cuda"


# ---------------------------------------------------------------- refusals


def test_a_calibrated_build_needs_calibration_text_or_a_capture_dir(tmp_path, capsys):
    model = make_model(tmp_path / "model")
    with pytest.raises(ValueError, match="--calibration-text"):
        resolve_config(build26_parser().parse_args(
            ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp"]))


def test_rtn_refuses_calibration_inputs(tmp_path):
    model = make_model(tmp_path / "model")
    with pytest.raises(ValueError, match="--rtn skips calibration"):
        resolve_config(build26_parser().parse_args(
            ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp", "--rtn",
             "--calibration-text", str(tmp_path / "calib.txt")]))


def test_capture_dir_needs_the_same_calibration_text(tmp_path):
    model = make_model(tmp_path / "model")
    capture = tmp_path / "cache"
    capture.mkdir()
    with pytest.raises(ValueError, match="--calibration-text"):
        resolve_config(build26_parser().parse_args(
            ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp",
             "--capture-dir", str(capture)]))


def test_mtp_and_no_mtp_are_mutually_exclusive(tmp_path):
    model = make_model(tmp_path / "model")
    assistant = make_assistant(tmp_path / "assistant")
    with pytest.raises(ValueError, match="--assistant"):
        resolve_config(build26_parser().parse_args(
            ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp",
             "--calibration-text", str(tmp_path / "calib.txt"), "--assistant", str(assistant)]))
    with pytest.raises(ValueError, match="--assistant"):
        resolve_config(build26_parser().parse_args(
            ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp",
             "--calibration-text", str(tmp_path / "calib.txt"), "--assistant", str(assistant)]))


def test_a_bad_format_is_refused_before_any_probe(tmp_path):
    model = make_model(tmp_path / "model")
    with pytest.raises(ValueError, match="--format"):
        resolve_config(build26_parser().parse_args(
            ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp",
             "--calibration-text", str(tmp_path / "calib.txt"), "--format", "q3_g64_fp16"]))


# ---------------------------------------------------------------- capture identity


def test_a_foreign_capture_is_refused(tmp_path):
    model = make_model(tmp_path / "model")
    other = make_model(tmp_path / "other", layers=30)
    capture = tmp_path / "cache"
    capture.mkdir()
    (capture / "capture-receipt.json").write_text(json.dumps({
        "complete": True,
        "producer": {
            "tree_config_sha256": b26.sha256_file(other / "config.json"),
            "tree_index_sha256": b26.sha256_file(other / "model.safetensors.index.json"),
            "source_config_sha256": b26.sha256_file(other / "config.json"),
            "source_index_sha256": b26.sha256_file(other / "model.safetensors.index.json"),
            "tokenizer_sha256": b26.sha256_file(other / "tokenizer.json"),
        },
    }), encoding="utf-8")
    cfg = cfg_for(tmp_path, extra=["--capture-dir", str(capture)])
    tree = cfg.work("tree")
    tree.mkdir(parents=True)
    (tree / "config.json").write_text("{}", encoding="utf-8")
    (tree / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    with pytest.raises(BuildError, match="foreign capture"):
        verify_capture_identity(cfg, capture, cfg.work("results"))


def test_an_incomplete_capture_is_refused(tmp_path):
    model = make_model(tmp_path / "model")
    capture = tmp_path / "cache"
    capture.mkdir()
    (capture / "capture-receipt.json").write_text(json.dumps({"complete": False}), encoding="utf-8")
    cfg = cfg_for(tmp_path, extra=["--capture-dir", str(capture)])
    with pytest.raises(BuildError, match="not a completed capture"):
        verify_capture_identity(cfg, capture, cfg.work("results"))


def test_a_matching_capture_passes_identity(tmp_path):
    model = make_model(tmp_path / "model")
    tree = cfg_tree(tmp_path)
    capture = tmp_path / "cache"
    capture.mkdir()
    (capture / "capture-receipt.json").write_text(json.dumps({
        "complete": True,
        "producer": {
            "tree_config_sha256": b26.sha256_file(tree / "config.json"),
            "tree_index_sha256": b26.sha256_file(tree / "model.safetensors.index.json"),
            "source_config_sha256": b26.sha256_file(model / "config.json"),
            "source_index_sha256": b26.sha256_file(model / "model.safetensors.index.json"),
            "tokenizer_sha256": b26.sha256_file(model / "tokenizer.json"),
        },
    }), encoding="utf-8")
    results = cfg_results(tmp_path)
    results.mkdir(parents=True)
    (results / "capture-verify.json").write_text("{}", encoding="utf-8")
    cfg = cfg_for(tmp_path, extra=["--capture-dir", str(capture)])
    tree = cfg.work("tree")
    tree.mkdir(parents=True)
    (tree / "config.json").write_text("{}", encoding="utf-8")
    (tree / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    verify_capture_identity(cfg, capture, results)


def cfg_tree(tmp_path: Path) -> Path:
    tree = tmp_path / "out" / "work" / "tree"
    tree.mkdir(parents=True)
    (tree / "config.json").write_text("{}", encoding="utf-8")
    (tree / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    return tree


def cfg_results(tmp_path: Path) -> Path:
    return tmp_path / "out" / "work" / "results"


# ---------------------------------------------------------------- runner


class FakeRunner:
    """Records every child command; fails the named step with the given exit code."""

    def __init__(self, fail: str | None = None, code: int = 3):
        self.calls: list[list[str]] = []
        self.fail, self.code = fail, code

    def __call__(self, argv, log_path, env, cwd, status):
        self.calls.append(argv)
        log_path.write_text(f"$ ran\n", encoding="utf-8")
        if "tools.gptq.make_calib" in " ".join(str(item) for item in argv):
            out = Path(argv[argv.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"calib")
        if "tools.convert.gemma4_26b" in " ".join(str(item) for item in argv):
            artifact = Path(argv[4])
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"artifact")
            Path(str(artifact) + ".conversion.json").write_text(json.dumps({
                "status": "storage-verified; runtime-and-quality-unverified",
                "artifact": {"file_bytes": artifact.stat().st_size,
                             "file_sha256": {artifact.name: "x" * 64}},
            }), encoding="utf-8")
        return self.code if self.fail and self.fail in " ".join(str(item) for item in argv) else 0


def run_builder(tmp_path: Path, cfg: Build26Config, runner, server: Path | None = None):
    identity = build_identity(cfg)
    builder = Builder26(cfg, build_plan(cfg), identity, None, server_exe=server, runner=runner, out=lambda m: None)
    builder.run()
    return builder


def test_the_runner_executes_the_plan_in_order_and_writes_the_receipts(tmp_path):
    cfg = cfg_for(tmp_path)
    runner = FakeRunner()
    builder = run_builder(tmp_path, cfg, runner)
    assert [call[2] for call in runner.calls][:3] == ["tools.gptq.make_calib",
                                                      "tools.gptq.wholemodel_capture",
                                                      "tools.gptq.wholemodel_capture"]
    state = builder.state["steps"]
    assert all(record["status"] == "done" for record in state.values())
    assert (cfg.out_dir / f"{cfg.name}.gemma4-26b-build.json").is_file()
    assert (cfg.out_dir / "BUILD-SUMMARY.md").is_file()


def test_a_failed_stage_stops_the_run_and_is_recorded(tmp_path):
    cfg = cfg_for(tmp_path)
    runner = FakeRunner(fail="tools.gptq.wholemodel_solve")
    with pytest.raises(BuildError, match="solve failed"):
        run_builder(tmp_path, cfg, runner)
    builder_state = json.loads((cfg.work("build-state.json")).read_text(encoding="utf-8"))
    assert builder_state["steps"]["solve"]["status"] == "failed"
    assert builder_state["steps"]["capture"]["status"] == "done"
    assert "convert" not in builder_state["steps"]


def test_a_completed_stage_is_skipped_on_resume(tmp_path):
    cfg = cfg_for(tmp_path)
    runner = FakeRunner()
    builder = run_builder(tmp_path, cfg, runner)
    first = len(runner.calls)
    runner2 = FakeRunner()
    builder2 = run_builder(tmp_path, cfg, runner2)
    assert len(runner2.calls) < first
    assert all("tools.gptq.make_calib" not in " ".join(str(item) for item in call) for call in runner2.calls)
    assert builder2.state["steps"]["tree"]["status"] == "done"
    assert builder2.state["steps"]["capture"]["status"] == "done"


def test_a_changed_argument_refuses_to_resume(tmp_path):
    cfg = cfg_for(tmp_path)
    run_builder(tmp_path, cfg, FakeRunner())
    args = make_args(tmp_path, extra=["--format", "q5_g64_fp16"], model=cfg.model)
    cfg2, _ = resolve_config(args)
    with pytest.raises(BuildError, match="different arguments"):
        Builder26(cfg2, build_plan(cfg2), build_identity(cfg2), None,
                  runner=FakeRunner(), out=lambda m: None).run()


def test_an_existing_artifact_is_never_overwritten(tmp_path):
    cfg = cfg_for(tmp_path)
    cfg.out_dir.mkdir(parents=True)
    cfg.artifact.write_text("old", encoding="utf-8")
    with pytest.raises(BuildError, match="never overwrites"):
        run_builder(tmp_path, cfg, FakeRunner())
    assert cfg.artifact.read_text(encoding="utf-8") == "old"


def test_the_source_tree_is_never_removed_or_rewritten(tmp_path):
    cfg = cfg_for(tmp_path)
    before = {path.name: path.read_bytes() for path in cfg.model.iterdir()}
    run_builder(tmp_path, cfg, FakeRunner())
    after = {path.name: path.read_bytes() for path in cfg.model.iterdir()}
    assert before == after


def test_an_output_inside_the_source_is_refused(tmp_path):
    model = make_model(tmp_path / "model")
    with pytest.raises(ValueError, match="inside the source"):
        resolve_config(build26_parser().parse_args(
            ["--model", str(model), "--out-dir", str(model / "out"), "--no-mtp",
             "--calibration-text", str(tmp_path / "calib.txt")]))


def test_the_rtn_route_runs_only_the_converter_and_verifier(tmp_path):
    cfg = cfg_for(tmp_path, extra=["--rtn"])
    runner = FakeRunner()
    builder = run_builder(tmp_path, cfg, runner)
    modules = [call[2] for call in runner.calls]
    assert modules == ["tools.convert.gemma4_26b", "tools.convert.gemma4_q4"]
    assert builder.state["steps"]["convert"]["status"] == "done"

