"""`python -m tools.convert.gemma4_26b_build`: the one-command 26B-A4B builder's orchestration contract.

Fixtures use the real producer schemas: the capture receipt (`dc26b-gptq-wholemodel-capture-receipt/1`
with `producer`/`tree`/`calib_pt`), the `pipeline.convert` receipt (`output`/`files`/`payload_bytes`/
`artifact_id`/`provenance`), and the real capture/solve/proof argv. The runner is replaced; no stage
runs for real here.
"""

from __future__ import annotations

import json
from pathlib import Path
from dataclasses import replace

import pytest

from tools.convert import gemma4_26b_build as b26
from tools.convert.gemma4_26b_build import (
    Build26Config,
    Builder26,
    build_identity,
    build_plan,
    build26_parser,
    finalize_outputs,
    projected_disk,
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
    model = over.pop("model", None) or make_model(tmp_path / "26b tree")
    argv = ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp", "--yes", "--no-launcher"]
    argv += over.pop("extra", [])
    if "--calibration-text" not in argv and "--rtn" not in argv:
        argv += ["--calibration-text", str(tmp_path / "calib.txt")]
        (tmp_path / "calib.txt").write_text("calibration text\n", encoding="utf-8")
    return build26_parser().parse_args(argv)


def cfg_for(tmp_path: Path, **over) -> Build26Config:
    args = make_args(tmp_path, **over)
    cfg, _ = resolve_config(args)
    return cfg


def make_tree(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (path / "build-receipt.json").write_text("{}", encoding="utf-8")
    return path


def make_capture(path: Path, model: Path, tree: Path, calib: Path) -> Path:
    path.mkdir(parents=True)
    (path / "capture-receipt.json").write_text(json.dumps({
        "schema": "dc26b-gptq-wholemodel-capture-receipt/1",
        "complete": True,
        "tree": str(tree),
        "calib_pt": str(calib),
        "producer": {
            "tree_config_sha256": b26.sha256_file(tree / "config.json"),
            "tree_index_sha256": b26.sha256_file(tree / "model.safetensors.index.json"),
            "source_config_sha256": b26.sha256_file(model / "config.json"),
            "source_index_sha256": b26.sha256_file(model / "model.safetensors.index.json"),
            "tokenizer_sha256": b26.sha256_file(model / "tokenizer.json"),
            "calib_pt_sha256": b26.sha256_file(calib),
        },
    }), encoding="utf-8")
    return path


# ---------------------------------------------------------------- plan


def test_the_fresh_calibrated_plan_runs_the_supported_chain_in_order(tmp_path):
    cfg = cfg_for(tmp_path)
    steps = build_plan(cfg)
    ids = [step.id for step in steps]
    assert ids == ["calibration-text", "make-calib", "tree", "capture", "capture-verify", "classes",
                   "producer-proof", "solve", "convert", "stock", "alltoken", "postcheck",
                   "receipt-check", "verify", "finalize"]
    by_id = {step.id: step for step in steps}
    calib_text = by_id["calibration-text"].argv
    assert calib_text[:4] == [cfg.python, "-m", "tools.convert.gemma4_q4", "calibration-text"]
    assert "--chunks" in calib_text and calib_text[calib_text.index("--chunks") + 1] == "400"
    make_calib = by_id["make-calib"].argv
    assert make_calib[:3] == [str(cfg.gptq_python), "-m", "tools.gptq.make_calib"]
    capture = by_id["capture"].argv
    assert capture[:4] == [str(cfg.gptq_python), "-m", "tools.gptq.wholemodel_capture", "capture"]
    assert capture[capture.index("--calib-pt") + 1] == str(cfg.work("calib.pt"))
    for step_id in ("capture-verify", "classes"):
        argv = by_id[step_id].argv
        assert "--gpu-cap-gib" not in argv, f"{step_id} must not pass --gpu-cap-gib"
    solve = by_id["solve"].argv
    assert solve[:3] == [str(cfg.gptq_python), "-m", "tools.gptq.wholemodel_solve"]
    assert "--layers" in solve and solve[solve.index("--layers") + 1] == "0-29"
    convert = by_id["convert"].argv
    assert convert[:3] == [cfg.python, "-m", "tools.convert.gemma4_26b"]
    assert convert[convert.index("--expert-bank-dir") + 1] == str(cfg.work("banks", "routed"))
    assert convert[convert.index("--expert-arm") + 1] == "routed"
    alltoken = by_id["alltoken"].argv
    assert alltoken[alltoken.index("--expert-arm") + 1] == "alltoken"
    assert alltoken[alltoken.index("--expert-bank-dir") + 1] == str(cfg.work("banks", "alltoken"))
    postcheck = by_id["postcheck"].argv
    assert postcheck[postcheck.index("--routed") + 1] == str(cfg.artifact)
    assert postcheck[postcheck.index("--alltoken") + 1] != str(cfg.artifact)
    assert postcheck[postcheck.index("--stock") + 1] == str(cfg.work("stock") / f"{cfg.name}-stock.ninfer")


def test_the_rtn_plan_skips_calibration_and_the_postcheck(tmp_path):
    cfg = cfg_for(tmp_path, extra=["--rtn"])
    steps = build_plan(cfg)
    ids = [step.id for step in steps]
    assert ids == ["convert", "receipt-check", "verify", "finalize"]
    convert = steps[0].argv
    assert "--expert-bank-dir" not in convert and "--expert-arm" not in convert


def test_the_cached_capture_plan_is_read_only_and_validates(tmp_path):
    model = make_model(tmp_path / "model")
    tree = make_tree(tmp_path / "tree")
    calib = tmp_path / "calib.pt"
    calib.write_bytes(b"rows")
    capture = make_capture(tmp_path / "cache", model, tree, calib)
    cfg = cfg_for(tmp_path, model=model, extra=["--capture-dir", str(capture)])
    steps = build_plan(cfg)
    ids = [step.id for step in steps]
    assert "make-calib" not in ids and "tree" not in ids
    capture_step = next(step for step in steps if step.id == "capture")
    assert capture_step.call is not None and not capture_step.outputs
    verify = next(step for step in steps if step.id == "capture-verify").argv
    assert verify[verify.index("--calib-pt") + 1] == str(capture / "calib.pt")
    assert verify[verify.index("--tree") + 1] == str(cfg.work("tree"))
    assert "--gpu-cap-gib" not in verify


def test_format_and_recipe_flags_reach_the_solver_and_converter(tmp_path):
    cfg = cfg_for(tmp_path, extra=["--format", "q5_g64_fp16", "--down-format", "q4_g32_fp16"])
    steps = {step.id: step for step in build_plan(cfg)}
    solve = steps["solve"].argv
    assert solve[solve.index("--format") + 1] == "q5_g64_fp16"
    assert solve[solve.index("--down-format") + 1] == "q4_g32_fp16"
    convert = steps["convert"].argv
    assert convert[convert.index("--format") + 1] == "q5_g64_fp16"
    assert convert[convert.index("--expert-method-label") + 1] == "gptq_q5_g64_cuda"


def test_a_heterogeneous_recipe_is_solved_as_groups(tmp_path):
    model = make_model(tmp_path / "model")
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"default": "q4_g64_fp16", "layers": {"0": "q5_g64_fp16"}}), encoding="utf-8")
    cfg = cfg_for(tmp_path, model=model, extra=["--expert-format-recipe", str(recipe)])
    steps = [step for step in build_plan(cfg) if step.id.startswith("solve")]
    assert len(steps) == 2
    assert steps[0].argv[steps[0].argv.index("--layers") + 1] == "0-0"
    assert steps[0].argv[steps[0].argv.index("--format") + 1] == "q5_g64_fp16"
    assert steps[1].argv[steps[1].argv.index("--layers") + 1] == "1-29"
    assert steps[1].argv[steps[1].argv.index("--format") + 1] == "q4_g64_fp16"


# ---------------------------------------------------------------- refusals


def test_a_calibrated_build_needs_calibration_text_or_a_capture_dir(tmp_path):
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


def test_a_launcher_needs_an_explicit_absolute_server(tmp_path):
    model = make_model(tmp_path / "model")
    with pytest.raises(ValueError, match="explicit --serve"):
        resolve_config(build26_parser().parse_args(
            ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp",
             "--calibration-text", str(tmp_path / "calib.txt")]))
    with pytest.raises(ValueError, match="is not a file"):
        resolve_config(build26_parser().parse_args(
            ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp",
             "--calibration-text", str(tmp_path / "calib.txt"), "--serve", str(tmp_path / "serve.exe")]))
    server = tmp_path / "infernix-serve.exe"
    server.write_bytes(b"x")
    _, found = resolve_config(build26_parser().parse_args(
        ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp",
         "--calibration-text", str(tmp_path / "calib.txt"), "--serve", str(server)]))
    assert found == server


def test_a_bad_format_is_refused_before_any_probe(tmp_path):
    model = make_model(tmp_path / "model")
    with pytest.raises(ValueError, match="--format"):
        resolve_config(build26_parser().parse_args(
            ["--model", str(model), "--out-dir", str(tmp_path / "out"), "--no-mtp",
             "--calibration-text", str(tmp_path / "calib.txt"), "--format", "q3_g64_fp16"]))


# ---------------------------------------------------------------- capture identity


def test_a_foreign_capture_is_refused(tmp_path):
    model = make_model(tmp_path / "model")
    other = make_model(tmp_path / "other")
    tree = make_tree(tmp_path / "tree")
    calib = tmp_path / "calib.pt"
    calib.write_bytes(b"rows")
    capture = tmp_path / "cache"
    capture.mkdir()
    (capture / "capture-receipt.json").write_text(json.dumps({
        "complete": True, "tree": str(tree), "calib_pt": str(calib),
        "producer": {
            "tree_config_sha256": b26.sha256_file(other / "config.json"),
            "tree_index_sha256": b26.sha256_file(other / "model.safetensors.index.json"),
            "source_config_sha256": b26.sha256_file(other / "config.json"),
            "source_index_sha256": b26.sha256_file(other / "model.safetensors.index.json"),
            "tokenizer_sha256": b26.sha256_file(other / "tokenizer.json"),
            "calib_pt_sha256": b26.sha256_file(calib),
        },
    }), encoding="utf-8")
    cfg = cfg_for(tmp_path, model=model, extra=["--capture-dir", str(capture)])
    with pytest.raises(BuildError, match="foreign capture"):
        verify_capture_identity(cfg, capture)


def test_an_incomplete_capture_is_refused(tmp_path):
    model = make_model(tmp_path / "model")
    capture = tmp_path / "cache"
    capture.mkdir()
    (capture / "capture-receipt.json").write_text(json.dumps({"complete": False}), encoding="utf-8")
    cfg = cfg_for(tmp_path, model=model, extra=["--capture-dir", str(capture)])
    with pytest.raises(BuildError, match="not a completed capture"):
        verify_capture_identity(cfg, capture)


def test_a_matching_capture_passes_identity(tmp_path):
    model = make_model(tmp_path / "model")
    tree = make_tree(tmp_path / "tree")
    calib = tmp_path / "calib.pt"
    calib.write_bytes(b"rows")
    capture = make_capture(tmp_path / "cache", model, tree, calib)
    cfg = cfg_for(tmp_path, model=model, extra=["--capture-dir", str(capture)])
    verify_capture_identity(cfg, capture)


# ---------------------------------------------------------------- runner


class FakeRunner:
    """Records every child command and writes the real-schema outputs each stage produces."""

    def __init__(self, fail: str | None = None, code: int = 3):
        self.calls: list[list[str]] = []
        self.fail, self.code = fail, code

    def __call__(self, argv, log_path, env, cwd, status):
        self.calls.append(argv)
        log_path.write_text("$ ran\n", encoding="utf-8")
        joined = " ".join(str(item) for item in argv)
        if self.fail and self.fail in joined:
            return self.code
        if "calibration-text" in argv:
            Path(argv[argv.index("--out") + 1]).write_text("chunks", encoding="utf-8")
        elif "tools.gptq.make_calib" in joined:
            out = Path(argv[argv.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"calib")
        elif "build-tree" in argv:
            tree = Path(argv[argv.index("--out") + 1])
            make_tree(tree)
        elif "wholemodel_capture" in joined and "capture" in argv:
            out = Path(argv[argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "capture-receipt.json").write_text(json.dumps({"complete": True}), encoding="utf-8")
        elif "verify" in argv and "wholemodel_capture" in joined:
            results = Path(argv[argv.index("--results") + 1])
            results.mkdir(parents=True, exist_ok=True)
            (results / "capture-verify.json").write_text("{}", encoding="utf-8")
        elif "classes" in argv:
            results = Path(argv[argv.index("--results") + 1])
            results.mkdir(parents=True, exist_ok=True)
            (results / "class-counts.json").write_text("{}", encoding="utf-8")
        elif "producer_proof" in joined:
            out = Path(argv[argv.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("{}", encoding="utf-8")
        elif "wholemodel_solve" in joined:
            out = Path(argv[argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            last = int(argv[argv.index("--layers") + 1].split("-")[1])
            (out / f"layer-{last:02d}.json").write_text("{}", encoding="utf-8")
        elif "tools.convert.gemma4_26b" in joined:
            artifact = Path(argv[4])
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"artifact")
            Path(str(artifact) + ".conversion.json").write_text(json.dumps({
                "output": str(artifact), "files": [{"path": artifact.name, "payload_bytes": 8}],
                "payload_bytes": 8, "artifact_id": "ab" * 16,
                "provenance": {"expert_format": "mixed" if "--expert-format-recipe" in joined
                               else argv[argv.index("--format") + 1]},
            }), encoding="utf-8")
        elif "wholemodel_postcheck" in joined:
            out = Path(argv[argv.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("{}", encoding="utf-8")
        return 0


def run_builder(tmp_path: Path, cfg: Build26Config, runner, server: Path | None = None,
                work_dir: Path | None = None):
    if work_dir is not None:
        cfg = replace(cfg, work_dir=work_dir)
    identity = build_identity(cfg)
    builder = Builder26(cfg, build_plan(cfg), identity, None, server_exe=server, runner=runner,
                        out=lambda m: None)
    builder.run()
    return builder


def test_the_runner_executes_the_plan_in_order_and_writes_the_receipts(tmp_path):
    cfg = cfg_for(tmp_path)
    runner = FakeRunner()
    builder = run_builder(tmp_path, cfg, runner)
    modules = [call[2] for call in runner.calls][:4]
    assert modules == ["tools.convert.gemma4_q4", "tools.gptq.make_calib",
                       "tools.gptq.wholemodel_capture", "tools.gptq.wholemodel_capture"]
    state = builder.state["steps"]
    assert all(record["status"] == "done" for record in state.values())
    assert (cfg.out_dir / f"{cfg.name}.gemma4-26b-build.json").is_file()
    assert (cfg.out_dir / "BUILD-SUMMARY.md").is_file()


def test_a_failed_stage_stops_the_run_and_is_recorded(tmp_path):
    cfg = cfg_for(tmp_path)
    runner = FakeRunner(fail="tools.gptq.wholemodel_solve")
    with pytest.raises(BuildError, match="solve failed"):
        run_builder(tmp_path, cfg, runner)
    state = json.loads((cfg.work("build-state.json")).read_text(encoding="utf-8"))
    assert state["steps"]["solve"]["status"] == "failed"
    assert state["steps"]["capture"]["status"] == "done"
    assert "convert" not in state["steps"]


def test_an_interrupted_tree_is_pruned_and_rerun(tmp_path):
    cfg = cfg_for(tmp_path)
    runner = FakeRunner(fail="build-tree")
    with pytest.raises(BuildError, match="tree failed"):
        run_builder(tmp_path, cfg, runner)
    tree = cfg.work("tree")
    tree.mkdir(parents=True, exist_ok=True)
    (tree / "stale.bin").write_bytes(b"x")
    builder = run_builder(tmp_path, cfg, FakeRunner())
    assert not (tree / "stale.bin").exists()
    assert builder.state["steps"]["tree"]["status"] == "done"


def test_a_completed_stage_is_skipped_on_resume(tmp_path):
    cfg = cfg_for(tmp_path)
    runner = FakeRunner()
    run_builder(tmp_path, cfg, runner)
    first = len(runner.calls)
    runner2 = FakeRunner()
    builder2 = run_builder(tmp_path, cfg, runner2)
    assert len(runner2.calls) < first
    assert all("make_calib" not in " ".join(str(item) for item in call) for call in runner2.calls)
    assert builder2.state["steps"]["tree"]["status"] == "done"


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


def test_the_rtn_route_runs_only_the_converter_and_verifier(tmp_path):
    cfg = cfg_for(tmp_path, extra=["--rtn"])
    runner = FakeRunner()
    builder = run_builder(tmp_path, cfg, runner)
    modules = [call[2] for call in runner.calls]
    assert modules == ["tools.convert.gemma4_26b", "tools.convert.gemma4_q4"]
    assert builder.state["steps"]["convert"]["status"] == "done"


# ---------------------------------------------------------------- disk and finalize


def test_projected_disk_covers_every_involved_drive(tmp_path):
    cfg = cfg_for(tmp_path, model=make_model(tmp_path / "model2"),
                extra=["--work-dir", str(tmp_path / "work"), "--out-dir", str(tmp_path / "out2")])
    needs = projected_disk(cfg)
    assert cfg.work_dir.drive.upper().rstrip("\\") in needs
    assert cfg.out_dir.drive.upper().rstrip("\\") in needs
    rtn = cfg_for(tmp_path, extra=["--rtn"])
    assert projected_disk(rtn)[rtn.out_dir.drive.upper().rstrip("\\")] < \
        needs[cfg.out_dir.drive.upper().rstrip("\\")]


def test_finalize_outputs_are_owned_and_returned(tmp_path):
    cfg = cfg_for(tmp_path)
    outputs = finalize_outputs(cfg)
    assert cfg.out_dir / "BUILD-SUMMARY.md" in outputs
    assert cfg.out_dir / f"{cfg.name}.gemma4-26b-build.json" in outputs
    assert len(outputs) == 2  # --no-launcher: no serve cmd