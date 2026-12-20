"""Shared calibration and evaluation inputs of the Gemma 4 builder: manifest, verification, rehydration."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import urllib.parse

import pytest

from tools.convert import gemma4_build as build
from tools.convert import gemma4_build_inputs as inputs
from tools.eval.roleplay_heldout import pins as heldout_pins

PAYLOADS = {"forum-a.parquet": b"forum parquet a", "forum-b.parquet": b"forum parquet b"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def forum(tmp_path, monkeypatch):
    """Two pinned stand-in sources and a fake pinned revision to download them from."""
    sources = tuple(heldout_pins.Source(f"stratum-{index}", name, "xenforo", len(data), digest(data))
                    for index, (name, data) in enumerate(PAYLOADS.items()))
    served: dict[str, bytes] = dict(PAYLOADS)
    requests: list[str] = []

    def urlopen(request, *args, **kwargs):
        url = request if isinstance(request, str) else request.full_url
        requests.append(url)
        return FakeResponse(served[urllib.parse.unquote(url.rsplit("/", 1)[1])])

    monkeypatch.setattr(inputs, "forum_sources", lambda: sources)
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    raw = tmp_path / "raw"
    raw.mkdir()
    return raw, served, requests


def test_the_committed_manifest_is_the_one_the_code_defines():
    assert inputs.committed_manifest() == inputs.current_manifest()
    manifest = inputs.committed_manifest()
    assert manifest["policy"]["raw_corpora_committed"] is False
    files = manifest["inputs"]["roleplay-forum-raw"]["source"]["files"]
    assert [item["sha256"] for item in files] == [source.sha256 for source in heldout_pins.SOURCES]
    assert manifest["inputs"]["public-calibration"]["source"]["revision"] == build.CALIBRATION_REVISION
    assert all(item.state == "ok" for item in inputs.verify_support_files())


def test_a_changed_committed_thread_list_is_reported_not_trusted(tmp_path, monkeypatch):
    manifest = inputs.committed_manifest()
    first = next(iter(manifest["committed_files"]))
    manifest["committed_files"][first]["sha256"] = "0" * 64
    states = {item.path.replace("\\", "/").rsplit("/", 1)[-1]: item.state for item in inputs.verify_support_files(manifest)}
    assert states["excluded_threads.json"] == "wrong"


def test_raw_forum_files_are_verified_and_missing_or_wrong_ones_are_rehydrated_without_deleting_anything(forum):
    raw, served, requests = forum
    (raw / "forum-b.parquet").write_bytes(b"corrupted copy")
    states = {item.id: item.state for item in inputs.verify_forum_raw(raw)}
    assert states == {"roleplay-forum-raw/stratum-0": "missing", "roleplay-forum-raw/stratum-1": "wrong"}

    messages: list[str] = []
    result = inputs.rehydrate_forum_raw(raw, messages.append)
    assert [item.state for item in result] == ["rehydrated", "rehydrated"]
    assert [path.read_bytes() for path in (raw / "forum-a.parquet", raw / "forum-b.parquet")] == list(PAYLOADS.values())
    kept = list(raw.glob("forum-b.parquet.rejected-*"))
    assert [path.read_bytes() for path in kept] == [b"corrupted copy"]  # the wrong file is kept, not deleted
    assert len(requests) == 2 and all("6ba79e71d8266428eee590f634bf77aedead39b9" in url for url in requests)
    assert any("kept as" in message for message in messages)

    requests.clear()
    assert [item.state for item in inputs.rehydrate_forum_raw(raw)] == ["ok", "ok"] and not requests  # verified, no download


def test_a_download_that_does_not_match_the_pin_is_refused_and_the_wrong_file_stays(forum):
    raw, served, requests = forum
    (raw / "forum-a.parquet").write_bytes(b"old wrong")
    served["forum-a.parquet"] = b"a different upstream payload"
    with pytest.raises(RuntimeError, match="cannot rehydrate forum-a.parquet"):
        inputs.rehydrate_forum_raw(raw, lambda message: None)
    assert not (raw / "forum-a.parquet").exists()  # the discarded download left nothing behind
    assert [path.read_bytes() for path in raw.glob("forum-a.parquet.rejected-*")] == [b"old wrong"]
    assert not list(raw.glob("*.part"))


def test_the_public_calibration_text_is_pinned_custom_or_restored(tmp_path, monkeypatch):
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    source = tmp_path / "source.parquet"
    pq.write_table(pa.table({"content": ["Don\u2019t panic.", "second line"]}), source)
    parquet_sha = digest(source.read_bytes())
    text_sha = build.export_author_text(source, tmp_path / "expected.txt", expected_sha256=None)
    monkeypatch.setattr(build, "CALIBRATION_PARQUET_SHA256", parquet_sha)
    monkeypatch.setattr(build, "CALIBRATION_TEXT_SHA256", text_sha)
    monkeypatch.setattr(build.urllib.request, "urlopen", lambda request, timeout: FakeResponse(source.read_bytes()))

    target = tmp_path / "shared" / "source.txt"
    assert inputs.verify_public_calibration(target).state == "missing"
    restored = inputs.rehydrate_public_calibration(target, lambda message: None)
    assert restored.state == "rehydrated" and target.read_bytes() == (tmp_path / "expected.txt").read_bytes()
    assert inputs.verify_public_calibration(target).state == "ok"
    assert not list(target.parent.glob("*.source.parquet"))

    custom = tmp_path / "mine.txt"
    custom.write_text("my own calibration text")
    status = inputs.verify_public_calibration(custom)
    assert status.state == "custom" and status.sha256 == digest(b"my own calibration text")

    target.write_bytes(b"truncated")  # a damaged copy named as the pinned text is kept aside and restored
    assert inputs.rehydrate_public_calibration(target, lambda message: None).state == "rehydrated"
    assert [path.read_bytes() for path in target.parent.glob("source.txt.rejected-*")] == [b"truncated"]
    assert inputs.verify_public_calibration(target).state == "ok"


def test_evaluation_text_hashes_cover_files_directories_and_every_byte(tmp_path):
    folder = tmp_path / "eval"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.txt").write_text("alpha")
    (folder / "sub" / "b.txt").write_text("beta")
    (folder / "ignored.json").write_text("{}")
    single = tmp_path / "single.txt"
    single.write_text("gamma")
    first = inputs.hash_against([folder, single])
    assert [(item["kind"], item["files"], item["bytes"]) for item in first] == [("directory", 2, 9), ("file", 1, 5)]
    assert inputs.hash_against([folder, single]) == first
    (folder / "sub" / "b.txt").write_text("betA")
    assert inputs.hash_against([folder])[0]["sha256"] != first[0]["sha256"]
    with pytest.raises(RuntimeError, match="does not exist"):
        inputs.hash_against([tmp_path / "gone"])


def test_command_line_verify_and_fetch_follow_the_pins(forum, tmp_path, capsys):
    raw, served, requests = forum
    assert inputs.main(["verify", "--rp-raw", str(raw)]) == 1
    assert "missing" in capsys.readouterr().out
    assert inputs.main(["fetch", "--rp-raw", str(raw)]) == 0
    assert inputs.main(["verify", "--rp-raw", str(raw)]) == 0
    evaluation = tmp_path / "eval.txt"
    evaluation.write_text("text")
    assert inputs.main(["verify", "--against", str(evaluation)]) == 0
    assert "recorded" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        inputs.main(["verify"])
    assert inputs.main(["manifest"]) == 0
    assert json.loads(capsys.readouterr().out) == inputs.current_manifest()
