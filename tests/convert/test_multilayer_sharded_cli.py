"""Calibration inputs of the multilayer shard CLI are required exactly where a calibration split reads them.

Regression: the hardcoded calibration defaults were removed, which left ``fixture`` and ``assemble``
with no way to supply calibration rows (so they always failed) while ``capture --split heldout``
demanded rows it never reads. The GPU-bound runners are replaced so only argument handling is tested.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.gptq import multilayer_sharded as ms
from tools.gptq import multilayer_validation as mld


@pytest.fixture(autouse=True)
def runners(monkeypatch):
    mld._calib_rows.clear()
    calls: list[tuple] = []
    monkeypatch.setattr(ms, "capture_sharded", lambda *a: calls.append(("capture", a)) or {})
    monkeypatch.setattr(ms, "assemble", lambda *a: calls.append(("assemble", a)) or {})
    monkeypatch.setattr(ms, "fixture", lambda *a: calls.append(("fixture", a)) or {})
    yield calls
    mld._calib_rows.clear()


def test_heldout_capture_needs_no_calibration_rows(runners):
    assert ms.main(["capture", "--tree", "t", "--out", "o", "--split", "heldout"]) == 0
    assert runners[0][0] == "capture"
    assert mld._calib_rows == {}


def test_calibration_capture_requires_rows_for_selected_corpora(runners, capsys):
    with pytest.raises(SystemExit) as exc:
        ms.main(["capture", "--tree", "t", "--out", "o", "--split", "calibration", "--calib-en", "en.pt"])
    assert exc.value.code == 2
    assert "--calib-rp" in capsys.readouterr().err
    assert runners == []
    # en-only capture is satisfied by the EN rows alone
    assert ms.main(["capture", "--tree", "t", "--out", "o", "--split", "calibration", "--corpora", "en", "--calib-en", "en.pt"]) == 0
    assert mld._calib_rows == {"en": Path("en.pt")}


def test_assemble_default_splits_require_calibration_rows(runners, capsys):
    with pytest.raises(SystemExit) as exc:
        ms.main(["assemble", "--out", "o", "--tree", "t"])
    assert exc.value.code == 2
    assert "--calib-en, --calib-rp" in capsys.readouterr().err
    assert ms.main(["assemble", "--out", "o", "--tree", "t", "--calib-en", "en.pt", "--calib-rp", "rp.pt"]) == 0
    assert mld._calib_rows == {"en": Path("en.pt"), "rp": Path("rp.pt")}


def test_heldout_only_assemble_needs_no_calibration_rows(runners):
    assert ms.main(["assemble", "--out", "o", "--tree", "t", "--splits", "heldout"]) == 0
    assert runners[0][1][2] == ("heldout",)
    assert mld._calib_rows == {}


def test_fixture_requires_and_registers_en_rows(runners):
    with pytest.raises(SystemExit) as exc:
        ms.main(["fixture", "--tree", "t", "--out", "o"])
    assert exc.value.code == 2
    assert ms.main(["fixture", "--tree", "t", "--out", "o", "--calib-en", "en.pt"]) == 0
    assert mld._calib_rows == {"en": Path("en.pt")}


def test_configured_calibration_rows_are_read(tmp_path):
    import torch

    path = tmp_path / "en.pt"
    torch.save(torch.arange(12).reshape(3, 4), path)
    mld._calib_rows["en"] = path
    rows, meta, source = ms.corpus_rows("en", "calibration")
    assert rows.shape == (3, 4) and len(meta) == 3 and source["windows"] == 3
    mld._calib_rows.clear()
    with pytest.raises(RuntimeError, match="calibration rows not configured"):
        ms.corpus_rows("en", "calibration")
