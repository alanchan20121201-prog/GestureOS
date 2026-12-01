from __future__ import annotations

from gestureos.perception.features import extract
from gestureos.training.diagnostics import (
    DiagnosticsRecorder,
    load_rows,
    summarize,
)
from tests.fixtures.hands import fist_hand, open_hand


def test_diagnostics_records_and_summarizes(tmp_path) -> None:
    path = tmp_path / "features.csv"
    recorder = DiagnosticsRecorder(path)
    for _ in range(3):
        recorder.record("palm_open", extract(open_hand()))
    for _ in range(2):
        recorder.record("fist", extract(fist_hand()))

    rows = load_rows(path)
    assert len(rows) == 5
    assert rows[0]["label"] == "palm_open"
    assert float(rows[0]["tip_distance"]) > 0

    text = "\n".join(summarize(path))
    assert "张开手掌" in text
    assert "握拳" in text
    assert "tip_dist" in text
    assert "分界" in text


def test_diagnostics_empty_report(tmp_path) -> None:
    lines = summarize(tmp_path / "missing.csv")
    assert "还没有诊断样本" in "\n".join(lines)
