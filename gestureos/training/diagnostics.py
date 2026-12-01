"""Feature diagnostics recorded alongside training samples.

Every sample captured in "自定义模型" is also written here as one CSV row of
raw geometric features. Grouping those rows per gesture gives the real ranges
of ``openness`` / ``tip_distance`` / ``open_score`` for *this* user, which is
what the thresholds must be calibrated against.
"""

from __future__ import annotations

import csv
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

from gestureos.config_store.store import app_data_dir
from gestureos.perception.features import FeatureSet
from gestureos.recognition.geometric import robust_open_score
from gestureos.recognition.registry import gesture_name

FIELDS = ["ts", "label", "openness", "tip_distance", "spread", "palm_facing", "pinch", "scale", "open_score"]
MAX_BYTES = 10 * 1024 * 1024
_NUMERIC = ("openness", "tip_distance", "spread", "palm_facing", "pinch", "scale", "open_score")


def default_diagnostics_path() -> Path:
    return app_data_dir() / "diagnostics" / "features.csv"


class DiagnosticsRecorder:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else default_diagnostics_path()
        self._lock = threading.Lock()

    def record(self, label: str, features: FeatureSet, open_score: float | None = None) -> None:
        row = {
            "ts": f"{time.time():.3f}",
            "label": label,
            "openness": round(features.openness, 4),
            "tip_distance": round(features.tip_distance, 4),
            "spread": round(features.spread, 4),
            "palm_facing": round(features.palm_facing, 4),
            "pinch": round(features.pinch, 4),
            "scale": round(features.scale_px, 2),
            "open_score": round(
                open_score if open_score is not None else robust_open_score(features), 4
            ),
        }
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate()
                new_file = not self.path.exists()
                with self.path.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=FIELDS)
                    if new_file:
                        writer.writeheader()
                    writer.writerow(row)
            except OSError:
                # Diagnostics are best-effort and must never break recognition.
                return

    def _rotate(self) -> None:
        if not self.path.exists() or self.path.stat().st_size <= MAX_BYTES:
            return
        backup = self.path.with_name("features.1.csv")
        try:
            os.replace(self.path, backup)
        except OSError:
            pass


def load_rows(path: str | Path | None = None) -> list[dict[str, str]]:
    target = Path(path) if path else default_diagnostics_path()
    if not target.is_file():
        return []
    rows: list[dict[str, str]] = []
    try:
        with target.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if row.get("label") and all(row.get(field) for field in _NUMERIC):
                    rows.append(row)
    except (OSError, csv.Error):
        return rows
    return rows


def _values(rows: list[dict[str, str]], field: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        try:
            values.append(float(row[field]))
        except (TypeError, ValueError):
            continue
    return values


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def _range(values: list[float]) -> tuple[float, float]:
    """5th–95th percentile: ignores transition frames at the start/end."""
    return _percentile(values, 0.05), _percentile(values, 0.95)


def summarize(path: str | Path | None = None) -> list[str]:
    rows = load_rows(path)
    if not rows:
        return [
            "还没有诊断样本。",
            "请打开「设置 → 自定义模型」，选择手势后点「开始采集」，",
            "每个手势采集 2–3 次，然后再次运行 report。",
        ]

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row)

    lines: list[str] = []
    for label in sorted(groups):
        items = groups[label]
        lines.append(f"{gesture_name(label)} ({label})    样本 {len(items)}")
        for field, name in (
            ("openness", "openness"),
            ("tip_distance", "tip_dist"),
            ("spread", "spread"),
            ("palm_facing", "facing"),
            ("pinch", "pinch"),
            ("open_score", "open_score"),
        ):
            values = _values(items, field)
            if not values:
                continue
            low, high = _range(values)
            mean = sum(values) / len(values)
            lines.append(
                f"  {name:<10} p5 {low:5.2f}  mean {mean:5.2f}  p95 {high:5.2f}"
            )
        lines.append("")

    suggestions = _separation_hints(groups)
    if suggestions:
        lines.append("可分离区间（p5–p95，供阈值标定参考）：")
        lines.extend(f"  {line}" for line in suggestions)
    return lines


def _separation_hints(groups: dict[str, list[dict[str, str]]]) -> list[str]:
    hints: list[str] = []
    labels = sorted(groups)
    for index, left in enumerate(labels):
        for right in labels[index + 1 :]:
            for field in ("tip_distance", "open_score", "openness", "spread", "pinch"):
                a = _values(groups[left], field)
                b = _values(groups[right], field)
                if not a or not b:
                    continue
                a_low, a_high = _range(a)
                b_low, b_high = _range(b)
                if a_high < b_low:
                    hints.append(
                        f"{left} < {right}: {field} 分界 ≈ {(a_high + b_low) / 2:.2f}"
                    )
                    break
                if b_high < a_low:
                    hints.append(
                        f"{right} < {left}: {field} 分界 ≈ {(b_high + a_low) / 2:.2f}"
                    )
                    break
            if len(hints) >= 8:
                return hints
    return hints
