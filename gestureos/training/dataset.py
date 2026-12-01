from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from gestureos.config_store.store import app_data_dir
from gestureos.recognition.custom_model import INPUT_DIM

MIN_SAMPLES_PER_CLASS = 8
MAX_DATASET_BYTES = 48 * 1024 * 1024  # ~30k samples, far beyond a usable model


class DatasetError(ValueError):
    pass


def default_dataset_path() -> Path:
    return app_data_dir() / "training" / "samples.jsonl"


class SampleDataset:
    """Append-only JSONL store of (label, landmark vector) training samples."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else default_dataset_path()

    def add(self, label: str, vector: np.ndarray, *, ts: float | None = None) -> None:
        if vector.shape != (INPUT_DIM,):
            raise DatasetError(f"样本维度应为 {INPUT_DIM}，实际 {vector.shape}")
        if self.path.exists() and self.path.stat().st_size > MAX_DATASET_BYTES:
            raise DatasetError("训练样本已达上限（约 48MB），请先清理部分样本")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "label": label,
            "v": np.round(vector, 5).tolist(),
            "t": round(ts if ts is not None else time.time(), 3),
        }
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        except OSError as exc:
            raise DatasetError(f"样本写入失败：{exc}") from exc

    def load(self) -> list[tuple[str, np.ndarray]]:
        if not self.path.exists():
            return []
        samples: list[tuple[str, np.ndarray]] = []
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        vector = np.asarray(record["v"], dtype=np.float64)
                        label = str(record["label"])
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                        continue
                    if vector.shape == (INPUT_DIM,) and np.isfinite(vector).all():
                        samples.append((label, vector))
        except OSError as exc:
            raise DatasetError(f"样本文件无法读取：{exc}") from exc
        return samples

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        if not self.path.exists():
            return counts
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    label = record.get("label")
                    if isinstance(label, str) and label:
                        counts[label] = counts.get(label, 0) + 1
        except OSError as exc:
            raise DatasetError(f"样本文件无法读取：{exc}") from exc
        return counts

    def total(self) -> int:
        return sum(self.counts().values())

    def clear(self, label: str | None = None) -> int:
        samples = self.load()
        if label is None:
            removed = len(samples)
            self.path.unlink(missing_ok=True)
            return removed
        kept = [(sample_label, vector) for sample_label, vector in samples if sample_label != label]
        removed = len(samples) - len(kept)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                for sample_label, vector in kept:
                    record = {"label": sample_label, "v": np.round(vector, 5).tolist()}
                    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
        except OSError as exc:
            raise DatasetError(f"样本清理失败：{exc}") from exc
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        return removed
