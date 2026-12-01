"""Custom gesture models.

A model is a single JSON file (``*.gmodel``) that can either be trained
locally or downloaded from any URL.  Two kinds are supported:

* ``mlp``  – a small two-hidden-layer network, trained with Adam.
* ``knn``  – the training vectors themselves, k-nearest-neighbour vote.

Both run on plain numpy, so loading a model never requires a new dependency
and inference costs well under a millisecond for 42 input values.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from gestureos.types import HandObservation

MODEL_FORMAT = "gestureos-model"
MODEL_VERSION = 1
INPUT_DIM = 42  # 21 landmarks x (x, y)
WRIST = 0
MIDDLE_MCP = 9

# Hard limits: a model is a small locally trained classifier, anything larger
# is either a mistake or a hostile file that would exhaust memory.
MAX_LAYERS = 8
MAX_UNITS = 1024
MAX_PARAMS = 2_000_000
MAX_LABELS = 64
MAX_KNN_SAMPLES = 50_000
MAX_MODEL_BYTES = 24 * 1024 * 1024


class ModelError(ValueError):
    """Raised when a model file is malformed or incompatible."""


# --------------------------------------------------------------------- features
def normalize_landmarks(observation: HandObservation) -> np.ndarray:
    """Translation and scale normalised landmark vector (42 floats).

    The wrist is moved to the origin and every coordinate is divided by the
    wrist → middle-finger-MCP distance.  Rotation is *not* normalised,
    otherwise thumb-up and thumb-down would become indistinguishable; the
    trainer instead augments with small rotations.
    """
    width, height = observation.frame_size
    pts = np.empty((21, 2), dtype=np.float64)
    pts[:, 0] = observation.landmarks[:, 0] * width
    pts[:, 1] = observation.landmarks[:, 1] * height
    pts -= pts[WRIST]
    scale = float(np.linalg.norm(pts[MIDDLE_MCP]))
    if scale < 1e-6:
        return np.zeros(INPUT_DIM, dtype=np.float64)
    return (pts / scale).reshape(-1)


def augment(vector: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random rotation / scale / mirror / jitter used during training."""
    pts = vector.reshape(21, 2).copy()
    angle = float(rng.uniform(-0.35, 0.35))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    pts = pts @ rotation.T
    pts *= float(rng.uniform(0.9, 1.1))
    if rng.random() < 0.5:
        pts[:, 0] *= -1.0
    pts += rng.normal(0.0, 0.012, pts.shape)
    return pts.reshape(-1)


# ----------------------------------------------------------------------- helpers
def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _relu(value: np.ndarray) -> np.ndarray:
    return np.maximum(value, 0.0)


def _as_matrix(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, list):
        raise ModelError(f"{name} 必须是二维数组")
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ModelError(f"{name} 数据格式不正确：{exc}") from exc
    if matrix.ndim != 2 or matrix.size == 0:
        raise ModelError(f"{name} 必须是二维数组")
    if not np.isfinite(matrix).all():
        raise ModelError(f"{name} 包含非法数值（NaN/Inf）")
    return matrix


def _as_vector(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, list):
        raise ModelError(f"{name} 必须是一维数组")
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ModelError(f"{name} 数据格式不正确：{exc}") from exc
    if vector.ndim != 1 or vector.size == 0:
        raise ModelError(f"{name} 必须是一维数组")
    if not np.isfinite(vector).all():
        raise ModelError(f"{name} 包含非法数值（NaN/Inf）")
    return vector


@dataclass(slots=True)
class ModelInfo:
    name: str
    kind: str
    labels: list[str]
    accuracy: float
    samples: int
    created: str
    source: str = "local"


# ------------------------------------------------------------------------- model
@dataclass(slots=True)
class CustomModel:
    name: str
    kind: str  # "mlp" | "knn"
    labels: list[str]
    accuracy: float = 0.0
    samples: int = 0
    created: str = ""
    source: str = "local"
    weights: list[np.ndarray] = field(default_factory=list)
    biases: list[np.ndarray] = field(default_factory=list)
    vectors: np.ndarray | None = None
    vector_labels: np.ndarray | None = None
    class_floors: dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------ predict
    def predict(self, vector: np.ndarray) -> tuple[str | None, float]:
        try:
            value = np.asarray(vector, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return None, 0.0
        if value.shape != (INPUT_DIM,) or not np.isfinite(value).all():
            return None, 0.0
        if self.kind == "mlp":
            return self._predict_mlp(value)
        if self.kind == "knn":
            return self._predict_knn(value)
        return None, 0.0

    def _predict_mlp(self, value: np.ndarray) -> tuple[str | None, float]:
        if not self.weights:
            return None, 0.0
        try:
            batch = value.reshape(1, -1)
            for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
                batch = _relu(batch @ weight + bias)
            logits = batch @ self.weights[-1] + self.biases[-1]
            probs = _softmax(logits)[0]
        except (ValueError, FloatingPointError):
            return None, 0.0
        index = int(probs.argmax())
        score = float(probs[index])
        if not math.isfinite(score):
            return None, 0.0
        return self.labels[index], max(0.0, min(1.0, score))

    def _predict_knn(self, value: np.ndarray) -> tuple[str | None, float]:
        if self.vectors is None or self.vector_labels is None or len(self.vectors) == 0:
            return None, 0.0
        distances = ((self.vectors - value) ** 2).sum(axis=1)
        k = min(5, len(self.vectors))
        neighbours = np.argpartition(distances, k - 1)[:k]
        votes: dict[int, float] = {}
        for index in neighbours:
            label_index = int(self.vector_labels[index])
            if label_index < 0 or label_index >= len(self.labels):
                continue
            weight = 1.0 / (math.sqrt(max(float(distances[index]), 0.0)) + 1e-3)
            votes[label_index] = votes.get(label_index, 0.0) + weight
        if not votes:
            return None, 0.0
        best = max(votes, key=lambda key: votes[key])
        total = sum(votes.values())
        score = float(votes[best] / total if total else 0.0)
        if not math.isfinite(score):
            return None, 0.0
        return self.labels[best], max(0.0, min(1.0, score))

    # --------------------------------------------------------------------- info
    def info(self) -> ModelInfo:
        return ModelInfo(
            name=self.name,
            kind=self.kind,
            labels=list(self.labels),
            accuracy=self.accuracy,
            samples=self.samples,
            created=self.created,
            source=self.source,
        )

    # --------------------------------------------------------------------- io
    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format": MODEL_FORMAT,
            "version": MODEL_VERSION,
            "name": self.name,
            "created": self.created or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_type": self.kind,
            "input_dim": INPUT_DIM,
            "labels": list(self.labels),
            "metrics": {
                "accuracy": round(self.accuracy, 4),
                "samples": int(self.samples),
                "class_floors": {
                    str(k): round(float(v), 4) for k, v in self.class_floors.items()
                },
            },
        }
        if self.kind == "mlp":
            payload["params"] = {
                "layers": [
                    {
                        "w": np.asarray(weight).round(6).tolist(),
                        "b": np.asarray(bias).round(6).tolist(),
                    }
                    for weight, bias in zip(self.weights, self.biases)
                ]
            }
        else:
            assert self.vectors is not None and self.vector_labels is not None
            payload["params"] = {
                "vectors": self.vectors.round(5).tolist(),
                "labels": self.vector_labels.astype(int).tolist(),
            }
        return payload

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        return target

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, source: str = "local") -> CustomModel:
        if payload.get("format") != MODEL_FORMAT:
            raise ModelError("不是 GestureOS 模型文件（format 字段不匹配）")
        try:
            version = int(payload.get("version", 0))
            input_dim = int(payload.get("input_dim", 0))
        except (TypeError, ValueError) as exc:
            raise ModelError("模型版本或输入维度不是整数") from exc
        if version > MODEL_VERSION:
            raise ModelError(f"模型版本 {version} 高于当前程序支持的 {MODEL_VERSION}")
        if input_dim != INPUT_DIM:
            raise ModelError(f"输入维度不匹配：模型为 {input_dim}，需要 {INPUT_DIM}")

        raw_labels = payload.get("labels")
        if not isinstance(raw_labels, list) or not raw_labels:
            raise ModelError("模型缺少 labels")
        if len(raw_labels) > MAX_LABELS:
            raise ModelError(f"标签数量 {len(raw_labels)} 超过上限 {MAX_LABELS}")
        labels = [str(label).strip() for label in raw_labels]
        if any(not label for label in labels):
            raise ModelError("模型包含空标签")
        if len(set(labels)) != len(labels):
            raise ModelError("模型标签存在重复")

        kind = str(payload.get("model_type", "mlp"))
        metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
        try:
            accuracy = float(metrics.get("accuracy", 0.0) or 0.0)
            samples = int(metrics.get("samples", 0) or 0)
        except (TypeError, ValueError):
            accuracy, samples = 0.0, 0
        raw_floors = metrics.get("class_floors")
        class_floors: dict[str, float] = {}
        if isinstance(raw_floors, dict):
            for key, value in raw_floors.items():
                if str(key) in labels:
                    try:
                        floor = float(value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(floor) and 0.0 <= floor <= 1.0:
                        class_floors[str(key)] = floor
        model = cls(
            name=str(payload.get("name") or "model"),
            kind=kind,
            labels=labels,
            accuracy=max(0.0, min(1.0, accuracy)),
            samples=max(0, samples),
            created=str(payload.get("created", "")),
            source=source,
            class_floors=class_floors,
        )

        if kind == "mlp":
            layers = params.get("layers")
            if not isinstance(layers, list) or not 2 <= len(layers) <= MAX_LAYERS:
                raise ModelError(f"MLP 层数必须在 2–{MAX_LAYERS} 之间")
            expected = INPUT_DIM
            total_params = 0
            weights: list[np.ndarray] = []
            biases: list[np.ndarray] = []
            for index, layer in enumerate(layers):
                if not isinstance(layer, dict):
                    raise ModelError(f"第 {index + 1} 层不是对象")
                weight = _as_matrix(layer.get("w"), f"第 {index + 1} 层权重")
                if weight.shape[0] != expected:
                    raise ModelError(
                        f"第 {index + 1} 层输入维度 {weight.shape[0]}，期望 {expected}"
                    )
                if weight.shape[1] > MAX_UNITS:
                    raise ModelError(f"第 {index + 1} 层宽度超过上限 {MAX_UNITS}")
                bias = _as_vector(layer.get("b"), f"第 {index + 1} 层偏置")
                if bias.shape[0] != weight.shape[1]:
                    raise ModelError(
                        f"第 {index + 1} 层偏置长度 {bias.shape[0]} 与宽度 {weight.shape[1]} 不一致"
                    )
                total_params += weight.size + bias.size
                if total_params > MAX_PARAMS:
                    raise ModelError(f"模型参数超过上限 {MAX_PARAMS}")
                weights.append(weight)
                biases.append(bias)
                expected = weight.shape[1]
            if expected != len(labels):
                raise ModelError(f"输出维度 {expected} 与标签数 {len(labels)} 不一致")
            model.weights = weights
            model.biases = biases
        elif kind == "knn":
            raw_vectors = params.get("vectors")
            raw_indices = params.get("labels")
            if not isinstance(raw_vectors, list) or not isinstance(raw_indices, list):
                raise ModelError("KNN 模型缺少 samples 或 labels")
            if len(raw_vectors) > MAX_KNN_SAMPLES:
                raise ModelError(f"KNN 样本数 {len(raw_vectors)} 超过上限 {MAX_KNN_SAMPLES}")
            try:
                vectors = np.asarray(raw_vectors, dtype=np.float64)
                indices = np.asarray(raw_indices, dtype=np.int64)
            except (TypeError, ValueError) as exc:
                raise ModelError(f"KNN 样本格式不正确：{exc}") from exc
            if vectors.ndim != 2 or vectors.shape[1] != INPUT_DIM:
                raise ModelError("KNN 样本维度不正确")
            if len(indices) != len(vectors) or len(vectors) == 0:
                raise ModelError("KNN 样本与标签数量不一致")
            if not np.isfinite(vectors).all():
                raise ModelError("KNN 样本包含非法数值（NaN/Inf）")
            if int(indices.max()) >= len(labels) or int(indices.min()) < 0:
                raise ModelError("KNN 标签索引越界")
            model.vectors = vectors
            model.vector_labels = indices
        else:
            raise ModelError(f"未知模型类型：{kind}")
        return model

    @classmethod
    def load(cls, path: str | Path, *, source: str = "local") -> CustomModel:
        target = Path(path)
        if not target.exists():
            raise ModelError(f"模型文件不存在：{target}")
        if not target.is_file():
            raise ModelError(f"模型路径不是文件：{target}")
        try:
            if target.stat().st_size > MAX_MODEL_BYTES:
                raise ModelError(f"模型文件超过 {MAX_MODEL_BYTES // (1024 * 1024)}MB 上限")
            payload = json.loads(target.read_text(encoding="utf-8"))
        except ModelError:
            raise
        except json.JSONDecodeError as exc:
            raise ModelError(f"模型文件不是合法 JSON：{exc}") from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ModelError(f"模型文件无法读取：{exc}") from exc
        if not isinstance(payload, dict):
            raise ModelError("模型文件根节点必须是 JSON 对象")
        model = cls.from_dict(payload, source=source)
        if not model.name or model.name == "model":
            model.name = target.stem
        return model


def default_model_path() -> Path:
    from gestureos.config_store.store import app_data_dir

    return app_data_dir() / "models" / "custom.gmodel"
