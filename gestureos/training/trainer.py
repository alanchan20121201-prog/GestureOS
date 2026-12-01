from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gestureos.recognition.custom_model import INPUT_DIM, CustomModel, augment
from gestureos.training.dataset import DatasetError, SampleDataset, default_dataset_path

MIN_SAMPLES_PER_CLASS = 8
MAX_TRAIN_SAMPLES = 60_000


@dataclass(slots=True)
class TrainResult:
    model: CustomModel
    accuracy: float
    per_class: dict[str, float] = field(default_factory=dict)
    train_samples: int = 0
    val_samples: int = 0
    seconds: float = 0.0


def _split(
    samples: list[tuple[str, np.ndarray]], rng: np.random.Generator, val_ratio: float = 0.15
) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
    by_label: dict[str, list[np.ndarray]] = {}
    for label, vector in samples:
        by_label.setdefault(label, []).append(vector)

    train: list[tuple[str, np.ndarray]] = []
    val: list[tuple[str, np.ndarray]] = []
    for label, vectors in by_label.items():
        order = rng.permutation(len(vectors))
        vectors = [vectors[i] for i in order]
        if len(vectors) >= 6:
            cut = max(1, int(round(len(vectors) * val_ratio)))
            val.extend((label, vector) for vector in vectors[:cut])
            train.extend((label, vector) for vector in vectors[cut:])
        else:
            train.extend((label, vector) for vector in vectors)
    return train, val


def _encode(samples: list[tuple[str, np.ndarray]], labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    index = {label: i for i, label in enumerate(labels)}
    x = np.stack([vector for _, vector in samples]) if samples else np.zeros((0, INPUT_DIM))
    y = np.asarray([index[label] for label, _ in samples], dtype=int)
    return x, y


def _forward(
    weights: list[np.ndarray], biases: list[np.ndarray], xb: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    activations = [xb]
    pre_activations: list[np.ndarray] = []
    for weight, bias in zip(weights[:-1], biases[:-1]):
        z = activations[-1] @ weight + bias
        pre_activations.append(z)
        activations.append(np.maximum(z, 0.0))
    logits = activations[-1] @ weights[-1] + biases[-1]
    return activations, pre_activations, logits


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _train_mlp(
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    hidden: tuple[int, ...],
    epochs: int,
    lr: float,
    seed: int,
    x_val: np.ndarray | None,
    y_val: np.ndarray | None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    dims = [x.shape[1], *hidden, n_classes]
    weights = [
        rng.normal(0.0, math.sqrt(2.0 / dims[i]), size=(dims[i], dims[i + 1]))
        for i in range(len(dims) - 1)
    ]
    biases = [np.zeros(dims[i + 1]) for i in range(len(dims) - 1)]
    first_moment_w = [np.zeros_like(weight) for weight in weights]
    second_moment_w = [np.zeros_like(weight) for weight in weights]
    first_moment_b = [np.zeros_like(bias) for bias in biases]
    second_moment_b = [np.zeros_like(bias) for bias in biases]

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    weight_decay = 1e-4
    batch = min(32, max(4, len(x)))
    one_hot = np.eye(n_classes)[y]
    step = 0

    best_weights = [weight.copy() for weight in weights]
    best_biases = [bias.copy() for bias in biases]
    best_loss = float("inf")
    patience = 0

    for _epoch in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            indices = order[start : start + batch]
            xb = x[indices]
            yb = one_hot[indices]
            activations, pre_activations, logits = _forward(weights, biases, xb)
            probs = _softmax(logits)
            delta = (probs - yb) / len(indices)

            grad_w: list[np.ndarray] = [np.zeros(0)] * len(weights)
            grad_b: list[np.ndarray] = [np.zeros(0)] * len(biases)
            for layer in reversed(range(len(weights))):
                grad_w[layer] = activations[layer].T @ delta + weight_decay * weights[layer]
                grad_b[layer] = delta.sum(axis=0)
                if layer > 0:
                    delta = (delta @ weights[layer].T) * (pre_activations[layer - 1] > 0.0)

            step += 1
            for layer in range(len(weights)):
                first_moment_w[layer] = beta1 * first_moment_w[layer] + (1 - beta1) * grad_w[layer]
                second_moment_w[layer] = beta2 * second_moment_w[layer] + (1 - beta2) * grad_w[layer] ** 2
                first_moment_b[layer] = beta1 * first_moment_b[layer] + (1 - beta1) * grad_b[layer]
                second_moment_b[layer] = beta2 * second_moment_b[layer] + (1 - beta2) * grad_b[layer] ** 2
                m_w = first_moment_w[layer] / (1 - beta1**step)
                v_w = second_moment_w[layer] / (1 - beta2**step)
                m_b = first_moment_b[layer] / (1 - beta1**step)
                v_b = second_moment_b[layer] / (1 - beta2**step)
                weights[layer] -= lr * m_w / (np.sqrt(v_w) + eps)
                biases[layer] -= lr * m_b / (np.sqrt(v_b) + eps)

        if x_val is not None and y_val is not None and len(x_val):
            _, _, val_logits = _forward(weights, biases, x_val)
            val_probs = _softmax(val_logits)
            val_loss = float(-np.log(np.clip(val_probs[np.arange(len(y_val)), y_val], 1e-9, 1.0)).mean())
        else:
            _, _, train_logits = _forward(weights, biases, x)
            train_probs = _softmax(train_logits)
            val_loss = float(-np.log(np.clip(train_probs[np.arange(len(y)), y], 1e-9, 1.0)).mean())

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_weights = [weight.copy() for weight in weights]
            best_biases = [bias.copy() for bias in biases]
            patience = 0
        else:
            patience += 1
            if patience >= 30:
                break

    return best_weights, best_biases


def train_model(
    samples: list[tuple[str, np.ndarray]],
    *,
    kind: str = "auto",
    hidden: tuple[int, ...] = (64, 32),
    epochs: int = 240,
    lr: float = 3e-3,
    seed: int = 42,
    name: str = "自定义模型",
) -> TrainResult:
    if not samples:
        raise DatasetError("没有可用的训练样本")
    if len(samples) > MAX_TRAIN_SAMPLES:
        raise DatasetError(f"样本数 {len(samples)} 超过上限 {MAX_TRAIN_SAMPLES}，请先清理")

    counts: dict[str, int] = {}
    for label, _ in samples:
        counts[label] = counts.get(label, 0) + 1
    if len(counts) < 2:
        raise DatasetError("至少需要两种不同手势的样本，单手势模型无法区分动作")
    thin = [label for label, count in counts.items() if count < MIN_SAMPLES_PER_CLASS]
    if thin:
        detail = "、".join(f"{label}({counts[label]})" for label in thin)
        raise DatasetError(f"以下手势样本不足 {MIN_SAMPLES_PER_CLASS} 条：{detail}")

    labels = sorted(counts)
    rng = np.random.default_rng(seed)
    train, val = _split(samples, rng)

    resolved_kind = kind
    if kind == "auto":
        resolved_kind = "knn" if min(counts.values()) < 20 else "mlp"

    started = time.perf_counter()
    if resolved_kind == "mlp":
        augmented: list[tuple[str, np.ndarray]] = list(train)
        for label, vector in train:
            for _ in range(2):
                augmented.append((label, augment(vector, rng)))
        x_train, y_train = _encode(augmented, labels)
        if val:
            x_val, y_val = _encode(val, labels)
        else:
            x_val, y_val = None, None
        weights, biases = _train_mlp(
            x_train, y_train, len(labels), hidden, epochs, lr, seed, x_val, y_val
        )
        model = CustomModel(
            name=name,
            kind="mlp",
            labels=labels,
            samples=len(samples),
            weights=weights,
            biases=biases,
        )
        eval_samples = val or train
    else:
        model = CustomModel(
            name=name,
            kind="knn",
            labels=labels,
            samples=len(samples),
            vectors=np.stack([vector for _, vector in train]),
            vector_labels=np.asarray([labels.index(label) for label, _ in train], dtype=int),
        )
        eval_samples = val or train

    correct = 0
    per_class_hits: dict[str, int] = {label: 0 for label in labels}
    per_class_total: dict[str, int] = {label: 0 for label in labels}
    class_scores: dict[str, list[float]] = {label: [] for label in labels}
    for label, vector in eval_samples:
        predicted, score = model.predict(vector)
        per_class_total[label] += 1
        if predicted == label:
            correct += 1
            per_class_hits[label] += 1
            class_scores[label].append(score)
    accuracy = correct / len(eval_samples) if eval_samples else 0.0
    # Per-class confidence floors from the model's own validation scores:
    # difficult classes keep a low floor, easy classes filter noise harder.
    class_floors = {
        label: min(0.75, max(0.40, float(np.percentile(scores, 10))))
        for label, scores in class_scores.items()
        if scores
    }
    model.class_floors = class_floors
    per_class = {
        label: (per_class_hits[label] / per_class_total[label] if per_class_total[label] else 0.0)
        for label in labels
    }
    model.accuracy = accuracy
    return TrainResult(
        model=model,
        accuracy=accuracy,
        per_class=per_class,
        train_samples=len(train),
        val_samples=len(val),
        seconds=time.perf_counter() - started,
    )


def train_from_dataset(
    dataset_path: str | Path | None = None,
    *,
    kind: str = "auto",
    name: str = "自定义模型",
) -> TrainResult:
    dataset = SampleDataset(dataset_path)
    return train_model(dataset.load(), kind=kind, name=name)
