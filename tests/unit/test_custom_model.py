from __future__ import annotations

import json

import numpy as np
import pytest

from gestureos.recognition.custom_model import (
    INPUT_DIM,
    CustomModel,
    ModelError,
    normalize_landmarks,
)
from gestureos.training.dataset import SampleDataset
from gestureos.training.trainer import DatasetError, train_model
from tests.fixtures.hands import fist_hand, open_hand, victory_hand


def _vector(observation, rng: np.random.Generator) -> np.ndarray:
    base = normalize_landmarks(observation)
    return base + rng.normal(0.0, 0.008, base.shape)


def _samples(per_class: int = 26) -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(7)
    samples: list[tuple[str, np.ndarray]] = []
    for label, factory in (("palm_open", open_hand), ("fist", fist_hand), ("victory", victory_hand)):
        for _ in range(per_class):
            dx = float(rng.uniform(-0.04, 0.04))
            samples.append((label, _vector(factory(dx=dx) if factory is open_hand else factory(), rng)))
    return samples


def test_normalize_is_translation_and_scale_invariant() -> None:
    a = normalize_landmarks(open_hand())
    b = normalize_landmarks(open_hand(dx=0.12))
    assert a.shape == (INPUT_DIM,)
    assert np.allclose(a, b, atol=1e-3)


def test_knn_roundtrip(tmp_path) -> None:
    samples = _samples()
    result = train_model(samples, kind="knn", name="knn-test")
    assert result.accuracy >= 0.85
    path = result.model.save(tmp_path / "knn.gmodel")
    loaded = CustomModel.load(path)
    assert loaded.kind == "knn"
    assert loaded.labels == sorted({"palm_open", "fist", "victory"})

    rng = np.random.default_rng(3)
    vector = _vector(fist_hand(), rng)
    label, score = loaded.predict(vector)
    assert label == "fist"
    assert 0.0 < score <= 1.0


def test_mlp_roundtrip(tmp_path) -> None:
    samples = _samples(34)
    result = train_model(samples, kind="mlp", epochs=160, name="mlp-test")
    assert result.accuracy >= 0.85
    path = result.model.save(tmp_path / "mlp.gmodel")
    loaded = CustomModel.load(path)
    assert loaded.kind == "mlp"
    rng = np.random.default_rng(11)
    label, score = loaded.predict(_vector(open_hand(), rng))
    assert label == "palm_open"
    assert score > 0.4


def test_invalid_model_rejected(tmp_path) -> None:
    bad = tmp_path / "bad.gmodel"
    bad.write_text(json.dumps({"format": "something-else"}), encoding="utf-8")
    with pytest.raises(ModelError):
        CustomModel.load(bad)


def test_training_requires_enough_samples() -> None:
    samples = [("fist", np.zeros(INPUT_DIM)) for _ in range(3)]
    with pytest.raises(DatasetError):
        train_model(samples)


def test_dataset_roundtrip(tmp_path) -> None:
    dataset = SampleDataset(tmp_path / "samples.jsonl")
    rng = np.random.default_rng(5)
    for _ in range(4):
        dataset.add("fist", _vector(fist_hand(), rng))
    dataset.add("palm_open", _vector(open_hand(), rng))
    assert dataset.counts() == {"fist": 4, "palm_open": 1}
    assert dataset.total() == 5
    assert len(dataset.load()) == 5
    assert dataset.clear("fist") == 4
    assert dataset.counts() == {"palm_open": 1}


def test_class_floors_survive_serialization() -> None:
    from gestureos.recognition.custom_model import INPUT_DIM, CustomModel

    model = CustomModel(
        name="test", kind="knn", labels=["fist", "pinch"],
        vectors=np.zeros((2, INPUT_DIM)),
        vector_labels=np.asarray([0, 1], dtype=int),
        class_floors={"fist": 0.42, "pinch": 0.68},
    )
    restored = CustomModel.from_dict(model.to_dict())
    assert restored.class_floors == {"fist": 0.42, "pinch": 0.68}
