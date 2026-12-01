from __future__ import annotations

from gestureos.app.engine import GestureEngine
from gestureos.config_store.models import AppConfig
from tests.fixtures.hands import open_hand


def _engine(**kwargs):
    return GestureEngine(
        kwargs.pop("config", AppConfig()),
        lambda status: None,
        lambda message: None,
        kwargs.pop("on_sample", None),
        kwargs.pop("on_done", None),
    )


def test_missing_custom_model_falls_back_to_builtin() -> None:
    config = AppConfig()
    config.settings.model_mode = "custom"
    config.settings.model_path = "Z:/definitely/missing.gmodel"
    engine = _engine(config=config)
    assert engine.custom_model is None


def test_collection_emits_samples_then_finishes() -> None:
    labels: list[str] = []
    done: list[tuple[str, int]] = []
    engine = _engine(on_sample=lambda label, vector: labels.append(label), on_done=lambda l, c: done.append((l, c)))

    assert engine.start_collection("fist", 1000)
    assert engine.collecting
    deadline = engine._collect[1]
    engine._maybe_collect(open_hand(), deadline - 500)
    engine._maybe_collect(open_hand(), deadline - 490)  # throttled (<50ms)
    assert labels == ["fist"]
    engine._maybe_collect(open_hand(), deadline + 1)
    assert not engine.collecting
    assert done == [("fist", 1)]
