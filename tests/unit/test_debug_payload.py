from __future__ import annotations

from dataclasses import replace

import numpy as np

from gestureos.app.engine import GestureEngine
from gestureos.config_store.models import AppConfig, Settings
from gestureos.types import GestureMetrics
from tests.fixtures.hands import pinch_hand


def test_debug_skeleton_uses_raw_landmarks() -> None:
    """Display should follow raw landmarks, recognition keeps smoothed ones."""
    payload: dict = {}
    engine = GestureEngine(
        AppConfig(settings=Settings()),
        lambda status: None,
        lambda message: None,
        on_debug=lambda data: payload.update(data),
    )
    engine.set_preview_enabled(True)
    engine._last_debug = 0.0

    hand = pinch_hand()
    raw = hand.landmarks.copy()
    raw[:, 0] += 0.1
    observed = replace(hand, raw_landmarks=raw)
    metrics = GestureMetrics(confidence=0.9)
    engine._emit_debug(observed, "pinch", metrics, [observed])

    drawn = payload["landmarks"]
    assert drawn is not None
    assert np.allclose(drawn, raw, atol=1e-6)
    assert payload["metrics"] is metrics


def test_adaptive_inference_rate() -> None:
    import time as _time

    from dataclasses import replace as _replace

    engine = GestureEngine(
        AppConfig(settings=Settings()), lambda status: None, lambda message: None
    )
    hand = pinch_hand()
    # Slow/rest: 12 samples with no movement -> 10 fps.
    engine._last_motion_point = hand.landmarks[[0, 5, 9, 13, 17], :2].mean(axis=0).tolist()
    for _ in range(12):
        engine._last_motion_ts = _time.perf_counter() - 0.1
        engine._update_motion(hand, 0)
    assert engine._adaptive_fps == 10.0

    # Fast movement: two samples -> 30 fps.
    moved = hand.landmarks.copy()
    moved[:, 0] += 0.2
    engine._last_motion_ts = _time.perf_counter() - 0.1
    engine._update_motion(_replace(hand, landmarks=moved), 0)
    moved[:, 0] += 0.2
    engine._last_motion_ts = _time.perf_counter() - 0.1
    engine._update_motion(_replace(hand, landmarks=moved), 0)
    assert engine._adaptive_fps == 30.0
