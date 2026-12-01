from __future__ import annotations

from gestureos.perception.features import extract
from tests.fixtures.hands import fist_hand, open_hand, pinch_hand, point_hand


def test_openness_open_vs_fist() -> None:
    assert extract(open_hand()).openness > 0.9
    assert extract(fist_hand()).openness < 0.1


def test_pinch_distance() -> None:
    assert extract(open_hand()).pinch > 0.6
    assert extract(pinch_hand()).pinch < 0.1


def test_palm_facing() -> None:
    assert extract(open_hand()).palm_facing > 0.5


def test_finger_count() -> None:
    assert extract(open_hand()).finger_count == 5
    assert extract(fist_hand()).finger_count == 0
    assert extract(point_hand()).finger_count == 1
