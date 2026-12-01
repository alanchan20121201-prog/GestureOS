from __future__ import annotations

from gestureos.perception.features import extract
from gestureos.recognition.geometric import GestureClassifier
from tests.fixtures.hands import (
    fist_hand,
    num_four_hand,
    num_three_hand,
    open_hand,
    pinch_hand,
    point_hand,
    thumb_hand,
    victory_hand,
)


def _classify(observation, now: int = 1000):
    classifier = GestureClassifier()
    return classifier.classify(observation, now)[0]


def test_static_gestures() -> None:
    assert _classify(open_hand()) == "palm_open"
    assert _classify(fist_hand()) == "fist"
    assert _classify(pinch_hand()) == "pinch"
    assert _classify(pinch_hand(ok=True)) == "ok"
    assert _classify(thumb_hand("up")) == "thumb_up"
    assert _classify(thumb_hand("down")) == "thumb_down"
    assert _classify(point_hand("up")) == "point_up"
    assert _classify(point_hand("down")) == "point_down"
    assert _classify(num_three_hand()) == "num_3"
    assert _classify(num_four_hand()) == "num_4"
    assert _classify(victory_hand()) == "victory"


def test_number_priority_over_point_and_victory() -> None:
    classifier = GestureClassifier()
    assert classifier.classify(point_hand("up"), 1000, prefer_numbers=True)[0] == "num_1"
    assert classifier.classify(point_hand("down"), 1000, prefer_numbers=True)[0] == "num_1"
    assert classifier.classify(victory_hand(), 1000, prefer_numbers=True)[0] == "num_2"
    # Default behaviour keeps the control gestures available.
    assert classifier.classify(point_hand("up"), 1000)[0] == "point_up"
    assert classifier.classify(victory_hand(), 1000)[0] == "victory"


def test_snap_is_fast_close_only() -> None:
    classifier = GestureClassifier()
    for index in range(10):
        classifier.classify(open_hand(), 1000 + index * 33)
    gesture, metrics = classifier.classify(fist_hand(), 1330)
    assert gesture == "snap"
    assert metrics.speed > 2.0


def test_moving_close_is_not_snap() -> None:
    classifier = GestureClassifier()
    for index in range(10):
        classifier.classify(open_hand(), 1000 + index * 33)
    # Lowering the hand moves the palm well over one palm width: not a snap.
    gesture, _ = classifier.classify(fist_hand(dx=0.30), 1330)
    assert gesture != "snap"


def test_slow_close_is_fist_not_snap() -> None:
    classifier = GestureClassifier()
    classifier.classify(open_hand(), 1000)
    gesture, _ = classifier.classify(fist_hand(), 1600)
    assert gesture == "fist"


def test_horizontal_swipe() -> None:
    classifier = GestureClassifier()
    seen: list[str | None] = []
    for index in range(6):
        gesture, metrics = classifier.classify(open_hand(dx=0.03 * index), 1000 + index * 33)
        seen.append(gesture)
        if gesture in {"swipe_left", "swipe_right"}:
            assert metrics.speed > 0.8
            break
    assert "swipe_right" in seen


def test_fist_pinch_labels_are_disambiguated_by_openness() -> None:
    # A custom model often calls a fist "pinch". Real samples: fist openness
    # ~0.00, pinch openness >=0.14.
    assert GestureClassifier._disambiguate("pinch", extract(fist_hand())) == "fist"
    assert GestureClassifier._disambiguate("fist", extract(pinch_hand())) == "pinch"
