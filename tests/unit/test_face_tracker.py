from __future__ import annotations

from gestureos.perception.face_tracker import FaceTracker


def test_eye_gestures() -> None:
    blink = {"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.85}
    assert FaceTracker.classify(blink, 0.0, 0.0, "eye")[0] == "eye_blink"
    wink = {"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.1}
    assert FaceTracker.classify(wink, 0.0, 0.0, "eye")[0] == "eye_wink"
    assert FaceTracker.classify({}, 0.2, 0.0, "eye")[0] == "eye_look_right"
    assert FaceTracker.classify({}, -0.2, 0.0, "eye")[0] == "eye_look_left"
    assert FaceTracker.classify({}, 0.0, -0.2, "eye")[0] == "eye_look_up"
    assert FaceTracker.classify({}, 0.0, 0.2, "eye")[0] == "eye_look_down"


def test_face_gestures() -> None:
    assert FaceTracker.classify({"jawOpen": 0.8}, 0.0, 0.0, "face")[0] == "face_mouth_open"
    assert FaceTracker.classify({"browInnerUp": 0.7}, 0.0, 0.0, "face")[0] == "face_brow_up"
    smile = {"mouthSmileLeft": 0.6, "mouthSmileRight": 0.7}
    assert FaceTracker.classify(smile, 0.0, 0.0, "face")[0] == "face_smile"


def test_modes_are_isolated() -> None:
    smile = {"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9}
    assert FaceTracker.classify(smile, 0.0, 0.0, "eye")[0] is None
    assert FaceTracker.classify({}, 0.4, 0.0, "face")[0] is None
