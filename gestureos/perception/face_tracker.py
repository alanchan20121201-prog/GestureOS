"""Face / eye tracking and gesture classification (MediaPipe Face Landmarker)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from gestureos.types import GestureMetrics


@dataclass(slots=True)
class FaceObservation:
    landmarks: np.ndarray
    raw_landmarks: np.ndarray
    frame_size: tuple[int, int] = (480, 360)


class FaceTracker:
    """Runs one FaceLandmarker; both face and eye modes use its outputs."""

    def __init__(self, model_path: str, *, num_faces: int = 1) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        def build(delegate):
            kwargs = {"model_asset_path": model_path}
            if delegate is not None:
                kwargs["delegate"] = delegate
            return vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(**kwargs),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=num_faces,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
            )

        try:
            self._landmarker = vision.FaceLandmarker.create_from_options(
                build(mp.tasks.BaseOptions.Delegate.GPU)
            )
        except Exception:
            self._landmarker = vision.FaceLandmarker.create_from_options(build(None))
        self._last_ts = 0

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass

    def process(self, frame, mode: str) -> tuple[str | None, GestureMetrics, FaceObservation | None]:
        import mediapipe as mp

        height, width = frame.shape[:2]
        timestamp = int(time.monotonic() * 1000)
        if timestamp <= self._last_ts:
            timestamp = self._last_ts + 1
        self._last_ts = timestamp
        rgb = cv2_cvt(frame)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp)
        if not result.face_landmarks:
            return None, GestureMetrics(), None
        points = np.asarray(
            [(p.x, p.y, p.z) for p in result.face_landmarks[0]], dtype=np.float32
        )
        shapes = {
            category.category_name: float(category.score)
            for category in (result.face_blendshapes or [[]])[0]
        }
        center_x = float(points[:, 0].mean())
        center_y = float(points[:, 1].mean())
        face_w = max(float(points[:, 0].max() - points[:, 0].min()), 1e-4)
        face_h = max(float(points[:, 1].max() - points[:, 1].min()), 1e-4)
        gx = gy = 0.0
        if len(points) > 473:
            iris_x = float((points[468, 0] + points[473, 0]) / 2.0)
            iris_y = float((points[468, 1] + points[473, 1]) / 2.0)
            gx = (iris_x - center_x) / face_w
            gy = (iris_y - center_y) / face_h
        label, confidence = self.classify(shapes, gx, gy, mode)
        metrics = GestureMetrics(
            confidence=confidence,
            source="builtin",
            palm_facing=1.0,
            gesture_source=mode,
        )
        observation = FaceObservation(points.copy(), points.copy(), (width, height))
        return label, metrics, observation

    @staticmethod
    def classify(
        shapes: dict[str, float], gx: float, gy: float, mode: str
    ) -> tuple[str | None, float]:
        """Pure rule engine; unit-testable without a camera or model."""
        eye = {
            "eye_blink": "eye_blink",
            "eye_wink": "eye_wink",
            "eye_look_left": "eye_look_left",
            "eye_look_right": "eye_look_right",
            "eye_look_up": "eye_look_up",
            "eye_look_down": "eye_look_down",
        }
        face = {
            "face_smile": "face_smile",
            "face_mouth_open": "face_mouth_open",
            "face_brow_up": "face_brow_up",
        }
        left = shapes.get("eyeBlinkLeft", 0.0)
        right = shapes.get("eyeBlinkRight", 0.0)
        jaw = shapes.get("jawOpen", 0.0)
        brow = shapes.get("browInnerUp", 0.0)
        smile = (shapes.get("mouthSmileLeft", 0.0) + shapes.get("mouthSmileRight", 0.0)) / 2.0

        if mode == "eye":
            if left >= 0.6 and right >= 0.6:
                return eye["eye_blink"], max(left, right)
            if left >= 0.6 and right < 0.3:
                return eye["eye_wink"], left
            if right >= 0.6 and left < 0.3:
                return eye["eye_wink"], right
            if gx >= 0.10:
                return eye["eye_look_right"], min(1.0, gx * 5)
            if gx <= -0.10:
                return eye["eye_look_left"], min(1.0, -gx * 5)
            if gy >= 0.10:
                return eye["eye_look_down"], min(1.0, gy * 5)
            if gy <= -0.10:
                return eye["eye_look_up"], min(1.0, -gy * 5)
            return None, 0.0

        if mode == "face":
            if left >= 0.6 and right >= 0.6:
                return "eye_blink", max(left, right)
            if jaw >= 0.55:
                return face["face_mouth_open"], jaw
            if brow >= 0.5:
                return face["face_brow_up"], brow
            if smile >= 0.45:
                return face["face_smile"], smile
            return None, 0.0

        return None, 0.0


def cv2_cvt(frame):
    import cv2

    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
