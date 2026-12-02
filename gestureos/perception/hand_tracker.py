from __future__ import annotations

import importlib
import time
from pathlib import Path

import numpy as np
from loguru import logger

from gestureos.perception.smoothing import LandmarkSmoother
from gestureos.types import HandObservation


class ModelNotFoundError(RuntimeError):
    pass


class HandTracker:
    """Thin wrapper around MediaPipe Tasks HandLandmarker with stable local track ids."""

    def __init__(
        self,
        model_path: str | Path,
        max_hands: int = 2,
        mirror: bool = True,
        retention_s: float = 2.0,
    ) -> None:
        self.mirror = mirror
        self._max_hands = max(1, min(4, max_hands))
        self._retention_s = max(1.0, float(retention_s))
        self._ts_ms = 0
        self._next_id = 1
        self._prev: dict[int, tuple[float, float, float, float]] = {}
        self._velocity: dict[int, tuple[float, float]] = {}
        self._smoother = LandmarkSmoother()
        self._landmarker = None
        self._mp = None

        model = Path(model_path)
        if not model.exists():
            raise ModelNotFoundError(
                f"未找到手部模型：{model}\n"
                "请运行 scripts/download_model.py 下载 hand_landmarker.task 到 models/ 目录，"
                "或将模型文件放到该路径。"
            )

        try:
            self._mp = importlib.import_module("mediapipe")
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            def build(delegate):
                kwargs = {"model_asset_path": str(model)}
                if delegate is not None:
                    kwargs["delegate"] = delegate
                base_options = mp_python.BaseOptions(**kwargs)
                return vision.HandLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=self._max_hands,
                    min_hand_detection_confidence=0.5,
                    min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )

            delegate = None
            try:
                delegate = mp_python.BaseOptions.Delegate.GPU
            except Exception:
                pass
            try:
                self._landmarker = vision.HandLandmarker.create_from_options(
                    build(delegate)
                )
                logger.info("HandLandmarker GPU delegate enabled")
            except Exception:
                self._landmarker = vision.HandLandmarker.create_from_options(
                    build(None)
                )
                logger.info("HandLandmarker using CPU delegate")
            logger.info("HandLandmarker ready (max_hands={})", self._max_hands)
        except Exception as exc:  # pragma: no cover - depends on local install
            raise RuntimeError(f"MediaPipe 初始化失败：{exc}") from exc

    @property
    def ready(self) -> bool:
        return self._landmarker is not None

    def process(self, frame_bgr: np.ndarray) -> list[HandObservation]:
        if self._landmarker is None or self._mp is None:
            raise RuntimeError("HandTracker is not initialized")

        height, width = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        now_ms = int(time.monotonic() * 1000)
        self._ts_ms = max(self._ts_ms + 1, now_ms)
        result = self._landmarker.detect_for_video(image, self._ts_ms)

        hands = result.hand_landmarks or []
        handedness = result.handedness or []
        now_s = self._ts_ms / 1000.0

        observations: list[HandObservation] = []
        used_prev: set[int] = set()
        for index, raw in enumerate(hands):
            landmarks = np.array([[lm.x, lm.y, lm.z] for lm in raw], dtype=np.float32)
            label = "Unknown"
            score = 0.0
            if index < len(handedness) and handedness[index]:
                category = handedness[index][0]
                label = category.category_name or "Unknown"
                score = float(category.score)
                if self.mirror:
                    label = {"Left": "Right", "Right": "Left"}.get(label, label)

            centroid = self._centroid(landmarks)
            raw_scale = float(np.linalg.norm(landmarks[9, :2] - landmarks[0, :2]))
            track_id = self._match(centroid, raw_scale, used_prev, now_s)
            used_prev.add(track_id)
            previous = self._prev.get(track_id)
            if previous and now_s > previous[3]:
                dt = now_s - previous[3]
                self._velocity[track_id] = (
                    (centroid[0] - previous[0]) / dt,
                    (centroid[1] - previous[1]) / dt,
                )
            self._prev[track_id] = (centroid[0], centroid[1], raw_scale, now_s)

            smooth = self._smoother(track_id, landmarks, now_s)
            bbox = (
                float(smooth[:, 0].min()),
                float(smooth[:, 1].min()),
                float(smooth[:, 0].max()),
                float(smooth[:, 1].max()),
            )
            scale = float(np.linalg.norm(smooth[9, :2] - smooth[0, :2]))
            observations.append(
                HandObservation(
                    track_id=track_id,
                    landmarks=smooth,
                    handedness=label,
                    confidence=score,
                    bbox=bbox,
                    scale=scale,
                    centroid=centroid,
                    frame_size=(width, height),
                    raw_landmarks=landmarks.copy(),
                )
            )

        self._cleanup(now_s, {obs.track_id for obs in observations})
        return observations

    def _centroid(self, landmarks: np.ndarray) -> tuple[float, float]:
        palm = landmarks[[0, 5, 9, 13, 17], :2]
        return float(palm[:, 0].mean()), float(palm[:, 1].mean())

    def _match(
        self, centroid: tuple[float, float], scale: float, used: set[int], now_s: float
    ) -> int:
        # Fast single-hand motion (a quick wave) can jump further than the
        # nearest-neighbour gate; if there is exactly one recent track, keep
        # its identity instead of starting a new track and losing the gesture.
        if not used:
            recent = [
                (track_id, prev)
                for track_id, prev in self._prev.items()
                if now_s - prev[3] <= 0.45
            ]
            if len(recent) == 1:
                track_id, (_px, _py, prev_scale, _seen) = recent[0]
                ratio = scale / max(prev_scale, 1e-6)
                if 0.6 <= ratio <= 1.7:
                    return track_id

        best_id = -1
        best_score = 1e9
        for track_id, (px, py, prev_scale, seen) in self._prev.items():
            if track_id in used:
                continue
            vx, vy = self._velocity.get(track_id, (0.0, 0.0))
            lead = min(now_s - seen, 0.12)
            px += vx * lead
            py += vy * lead
            dist = float(np.hypot(centroid[0] - px, centroid[1] - py))
            scale_penalty = abs(scale - prev_scale) / max(prev_scale, 1e-6)
            score = dist + 0.05 * scale_penalty
            if score < best_score:
                best_id, best_score = track_id, score
        if best_id != -1 and best_score < 0.24:
            return best_id
        self._next_id += 1
        return self._next_id

    def _cleanup(self, now_s: float, active_ids: set[int]) -> None:
        stale = [
            tid
            for tid, (_x, _y, _s, seen) in self._prev.items()
            if now_s - seen > self._retention_s
        ]
        removed = False
        for tid in stale:
            if tid not in active_ids:
                self._prev.pop(tid, None)
                self._velocity.pop(tid, None)
                removed = True
        if removed:
            self._smoother.retain(set(self._prev))

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                logger.exception("Failed to close HandLandmarker")
            self._landmarker = None
