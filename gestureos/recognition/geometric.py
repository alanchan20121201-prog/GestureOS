from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from loguru import logger

from gestureos.perception.features import FeatureSet, extract
from gestureos.recognition.custom_model import CustomModel, normalize_landmarks
from gestureos.types import GestureMetrics, HandObservation


@dataclass(slots=True)
class _Sample:
    t: int
    openness: float
    pinch: float
    cx: float
    cy: float
    scale: float
    facing: float
    tip_distance: float
    ext: dict[str, float]


def robust_open_score(features: FeatureSet) -> float:
    """Combine joint angles with fingertip reach (palm-tilt invariant)."""
    dist_open = float(np.clip((features.tip_distance - 1.15) / 0.65, 0.0, 1.0))
    return float(0.35 * features.openness + 0.65 * dist_open)


class GestureClassifier:
    """Rule-based classifier for the built-in gesture library.

    Static gestures are decided from the current pose; dynamic gestures
    (snap / swipe) are decided from a short history window.
    """

    def __init__(self) -> None:
        self._history: dict[int, deque[_Sample]] = {}
        self._custom_model: CustomModel | None = None
        self._custom_floor = 0.5

    def set_custom_model(self, model: CustomModel | None, floor: float = 0.5) -> None:
        self._custom_model = model
        self._custom_floor = float(np.clip(floor, 0.0, 1.0))
        self._history.clear()

    @property
    def custom_model(self) -> CustomModel | None:
        return self._custom_model

    def reset(self) -> None:
        self._history.clear()
        self._dynamic_block_until = 0

    def classify(
        self,
        observation: HandObservation,
        now_ms: int | None = None,
        *,
        prefer_numbers: bool = False,
    ) -> tuple[str | None, GestureMetrics]:
        now = now_ms if now_ms is not None else int(time.monotonic() * 1000)
        features = extract(observation)
        metrics = self._metrics(observation, features, now)

        history = self._history.setdefault(observation.track_id, deque(maxlen=90))
        history.append(
            _Sample(
                t=now,
                openness=features.openness,
                pinch=features.pinch,
                cx=features.centroid_px[0],
                cy=features.centroid_px[1],
                scale=max(features.scale_px, 1.0),
                facing=features.palm_facing,
                tip_distance=features.tip_distance,
                ext=dict(features.extensions),
            )
        )
        while history and now - history[0].t > 1200:
            history.popleft()

        # Dynamic gestures only need the centroid trajectory, so evaluate them
        # before the palm-facing gate: a fast wave may turn the palm sideways.
        dynamic = self._dynamic(history, features, now, metrics)
        if dynamic is not None:
            # Suppress the return stroke: moving the hand back to its resting
            # position must not fire the opposite gesture.
            self._dynamic_block_until = now + 550
            history.clear()
            history.append(
                _Sample(
                    t=now,
                    openness=features.openness,
                    pinch=features.pinch,
                    cx=features.centroid_px[0],
                    cy=features.centroid_px[1],
                    scale=max(features.scale_px, 1.0),
                    facing=features.palm_facing,
                    tip_distance=features.tip_distance,
                    ext=dict(features.extensions),
                )
            )
            return dynamic, metrics

        if features.palm_facing < 0.20:
            return None, metrics

        static = self._static(observation, features, metrics, prefer_numbers)
        if static is not None:
            static = self._disambiguate(static, features)
        return static, metrics

    @staticmethod
    def _disambiguate(label: str, features) -> str | None:
        """Separate fist from pinch when a custom model confuses them.

        Measured on the user's own 1199 samples:
          fist    openness p95 0.00 (mean 0.04), pinch distance mean 0.29
          pinch   openness p5  0.14 (mean 0.22), pinch distance p95 0.23
        Openness is therefore the reliable separator.
        """
        if label == "pinch" and features.openness < 0.10:
            return "fist"
        if label == "fist" and features.openness >= 0.12 and features.pinch <= 0.28:
            return "pinch"
        return label

    def _metrics(self, observation: HandObservation, features: FeatureSet, now: int) -> GestureMetrics:
        quality = min(1.0, max(0.0, observation.confidence))
        return GestureMetrics(
            confidence=quality,
            openness=features.openness,
            pinch=features.pinch,
            handedness=observation.handedness,
            track_id=observation.track_id,
            palm_facing=features.palm_facing,
            finger_count=features.finger_count,
            timestamp_ms=now,
            tip_distance=features.tip_distance,
            spread=features.spread,
            open_score=robust_open_score(features),
        )

    def _dynamic(
        self,
        history: deque[_Sample],
        features: FeatureSet,
        now: int,
        metrics: GestureMetrics,
    ) -> str | None:
        if now < getattr(self, "_dynamic_block_until", 0):
            return None
        if len(history) < 2:
            return None

        recent = [s for s in history if now - s.t <= 450]
        if len(recent) < 2:
            return None
        oldest = recent[0]
        newest = recent[-1]
        dt = max((newest.t - oldest.t) / 1000.0, 1e-3)

        # Snap: open -> close very fast, then suppress by clearing history.
        peak = max(recent, key=lambda s: s.openness)
        # Lowering the hand after waking produces the same open->close shape;
        # a real snap happens roughly in place. Require less than one palm
        # width of travel during the close.
        drop_move = math.hypot(newest.cx - peak.cx, newest.cy - peak.cy) / max(
            peak.scale, 1.0
        )
        if (
            drop_move <= 1.0
            and peak.openness >= 0.80
            and features.openness <= 0.55
            and newest.openness <= 0.60
            and peak.tip_distance >= 1.55
            and features.tip_distance <= 1.55
        ):
            rise_ms = now - peak.t
            drop = peak.openness - features.openness
            # Allow a partially sampled close: a very fast fist may only be
            # caught mid-way (openness ~0.5) before the hand opens again.
            if drop >= 0.30 and rise_ms <= 380 and drop / max(rise_ms / 1000.0, 1e-3) >= 2.0:
                metrics.speed = drop / max(rise_ms / 1000.0, 1e-3)
                metrics.direction = "close"
                return "snap"

        dx = newest.cx - oldest.cx
        dy = newest.cy - oldest.cy
        scale = max(oldest.scale, 1.0)
        distance = (dx * dx + dy * dy) ** 0.5
        speed = distance / (dt * scale)
        metrics.speed = speed
        if distance >= 0.25 * scale and speed >= 0.8:
            # Natural waves are often slightly diagonal: use the dominant
            # axis (ratio 1.0) instead of requiring a nearly perfect axis.
            if abs(dx) >= abs(dy) and abs(dx) >= 0.18 * scale:
                metrics.direction = "left" if dx < 0 else "right"
                return "swipe_left" if dx < 0 else "swipe_right"
            if abs(dy) > abs(dx) and abs(dy) >= 0.18 * scale:
                metrics.direction = "up" if dy < 0 else "down"
                return "point_up" if dy < 0 else "point_down"
        return None

    def _static(
        self,
        observation: HandObservation,
        features: FeatureSet,
        metrics: GestureMetrics,
        prefer_numbers: bool = False,
    ) -> str | None:
        if self._custom_model is not None:
            return self._custom_static(observation, features, metrics)

        ext = features.extensions
        index, middle, ring, pinky, thumb = (
            ext["index"],
            ext["middle"],
            ext["ring"],
            ext["pinky"],
            ext["thumb"],
        )
        landmark = observation.landmarks
        index_tip_y = float(landmark[8, 1])
        wrist_y = float(landmark[0, 1])
        thumb_tip_y = float(landmark[4, 1])

        # Robust openness: combine joint angles with fingertip reach. The reach
        # metric is invariant to a palm tilted towards the camera, which is the
        # main cause of "open palm looks like a fist" with 2D angles alone.
        open_score = metrics.open_score

        # OK: pinch + three extended fingers. Must run before palm_open/pinch/fist.
        if features.pinch <= 0.30 and min(middle, ring, pinky) >= 0.72:
            return "ok"

        # Thumb up / down: only thumb extended (distance-based, angle is unreliable).
        thumb_reach = float(
            ((landmark[4, 0] - landmark[5, 0]) ** 2 + (landmark[4, 1] - landmark[5, 1]) ** 2) ** 0.5
        )
        normalized_scale = features.scale_px / max(observation.frame_size[0], 1)
        thumb_extended = thumb >= 0.45 or thumb_reach >= 0.45 * max(normalized_scale, 1e-6)
        if thumb_extended and max(index, middle, ring, pinky) <= 0.38:
            if thumb_tip_y < wrist_y - 0.06:
                return "thumb_up"
            if thumb_tip_y > wrist_y + 0.06:
                return "thumb_down"

        # Fist: fingers curled AND fingertips close to the wrist. Requiring both
        # prevents a noisy joint angle from turning an open palm into a fist.
        if (
            open_score <= 0.22
            and max(index, middle, ring, pinky) <= 0.45
            and features.tip_distance <= 1.35
        ):
            return "fist"

        # Pinch: pinch + three curled fingers. Slightly relaxed so a quick tap
        # is caught even when the fingers are not fully closed yet.
        if features.pinch <= 0.30 and max(middle, ring, pinky) <= 0.60:
            return "pinch"

        # Number 4: four fingers up, thumb folded (palm_open requires the thumb out).
        if open_score >= 0.75 and min(index, middle, ring, pinky) >= 0.65 and thumb < 0.45:
            return "num_4"

        if open_score >= 0.75 and min(index, middle, ring, pinky) >= 0.65:
            return "palm_open"

        # Number priority: one raised index is "1", index+middle is "2".
        # Those poses are geometrically identical to point_up / victory, so the
        # user chooses which meaning wins (default: numbers).
        if prefer_numbers:
            if index >= 0.72 and middle >= 0.72 and ring <= 0.38 and pinky <= 0.38:
                return "num_2"
            if index >= 0.72 and max(middle, ring, pinky, thumb) <= 0.45:
                return "num_1"

        # Victory vs number 2: V shape means tips are far apart.
        if index >= 0.72 and middle >= 0.72 and ring <= 0.38 and pinky <= 0.38:
            tip_gap = float(
                ((landmark[8, 0] - landmark[12, 0]) ** 2 + (landmark[8, 1] - landmark[12, 1]) ** 2) ** 0.5
            )
            if tip_gap > 0.45 * max(features.scale_px / max(observation.frame_size[0], 1), 0.05):
                return "victory"
            return "num_2" if prefer_numbers else None

        # Point up / down: only index extended, direction from wrist to tip.
        if index >= 0.72 and max(middle, ring, pinky, thumb) <= 0.45:
            if index_tip_y < wrist_y - 0.10:
                metrics.direction = "up"
                return "point_up"
            if index_tip_y > wrist_y + 0.10:
                metrics.direction = "down"
                return "point_down"
            return "num_1" if prefer_numbers else None

        # Remaining number gestures.
        if index >= 0.7 and middle >= 0.7 and ring >= 0.7 and pinky >= 0.7 and thumb >= 0.7:
            return "num_5"
        if index >= 0.7 and middle >= 0.7 and ring >= 0.7 and pinky >= 0.7:
            return "num_4"
        if index >= 0.7 and middle >= 0.7 and ring >= 0.7 and pinky <= 0.4:
            return "num_3"

        return None

    def _custom_static(
        self,
        observation: HandObservation,
        features: FeatureSet,
        metrics: GestureMetrics,
    ) -> str | None:
        """Static gesture from the user-supplied model.

        The predicted probability replaces the detector confidence so the
        existing guard / dwell / cooldown stack keeps working unchanged.
        """
        if self._custom_model is None or features.palm_facing < 0.12:
            return None
        vector = normalize_landmarks(observation)
        try:
            label, score = self._custom_model.predict(vector)
        except Exception:
            logger.exception("Custom model prediction failed")
            return None
        if not math.isfinite(score):
            return None
        metrics.confidence = float(max(0.0, min(1.0, score)))
        metrics.source = "custom"
        if label is None:
            return None
        floor = max(
            self._custom_floor,
            self._custom_model.class_floors.get(label, 0.0),
        )
        if metrics.confidence < floor:
            return None
        return label
