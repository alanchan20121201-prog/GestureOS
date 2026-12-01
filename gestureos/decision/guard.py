from __future__ import annotations

from gestureos.config_store.models import Settings
from gestureos.types import GestureMetrics

_SENSITIVITY_DELTA = {"low": -0.08, "medium": 0.0, "high": 0.08}
_MIN_GESTURE_COOLDOWN = 700


class Guard:
    """Confidence, speed, context and cooldown gates."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._context_allowed = True
        self._last_global_ms = -10_000
        self._last_gesture_ms: dict[str, int] = {}
        self._gesture_cooldown_ms: dict[str, int] = {}

    def set_settings(self, settings: Settings) -> None:
        self.settings = settings

    def set_context_allowed(self, allowed: bool) -> None:
        self._context_allowed = allowed

    def context_allowed(self) -> bool:
        return self._context_allowed

    def effective_confidence(self) -> float:
        value = self.settings.min_confidence + _SENSITIVITY_DELTA.get(self.settings.sensitivity, 0.0)
        return max(0.55, min(0.98, value))

    def confidence_ok(self, metrics: GestureMetrics) -> bool:
        if metrics.source == "custom":
            # A custom model's probability is not comparable to the detector
            # confidence. The classifier already enforced the model floor, so
            # re-applying the global 0.80 gate would silently drop correct
            # predictions (e.g. a fast pinch at 0.65).
            return metrics.confidence >= 0.35
        return metrics.confidence >= self.effective_confidence()

    def speed_ok(self, gesture: str, metrics: GestureMetrics) -> bool:
        if gesture == "snap":
            return metrics.speed >= 1.5
        if gesture in {"swipe_left", "swipe_right"}:
            return metrics.speed >= 0.8
        return True

    def ready(self, gesture: str, cooldown_ms: int | None, now_ms: int) -> bool:
        if not self._context_allowed:
            return False
        if now_ms - self._last_global_ms < self.settings.global_cooldown_ms:
            return False
        last = self._last_gesture_ms.get(gesture, -10_000)
        wait = max(cooldown_ms or 0, self._gesture_cooldown_ms.get(gesture, _MIN_GESTURE_COOLDOWN))
        return now_ms - last >= wait

    def enter(self, gesture: str, cooldown_ms: int | None, now_ms: int) -> None:
        self._last_global_ms = now_ms
        self._last_gesture_ms[gesture] = now_ms
        self._gesture_cooldown_ms[gesture] = max(cooldown_ms or 0, _MIN_GESTURE_COOLDOWN)

    def reset(self) -> None:
        self._last_global_ms = -10_000
        self._last_gesture_ms.clear()
        self._gesture_cooldown_ms.clear()
