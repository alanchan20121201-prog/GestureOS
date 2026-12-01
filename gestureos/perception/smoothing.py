from __future__ import annotations

import math

import numpy as np


class _LowPass:
    __slots__ = ("y", "initialized")

    def __init__(self) -> None:
        self.y = 0.0
        self.initialized = False

    def __call__(self, x: float, alpha: float) -> float:
        if not self.initialized:
            self.y = x
            self.initialized = True
        else:
            self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y


class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al.), good for hand landmarks."""

    __slots__ = ("min_cutoff", "beta", "d_cutoff", "_x", "_dx", "_t")

    def __init__(self, min_cutoff: float = 2.5, beta: float = 0.02, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = _LowPass()
        self._dx = _LowPass()
        self._t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def __call__(self, value: float, timestamp: float) -> float:
        if self._t is None:
            self._t = timestamp
            self._x(value, 1.0)
            self._dx(0.0, 1.0)
            return value

        dt = max(timestamp - self._t, 1e-6)
        self._t = timestamp
        prev = self._x.y
        derivative = (value - prev) / dt
        edx = self._dx(derivative, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x(value, self._alpha(cutoff, dt))


class LandmarkSmoother:
    """Per-track One Euro filtering for the 21x3 landmark matrix."""

    def __init__(self) -> None:
        self._filters: dict[int, list[OneEuroFilter]] = {}

    def reset(self) -> None:
        self._filters.clear()

    def __call__(self, track_id: int, landmarks: np.ndarray, timestamp: float) -> np.ndarray:
        filters = self._filters.get(track_id)
        if filters is None:
            filters = [OneEuroFilter() for _ in range(63)]
            self._filters[track_id] = filters
        flat = landmarks.reshape(-1)
        out = np.empty_like(flat)
        for index, value in enumerate(flat):
            out[index] = filters[index](float(value), timestamp)
        return out.reshape(21, 3)

    def retain(self, active_track_ids: set[int]) -> None:
        for track_id in list(self._filters):
            if track_id not in active_track_ids:
                del self._filters[track_id]
