from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class AppState(str, Enum):
    BOOT = "BOOT"
    IDLE = "IDLE"
    ACTIVE = "ACTIVE"
    EPISODE = "EPISODE"
    COOLDOWN = "COOLDOWN"
    SUSPENDED = "SUSPENDED"
    CALIBRATING = "CALIBRATING"
    FAULT = "FAULT"


@dataclass(slots=True)
class HandObservation:
    """One detected hand for one frame."""

    track_id: int
    landmarks: np.ndarray  # (21, 3), normalized image coordinates
    handedness: str  # "Left" / "Right" / "Unknown"
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 (normalized)
    scale: float  # palm scale in normalized units
    centroid: tuple[float, float]
    frame_size: tuple[int, int] = (640, 480)
    raw_landmarks: np.ndarray | None = None  # unsmoothed; for responsive display


@dataclass(slots=True)
class GestureMetrics:
    confidence: float = 0.0
    openness: float = 0.0
    pinch: float = 1.0
    speed: float = 0.0
    direction: str = "none"
    handedness: str = "unknown"
    track_id: int = -1
    palm_facing: float = 0.0
    finger_count: int = 0
    timestamp_ms: int = 0
    tip_distance: float = 0.0
    spread: float = 0.0
    open_score: float = 0.0
    source: str = "builtin"  # "builtin" | "custom"
    fast_motion: bool = False
    gesture_source: str = "hand"


@dataclass(slots=True)
class Action:
    gesture: str
    action: str
    params: dict[str, Any] = field(default_factory=dict)
    binding_priority: int = 5
    require_confirm: bool = False
    cooldown_ms: int | None = None


@dataclass(slots=True)
class Status:
    state: AppState
    gesture: str | None
    confidence: float
    fps: float
    hands: int
    action: str | None
    multi_person: bool
    owner_locked: bool
    message: str = ""
    latency_ms: float = 0.0
