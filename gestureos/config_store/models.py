from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    dominant_hand: Literal["auto", "left", "right"] = "auto"
    sensitivity: Literal["low", "medium", "high"] = "medium"
    min_confidence: float = Field(default=0.80, ge=0.5, le=0.99)
    dwell_ms: int = Field(default=150, ge=0, le=800)
    global_cooldown_ms: int = Field(default=250, ge=0, le=3000)

    # palm_open is the wake gesture, so by default it must not also fire a
    # binding right after waking the user up.
    palm_wake_only: bool = True
    # A raised index is "1" and index+middle is "2" instead of point/victory.
    # Off by default: those two poses conflict with the more useful
    # point_up/point_down and victory gestures.
    prefer_number_gestures: bool = False
    # Pinch-and-move drags the mouse instead of firing the click binding.
    pinch_drag: bool = False

    multi_person: bool = False
    max_hands: int = Field(default=2, ge=1, le=4)
    allow_takeover: bool = False
    grace_ms: int = Field(default=2000, ge=300, le=10000)
    # Single-person convenience: if the owner briefly leaves the frame, adopt
    # the returning hand without asking for the wake palm again.
    auto_reacquire: bool = True
    reacquire_ms: int = Field(default=15000, ge=2000, le=30000)
    control_roi: tuple[float, float, float, float] = (0.02, 0.02, 0.98, 0.98)

    performance_mode: Literal["full", "balanced", "performance", "eco"] = "balanced"
    show_bystander: bool = True
    show_skeleton: bool = False
    enable_sound: bool = False
    show_window_on_start: bool = True

    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_backend: Literal["auto", "msmf", "dshow"] = "auto"
    show_preview: bool = True
    low_latency_exposure: bool = True
    compact_debug: bool = False
    practice_mode: bool = False
    input_mode: Literal["hand", "face", "eye"] = "hand"
    camera_fps: int = Field(default=30, ge=15, le=120)
    show_orb: bool = True
    mirror: bool = True

    screenshot_dir: str = ""
    screenshot_format: Literal["png", "jpg"] = "png"

    # Custom model (built-in geometric rules vs. a user-trained / downloaded model)
    model_mode: Literal["builtin", "custom"] = "builtin"
    model_path: str = ""
    model_url: str = ""
    model_confidence_floor: float = Field(default=0.50, ge=0.25, le=0.98)

    @field_validator("control_roi")
    @classmethod
    def _normalize_roi(cls, value):
        """Keep the control region ordered and inside the frame.

        A reversed or out-of-range ROI silently disables recognition, so it is
        normalised instead of rejected.
        """
        try:
            x1, y1, x2, y2 = (float(part) for part in value)
        except (TypeError, ValueError):
            return (0.02, 0.02, 0.98, 0.98)
        x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
        y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
        return (x1, y1, x2, y2)

    @field_validator("camera_width", "camera_height")
    @classmethod
    def _clamp_camera_size(cls, value: int) -> int:
        return max(160, min(3840, int(value)))


class Binding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    gesture: str
    action: str
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    cooldown_ms: int | None = None
    priority: int = 5
    require_confirm: bool = False


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: int = 1
    settings: Settings = Field(default_factory=Settings)
    enabled_gestures: list[str] = Field(default_factory=list)
    bindings: list[Binding] = Field(default_factory=list)
