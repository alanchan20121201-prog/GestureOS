"""Performance profiles.

Each mode caps how often inference runs (never above the camera's own frame
rate) and how often a preview frame is pushed to the UI.  Targets are time
based rather than fixed frame strides so a slow camera simply runs at its own
rate instead of dropping to an unusable 3 FPS.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PerformanceProfile:
    mode: str
    label: str
    target_fps: float
    preview_fps: float
    description: str


PROFILES: dict[str, PerformanceProfile] = {
    "full": PerformanceProfile("full", "全功能", 0.0, 20.0, "不限制推理（跟随摄像头）· 预览 20 FPS"),
    "balanced": PerformanceProfile(
        "balanced", "均衡", 0.0, 18.0, "不限制推理 · 预览 18 FPS（优先手势响应）"
    ),
    "performance": PerformanceProfile(
        "performance", "性能优先", 10.0, 12.0, "约 10 次推理/秒 · 预览 12 FPS"
    ),
    "eco": PerformanceProfile("eco", "省电", 5.0, 8.0, "约 5 次推理/秒 · 预览 8 FPS"),
}

DEFAULT_MODE = "balanced"


def profile_for(mode: str | None) -> PerformanceProfile:
    return PROFILES.get(mode or DEFAULT_MODE, PROFILES[DEFAULT_MODE])
