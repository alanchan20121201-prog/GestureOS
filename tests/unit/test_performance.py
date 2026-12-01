from __future__ import annotations

from gestureos.performance import PROFILES, profile_for


def test_profiles_trade_latency_for_cpu() -> None:
    full = profile_for("full")
    balanced = profile_for("balanced")
    performance = profile_for("performance")
    eco = profile_for("eco")

    assert full.target_fps == 0.0  # unlimited: follow the camera
    assert balanced.target_fps == 0.0  # default keeps full inference quality
    assert performance.target_fps > eco.target_fps
    assert full.preview_fps > performance.preview_fps > eco.preview_fps
    assert eco.target_fps >= 5.0


def test_unknown_mode_falls_back_to_balanced() -> None:
    assert profile_for("nonsense").mode == "balanced"
    assert profile_for(None).mode == "balanced"
    assert set(PROFILES) == {"full", "balanced", "performance", "eco"}
