from __future__ import annotations

from pathlib import Path

from gestureos.config_store.models import AppConfig, Binding, Settings
from gestureos.decision.mapper import ActionMapper


def test_higher_priority_wins() -> None:
    config = AppConfig(
        settings=Settings(),
        enabled_gestures=["snap"],
        bindings=[
            Binding(gesture="snap", action="hotkey", params={"keys": ["a"]}, priority=5),
            Binding(gesture="snap", action="screenshot", priority=9),
        ],
    )
    action = ActionMapper(config).resolve("snap")
    assert action is not None
    assert action.action == "screenshot"


def test_disabled_binding_is_ignored() -> None:
    config = AppConfig(
        settings=Settings(),
        enabled_gestures=["snap"],
        bindings=[Binding(gesture="snap", action="screenshot", enabled=False)],
    )
    assert ActionMapper(config).resolve("snap") is None


def test_default_config_is_valid() -> None:
    path = Path(__file__).resolve().parents[2] / "config" / "default_bindings.json"
    config = AppConfig.model_validate_json(path.read_text(encoding="utf-8"))
    assert len(config.bindings) >= 10
    assert "snap" in config.enabled_gestures
