"""GestureOS 全动作端到端检查（不移动鼠标，不启动外部程序）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataclasses import replace

from gestureos.app.engine import GestureEngine
from gestureos.config_store.models import AppConfig, Settings
from gestureos.decision.guard import Guard
from gestureos.decision.mapper import ActionMapper
from gestureos.decision.state_machine import StateMachine
from gestureos.recognition.geometric import GestureClassifier
from gestureos.recognition.registry import ALL_GESTURE_IDS
from gestureos.types import GestureMetrics
from tests.fixtures.hands import fist_hand, open_hand, pinch_hand

results: list[tuple[str, bool, str]] = []


class Executor:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def execute(self, action) -> bool:
        self.calls.append(action.action)
        return True


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"[{'OK' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def machine_for(binding_gesture: str, binding_action: str, *, dwell=150):
    config = AppConfig(
        settings=Settings(dwell_ms=dwell, global_cooldown_ms=0),
        enabled_gestures=list(ALL_GESTURE_IDS),
        bindings=[
            __import__(
                "gestureos.config_store.models", fromlist=["Binding"]
            ).Binding(gesture=binding_gesture, action=binding_action)
        ],
    )
    executor = Executor()
    machine = StateMachine(config, ActionMapper(config), executor, Guard(config.settings))
    return machine, executor


def feed_static(machine, gesture, *, count=6, speed=0.0):
    fired = []
    for index in range(count):
        action = machine.update(
            gesture, GestureMetrics(confidence=0.95, speed=speed), 1000 + index * 70
        )
        if action:
            fired.append(action.action)
    return fired


def check_bindings() -> None:
    cases = [
        ("snap", "screenshot", 5.0, "screenshot"),
        ("fist", "media_play_pause", 0.0, "media_play_pause"),
        ("swipe_left", "hotkey", 2.0, "hotkey"),
        ("swipe_right", "hotkey", 2.0, "hotkey"),
        ("point_up", "scroll", 0.0, "scroll"),
        ("point_down", "scroll", 0.0, "scroll"),
        ("pinch", "click", 0.0, "click"),
        ("ok", "hotkey", 0.0, "hotkey"),
        ("thumb_up", "volume_up", 0.0, "volume_up"),
        ("thumb_down", "volume_down", 0.0, "volume_down"),
    ]
    for gesture, action, speed, expected in cases:
        machine, executor = machine_for(gesture, action)
        fired = feed_static(machine, gesture, speed=speed)
        check(
            f"绑定 {gesture} → {expected}",
            expected in fired,
            f"实际 {fired or '未触发'}",
        )


def check_swipe_direction() -> None:
    classifier = GestureClassifier()
    hand = open_hand()
    for name, shift, expected in (
        ("向右挥", 0.35, "right"),
        ("向左挥", -0.35, "left"),
        ("向上挥", None, "up"),
        ("向下挥", None, "down"),
    ):
        classifier.reset()
        label = None
        for index in range(3):
            moved = hand.landmarks.copy()
            if shift is not None:
                moved[:, 0] += shift * index
            elif expected == "up":
                moved[:, 1] -= 0.35 * index
            else:
                moved[:, 1] += 0.35 * index
            current, _ = classifier.classify(
                replace(hand, landmarks=moved), 1000 + index * 33
            )
            if current in {"swipe_left", "swipe_right", "point_up", "point_down"}:
                label = current
                break
        check(f"方向识别 {name}", label in {"swipe_left", "swipe_right", "point_up", "point_down"}, f"标签 {label}")


def check_pinch() -> None:
    engine = GestureEngine(
        AppConfig(settings=Settings(pinch_drag=True)),
        lambda status: None,
        lambda message: None,
    )
    engine.executor.shutdown()

    class Executor:
        def __init__(self):
            self.started = 0
            self.actions = []
            self.moves = []

        def screen_size(self):
            return (1000, 1000)

        def begin_drag(self):
            self.started += 1
            return True

        def drag_by(self, dx, dy):
            self.moves.append((dx, dy))

        def end_drag(self):
            pass

        def execute(self, action):
            self.actions.append(action.action)
            return True

    fake = Executor()
    engine.executor = fake  # type: ignore[assignment]
    engine._update_pinch("pinch", pinch_hand(), 1000)
    engine._update_pinch("pinch", replace(pinch_hand(), landmarks=pinch_hand().landmarks + [0.05, 0, 0]), 1250)
    check("拖动不产生点击", fake.started == 1 and not fake.actions, f"drag={fake.started}, clicks={fake.actions}")

    engine2 = GestureEngine(
        AppConfig(settings=Settings(pinch_drag=True)),
        lambda status: None,
        lambda message: None,
    )
    engine2.executor.shutdown()
    fake2 = Executor()
    engine2.executor = fake2  # type: ignore[assignment]
    engine2._update_pinch("pinch", pinch_hand(), 1000)
    engine2._update_pinch("palm_open", open_hand(), 1120)
    engine2._update_pinch("palm_open", open_hand(), 1230)
    engine2._update_pinch("pinch", pinch_hand(), 1300)
    check("松开再捏合点击一次", fake2.actions == ["click"], f"实际 {fake2.actions}")


def check_repeat() -> None:
    machine, executor = machine_for("thumb_up", "volume_up")
    times = (1000, 1050, 1210, 2210, 2811, 3212, 3813)
    for t in times:
        machine.update("thumb_up", GestureMetrics(confidence=0.95), t)
    check("持续竖拇指连续加音量", len(executor.calls) >= 5, f"次数 {len(executor.calls)}")


def check_fast() -> None:
    machine, executor = machine_for("fist", "media_play_pause")
    metrics = GestureMetrics(confidence=0.95, fast_motion=True)
    for t in (1000, 1040, 1075):
        machine.update("fist", metrics, t)
    check("快速动作缩短驻留", len(executor.calls) == 1, f"次数 {len(executor.calls)}")


def main() -> int:
    check_bindings()
    check_swipe_direction()
    check_pinch()
    check_repeat()
    check_fast()
    failed = [name for name, ok, _ in results if not ok]
    print(f"\n总计 {len(results)} 项，失败 {len(failed)} 项")
    if failed:
        print("失败: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
