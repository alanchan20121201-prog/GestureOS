from __future__ import annotations

from gestureos.config_store.models import AppConfig, Binding, Settings
from gestureos.decision.guard import Guard
from gestureos.decision.mapper import ActionMapper
from gestureos.decision.state_machine import StateMachine
from gestureos.recognition.registry import ALL_GESTURE_IDS
from gestureos.types import AppState, GestureMetrics


class FakeExecutor:
    def __init__(self) -> None:
        self.calls = []

    def execute(self, action) -> bool:
        self.calls.append(action)
        return True


def make_machine() -> tuple[StateMachine, FakeExecutor]:
    config = AppConfig(
        settings=Settings(dwell_ms=200, global_cooldown_ms=0),
        enabled_gestures=list(ALL_GESTURE_IDS),
        bindings=[
            Binding(gesture="snap", action="screenshot", cooldown_ms=1200),
            Binding(gesture="fist", action="hotkey", params={"keys": ["space"]}),
        ],
    )
    executor = FakeExecutor()
    mapper = ActionMapper(config)
    guard = Guard(config.settings)
    machine = StateMachine(config, mapper, executor, guard)
    return machine, executor


def test_snap_fires_once_then_cooldown() -> None:
    machine, executor = make_machine()
    metrics = GestureMetrics(confidence=0.95, speed=5.0)
    action = machine.update("snap", metrics, 1000)
    assert action is not None and action.action == "screenshot"
    assert len(executor.calls) == 1
    assert machine.update("snap", metrics, 1020) is None
    assert len(executor.calls) == 1


def test_static_gesture_needs_dwell() -> None:
    machine, executor = make_machine()
    metrics = GestureMetrics(confidence=0.95)
    assert machine.update("fist", metrics, 1000) is None
    assert machine.update("fist", metrics, 1200) is None
    action = machine.update("fist", metrics, 1301)
    assert action is not None and action.action == "hotkey"
    assert len(executor.calls) == 1
    assert machine.update("fist", metrics, 1400) is None


def test_low_confidence_blocks_gesture() -> None:
    machine, executor = make_machine()
    assert machine.update("fist", GestureMetrics(confidence=0.2), 1000) is None
    assert executor.calls == []


def test_unbound_gesture_does_not_execute() -> None:
    machine, executor = make_machine()
    assert machine.update("ok", GestureMetrics(confidence=0.95), 1000) is None
    assert machine.update("ok", GestureMetrics(confidence=0.95), 1300) is None
    assert executor.calls == []


def test_hand_lost_resets_episode() -> None:
    machine, _ = make_machine()
    machine.update("fist", GestureMetrics(confidence=0.95), 1000)
    machine.on_hand_lost()
    assert machine.state == AppState.IDLE
    assert machine.episode is None


def test_owner_lock_guards_actions() -> None:
    machine, executor = make_machine()
    machine.notify_owner_locked(1000)
    assert machine.state == AppState.ACTIVE
    assert machine.update("fist", GestureMetrics(confidence=0.95), 1100) is None
    assert executor.calls == []
    assert machine.update("fist", GestureMetrics(confidence=0.95), 1500) is None
    assert machine.update("fist", GestureMetrics(confidence=0.95), 1800) is not None


def test_custom_model_confidence_skips_global_gate() -> None:
    guard = Guard(Settings())
    assert guard.confidence_ok(GestureMetrics(confidence=0.60, source="custom"))
    assert not guard.confidence_ok(GestureMetrics(confidence=0.60))


def test_fist_after_snap_is_suppressed() -> None:
    machine, executor = make_machine()
    snap = GestureMetrics(confidence=0.95, speed=5.0)
    fist = GestureMetrics(confidence=0.95)
    palm = GestureMetrics(confidence=0.95)
    assert machine.update("snap", snap, 1000) is not None
    # Holding a fist after the screenshot must not trigger play/pause.
    assert machine.update("fist", fist, 1400) is None
    assert machine.update("fist", fist, 1800) is None
    assert len(executor.calls) == 1
    # Leaving the fist re-arms it.
    machine.update("palm_open", palm, 1900)
    assert machine.update("fist", fist, 2000) is None
    action = machine.update("fist", fist, 2350)
    assert action is not None
    assert len(executor.calls) == 2


def test_held_static_gesture_fires_once() -> None:
    machine, executor = make_machine()
    fist = GestureMetrics(confidence=0.95)
    machine.update("fist", fist, 1000)
    machine.update("fist", fist, 1200)
    assert machine.update("fist", fist, 1301) is not None
    # Still holding the same fist must not repeat play/pause.
    assert machine.update("fist", fist, 1600) is None
    assert machine.update("fist", fist, 2000) is None
    machine.update(None, fist, 2100)  # release
    machine.update("fist", fist, 2200)
    assert machine.update("fist", fist, 2501) is not None


def test_suspend_and_resume() -> None:
    machine, _ = make_machine()
    machine.suspend()
    assert machine.update("snap", GestureMetrics(confidence=0.99, speed=5.0), 2000) is None
    machine.resume()
    assert machine.state == AppState.IDLE


def _palm_machine(palm_wake_only: bool) -> tuple[StateMachine, FakeExecutor]:
    config = AppConfig(
        settings=Settings(dwell_ms=0, global_cooldown_ms=0, palm_wake_only=palm_wake_only),
        enabled_gestures=list(ALL_GESTURE_IDS),
        bindings=[Binding(gesture="palm_open", action="hotkey", params={"keys": ["space"]})],
    )
    executor = FakeExecutor()
    machine = StateMachine(config, ActionMapper(config), executor, Guard(config.settings))
    return machine, executor


def test_palm_wake_does_not_fire_binding_when_wake_only() -> None:
    machine, executor = _palm_machine(True)
    metrics = GestureMetrics(confidence=0.95)
    assert machine.update("palm_open", metrics, 1000) is None
    assert machine.update("palm_open", metrics, 1250) is None  # waking up
    assert machine.state == AppState.ACTIVE
    for timestamp in (1300, 1500, 2000):
        assert machine.update("palm_open", metrics, timestamp) is None
    assert executor.calls == []


def test_palm_fires_binding_when_wake_only_disabled() -> None:
    machine, executor = _palm_machine(False)
    metrics = GestureMetrics(confidence=0.95)
    machine.update("palm_open", metrics, 1000)
    machine.update("palm_open", metrics, 1250)  # wake
    machine.update("palm_open", metrics, 1300)  # episode starts
    action = machine.update("palm_open", metrics, 1600)
    assert action is not None
    assert len(executor.calls) == 1


def test_snap_right_after_wake_is_allowed() -> None:
    machine, executor = make_machine()
    palm = GestureMetrics(confidence=0.95)
    snap = GestureMetrics(confidence=0.95, speed=5.0)
    machine.update("palm_open", palm, 1000)
    machine.update("palm_open", palm, 1250)  # wake; static guard until 1600
    action = machine.update("snap", snap, 1350)
    assert action is not None
    assert len(executor.calls) == 1


def test_gesture_right_after_wake_is_ignored() -> None:
    machine, executor = make_machine()
    palm = GestureMetrics(confidence=0.95)
    fist = GestureMetrics(confidence=0.95)
    machine.update("palm_open", palm, 1000)
    machine.update("palm_open", palm, 1250)  # wake guard until 1600
    assert machine.update("fist", fist, 1400) is None
    assert executor.calls == []
    assert machine.update("fist", fist, 1700) is None  # episode starts
    assert machine.update("fist", fist, 2000) is not None


def test_static_gesture_needs_two_votes() -> None:
    machine, executor = make_machine()
    metrics = GestureMetrics(confidence=0.95)
    machine.update("fist", metrics, 900)
    machine.update("ok", metrics, 1000)  # different pose breaks the fist votes
    assert machine.update("fist", metrics, 1301) is None
    assert machine.update("fist", metrics, 1601) is not None


def test_held_volume_repeats_with_accelerating_intervals() -> None:
    config = AppConfig(
        settings=Settings(dwell_ms=150, global_cooldown_ms=0),
        enabled_gestures=list(ALL_GESTURE_IDS),
        bindings=[Binding(gesture="thumb_up", action="volume_up")],
    )
    executor = FakeExecutor()
    machine = StateMachine(config, ActionMapper(config), executor, Guard(config.settings))
    metrics = GestureMetrics(confidence=0.95)
    assert machine.update("thumb_up", metrics, 1000) is None
    assert machine.update("thumb_up", metrics, 1050) is None
    assert machine.update("thumb_up", metrics, 1210) is not None  # dwell 200ms
    assert machine.update("thumb_up", metrics, 1300) is None
    assert machine.update("thumb_up", metrics, 2210) is not None
    assert machine.update("thumb_up", metrics, 2811) is not None
    assert machine.update("thumb_up", metrics, 3212) is not None
    assert len(executor.calls) == 4


def test_fast_motion_shortens_dwell() -> None:
    machine, executor = make_machine()
    fist = GestureMetrics(confidence=0.95, fast_motion=True)
    machine.update("fist", fist, 1000)
    machine.update("fist", fist, 1040)
    assert machine.update("fist", fist, 1075) is not None
    assert len(executor.calls) == 1

    slow, other = make_machine()
    normal = GestureMetrics(confidence=0.95)
    slow.update("fist", normal, 1000)
    slow.update("fist", normal, 1040)
    assert slow.update("fist", normal, 1075) is None
