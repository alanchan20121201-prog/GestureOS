from __future__ import annotations

from dataclasses import replace

from gestureos.app.engine import GestureEngine
from gestureos.config_store.models import AppConfig, Settings
from tests.fixtures.hands import fist_hand, open_hand, pinch_hand


class FakeExecutor:
    def __init__(self) -> None:
        self.started = 0
        self.ended = 0
        self.moves: list[tuple[float, float]] = []
        self.actions: list = []

    def screen_size(self) -> tuple[int, int]:
        return (1000, 1000)

    def begin_drag(self) -> bool:
        self.started += 1
        return True

    def drag_by(self, dx: float, dy: float) -> None:
        self.moves.append((dx, dy))

    def end_drag(self) -> None:
        self.ended += 1

    def execute(self, action) -> bool:
        self.actions.append(action)
        return True


def _engine(pinch_drag: bool) -> tuple[GestureEngine, FakeExecutor]:
    config = AppConfig(settings=Settings(pinch_drag=pinch_drag))
    engine = GestureEngine(config, lambda status: None, lambda message: None)
    engine.executor.shutdown()
    fake = FakeExecutor()
    engine.executor = fake  # type: ignore[assignment]
    return engine, fake


def _shift(hand, dx: float):
    landmarks = hand.landmarks.copy()
    landmarks[:, 0] += dx
    return replace(hand, landmarks=landmarks)


def test_drag_starts_after_hold_and_moves() -> None:
    engine, fake = _engine(True)
    hand = pinch_hand()
    engine._update_pinch("pinch", hand, 1000)
    assert fake.started == 0  # waiting for the 150ms confirmation

    engine._update_pinch("pinch", hand, 1200)
    assert fake.started == 0  # must move first; a still pinch is not a drag

    engine._update_pinch("pinch", _shift(hand, 0.05), 1250)
    assert fake.started == 1

    engine._update_pinch("pinch", _shift(hand, 0.08), 1300)
    engine.pump_cursor()  # 60Hz pump performs the actual mouse movement
    assert fake.moves
    assert fake.moves[0][0] > 0

    engine._update_pinch("fist", fist_hand(), 1350)  # one flicker frame
    assert fake.ended == 0  # 80ms debounce keeps the drag alive
    engine._update_pinch("fist", fist_hand(), 1450)  # real release
    assert fake.ended == 1
    assert fake.actions == []  # release alone never clicks


def test_drag_disabled_does_nothing() -> None:
    engine, fake = _engine(False)
    hand = pinch_hand()
    engine._update_pinch("pinch", hand, 1000)
    engine._update_pinch("pinch", hand, 1200)
    assert fake.started == 0
    assert fake.moves == []
    assert fake.actions == []


def test_short_pinch_release_does_not_click() -> None:
    # A quick pinch/open is NOT a click. Only release + re-pinch is.
    engine, fake = _engine(True)
    engine._update_pinch("pinch", pinch_hand(), 1000)
    engine._update_pinch("fist", fist_hand(), 1050)
    engine._update_pinch("fist", fist_hand(), 1140)
    assert fake.actions == []
    assert fake.started == 0


def test_flicker_during_drag_does_not_click() -> None:
    engine, fake = _engine(True)
    hand = pinch_hand()
    engine._update_pinch("pinch", hand, 1000)
    engine._update_pinch("pinch", _shift(hand, 0.05), 1250)
    assert fake.started == 1
    engine._update_pinch("fist", fist_hand(), 1300)  # brief 1-frame drop
    engine._update_pinch("pinch", _shift(hand, 0.05), 1340)  # pinch returns
    assert fake.started == 1
    assert fake.ended == 0
    assert fake.actions == []


def test_long_pinch_is_drag_not_click() -> None:
    engine, fake = _engine(True)
    hand = pinch_hand()
    engine._update_pinch("pinch", hand, 1000)
    engine._update_pinch("pinch", _shift(hand, 0.05), 1300)
    assert fake.started == 1
    engine._update_pinch("fist", fist_hand(), 1500)
    assert fake.actions == []


def test_repinch_clicks_on_retouch() -> None:
    engine, fake = _engine(True)
    hand = pinch_hand()
    engine._update_pinch("pinch", hand, 1000)
    # A click is armed only after the hand clearly opens for >=100ms.
    engine._update_pinch("palm_open", open_hand(), 1600)  # first open frame
    engine._update_pinch("palm_open", open_hand(), 1710)  # open held 110ms
    assert fake.actions == []
    engine._update_pinch("pinch", hand, 1750)  # re-pinch within 350ms
    assert len(fake.actions) == 1
    assert fake.actions[0].action == "click"
    assert engine.fsm._suppress_fist is True


def test_loose_finger_during_drag_does_not_click() -> None:
    # Relaxing the thumb is NOT a full open hand: no click may be armed.
    engine, fake = _engine(True)
    hand = pinch_hand()
    engine._update_pinch("pinch", hand, 1000)
    engine._update_pinch("pinch", _shift(hand, 0.05), 1250)
    assert fake.started == 1
    engine._update_pinch("fist", fist_hand(), 1300)
    engine._update_pinch("fist", fist_hand(), 1400)
    engine._update_pinch("pinch", hand, 1500)
    assert fake.actions == []


def test_pinch_signal_uses_raw_geometry() -> None:
    engine, _ = _engine(True)
    assert engine._pinch_signal(pinch_hand())
    assert not engine._pinch_signal(fist_hand())
    assert not engine._pinch_signal(open_hand())


def test_tap_works_even_if_classifier_says_fist() -> None:
    engine, fake = _engine(True)
    engine._update_pinch("fist", pinch_hand(), 1000)
    engine._update_pinch("fist", open_hand(), 1120)
    engine._update_pinch("fist", open_hand(), 1230)  # fully open >=100ms
    engine._update_pinch("fist", pinch_hand(), 1300)  # re-pinch
    assert len(fake.actions) == 1
    assert fake.actions[0].action == "click"
