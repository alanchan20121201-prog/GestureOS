from __future__ import annotations

from dataclasses import replace

from gestureos.config_store.models import Settings
from gestureos.decision.owner import OwnerResolver, OwnerState
from tests.fixtures.hands import fist_hand, open_hand


def test_single_person_requires_wake() -> None:
    resolver = OwnerResolver(Settings(multi_person=False))
    hand = open_hand(track_id=1)
    assert resolver.update([hand], 1000).target is None
    locked = resolver.update([hand], 1300)
    assert locked.target is not None
    assert locked.target.track_id == 1
    assert locked.state == OwnerState.LOCKED


def test_single_person_background_hand_cannot_steal() -> None:
    resolver = OwnerResolver(Settings(multi_person=False))
    hand = open_hand(track_id=1)
    resolver.update([hand], 1000)
    resolver.update([hand], 1300)

    background = fist_hand(track_id=2)
    result = resolver.update([hand, background], 1400)
    assert result.target is not None
    assert result.target.track_id == 1


def test_multi_person_requires_wake_gesture() -> None:
    resolver = OwnerResolver(Settings(multi_person=True))
    hand = open_hand(track_id=1)
    assert resolver.update([hand], 1000).target is None
    locked = resolver.update([hand], 1300)
    assert locked.target is not None and locked.target.track_id == 1


def test_other_hands_are_ignored_after_lock() -> None:
    resolver = OwnerResolver(Settings(multi_person=True))
    hand = open_hand(track_id=1)
    resolver.update([hand], 1000)
    resolver.update([hand], 1300)

    intruder = fist_hand(track_id=2)
    result = resolver.update([hand, intruder], 1400)
    assert result.target is not None
    assert result.target.track_id == 1


def test_grace_then_release() -> None:
    resolver = OwnerResolver(Settings(multi_person=True, grace_ms=2000))
    hand = open_hand(track_id=1)
    resolver.update([hand], 1000)
    resolver.update([hand], 1300)

    grace = resolver.update([], 1600)
    assert grace.state == OwnerState.GRACE
    released = resolver.update([], 4000)
    assert released.state == OwnerState.UNLOCKED


def test_single_person_reacquires_without_wake_gesture() -> None:
    resolver = OwnerResolver(
        Settings(multi_person=False, auto_reacquire=True, reacquire_ms=8000)
    )
    hand = open_hand(track_id=1)
    resolver.update([hand], 1000)
    assert resolver.update([hand], 1300).target is not None
    assert resolver.update([], 1600).state == OwnerState.GRACE

    # The tracker gives the returning hand a new id; it must be adopted
    # without asking for the wake palm again.
    returned = open_hand(track_id=9)
    first = resolver.update([returned], 3000)
    assert first.target is None and first.state == OwnerState.GRACE
    second = resolver.update([returned], 3300)
    assert second.target is not None
    assert second.target.track_id == 9
    assert second.state == OwnerState.LOCKED


def test_multi_person_never_reacquires_without_wake() -> None:
    resolver = OwnerResolver(
        Settings(multi_person=True, auto_reacquire=True, grace_ms=1000, reacquire_ms=8000)
    )
    hand = open_hand(track_id=1)
    resolver.update([hand], 1000)
    resolver.update([hand], 1300)
    returned = open_hand(track_id=9)
    assert resolver.update([], 1600).state == OwnerState.GRACE
    result = resolver.update([returned], 2000)
    assert result.target is None
    assert result.state == OwnerState.GRACE


def test_unlock_message_explains_rejected_hand() -> None:
    resolver = OwnerResolver(Settings())
    tiny = replace(open_hand(), track_id=3, scale=0.01)
    result = resolver.update([tiny], 1000)
    assert result.state == OwnerState.UNLOCKED
    assert "太远" in result.message
