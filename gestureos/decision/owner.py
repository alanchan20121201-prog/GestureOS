from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from gestureos.config_store.models import Settings
from gestureos.perception.features import extract
from gestureos.types import HandObservation


class OwnerState(str, Enum):
    UNLOCKED = "UNLOCKED"
    LOCKED = "LOCKED"
    GRACE = "GRACE"


@dataclass(slots=True)
class OwnerResult:
    target: HandObservation | None
    state: OwnerState
    message: str = ""


class OwnerResolver:
    """Selects the one hand allowed to control the machine.

    Ownership is always established by the open-palm wake gesture, so a
    background person cannot take control just by being closer or larger.
    Once locked, the track id is kept until it disappears past the grace period.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._locked_id: int | None = None
        self._locked_handedness = ""
        self._last_seen_ms = 0
        self._wake_since: dict[int, int] = {}
        self._takeover_since: dict[int, int] = {}
        self._reacquire_since: dict[int, int] = {}

    def update(self, observations: list[HandObservation], now_ms: int) -> OwnerResult:
        candidates = self._candidates(observations)
        # Drop takeover timers for hands that are no longer visible, otherwise
        # the dict grows for the lifetime of a long session.
        visible_ids = {obs.track_id for obs in candidates}
        for track_id in list(self._takeover_since):
            if track_id not in visible_ids:
                del self._takeover_since[track_id]

        if self._locked_id is not None:
            target = self._find(candidates, self._locked_id)
            if target is not None:
                self._last_seen_ms = now_ms
                self._locked_handedness = target.handedness
                self._reacquire_since.clear()
                if self.settings.multi_person and self.settings.allow_takeover:
                    takeover = self._check_takeover(candidates, now_ms)
                    if takeover is not None and takeover.track_id != self._locked_id:
                        self._locked_id = takeover.track_id
                        self._locked_handedness = takeover.handedness
                        self._last_seen_ms = now_ms
                        return OwnerResult(takeover, OwnerState.LOCKED, "主控已切换")
                return OwnerResult(target, OwnerState.LOCKED)

            elapsed = now_ms - self._last_seen_ms
            if self._can_reacquire(elapsed, candidates):
                best = max(candidates, key=lambda obs: obs.scale)
                started = self._reacquire_since.get(best.track_id)
                if started is None:
                    self._reacquire_since[best.track_id] = now_ms
                    return OwnerResult(None, OwnerState.GRACE, "检测到手，正在重新锁定…")
                if now_ms - started >= 250:
                    self._locked_id = best.track_id
                    self._locked_handedness = best.handedness
                    self._last_seen_ms = now_ms
                    self._reacquire_since.clear()
                    return OwnerResult(best, OwnerState.LOCKED, "已重新锁定")
                return OwnerResult(None, OwnerState.GRACE, "检测到手，正在重新锁定…")

            if elapsed <= self.settings.grace_ms:
                message = (
                    self._reject_message(observations)
                    if observations and not candidates
                    else "目标手短暂丢失"
                )
                return OwnerResult(None, OwnerState.GRACE, message)
            self._locked_id = None
            self._locked_handedness = ""
            self._wake_since.clear()
            self._reacquire_since.clear()

        wake = self._check_wake(candidates, now_ms)
        if wake is not None:
            self._locked_id = wake.track_id
            self._locked_handedness = wake.handedness
            self._last_seen_ms = now_ms
            self._takeover_since.clear()
            self._reacquire_since.clear()
            return OwnerResult(wake, OwnerState.LOCKED, "已锁定主控用户")
        if candidates:
            return OwnerResult(None, OwnerState.UNLOCKED, "检测到手，张开手掌即可唤醒")
        return OwnerResult(None, OwnerState.UNLOCKED, self._reject_message(observations))

    def _can_reacquire(self, elapsed: int, candidates: list[HandObservation]) -> bool:
        if not self.settings.auto_reacquire or self.settings.multi_person:
            return False
        if elapsed > self.settings.reacquire_ms or not candidates:
            return False
        best = max(candidates, key=lambda obs: obs.scale)
        if (
            self._locked_handedness
            and best.handedness not in {"", "Unknown", self._locked_handedness}
        ):
            return False
        return True

    def _reject_message(self, observations: list[HandObservation]) -> str:
        if not observations:
            return "未检测到手，请把手放进画面"
        x1, y1, x2, y2 = self.settings.control_roi
        for obs in observations:
            if obs.confidence < 0.35:
                return "手部置信度低，请靠近或改善光线"
            if obs.scale < 0.05:
                return "手离摄像头太远，请靠近一些"
            cx, cy = obs.centroid
            if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                return "手在画面边缘，请移到画面中间"
            points = obs.landmarks[:, :2]
            inside = float(
                (
                    (points[:, 0] > 0.005)
                    & (points[:, 0] < 0.995)
                    & (points[:, 1] > 0.005)
                    & (points[:, 1] < 0.995)
                ).mean()
            )
            if inside < 0.70:
                return "手被画面边缘裁切，请把手完整放进画面"
        return "手部状态不稳定，请稍等或调整光线"

    def reset(self) -> None:
        self._locked_id = None
        self._locked_handedness = ""
        self._last_seen_ms = 0
        self._wake_since.clear()
        self._takeover_since.clear()
        self._reacquire_since.clear()

    def _candidates(self, observations: list[HandObservation]) -> list[HandObservation]:
        result: list[HandObservation] = []
        x1, y1, x2, y2 = self.settings.control_roi
        for obs in observations:
            if obs.confidence < 0.35 or obs.scale < 0.05:
                continue
            cx, cy = obs.centroid
            if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                continue
            points = obs.landmarks[:, :2]
            inside = float(
                (
                    (points[:, 0] > 0.005)
                    & (points[:, 0] < 0.995)
                    & (points[:, 1] > 0.005)
                    & (points[:, 1] < 0.995)
                ).mean()
            )
            # A hand cut by the frame edge produces unreliable landmark angles
            # (often read as a fist); ignore it instead of guessing.
            if inside < 0.70:
                continue
            result.append(obs)
        if self.settings.dominant_hand in {"left", "right"}:
            preferred = [obs for obs in result if obs.handedness.lower() == self.settings.dominant_hand]
            if preferred:
                return preferred
        return result

    @staticmethod
    def _find(candidates: list[HandObservation], track_id: int) -> HandObservation | None:
        for obs in candidates:
            if obs.track_id == track_id:
                return obs
        return None

    def _check_wake(self, candidates: list[HandObservation], now_ms: int) -> HandObservation | None:
        active_ids: set[int] = set()
        eligible: list[HandObservation] = []
        for obs in candidates:
            features = extract(obs)
            if features.openness >= 0.84 and features.palm_facing >= 0.15:
                active_ids.add(obs.track_id)
                started = self._wake_since.setdefault(obs.track_id, now_ms)
                if now_ms - started >= 250:
                    eligible.append(obs)
            else:
                self._wake_since.pop(obs.track_id, None)
        for track_id in list(self._wake_since):
            if track_id not in active_ids:
                del self._wake_since[track_id]
        if not eligible:
            return None
        # If several people show an open palm, the nearest/largest hand wins.
        return max(eligible, key=lambda obs: obs.scale)

    def _check_takeover(self, candidates: list[HandObservation], now_ms: int) -> HandObservation | None:
        for obs in candidates:
            if obs.track_id == self._locked_id:
                self._takeover_since.pop(obs.track_id, None)
                continue
            features = extract(obs)
            if features.openness >= 0.84:
                started = self._takeover_since.setdefault(obs.track_id, now_ms)
                if now_ms - started >= 1000:
                    self._takeover_since.clear()
                    return obs
            else:
                self._takeover_since.pop(obs.track_id, None)
        return None
