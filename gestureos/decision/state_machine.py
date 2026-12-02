from __future__ import annotations

from dataclasses import dataclass

from loguru import logger

from gestureos.config_store.models import AppConfig
from gestureos.decision.guard import Guard
from gestureos.decision.mapper import ActionMapper
from gestureos.execution.executor import ActionExecutor
from gestureos.recognition.registry import DYNAMIC_GESTURES, dwell_for
from gestureos.types import Action, AppState, GestureMetrics


@dataclass(slots=True)
class Episode:
    name: str
    start_ms: int
    armed: bool = False
    last_fire_ms: int = 0


class StateMachine:
    def __init__(
        self,
        config: AppConfig,
        mapper: ActionMapper,
        executor: ActionExecutor,
        guard: Guard,
    ) -> None:
        self.settings = config.settings
        self._enabled = set(config.enabled_gestures)
        self.mapper = mapper
        self.executor = executor
        self.guard = guard
        self.state = AppState.IDLE
        self.episode: Episode | None = None
        self.message = ""
        self._palm_start_ms: int | None = None
        self._cooldown_until_ms = 0
        # Short guard for misclassified poses right after waking; dynamic
        # gestures are deliberate and are excluded below.
        self._wake_guard_until_ms = 0
        # A fist is the natural relaxed pose after a snap/pinch/other action;
        # do not let it fire play/pause until the hand leaves the fist.
        self._suppress_fist = False
        # A held static pose fires once; it must be released before repeating.
        self._latched_gesture: str | None = None
        # Static actions need 2 sightings inside 350ms before firing.
        self._votes: list[tuple[int, str]] = []
        self._repeat_action: str | None = None
        self._repeat_next_ms = 0
        self._repeat_count = 0

    def set_config(self, config: AppConfig) -> None:
        self.settings = config.settings
        self._enabled = set(config.enabled_gestures)
        self.mapper.set_config(config)
        self.guard.set_settings(config.settings)

    def suspend(self) -> None:
        self.state = AppState.SUSPENDED
        self.episode = None
        self._suppress_fist = False
        self._latched_gesture = None
        self._votes.clear()
        self._repeat_action = None
        self.message = "已暂停"

    def resume(self) -> None:
        self.state = AppState.IDLE
        self.episode = None
        self._palm_start_ms = None
        self._suppress_fist = False
        self._latched_gesture = None
        self._votes.clear()
        self._repeat_action = None
        self.message = "已恢复"

    def notify_owner_locked(self, now_ms: int) -> None:
        """Called when the owner resolver acquires/locks a hand.

        Guarantees a short no-action window even when a custom model labels
        the wake palm as a different gesture.
        """
        if self.state == AppState.IDLE:
            self.state = AppState.ACTIVE
        self._wake_guard_until_ms = max(self._wake_guard_until_ms, now_ms + 400)

    def suppress_fist(self) -> None:
        """Ignore fist until the hand leaves the pose.

        Used after snapshots, pinch clicks and drags: the fist is the natural
        relaxed pose and must not fire play/pause there.
        """
        self._suppress_fist = True

    def on_hand_lost(self) -> None:
        self.episode = None
        self._palm_start_ms = None
        self._suppress_fist = False
        self._latched_gesture = None
        self._votes.clear()
        self._repeat_action = None
        if self.state not in {AppState.SUSPENDED, AppState.FAULT}:
            self.state = AppState.IDLE

    def update(self, gesture: str | None, metrics: GestureMetrics, now_ms: int) -> Action | None:
        if self.state in {AppState.SUSPENDED, AppState.FAULT, AppState.CALIBRATING, AppState.BOOT}:
            return None

        # Held volume actions repeat with a progressively shorter interval:
        # long pause between the first two, then faster while still held.
        if (
            self.episode is not None
            and self.episode.armed
            and gesture == self.episode.name
            and self._repeat_action
        ):
            if self.state == AppState.COOLDOWN and now_ms >= self._cooldown_until_ms:
                self.state = AppState.ACTIVE
            if now_ms >= self._repeat_next_ms:
                action = self.mapper.resolve(gesture)
                if action is not None and self.executor.execute(action):
                    self._repeat_count += 1
                    delays = (900, 600, 400, 300, 250)
                    delay = delays[min(self._repeat_count, len(delays) - 1)]
                    self._repeat_next_ms = now_ms + delay
                    return action
            return None

        if self.state == AppState.COOLDOWN:
            if now_ms >= self._cooldown_until_ms:
                self.state = AppState.ACTIVE
                self.episode = None
            else:
                return None

        if gesture is None:
            self._latched_gesture = None
            self._end_episode()
            return None

        if gesture not in self._enabled:
            return None

        if gesture not in DYNAMIC_GESTURES and gesture != "palm_open":
            self._votes.append((now_ms, gesture))
            self._votes = [(t, g) for t, g in self._votes if now_ms - t <= 350]

        if gesture == self._latched_gesture and gesture != "scroll":
            self._end_episode()
            return None
        if gesture != self._latched_gesture:
            self._latched_gesture = None

        if gesture == "fist" and self._suppress_fist:
            self._end_episode()
            return None
        if gesture != "fist":
            self._suppress_fist = False

        # Short guard for misclassified poses right after waking. Dynamic
        # gestures are deliberate and must not be swallowed.
        if now_ms < self._wake_guard_until_ms and gesture not in {
            "palm_open",
            "snap",
            "swipe_left",
            "swipe_right",
        }:
            return None

        if not self.guard.confidence_ok(metrics):
            self._end_episode()
            self.message = "置信度不足"
            return None

        if gesture == "palm_open":
            if self.state == AppState.IDLE:
                if self._palm_start_ms is None:
                    self._palm_start_ms = now_ms
                if now_ms - self._palm_start_ms >= 250:
                    self.state = AppState.ACTIVE
                    self._palm_start_ms = None
                    self.message = "已唤醒"
                    self._wake_guard_until_ms = now_ms + 350
                    logger.info("已唤醒主控手势")
                return None
            # Wake pose by definition happens every session; it must not also
            # fire the user's palm binding right after waking them up.
            if self.settings.palm_wake_only:
                self._end_episode()
                return None
        self._palm_start_ms = None

        if self.state == AppState.IDLE:
            self.state = AppState.ACTIVE

        if self.episode is None or self.episode.name != gesture:
            self.episode = Episode(name=gesture, start_ms=now_ms)
            self.state = AppState.EPISODE
            if gesture in DYNAMIC_GESTURES:
                return self._fire(now_ms, metrics)
            return None

        if self.episode.armed:
            if gesture in {"point_up", "point_down"}:
                return self._repeat_scroll(now_ms)
            return None

        dwell = dwell_for(gesture, self.settings.dwell_ms)
        if metrics.fast_motion and metrics.confidence >= 0.9:
            dwell = min(dwell, 70)
        if now_ms - self.episode.start_ms >= dwell:
            return self._fire(now_ms, metrics)
        return None

    def _repeat_scroll(self, now_ms: int) -> Action | None:
        if self.episode is None or now_ms - self.episode.last_fire_ms < 160:
            return None
        action = self.mapper.resolve(self.episode.name)
        if action is None or action.action != "scroll":
            return None
        ok = self.executor.execute(action)
        if ok:
            self.episode.last_fire_ms = now_ms
            return action
        return None

    def _fire(self, now_ms: int, metrics: GestureMetrics) -> Action | None:
        if self.episode is None:
            return None
        gesture = self.episode.name

        if gesture not in DYNAMIC_GESTURES and gesture != "palm_open":
            votes = sum(1 for t, g in self._votes if g == gesture and now_ms - t <= 350)
            if votes < 2:
                self.message = "确认中"
                return None

        if not self.guard.speed_ok(gesture, metrics):
            self.episode.armed = True
            self.message = "速度不足"
            return None

        action = self.mapper.resolve(gesture)
        if action is None:
            self.episode.armed = True
            self.message = "未绑定动作"
            return None
        if not self.guard.ready(gesture, action.cooldown_ms, now_ms):
            return None

        ok = self.executor.execute(action)
        if not ok:
            self.episode.armed = True
            self.message = "动作执行失败"
            return None

        self.guard.enter(gesture, action.cooldown_ms, now_ms)
        self.episode.armed = True
        if action.action != "scroll":
            self._latched_gesture = gesture
        if action.action in {"volume_up", "volume_down"}:
            self._repeat_action = action.action
            self._repeat_next_ms = now_ms + 900
            self._repeat_count = 0
        if gesture != "fist":
            self._suppress_fist = True
        self.episode.last_fire_ms = now_ms
        self.message = f"已触发 {gesture}"
        logger.info("手势 {} → {}", gesture, action.action)

        if action.action != "scroll":
            # Per-gesture cooldown is enforced by Guard.enter(); using the
            # action's full cooldown here would freeze *all* gestures (e.g.
            # 1.2s of dead time after a screenshot). Only apply the short
            # global anti-double-fire guard.
            self._cooldown_until_ms = now_ms + self.settings.global_cooldown_ms
            self.state = AppState.COOLDOWN
        return action

    def _end_episode(self) -> None:
        self.episode = None
        self._repeat_action = None
        if self.state == AppState.EPISODE:
            self.state = AppState.ACTIVE
