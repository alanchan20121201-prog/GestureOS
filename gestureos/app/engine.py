from __future__ import annotations

import threading
from dataclasses import replace
from collections import deque
import time
from collections.abc import Callable
from pathlib import Path

import cv2
from loguru import logger

from gestureos.capture.camera import CameraSource
from gestureos.capture.preprocessor import prepare_frame
from gestureos.config_store.models import AppConfig
from gestureos.config_store.store import project_root
from gestureos.decision.guard import Guard
from gestureos.decision.mapper import ActionMapper
from gestureos.decision.owner import OwnerResolver
from gestureos.decision.state_machine import StateMachine
from gestureos.execution.executor import ActionExecutor
from gestureos.perception.features import extract
from gestureos.perception.hand_tracker import HandTracker
from gestureos.perception.face_tracker import FaceTracker
from gestureos.performance import profile_for
from gestureos.recognition.custom_model import CustomModel, default_model_path, normalize_landmarks
from gestureos.recognition.geometric import GestureClassifier, robust_open_score
from gestureos.recognition.registry import DYNAMIC_GESTURES, gesture_name
from gestureos.training.diagnostics import DiagnosticsRecorder
from gestureos.types import Action, AppState, Status


class GestureEngine:
    def __init__(
        self,
        config: AppConfig,
        on_status: Callable[[Status], None],
        on_message: Callable[[str], None],
        on_sample: Callable[[str, object], None] | None = None,
        on_collection_done: Callable[[str, int], None] | None = None,
        on_frame: Callable[[object], None] | None = None,
        on_debug: Callable[[object], None] | None = None,
    ) -> None:
        self.config = config
        self.settings = config.settings
        self._on_status = on_status
        self._on_message = on_message
        self._on_sample = on_sample
        self._on_collection_done = on_collection_done
        self._on_frame = on_frame
        self._on_debug = on_debug
        self._preview_enabled = False
        self._last_preview = 0.0
        self._preview_pending = threading.Event()
        self._last_debug = 0.0
        self._display_landmarks: dict[int, object] = {}
        self._display_ts: dict[int, float] = {}
        self._window_visible = True
        self._gesture_history: deque = deque(maxlen=10)
        self._capture_fps = 0.0
        self._capture_fps_count = 0
        self._capture_fps_start = time.perf_counter()
        self._frame_captured_at = 0.0
        self._frame_errors = 0
        self._profile = profile_for(self.settings.performance_mode)
        self._adaptive_fps = 30.0
        self._motion_fast = 0
        self._motion_slow = 0
        self._last_motion_point: tuple[float, float] | None = None
        self._last_motion_ts = 0.0
        self._last_inference_ts = 0.0
        self._inference_ms = 0.0
        self._dragging = False
        self._drag_pending_ms = 0
        self._drag_anchor = (0.0, 0.0)
        self._drag_last = (0.0, 0.0)
        self._drag_screen = (1920, 1080)
        self._pinch_active = False
        self._pinch_started_ms = 0
        self._pinch_released_ms = 0
        self._pinch_missing_since_ms = 0
        self._open_since_ms = 0
        self._open_anchor: tuple[float, float] | None = None
        self._motion_boost_until = 0.0
        self._motion_prev: object | None = None
        self._drag_velocity = (0.0, 0.0)
        self._cursor_lock = threading.Lock()
        self._cursor_pos: tuple[float, float] | None = None
        self._cursor_vel = (0.0, 0.0)
        self._cursor_last: tuple[float, float] | None = None
        self._cursor_ts = 0.0
        self._last_target_seen = 0.0
        self._frame_seq = 0
        self._last_preview_seq = 0
        self._pinch_anchor = (0.0, 0.0)
        self._pinch_moved = 0.0
        self._last_click_ms = 0
        self._pinch_guard_until_ms = 0
        self._pinch_now = False
        self._drag_prev_delta = (0.0, 0.0)
        self._was_locked = False
        self.diagnostics = DiagnosticsRecorder()

        self.classifier = GestureClassifier()
        self.owner = OwnerResolver(self.settings)
        self.guard = Guard(self.settings)
        self.mapper = ActionMapper(config)
        self.executor = ActionExecutor(self.settings, self._emit_message)
        self.fsm = StateMachine(config, self.mapper, self.executor, self.guard)
        self._load_custom_model(announce=False)

        self._collect: tuple[str, int] | None = None
        self._collect_count = 0
        self._collect_next_ms = 0
        self._collect_start_ms = 0

        self._tracker: HandTracker | None = None
        self._face_tracker: FaceTracker | None = None
        self._face_mode = ""
        self._tracker_key: tuple | None = None
        self._mirror = self.settings.mirror

        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._latest_frame = None
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._paused_applied = False
        self._pending_config: AppConfig | None = None
        self._pending_lock = threading.Lock()
        self._capture_thread: threading.Thread | None = None
        self._inference_thread: threading.Thread | None = None
        self._fps = 0.0
        self._capture_count = 0
        self._fps_window_start = time.perf_counter()
        self._fps_count = 0
        self._last_emit = 0.0

    def start(self) -> None:
        self._stop.clear()
        self._fps_window_start = time.perf_counter()
        self._fps_count = 0
        self._capture_thread = threading.Thread(target=self._capture_loop, name="gesture-capture", daemon=True)
        self._inference_thread = threading.Thread(target=self._inference_loop, name="gesture-inference", daemon=True)
        self._capture_thread.start()
        self._inference_thread.start()

    def pause(self) -> None:
        # Only signal intent here: the state machine is owned by the inference
        # thread, so it must not be mutated from the UI thread.
        self._paused.set()
        self.executor.end_drag()
        self._dragging = False

    def resume(self) -> None:
        self._paused.clear()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def set_window_visible(self, visible: bool) -> None:
        self._window_visible = bool(visible)

    def set_preview_enabled(self, enabled: bool) -> None:
        self._preview_enabled = bool(enabled)
        self._preview_pending.clear()

    def frame_consumed(self) -> None:
        """Called by the UI once a preview frame has been painted."""
        self._preview_pending.clear()

    # -------------------------------------------------------------------- drag
    def _pinch_signal(self, observation, active: bool = False) -> bool:
        """Raw thumb-index pinch, independent of the classifier.

        Hysteresis: starting requires a tighter pinch than continuing, so a
        small jitter while dragging cannot end and restart the gesture.
        """
        try:
            features = extract(observation)
        except Exception:
            return False
        ext = features.extensions
        limit = 0.38 if active else 0.30
        min_open = 0.05 if active else 0.08
        max_ext = 0.72 if active else 0.64
        return (
            features.pinch <= limit
            and features.openness >= min_open
            and max(ext["middle"], ext["ring"], ext["pinky"]) <= max_ext
        )

    @staticmethod
    def _drag_point(observation) -> tuple[float, float]:
        """Palm centre from RAW landmarks: no OneEuro lag for the cursor."""
        points = getattr(observation, "raw_landmarks", None)
        if points is None:
            points = observation.landmarks
        points = points[:, :2]
        palm = points[[0, 5, 9, 13, 17]].mean(axis=0)
        return float(palm[0]), float(palm[1])

    def _update_cursor_target(self, cx: float, cy: float) -> None:
        """Feed a raw landmark measurement into the 60Hz cursor predictor."""
        now = time.perf_counter()
        with self._cursor_lock:
            if self._cursor_pos is None:
                self._cursor_pos = (cx, cy)
                self._cursor_last = (cx, cy)
                self._cursor_vel = (0.0, 0.0)
                self._cursor_ts = now
                return
            dt = max(now - self._cursor_ts, 1e-3)
            px, py = self._cursor_pos
            vx = (cx - px) / dt
            vy = (cy - py) / dt
            alpha, beta = 0.80, 0.40
            self._cursor_pos = (px + alpha * (cx - px), py + alpha * (cy - py))
            self._cursor_vel = (
                self._cursor_vel[0] + beta * (vx - self._cursor_vel[0]),
                self._cursor_vel[1] + beta * (vy - self._cursor_vel[1]),
            )
            self._cursor_ts = now

    def pump_cursor(self) -> None:
        """Called by a 60Hz UI timer; predicts and moves the mouse."""
        with self._cursor_lock:
            if not self._dragging or self._cursor_pos is None:
                return
            now = time.perf_counter()
            dt = min(max(now - self._cursor_ts, 0.0), 0.05)
            px, py = self._cursor_pos
            vx, vy = self._cursor_vel
            pred = (px + vx * dt, py + vy * dt)
            ox, oy = pred[0] - px, pred[1] - py
            norm = (ox * ox + oy * oy) ** 0.5
            if norm > 0.02:
                scale = 0.02 / norm
                pred = (px + ox * scale, py + oy * scale)
            last = self._cursor_last or pred
            dx = (pred[0] - last[0]) * self._drag_screen[0] * 1.5
            dy = (pred[1] - last[1]) * self._drag_screen[1] * 1.5
            if abs(dx) + abs(dy) < 1.0:
                return
            self._cursor_last = pred
        self.executor.drag_by(dx, dy)

    def _reset_cursor(self) -> None:
        with self._cursor_lock:
            self._cursor_pos = None
            self._cursor_vel = (0.0, 0.0)
            self._cursor_last = None
            self._cursor_ts = 0.0

    def _update_pinch(self, gesture, observation, now_ms: int) -> None:
        """Pinch either drags (hold + move) or clicks (short pinch release)."""
        self._pinch_now = False
        if self._paused.is_set():
            self._stop_drag()
            self._pinch_active = False
            return
        if not self.settings.pinch_drag:
            self._stop_drag()
            self._pinch_active = False
            return

        pinch_now = observation is not None and self._pinch_signal(
            observation, self._pinch_active
        )
        self._pinch_now = pinch_now
        if not pinch_now:
            # Track a clearly open hand on EVERY non-pinch frame, not only on
            # the release frame, so an open pose held >=100ms can arm a click.
            try:
                from gestureos.perception.features import extract

                features = extract(observation) if observation is not None else None
            except Exception:
                features = None
            # A real release: thumb clearly separated OR fingers visibly open.
            clear_release = bool(features and features.openness >= 0.30)
            if clear_release and observation is not None:
                point = self._drag_point(observation)
                if self._open_anchor is None:
                    self._open_anchor = point
                moved = abs(point[0] - self._open_anchor[0]) + abs(
                    point[1] - self._open_anchor[1]
                )
                if moved > 0.015:
                    # Hand still travelling back: wait until it settles.
                    self._open_since_ms = 0
                    self._open_anchor = point
                elif self._open_since_ms == 0:
                    self._open_since_ms = now_ms
            else:
                self._open_since_ms = 0
                self._open_anchor = None
            if self._pinch_active:
                if self._pinch_missing_since_ms == 0:
                    self._pinch_missing_since_ms = now_ms
                    return  # wait for the debounce before deciding it's a release
                if now_ms - self._pinch_missing_since_ms < 80:
                    # Brief flicker: keep the drag alive and do NOT arm a click.
                    return
                was_dragging = self._dragging
                duration = now_ms - self._pinch_started_ms
                self._pinch_active = False
                # Click is armed ONLY after a deliberate hold/drag AND a clearly
                # open hand held for >=100ms. Relaxing the thumb during a drag
                # must never arm a click.
                open_ok = self._open_since_ms and now_ms - self._open_since_ms >= 100
                if (was_dragging or duration >= 150) and open_ok:
                    self._pinch_released_ms = now_ms
                self._pinch_guard_until_ms = now_ms + 250
            self._pinch_missing_since_ms = 0
            self._stop_drag()
            return

        # Pinch is back: a flicker never reaches here because the release is
        # debounced above, so this really is a fresh pinch.
        self._pinch_missing_since_ms = 0
        cx, cy = self._drag_point(observation)
        if not self._pinch_active:
            self._pinch_active = True
            self._pinch_started_ms = now_ms
            self._pinch_anchor = (cx, cy)
            self._pinch_moved = 0.0
            self._drag_pending_ms = now_ms
            self._drag_anchor = (cx, cy)
            self._drag_last = (cx, cy)
            self._drag_prev_delta = (0.0, 0.0)
            self._drag_velocity = (0.0, 0.0)
            self._reset_cursor()
            self._open_since_ms = 0
            self._open_anchor = None
            self._emit_message("捏合：移动=拖动，快速松开=点击")
            # Leave and touch again quickly: this is the user's click gesture,
            # so fire on the re-touch instead of waiting for another release.
            if (
                self._pinch_released_ms
                and 0 <= now_ms - self._pinch_released_ms <= 350
                and now_ms - self._last_click_ms >= 600
            ):
                self._emit_click(now_ms)
                self._pinch_released_ms = 0
                self._pinch_guard_until_ms = now_ms + 500
            return

        moved = abs(cx - self._pinch_anchor[0]) + abs(cy - self._pinch_anchor[1])
        self._pinch_moved = max(self._pinch_moved, moved)

        if self._dragging:
            # The 60Hz cursor pump owns mouse movement; inference only feeds
            # measurements, so no EMA lag and no fixed-lead overshoot.
            self._update_cursor_target(cx, cy)
            self._drag_last = (cx, cy)
            return

        if now_ms - self._drag_pending_ms < 150:
            return
        if moved < 0.015:
            return
        if not self.executor.begin_drag():
            self._drag_pending_ms = 0
            return
        self._dragging = True
        self._drag_screen = self.executor.screen_size()
        self._drag_last = (cx, cy)
        self._drag_prev_delta = (0.0, 0.0)
        self._update_cursor_target(cx, cy)
        self._emit_message("开始拖动")

    def _emit_click(self, now_ms: int) -> None:
        if now_ms - self._last_click_ms < 250:
            return
        action = Action(
            gesture="pinch", action="click", params={"button": "left", "clicks": 1}
        )
        if self.executor.execute(action):
            self._last_click_ms = now_ms
            self._pinch_guard_until_ms = now_ms + 300
            self.fsm.suppress_fist()
            self._emit_message("点击")

    def _stop_drag(self) -> None:
        self._drag_pending_ms = 0
        if self._dragging:
            self._dragging = False
            self._reset_cursor()
            self.executor.end_drag()
            self.fsm.suppress_fist()
            self._emit_message("结束拖动")

    def _recover_from_inference_fault(self) -> None:
        if not self._frame_errors:
            return
        self._frame_errors = 0
        if self.fsm.state == AppState.FAULT:
            self.fsm.episode = None
            self.fsm.state = AppState.IDLE
            self._emit_message("识别已恢复")

    def _emit_preview(self, frame) -> None:
        if self._on_frame is None or not self._preview_enabled:
            return
        # Coalesce: if the UI has not consumed the previous frame yet, skip this
        # one instead of queueing megabytes of images behind a busy main thread.
        if self._preview_pending.is_set():
            return
        now = time.perf_counter()
        if now - self._last_preview < 1.0 / max(self._profile.preview_fps, 1.0):
            return
        self._last_preview = now
        self._preview_pending.set()
        self._frame_seq += 1
        try:
            height, width = frame.shape[:2]
            if width > 480:
                scale = 480.0 / max(width, 1)
                frame = cv2.resize(
                    frame,
                    (480, max(1, int(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            self._on_frame((self._frame_seq, frame))
        except Exception:
            self._preview_pending.clear()
            logger.exception("Preview frame failed")

    def _note_frame_motion(self, frame) -> None:
        """Camera-rate motion detector: bump inference to 30fps immediately."""
        small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        previous = self._motion_prev
        self._motion_prev = gray
        if previous is None:
            return
        diff = float(cv2.mean(cv2.absdiff(gray, previous))[0])
        if diff > 5.0:
            self._motion_boost_until = time.perf_counter() + 0.4
            self._adaptive_fps = 30.0
            self._motion_slow = 0

    def _update_motion(self, observation, now_ms: int) -> None:
        """Adapt inference rate: slow when the hand rests, fast when moving."""
        if observation is None:
            self._last_motion_point = None
            self._motion_fast = 0
            self._motion_slow = 0
            return
        point = self._drag_point(observation)
        now_s = time.perf_counter()
        if self._last_motion_point is not None and now_s > self._last_motion_ts:
            dx = point[0] - self._last_motion_point[0]
            dy = point[1] - self._last_motion_point[1]
            speed = (dx * dx + dy * dy) ** 0.5 / (now_s - self._last_motion_ts)
            if speed >= 0.35:
                self._motion_fast += 1
                self._motion_slow = 0
            elif speed <= 0.12:
                self._motion_slow += 1
                self._motion_fast = 0
            if self._motion_fast >= 2:
                self._adaptive_fps = 30.0
                self._motion_fast = 0
            elif self._motion_slow >= 12:
                self._adaptive_fps = 10.0
                self._motion_slow = 0
        self._last_motion_point = point
        self._last_motion_ts = now_s

    def _emit_debug(self, observation, gesture, metrics, observations=None) -> None:
        if self._on_debug is None or not self._preview_enabled:
            return
        now = time.perf_counter()
        if now - self._last_debug < 0.033:
            return
        self._last_debug = now

        def display_points(item):
            # Skeleton uses raw landmarks (near-zero filter lag). Recognition
            # continues to use the OneEuro-smoothed observation.landmarks.
            points = getattr(item, "raw_landmarks", None)
            if points is None:
                points = item.landmarks
            previous = self._display_landmarks.get(item.track_id)
            if previous is not None and getattr(previous, "shape", None) == points.shape:
                display = 0.55 * points + 0.45 * previous
                dt = now - self._display_ts.get(item.track_id, now)
                if 0.01 <= dt <= 0.12:
                    # Lead rendering: compensate the remaining ~25ms pipeline
                    # lag, clamped so a direction change cannot overshoot.
                    velocity = np.clip((display - previous) / dt, -2.0, 2.0)
                    lead = velocity * 0.025
                    norm = np.linalg.norm(lead, axis=1, keepdims=True)
                    lead = lead * np.minimum(1.0, 0.03 / np.maximum(norm, 1e-6))
                    display = display + lead
                points = display
            self._display_landmarks[item.track_id] = points.copy()
            self._display_ts[item.track_id] = now
            return points

        try:
            active = {item.track_id for item in observations or []}
            for track_id in list(self._display_landmarks):
                if track_id not in active:
                    del self._display_landmarks[track_id]
            others = []
            if observations:
                for item in observations:
                    if observation is not None and item.track_id == observation.track_id:
                        continue
                    others.append(display_points(item).copy())
            self._on_debug(
                {
                    "landmarks": display_points(observation).copy()
                    if observation is not None
                    else None,
                    "others": others,
                    "gesture": gesture,
                    "message": self.fsm.message,
                    "metrics": metrics,
                    "latency_ms": self._inference_ms,
                    "gesture_history": list(self._gesture_history),
                    "mode": self.settings.input_mode,
                    "seq": self._frame_seq,
                    "backend": getattr(self, "_camera", None).backend_name if getattr(self, "_camera", None) else "unknown",
                    "capture_fps": self._capture_fps,
                    "frame_age_ms": (time.perf_counter() - self._frame_captured_at) * 1000.0
                    if self._frame_captured_at
                    else 0.0,
                }
            )
        except Exception:
            logger.exception("Debug callback failed")

    @property
    def custom_model(self) -> CustomModel | None:
        return self.classifier.custom_model

    def _load_custom_model(self, announce: bool = True) -> None:
        settings = self.settings
        model: CustomModel | None = None
        if settings.model_mode == "custom":
            path = (
                Path(settings.model_path).expanduser()
                if settings.model_path
                else default_model_path()
            )
            if path.exists():
                try:
                    model = CustomModel.load(path, source=str(path))
                    logger.info("Loaded custom model: {} ({})", model.name, path)
                except Exception as exc:
                    message = f"自定义模型加载失败，已回退内置模型：{exc}"
                    logger.error(message)
                    if announce:
                        self._emit_message(message)
            else:
                message = f"找不到自定义模型文件：{path}，已回退内置模型"
                logger.warning(message)
                if announce:
                    self._emit_message(message)
        self.classifier.set_custom_model(model, settings.model_confidence_floor)

    # ------------------------------------------------------------ sample capture
    def start_collection(self, label: str, duration_ms: int = 3000) -> bool:
        if self._paused.is_set():
            self._emit_message("识别已暂停，无法采集样本")
            return False
        started = int(time.monotonic() * 1000)
        deadline = started + max(800, duration_ms)
        self._collect = (label, deadline)
        self._collect_count = 0
        self._collect_next_ms = 0
        self._collect_start_ms = started
        seconds = max(0.8, duration_ms / 1000.0)
        self._emit_message(f"开始采集「{gesture_name(label)}」，请保持手势 {seconds:.0f} 秒")
        return True

    def stop_collection(self) -> None:
        if self._collect is not None:
            self._collect = None
            self._emit_message("已停止采集")

    @property
    def collecting(self) -> bool:
        return self._collect is not None

    def _maybe_collect(self, observation, now_ms: int) -> None:
        if self._collect is None:
            return
        label, deadline = self._collect
        if now_ms >= deadline:
            count = self._collect_count
            self._collect = None
            self._emit_message(f"「{gesture_name(label)}」采集完成：{count} 个样本")
            if self._on_collection_done is not None:
                try:
                    self._on_collection_done(label, count)
                except Exception:
                    logger.exception("Collection callback failed")
            return
        if now_ms < self._collect_next_ms or self._on_sample is None:
            return
        # Skip the transition into the pose: the first frames after pressing
        # "record" are usually still moving towards the target gesture.
        if now_ms - self._collect_start_ms < 350:
            return
        self._collect_next_ms = now_ms + 50  # ~20 samples per second
        try:
            self._on_sample(label, normalize_landmarks(observation))
            self._collect_count += 1
        except Exception:
            logger.exception("Sample callback failed")
        try:
            features = extract(observation)
            self.diagnostics.record(label, features, robust_open_score(features))
        except Exception:
            logger.exception("Diagnostics recording failed")

    def reload(self, config: AppConfig) -> None:
        with self._pending_lock:
            self._pending_config = config

    def stop(self) -> None:
        self._stop.set()
        for thread in (self._capture_thread, self._inference_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.5)
        self._stop_drag()
        self.executor.shutdown()
        logger.info("Engine stopped")

    def _capture_loop(self) -> None:
        camera = CameraSource(
            self.settings.camera_index,
            self.settings.camera_width,
            self.settings.camera_height,
            backend=self.settings.camera_backend,
            low_latency_exposure=self.settings.low_latency_exposure,
            fps=self.settings.camera_fps,
        )
        self._camera = camera
        had_error = False
        while not self._stop.is_set():
            try:
                opened = camera.open()
            except Exception:
                logger.exception("Camera open failed")
                opened = False
            if not opened:
                if not had_error:
                    had_error = True
                    self.fsm.state = AppState.FAULT
                    self._emit_message("无法打开摄像头，将每 2 秒自动重试")
                    self._emit_status(None, None, 0, 0, "摄像头不可用", force=True)
                self._stop.wait(2.0)
                continue

            if self.fsm.state == AppState.FAULT:
                self.fsm.state = AppState.IDLE
            if had_error:
                had_error = False
                self._emit_message("摄像头已连接")
                self._emit_status(None, None, 0, 0, "摄像头已连接", force=True)

            none_since = 0.0
            try:
                while not self._stop.is_set():
                    if self._paused.is_set():
                        time.sleep(0.05)
                        none_since = 0.0
                        continue
                    try:
                        frame = camera.read()
                    except Exception:
                        logger.exception("Camera read failed")
                        frame = None
                    if frame is None:
                        now = time.perf_counter()
                        if none_since == 0.0:
                            none_since = now
                        elif now - none_since > 2.0:
                            logger.warning("Camera stopped delivering frames")
                            break
                        time.sleep(0.02)
                        continue
                    none_since = 0.0
                    self._frame_captured_at = time.perf_counter()
                    self._capture_count += 1
                    self._capture_fps_count += 1
                    fps_elapsed = time.perf_counter() - self._capture_fps_start
                    if fps_elapsed >= 0.5:
                        self._capture_fps = self._capture_fps_count / fps_elapsed
                        self._capture_fps_count = 0
                        self._capture_fps_start = time.perf_counter()
                    try:
                        frame = prepare_frame(frame, self._mirror)
                        self._note_frame_motion(frame)
                    except Exception:
                        logger.exception("Frame preparation failed")
                        continue
                    with self._frame_lock:
                        self._latest_frame = frame
                    self._frame_event.set()
            finally:
                camera.close()

            if not self._stop.is_set():
                had_error = True
                self._emit_message("摄像头断开，正在重连…")
                self._emit_status(None, None, 0, 0, "摄像头断开", force=True)
                self._stop.wait(1.0)

    def _inference_loop(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    self._apply_pending_config()
                except Exception:
                    logger.exception("Failed to apply pending config")
                if self._paused.is_set():
                    if not self._paused_applied:
                        self._paused_applied = True
                        self.fsm.suspend()
                        self._emit_message("识别已暂停")
                        self._emit_status(None, None, 0, 0, "识别已暂停", force=True)
                    time.sleep(0.03)
                    continue
                if self._paused_applied:
                    self._paused_applied = False
                    self.fsm.resume()
                    self._fps_window_start = time.perf_counter()
                    self._fps_count = 0
                    self._emit_message("识别已恢复")
                    self._emit_status(None, None, 0, 0, "识别已恢复", force=True)
                if not self._frame_event.wait(timeout=0.2):
                    continue
                self._frame_event.clear()
                with self._frame_lock:
                    frame = self._latest_frame
                    self._latest_frame = None
                if frame is None:
                    continue
                if self._paused.is_set():
                    continue

                self._emit_preview(frame)

                now = time.perf_counter()
                target = self._profile.target_fps or self._adaptive_fps
                if time.perf_counter() < self._motion_boost_until:
                    target = 30.0
                if self._pinch_active or self._dragging:
                    target = 30.0
                if time.perf_counter() - self._last_target_seen < 0.25:
                    target = 30.0
                if not self._window_visible:
                    target = min(target, 8.0) if target > 0 else 8.0
                if target > 0:
                    # 0.85 tolerance avoids skipping when frames arrive right at
                    # the target interval (e.g. 30 FPS camera vs 30 FPS target).
                    minimum_gap = 0.85 / target
                    if now - self._last_inference_ts < minimum_gap:
                        continue
                self._last_inference_ts = now

                try:
                    self._ensure_tracker()
                except Exception as exc:
                    self.fsm.state = AppState.FAULT
                    self._emit_message(str(exc))
                    self._stop.wait(1.0)
                    continue

                started = time.perf_counter()
                now_ms = int(time.monotonic() * 1000)
                if self.settings.input_mode in {"face", "eye"}:
                    try:
                        self._ensure_tracker()
                        self._process_face_frame(frame, now_ms, started)
                    except Exception:
                        logger.exception("Face tracking failed")
                    continue
                try:
                    infer_frame = frame
                    if frame.shape[1] > 480 or frame.shape[0] > 360:
                        infer_frame = cv2.resize(
                            frame, (480, 360), interpolation=cv2.INTER_AREA
                        )
                    observations = self._tracker.process(infer_frame)  # type: ignore[union-attr]
                except Exception:
                    logger.exception("Hand tracking failed")
                    continue

                try:
                    owner_result = self.owner.update(observations, now_ms)
                    if owner_result.target is not None:
                        self._last_target_seen = time.perf_counter()
                    self._update_motion(owner_result.target, now_ms)
                    locked = owner_result.state.value == "LOCKED"
                    if locked and not self._was_locked:
                        self.fsm.notify_owner_locked(now_ms)
                    self._was_locked = locked
                    self._recover_from_inference_fault()
                    if owner_result.target is None:
                        self._update_motion(None, now_ms)
                        self._stop_drag()
                        self._pinch_active = False
                        self._pinch_released_ms = now_ms
                        self.fsm.on_hand_lost()
                        self._inference_ms = (time.perf_counter() - started) * 1000.0
                        self._emit_status(None, None, 0, len(observations), owner_result.message)
                        self._emit_debug(None, None, None)
                        self._update_fps()
                        continue

                    collecting = self._collect is not None
                    self._maybe_collect(owner_result.target, now_ms)
                    obs_classify = owner_result.target
                    fast_motion = time.perf_counter() < self._motion_boost_until
                    if (
                        fast_motion
                        and obs_classify is not None
                        and getattr(obs_classify, "raw_landmarks", None) is not None
                    ):
                        obs_classify = replace(
                            obs_classify, landmarks=obs_classify.raw_landmarks
                        )
                    gesture, metrics = self.classifier.classify(
                        obs_classify,
                        now_ms,
                        prefer_numbers=self.settings.prefer_number_gestures,
                    )
                    metrics.fast_motion = fast_motion
                    self._gesture_history.append((time.strftime("%H:%M:%S"), gesture or "-", round(metrics.confidence, 2)))
                    self._update_pinch(gesture, owner_result.target, now_ms)
                    pinching = self.settings.pinch_drag and (
                        gesture == "pinch"
                        or self._pinch_now
                        or self._pinch_active
                        or self._dragging
                        or now_ms < self._pinch_guard_until_ms
                    )
                    # A custom model may label the wake palm as something else
                    # (point_up, thumb_up...). While the hand is geometrically
                    # an open palm, never fire a *static* binding. Swipes are
                    # normally performed with an open palm and must still work.
                    open_palm_pose = (
                        self.settings.palm_wake_only
                        and gesture not in DYNAMIC_GESTURES
                        and metrics.openness >= 0.84
                        and metrics.tip_distance >= 1.55
                    )
                    # While recording samples or pinching/dragging the user is
                    # deliberately holding a pose; do not fire bindings.
                    if (
                        collecting
                        or self._collect is not None
                        or pinching
                        or open_palm_pose
                    ):
                        self.fsm.update(None, metrics, now_ms)
                        action = None
                    else:
                        action = self.fsm.update(gesture, metrics, now_ms)
                    self._inference_ms = (time.perf_counter() - started) * 1000.0
                    self._emit_status(
                        gesture,
                        action.action if action else None,
                        metrics.confidence,
                        len(observations),
                        owner_result.message,
                        owner_locked=owner_result.state.value == "LOCKED",
                        gesture_label=gesture_name(gesture) if gesture else None,
                    )
                    self._emit_debug(owner_result.target, gesture, metrics, observations)
                    self._update_fps()
                except Exception:
                    # A single bad frame or a malformed custom model must never
                    # kill the inference thread; only repeated failures degrade
                    # to FAULT, and recovery is automatic on the next good frame.
                    self._frame_errors += 1
                    logger.exception(
                        "Inference step failed ({} consecutive)", self._frame_errors
                    )
                    if self._frame_errors in {1, 10}:
                        self._emit_message("识别出现异常，正在自动恢复…")
                    if self._frame_errors >= 10:
                        self.fsm.state = AppState.FAULT
                        self._emit_status(None, None, 0, 0, "识别连续异常", force=True)
                        self._stop.wait(1.0)
                    continue
        finally:
            if self._tracker is not None:
                self._tracker.close()
                self._tracker = None
            if self._face_tracker is not None:
                self._face_tracker.close()
                self._face_tracker = None

    def _process_face_frame(self, frame, now_ms: int, started: float) -> None:
        mode = self.settings.input_mode
        tracker = self._face_tracker
        if tracker is None:
            return
        if frame.shape[1] > 480 or frame.shape[0] > 360:
            import cv2

            frame = cv2.resize(frame, (480, 360), interpolation=cv2.INTER_AREA)
        label, metrics, observation = tracker.process(frame, mode)
        if observation is None:
            self.fsm.on_hand_lost()
            self._inference_ms = (time.perf_counter() - started) * 1000.0
            self._emit_status(None, None, 0.0, 0, "未检测到面部")
            self._emit_debug(None, None, None)
            self._update_fps()
            return
        self._gesture_history.append(
            (time.strftime("%H:%M:%S"), label or "-", round(metrics.confidence, 2))
        )
        action = self.fsm.update(label, metrics, now_ms)
        self._inference_ms = (time.perf_counter() - started) * 1000.0
        self._emit_status(
            label,
            action.action if action else None,
            metrics.confidence,
            0,
            "",
            gesture_label=gesture_name(label) if label else None,
        )
        self._emit_debug(observation, label, metrics, [])
        self._update_fps()

    def _ensure_tracker(self) -> None:
        mode = self.settings.input_mode
        if mode in {"face", "eye"}:
            if self._face_tracker is not None and self._face_mode == mode:
                return
            if self._face_tracker is not None:
                self._face_tracker.close()
            model = Path(project_root()) / "models" / "face_landmarker.task"
            if not model.is_file():
                raise RuntimeError("缺少面部模型，请运行 scripts/download_model.py")
            self._face_tracker = FaceTracker(str(model))
            self._face_mode = mode
            return
        desired_hands = self.settings.max_hands if self.settings.multi_person else 1
        retention = 2.0
        if self.settings.auto_reacquire and not self.settings.multi_person:
            retention = max(2.0, self.settings.reacquire_ms / 1000.0 + 1.0)
        wants = (desired_hands, self._mirror, round(retention, 1))
        if self._tracker is not None and self._tracker_key == wants:
            return
        if self._tracker is not None:
            self._tracker.close()
        model = Path(project_root()) / "models" / "hand_landmarker.task"
        self._tracker = HandTracker(
            model,
            max_hands=desired_hands,
            mirror=self._mirror,
            retention_s=retention,
        )
        self._tracker_key = wants

    def _apply_pending_config(self) -> None:
        with self._pending_lock:
            config = self._pending_config
            self._pending_config = None
        if config is None:
            return
        self.config = config
        self.settings = config.settings
        self._profile = profile_for(config.settings.performance_mode)
        if not config.settings.pinch_drag:
            self._stop_drag()
            self._pinch_active = False
        self.owner = OwnerResolver(config.settings)
        self.guard.set_settings(config.settings)
        self.executor.set_settings(config.settings)
        self.fsm.set_config(config)
        self.classifier.reset()
        self._load_custom_model()
        logger.info("Config reloaded")

    def _update_fps(self) -> None:
        """Frames actually inferred per second, averaged over 0.5 s.

        Interval-based EMA is unreliable here: frames often arrive in pairs
        (camera burst + mailbox), which would report 60+ FPS on a 30 FPS camera.
        """
        now = time.perf_counter()
        self._fps_count += 1
        elapsed = now - self._fps_window_start
        if elapsed >= 0.5:
            self._fps = self._fps_count / elapsed
            self._fps_window_start = now
            self._fps_count = 0

    def _emit_status(
        self,
        gesture: str | None,
        action: str | None,
        confidence: float,
        hands: int,
        message: str,
        owner_locked: bool = True,
        gesture_label: str | None = None,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        if not force and now - self._last_emit < 0.1 and action is None:
            return
        self._last_emit = now
        status = Status(
            state=self.fsm.state,
            gesture=gesture_label,
            confidence=confidence,
            fps=self._fps,
            hands=hands,
            action=action,
            multi_person=self.settings.multi_person,
            owner_locked=owner_locked,
            message=message or self.fsm.message,
            latency_ms=self._inference_ms,
        )
        try:
            self._on_status(status)
        except Exception:
            logger.exception("Status callback failed")

    def _emit_message(self, message: str) -> None:
        try:
            self._on_message(message)
        except Exception:
            logger.exception("Message callback failed")
