from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from loguru import logger

from gestureos.config_store.models import Settings
from gestureos.execution.keyboard import KeyboardExecutor
from gestureos.execution.mouse import MouseExecutor
from gestureos.execution.system import launch_app, take_screenshot
from gestureos.types import Action


def _as_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class ActionExecutor:
    def __init__(self, settings: Settings, on_message: Callable[[str], None] | None = None) -> None:
        self.settings = settings
        self._keyboard = KeyboardExecutor()
        self._mouse = MouseExecutor()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gesture-action")
        self._on_message = on_message
        self._drag_lock = threading.Lock()
        self._dragging = False

    def set_settings(self, settings: Settings) -> None:
        self.settings = settings

    def execute(self, action: Action) -> bool:
        try:
            kind = action.action
            if kind == "screenshot":
                fmt = str(action.params.get("format", self.settings.screenshot_format))
                directory = str(action.params.get("dir", self.settings.screenshot_dir))
                self._pool.submit(self._screenshot, directory, fmt)
                return True
            if kind == "hotkey":
                keys = action.params.get("keys", [])
                if isinstance(keys, str):
                    keys = [part.strip() for part in keys.split("+") if part.strip()]
                return self._keyboard.send_hotkey(list(keys))
            if kind == "scroll":
                return self._mouse.scroll(
                    dx=_as_int(action.params.get("dx", 0)),
                    dy=_as_int(action.params.get("dy", 0)),
                )
            if kind == "click":
                return self._mouse.click(
                    button=str(action.params.get("button", "left")),
                    clicks=_as_int(action.params.get("clicks", 1), 1),
                )
            if kind == "media_play_pause":
                return self._keyboard.send_key("media_play_pause")
            if kind == "volume_up":
                return self._keyboard.send_key("volume_up")
            if kind == "volume_down":
                return self._keyboard.send_key("volume_down")
            if kind == "launch":
                path = str(action.params.get("path", ""))
                if not path:
                    return False
                self._pool.submit(self._launch, path)
                return True
            logger.warning("Unknown action type: {}", kind)
            return False
        except Exception:
            logger.exception("Action execution failed: {}", action)
            return False

    def screen_size(self) -> tuple[int, int]:
        return self._mouse.refresh_screen()

    @property
    def dragging(self) -> bool:
        return self._dragging

    def begin_drag(self) -> bool:
        with self._drag_lock:
            if self._dragging:
                return True
            if not self._mouse.press_left():
                return False
            self._dragging = True
            logger.debug("Drag started")
            return True

    def drag_by(self, dx: float, dy: float) -> None:
        with self._drag_lock:
            if not self._dragging:
                return
            self._mouse.move_relative(dx, dy)

    def end_drag(self) -> None:
        with self._drag_lock:
            if not self._dragging:
                return
            self._mouse.release_left()
            self._dragging = False
            logger.debug("Drag ended")

    def _screenshot(self, directory: str, fmt: str) -> None:
        try:
            path = take_screenshot(directory, fmt)
        except Exception:
            logger.exception("Screenshot task failed")
            path = None
        self._notify(f"截图已保存：{path}" if path else "截图失败")

    def _launch(self, path: str) -> None:
        ok = launch_app(path)
        self._notify("已打开应用" if ok else f"打开应用失败：{path}")

    def _notify(self, message: str) -> None:
        if self._on_message is not None:
            try:
                self._on_message(message)
            except Exception:
                logger.exception("Message callback failed")

    def shutdown(self) -> None:
        self.end_drag()
        # Wait for in-flight actions (e.g. a screenshot being written) so a
        # quick quit cannot leave a half-written file or lock it.
        self._pool.shutdown(wait=True, cancel_futures=True)
