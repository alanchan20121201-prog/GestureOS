from __future__ import annotations

import time
from typing import Any

from loguru import logger
from pynput.keyboard import Controller, Key, KeyCode

_MODIFIERS = {"ctrl", "alt", "shift", "cmd"}

_SPECIAL: dict[str, Any] = {
    "ctrl": Key.ctrl,
    "control": Key.ctrl,
    "alt": Key.alt,
    "option": Key.alt,
    "shift": Key.shift,
    "cmd": Key.cmd,
    "command": Key.cmd,
    "win": Key.cmd,
    "super": Key.cmd,
    "space": Key.space,
    "enter": Key.enter,
    "return": Key.enter,
    "tab": Key.tab,
    "esc": Key.esc,
    "escape": Key.esc,
    "backspace": Key.backspace,
    "delete": Key.delete,
    "pageup": Key.page_up,
    "page_up": Key.page_up,
    "pagedown": Key.page_down,
    "page_down": Key.page_down,
    "home": Key.home,
    "end": Key.end,
    "left": Key.left,
    "right": Key.right,
    "up": Key.up,
    "down": Key.down,
    "media_play_pause": Key.media_play_pause,
    "media_next": Key.media_next,
    "media_prev": Key.media_previous,
    "volume_up": Key.media_volume_up,
    "volume_down": Key.media_volume_down,
    "mute": Key.media_volume_mute,
    "print_screen": Key.print_screen,
}


def _resolve(token: str) -> Any:
    name = token.strip().lower()
    if not name:
        raise ValueError("empty key token")
    if name in _SPECIAL:
        return _SPECIAL[name]
    if len(name) == 1:
        return KeyCode.from_char(name)
    if name.startswith("f") and name[1:].isdigit():
        code = int(name[1:])
        if 1 <= code <= 20:
            return getattr(Key, f"f{code}")
    # Let pynput try to interpret it as a named key.
    known = getattr(Key, name, None)
    if known is not None:
        return known
    raise ValueError(f"unknown key: {token}")


class KeyboardExecutor:
    def __init__(self) -> None:
        self._controller = Controller()

    def send_hotkey(self, keys: list[str]) -> bool:
        if not keys or len(keys) > 6:
            return False
        pressed: list[Any] = []
        try:
            resolved = [_resolve(key) for key in keys]
            for key in resolved:
                self._controller.press(key)
                pressed.append(key)
                time.sleep(0.01)
            for key in reversed(pressed):
                self._controller.release(key)
            logger.debug("Hotkey sent: {}", keys)
            return True
        except Exception as exc:
            logger.warning("Failed to send hotkey {}: {}", keys, exc)
            for key in reversed(pressed):
                try:
                    self._controller.release(key)
                except Exception:
                    pass
            return False

    def send_key(self, key: str) -> bool:
        return self.send_hotkey([key])
