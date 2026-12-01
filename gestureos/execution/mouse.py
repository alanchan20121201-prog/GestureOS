from __future__ import annotations

import mss
from loguru import logger
from pynput.mouse import Button, Controller


class MouseExecutor:
    def __init__(self) -> None:
        self._controller = Controller()
        self._bounds = (0, 0, 1920, 1080)  # left, top, width, height

    def refresh_screen(self) -> tuple[int, int]:
        try:
            with mss.mss() as sct:
                # monitors[0] is the whole virtual desktop, so dragging works
                # across monitors placed at negative coordinates.
                monitor = sct.monitors[0]
                self._bounds = (
                    int(monitor["left"]),
                    int(monitor["top"]),
                    int(monitor["width"]),
                    int(monitor["height"]),
                )
        except Exception:
            logger.exception("Failed to read screen size")
        return self._bounds[2], self._bounds[3]

    def press_left(self) -> bool:
        try:
            self._controller.press(Button.left)
            return True
        except Exception:
            logger.exception("Mouse press failed")
            return False

    def release_left(self) -> bool:
        try:
            self._controller.release(Button.left)
            return True
        except Exception:
            logger.exception("Mouse release failed")
            return False

    def move_relative(self, dx: float, dy: float) -> None:
        try:
            x, y = self._controller.position
            left, top, width, height = self._bounds
            self._controller.position = (
                max(left, min(left + width - 1, int(x + dx))),
                max(top, min(top + height - 1, int(y + dy))),
            )
        except Exception:
            logger.exception("Mouse move failed")

    def scroll(self, dx: int = 0, dy: int = 0) -> bool:
        try:
            step_x = max(-100, min(100, int(dx)))
            step_y = max(-100, min(100, int(dy)))
            self._controller.scroll(step_x, step_y)
            return True
        except (TypeError, ValueError):
            logger.warning("Invalid scroll parameters: dx={} dy={}", dx, dy)
            return False
        except Exception:
            logger.exception("Scroll failed")
            return False

    def click(self, button: str = "left", clicks: int = 1) -> bool:
        mapping = {
            "left": Button.left,
            "right": Button.right,
            "middle": Button.middle,
        }
        btn = mapping.get(str(button).lower(), Button.left)
        try:
            count = max(1, min(5, int(clicks)))
            self._controller.click(btn, count)
            return True
        except (TypeError, ValueError):
            logger.warning("Invalid click parameters: button={} clicks={}", button, clicks)
            return False
        except Exception:
            logger.exception("Click failed")
            return False
