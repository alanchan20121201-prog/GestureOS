from __future__ import annotations

import time

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QMenu, QWidget

from gestureos.types import AppState, Status
from gestureos.ui.theme import STATE_COLORS, STATE_LABELS


class OrbWindow(QWidget):
    """Always-on-top, draggable status orb."""

    def __init__(self, on_toggle_pause, on_settings, on_quit) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(88, 88)
        self.setToolTip("GestureOS · 启动中")

        self._on_toggle_pause = on_toggle_pause
        self._on_settings = on_settings
        self._on_quit = on_quit
        self._status: Status | None = None
        self._flash_until = 0.0
        self._drag_offset: QPoint | None = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self.update)
        self._timer.start(50)
        self._place()

    def _place(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
        self.move(area.right() - self.width() - 24, area.bottom() - self.height() - 48)

    def apply_status(self, status: Status) -> None:
        self._status = status
        if status.action:
            self._flash_until = time.monotonic() + 0.5
        state_label = STATE_LABELS.get(status.state, status.state.value)
        lines = [f"GestureOS · {state_label}"]
        if status.gesture:
            lines.append(f"手势：{status.gesture}  {status.confidence:.0%}")
        lines.append(f"FPS {status.fps:.0f} · 手 {status.hands}")
        if status.message:
            lines.append(status.message)
        self.setToolTip("\n".join(lines))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        status = self._status
        color = QColor(STATE_COLORS.get(status.state if status else AppState.BOOT, "#888780"))
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = self.rect().center()
        cx, cy = center.x(), center.y()

        now = time.monotonic()
        if now < self._flash_until:
            progress = 1.0 - (self._flash_until - now) / 0.5
            ring = QColor(color)
            ring.setAlpha(int(130 * (1.0 - progress)))
            painter.setPen(QPen(ring, 2))
            radius = int(32 + 18 * progress)
            painter.drawEllipse(cx - radius, cy - radius, radius * 2, radius * 2)

        halo = QColor(color)
        halo.setAlpha(55)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(cx - 38, cy - 38, 76, 76)

        painter.setBrush(color)
        painter.setPen(QPen(QColor(255, 255, 255, 200), 2))
        painter.drawEllipse(cx - 30, cy - 30, 60, 60)

        if status and status.gesture is not None:
            arc = QColor(255, 255, 255, 170)
            painter.setPen(QPen(arc, 3))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            span = int(max(0.0, min(1.0, status.confidence)) * 360 * 16)
            painter.drawArc(cx - 24, cy - 24, 48, 48, 90 * 16, -span)

        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
        elif event.button() == Qt.MouseButton.RightButton:
            self._show_menu(event.globalPosition().toPoint())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_offset = None

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_settings()

    def _show_menu(self, position: QPoint) -> None:
        menu = QMenu(self)
        paused = self._status is not None and self._status.state == AppState.SUSPENDED
        menu.addAction("恢复识别" if paused else "暂停识别", self._on_toggle_pause)
        menu.addAction("打开主窗口…", self._on_settings)
        menu.addSeparator()
        menu.addAction("退出 GestureOS", self._on_quit)
        menu.exec(position)
