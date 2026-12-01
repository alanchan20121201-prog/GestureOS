from __future__ import annotations

from PySide6.QtCore import QObject
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from gestureos.types import AppState, Status
from gestureos.ui.theme import STATE_COLORS, STATE_LABELS, make_icon


class TrayController(QObject):
    def __init__(
        self,
        on_toggle_pause,
        on_open_window,
        on_toggle_orb,
        on_quit,
        on_open_terminal=None,
    ) -> None:
        super().__init__()
        self._on_toggle_pause = on_toggle_pause
        self._on_open_window = on_open_window
        self._pause_action = QAction("暂停识别", self)
        self._pause_action.triggered.connect(self._on_toggle_pause)

        self._orb_action = QAction("隐藏悬浮球", self)
        self._orb_action.triggered.connect(on_toggle_orb)

        window_action = QAction("打开主窗口", self)
        window_action.triggered.connect(on_open_window)

        terminal_action = QAction("打开终端", self)
        if on_open_terminal is None:
            terminal_action.setEnabled(False)
        else:
            terminal_action.triggered.connect(on_open_terminal)

        quit_action = QAction("退出 GestureOS", self)
        quit_action.triggered.connect(on_quit)

        menu = QMenu()
        menu.addAction(window_action)
        menu.addAction(terminal_action)
        menu.addSeparator()
        menu.addAction(self._pause_action)
        menu.addAction(self._orb_action)
        menu.addSeparator()
        menu.addAction(quit_action)
        self._menu = menu

        self._tray = QSystemTrayIcon(make_icon("#1D9E75"), self)
        self._tray.setToolTip("GestureOS · 启动中")
        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._activated)
        self._last_state: AppState | None = None

    def show(self) -> None:
        self._tray.show()

    def hide(self) -> None:
        self._tray.hide()

    def set_orb_visible(self, visible: bool) -> None:
        self._orb_action.setText("隐藏悬浮球" if visible else "显示悬浮球")

    def update_status(self, status: Status) -> None:
        state_label = STATE_LABELS.get(status.state, status.state.value)
        parts = [f"GestureOS · {state_label}"]
        if status.gesture:
            parts.append(f"{status.gesture} {status.confidence:.0%}")
        if status.multi_person:
            parts.append("多人")
        self._tray.setToolTip(" · ".join(parts))
        self._pause_action.setText("恢复识别" if status.state == AppState.SUSPENDED else "暂停识别")
        if status.state != self._last_state:
            self._last_state = status.state
            self._tray.setIcon(make_icon(STATE_COLORS.get(status.state, "#1D9E75")))

    def show_message(self, title: str, message: str) -> None:
        self._tray.showMessage(title, message, QSystemTrayIcon.MessageIcon.Information, 3500)

    def _activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._on_open_window()
