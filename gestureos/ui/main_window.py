from __future__ import annotations

import time
import zipfile

import numpy as np
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QComboBox,
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gestureos.config_store.models import AppConfig
from gestureos.config_store.store import (
    app_data_dir,
    default_screenshot_dir,
    load_config,
    reset_config,
    save_config,
)
from gestureos.types import AppState, Status
from gestureos.ui.settings_pages import SettingsPages
from gestureos.ui.terminal_page import TerminalPage
from gestureos.ui.theme import ACCENT, STATE_COLORS, STATE_LABELS, app_icon, make_icon

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class PreviewWidget(QWidget):
    """Camera preview with live overlays, painted without extra widgets."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: QImage | None = None
        self._image_rect = QRectF()
        self._status: Status | None = None
        self._debug_enabled = False
        self._bystander_enabled = True
        self._active = True
        self._compact = False
        self._practice = False
        self._debug_payload: dict | None = None
        self._skel_points: np.ndarray | None = None
        self._skel_vel: np.ndarray | None = None
        self._skel_ts = 0.0

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        if not self._active:
            self._image = None
            self._debug_payload = None
            self._image_rect = QRectF()
        self.update()

    def set_debug_enabled(self, enabled: bool) -> None:
        self._debug_enabled = bool(enabled)
        self.update()

    def set_bystander_enabled(self, enabled: bool) -> None:
        self._bystander_enabled = bool(enabled)
        self.update()

    def set_compact(self, compact: bool) -> None:
        self._compact = bool(compact)
        self.update()

    def set_practice(self, enabled: bool) -> None:
        self._practice = bool(enabled)
        self.update()

    @property
    def debug_enabled(self) -> bool:
        return self._debug_enabled

    def _update_skeleton_state(self, payload: dict | None) -> None:
        points = payload.get("landmarks") if payload else None
        if points is None or len(points) < 21:
            self._skel_points = None
            self._skel_vel = None
            return
        arr = np.asarray(points, dtype=float)[:, :2]
        now = time.perf_counter()
        if self._skel_points is None or self._skel_points.shape != arr.shape:
            self._skel_points = arr
            self._skel_vel = np.zeros_like(arr)
            self._skel_ts = now
            return
        dt = max(now - self._skel_ts, 1e-3)
        velocity = (arr - self._skel_points) / dt
        alpha, beta = 0.75, 0.35
        self._skel_points = self._skel_points + alpha * (arr - self._skel_points)
        self._skel_vel = self._skel_vel + beta * (velocity - self._skel_vel)
        self._skel_ts = now

    def tick_skeleton(self) -> None:
        """60Hz interpolation so the overlay follows the hand smoothly."""
        if self._skel_points is None or self._skel_vel is None:
            return
        now = time.perf_counter()
        dt = min(max(now - self._skel_ts, 0.0), 0.05)
        predicted = self._skel_points + self._skel_vel * dt
        offset = predicted - self._skel_points
        norm = float(np.linalg.norm(offset, axis=1).max())
        if norm > 0.03:
            predicted = self._skel_points + offset * (0.03 / norm)
        self._skel_points = predicted
        self._skel_ts = now
        self.update()

    def set_debug(self, payload: dict | None) -> None:
        self._debug_payload = payload
        self._update_skeleton_state(payload)
        self.update()

    def set_frame(self, frame) -> None:
        if frame is None or not self._active:
            return
        shape = getattr(frame, "shape", None)
        if shape is None or len(shape) != 3 or shape[2] != 3 or len(shape) < 2:
            return
        height, width = shape[:2]
        if width <= 0 or height <= 0:
            return
        rgb = frame[:, :, ::-1].copy()
        self._image = QImage(
            rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888
        ).copy()
        self.update()

    def set_status(self, status: Status) -> None:
        self._status = status
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 14, 14)
        painter.setClipPath(path)
        painter.fillPath(path, QColor("#101010"))

        if self._active and self._image is not None:
            scaled = self._image.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawImage(x, y, scaled)
            self._image_rect = QRectF(x, y, scaled.width(), scaled.height())
        else:
            self._image_rect = QRectF()
            painter.setPen(QColor("#6B6A64"))
            font = QFont(self.font())
            font.setPointSize(12)
            painter.setFont(font)
            text = (
                "摄像头画面将在此显示"
                if self._active
                else "预览已关闭\n手势识别仍在运行"
            )
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text)

        if self._active and self._bystander_enabled:
            self._draw_bystanders(painter)
        if self._active and self._debug_enabled:
            self._draw_skeleton(painter)
            self._draw_feature_panel(painter)

        self._draw_overlay(painter)
        painter.setClipping(False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#2A2A27"), 1))
        painter.drawPath(path)

    def _to_screen(self, landmark, rect: QRectF) -> QPointF:
        return QPointF(
            rect.x() + float(landmark[0]) * rect.width(),
            rect.y() + float(landmark[1]) * rect.height(),
        )

    def _draw_bystanders(self, painter: QPainter) -> None:
        payload = self._debug_payload
        if not payload or self._image_rect.isEmpty():
            return
        others = payload.get("others") or []
        if not others:
            return
        painter.save()
        painter.setClipRect(self._image_rect)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for landmarks in others:
            if landmarks is None or len(landmarks) < 21:
                continue
            painter.setPen(QPen(QColor(136, 135, 128, 120), 1.5))
            for start, end in HAND_CONNECTIONS:
                painter.drawLine(
                    self._to_screen(landmarks[start], self._image_rect),
                    self._to_screen(landmarks[end], self._image_rect),
                )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(180, 179, 172, 160))
            for index in range(21):
                point = self._to_screen(landmarks[index], self._image_rect)
                painter.drawEllipse(point, 2.0, 2.0)
        painter.restore()

    def _draw_skeleton(self, painter: QPainter) -> None:
        payload = self._debug_payload
        if not payload or self._image_rect.isEmpty():
            return
        landmarks = (
            self._skel_points
            if self._skel_points is not None
            else payload.get("landmarks")
        )
        if landmarks is None or len(landmarks) < 21:
            return
        painter.save()
        painter.setClipRect(self._image_rect)
        if payload.get("mode") not in {"face", "eye"}:
            painter.setPen(QPen(QColor(29, 158, 117, 220), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for start, end in HAND_CONNECTIONS:
                painter.drawLine(
                    self._to_screen(landmarks[start], self._image_rect),
                    self._to_screen(landmarks[end], self._image_rect),
                )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 230))
        count = 21 if payload.get("mode") not in {"face", "eye"} else len(landmarks)
        for index in range(count):
            point = self._to_screen(landmarks[index], self._image_rect)
            radius = 3.5 if index in (4, 8, 12, 16, 20) else 2.5
            painter.drawEllipse(point, radius, radius)
        painter.restore()

    def _draw_feature_panel(self, painter: QPainter) -> None:
        payload = self._debug_payload
        if not payload:
            return
        metrics = payload.get("metrics")
        if metrics is None:
            return
        gesture = payload.get("gesture") or "无"
        latency = float(payload.get("latency_ms", 0.0))
        frame_age = float(payload.get("frame_age_ms", 0.0))
        lines = [
            f"open {metrics.openness:4.2f}  tipD {metrics.tip_distance:4.2f}  spread {metrics.spread:4.2f}",
            f"facing {metrics.palm_facing:4.2f}  pinch {metrics.pinch:4.2f}  fingers {metrics.finger_count}  inf {latency:.1f}ms",
            f"open_score {metrics.open_score:4.2f}  conf {metrics.confidence:4.2f}  -> {gesture}",
            f"帧龄 {frame_age:.0f} ms  ·  推理 {latency:.1f} ms",
            f"{payload.get('backend', '?')} {float(payload.get('capture_fps', 0)):.0f}fps  "
            + " ".join(
                f"{g}:{c:.2f}" for _, g, c in (payload.get("gesture_history") or [])[-4:]
            ),
        ]
        if self._practice:
            checks = {
                "捏合": metrics.pinch <= 0.30 and metrics.openness >= 0.10,
                "张掌": metrics.openness >= 0.84 and metrics.tip_distance >= 1.55,
                "握拳": metrics.openness <= 0.10 and metrics.pinch >= 0.20,
                "OK": metrics.pinch <= 0.30 and metrics.spread >= 0.75,
            }
            lines.append("练习 " + " ".join(f"{k}{'✓' if ok else '✗'}" for k, ok in checks.items()))
        if self._compact:
            lines = lines[:2] + ["… 展开调试查看完整特征"]
        font = QFont("Cascadia Mono")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(8)
        painter.setFont(font)
        text_metrics = painter.fontMetrics()
        width = max(text_metrics.horizontalAdvance(line) for line in lines) + 18
        line_height = text_metrics.height()
        height = line_height * len(lines) + 14
        top = 48.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(10, 10, 10, 195))
        painter.drawRoundedRect(QRectF(14, top, width, height), 8, 8)
        painter.setPen(QColor(225, 224, 218))
        for index, line in enumerate(lines):
            painter.drawText(
                QRectF(23, top + 7 + index * line_height, width - 18, line_height),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                line,
            )

    def _draw_overlay(self, painter: QPainter) -> None:
        status = self._status
        font = QFont(self.font())
        font.setPointSize(9)
        painter.setFont(font)

        state = status.state if status else AppState.BOOT
        color = STATE_COLORS.get(state, "#888780")
        label = STATE_LABELS.get(state, "启动中")
        self._chip(painter, 14, 14, f"● {label}", color, QColor(16, 16, 16, 205))

        if status is None:
            return
        text = f"FPS {status.fps:.0f} · 手 {status.hands}"
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(text) + 18
        self._chip(
            painter,
            self.width() - width - 14,
            14,
            text,
            "#CFCEC8",
            QColor(16, 16, 16, 205),
        )

        if status.gesture:
            font = QFont(self.font())
            font.setPointSize(16)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(18, self.height() - 54, status.gesture)

            bar_width = 168
            left = 18
            top = self.height() - 44
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 46))
            painter.drawRoundedRect(QRectF(left, top, bar_width, 5), 2.5, 2.5)
            painter.setBrush(QColor(color))
            confidence = max(0.0, min(1.0, status.confidence))
            painter.drawRoundedRect(
                QRectF(left, top, bar_width * confidence, 5), 2.5, 2.5
            )

        if status.message:
            font = QFont(self.font())
            font.setPointSize(9)
            painter.setFont(font)
            painter.setPen(QColor(220, 219, 214, 190))
            painter.drawText(
                QRectF(18, self.height() - 26, self.width() - 36, 16),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                status.message,
            )

    def _chip(
        self, painter: QPainter, x: float, y: float, text: str, fg, bg: QColor
    ) -> None:
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(text) + 18
        height = metrics.height() + 8
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawRoundedRect(QRectF(x, y, width, height), height / 2, height / 2)
        painter.setPen(QColor(fg))
        painter.drawText(
            QRectF(x, y, width, height), Qt.AlignmentFlag.AlignCenter, text
        )


class DashboardPage(QWidget):
    pause_requested = Signal()
    open_screenshots = Signal()
    open_config = Signal()
    debug_toggled = Signal(bool)
    preview_toggled = Signal(bool)

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self._values: dict[str, QLabel] = {}
        self._build(config)

    def _build(self, config: AppConfig) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        left = QVBoxLayout()
        self.preview = PreviewWidget()
        left.addWidget(self.preview, 1)
        hint = QLabel("张开手掌唤醒 → 保持手势完成动作。所有处理都在本机完成。")
        hint.setObjectName("Hint")
        left.addWidget(hint)
        layout.addLayout(left, 1)

        side = QVBoxLayout()
        side.setSpacing(12)
        side.addWidget(self._build_status_card())
        side.addWidget(self._build_quick_card(config))
        side.addStretch(1)
        container = QWidget()
        container.setLayout(side)
        container.setFixedWidth(276)
        layout.addWidget(container)

    def _build_status_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        title = QLabel("运行状态")
        title.setObjectName("CardTitle")
        layout.addWidget(title)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        for index, (key, caption) in enumerate(
            (
                ("state", "状态"),
                ("gesture", "当前手势"),
                ("confidence", "置信度"),
                ("fps", "帧率"),
            )
        ):
            box = QVBoxLayout()
            box.setSpacing(2)
            label = QLabel(caption)
            label.setObjectName("CardTitle")
            value = QLabel("—")
            value.setObjectName("Metric")
            value.setStyleSheet("font-size: 17px; font-weight: 600;")
            box.addWidget(label)
            box.addWidget(value)
            self._values[key] = value
            grid.addLayout(box, index // 2, index % 2)

        layout.addLayout(grid)
        self._message = QLabel("等待摄像头…")
        self._message.setObjectName("Hint")
        self._message.setWordWrap(True)
        layout.addWidget(self._message)
        return card

    def _build_quick_card(self, config: AppConfig) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)

        title = QLabel("快捷操作")
        title.setObjectName("CardTitle")
        layout.addWidget(title)

        self.pause_button = QPushButton("暂停识别")
        self.pause_button.setObjectName("Primary")
        self.pause_button.clicked.connect(self.pause_requested.emit)
        layout.addWidget(self.pause_button)

        screenshot_button = QPushButton("打开截图目录")
        screenshot_button.clicked.connect(self.open_screenshots.emit)
        layout.addWidget(screenshot_button)

        config_button = QPushButton("打开配置目录")
        config_button.clicked.connect(self.open_config.emit)
        layout.addWidget(config_button)

        mode = "自定义模型" if config.settings.model_mode == "custom" else "内置几何模型"
        self._mode_label = QLabel(f"识别方式：{mode}")
        self._mode_label.setObjectName("Hint")
        self._mode_label.setWordWrap(True)
        layout.addWidget(self._mode_label)

        self.preview_check = QCheckBox("预览")
        self.preview_check.setChecked(config.settings.show_preview)
        self.preview_check.setToolTip("关闭后不再显示/传输摄像头画面，手势识别继续运行")
        self.preview_check.toggled.connect(self.preview_toggled.emit)
        layout.addWidget(self.preview_check)

        self.debug_check = QCheckBox("调试叠加（骨架 + 特征）")
        self.debug_check.setChecked(config.settings.show_skeleton)
        self.debug_check.setToolTip("在预览上显示 21 点骨架与实时特征值，用于排查误判")
        self.debug_check.toggled.connect(self.debug_toggled.emit)
        layout.addWidget(self.debug_check)
        return card

    def set_model_mode(self, config: AppConfig) -> None:
        mode = "自定义模型" if config.settings.model_mode == "custom" else "内置几何模型"
        self._mode_label.setText(f"识别方式：{mode}")

    def update_status(self, status: Status) -> None:
        self.preview.set_status(status)
        state_label = STATE_LABELS.get(status.state, status.state.value)
        self._values["state"].setText(state_label)
        self._values["state"].setStyleSheet(
            f"font-size: 17px; font-weight: 600; color: {STATE_COLORS.get(status.state, '#ECEBE7')};"
        )
        self._values["gesture"].setText(status.gesture or "—")
        self._values["confidence"].setText(f"{status.confidence:.0%}")
        self._values["fps"].setText(f"{status.fps:.0f}")
        self._message.setText(status.message or "—")
        paused = status.state == AppState.SUSPENDED
        self.pause_button.setText("恢复识别" if paused else "暂停识别")


class MainWindow(QMainWindow):
    """The full application window: navigation, live preview and settings."""

    mode_changed = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        engine,
        on_save,
        on_pause_toggle,
        *,
        sample_signal=None,
        done_signal=None,
        on_minimized=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self._preview_on = bool(config.settings.show_preview)
        self.engine = engine
        self._on_save = on_save
        self._on_pause_toggle = on_pause_toggle
        self._sample_signal = sample_signal
        self._done_signal = done_signal
        self._on_minimized = on_minimized
        self._force_close = False
        self._settings: SettingsPages | None = None
        self._dashboard: DashboardPage | None = None
        self._terminal: TerminalPage | None = None
        self._last_status: Status | None = None
        self._last_beep = 0.0

        self._last_frame_seq = 0
        self.setWindowTitle("GestureOS · 抬手之间，万物可控")
        self.setWindowIcon(app_icon())
        self.resize(1120, 760)
        self.setMinimumSize(940, 640)
        self._build()
        self._terminal = TerminalPage(self.engine, lambda: self.config)
        self._install_pages(config)

    # -------------------------------------------------------------------- chrome
    def _build(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_topbar())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._build_sidebar())
        self._stack = QStackedWidget()
        body.addWidget(self._stack, 1)
        root.addLayout(body, 1)
        self._bottombar = self._build_bottombar()
        root.addWidget(self._bottombar)
        self.setCentralWidget(central)

    def _build_topbar(self) -> QWidget:
        bar = QFrame()
        bar.setFixedHeight(62)
        bar.setStyleSheet("QFrame { background: #111211; border-bottom: 1px solid #292A26; }")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(20, 8, 20, 8)
        layout.setSpacing(10)

        self._page_title = QLabel("概览")
        self._page_title.setStyleSheet("font-size: 16px; font-weight: 600;")
        layout.addWidget(self._page_title)
        layout.addStretch(1)
        self._mode_combo = QComboBox()
        for label, value in (("手部", "hand"), ("面部", "face"), ("眼部", "eye")):
            self._mode_combo.addItem(label, value)
        self._mode_combo.setToolTip("随时切换：手部 / 面部 / 眼部识别")
        self._mode_combo.currentIndexChanged.connect(
            lambda: self.mode_changed.emit(self._mode_combo.currentData())
        )
        layout.addWidget(self._mode_combo)

        self._state_chip = QLabel("● 启动中")
        self._state_chip.setObjectName("Chip")
        self._fps_chip = QLabel("FPS 0 · 手 0")
        self._fps_chip.setObjectName("Chip")
        layout.addWidget(self._state_chip)
        layout.addWidget(self._fps_chip)

        self._pause_button = QPushButton("暂停识别")
        self._pause_button.clicked.connect(self._toggle_pause)
        layout.addWidget(self._pause_button)
        return bar

    def _build_sidebar(self) -> QWidget:
        wrapper = QWidget()
        wrapper.setFixedWidth(196)
        wrapper.setObjectName("SidebarWrap")
        wrapper.setStyleSheet("QWidget#SidebarWrap { background: #0B0C0B; }")
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(10, 14, 10, 12)
        layout.setSpacing(4)

        brand_row = QHBoxLayout()
        icon = QLabel()
        icon.setPixmap(make_icon(ACCENT).pixmap(28, 28))
        brand = QLabel("GestureOS")
        brand.setStyleSheet("font-size: 17px; font-weight: 700;")
        brand_row.addWidget(icon)
        brand_row.addWidget(brand)
        brand_row.addStretch(1)
        layout.addLayout(brand_row)

        slogan = QLabel("抬手之间，万物可控")
        slogan.setObjectName("Slogan")
        slogan.setStyleSheet("font-size: 11px; padding-left: 2px;")
        layout.addWidget(slogan)
        layout.addSpacing(10)

        self._nav = QListWidget()
        self._nav.setObjectName("Sidebar")
        self._nav.setFrameShape(QFrame.Shape.NoFrame)
        layout.addWidget(self._nav, 1)
        self._nav.currentRowChanged.connect(self._on_nav_changed)

        version = QLabel("v1.0 · 本地运行")
        version.setObjectName("Hint")
        version.setStyleSheet("font-size: 11px; padding-left: 6px;")
        layout.addWidget(version)
        return wrapper

    def _build_bottombar(self) -> QWidget:
        bar = QFrame()
        bar.setFixedHeight(58)
        bar.setStyleSheet("QFrame { background: #111211; border-top: 1px solid #292A26; }")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(20, 8, 20, 8)

        self._save_hint = QLabel("修改后点击「保存并应用」立即生效")
        self._save_hint.setObjectName("Hint")
        layout.addWidget(self._save_hint, 1)

        reset_button = QPushButton("恢复默认")
        reset_button.setObjectName("Ghost")
        reset_button.clicked.connect(self._reset_defaults)
        save_button = QPushButton("保存并应用")
        save_button.setObjectName("Primary")
        save_button.clicked.connect(self._save)
        layout.addWidget(reset_button)
        layout.addWidget(save_button)
        return bar

    # --------------------------------------------------------------------- pages
    def _install_pages(self, config: AppConfig) -> None:
        if self._settings is not None:
            self._settings.shutdown()
            self._settings.deleteLater()
            self._settings = None
        if self._terminal is not None:
            self._stack.removeWidget(self._terminal)
        while self._stack.count():
            widget = self._stack.widget(0)
            self._stack.removeWidget(widget)
            widget.deleteLater()
        self._nav.blockSignals(True)
        self._nav.clear()

        self._dashboard = DashboardPage(config)
        self._dashboard.pause_requested.connect(self._toggle_pause)
        self._dashboard.open_screenshots.connect(self._open_screenshots)
        self._dashboard.open_config.connect(self._open_config_dir)
        self._dashboard.debug_toggled.connect(self._dashboard.preview.set_debug_enabled)
        self._dashboard.preview.set_debug_enabled(self._dashboard.debug_check.isChecked())
        self._dashboard.preview.set_bystander_enabled(config.settings.show_bystander)
        self._dashboard.preview_check.setChecked(self._preview_on)
        self._dashboard.preview_toggled.connect(self._set_preview_on)
        self._dashboard.preview.set_active(self._preview_on)
        self._stack.addWidget(self._padded(self._dashboard))
        self._nav.addItem("概览")

        self._settings = SettingsPages(
            config,
            engine=self.engine,
            sample_signal=self._sample_signal,
            done_signal=self._done_signal,
        )
        for name, page in self._settings.pages():
            self._stack.addWidget(self._padded(page))
            self._nav.addItem(name)

        if self._terminal is not None:
            self._stack.addWidget(self._terminal)
            self._nav.addItem("终端")

        self._stack.addWidget(self._padded(self._build_about_page()))
        self._nav.addItem("关于")

        self._nav.blockSignals(False)
        self._nav.setCurrentRow(0)
        if self._dashboard is not None and self._last_status is not None:
            self._dashboard.update_status(self._last_status)

    def _padded(self, widget: QWidget) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(28, 22, 28, 22)
        layout.setSpacing(0)
        layout.addWidget(widget)
        return wrapper

    def _build_about_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)

        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(10)

        title = QLabel("GestureOS")
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        slogan = QLabel("抬手之间，万物可控。基于普通摄像头的本地手势控制。")
        slogan.setObjectName("Hint")
        layout.addWidget(title)
        layout.addWidget(slogan)
        layout.addSpacing(6)

        privacy = QLabel(
            "· 画面只在本机内存中处理，不上传、不落盘\n"
            "· 训练样本只保存归一化后的手部关键点坐标，不含画面\n"
            "· 默认零网络请求；只有你主动下载云端模型时才会访问填写的链接\n"
            "· 截图只保存到你指定的目录"
        )
        privacy.setWordWrap(True)
        layout.addWidget(privacy)
        layout.addSpacing(8)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for index, (text, handler) in enumerate(
            (
                ("打开配置目录", self._open_config_dir),
                ("打开截图目录", self._open_screenshots),
                ("打开样本目录", self._open_training_dir),
                ("导出配置…", self._export_config),
                ("导入配置…", self._import_config),
                ("导出诊断包…", self._export_diagnostics),
            )
        ):
            button = QPushButton(text)
            button.setMinimumHeight(36)
            button.clicked.connect(handler)
            grid.addWidget(button, index // 3, index % 3)
        for column in range(3):
            grid.setColumnStretch(column, 1)
        layout.addLayout(grid)
        outer.addWidget(card)
        outer.addStretch(1)
        return page

    def _export_config(self) -> None:
        if self._settings is None:
            return
        try:
            config = self._settings.collect()
        except ValueError as exc:
            QMessageBox.warning(self, "配置有误", str(exc))
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出配置", "gestureos-config.json", "JSON (*.json)"
        )
        if not path:
            return
        try:
            Path(path).write_text(config.model_dump_json(indent=2), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        QMessageBox.information(self, "导出成功", f"配置已保存到：\n{path}")

    def _export_diagnostics(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "导出诊断包", f"gestureos-{datetime.now():%Y%m%d-%H%M}.zip",
            "ZIP (*.zip)",
        )
        if not path:
            return
        try:
            from gestureos.config_store.store import app_data_dir

            base = app_data_dir()
            files = [
                base / "config.json",
                base / "diagnostics" / "features.csv",
                base / "training" / "samples.jsonl",
                base / "instance.json",
            ]
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
                for item in files:
                    if item.is_file():
                        archive.write(item, item.relative_to(base).as_posix())
                archive.writestr(
                    "summary.json",
                    json.dumps(
                        {
                            "exported": datetime.now().isoformat(timespec="seconds"),
                            "model_mode": self.config.settings.model_mode,
                            "model_path": self.config.settings.model_path,
                            "performance_mode": self.config.settings.performance_mode,
                            "bindings": [
                                b.model_dump() for b in self.config.bindings
                            ],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                )
        except OSError as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        QMessageBox.information(self, "导出成功", f"诊断包已保存到：\n{path}")

    def _import_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "导入配置", "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            config = AppConfig.model_validate_json(
                Path(path).read_text(encoding="utf-8")
            )
        except Exception as exc:
            QMessageBox.warning(self, "配置无效", f"无法读取该配置文件：\n{exc}")
            return
        answer = QMessageBox.question(
            self,
            "导入配置",
            f"将覆盖当前全部设置（{len(config.bindings)} 条绑定、"
            f"{len(config.enabled_gestures)} 个启用手势）。继续？",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            save_config(config)
        except OSError as exc:
            QMessageBox.warning(self, "导入失败", f"无法写入配置：{exc}")
            return
        config = load_config()  # normalise defaults and migrations
        self._install_pages(config)
        self.config = config
        self._on_save(config)
        self._save_hint.setText("配置已导入并立即生效")

    def _on_nav_changed(self, index: int) -> None:
        if index < 0:
            return
        self._stack.setCurrentIndex(index)
        if index < self._nav.count():
            name = self._nav.item(index).text()
            self._page_title.setText(name)
            self._bottombar.setVisible(name not in {"概览", "终端"})

    def show_page(self, name: str) -> None:
        for index in range(self._nav.count()):
            if self._nav.item(index).text() == name:
                self._nav.setCurrentRow(index)
                return

    # -------------------------------------------------------------------- status
    def apply_status(self, status: Status) -> None:
        self._last_status = status
        if self._terminal is not None:
            self._terminal.update_status(status)
        if self._dashboard is not None:
            self._dashboard.update_status(status)
        state_label = STATE_LABELS.get(status.state, status.state.value)
        color = STATE_COLORS.get(status.state, "#888780")
        self._state_chip.setText(f"● {state_label}")
        self._state_chip.setStyleSheet(
            f"color: {color}; background: #232321; border-radius: 10px; padding: 4px 10px;"
        )
        self._fps_chip.setText(f"FPS {status.fps:.0f} · 手 {status.hands}")
        paused = status.state == AppState.SUSPENDED
        self._pause_button.setText("恢复识别" if paused else "暂停识别")
        if status.action and self.config.settings.enable_sound:
            now = time.monotonic()
            if now - self._last_beep >= 0.35:
                self._last_beep = now
                QApplication.beep()

    def set_frame(self, frame) -> None:
        if isinstance(frame, tuple) and len(frame) == 2:
            seq, frame = frame
            self._last_frame_seq = seq
        if self._dashboard is not None:
            self._dashboard.preview.set_frame(frame)
        if self.engine is not None:
            self.engine.frame_consumed()

    def set_debug(self, payload) -> None:
        if payload and payload.get("seq", 0) < self._last_frame_seq - 1:
            return  # drop stale skeleton; never draw it on a newer frame
        if self._dashboard is not None:
            self._dashboard.preview.set_debug(payload)

    def append_log(self, level: str, time_text: str, message: str) -> None:
        if self._terminal is not None:
            self._terminal.append_log(level, time_text, message)

    def append_message(self, message: str) -> None:
        if self._terminal is not None:
            self._terminal.append_event(message)

    def apply_config(self, config: AppConfig) -> None:
        index = self._mode_combo.findData(config.settings.input_mode)
        if index >= 0:
            self._mode_combo.setCurrentIndex(index)
        self.config = config
        self._preview_on = bool(config.settings.show_preview)
        if self._dashboard is not None:
            self._dashboard.set_model_mode(config)
            self._dashboard.preview.set_bystander_enabled(config.settings.show_bystander)
            self._dashboard.preview_check.setChecked(self._preview_on)
            self._dashboard.preview.set_compact(config.settings.compact_debug)
            self._dashboard.preview.set_practice(config.settings.practice_mode)
        self._apply_preview_state()

    def focus_terminal(self) -> None:
        if self._terminal is not None:
            self._terminal.focus_input()

    # -------------------------------------------------------------------- actions
    def _toggle_pause(self) -> None:
        self._on_pause_toggle()
        if self.engine is not None:
            paused = bool(self.engine.paused)
            self._pause_button.setText("恢复识别" if paused else "暂停识别")
            if self._dashboard is not None:
                self._dashboard.pause_button.setText(
                    "恢复识别" if paused else "暂停识别"
                )

    def _save(self) -> None:
        if self._settings is None:
            return
        try:
            config = self._settings.collect()
        except ValueError as exc:
            QMessageBox.warning(self, "配置有误", str(exc))
            return
        try:
            save_config(config)
        except OSError as exc:
            QMessageBox.critical(self, "保存失败", f"无法写入配置文件：{exc}")
            return
        self.config = config
        self._on_save(config)
        self._save_hint.setText("已保存并立即生效")
        QTimer.singleShot(3000, lambda: self._save_hint.setText("修改后点击「保存并应用」立即生效"))

    def _reset_defaults(self) -> None:
        answer = QMessageBox.question(
            self,
            "恢复默认",
            "确定要恢复出厂默认配置吗？当前自定义绑定会被覆盖。",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            config = reset_config()
        except OSError as exc:
            QMessageBox.critical(self, "恢复失败", f"无法写入配置文件：{exc}")
            return
        self._install_pages(config)
        self.config = config
        self._on_save(config)
        self._save_hint.setText("已恢复默认设置")

    def _open_dir(self, path: Path) -> None:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "无法打开目录", f"{path}\n{exc}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _open_config_dir(self) -> None:
        self._open_dir(app_data_dir())

    def _open_screenshots(self) -> None:
        directory = self.config.settings.screenshot_dir.strip()
        self._open_dir(Path(directory).expanduser() if directory else default_screenshot_dir())

    def _open_training_dir(self) -> None:
        self._open_dir(app_data_dir() / "training")

    # ----------------------------------------------------------------- lifecycle
    def _set_preview_on(self, enabled: bool) -> None:
        self._preview_on = bool(enabled)
        self._apply_preview_state()

    def _apply_preview_state(self) -> None:
        if self._dashboard is not None:
            self._dashboard.preview.set_active(self._preview_on)
        if self.engine is not None:
            self.engine.set_window_visible(self.isVisible())
            self.engine.set_preview_enabled(self._preview_on and self.isVisible())

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._apply_preview_state()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self._apply_preview_state()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._force_close:
            super().closeEvent(event)
            return
        event.ignore()
        self.hide()
        if self._on_minimized is not None:
            self._on_minimized()

    def shutdown(self) -> None:
        self._force_close = True
        if self._settings is not None:
            self._settings.shutdown()
        self.close()
