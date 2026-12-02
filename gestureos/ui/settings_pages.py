from __future__ import annotations

import json

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QInputDialog,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gestureos.config_store.models import AppConfig, Binding
from gestureos.config_store.store import app_data_dir
from gestureos.execution.base import ACTION_HINTS, ACTION_TYPES
from gestureos.recognition.registry import GESTURES, gesture_name
from gestureos.ui.model_tab import ModelTab


class SettingsPages(QWidget):
    """All configuration pages, shared by the main window.

    The widget itself is only a container: ``pages()`` returns the individual
    page widgets so the host can place them in its own navigation.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        engine=None,
        sample_signal=None,
        done_signal=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.config = config.model_copy(deep=True)
        self._pages: list[tuple[str, QWidget]] = []
        self._build(engine, sample_signal, done_signal)

    def pages(self) -> list[tuple[str, QWidget]]:
        return list(self._pages)

    def _form(self) -> QFormLayout:
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(12)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        return form

    def _card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setObjectName("Card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        label = QLabel(title)
        label.setObjectName("SectionTitle")
        layout.addWidget(label)
        return frame, layout

    @staticmethod
    def _field(widget: QWidget, width: int = 380) -> QWidget:
        widget.setMaximumWidth(width)
        return widget

    def _build(self, engine, sample_signal, done_signal) -> None:
        self._pages = [
            ("手势库", self._build_gestures_page()),
            ("绑定", self._build_bindings_page()),
            ("防误触", self._build_guard_page()),
            ("摄像头", self._build_camera_page()),
            ("性能", self._build_performance_page()),
        ]
        self._model_tab = ModelTab(
            self.config.settings,
            engine=engine,
            sample_signal=sample_signal,
            done_signal=done_signal,
        )
        self._pages.append(("自定义模型", self._model_tab))

    # ---------------------------------------------------------------- gestures
    def _build_gestures_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        inner_layout.setContentsMargins(0, 0, 0, 0)
        inner_layout.setSpacing(14)

        tip = QLabel("勾选启用的手势。关闭不用的手势可以减少误触，也能降低少量计算开销。")
        tip.setWordWrap(True)
        tip.setObjectName("Hint")
        inner_layout.addWidget(tip)

        row = QHBoxLayout()
        all_button = QPushButton("全选")
        none_button = QPushButton("全不选")
        row.addWidget(all_button)
        row.addWidget(none_button)
        row.addStretch(1)
        inner_layout.addLayout(row)

        self._gesture_checks: dict[str, QCheckBox] = {}
        mode = self.config.settings.input_mode
        if mode == "face":
            groups = (("面部手势", "微笑 / 张嘴 / 扬眉", "face"),)
        elif mode == "eye":
            groups = (("眼部手势", "眨眼 / 单眼 / 视线方向", "eye"),)
        else:
            groups = (
                ("控制手势", "唤醒与主控", "control"),
                ("动态手势", "快速动作，触发一次", "dynamic"),
                ("静态手势", "保持姿势完成动作", "static"),
                ("数字手势", "可选，默认让位给食指/剪刀手", "number"),
            )
        for title, subtitle, family in groups:
            items = [(gid, item) for gid, item in GESTURES.items() if item.family == family]
            if family == "number" and not self.config.settings.prefer_number_gestures:
                continue
            if not items:
                continue
            card, card_layout = self._card(title)
            hint = QLabel(subtitle)
            hint.setObjectName("Hint")
            card_layout.addWidget(hint)
            grid = QGridLayout()
            grid.setHorizontalSpacing(28)
            grid.setVerticalSpacing(10)
            for index, (gid, definition) in enumerate(items):
                checkbox = QCheckBox(definition.name)
                checkbox.setToolTip(f"{gid} · {definition.family}")
                checkbox.setChecked(gid in self.config.enabled_gestures)
                self._gesture_checks[gid] = checkbox
                grid.addWidget(checkbox, index // 2, index % 2)
            card_layout.addLayout(grid)
            inner_layout.addWidget(card)

        inner_layout.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)

        all_button.clicked.connect(lambda: self._set_all_gestures(True))
        none_button.clicked.connect(lambda: self._set_all_gestures(False))
        return page

    def _set_all_gestures(self, checked: bool) -> None:
        for checkbox in self._gesture_checks.values():
            checkbox.setChecked(checked)

    # ---------------------------------------------------------------- bindings
    def _build_bindings_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        inner.setMinimumWidth(760)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(0, 0, 0, 0)
        tip = QLabel(
            "每一行是一条「手势 → 动作」绑定。参数使用 JSON，例如快捷键 "
            '{"keys": ["ctrl", "shift", "s"]}，滚动 {"dy": 3}。'
        )
        tip.setWordWrap(True)
        tip.setObjectName("Hint")
        layout.addWidget(tip)

        self._table = QTableWidget(0, 7)
        self._table.setHorizontalHeaderLabels(
            ["启用", "手势", "动作", "参数 (JSON)", "冷却 ms", "优先级", "需确认"]
        )
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        for column, width in ((0, 48), (1, 104), (2, 124), (4, 84), (5, 72), (6, 72)):
            self._table.setColumnWidth(column, width)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setFixedHeight(38)
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(38)
        self._table.setShowGrid(False)
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setMinimumHeight(420)
        layout.addWidget(self._table, 1)

        hints = QLabel(
            "同一手势有多条绑定时取最高优先级；取消勾选可临时关闭某条绑定。"
            "切换动作时，参数列会自动填入默认值。"
        )
        hints.setObjectName("Hint")
        hints.setWordWrap(True)
        layout.addWidget(hints)

        for binding in self.config.bindings:
            self._append_binding_row(binding)

        controls = QHBoxLayout()
        self._add_gesture = QComboBox()
        for gid, definition in GESTURES.items():
            self._add_gesture.addItem(f"{definition.name} ({gid})", gid)
        add_button = QPushButton("添加绑定")
        add_button.clicked.connect(self._add_binding)
        remove_button = QPushButton("删除选中")
        remove_button.clicked.connect(self._remove_binding)
        controls.addWidget(self._add_gesture)
        controls.addWidget(add_button)
        controls.addWidget(remove_button)
        controls.addStretch(1)
        layout.addLayout(controls)

        scene_row = QHBoxLayout()
        self._scene_combo = QComboBox()
        self._refresh_scenes()
        save_scene = QPushButton("保存为场景…")
        save_scene.clicked.connect(self._save_scene)
        load_scene = QPushButton("加载场景")
        load_scene.clicked.connect(self._load_scene)
        scene_row.addWidget(QLabel("场景模式"))
        scene_row.addWidget(self._scene_combo, 1)
        scene_row.addWidget(save_scene)
        scene_row.addWidget(load_scene)
        layout.addLayout(scene_row)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        return page

    def _append_binding_row(self, binding: Binding) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)

        check = QCheckBox()
        check.setChecked(binding.enabled)
        check_wrap = QWidget()
        check_layout = QHBoxLayout(check_wrap)
        check_layout.setContentsMargins(0, 0, 0, 0)
        check_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        check_layout.addWidget(check)
        self._table.setCellWidget(row, 0, check_wrap)

        gesture_item = QTableWidgetItem(gesture_name(binding.gesture))
        gesture_item.setData(Qt.ItemDataRole.UserRole, binding.gesture)
        gesture_item.setFlags(gesture_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self._table.setItem(row, 1, gesture_item)

        action_combo = QComboBox()
        for action_id, label in ACTION_TYPES:
            action_combo.addItem(label, action_id)
        index = action_combo.findData(binding.action)
        action_combo.setCurrentIndex(index if index >= 0 else 0)
        self._table.setCellWidget(row, 2, action_combo)

        params_edit = QLineEdit(json.dumps(binding.params, ensure_ascii=False))
        params_edit.setFont(QFont("Cascadia Mono", 9))
        params_edit.setToolTip(ACTION_HINTS.get(binding.action, "{}"))
        self._table.setCellWidget(row, 3, params_edit)
        action_combo.currentIndexChanged.connect(
            lambda _index, combo=action_combo, edit=params_edit: self._on_action_changed(
                combo, edit
            )
        )

        cooldown_spin = QSpinBox()
        cooldown_spin.setRange(0, 5000)
        cooldown_spin.setSpecialValueText("默认")
        cooldown_spin.setValue(binding.cooldown_ms or 0)
        self._table.setCellWidget(row, 4, cooldown_spin)

        priority_spin = QSpinBox()
        priority_spin.setRange(0, 10)
        priority_spin.setValue(binding.priority)
        priority_spin.setToolTip("数值越大优先级越高；同一手势有多条绑定时取最高优先级")
        self._table.setCellWidget(row, 5, priority_spin)

        confirm_check = QCheckBox()
        confirm_check.setChecked(binding.require_confirm)
        confirm_check.setToolTip("高风险动作：触发后需要二次确认（Phase 2 提供确认 UI）")
        confirm_wrap = QWidget()
        confirm_layout = QHBoxLayout(confirm_wrap)
        confirm_layout.setContentsMargins(0, 0, 0, 0)
        confirm_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        confirm_layout.addWidget(confirm_check)
        self._table.setCellWidget(row, 6, confirm_wrap)

    def _add_binding(self) -> None:
        gid = self._add_gesture.currentData()
        self._append_binding_row(
            Binding(gesture=gid, action="hotkey", params={"keys": ["space"]}, priority=5)
        )

    def _on_action_changed(self, combo: QComboBox, edit: QLineEdit) -> None:
        """Keep the params column useful when switching action types."""
        action = combo.currentData()
        edit.setToolTip(ACTION_HINTS.get(action, "{}"))
        if edit.text().strip() not in {"", "{}"}:
            return
        defaults = {
            "screenshot": {"format": "png"},
            "scroll": {"dy": 3, "dx": 0},
            "click": {"button": "left", "clicks": 1},
            "hotkey": {"keys": ["enter"]},
        }
        default = defaults.get(action)
        if default is not None:
            edit.setText(json.dumps(default, ensure_ascii=False))

    def _scene_dir(self) -> Path:
        directory = app_data_dir() / "scenes"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _refresh_scenes(self) -> None:
        current = self._scene_combo.currentText() if hasattr(self, "_scene_combo") else ""
        self._scene_combo.clear()
        for item in sorted(self._scene_dir().glob("*.json")):
            self._scene_combo.addItem(item.stem, str(item))
        index = self._scene_combo.findText(current)
        if index >= 0:
            self._scene_combo.setCurrentIndex(index)

    def _save_scene(self) -> None:
        name, ok = QInputDialog.getText(self, "保存场景", "场景名称：")
        if not ok or not name.strip():
            return
        target = self._scene_dir() / f"{name.strip()}.json"
        try:
            bindings = self.collect().bindings
            target.write_text(
                json.dumps([b.model_dump() for b in bindings], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "保存失败", str(exc))
            return
        self._refresh_scenes()

    def _load_scene(self) -> None:
        path = self._scene_combo.currentData()
        if not path:
            QMessageBox.information(self, "加载场景", "请先保存一个场景")
            return
        try:
            items = json.loads(Path(path).read_text(encoding="utf-8"))
            bindings = [Binding.model_validate(item) for item in items]
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "加载失败", str(exc))
            return
        self._table.setRowCount(0)
        for binding in bindings:
            self._append_binding_row(binding)
        self._refresh_scenes()

    def _remove_binding(self) -> None:
        row = self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)

    # ------------------------------------------------------------------- guard
    def _build_guard_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        settings = self.config.settings

        form = self._form()
        self._sensitivity = QComboBox()
        for value, label in (("low", "低（更灵敏）"), ("medium", "中"), ("high", "高（更严格）")):
            self._sensitivity.addItem(label, value)
        self._sensitivity.setCurrentIndex(max(0, self._sensitivity.findData(settings.sensitivity)))
        form.addRow("灵敏度", self._field(self._sensitivity, 240))

        self._confidence = QSlider(Qt.Orientation.Horizontal)
        self._confidence.setRange(60, 95)
        self._confidence.setValue(int(round(settings.min_confidence * 100)))
        self._confidence.setMaximumWidth(300)
        self._confidence_label = QLabel(f"{self._confidence.value()}%")
        self._confidence_label.setMinimumWidth(40)
        self._confidence.valueChanged.connect(
            lambda v: self._confidence_label.setText(f"{v}%")
        )
        confidence_row = QWidget()
        confidence_row.setMaximumWidth(380)
        row_layout = QHBoxLayout(confidence_row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(12)
        row_layout.addWidget(self._confidence)
        row_layout.addWidget(self._confidence_label)
        row_layout.addStretch(1)
        form.addRow("置信度门槛", confidence_row)

        self._dwell = QSpinBox()
        self._dwell.setRange(0, 600)
        self._dwell.setSuffix(" ms")
        self._dwell.setValue(settings.dwell_ms)
        form.addRow("驻留时间", self._field(self._dwell, 160))

        self._cooldown = QSpinBox()
        self._cooldown.setRange(0, 2000)
        self._cooldown.setSuffix(" ms")
        self._cooldown.setValue(settings.global_cooldown_ms)
        form.addRow("全局冷却", self._field(self._cooldown, 160))

        self._dominant = QComboBox()
        for value, label in (("auto", "自动"), ("right", "右手"), ("left", "左手")):
            self._dominant.addItem(label, value)
        self._dominant.setCurrentIndex(max(0, self._dominant.findData(settings.dominant_hand)))
        form.addRow("惯用手", self._field(self._dominant, 240))

        detect_card, detect_layout = self._card("检测参数")
        detect_layout.addLayout(form)
        layout.addWidget(detect_card)

        behaviour_card, behaviour_layout = self._card("手势行为")
        self._palm_wake_only = QCheckBox("张开手掌只用于唤醒，不触发动作")
        self._palm_wake_only.setChecked(settings.palm_wake_only)
        self._palm_wake_only.setToolTip("避免每次唤醒时顺带触发「张开手掌」绑定的动作")
        behaviour_layout.addWidget(self._palm_wake_only)

        self._prefer_numbers = QCheckBox("数字手势优先（食指=1，食指+中指=2）")
        self._prefer_numbers.setChecked(settings.prefer_number_gestures)
        self._prefer_numbers.setToolTip(
            "默认关闭：食指是「食指向上/向下」，两指是「剪刀手」。"
            "开启后同一姿态改判为数字 1/2，两者只能二选一"
        )
        behaviour_layout.addWidget(self._prefer_numbers)

        self._pinch_drag = QCheckBox("捏合拖动（按住捏合移动鼠标，快速松开点击）")
        self._pinch_drag.setChecked(settings.pinch_drag)
        self._pinch_drag.setToolTip(
            "开启后捏合不再触发点击动作，而是按住左键拖动；快速松开或松后再捏合为单击"
        )
        behaviour_layout.addWidget(self._pinch_drag)
        layout.addWidget(behaviour_card)

        note = QLabel(
            "阈值越高越不容易误触，但手势需要做得更标准。"
            "拍合需要快速闭合，慢速握拳不会触发截图。\n"
            "开启「数字手势优先」后，食指/两指将不再输出滚动或剪刀手。"
            "使用自定义模型时，置信度由「自定义模型」页的模型下限决定，此滑块不生效。"
        )
        note.setWordWrap(True)
        note.setObjectName("Hint")
        layout.addWidget(note)
        layout.addStretch(1)
        return page

    # ------------------------------------------------------------------ camera
    def _build_camera_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        settings = self.config.settings

        device_form = self._form()
        self._camera_index = QSpinBox()
        self._camera_index.setRange(0, 8)
        self._camera_index.setValue(settings.camera_index)
        device_form.addRow("摄像头编号", self._field(self._camera_index, 160))

        self._backend = QComboBox()
        for value, label in (
            ("auto", "自动（推荐，优先 Media Foundation）"),
            ("msmf", "Media Foundation（Windows）"),
            ("dshow", "DirectShow（兼容模式）"),
        ):
            self._backend.addItem(label, value)
        self._backend.setCurrentIndex(max(0, self._backend.findData(settings.camera_backend)))
        self._backend.setToolTip("若画面卡顿或只有约 10 FPS，请保持自动或手动选择 Media Foundation")
        device_form.addRow("采集后端", self._field(self._backend, 380))

        self._show_preview = QCheckBox("显示摄像头预览（关闭后仍识别手势）")
        self._show_preview.setChecked(settings.show_preview)
        self._show_preview.setToolTip("关闭预览可降低 CPU/GPU 占用，并避免画面出现在屏幕上")
        device_form.addRow(self._show_preview)

        self._low_exposure = QCheckBox("低延迟曝光（缩短曝光减少运动模糊，画面会稍暗）")
        self._low_exposure.setChecked(settings.low_latency_exposure)
        device_form.addRow(self._low_exposure)

        self._resolution = QComboBox()
        for label, value in (
            ("640 × 480", "640x480"),
            ("1280 × 720", "1280x720"),
            ("320 × 240", "320x240"),
        ):
            self._resolution.addItem(label, value)
        index = self._resolution.findData(f"{settings.camera_width}x{settings.camera_height}")
        self._resolution.setCurrentIndex(index if index >= 0 else 0)
        device_form.addRow("分辨率", self._field(self._resolution, 200))

        self._camera_fps = QSpinBox()
        self._camera_fps.setRange(15, 120)
        self._camera_fps.setValue(settings.camera_fps)
        self._camera_fps.setSuffix(" fps")
        self._camera_fps.setToolTip("若摄像头支持，60fps 可把帧间隔从 33ms 降到 16ms；不支持会自动降回 30fps")
        device_form.addRow("目标帧率", self._field(self._camera_fps, 160))

        device_card, device_layout = self._card("设备")
        device_layout.addLayout(device_form)
        layout.addWidget(device_card)

        tracking_form = self._form()
        self._mirror = QCheckBox("镜像画面（推荐开启，符合照镜子的直觉）")
        self._mirror.setChecked(settings.mirror)
        tracking_form.addRow(self._mirror)

        self._max_hands = QSpinBox()
        self._max_hands.setRange(1, 4)
        self._max_hands.setValue(settings.max_hands)
        tracking_form.addRow("最多检测手数", self._field(self._max_hands, 160))

        self._multi = QCheckBox("多人模式（同时检测多只手，仅锁定一人）")
        self._multi.blockSignals(True)
        self._multi.setChecked(settings.multi_person)
        self._multi.blockSignals(False)
        self._multi.toggled.connect(self._on_multi_toggled)
        tracking_form.addRow(self._multi)

        self._auto_reacquire = QCheckBox("手离开画面后自动重新锁定（单人模式）")
        self._auto_reacquire.setChecked(settings.auto_reacquire)
        self._auto_reacquire.setToolTip(
            "短时间内把手放下再抬起，不需要重新张开手掌唤醒；多人模式下始终需要唤醒"
        )
        tracking_form.addRow(self._auto_reacquire)

        self._reacquire_ms = QSpinBox()
        self._reacquire_ms.setRange(2000, 30000)
        self._reacquire_ms.setSingleStep(1000)
        self._reacquire_ms.setSuffix(" ms")
        self._reacquire_ms.setValue(settings.reacquire_ms)
        self._reacquire_ms.setToolTip("离开画面后保持锁定的时长，超时后需要重新唤醒")
        tracking_form.addRow("重新锁定窗口", self._field(self._reacquire_ms, 200))

        tracking_card, tracking_layout = self._card("跟踪与主体")
        tracking_layout.addLayout(tracking_form)
        layout.addWidget(tracking_card)

        shot_form = self._form()
        path_widget = QWidget()
        path_widget.setMaximumWidth(540)
        path_row = QHBoxLayout(path_widget)
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(10)
        self._screenshot_dir = QLineEdit(settings.screenshot_dir)
        self._screenshot_dir.setPlaceholderText("留空 = 图片/GestureOS")
        browse = QPushButton("浏览…")
        browse.setFixedWidth(84)
        browse.clicked.connect(self._browse_dir)
        path_row.addWidget(self._screenshot_dir, 1)
        path_row.addWidget(browse)
        shot_form.addRow("截图目录", path_widget)

        self._format = QComboBox()
        self._format.addItem("PNG", "png")
        self._format.addItem("JPG", "jpg")
        self._format.setCurrentIndex(max(0, self._format.findData(settings.screenshot_format)))
        shot_form.addRow("截图格式", self._field(self._format, 160))

        shot_card, shot_layout = self._card("截图")
        shot_layout.addLayout(shot_form)
        layout.addWidget(shot_card)

        note = QLabel(
            "多人模式会同时检测多只手，CPU 与内存占用会高于单人模式。"
            "摄像头分辨率修改后需要重启生效。"
        )
        note.setWordWrap(True)
        note.setObjectName("Hint")
        layout.addWidget(note)
        layout.addStretch(1)
        return page

    def _browse_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "选择截图保存目录")
        if directory:
            self._screenshot_dir.setText(directory)

    def _on_multi_toggled(self, checked: bool) -> None:
        if checked:
            text = (
                "多人模式将同时检测多只手。\n\n"
                "与单人模式相比，预计：\n"
                "· CPU 占用 +3–5 个百分点\n"
                "· 内存 +40MB\n"
                "· 端到端延迟 +5–10ms\n\n"
                "非目标手不会被识别成手势，误触仍为 0。\n"
                "建议仅在多人同框场景下开启。"
            )
            box = QMessageBox(self)
            box.setWindowTitle("开启多人模式？")
            box.setText(text)
            yes = box.addButton("仍要开启", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is not yes:
                self._multi.blockSignals(True)
                self._multi.setChecked(False)
                self._multi.blockSignals(False)
                return
            self._max_hands.setMinimum(2)
            if self._max_hands.value() < 2:
                self._max_hands.setValue(2)
        else:
            self._max_hands.setMinimum(1)

    # ------------------------------------------------------------- performance
    def _build_performance_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        form = self._form()
        self._performance = QComboBox()
        for value, label in (
            ("full", "全功能"),
            ("balanced", "均衡（推荐）"),
            ("performance", "性能优先"),
            ("eco", "省电"),
        ):
            self._performance.addItem(label, value)
        self._performance.setCurrentIndex(
            max(0, self._performance.findData(self.config.settings.performance_mode))
        )
        form.addRow("性能档位", self._field(self._performance, 260))

        info = QLabel(
            "全功能：不限制推理 · 预览 20 FPS\n"
            "均衡：不限制推理 · 预览 18 FPS（默认，优先手势响应）\n"
            "性能优先：约 10 次推理/秒 · 预览 12 FPS\n"
            "省电：约 5 次推理/秒 · 预览 8 FPS\n\n"
            "降低推理频率会略增响应延迟（约 +40–150ms）。不会超过摄像头本身的帧率，"
            "实测数据见 README「性能实测」。"
        )
        info.setWordWrap(True)
        info.setObjectName("Hint")
        form.addRow("", info)

        mode_card, mode_layout = self._card("性能模式")
        mode_layout.addLayout(form)
        layout.addWidget(mode_card)

        display_card, display_layout = self._card("显示与提示")
        self._show_skeleton = QCheckBox("显示实时骨架（调试用，会增加少量绘制开销）")
        self._show_skeleton.setChecked(self.config.settings.show_skeleton)
        display_layout.addWidget(self._show_skeleton)
        self._show_bystander = QCheckBox("多人模式下显示其他人的灰色轮廓")
        self._show_bystander.setChecked(self.config.settings.show_bystander)
        display_layout.addWidget(self._show_bystander)
        self._show_window_on_start = QCheckBox("启动时打开主窗口（关闭后仅驻留托盘）")
        self._show_window_on_start.setChecked(self.config.settings.show_window_on_start)
        display_layout.addWidget(self._show_window_on_start)
        self._enable_sound = QCheckBox("动作触发时播放系统提示音")
        self._enable_sound.setChecked(self.config.settings.enable_sound)
        display_layout.addWidget(self._enable_sound)
        self._compact_debug = QCheckBox("调试面板紧凑模式（只显示两行核心特征）")
        self._compact_debug.setChecked(self.config.settings.compact_debug)
        display_layout.addWidget(self._compact_debug)
        self._practice_mode = QCheckBox("练习模式（调试面板显示各手势是否达标）")
        self._practice_mode.setChecked(self.config.settings.practice_mode)
        display_layout.addWidget(self._practice_mode)
        self._show_orb = QCheckBox("显示悬浮球")
        self._show_orb.setChecked(self.config.settings.show_orb)
        display_layout.addWidget(self._show_orb)
        layout.addWidget(display_card)

        layout.addStretch(1)
        return page

    # -------------------------------------------------------------------- save
    def collect(self) -> AppConfig:
        self._model_tab.validate()
        settings = self.config.settings.model_copy(deep=True)
        settings.sensitivity = self._sensitivity.currentData()
        settings.min_confidence = self._confidence.value() / 100.0
        settings.dwell_ms = self._dwell.value()
        settings.global_cooldown_ms = self._cooldown.value()
        settings.dominant_hand = self._dominant.currentData()
        settings.palm_wake_only = self._palm_wake_only.isChecked()
        settings.prefer_number_gestures = self._prefer_numbers.isChecked()
        settings.pinch_drag = self._pinch_drag.isChecked()

        settings.camera_index = self._camera_index.value()
        settings.camera_backend = self._backend.currentData()
        settings.camera_fps = self._camera_fps.value()
        settings.show_preview = self._show_preview.isChecked()
        settings.low_latency_exposure = self._low_exposure.isChecked()
        width_text, height_text = str(self._resolution.currentData()).split("x")
        settings.camera_width = int(width_text)
        settings.camera_height = int(height_text)
        settings.mirror = self._mirror.isChecked()
        settings.multi_person = self._multi.isChecked()
        settings.max_hands = self._max_hands.value()
        settings.auto_reacquire = self._auto_reacquire.isChecked()
        settings.reacquire_ms = self._reacquire_ms.value()
        settings.screenshot_dir = self._screenshot_dir.text().strip()
        settings.screenshot_format = self._format.currentData()
        settings.performance_mode = self._performance.currentData()
        settings.show_skeleton = self._show_skeleton.isChecked()
        settings.show_bystander = self._show_bystander.isChecked()
        settings.show_window_on_start = self._show_window_on_start.isChecked()
        settings.enable_sound = self._enable_sound.isChecked()
        settings.compact_debug = self._compact_debug.isChecked()
        settings.practice_mode = self._practice_mode.isChecked()
        settings.show_orb = self._show_orb.isChecked()
        self._model_tab.apply_to(settings)

        enabled = [gid for gid, checkbox in self._gesture_checks.items() if checkbox.isChecked()]
        # Gestures hidden by the current input mode must keep their previous
        # enabled state instead of being silently switched off on save.
        for gid in self.config.enabled_gestures:
            if gid not in self._gesture_checks and gid not in enabled:
                enabled.append(gid)

        bindings: list[Binding] = []
        for row in range(self._table.rowCount()):
            item = self._table.item(row, 1)
            if item is None:
                continue
            gesture = item.data(Qt.ItemDataRole.UserRole)
            action_combo = self._table.cellWidget(row, 2)
            params_edit = self._table.cellWidget(row, 3)
            cooldown_spin = self._table.cellWidget(row, 4)
            enabled_box = self._table.cellWidget(row, 0).findChild(QCheckBox)
            priority_spin = self._table.cellWidget(row, 5)
            confirm_box = self._table.cellWidget(row, 6).findChild(QCheckBox)
            if (
                action_combo is None
                or params_edit is None
                or cooldown_spin is None
                or enabled_box is None
                or priority_spin is None
                or confirm_box is None
            ):
                continue
            raw = params_edit.text().strip() or "{}"
            if len(raw) > 4096:
                raise ValueError(f"第 {row + 1} 行参数过长（上限 4KB）")
            try:
                params = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"第 {row + 1} 行参数不是合法 JSON：{exc}") from exc
            except RecursionError as exc:
                raise ValueError(f"第 {row + 1} 行参数嵌套过深") from exc
            if not isinstance(params, dict):
                raise ValueError(f"第 {row + 1} 行参数必须是 JSON 对象")
            bindings.append(
                Binding(
                    gesture=gesture,
                    action=action_combo.currentData(),
                    params=params,
                    enabled=enabled_box.isChecked(),
                    cooldown_ms=cooldown_spin.value() or None,
                    priority=int(priority_spin.value()),
                    require_confirm=confirm_box.isChecked(),
                )
            )

        if not enabled:
            raise ValueError("至少启用一个手势")
        if settings.multi_person and settings.max_hands < 2:
            raise ValueError("多人模式至少需要检测 2 只手")

        return AppConfig(
            version=self.config.version,
            settings=settings,
            enabled_gestures=enabled,
            bindings=bindings,
        )

    def shutdown(self) -> None:
        self._model_tab.shutdown()
