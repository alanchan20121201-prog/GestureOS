from __future__ import annotations

import html

from loguru import logger
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gestureos.config_store.store import user_config_path
from gestureos.recognition.registry import gesture_name
from gestureos.types import AppState, Status

_LEVEL_COLORS = {
    "DEBUG": "#7F77DD",
    "INFO": "#1D9E75",
    "SUCCESS": "#1D9E75",
    "WARNING": "#BA7517",
    "ERROR": "#E24B4A",
    "CRITICAL": "#E24B4A",
}

_HELP = [
    ("help", "显示命令列表"),
    ("status", "显示当前识别状态"),
    ("pause / resume", "暂停或恢复识别"),
    ("gestures", "列出已启用的手势"),
    ("bindings", "列出全部动作绑定"),
    ("model", "显示当前使用的识别模型"),
    ("report", "诊断样本的特征区间（阈值标定）"),
    ("config", "显示配置文件路径"),
    ("clear", "清空终端输出"),
]


class TerminalPage(QWidget):
    """Log stream plus a small command console."""

    def __init__(self, engine, config_provider, parent=None) -> None:
        super().__init__(parent)
        self.engine = engine
        self._config_provider = config_provider
        self._status: Status | None = None
        self._history: list[str] = []
        self._history_index = 0
        self._build()
        self._input.installEventFilter(self)
        self._write_help()
        self.append_event("终端已就绪。输入 help 查看可用命令。")

    # -------------------------------------------------------------------- build
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("终端")
        title.setStyleSheet("font-size: 15px; font-weight: 600;")
        subtitle = QLabel("实时日志与命令控制。与主界面同步，不影响识别。")
        subtitle.setObjectName("Hint")
        header.addWidget(title)
        header.addWidget(subtitle)
        header.addStretch(1)

        self._autoscroll = QCheckBox("自动滚动")
        self._autoscroll.setChecked(True)
        clear_button = QPushButton("清空")
        clear_button.clicked.connect(lambda: self._output.clear())
        copy_button = QPushButton("复制全部")
        copy_button.clicked.connect(self._copy_all)
        header.addWidget(self._autoscroll)
        header.addWidget(clear_button)
        header.addWidget(copy_button)
        layout.addLayout(header)

        self._output = QPlainTextEdit()
        self._output.setReadOnly(True)
        self._output.setMaximumBlockCount(3000)
        self._output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        font = QFont("Cascadia Mono")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(10)
        self._output.setFont(font)
        self._output.setStyleSheet(
            "QPlainTextEdit { background: #101010; border: 1px solid #2A2A27;"
            " border-radius: 12px; padding: 12px; color: #DCDBD5; }"
        )
        layout.addWidget(self._output, 1)

        input_row = QHBoxLayout()
        prompt = QLabel("❯")
        prompt.setStyleSheet("color: #1D9E75; font-size: 16px; font-weight: 700;")
        self._input = QLineEdit()
        self._input.setPlaceholderText("输入命令，例如 status / pause / help，按 Enter 执行")
        self._input.setStyleSheet(
            "QLineEdit { background: #101010; border: 1px solid #2A2A27;"
            " border-radius: 10px; padding: 8px 12px; font-family: 'Cascadia Mono', Consolas; }"
        )
        self._input.returnPressed.connect(self._execute)
        run_button = QPushButton("执行")
        run_button.setObjectName("Primary")
        run_button.clicked.connect(self._execute)
        input_row.addWidget(prompt)
        input_row.addWidget(self._input, 1)
        input_row.addWidget(run_button)
        layout.addLayout(input_row)

    # ------------------------------------------------------------------- output
    def append_log(self, level: str, time_text: str, message: str) -> None:
        color = _LEVEL_COLORS.get(level.upper(), "#CFCEC8")
        level_text = html.escape(level.upper().ljust(7)).replace(" ", "&nbsp;")
        self._append_html(
            f'<span style="color:#5F5E58">{html.escape(time_text)}</span>&nbsp;'
            f'<span style="color:{color}; font-weight:600">{level_text}</span>&nbsp;'
            f'<span style="color:#DCDBD5">{html.escape(message)}</span>'
        )

    def append_event(self, message: str) -> None:
        self._append_html(f'<span style="color:#8E8D86">· {html.escape(message)}</span>')

    def _echo(self, text: str) -> None:
        self._append_html(f'<span style="color:#1D9E75">❯ {html.escape(text)}</span>')

    def _result(self, text: str) -> None:
        for line in text.splitlines():
            self._append_html(f'<span style="color:#B8B7B0">  {html.escape(line)}</span>')

    def _result_raw(self, text: str) -> None:
        for line in text.splitlines():
            escaped = html.escape(line).replace(" ", "&nbsp;")
            self._append_html(f'<span style="color:#B8B7B0">{escaped}</span>')

    def _append_html(self, markup: str) -> None:
        self._output.appendHtml(markup)
        if self._autoscroll.isChecked():
            self._output.moveCursor(self._output.textCursor().MoveOperation.End)

    def _copy_all(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(self._output.toPlainText())

    def _write_help(self) -> None:
        self._result("可用命令：")
        for name, description in _HELP:
            self._result(f"{name:<16} {description}")

    # ----------------------------------------------------------------- commands
    def _execute(self) -> None:
        text = self._input.text().strip()
        if not text:
            return
        self._input.clear()
        self._history.append(text)
        self._history_index = len(self._history)
        self._echo(text)
        self.run_command(text)

    def run_command(self, text: str) -> None:
        try:
            self._run_command(text)
        except Exception as exc:  # a bad command must never break the terminal
            logger.exception("Terminal command failed: {}", text)
            self._result(f"命令执行失败：{exc}")

    def _run_command(self, text: str) -> None:
        command, _, argument = text.strip().partition(" ")
        command = command.lower()
        argument = argument.strip()

        if command in {"help", "?"}:
            self._write_help()
            return
        if command == "status":
            self._print_status()
            return
        if command == "pause":
            if self.engine is None:
                self._result("识别引擎未连接")
                return
            self.engine.pause()
            self._result("已暂停识别")
            return
        if command == "resume":
            if self.engine is None:
                self._result("识别引擎未连接")
                return
            self.engine.resume()
            self._result("已恢复识别")
            return
        if command == "gestures":
            config = self._config_provider()
            enabled = config.enabled_gestures
            self._result(f"已启用手势（{len(enabled)}）：")
            for gid in enabled:
                self._result(f"  {gesture_name(gid):<8} {gid}")
            return
        if command == "bindings":
            config = self._config_provider()
            self._result(f"动作绑定（{len(config.bindings)}）：")
            for binding in config.bindings:
                state = "启用" if binding.enabled else "停用"
                self._result(
                    f"  [{state}] {gesture_name(binding.gesture):<8} → {binding.action} {binding.params}"
                )
            return
        if command == "model":
            config = self._config_provider()
            if config.settings.model_mode == "custom":
                model = self.engine.custom_model if self.engine else None
                if model is None:
                    self._result("自定义模型未加载（回退内置几何模型）")
                else:
                    self._result(
                        f"自定义模型：{model.name}（{model.kind}）· "
                        f"验证准确率 {model.accuracy * 100:.1f}% · 样本 {model.samples}"
                    )
            else:
                self._result("内置几何模型（规则 + 时序状态机）")
            return
        if command == "config":
            self._result(f"配置文件：{user_config_path()}")
            return
        if command == "report":
            from gestureos.training.diagnostics import summarize

            for line in summarize():
                self._result_raw(line)
            return
        if command == "clear":
            self._output.clear()
            return
        self._result(f"未知命令：{command}。输入 help 查看可用命令。")

    def _print_status(self) -> None:
        status = self._status
        if status is None:
            self._result("尚未收到识别状态")
            return
        labels = {
            AppState.BOOT: "启动中",
            AppState.IDLE: "待机",
            AppState.ACTIVE: "跟踪中",
            AppState.EPISODE: "判定中",
            AppState.COOLDOWN: "冷却中",
            AppState.SUSPENDED: "已暂停",
            AppState.CALIBRATING: "校准中",
            AppState.FAULT: "异常",
        }
        self._result(f"状态：{labels.get(status.state, status.state.value)}")
        self._result(f"手势：{status.gesture or '—'}  置信度：{status.confidence:.0%}")
        self._result(f"帧率：{status.fps:.0f} FPS  可见手数：{status.hands}")
        self._result(f"多人模式：{'开' if status.multi_person else '关'}  主控锁定：{'是' if status.owner_locked else '否'}")
        if status.message:
            self._result(f"消息：{status.message}")

    def update_status(self, status: Status) -> None:
        self._status = status

    # -------------------------------------------------------------------- input
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self._input and event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Up and self._history:
                self._history_index = max(0, self._history_index - 1)
                self._input.setText(self._history[self._history_index])
                return True
            if event.key() == Qt.Key.Key_Down and self._history:
                self._history_index = min(len(self._history), self._history_index + 1)
                text = self._history[self._history_index] if self._history_index < len(self._history) else ""
                self._input.setText(text)
                return True
        return super().eventFilter(obj, event)

    def focus_input(self) -> None:
        self._input.setFocus()
