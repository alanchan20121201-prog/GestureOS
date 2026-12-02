from __future__ import annotations

import argparse
import sys
import time

from loguru import logger
from PySide6.QtCore import QObject, QTimer, Qt, Signal
from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

from gestureos.app.engine import GestureEngine
from gestureos.app.single_instance import SingleInstance
from gestureos.config_store.models import AppConfig
from gestureos.config_store.store import load_config, project_root, save_config
from gestureos.types import Status
from gestureos.ui.main_window import MainWindow
from gestureos.ui.orb import OrbWindow
from gestureos.ui.theme import app_icon, apply_theme
from gestureos.ui.tray import TrayController


class Bridge(QObject):
    status = Signal(object)
    message = Signal(str)
    sample = Signal(str, object)
    collection_done = Signal(str, int)
    frame = Signal(object)
    debug = Signal(object)
    log = Signal(str, str, str)


class GestureOSApp(QObject):
    def __init__(self, app: QApplication, config: AppConfig) -> None:
        super().__init__()
        self._app = app
        self.config = config
        self._quitting = False

        self.bridge = Bridge()
        self.engine = GestureEngine(
            config,
            self.bridge.status.emit,
            self.bridge.message.emit,
            self.bridge.sample.emit,
            self.bridge.collection_done.emit,
            self.bridge.frame.emit,
            self.bridge.debug.emit,
        )
        self.window = MainWindow(
            config,
            self.engine,
            self._on_config_saved,
            self.toggle_pause,
            sample_signal=self.bridge.sample,
            done_signal=self.bridge.collection_done,
            on_minimized=self._on_window_minimized,
        )
        self.orb = OrbWindow(self.toggle_pause, self.open_window, self.quit)
        self.tray = TrayController(
            self.toggle_pause,
            self.open_window,
            self.toggle_orb,
            self.quit,
            self.open_terminal,
        )

        self.window.mode_changed.connect(self._on_input_mode)
        self.bridge.status.connect(self.window.apply_status)
        self.bridge.status.connect(self.orb.apply_status)
        self.bridge.status.connect(self.tray.update_status)
        self.bridge.frame.connect(self.window.set_frame, Qt.ConnectionType.QueuedConnection)
        self.bridge.debug.connect(self.window.set_debug, Qt.ConnectionType.QueuedConnection)
        self.bridge.log.connect(self.window.append_log, Qt.ConnectionType.QueuedConnection)
        self.bridge.message.connect(self.window.append_message)
        self.bridge.message.connect(self._on_message)
        self._log_sink_id = logger.add(self._log_sink, level="INFO", format="{message}")
        self._app.aboutToQuit.connect(self._cleanup)
        from gestureos.app.single_instance import SingleInstance

        self._activation_timer = QTimer(self)
        self._activation_timer.timeout.connect(self._poll_activation)
        self._activation_timer.start(1000)
        self._cursor_timer = QTimer(self)
        self._cursor_timer.timeout.connect(self.engine.pump_cursor)
        self._cursor_timer.start(16)
        # Open the camera early: MSMF VideoCapture may take 1-3s, overlapping
        # with any remaining startup work instead of blocking readiness.
        self.engine.start()

    def _poll_activation(self) -> None:
        path = SingleInstance().path
        if path.is_file() and SingleInstance.take_request(path):
            self.open_window()

    def start(self) -> None:
        self.tray.show()
        if self.config.settings.show_orb:
            self.orb.show()
        if self.config.settings.show_window_on_start:
            self.open_window()
        else:
            self.tray.show_message(
                "GestureOS",
                "已启动并驻留托盘。双击悬浮球或托盘图标打开主窗口。",
            )

    def toggle_pause(self) -> None:
        if self.engine.paused:
            self.engine.resume()
        else:
            self.engine.pause()

    def toggle_orb(self) -> None:
        visible = self.orb.isVisible()
        self.orb.setVisible(not visible)
        self.tray.set_orb_visible(not visible)

    def open_window(self, _checked: bool = False) -> None:
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()

    def open_terminal(self, _checked: bool = False) -> None:
        self.window.show()
        self.window.show_page("终端")
        self.window.raise_()
        self.window.activateWindow()
        self.window.focus_terminal()

    def _log_sink(self, message) -> None:
        record = message.record
        try:
            self.bridge.log.emit(
                record["level"].name,
                f"{record['time']:%H:%M:%S}",
                record["message"],
            )
        except Exception:
            pass

    def _on_window_minimized(self) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show_message(
                "GestureOS", "主窗口已隐藏。双击悬浮球或托盘图标可重新打开。"
            )

    def _on_input_mode(self, mode: str) -> None:
        labels = {"hand": "手部", "face": "面部", "eye": "眼部"}
        self.config.settings.input_mode = mode
        save_config(self.config)
        self.engine.reload(self.config)
        self.window.apply_config(self.config)
        self.orb.setVisible(self.config.settings.show_orb)
        self.tray.show_message("GestureOS", f"已切换到{labels.get(mode, mode)}识别模式")

    def _on_config_saved(self, config: AppConfig) -> None:
        self.config = config
        self.engine.reload(config)
        self.window.apply_config(config)
        self.orb.setVisible(config.settings.show_orb)
        self.tray.show_message("GestureOS", "设置已保存并立即生效。")

    def _on_message(self, message: str) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show_message("GestureOS", message)
        logger.info(message)

    def quit(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        self.engine.stop()
        self.window.shutdown()
        self.orb.close()
        self.tray.hide()
        self._app.quit()

    def _cleanup(self) -> None:
        if not self._quitting:
            self._quitting = True
            self.engine.stop()
            self.tray.hide()
        try:
            logger.remove(self._log_sink_id)
        except ValueError:
            pass


def _configure_logging(debug: bool) -> None:
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if debug else "INFO")


def _run_headless(config: AppConfig) -> int:
    def on_status(status: Status) -> None:
        gesture = status.gesture or "-"
        print(
            f"[{status.state.value:<9}] gesture={gesture:<8} conf={status.confidence:.2f} "
            f"fps={status.fps:4.1f} hands={status.hands} inf={status.latency_ms:5.1f}ms "
            f"action={status.action or '-'}"
        )

    engine = GestureEngine(config, on_status, lambda msg: print(f"[msg] {msg}"))
    engine.start()
    logger.info("Headless mode. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        logger.info("Stopping…")
    finally:
        engine.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gestureos", description="GestureOS — 通用手势控制")
    parser.add_argument("--camera", type=int, default=None, help="覆盖摄像头编号")
    parser.add_argument("--headless", action="store_true", help="不启动 UI，仅运行识别管线")
    parser.add_argument("--debug", action="store_true", help="输出调试日志")
    args = parser.parse_args(argv)
    _configure_logging(args.debug)

    instance = SingleInstance()
    if not instance.try_acquire():
        message = "GestureOS 已在运行。请先关闭另一个实例，避免两个进程抢摄像头。"
        logger.warning(message)
        instance.request_activation()
        if not args.headless:
            app = QApplication(sys.argv)
            apply_theme(app)
            QMessageBox.information(None, "GestureOS", message)
        return 1

    try:
        try:
            config = load_config()
        except Exception:
            logger.exception("Failed to load configuration, using built-in defaults")
            config = AppConfig()
        if args.camera is not None:
            config.settings.camera_index = args.camera

        model = project_root() / "models" / "hand_landmarker.task"
        if not model.exists():
            message = (
                f"缺少手部模型：{model}\n"
                "请运行：python scripts/download_model.py"
            )
            logger.error(message)
            if not args.headless:
                app = QApplication(sys.argv)
                QMessageBox.critical(None, "GestureOS", message)
            return 1

        if args.headless:
            return _run_headless(config)

        app = QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)
        app.setWindowIcon(app_icon())
        apply_theme(app)
        application = GestureOSApp(app, config)
        application.start()
        return app.exec()
    finally:
        instance.release()
