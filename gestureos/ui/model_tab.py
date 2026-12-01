from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from gestureos.config_store.models import Settings
from gestureos.config_store.store import app_data_dir
from gestureos.model_hub.downloader import download_model
from gestureos.recognition.custom_model import CustomModel
from gestureos.recognition.registry import DYNAMIC_GESTURES, GESTURES, gesture_name
from gestureos.training.dataset import DatasetError, SampleDataset
from gestureos.training.trainer import TrainResult, train_model

_STATIC_GESTURES = [gid for gid in GESTURES if gid not in DYNAMIC_GESTURES]
_DURATIONS = [(2, "2 秒"), (3, "3 秒（推荐）"), (5, "5 秒")]

# Short-lived workers that outlive the dialog (e.g. a slow download when the
# user closes the window). Keeping a reference prevents Qt from destroying a
# running QThread.
_ORPHANS: list[QThread] = []


def _release(worker: QThread) -> None:
    if worker in _ORPHANS:
        _ORPHANS.remove(worker)
    worker.deleteLater()


class _DownloadWorker(QThread):
    succeeded = Signal(object, str)
    failed = Signal(str)

    def __init__(self, url: str, dest_dir: Path) -> None:
        super().__init__()
        self.url = url
        self.dest_dir = dest_dir

    def run(self) -> None:
        try:
            model, path = download_model(self.url, self.dest_dir)
            self.succeeded.emit(model, str(path))
        except Exception as exc:
            self.failed.emit(str(exc))


class _TrainWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, samples: list[tuple[str, np.ndarray]], kind: str, name: str) -> None:
        super().__init__()
        self.samples = samples
        self.kind = kind
        self.name = name

    def run(self) -> None:
        try:
            result = train_model(self.samples, kind=self.kind, name=self.name)
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class ModelTab(QWidget):
    """Settings page: custom model selection, cloud download and training."""

    def __init__(
        self,
        settings: Settings,
        *,
        engine=None,
        sample_signal=None,
        done_signal=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._engine = engine
        self._sample_signal = sample_signal
        self._done_signal = done_signal
        self._dataset = SampleDataset()
        self._recording = False
        self._pending_samples = 0
        self._workers: list[QThread] = []
        self._progress: QProgressDialog | None = None
        self._shutdown_done = False

        self._build()
        self._connect_signals()
        self._refresh_counts()
        self._refresh_info(settings.model_path)

    # -------------------------------------------------------------------- build
    def _build(self) -> None:
        layout = QVBoxLayout(self)

        intro = QLabel(
            "默认使用内置几何模型，开箱即用。也可以换成自己训练或从云端下载的 .gmodel 文件。\n"
            "自定义模型只接管静态手势；拍合、挥手等动态手势仍由内置引擎识别。\n"
            "使用自定义模型时，判定采用下面的「模型置信度下限」，「防误触」里的全局置信度门槛不生效。"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        source_form = QFormLayout()
        source_form.setContentsMargins(0, 0, 0, 0)
        source_form.setHorizontalSpacing(24)
        source_form.setVerticalSpacing(12)
        source_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._builtin_radio = QRadioButton("内置几何模型（无需额外文件）")
        self._custom_radio = QRadioButton("自定义模型（.gmodel）")
        group = QButtonGroup(self)
        group.addButton(self._builtin_radio)
        group.addButton(self._custom_radio)
        mode_row = QHBoxLayout()
        mode_row.addWidget(self._builtin_radio)
        mode_row.addWidget(self._custom_radio)
        mode_row.addStretch(1)
        source_form.addRow("识别方式", mode_row)

        path_row = QHBoxLayout()
        self._path_edit = QLineEdit(self._settings.model_path)
        self._path_edit.setPlaceholderText("选择本地 .gmodel 文件")
        browse_button = QPushButton("浏览…")
        browse_button.clicked.connect(self._browse_model)
        path_row.addWidget(self._path_edit, 1)
        path_row.addWidget(browse_button)
        path_widget = QWidget()
        path_widget.setMaximumWidth(560)
        path_widget.setLayout(path_row)
        source_form.addRow("模型文件", path_widget)

        url_row = QHBoxLayout()
        self._url_edit = QLineEdit(self._settings.model_url)
        self._url_edit.setPlaceholderText("https://example.com/my_model.gmodel")
        self._download_button = QPushButton("下载并启用")
        self._download_button.clicked.connect(self._download)
        url_row.addWidget(self._url_edit, 1)
        url_row.addWidget(self._download_button)
        url_widget = QWidget()
        url_widget.setMaximumWidth(560)
        url_widget.setLayout(url_row)
        source_form.addRow("云端链接", url_widget)

        self._info_label = QLabel("尚未加载自定义模型")
        self._info_label.setWordWrap(True)
        source_form.addRow("当前模型", self._info_label)

        self._floor = QSpinBox()
        self._floor.setRange(30, 90)
        self._floor.setSuffix(" %")
        self._floor.setValue(int(round(self._settings.model_confidence_floor * 100)))
        self._floor.setToolTip("低于该分数的模型预测会被丢弃；只对自定义模型生效")
        self._floor.setMaximumWidth(160)
        source_form.addRow("模型置信度下限", self._floor)
        layout.addLayout(source_form)

        if self._settings.model_mode == "custom":
            self._custom_radio.setChecked(True)
        else:
            self._builtin_radio.setChecked(True)

        title = QLabel("录制样本并训练")
        title.setObjectName("SectionTitle")
        title.setStyleSheet("margin-top: 10px;")
        layout.addWidget(title)
        hint = QLabel(
            "保持「张开手掌」唤醒锁定，然后选择手势并录制 3 秒。每个手势建议采集 30 条以上，"
            "训练只需要几秒钟，全程在本机完成。"
        )
        hint.setWordWrap(True)
        hint.setObjectName("Hint")
        layout.addWidget(hint)

        train_form = QFormLayout()
        record_row = QHBoxLayout()
        self._gesture_combo = QComboBox()
        self._gesture_combo.setMaximumWidth(320)
        for gid in _STATIC_GESTURES:
            self._gesture_combo.addItem(f"{gesture_name(gid)} ({gid})", gid)
        self._duration_combo = QComboBox()
        self._duration_combo.setMaximumWidth(170)
        for seconds, label in _DURATIONS:
            self._duration_combo.addItem(label, seconds)
        self._duration_combo.setCurrentIndex(1)
        self._record_button = QPushButton("● 开始采集")
        self._record_button.clicked.connect(self._toggle_record)
        if self._engine is None:
            self._record_button.setEnabled(False)
        record_row.addWidget(self._gesture_combo, 2)
        record_row.addWidget(self._duration_combo, 1)
        record_row.addWidget(self._record_button)
        train_form.addRow("采集", record_row)

        self._counts_label = QLabel("-")
        self._counts_label.setWordWrap(True)
        self._counts_label.setWordWrap(True)
        train_form.addRow("样本统计", self._counts_label)

        action_row = QHBoxLayout()
        self._train_button = QPushButton("训练并保存模型")
        self._train_button.clicked.connect(self._train)
        self._clear_button = QPushButton("清除当前手势样本")
        self._clear_button.clicked.connect(self._clear_current)
        action_row.addWidget(self._train_button)
        action_row.addWidget(self._clear_button)
        action_row.addStretch(1)
        train_form.addRow("训练", action_row)
        layout.addLayout(train_form)

        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)
        layout.addStretch(1)

    def _connect_signals(self) -> None:
        if self._sample_signal is not None:
            self._sample_signal.connect(self._on_sample)
        if self._done_signal is not None:
            self._done_signal.connect(self._on_collection_done)

    # ------------------------------------------------------------------ helpers
    def _set_status(self, text: str) -> None:
        self._status_label.setText(text)

    def _refresh_counts(self) -> None:
        try:
            counts = self._dataset.counts()
        except Exception as exc:
            self._counts_label.setText(f"样本文件读取失败：{exc}")
            return
        if not counts:
            self._counts_label.setText("还没有样本")
            return
        parts = [f"{gesture_name(label)} {count}" for label, count in sorted(counts.items())]
        self._counts_label.setText(f"共 {sum(counts.values())} 条：" + " · ".join(parts))

    def _refresh_info(self, path: str) -> None:
        if not path:
            self._info_label.setText("尚未加载自定义模型")
            return
        model_path = Path(path).expanduser()
        if not model_path.is_file():
            self._info_label.setText(f"文件不存在：{model_path}")
            return
        try:
            model = CustomModel.load(model_path)
        except Exception as exc:
            self._info_label.setText(f"模型无效：{exc}")
            return
        kind = "MLP 神经网络" if model.kind == "mlp" else "KNN 近邻"
        self._info_label.setText(
            f"{model.name} · {kind} · 验证准确率 {model.accuracy * 100:.1f}% · "
            f"样本 {model.samples}\n{model_path}"
        )
        self._info_label.setToolTip(str(model_path))

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择模型文件", str(app_data_dir()), "GestureOS 模型 (*.gmodel *.json)"
        )
        if not path:
            return
        try:
            model = CustomModel.load(path)
        except Exception as exc:
            QMessageBox.warning(self, "模型无效", str(exc))
            return
        self._path_edit.setText(path)
        self._custom_radio.setChecked(True)
        self._info_label.setText(
            f"{model.name} · {'MLP' if model.kind == 'mlp' else 'KNN'} · "
            f"验证准确率 {model.accuracy * 100:.1f}% · 样本 {model.samples}"
        )

    def _download(self) -> None:
        url = self._url_edit.text().strip()
        if not url:
            QMessageBox.information(self, "云端模型", "请先粘贴模型文件的直链。")
            return
        dest = app_data_dir() / "models"
        worker = _DownloadWorker(url, dest)
        worker.succeeded.connect(self._on_download_ok)
        worker.failed.connect(self._on_download_failed)
        worker.finished.connect(lambda: self._finish_worker(worker))
        self._workers.append(worker)
        self._show_progress("正在下载模型…")
        worker.start()

    def _on_download_ok(self, model: CustomModel, path: str) -> None:
        self._close_progress()
        self._path_edit.setText(path)
        self._custom_radio.setChecked(True)
        self._refresh_info(path)
        self._set_status(f"已下载并选用「{model.name}」，点击「保存」后生效。")

    def _on_download_failed(self, message: str) -> None:
        self._close_progress()
        QMessageBox.warning(self, "下载失败", message)

    # ----------------------------------------------------------------- recording
    def _toggle_record(self) -> None:
        if self._recording:
            if self._engine is not None:
                self._engine.stop_collection()
            self._stop_recording_ui()
            return
        if self._engine is None:
            return
        label = self._gesture_combo.currentData()
        duration = int(self._duration_combo.currentData()) * 1000
        if not self._engine.start_collection(label, duration):
            self._set_status("识别引擎当前不可用（可能已暂停），无法采集样本。")
            return
        self._recording = True
        self._pending_samples = 0
        self._record_button.setText("■ 停止采集")
        self._set_status(f"正在采集「{gesture_name(label)}」，请保持手势…")

    def _stop_recording_ui(self) -> None:
        self._recording = False
        self._record_button.setText("● 开始采集")
        self._refresh_counts()

    def _on_sample(self, label: str, vector: object) -> None:
        try:
            array = np.asarray(vector, dtype=np.float64)
            self._dataset.add(label, array)
            self._pending_samples += 1
            if self._pending_samples % 10 == 0:
                self._refresh_counts()
        except Exception as exc:  # never let a bad frame or full disk break the UI
            self._set_status(f"样本写入失败：{exc}")
            if isinstance(exc, DatasetError) and self._engine is not None:
                self._engine.stop_collection()
                self._stop_recording_ui()

    def _on_collection_done(self, label: str, count: int) -> None:
        self._stop_recording_ui()
        self._set_status(f"「{gesture_name(label)}」采集完成，新增 {count} 条样本。")

    def _clear_current(self) -> None:
        label = self._gesture_combo.currentData()
        answer = QMessageBox.question(
            self, "清除样本", f"确定要删除「{gesture_name(label)}」的全部训练样本吗？"
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            removed = self._dataset.clear(label)
        except Exception as exc:
            QMessageBox.warning(self, "清除失败", str(exc))
            return
        self._refresh_counts()
        self._set_status(f"已删除 {removed} 条「{gesture_name(label)}」样本。")

    # ------------------------------------------------------------------ training
    def _train(self) -> None:
        try:
            samples = self._dataset.load()
        except Exception as exc:
            QMessageBox.warning(self, "读取样本失败", str(exc))
            return
        if not samples:
            QMessageBox.information(self, "样本不足", "请先录制至少两个手势的样本。")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"自定义模型_{stamp}"
        worker = _TrainWorker(samples, "auto", name)
        worker.succeeded.connect(self._on_train_ok)
        worker.failed.connect(self._on_train_failed)
        worker.finished.connect(lambda: self._finish_worker(worker))
        self._workers.append(worker)
        self._show_progress("正在本机训练模型…")
        worker.start()

    def _on_train_ok(self, result: TrainResult) -> None:
        self._close_progress()
        target = app_data_dir() / "models" / f"{result.model.name}.gmodel"
        try:
            result.model.save(target)
        except Exception as exc:
            QMessageBox.warning(self, "保存失败", str(exc))
            return
        self._path_edit.setText(str(target))
        self._custom_radio.setChecked(True)
        self._refresh_info(str(target))
        detail = " · ".join(
            f"{gesture_name(label)} {value * 100:.0f}%" for label, value in result.per_class.items()
        )
        QMessageBox.information(
            self,
            "训练完成",
            f"模型已保存到：\n{target}\n\n"
            f"验证准确率：{result.accuracy * 100:.1f}%\n"
            f"训练 / 验证样本：{result.train_samples} / {result.val_samples}\n"
            f"耗时：{result.seconds:.1f} 秒\n\n分类准确率：{detail}\n\n"
            "点击「保存」后生效。",
        )

    def _on_train_failed(self, message: str) -> None:
        self._close_progress()
        QMessageBox.warning(self, "训练失败", message)

    # ------------------------------------------------------------------- workers
    def _show_progress(self, text: str) -> None:
        dialog = QProgressDialog(text, "", 0, 0, self)
        dialog.setWindowTitle("GestureOS")
        dialog.setCancelButton(None)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.show()
        self._progress = dialog
        QApplication.processEvents()

    def _close_progress(self) -> None:
        if self._progress is not None:
            self._progress.close()
            self._progress = None

    def _finish_worker(self, worker: QThread) -> None:
        worker.deleteLater()
        if worker in self._workers:
            self._workers.remove(worker)

    # --------------------------------------------------------------------- save
    def apply_to(self, settings: Settings) -> None:
        settings.model_mode = "custom" if self._custom_radio.isChecked() else "builtin"
        settings.model_path = self._path_edit.text().strip()
        settings.model_url = self._url_edit.text().strip()
        settings.model_confidence_floor = self._floor.value() / 100.0

    def validate(self) -> None:
        if not self._custom_radio.isChecked():
            return
        path = self._path_edit.text().strip()
        if not path:
            raise ValueError("选择了自定义模型，但没有指定模型文件")
        target = Path(path).expanduser()
        if not target.is_file():
            raise ValueError(f"自定义模型文件不存在或不是文件：{target}")

    def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        if self._recording and self._engine is not None:
            self._engine.stop_collection()
            self._recording = False
        if self._sample_signal is not None:
            try:
                self._sample_signal.disconnect(self._on_sample)
            except (RuntimeError, TypeError):
                pass
        if self._done_signal is not None:
            try:
                self._done_signal.disconnect(self._on_collection_done)
            except (RuntimeError, TypeError):
                pass
        self._close_progress()
        for worker in list(self._workers):
            if worker.isRunning():
                worker.finished.connect(lambda w=worker: _release(w))
                _ORPHANS.append(worker)
            else:
                worker.deleteLater()
        self._workers.clear()
