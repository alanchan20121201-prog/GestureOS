from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPen, QPixmap

from gestureos.types import AppState

STATE_COLORS: dict[AppState, str] = {
    AppState.BOOT: "#8E8D86",
    AppState.IDLE: "#8E8D86",
    AppState.ACTIVE: "#35C08B",
    AppState.EPISODE: "#D9A441",
    AppState.COOLDOWN: "#8B85D8",
    AppState.SUSPENDED: "#E5675E",
    AppState.CALIBRATING: "#4E9BE8",
    AppState.FAULT: "#E5675E",
}

STATE_LABELS: dict[AppState, str] = {
    AppState.BOOT: "启动中",
    AppState.IDLE: "待机",
    AppState.ACTIVE: "跟踪中",
    AppState.EPISODE: "判定中",
    AppState.COOLDOWN: "冷却中",
    AppState.SUSPENDED: "已暂停",
    AppState.CALIBRATING: "校准中",
    AppState.FAULT: "异常",
}

BG = "#0F100F"
SIDEBAR = "#0B0C0B"
SURFACE = "#171817"
SURFACE_ALT = "#1D1E1B"
INPUT = "#1A1B19"
BORDER = "#2C2D29"
TEXT = "#ECEBE4"
MUTED = "#9C9B93"
ACCENT = "#35C08B"
ACCENT_DARK = "#1E8A64"

APP_QSS = """
QWidget { color: #ECEBE4; font-size: 13px; }
QMainWindow, QDialog { background: #0F100F; }
QToolTip {
    background: #20211E; color: #ECEBE4; border: 1px solid #3A3B35;
    border-radius: 6px; padding: 6px 8px;
}

QListWidget#Sidebar { background: #0B0C0B; border: none; outline: none; padding: 14px 10px; }
QListWidget#Sidebar::item {
    padding: 10px 14px; margin: 3px 2px; border-radius: 10px;
    color: #A6A59D; font-size: 13px; border-left: 3px solid transparent;
}
QListWidget#Sidebar::item:selected {
    background: #16352B; color: #85EAC4; font-weight: 600;
    border-left: 3px solid #35C08B;
}
QListWidget#Sidebar::item:hover:!selected { background: #1A1B18; color: #D5D4CC; }

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #1A1B19; border: 1px solid #2E2F2B; border-radius: 8px;
    padding: 4px 10px; min-height: 30px;
    selection-background-color: #35C08B; selection-color: #08110D;
}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: #3A3B35; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #35C08B; }
QComboBox::drop-down { border: none; width: 26px; }
QComboBox::down-arrow { image: url(__ASSETS__/chevron_down.png); width: 12px; height: 12px; }
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border; subcontrol-position: top right;
    width: 20px; border: none; background: transparent;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border; subcontrol-position: bottom right;
    width: 20px; border: none; background: transparent;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url(__ASSETS__/chevron_up.png); width: 10px; height: 10px;
}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url(__ASSETS__/chevron_down.png); width: 10px; height: 10px;
}
QComboBox QAbstractItemView {
    background: #1D1E1B; border: 1px solid #2E2F2B; border-radius: 8px;
    selection-background-color: #16352B; selection-color: #ECEBE4; outline: none;
    padding: 4px;
}

QPushButton {
    background: #20211E; border: 1px solid #33342F; border-radius: 8px;
    padding: 4px 16px; min-height: 32px; color: #E4E3DC;
}
QPushButton:hover { background: #2A2B27; border-color: #3C3D37; }
QPushButton:pressed { background: #1B1C19; }
QPushButton:disabled { color: #67665F; border-color: #262723; }
QPushButton#Primary {
    background: #35C08B; border: none; color: #07110C; font-weight: 600;
}
QPushButton#Primary:hover { background: #43CE99; }
QPushButton#Ghost { background: transparent; }
QPushButton#Danger { background: transparent; border: 1px solid #6E2E2A; color: #E89994; }
QPushButton#Danger:hover { background: #2E1B19; }

QCheckBox { spacing: 9px; color: #D5D4CC; }
QCheckBox::indicator {
    width: 16px; height: 16px; border: 1px solid #45463F;
    border-radius: 4px; background: #1A1B19;
}
QCheckBox::indicator:hover { border-color: #5C5D55; }
QCheckBox::indicator:checked {
    background: #35C08B; border-color: #35C08B;
    image: url(__ASSETS__/check.png);
}

QSlider::groove:horizontal { height: 4px; background: #2C2D29; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #35C08B; border-radius: 2px; }
QSlider::handle:horizontal {
    width: 16px; margin: -6px 0; border-radius: 8px;
    background: #ECEBE4; border: 2px solid #0F100F;
}
QSlider::handle:horizontal:hover { background: #FFFFFF; }

QTableWidget {
    background: #141513; alternate-background-color: #181917;
    border: 1px solid #292A26; border-radius: 12px;
    gridline-color: transparent;
    selection-background-color: #16352B; selection-color: #ECEBE4;
}
QTableWidget::item { padding: 6px 8px; }
QHeaderView::section {
    background: #1B1C19; color: #9C9B93;
    border: none; border-bottom: 1px solid #292A26;
    padding: 8px 10px; font-size: 12px; font-weight: 600;
}
QTableCornerButton::section { background: #1B1C19; border: none; }

QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 4px 2px; }
QScrollBar::handle:vertical { background: #343530; border-radius: 5px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #41423C; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }

QTabBar::tab { background: transparent; padding: 8px 14px; color: #9C9B93; }
QTabBar::tab:selected { color: #ECEBE4; border-bottom: 2px solid #35C08B; }

QFrame#Card { background: #171817; border: 1px solid #292A26; border-radius: 14px; }
QLabel#PageTitle { font-size: 20px; font-weight: 600; color: #F2F1EA; }
QLabel#SectionTitle { font-size: 13px; font-weight: 600; color: #D8D7CF; }
QLabel#Hint { color: #9C9B93; font-size: 12px; }
QLabel#Metric { font-size: 24px; font-weight: 600; color: #F2F1EA; }
QLabel#Slogan { color: #9C9B93; }
QLabel#Chip {
    background: #1D1E1B; border: 1px solid #2B2C28; border-radius: 11px;
    padding: 4px 10px; color: #C9C8C0; font-size: 12px;
}
"""


def apply_theme(app) -> None:
    app.setStyle("Fusion")
    font = QFont("Segoe UI Variable Text", 10)
    font.setFamilies(
        ["Segoe UI Variable Text", "Segoe UI", "Microsoft YaHei UI", "PingFang SC"]
    )
    app.setFont(font)

    palette = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, BG),
        (QPalette.ColorRole.WindowText, TEXT),
        (QPalette.ColorRole.Base, INPUT),
        (QPalette.ColorRole.AlternateBase, SURFACE),
        (QPalette.ColorRole.Text, TEXT),
        (QPalette.ColorRole.Button, "#20211E"),
        (QPalette.ColorRole.ButtonText, TEXT),
        (QPalette.ColorRole.Highlight, ACCENT),
        (QPalette.ColorRole.HighlightedText, "#07110C"),
        (QPalette.ColorRole.ToolTipBase, SURFACE_ALT),
        (QPalette.ColorRole.ToolTipText, TEXT),
        (QPalette.ColorRole.PlaceholderText, MUTED),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    asset_dir = Path(__file__).parent / "assets"
    if asset_dir.is_dir():
        qss = APP_QSS.replace("__ASSETS__", asset_dir.as_posix())
    else:
        # Packaged builds may omit assets: fall back to native indicators.
        qss = re.sub(r"image: url\(__ASSETS__/[^)]+\);", "image: none;", APP_QSS)
    app.setStyleSheet(qss)


def app_icon() -> QIcon:
    """Application icon from the packaged asset, with a generated fallback."""
    path = Path(__file__).parent / "assets" / "app.ico"
    if path.is_file():
        return QIcon(str(path))
    return make_icon()


def make_icon(color: str = ACCENT, size: int = 64) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor("#FFFFFF"), max(2, size // 18)))
    painter.setBrush(QColor(color))
    margin = size // 10
    painter.drawEllipse(margin, margin, size - 2 * margin, size - 2 * margin)
    painter.setPen(QPen(QColor(255, 255, 255, 190), max(1, size // 32)))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(
        margin + size // 6,
        margin + size // 6,
        size - 2 * margin - size // 3,
        size - 2 * margin - size // 3,
    )
    painter.end()
    return QIcon(pixmap)
