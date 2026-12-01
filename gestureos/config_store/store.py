from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from loguru import logger

from gestureos.config_store.models import AppConfig
from gestureos.recognition.registry import ALL_GESTURE_IDS

APP_NAME = "GestureOS"


def project_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]


def app_data_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / APP_NAME


def default_config_path() -> Path:
    return project_root() / "config" / "default_bindings.json"


def user_config_path() -> Path:
    return app_data_dir() / "config.json"


def templates_dir() -> Path:
    return app_data_dir() / "templates"


def default_screenshot_dir() -> Path:
    pictures = Path.home() / "Pictures"
    return (pictures if pictures.exists() else Path.home()) / APP_NAME


def ensure_config() -> Path:
    app_data_dir().mkdir(parents=True, exist_ok=True)
    templates_dir().mkdir(parents=True, exist_ok=True)
    path = user_config_path()
    if not path.exists():
        source = default_config_path()
        if source.exists():
            _atomic_write(path, source.read_text(encoding="utf-8"))
            logger.info("Created user config: {}", path)
        else:
            logger.warning("Default config missing: {}", source)
    return path


def _atomic_write(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _default_config() -> AppConfig:
    try:
        return AppConfig.model_validate_json(default_config_path().read_text(encoding="utf-8"))
    except Exception as exc:  # missing or damaged install: still start with safe defaults
        logger.error("Default config unreadable ({}), using built-in defaults", exc)
        return AppConfig()


def load_config() -> AppConfig:
    path = ensure_config()
    try:
        config = AppConfig.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:  # corrupt config should never brick startup
        logger.error("Invalid config ({}), falling back to defaults", exc)
        config = _default_config()

    if not config.enabled_gestures:
        config.enabled_gestures = list(ALL_GESTURE_IDS)
    config.settings.max_hands = max(1, min(4, config.settings.max_hands))
    # The old default control area was quite narrow and made hands near the
    # frame edge look "unrecognised"; widen configs that never changed it.
    old_default_roi = (0.2, 0.12, 0.8, 0.88)
    wide_roi = (0.05, 0.05, 0.95, 0.95)
    current_roi = tuple(round(float(v), 3) for v in config.settings.control_roi)
    if current_roi == old_default_roi:
        config.settings.control_roi = wide_roi
    elif current_roi == wide_roi:
        # Dragging to the screen edge moved the hand out of the 90% area and
        # dropped the lock; use almost the whole frame.
        config.settings.control_roi = (0.02, 0.02, 0.98, 0.98)

    # The 8s window was the old default and is too short for relaxed use;
    # upgrade saved configs that never changed it.
    if config.settings.reacquire_ms == 8000:
        config.settings.reacquire_ms = 15000
    for binding in config.bindings:
        if binding.gesture == "snap" and binding.cooldown_ms == 1200:
            binding.cooldown_ms = 900
    return config


def save_config(config: AppConfig) -> None:
    path = user_config_path()
    _atomic_write(path, config.model_dump_json(indent=2))
    logger.info("Saved config: {}", path)


def reset_config() -> AppConfig:
    source = default_config_path()
    if source.exists():
        _atomic_write(user_config_path(), source.read_text(encoding="utf-8"))
    else:
        save_config(AppConfig())
    return load_config()
