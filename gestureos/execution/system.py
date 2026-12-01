from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import mss
from loguru import logger
from PIL import Image

from gestureos.config_store.store import default_screenshot_dir


def take_screenshot(target_dir: str = "", fmt: str = "png") -> str | None:
    directory = Path(target_dir).expanduser() if target_dir else default_screenshot_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("Screenshot directory unavailable ({}): {}", directory, exc)
        return None
    suffix = "jpg" if fmt.lower() in {"jpg", "jpeg"} else "png"
    filename = f"GestureOS_{datetime.now():%Y%m%d_%H%M%S_%f}.{suffix}"
    path = directory / filename
    try:
        with mss.mss() as sct:
            monitor = sct.monitors[0]
            shot = sct.grab(monitor)
            image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            if suffix == "jpg":
                image.save(path, "JPEG", quality=92)
            else:
                image.save(path, "PNG")
        logger.info("Screenshot saved: {}", path)
        return str(path)
    except Exception:
        logger.exception("Screenshot failed")
        return None


def launch_app(path: str) -> bool:
    if not path:
        return False
    # Only local files may be launched: refuse URL schemes and UNC/network
    # paths so a shared config cannot trigger remote execution.
    if "://" in path or path.startswith(("\\\\", "//")):
        logger.warning("Refusing to launch URL or network path: {}", path)
        return False
    target = Path(path).expanduser()
    if not target.exists():
        logger.warning("Launch target does not exist: {}", target)
        return False
    path = str(target)
    try:
        if sys.platform == "darwin":
            if path.endswith(".app"):
                subprocess.Popen(["open", "-a", path])
            else:
                subprocess.Popen(["open", path])
        elif sys.platform == "win32":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen([path])
        logger.info("Launched: {}", path)
        return True
    except Exception:
        logger.exception("Launch failed: {}", path)
        return False
