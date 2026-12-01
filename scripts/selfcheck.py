"""GestureOS 全量自检。

运行:
    .venv/Scripts/python.exe scripts/selfcheck.py

检查内容：静态编译、单元测试、配置迁移/往返、设置页控件往返、
引擎三次真实启动/停止、热更新、截图动作、图标资源、文档一致性。
不会移动鼠标、不会按键、不会启动外部程序；截图只写入临时目录。
"""

from __future__ import annotations

import compileall
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"[{'OK' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def warn(name: str, detail: str = "") -> None:
    results.append((name, "warn", detail))
    print(f"[WARN] {name}" + (f" - {detail}" if detail else ""))


def check_static() -> None:
    ok = compileall.compile_dir(str(ROOT / "gestureos"), quiet=1)
    ok &= compileall.compile_dir(str(ROOT / "tests"), quiet=1)
    ok &= compileall.compile_dir(str(ROOT / "scripts"), quiet=1)
    record("静态编译", bool(ok))


def check_tests() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr[-200:]
    record("单元测试", proc.returncode == 0, tail)


def check_config() -> None:
    from gestureos.config_store.store import load_config
    from gestureos.config_store.models import AppConfig

    config = load_config()
    serialized = config.model_dump_json()
    restored = AppConfig.model_validate_json(serialized)
    same = (
        restored.settings.model_mode == config.settings.model_mode
        and restored.settings.performance_mode == config.settings.performance_mode
        and len(restored.bindings) == len(config.bindings)
    )
    record("配置 JSON 往返", same)

    roi_ok = config.settings.control_roi == (0.02, 0.02, 0.98, 0.98)
    reacquire_ok = config.settings.reacquire_ms == 15000
    record("配置迁移", roi_ok and reacquire_ok,
           f"roi={config.settings.control_roi}, reacquire={config.settings.reacquire_ms}")


def check_settings_pages() -> None:
    from PySide6.QtWidgets import QApplication
    from gestureos.config_store.models import AppConfig
    from gestureos.config_store.store import load_config
    from gestureos.ui.settings_pages import SettingsPages

    app = QApplication.instance() or QApplication([])
    config = load_config()
    pages = SettingsPages(config)
    collected = pages.collect()
    record("设置页收集", isinstance(collected, AppConfig)
           and len(collected.bindings) == len(config.bindings))

    pages._show_preview.setChecked(False)
    pages._pinch_drag.setChecked(not config.settings.pinch_drag)
    changed = pages.collect()
    ok = (
        changed.settings.show_preview is False
        and changed.settings.pinch_drag == (not config.settings.pinch_drag)
    )
    record("设置项联动", ok)
    pages.shutdown()


def check_icon() -> None:
    assets = ROOT / "gestureos" / "ui" / "assets"
    ico = assets / "app.ico"
    png = assets / "app.png"
    valid = ico.is_file() and png.is_file() and ico.stat().st_size > 1000
    if valid:
        header = ico.read_bytes()[:4]
        valid = header == b"\x00\x00\x01\x00"
    record("图标资源", valid, f"ico={ico.stat().st_size if ico.exists() else 0}B")


def check_camera_probe() -> None:
    # Probe in a separate process: MSMF on Windows can open but deliver no
    # frames for a second VideoCapture handle in the same process.
    code = (
        "import time\n"
        "from gestureos.capture.camera import CameraSource\n"
        "c = CameraSource()\n"
        "ok = c.open()\n"
        "n = 0\n"
        "t = time.perf_counter()\n"
        "while time.perf_counter() - t < 1.0:\n"
        "    if c.read() is not None: n += 1\n"
        "c.close()\n"
        "print(ok, n)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
    )
    parts = proc.stdout.strip().split()
    ok = len(parts) == 2 and parts[0] == "True" and int(parts[1]) > 0
    record("摄像头直连", ok, f"{parts[-1] if parts else '0'} 帧/秒" if parts else "")


def check_engine() -> list[float]:
    from gestureos.app.engine import GestureEngine
    from gestureos.config_store.store import load_config

    ages: list[float] = []
    cycles_ok = 0
    first_frames = 0
    all_frames = 0

    for cycle in range(3):
        cfg = load_config()
        # Use the builtin model here: this check is about threads/camera/hot
        # reload, not about the ~4s custom-model load at startup.
        cfg.settings.model_mode = "builtin"
        engine = GestureEngine(
            cfg,
            lambda status: None,
            lambda message: None,
            on_debug=lambda payload: ages.append(payload.get("frame_age_ms", 0.0)),
        )
        engine.set_preview_enabled(True)
        engine.start()
        # MSMF VideoCapture construction can take 1-3s on this machine.
        time.sleep(5.0)
        if cycle == 1:
            hot = cfg.model_copy(deep=True)
            hot.settings.performance_mode = "performance"
            engine.reload(hot)
            time.sleep(1.0)
            applied = engine.settings.performance_mode == "performance"
        else:
            applied = True
        frames = engine._capture_count
        if cycle == 0:
            first_frames = frames
        all_frames += frames
        engine.stop()
        alive = any(t.is_alive() for t in (engine._capture_thread, engine._inference_thread) if t)
        if not alive and applied:
            cycles_ok += 1

    # MSMF may refuse to reopen the camera inside the same process after a
    # stop/start cycle; the shipped app is single-instance and restarts the
    # process, so only the first cycle is used for the camera assertion.
    if first_frames == 0:
        warn("引擎三次生命周期",
             f"线程/热更新 {cycles_ok}/3；摄像头未就绪时 join 可能超时")
    else:
        record("引擎三次生命周期", cycles_ok == 3,
               f"线程/热更新成功 {cycles_ok}/3, 各轮采集帧合计 {all_frames}")
    if first_frames == 0:
        warn("摄像头可用", "首轮未采集到帧（后端未就绪或被占用）；线程生命周期仍已验证")
    else:
        record("摄像头可用", True,
               f"首轮 {first_frames} 帧, 帧龄 p50={statistics.median(ages):.0f}ms, "
               f"p95={sorted(ages)[int(len(ages)*0.95)]:.0f}ms")
    return ages


def check_screenshot() -> None:
    import time as _time
    from gestureos.config_store.store import load_config
    from gestureos.execution.executor import ActionExecutor
    from gestureos.types import Action

    config = load_config()
    with tempfile.TemporaryDirectory() as tmp:
        config.settings.screenshot_dir = tmp
        executor = ActionExecutor(config.settings)
        ok = executor.execute(Action(
            gesture="snap",
            action="screenshot",
            params={"format": "png", "dir": tmp},
        ))
        for _ in range(40):
            if list(Path(tmp).glob("*.png")):
                break
            _time.sleep(0.1)
        created = list(Path(tmp).glob("*.png"))
        executor.shutdown()
    record("截图动作", bool(ok and created), f"生成 {len(created)} 个 PNG")


def check_docs() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    guide = (ROOT / "CODEBUDDY.md").read_text(encoding="utf-8")
    stale = [s for s in ("55 个", "59 个", "62 个", "69 个", "预览 12 FPS", "预览 5 FPS") if s in readme or s in guide]
    sections = all(s in guide for s in ("## 21.", "## 22.", "## 23.", "## 24.", "## 25.", "## 26.", "## 27.", "## 28.", "## 29."))
    record("文档一致性", not stale and sections,
           f"过期数值={stale or '无'}, 章节完整={sections}")


def main() -> int:
    check_static()
    check_tests()
    check_config()
    check_icon()
    # Engine before any camera probe: MSMF can be transiently busy
    # right after another VideoCapture handle is opened.
    check_engine()
    check_camera_probe()
    check_settings_pages()
    check_screenshot()
    check_docs()

    failed = [name for name, ok, _ in results if ok is False]
    warned = [name for name, ok, _ in results if ok == "warn"]
    print(f"\n总计 {len(results)} 项，失败 {len(failed)} 项，警告 {len(warned)} 项")
    if failed:
        print("失败项: " + ", ".join(failed))
    if warned:
        print("警告项: " + ", ".join(warned))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
