"""PyInstaller entry point for GestureOS."""

from __future__ import annotations

import os
import sys

if getattr(sys, "frozen", False):
    import faulthandler

    log_path = os.path.join(
        os.environ.get("TEMP", os.path.expanduser("~")), "gestureos_debug.log"
    )
    try:
        handle = open(log_path, "w", encoding="utf-8")
        faulthandler.enable(handle)
        sys.stdout = handle
        sys.stderr = handle
    except Exception:
        pass
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("GestureOS.App")
    except Exception:
        pass

from gestureos.app.main import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
