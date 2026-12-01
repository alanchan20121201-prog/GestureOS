"""Single-instance guard.

Prevents a second GestureOS process from stealing the camera. A dead process
leaves a stale PID file, which is safely ignored.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from gestureos.config_store.store import app_data_dir


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        process = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFO
        if not process:
            return False
        code = ctypes.c_ulong(0)
        ok = ctypes.windll.kernel32.GetExitCodeProcess(
            process, ctypes.byref(code)
        )
        ctypes.windll.kernel32.CloseHandle(process)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class SingleInstance:
    def __init__(self) -> None:
        self.path: Path = app_data_dir() / "instance.json"
        self._owned = False
        self.peer_pid: int | None = None

    def try_acquire(self) -> bool:
        if self.path.is_file():
            try:
                info = json.loads(self.path.read_text(encoding="utf-8"))
                pid = int(info.get("pid", 0))
                created = float(info.get("ts", 0.0))
                fresh = time.time() - created <= 86400
                if fresh and pid and pid != os.getpid() and _pid_alive(pid):
                    self.peer_pid = pid
                    return False
            except (OSError, ValueError, TypeError):
                pass  # stale or corrupted file: take ownership
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"pid": os.getpid(), "ts": time.time()}),
                encoding="utf-8",
            )
            self._owned = True
        except OSError:
            return True  # do not block startup on a lock-file write failure
        return True

    def request_activation(self) -> None:
        """Ask the running instance to bring its window to the front."""
        try:
            info = json.loads(self.path.read_text(encoding="utf-8"))
            info["request"] = os.getpid()
            self.path.write_text(json.dumps(info), encoding="utf-8")
        except (OSError, ValueError, TypeError):
            pass

    @staticmethod
    def take_request(path: Path) -> int | None:
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
            request = int(info.pop("request", 0))
            if request:
                path.write_text(json.dumps(info), encoding="utf-8")
            return request or None
        except (OSError, ValueError, TypeError):
            return None

    def release(self) -> None:
        if self._owned and self.path.is_file():
            try:
                info = json.loads(self.path.read_text(encoding="utf-8"))
                if int(info.get("pid", 0)) == os.getpid():
                    self.path.unlink()
            except (OSError, ValueError, TypeError):
                pass
        self._owned = False
