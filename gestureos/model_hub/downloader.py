"""Download custom gesture models from a URL.

The whole "cloud model" story is deliberately simple: a model is one JSON
file.  Users can upload it anywhere (GitHub Releases, an object store, their
own server) and paste the direct link into Settings.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from gestureos.recognition.custom_model import CustomModel, ModelError

MAX_BYTES = 20 * 1024 * 1024  # 20 MB is plenty for a micro model
TIMEOUT_S = 20
ProgressFn = Callable[[int, int], None]


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", name).strip("_")
    return cleaned[:48] or "custom"


def _unique_target(directory: Path, stem: str) -> Path:
    """Never overwrite an existing model: users may have trained it locally."""
    target = directory / f"{stem}.gmodel"
    if not target.exists():
        return target
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = directory / f"{stem}_{stamp}.gmodel"
    index = 2
    while target.exists():
        target = directory / f"{stem}_{stamp}_{index}.gmodel"
        index += 1
    return target


def download_model(
    url: str,
    dest_dir: str | Path,
    *,
    progress: ProgressFn | None = None,
) -> tuple[CustomModel, Path]:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ModelError("模型链接必须以 http:// 或 https:// 开头")

    request = urllib.request.Request(
        url.strip(),
        headers={"User-Agent": "GestureOS/1.0 (+local gesture control)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            final_scheme = urllib.parse.urlparse(response.geturl()).scheme
            if final_scheme not in {"http", "https"}:
                raise ModelError("下载被重定向到不受支持的协议，已中止")
            declared = int(response.headers.get("Content-Length") or 0)
            if declared > MAX_BYTES:
                raise ModelError(f"模型文件过大（{declared / 1024 / 1024:.1f} MB），上限 20 MB")
            chunks: list[bytes] = []
            received = 0
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                received += len(chunk)
                if received > MAX_BYTES:
                    raise ModelError("模型文件超过 20 MB 上限，已中止下载")
                chunks.append(chunk)
                if progress is not None:
                    progress(received, declared)
            payload = b"".join(chunks)
    except ModelError:
        raise
    except Exception as exc:  # network errors
        raise ModelError(f"下载失败：{exc}") from exc

    try:
        document = json.loads(payload.lstrip(b"\xef\xbb\xbf").decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelError("链接内容不是合法的模型 JSON 文件") from exc
    if not isinstance(document, dict):
        raise ModelError("模型文件根节点必须是 JSON 对象")

    model = CustomModel.from_dict(document, source=url)
    directory = Path(dest_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = _unique_target(directory, _safe_name(model.name))
    model.save(target)
    return model, target


def verify_model(path: str | Path) -> CustomModel:
    """Load a model file and raise a friendly error if it is broken."""
    return CustomModel.load(path)
