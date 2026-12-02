from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def main() -> int:
    target = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 1_000_000:
        with target.open("rb") as handle:
            header = handle.read(16)
        if b"PK\x03\x04" in header:
            print(f"Model already present: {target} ({target.stat().st_size / 1e6:.1f} MB)")
            return 0
        print("Existing model file is corrupt, downloading again…")
        target.unlink(missing_ok=True)
    print(f"Downloading hand_landmarker.task -> {target}")
    try:
        with urllib.request.urlopen(URL, timeout=60) as response, target.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        if target.exists():
            target.unlink()
        return 1
    size = target.stat().st_size
    with target.open("rb") as handle:
        header = handle.read(16)
    if size < 1_000_000 or b"PK\x03\x04" not in header:
        print(
            f"Downloaded file looks invalid (size={size}, header={header[:8]!r}); "
            "expected a MediaPipe .task archive",
            file=sys.stderr,
        )
        target.unlink(missing_ok=True)
        return 1
    print(f"Done: {size / 1e6:.1f} MB")
    face = target.parent / "face_landmarker.task"
    if not face.exists():
        print(f"Downloading face_landmarker.task -> {face}")
        urllib.request.urlretrieve(FACE_URL, face)
        print(f"Done: {face.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
