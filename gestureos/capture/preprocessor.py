from __future__ import annotations

import numpy as np


def prepare_frame(frame: np.ndarray, mirror: bool = True) -> np.ndarray:
    """Mirror the image for intuitive control. Uses a strided view where possible."""
    if mirror:
        return np.ascontiguousarray(frame[:, ::-1])
    return frame


def crop_hand(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float],
    margin: float = 0.2,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop a normalized hand bbox with margin. Returns crop and pixel rect."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0.0, x1 - bw * margin)
    y1 = max(0.0, y1 - bh * margin)
    x2 = min(1.0, x2 + bw * margin)
    y2 = min(1.0, y2 + bh * margin)
    px1, py1 = int(x1 * width), int(y1 * height)
    px2, py2 = int(x2 * width), int(y2 * height)
    return frame[py1:py2, px1:px2], (px1, py1, px2, py2)
