from __future__ import annotations

import numpy as np

from gestureos.types import HandObservation

FRAME = (640, 480)


def _base() -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = (0.50, 0.90, 0.0)
    # thumb
    pts[1] = (0.43, 0.87, 0.0)
    pts[2] = (0.37, 0.81, 0.0)
    pts[3] = (0.32, 0.75, 0.0)
    pts[4] = (0.27, 0.68, 0.0)
    # index
    pts[5] = (0.42, 0.66, 0.0)
    pts[6] = (0.42, 0.55, 0.0)
    pts[7] = (0.42, 0.47, 0.0)
    pts[8] = (0.42, 0.40, 0.0)
    # middle
    pts[9] = (0.50, 0.64, 0.0)
    pts[10] = (0.50, 0.52, 0.0)
    pts[11] = (0.50, 0.44, 0.0)
    pts[12] = (0.50, 0.37, 0.0)
    # ring
    pts[13] = (0.58, 0.66, 0.0)
    pts[14] = (0.58, 0.55, 0.0)
    pts[15] = (0.58, 0.48, 0.0)
    pts[16] = (0.58, 0.41, 0.0)
    # pinky
    pts[17] = (0.65, 0.69, 0.0)
    pts[18] = (0.66, 0.60, 0.0)
    pts[19] = (0.66, 0.55, 0.0)
    pts[20] = (0.66, 0.50, 0.0)
    return pts


def _curl_finger(pts: np.ndarray, mcp: int, pip: int, dip: int, tip: int) -> None:
    start = pts[mcp].copy()
    joint = pts[pip].copy()
    pts[dip] = joint + 0.55 * (start - joint)
    pts[tip] = joint + 0.92 * (start - joint)


def _curl_four(pts: np.ndarray) -> None:
    for indices in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        _curl_finger(pts, *indices)


def _curl_thumb(pts: np.ndarray) -> None:
    pts[3] = pts[2] + 0.55 * (pts[1] - pts[2])
    pts[4] = pts[2] + 0.92 * (pts[1] - pts[2])


def _observ(pts: np.ndarray, track_id: int = 1, confidence: float = 0.95) -> HandObservation:
    pts = pts.astype(np.float32)
    bbox = (
        float(pts[:, 0].min()),
        float(pts[:, 1].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].max()),
    )
    scale = float(np.linalg.norm(pts[9, :2] - pts[0, :2]))
    palm = pts[[0, 5, 9, 13, 17], :2]
    centroid = (float(palm[:, 0].mean()), float(palm[:, 1].mean()))
    return HandObservation(
        track_id=track_id,
        landmarks=pts,
        handedness="Right",
        confidence=confidence,
        bbox=bbox,
        scale=scale,
        centroid=centroid,
        frame_size=FRAME,
    )


def open_hand(dx: float = 0.0, track_id: int = 1, confidence: float = 0.95) -> HandObservation:
    pts = _base()
    pts[:, 0] += dx
    return _observ(pts, track_id, confidence)


def fist_hand(dx: float = 0.0, track_id: int = 1) -> HandObservation:
    pts = _base()
    _curl_four(pts)
    _curl_thumb(pts)
    pts[:, 0] += dx
    return _observ(pts, track_id)


def pinch_hand(ok: bool = False, track_id: int = 1) -> HandObservation:
    pts = _base()
    if not ok:
        _curl_finger(pts, 9, 10, 11, 12)
        _curl_finger(pts, 13, 14, 15, 16)
        _curl_finger(pts, 17, 18, 19, 20)
    pts[4] = pts[8].copy()
    pts[3] = (pts[2] + pts[4]) / 2
    return _observ(pts, track_id)


def point_hand(direction: str = "up", track_id: int = 1) -> HandObservation:
    pts = _base()
    _curl_finger(pts, 9, 10, 11, 12)
    _curl_finger(pts, 13, 14, 15, 16)
    _curl_finger(pts, 17, 18, 19, 20)
    _curl_thumb(pts)
    if direction == "down":
        pts[6] = (0.42, 0.78, 0.0)
        pts[7] = (0.42, 0.94, 0.0)
        pts[8] = (0.42, 1.05, 0.0)
    return _observ(pts, track_id)


def thumb_hand(direction: str = "up", track_id: int = 1) -> HandObservation:
    pts = _base()
    _curl_four(pts)
    if direction == "up":
        pts[2] = (0.37, 0.81, 0.0)
        pts[3] = (0.33, 0.68, 0.0)
        pts[4] = (0.28, 0.55, 0.0)
    else:
        pts[2] = (0.38, 0.81, 0.0)
        pts[3] = (0.34, 0.91, 0.0)
        pts[4] = (0.30, 1.02, 0.0)
    return _observ(pts, track_id)


def victory_hand(track_id: int = 1) -> HandObservation:
    pts = _base()
    _curl_finger(pts, 13, 14, 15, 16)
    _curl_finger(pts, 17, 18, 19, 20)
    _curl_thumb(pts)
    pts[12] = (0.55, 0.37, 0.0)
    return _observ(pts, track_id)


def num_three_hand(track_id: int = 1) -> HandObservation:
    pts = _base()
    _curl_finger(pts, 17, 18, 19, 20)
    _curl_thumb(pts)
    return _observ(pts, track_id)


def num_four_hand(track_id: int = 1) -> HandObservation:
    pts = _base()
    _curl_thumb(pts)
    return _observ(pts, track_id)
