from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from gestureos.types import HandObservation

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_JOINTS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}


@dataclass(slots=True)
class FeatureSet:
    openness: float
    pinch: float
    palm_facing: float
    finger_count: int
    extensions: dict[str, float]
    scale_px: float
    centroid_px: tuple[float, float]
    tip_distance: float
    spread: float


def to_pixels(landmarks: np.ndarray, frame_size: tuple[int, int]) -> np.ndarray:
    width, height = frame_size
    pts = np.empty_like(landmarks, dtype=np.float64)
    pts[:, 0] = landmarks[:, 0] * width
    pts[:, 1] = landmarks[:, 1] * height
    pts[:, 2] = landmarks[:, 2] * width
    return pts


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cosv = float(np.dot(v1, v2) / (n1 * n2))
    return float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0))))


def _ext_from_angle(angle: float) -> float:
    return float(np.clip((angle - 60.0) / 110.0, 0.0, 1.0))


def hand_scale(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[MIDDLE_MCP, :2] - pts[WRIST, :2]))


def finger_extensions(pts: np.ndarray) -> dict[str, float]:
    ext: dict[str, float] = {}
    for name, (mcp, pip, tip) in FINGER_JOINTS.items():
        ext[name] = _ext_from_angle(_angle(pts[mcp], pts[pip], pts[tip]))
    ext["thumb"] = _ext_from_angle(_angle(pts[THUMB_CMC], pts[THUMB_MCP], pts[THUMB_TIP]))
    return ext


def openness(ext: dict[str, float]) -> float:
    return float(np.mean([ext["index"], ext["middle"], ext["ring"], ext["pinky"]]))


def pinch_ratio(pts: np.ndarray, scale: float) -> float:
    if scale < 1e-6:
        return 1.0
    return float(np.linalg.norm(pts[THUMB_TIP, :2] - pts[INDEX_TIP, :2]) / scale)


def palm_facing(pts: np.ndarray) -> float:
    """1.0 = palm plane faces the camera, 0.0 = edge-on."""
    v1 = pts[INDEX_MCP] - pts[WRIST]
    v2 = pts[PINKY_MCP] - pts[WRIST]
    normal = np.cross(v1, v2)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-6:
        return 0.0
    return float(abs(normal[2]) / norm)


def extract(observation: HandObservation) -> FeatureSet:
    pts = to_pixels(observation.landmarks, observation.frame_size)
    scale = max(hand_scale(pts), 1e-6)
    ext = finger_extensions(pts)
    count = sum(1 for value in ext.values() if value > 0.6)
    centroid = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
    tips = (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
    tip_distance = float(np.mean([np.linalg.norm(pts[tip] - pts[WRIST]) for tip in tips]) / scale)
    spread = float(
        np.mean([np.linalg.norm(pts[a] - pts[b]) for a, b in combinations(tips, 2)]) / scale
    )
    return FeatureSet(
        openness=openness(ext),
        pinch=pinch_ratio(pts, scale),
        palm_facing=palm_facing(pts),
        finger_count=count,
        extensions=ext,
        scale_px=scale,
        centroid_px=centroid,
        tip_distance=tip_distance,
        spread=spread,
    )
