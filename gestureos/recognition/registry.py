from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GestureDef:
    id: str
    name: str
    family: str  # control | static | dynamic | number | custom
    default_action: str | None = None
    dwell_ms: int | None = None  # None -> use global dwell


GESTURES: dict[str, GestureDef] = {
    "palm_open": GestureDef("palm_open", "张开手掌", "control", None, 250),
    "fist": GestureDef("fist", "握拳", "static", "media_play_pause", 300),
    "snap": GestureDef("snap", "拍合", "dynamic", "screenshot", 0),
    "swipe_left": GestureDef("swipe_left", "向左挥手", "dynamic", "hotkey", 0),
    "swipe_right": GestureDef("swipe_right", "向右挥手", "dynamic", "hotkey", 0),
    "point_up": GestureDef("point_up", "食指向上", "static", "scroll", 180),
    "point_down": GestureDef("point_down", "食指向下", "static", "scroll", 180),
    "pinch": GestureDef("pinch", "捏合", "static", "click", 180),
    "ok": GestureDef("ok", "OK 手势", "static", "hotkey", 180),
    "num_1": GestureDef("num_1", "数字 1", "number", None, 250),
    "num_2": GestureDef("num_2", "数字 2", "number", None, 250),
    "num_3": GestureDef("num_3", "数字 3", "number", None, 250),
    "num_4": GestureDef("num_4", "数字 4", "number", None, 250),
    "num_5": GestureDef("num_5", "数字 5", "number", None, 250),
    "thumb_up": GestureDef("thumb_up", "竖大拇指", "static", "volume_up", 200),
    "thumb_down": GestureDef("thumb_down", "拇指向下", "static", "volume_down", 200),
    "victory": GestureDef("victory", "剪刀手", "static", None, 200),
}

ALL_GESTURE_IDS: list[str] = list(GESTURES.keys())
DYNAMIC_GESTURES = {"snap", "swipe_left", "swipe_right"}
CONTROL_GESTURES = {"palm_open"}


def gesture_name(gesture_id: str | None) -> str:
    if not gesture_id:
        return "-"
    item = GESTURES.get(gesture_id)
    return item.name if item else gesture_id


def dwell_for(gesture_id: str, global_dwell_ms: int) -> int:
    item = GESTURES.get(gesture_id)
    if item is None or item.dwell_ms is None:
        return global_dwell_ms
    return item.dwell_ms
