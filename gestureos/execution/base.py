from __future__ import annotations

ACTION_TYPES: list[tuple[str, str]] = [
    ("screenshot", "截图"),
    ("hotkey", "模拟快捷键"),
    ("scroll", "滚动"),
    ("click", "鼠标点击"),
    ("media_play_pause", "播放 / 暂停"),
    ("volume_up", "音量 +"),
    ("volume_down", "音量 −"),
    ("launch", "打开应用"),
]

ACTION_HINTS: dict[str, str] = {
    "screenshot": '{"format": "png"}',
    "hotkey": '{"keys": ["ctrl", "shift", "s"]}',
    "scroll": '{"dy": 3, "dx": 0}',
    "click": '{"button": "left", "clicks": 1}',
    "media_play_pause": "{}",
    "volume_up": "{}",
    "volume_down": "{}",
    "launch": '{"path": "C:/Program Files/App/app.exe"}',
}


def action_label(action_id: str) -> str:
    for key, label in ACTION_TYPES:
        if key == action_id:
            return label
    return action_id
