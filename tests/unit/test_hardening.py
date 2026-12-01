from __future__ import annotations

import numpy as np
import pytest

from gestureos.app.engine import GestureEngine
from gestureos.config_store.models import AppConfig, Settings
from gestureos.execution.keyboard import KeyboardExecutor
from gestureos.execution.system import launch_app
from gestureos.model_hub.downloader import _unique_target
from gestureos.recognition.custom_model import (
    INPUT_DIM,
    CustomModel,
    ModelError,
)
from gestureos.types import AppState
from tests.fixtures.hands import open_hand


def _payload(layers, labels=("a", "b")) -> dict:
    return {
        "format": "gestureos-model",
        "version": 1,
        "name": "test",
        "model_type": "mlp",
        "input_dim": INPUT_DIM,
        "labels": list(labels),
        "params": {"layers": layers},
    }


def test_mlp_with_mismatched_bias_is_rejected() -> None:
    layers = [
        {"w": [[0.0] * 4 for _ in range(INPUT_DIM)], "b": [0.0] * 4},
        {"w": [[0.0] * 2 for _ in range(4)], "b": [0.0] * 3},  # wrong length
    ]
    with pytest.raises(ModelError):
        CustomModel.from_dict(_payload(layers))


def test_mlp_with_nan_weights_is_rejected() -> None:
    layers = [
        {"w": [[float("nan")] * 4 for _ in range(INPUT_DIM)], "b": [0.0] * 4},
        {"w": [[0.0] * 2 for _ in range(4)], "b": [0.0] * 2},
    ]
    with pytest.raises(ModelError):
        CustomModel.from_dict(_payload(layers))


def test_mlp_with_oversized_layer_is_rejected() -> None:
    layers = [
        {"w": [[0.0] * 2000 for _ in range(INPUT_DIM)], "b": [0.0] * 2000},
        {"w": [[0.0] * 2 for _ in range(2000)], "b": [0.0] * 2},
    ]
    with pytest.raises(ModelError):
        CustomModel.from_dict(_payload(layers))


def test_mlp_with_wrong_output_size_is_rejected() -> None:
    layers = [
        {"w": [[0.0] * 4 for _ in range(INPUT_DIM)], "b": [0.0] * 4},
        {"w": [[0.0] * 3 for _ in range(4)], "b": [0.0] * 3},
    ]
    with pytest.raises(ModelError):
        CustomModel.from_dict(_payload(layers))


def test_predict_rejects_wrong_shape_and_non_finite() -> None:
    layers = [
        {"w": [[0.1] * 4 for _ in range(INPUT_DIM)], "b": [0.0] * 4},
        {"w": [[0.1] * 2 for _ in range(4)], "b": [0.0] * 2},
    ]
    model = CustomModel.from_dict(_payload(layers))
    assert model.predict(np.zeros(10)) == (None, 0.0)
    bad = np.zeros(INPUT_DIM)
    bad[0] = float("inf")
    assert model.predict(bad) == (None, 0.0)


def test_knn_label_index_out_of_range_is_rejected() -> None:
    payload = {
        "format": "gestureos-model",
        "version": 1,
        "name": "bad-knn",
        "model_type": "knn",
        "input_dim": INPUT_DIM,
        "labels": ["a"],
        "params": {"vectors": [[0.0] * INPUT_DIM], "labels": [3]},
    }
    with pytest.raises(ModelError):
        CustomModel.from_dict(payload)


def test_download_target_never_overwrites(tmp_path) -> None:
    first = _unique_target(tmp_path, "model")
    first.write_text("{}", encoding="utf-8")
    second = _unique_target(tmp_path, "model")
    assert second != first
    assert not second.exists()


def test_launch_refuses_urls_and_unc_paths() -> None:
    assert launch_app("") is False
    assert launch_app("https://example.com/app.exe") is False
    assert launch_app("file:///C:/Windows/System32/cmd.exe") is False
    assert launch_app("\\\\server\\share\\evil.exe") is False
    assert launch_app("C:/definitely/missing/app.exe") is False
    assert launch_app("//server/share/evil.exe") is False


def test_keyboard_unknown_key_returns_false() -> None:
    executor = KeyboardExecutor()
    assert executor.send_hotkey(["definitely_not_a_key"]) is False
    assert executor.send_hotkey([]) is False
    assert executor.send_hotkey(["ctrl", "shift", "s", "a", "b", "c", "d"]) is False


def test_roi_is_normalised() -> None:
    settings = Settings(control_roi=(0.9, 0.8, 0.1, 0.2))
    assert settings.control_roi == (0.1, 0.2, 0.9, 0.8)
    settings = Settings(control_roi=(-1.0, -1.0, 2.0, 2.0))
    assert settings.control_roi == (0.0, 0.0, 1.0, 1.0)


def test_camera_size_is_clamped() -> None:
    assert Settings(camera_width=99999, camera_height=1).camera_width == 3840
    assert Settings(camera_width=99999, camera_height=1).camera_height == 160


def test_engine_recovers_from_inference_fault() -> None:
    engine = GestureEngine(AppConfig(), lambda status: None, lambda message: None)
    engine._frame_errors = 10
    engine.fsm.state = AppState.FAULT
    engine._recover_from_inference_fault()
    assert engine.fsm.state == AppState.IDLE
    assert engine._frame_errors == 0


def test_classifier_survives_corrupted_model_weights() -> None:
    from gestureos.recognition.geometric import GestureClassifier

    layers = [
        {"w": [[0.0] * 4 for _ in range(INPUT_DIM)], "b": [0.0] * 4},
        {"w": [[0.0] * 2 for _ in range(4)], "b": [0.0] * 2},
    ]
    model = CustomModel.from_dict(_payload(layers))
    model.biases[0] = np.zeros(3)  # runtime corruption after loading
    classifier = GestureClassifier()
    classifier.set_custom_model(model, 0.3)
    label, _metrics = classifier.classify(open_hand(), 1000)
    assert label is None


def test_load_config_recovers_from_corrupt_user_file(tmp_path, monkeypatch) -> None:
    import gestureos.config_store.store as store

    user_file = tmp_path / "config.json"
    user_file.write_text("{not valid json", encoding="utf-8")
    default_file = tmp_path / "default.json"
    default_file.write_text(AppConfig().model_dump_json(), encoding="utf-8")

    monkeypatch.setattr(store, "app_data_dir", lambda: tmp_path)
    monkeypatch.setattr(store, "templates_dir", lambda: tmp_path / "templates")
    monkeypatch.setattr(store, "user_config_path", lambda: user_file)
    monkeypatch.setattr(store, "default_config_path", lambda: default_file)

    config = store.load_config()
    assert config.settings.camera_index == 0
    assert config.enabled_gestures


def test_load_config_survives_missing_default(tmp_path, monkeypatch) -> None:
    import gestureos.config_store.store as store

    monkeypatch.setattr(store, "app_data_dir", lambda: tmp_path)
    monkeypatch.setattr(store, "templates_dir", lambda: tmp_path / "templates")
    monkeypatch.setattr(store, "user_config_path", lambda: tmp_path / "missing.json")
    monkeypatch.setattr(store, "default_config_path", lambda: tmp_path / "nope.json")

    config = store.load_config()
    assert isinstance(config, AppConfig)
    assert config.enabled_gestures
