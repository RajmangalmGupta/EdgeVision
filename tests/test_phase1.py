"""Minimal unit tests for Phase 1."""

import numpy as np
import pytest

from src.camera.camera import Webcam
from src.detection.detector import draw_detections, pick_device
from src.pipeline.main import load_config


def test_load_config_has_required_sections() -> None:
    cfg = load_config("configs/config.yaml")
    assert "camera" in cfg
    assert "model" in cfg
    assert "display" in cfg
    assert cfg["camera"]["width"] > 0
    assert 0.0 < cfg["model"]["confidence"] <= 1.0


def test_webcam_read_before_open_raises() -> None:
    cam = Webcam(index=0)
    with pytest.raises(RuntimeError, match="not open"):
        cam.read()


def test_draw_detections_does_not_modify_input() -> None:
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    detections = [{"box": (10, 20, 100, 120), "confidence": 0.9, "label": "person"}]
    annotated = draw_detections(frame, detections)

    assert annotated.shape == frame.shape
    assert frame.sum() == 0          # original stays untouched
    assert annotated.sum() > 0       # boxes/text were drawn


def test_pick_device_returns_valid_choice() -> None:
    assert pick_device("auto") in {"mps", "cpu"}
    assert pick_device("cpu") == "cpu"
