"""Lightweight YOLO object detector and box drawing helper."""

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


def pick_device(requested: str = "auto") -> str:
    """Choose the best local compute device ('mps' on Apple Silicon, else 'cpu')."""
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ObjectDetector:
    """Loads a YOLO Nano model once and runs inference on BGR frames."""

    def __init__(
        self,
        model_path: str = "models/yolo11n.pt",
        confidence: float = 0.4,
        device: str = "auto",
    ) -> None:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        self.confidence = confidence
        self.device = pick_device(device)
        # If the file isn't present yet, Ultralytics downloads it automatically.
        self.model = YOLO(model_path)
        logger.info("Loaded %s on device='%s'.", model_path, self.device)

    def detect(self, frame: np.ndarray, imgsz: int | None = None) -> list[dict[str, Any]]:
        """Run YOLO on one BGR frame and return a list of simple detection dicts."""
        # Ultralytics handles resizing, BGR->RGB conversion, normalization, and NMS.
        predict_kwargs: dict[str, Any] = {
            "source": frame,
            "conf": self.confidence,
            "device": self.device,
            "max_det": 25,
            "verbose": False,
        }
        if imgsz is not None:
            predict_kwargs["imgsz"] = imgsz
        # inference_mode() disables autograd tracking overhead for faster inference.
        with torch.inference_mode():
            results = self.model.predict(**predict_kwargs)

        detections: list[dict[str, Any]] = []
        boxes = results[0].boxes
        if boxes is None:
            return detections

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            class_id = int(box.cls[0].item())
            detections.append(
                {
                    "box": (x1, y1, x2, y2),
                    "confidence": float(box.conf[0].item()),
                    "label": str(self.model.names[class_id]),
                }
            )
        return detections


def draw_detections(
    frame: np.ndarray,
    detections: list[dict[str, Any]],
    inplace: bool = False,
) -> np.ndarray:
    """Draw green bounding boxes, labels, and optional track IDs.

    Pass `inplace=True` when the caller already owns a disposable frame buffer
    to avoid an unnecessary full-frame memory copy.
    """
    output = frame if inplace else frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        prefix = f"#{det['track_id']} " if "track_id" in det else ""
        text = f"{prefix}{det['label']} {det['confidence']:.2f}"
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            output,
            text,
            (x1, max(y1 - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 0),
            2,
        )
    return output
