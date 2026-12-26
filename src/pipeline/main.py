"""Phase 1 entry point: live webcam object detection with FPS overlay.

Run:
    python -m src.pipeline.main
"""

import logging
import time
from pathlib import Path
from typing import Any

import cv2
import yaml

from src.camera.camera import Webcam
from src.detection.detector import ObjectDetector, draw_detections
from src.tracking.tracker import ObjectTracker

logger = logging.getLogger(__name__)


def load_config(path: str = "configs/config.yaml") -> dict[str, Any]:
    """Load settings from a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    config = load_config()

    cam_cfg = config["camera"]
    model_cfg = config["model"]
    track_cfg = config["tracking"]
    window_name = config["display"]["window_name"]

    webcam = Webcam(
        index=cam_cfg["index"],
        width=cam_cfg["width"],
        height=cam_cfg["height"],
    )
    detector = ObjectDetector(
        model_path=model_cfg["path"],
        confidence=model_cfg["confidence"],
        device=model_cfg["device"],
    )
    tracker = ObjectTracker(
        iou_threshold=track_cfg["iou_threshold"],
        max_missed=track_cfg["max_missed"],
    )

    prev_time = time.perf_counter()
    try:
        webcam.open()
        logger.info("Running! Press 'q' in the video window to quit.")

        while True:
            frame, _ = webcam.read()
            detections = detector.detect(frame)
            tracked = tracker.update(detections)
            annotated = draw_detections(frame, tracked)

            # Calculate instantaneous FPS and show active + total unique counts.
            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f} | Active: {len(tracked)} | Total: {tracker.total_unique_objects}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 0),
                2,
            )

            cv2.imshow(window_name, annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Always release the camera and close windows, even if an error occurs.
        webcam.release()
        cv2.destroyAllWindows()
        logger.info("Unique object counts: %s", tracker.total_counts)


if __name__ == "__main__":
    main()
