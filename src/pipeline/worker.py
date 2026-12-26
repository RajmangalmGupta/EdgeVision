"""Non-blocking latest-frame inference worker (Phase 3 core pattern).

Separates camera/video delivery from neural network inference:
- The video thread calls `submit(frame)` and `get_results()` without blocking.
- A single background thread always grabs the *newest* frame and discards stale
  ones (tracked via `dropped_frames`), keeping end-to-end latency low.
"""

import threading
import time
from typing import Any

import numpy as np

from src.detection.detector import ObjectDetector
from src.tracking.tracker import ObjectTracker


class LatestFrameWorker:
    """Runs detection and optional tracking in one background daemon thread."""

    def __init__(
        self,
        detector: ObjectDetector,
        enable_tracking: bool = True,
        imgsz: int | None = 320,
        iou_threshold: float = 0.3,
        max_missed: int = 15,
    ) -> None:
        self.detector = detector
        self.enable_tracking = enable_tracking
        self.imgsz = imgsz
        self.tracker = ObjectTracker(iou_threshold=iou_threshold, max_missed=max_missed)

        self._lock = threading.Lock()
        self._has_frame = threading.Event()
        self._stop_event = threading.Event()

        # Shared single-slot mailbox (NOT a FIFO queue — prevents stale-frame lag).
        self._latest_frame: np.ndarray | None = None
        self._objects: list[dict[str, Any]] = []
        self._total_label = "Total: 0" if enable_tracking else "Tracking: OFF"
        self._infer_ms = 0.0
        self._det_fps = 0.0
        self._dropped_frames = 0
        self._last_det_time: float | None = None

        self._thread = threading.Thread(target=self._run, name="edgevision-infer", daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray) -> None:
        """Hand a fresh frame copy to the worker without waiting for inference."""
        with self._lock:
            if self._latest_frame is not None:
                # Overwriting an unconsumed frame means we skipped stale data.
                self._dropped_frames += 1
            # Copy once so the caller can safely draw boxes in-place without tearing.
            self._latest_frame = frame.copy()
        self._has_frame.set()

    def get_results(self) -> tuple[list[dict[str, Any]], str, float, float, int]:
        """Return (objects, total_label, infer_ms, det_fps, dropped_frames)."""
        with self._lock:
            return (
                self._objects,
                self._total_label,
                self._infer_ms,
                self._det_fps,
                self._dropped_frames,
            )

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def stop(self) -> None:
        """Signal the background thread to exit cleanly."""
        self._stop_event.set()
        self._has_frame.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._has_frame.wait(timeout=0.5)
            self._has_frame.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                frame = self._latest_frame
                self._latest_frame = None
            if frame is None:
                continue

            t0 = time.perf_counter()
            detections = self.detector.detect(frame, imgsz=self.imgsz)
            infer_ms = (time.perf_counter() - t0) * 1000.0

            if self.enable_tracking:
                objects = self.tracker.update(detections)
                total_label = f"Total: {self.tracker.total_unique_objects}"
            else:
                objects = detections
                total_label = "Tracking: OFF"

            now = time.perf_counter()
            with self._lock:
                self._objects = objects
                self._total_label = total_label
                self._infer_ms = infer_ms
                if self._last_det_time is not None:
                    dt = now - self._last_det_time
                    if dt > 0:
                        inst = 1.0 / dt
                        self._det_fps = (
                            inst if self._det_fps == 0.0 else 0.2 * inst + 0.8 * self._det_fps
                        )
                self._last_det_time = now
