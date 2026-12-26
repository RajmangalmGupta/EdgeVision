"""Minimal unit tests for the non-blocking LatestFrameWorker."""

import time

import numpy as np

from src.pipeline.worker import LatestFrameWorker


class _SlowFakeDetector:
    """Simulates a slow detector to verify non-blocking latest-frame behavior."""

    def __init__(self, delay_s: float = 0.05) -> None:
        self.delay_s = delay_s
        self.calls = 0

    def detect(self, frame: np.ndarray, imgsz: int | None = None) -> list[dict]:
        time.sleep(self.delay_s)
        self.calls += 1
        return [{"box": (10, 10, 60, 60), "confidence": 0.9, "label": "person"}]


def test_worker_submit_is_non_blocking_and_drops_stale_frames() -> None:
    fake = _SlowFakeDetector(delay_s=0.06)
    worker = LatestFrameWorker(fake, enable_tracking=True, imgsz=320)
    try:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        for _ in range(10):
            worker.submit(frame)
        submit_ms = (time.perf_counter() - t0) * 1000.0

        # Submitting 10 frames must return far faster than 10 * 60ms = 600ms.
        assert submit_ms < 50.0

        # Wait briefly for at least one inference result to publish.
        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            objects, total_label, infer_ms, _, dropped = worker.get_results()
            if objects:
                break
            time.sleep(0.01)

        assert len(objects) == 1
        assert objects[0]["track_id"] == 1
        assert total_label == "Total: 1"
        assert infer_ms > 0.0
        assert dropped > 0
    finally:
        worker.stop()


def test_worker_without_tracking() -> None:
    fake = _SlowFakeDetector(delay_s=0.01)
    worker = LatestFrameWorker(fake, enable_tracking=False, imgsz=320)
    try:
        worker.submit(np.zeros((64, 64, 3), dtype=np.uint8))
        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            objects, total_label, _, _, _ = worker.get_results()
            if objects:
                break
            time.sleep(0.01)
        assert total_label == "Tracking: OFF"
        assert "track_id" not in objects[0]
    finally:
        worker.stop()
