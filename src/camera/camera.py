"""Simple OpenCV webcam wrapper for macOS (Phase 1).

In a later phase, Linux V4L2 support will sit alongside this module
using the same open / read / release methods.
"""

import logging
import platform
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class Webcam:
    """Captures frames from a local webcam using OpenCV."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        """Open the webcam and request the target resolution."""
        # AVFoundation is macOS's native camera framework.
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():
            # Fallback to OpenCV's default backend.
            self.cap = cv2.VideoCapture(self.index)

        if not self.cap.isOpened():
            if platform.system() == "Darwin":
                hint = "Check macOS System Settings -> Privacy & Security -> Camera."
            else:
                hint = "No webcam device was found on this host (expected on cloud servers)."
            raise RuntimeError(f"Could not open webcam {self.index}. {hint}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        logger.info("Webcam %d opened (%dx%d requested).", self.index, self.width, self.height)

    def read(self) -> tuple[np.ndarray, float]:
        """Return (frame, timestamp_seconds) from the webcam."""
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError("Webcam is not open. Call open() first.")

        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Failed to read a frame from the webcam.")

        return frame, time.perf_counter()

    def release(self) -> None:
        """Release the camera hardware cleanly."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info("Webcam released.")
