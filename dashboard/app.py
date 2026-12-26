"""Minimal Streamlit frontend for EdgeVision (reuses existing src modules).

Run:
    .venv/bin/streamlit run dashboard/app.py
"""

import sys
import time
from pathlib import Path

import streamlit as st

# Allow importing `src` when launched via `streamlit run dashboard/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.camera import Webcam
from src.detection.detector import ObjectDetector, draw_detections
from src.pipeline.main import load_config
from src.tracking.tracker import ObjectTracker

RESOLUTIONS = {
    "320x240": (320, 240),
    "640x480": (640, 480),
    "1280x720": (1280, 720),
}


@st.cache_resource
def get_detector(model_path: str, device: str) -> ObjectDetector:
    """Load the YOLO model once and reuse it across Streamlit reruns."""
    return ObjectDetector(model_path=model_path, device=device)


def main() -> None:
    st.set_page_config(page_title="EdgeVision", layout="wide")
    st.title("EdgeVision")
    st.caption("Local on-device object detection & tracking powered by YOLO + OpenCV")

    config = load_config(str(PROJECT_ROOT / "configs" / "config.yaml"))
    cam_cfg = config["camera"]
    model_cfg = config["model"]
    track_cfg = config["tracking"]

    # Sidebar controls
    st.sidebar.header("Controls")
    running = st.sidebar.toggle("Start Camera", value=False)
    device = st.sidebar.selectbox("Device", ["auto", "mps", "cpu"], index=0)
    res_label = st.sidebar.selectbox("Resolution", list(RESOLUTIONS.keys()), index=1)
    confidence = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=0.95,
        value=float(model_cfg["confidence"]),
        step=0.05,
    )
    enable_tracking = st.sidebar.checkbox("Enable Object Tracking", value=True)

    # Top metric cards
    col_fps, col_active, col_total, col_dev = st.columns(4)
    fps_metric = col_fps.empty()
    active_metric = col_active.empty()
    total_metric = col_total.empty()
    device_metric = col_dev.empty()

    video_slot = st.empty()
    counts_slot = st.empty()

    if not running:
        fps_metric.metric("FPS", "0.0")
        active_metric.metric("Active Objects", "0")
        total_metric.metric("Total Unique", "0")
        device_metric.metric("Device", device.upper())
        video_slot.info("Toggle **Start Camera** in the sidebar to begin detection.")
        return

    model_path = str(PROJECT_ROOT / model_cfg["path"])
    detector = get_detector(model_path, device)
    detector.confidence = confidence
    device_metric.metric("Device", detector.device.upper())

    tracker = ObjectTracker(
        iou_threshold=track_cfg["iou_threshold"],
        max_missed=track_cfg["max_missed"],
    )
    width, height = RESOLUTIONS[res_label]
    webcam = Webcam(index=cam_cfg["index"], width=width, height=height)

    prev_time = time.perf_counter()
    try:
        webcam.open()
        while running:
            frame, _ = webcam.read()
            detections = detector.detect(frame)

            if enable_tracking:
                output_objects = tracker.update(detections)
                total_unique = tracker.total_unique_objects
            else:
                output_objects = detections
                total_unique = len(detections)

            annotated = draw_detections(frame, output_objects)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            video_slot.image(annotated, channels="BGR", width="stretch")
            fps_metric.metric("FPS", f"{fps:.1f}")
            active_metric.metric("Active Objects", str(len(output_objects)))
            total_metric.metric("Total Unique", str(total_unique))

            if enable_tracking and tracker.total_counts:
                summary = " | ".join(
                    f"**{label}**: {count}" for label, count in tracker.total_counts.items()
                )
                counts_slot.markdown(f"Unique counts — {summary}")
    except RuntimeError as exc:
        st.error(str(exc))
    finally:
        # Always free the webcam when toggled off or interrupted.
        webcam.release()


if __name__ == "__main__":
    main()
