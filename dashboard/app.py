"""Minimal Streamlit frontend for EdgeVision (local + Streamlit Cloud ready).

Run locally:
    .venv/bin/streamlit run dashboard/app.py
"""

import platform
import sys
import threading
import time
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
import torch
from streamlit_webrtc import WebRtcMode, webrtc_streamer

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

# Public Google STUN server helps WebRTC connect across home/cloud networks.
RTC_CONFIG = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}


@st.cache_resource
def get_detector(model_path: str, device: str) -> ObjectDetector:
    """Load the YOLO model once and reuse it across Streamlit reruns."""
    return ObjectDetector(model_path=model_path, device=device)


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray | None:
    """Convert uploaded image bytes into an OpenCV BGR array."""
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def render_single_frame(
    frame: np.ndarray,
    detector: ObjectDetector,
    col_metrics: tuple,
) -> None:
    """Run detection on one still frame and display annotated result + metrics."""
    start = time.perf_counter()
    detections = detector.detect(frame)
    latency_ms = (time.perf_counter() - start) * 1000.0
    annotated = draw_detections(frame, detections)

    fps_metric, active_metric, total_metric, device_metric = col_metrics
    fps_metric.metric("Inference", f"{latency_ms:.1f} ms")
    active_metric.metric("Objects", str(len(detections)))
    counts: dict[str, int] = {}
    for det in detections:
        counts[det["label"]] = counts.get(det["label"], 0) + 1
    total_metric.metric("Classes", str(len(counts)))
    device_metric.metric("Device", detector.device.upper())

    st.image(annotated, channels="BGR", width="stretch")
    if counts:
        summary = " | ".join(f"**{label}**: {count}" for label, count in counts.items())
        st.markdown(f"Detected — {summary}")
    else:
        st.info("No objects detected above the current confidence threshold.")


def make_live_callback(
    detector: ObjectDetector,
    confidence: float,
    enable_tracking: bool,
    imgsz: int,
    detect_every: int,
    iou_threshold: float,
    max_missed: int,
):
    """Create a thread-safe WebRTC callback for smooth real-time detection.

    Runs YOLO every `detect_every` frames and reuses the latest tracked boxes
    on in-between frames so video stays smooth even on a slow cloud CPU.
    """
    lock = threading.Lock()
    tracker = ObjectTracker(iou_threshold=iou_threshold, max_missed=max_missed)
    state = {
        "prev_time": time.perf_counter(),
        "frame_count": 0,
        "last_objects": [],
        "last_total_label": "Tracking: OFF" if not enable_tracking else "Total: 0",
        "last_infer_ms": 0.0,
    }

    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        bgr = frame.to_ndarray(format="bgr24")
        with lock:
            state["frame_count"] += 1
            should_detect = (
                state["frame_count"] == 1 or state["frame_count"] % detect_every == 0
            )
            if should_detect:
                t0 = time.perf_counter()
                detector.confidence = confidence
                detections = detector.detect(bgr, imgsz=imgsz)
                state["last_infer_ms"] = (time.perf_counter() - t0) * 1000.0

                if enable_tracking:
                    state["last_objects"] = tracker.update(detections)
                    state["last_total_label"] = f"Total: {tracker.total_unique_objects}"
                else:
                    state["last_objects"] = detections
                    state["last_total_label"] = "Tracking: OFF"

            output_objects = state["last_objects"]
            total_label = state["last_total_label"]
            infer_ms = state["last_infer_ms"]

            annotated = draw_detections(bgr, output_objects)

            now = time.perf_counter()
            fps = 1.0 / max(now - state["prev_time"], 1e-6)
            state["prev_time"] = now

        cv2.putText(
            annotated,
            f"FPS: {fps:.1f} | Infer: {infer_ms:.0f}ms | Active: {len(output_objects)} | {total_label}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 0),
            2,
        )
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    return video_frame_callback


def main() -> None:
    st.set_page_config(page_title="EdgeVision", layout="wide")
    st.title("EdgeVision")
    st.caption("Real-time object detection & tracking powered by YOLO + OpenCV")

    config = load_config(str(PROJECT_ROOT / "configs" / "config.yaml"))
    cam_cfg = config["camera"]
    model_cfg = config["model"]
    track_cfg = config["tracking"]
    model_path = str(PROJECT_ROOT / model_cfg["path"])

    # Show only devices actually supported on this host.
    device_options = ["auto", "cpu"]
    if torch.backends.mps.is_available():
        device_options.insert(1, "mps")

    # Hide Local Webcam on cloud Linux containers that have no /dev/video0 device.
    has_local_camera = platform.system() != "Linux" or Path("/dev/video0").exists()
    input_modes = ["Live Camera", "Upload Image"]
    if has_local_camera:
        input_modes.append("Local Webcam")

    # Sidebar controls
    st.sidebar.header("Controls")
    mode = st.sidebar.radio(
        "Input Mode",
        input_modes,
        index=0,
        help="Live Camera streams your browser webcam in real time via WebRTC "
        "(works on Streamlit Cloud). Upload Image runs on a single photo.",
    )
    if not has_local_camera:
        st.sidebar.caption("Local Webcam hidden: no camera device on this cloud server.")

    device = st.sidebar.selectbox("Device", device_options, index=0)
    confidence = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=0.95,
        value=float(model_cfg["confidence"]),
        step=0.05,
    )

    if mode == "Live Camera":
        enable_tracking = st.sidebar.checkbox("Enable Object Tracking", value=True)
        # Smaller input size + frame skipping keeps video smooth on cloud CPUs.
        is_cpu = device == "cpu" or not torch.backends.mps.is_available()
        imgsz = st.sidebar.selectbox("Inference Size", [256, 320, 480, 640], index=1 if is_cpu else 2)
        detect_every = st.sidebar.slider(
            "Detect Every N Frames",
            min_value=1,
            max_value=5,
            value=3 if is_cpu else 1,
            help="Higher = smoother video on slow CPUs (reuses last boxes on skipped frames).",
        )

        detector = get_detector(model_path, device)
        st.info(
            "Click **START** below and allow camera access to run continuous "
            "real-time detection and tracking."
        )
        st.caption(
            f"Running on **{detector.device.upper()}** · Inference size: **{imgsz}px** · "
            f"Detect every **{detect_every}** frame(s)"
        )

        callback = make_live_callback(
            detector=detector,
            confidence=confidence,
            enable_tracking=enable_tracking,
            imgsz=imgsz,
            detect_every=detect_every,
            iou_threshold=track_cfg["iou_threshold"],
            max_missed=track_cfg["max_missed"],
        )
        webrtc_streamer(
            key="edgevision-live",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIG,
            # Request 640x480 @ ~15 FPS so browsers don't push heavy 1080p streams to CPU servers.
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 640},
                    "height": {"ideal": 480},
                    "frameRate": {"ideal": 15, "max": 20},
                },
                "audio": False,
            },
            video_frame_callback=callback,
            async_processing=True,
            video_receiver_size=1,
        )
        return

    col_metrics = tuple(col.empty() for col in st.columns(4))
    fps_metric, active_metric, total_metric, device_metric = col_metrics

    if mode == "Upload Image":
        uploaded = st.file_uploader(
            "Upload an image to detect objects",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is None:
            fps_metric.metric("Inference", "—")
            active_metric.metric("Objects", "0")
            total_metric.metric("Classes", "0")
            device_metric.metric("Device", device.upper())
            st.info("Upload an image above to run YOLO object detection.")
            return

        frame = decode_uploaded_image(uploaded.getvalue())
        if frame is None:
            st.error("Could not decode the uploaded image.")
            return

        detector = get_detector(model_path, device)
        detector.confidence = confidence
        render_single_frame(frame, detector, col_metrics)
        return

    # Local Webcam mode (for running directly on macOS / Linux edge devices)
    res_label = st.sidebar.selectbox("Resolution", list(RESOLUTIONS.keys()), index=1)
    enable_tracking = st.sidebar.checkbox("Enable Object Tracking", value=True)
    running = st.sidebar.toggle("Start Camera", value=False)

    video_slot = st.empty()
    counts_slot = st.empty()

    if not running:
        fps_metric.metric("FPS", "0.0")
        active_metric.metric("Active Objects", "0")
        total_metric.metric("Total Unique", "0")
        device_metric.metric("Device", device.upper())
        video_slot.info(
            "Toggle **Start Camera** in the sidebar (works only when running locally "
            "with a connected webcam)."
        )
        return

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
