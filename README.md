# EdgeVision

**Real-Time On-Device Object Detection & Tracking Pipeline**

EdgeVision is a lightweight, local-first computer vision project built incrementally for macOS (Apple Silicon) and future Linux edge deployment (Raspberry Pi / Jetson). All inference runs **100% locally** with zero cloud API dependencies.

## Current Status

- **Phase 1 — Real-Time Object Detection** (Done)
  - OpenCV webcam capture (`AVFoundation` on macOS)
  - Pretrained `yolo11n.pt` loaded via Ultralytics + PyTorch (supports Apple `mps` GPU & `cpu`)
  - Bounding boxes, class labels, confidence scores, and FPS overlay
- **Phase 2 — Object Tracking & Counting** (Done)
  - Minimal SORT-style IoU tracker implemented from scratch (`src/tracking/tracker.py`)
  - Persistent `#ID` tracking across frames and unique object counts per class
  - Track lifecycle management (`max_missed` expiry)
- **Streamlit Frontend** (Done)
  - Live webcam feed with bounding boxes & tracking IDs (`dashboard/app.py`)
  - Sidebar controls for camera toggle, device (`auto`/`mps`/`cpu`), resolution (`320x240`, `640x480`, `1280x720`), confidence threshold, and tracking toggle
  - Real-time FPS, active objects, total unique count, and per-class summary
- **Upcoming Phases (Pending):** Multithreaded camera pipeline, LiteRT export & INT8 quantization, pruning, Linux V4L2 backend, C++17 integration, reproducible benchmarking, and expanded README results.

## Architecture

```text
Webcam (OpenCV / AVFoundation)
          │
          ▼
  src/camera/camera.py       → open / read (frame, timestamp) / release
          │
          ▼
  src/detection/detector.py  → load yolo11n.pt once, detect objects, draw boxes
          │
          ▼
  src/tracking/tracker.py    → IoU matching, persistent track IDs, unique counts
          │
          ├──► src/pipeline/main.py   (OpenCV window CLI)
          └──► dashboard/app.py       (Streamlit web UI)
```

## Project Structure

```text
EdgeVision/
├── configs/config.yaml        # Camera, model, tracking, and display settings
├── dashboard/app.py           # Streamlit live dashboard
├── models/                    # Pretrained weights (yolo11n.pt downloaded automatically; gitignored)
├── src/
│   ├── camera/camera.py       # OpenCV webcam wrapper
│   ├── detection/detector.py  # YOLO detector + drawing helper
│   ├── tracking/tracker.py    # Minimal IoU object tracker
│   ├── pipeline/main.py       # CLI entry point
│   ├── optimization/          # Planned: LiteRT export, INT8 quantization, pruning
│   └── monitoring/            # Planned: CPU / RAM / latency monitoring
├── benchmark/                 # Planned: reproducible benchmark scripts & reports
├── scripts/                   # Planned: C++ build & Linux deployment scripts
├── tests/
│   ├── test_phase1.py
│   └── test_phase2.py
├── pyproject.toml
└── requirements.txt
```

## Quick Start (macOS)

```bash
# 1. Create and activate a Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit tests
pytest -v

# 4a. Run OpenCV webcam window (press 'q' to quit)
python -m src.pipeline.main

# 4b. Or launch the Streamlit web dashboard
streamlit run dashboard/app.py
```

*First run automatically downloads `yolo11n.pt` (~5.4 MB) into `models/`. Grant Camera permission to Terminal/VS Code in **System Settings → Privacy & Security → Camera** if prompted.*

## Deploy on Streamlit Community Cloud

`packages.txt` installs the Linux system libraries (`libgl1`, `libglib2.0-0`) required by OpenCV when installed alongside `ultralytics`.

1. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → choose `RajmangalmGupta/EdgeVision`, branch `main`, main file `dashboard/app.py`.
3. Under **Advanced settings**, select **Python 3.11**, then click **Deploy**.
4. In the deployed app, use **Live Camera** (real-time WebRTC streaming from your browser webcam) or **Upload Image**. On Streamlit Cloud's free CPU tier, keep **Inference Size** at `320` for smoother live FPS.

## Benchmarks

Reproducible cross-model (`FP32`, `LiteRT FP32`, `LiteRT INT8`, `Pruned`) and cross-resolution (`320x240`, `640x480`, `1280x720`) benchmarks will be added in Phase 7. No placeholder or fabricated numbers are reported.
