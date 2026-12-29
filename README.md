# Multi-stream Spatial-Temporal Vision Analytics for Autonomous Crowd Anomaly Detection

A real-time, camera-adaptive crowd anomaly detection system built with **YOLOv8**, **ByteTrack**, **OpenCV**, and **FastAPI**. It tracks individuals across video frames, calibrates to each camera's normal movement baseline over the first 60 frames, and computes an explainable **Unusualness Score (0–100)** to flag abnormal crowd events such as sudden running, scattering, or rapid speed surges.

## Key Features
- **Person Detection & Tracking:** Uses YOLOv8 (`yolov8n.pt`) with ByteTrack for persistent bounding box IDs across frames.
- **Adaptive Baseline Calibration:** Automatically learns the camera-specific mean speed and standard deviation over the first **60 frames**.
- **Explainable Anomaly Scoring:** Computes a z-score normalized **Unusualness Score (0–100)**.
- **Real-Time Alerting:** Triggers a live red **`ANOMALY DETECTED`** status banner when the score reaches **60 or higher**.
- **Web Dashboard:** Streams annotated MJPEG video live via **FastAPI** and **Uvicorn**.

## Tech Stack
- **Language:** Python
- **Computer Vision:** OpenCV, Ultralytics YOLOv8, ByteTrack
- **Backend / UI:** FastAPI, Uvicorn
- **Computation:** NumPy

## Project Structure
```text
├── detector.py         # YOLOv8 + ByteTrack tracking, 60-frame baseline, z-score anomaly logic
├── app.py              # FastAPI web server and MJPEG video streaming dashboard
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
