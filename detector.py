import cv2
import numpy as np
from ultralytics import YOLO
import time

class CrowdAnomalyDetector:
    def __init__(self, source=0, baseline_frames=60):
        # source=0 uses webcam; pass a video path like "crowd.mp4" to test on recorded footage
        self.source = source
        self.model = YOLO("yolov8n.pt")  # auto-downloads lightweight model
        self.baseline_frames = baseline_frames
        self.frame_count = 0
        self.prev_positions = {}
        self.baseline_speeds = []
        self.baseline_mean = 2.0
        self.baseline_std = 1.5
        self.latest_status = {
            "people_count": 0,
            "avg_speed": 0.0,
            "anomaly_score": 0.0,
            "alert": False,
            "timestamp": ""
        }

    def process_frame(self, frame):
        self.frame_count += 1
        # Track only class 0 (person) using ByteTrack
        results = self.model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)
        boxes = results[0].boxes

        current_positions = {}
        speeds = []
        people_count = 0

        if boxes is not None and boxes.id is not None:
            ids = boxes.id.int().cpu().tolist()
            xyxy = boxes.xyxy.cpu().numpy()
            people_count = len(ids)

            for track_id, box in zip(ids, xyxy):
                x1, y1, x2, y2 = map(int, box)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                current_positions[track_id] = (cx, cy)

                speed = 0.0
                if track_id in self.prev_positions:
                    px, py = self.prev_positions[track_id]
                    speed = float(np.hypot(cx - px, cy - py))
                    speeds.append(speed)

                # Color box green normally; red if individual movement is unusually fast
                color = (0, 255, 0)
                if self.frame_count > self.baseline_frames and speed > self.baseline_mean + 2.5 * self.baseline_std:
                    color = (0, 0, 255)
                    cv2.putText(frame, "ANOMALY", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"ID:{track_id}", (x1, y2 + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        self.prev_positions = current_positions
        avg_speed = float(np.mean(speeds)) if speeds else 0.0

        # Phase 1: Build baseline from normal crowd movement
        if self.frame_count <= self.baseline_frames:
            if avg_speed > 0:
                self.baseline_speeds.append(avg_speed)
            if self.frame_count == self.baseline_frames and self.baseline_speeds:
                self.baseline_mean = float(np.mean(self.baseline_speeds))
                self.baseline_std = max(float(np.std(self.baseline_speeds)), 1.0)
            anomaly_score = 0.0
            is_alert = False
            status_text = f"CALIBRATING BASELINE ({self.frame_count}/{self.baseline_frames})"
            banner_color = (255, 165, 0)
        # Phase 2: Detect deviation (z-score scaled to 0-100)
        else:
            z_score = max(0.0, (avg_speed - self.baseline_mean) / self.baseline_std)
            anomaly_score = min(100.0, round(z_score * 25.0, 1))
            is_alert = anomaly_score >= 60.0
            status_text = "ALERT: ABNORMAL CROWD MOVEMENT" if is_alert else "NORMAL CROWD PATTERN"
            banner_color = (0, 0, 255) if is_alert else (0, 200, 0)

        # Overlay dashboard banner on frame
        cv2.rectangle(frame, (10, 10), (470, 95), (20, 20, 20), -1)
        cv2.putText(frame, status_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, banner_color, 2)
        cv2.putText(frame, f"People: {people_count} | Unusualness Score: {anomaly_score}/100",
                    (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        self.latest_status = {
            "people_count": people_count,
            "avg_speed": round(avg_speed, 2),
            "anomaly_score": anomaly_score,
            "alert": is_alert,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        return frame