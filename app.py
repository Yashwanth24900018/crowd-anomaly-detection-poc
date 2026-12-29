import cv2
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from detector import CrowdAnomalyDetector

app = FastAPI(title="Autonomous Crowd Anomaly Detection PoC")

# Replace 0 with "sample_crowd.mp4" if you want to demo with a video file
detector = CrowdAnomalyDetector(source=0, baseline_frames=60)
cap = cv2.VideoCapture(detector.source)

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop video file if it ends
            continue
        annotated = detector.process_frame(frame)
        _, buffer = cv2.imencode(".jpg", annotated)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/status")
def status():
    return JSONResponse(detector.latest_status)

@app.get("/", response_class=HTMLResponse)
def dashboard():
    return """
    <!DOCTYPE html>
    <html>
    <head>
      <title>Crowd Anomaly Detection PoC</title>
      <style>
        body { font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; text-align: center; padding: 20px; }
        .card { display: inline-block; background: #1e293b; padding: 15px 25px; margin: 10px; border-radius: 8px; }
        .alert { color: #ef4444; font-weight: bold; }
        .normal { color: #22c55e; font-weight: bold; }
        img { border: 3px solid #334155; border-radius: 8px; max-width: 90%; margin-top: 10px; }
      </style>
    </head>
    <body>
      <h2>Multi-Stream Spatial-Temporal Vision Analytics (PoC)</h2>
      <div>
        <div class="card">People: <span id="people">0</span></div>
        <div class="card">Unusualness Score: <span id="score">0</span>/100</div>
        <div class="card">Status: <span id="state" class="normal">Normal</span></div>
      </div>
      <img src="/video_feed" width="760" />
      <script>
        setInterval(async () => {
          const res = await fetch('/status');
          const d = await res.json();
          document.getElementById('people').innerText = d.people_count;
          document.getElementById('score').innerText = d.anomaly_score;
          const s = document.getElementById('state');
          s.innerText = d.alert ? 'ANOMALY DETECTED' : 'Normal';
          s.className = d.alert ? 'alert' : 'normal';
        }, 500);
      </script>
    </body>
    </html>
    """