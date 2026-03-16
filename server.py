"""
AI Smart Surveillance — Flask Backend
--------------------------------------
Streams live MJPEG from webcam + YOLO detections.
Broadcasts detection events via SSE to the dashboard.

Run:
    pip install flask flask-cors ultralytics easyocr opencv-python pygame
    python server.py
"""

import cv2
import re
import time
import json
import threading
from datetime import datetime
from flask import Flask, Response, stream_with_context
from flask_cors import CORS
from ultralytics import YOLO
import easyocr
import pygame
import os

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
BLACKLIST_FILE   = "blacklist.txt"
LOG_FILE         = "vehicle_log.txt"
SIREN_FILE       = "siren.wav"
VEHICLE_MODEL    = "yolov8n.pt"
PLATE_MODEL      = "runs/detect/train/weights/best.pt"
ALERT_COOLDOWN   = 5          # seconds between siren triggers
VEHICLE_CLASSES  = {"car", "bus", "truck", "motorcycle"}
MJPEG_QUALITY    = 80         # JPEG quality 1-100

# ──────────────────────────────────────────────
# FLASK APP
# ──────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ──────────────────────────────────────────────
# SHARED STATE (thread-safe via lock)
# ──────────────────────────────────────────────
state_lock   = threading.Lock()
latest_frame = None           # JPEG bytes
event_queue  = []             # SSE events waiting to be sent
sse_clients  = []             # active SSE connections
stats = {
    "vehicles": 0,
    "alerts":   0,
    "critical": 0,
}
logged_plates = set()
last_alert_time = 0

# ──────────────────────────────────────────────
# SOUND (optional — skip if no siren.wav)
# ──────────────────────────────────────────────
sound_enabled = False
try:
    pygame.mixer.init()
    if os.path.exists(SIREN_FILE):
        siren_sound = pygame.mixer.Sound(SIREN_FILE)
        sound_enabled = True
except Exception:
    pass

def play_siren():
    global last_alert_time
    if sound_enabled and (time.time() - last_alert_time) > ALERT_COOLDOWN:
        siren_sound.play()
        last_alert_time = time.time()

# ──────────────────────────────────────────────
# BLACKLIST
# ──────────────────────────────────────────────
blacklist = set()
if os.path.exists(BLACKLIST_FILE):
    with open(BLACKLIST_FILE) as f:
        blacklist = {line.strip().upper() for line in f if line.strip()}

# ──────────────────────────────────────────────
# SSE BROADCAST
# ──────────────────────────────────────────────
def broadcast(event_type: str, data: dict):
    """Push an SSE event to all connected dashboard clients."""
    payload = f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
    with state_lock:
        dead = []
        for q in sse_clients:
            try:
                q.append(payload)
            except Exception:
                dead.append(q)
        for d in dead:
            sse_clients.remove(d)

# ──────────────────────────────────────────────
# DETECTION THREAD
# ──────────────────────────────────────────────
def detection_loop():
    global latest_frame, stats, logged_plates

    # Load models
    vehicle_model = YOLO(VEHICLE_MODEL)

    plate_model = None
    if os.path.exists(PLATE_MODEL):
        plate_model = YOLO(PLATE_MODEL)
    else:
        print(f"[WARN] Plate model not found at {PLATE_MODEL} — plate detection disabled.")

    reader = easyocr.Reader(['en'], gpu=False, verbose=False)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    print("[INFO] Camera opened. Starting detection loop...")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        annotated = frame.copy()
        h_frame, w_frame = frame.shape[:2]

        # ── Vehicle detection ──
        v_results = vehicle_model(frame, verbose=False)

        for result in v_results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls   = int(box.cls[0])
                label = vehicle_model.names[cls]

                if label not in VEHICLE_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # ── Draw vehicle box ──
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

                plate_text  = ""
                conf_pct    = round(float(box.conf[0]) * 100, 1)
                vehicle_crop = frame[y1:y2, x1:x2]

                # ── Plate detection ──
                if plate_model is not None and vehicle_crop.size > 0:
                    p_results = plate_model(vehicle_crop, verbose=False)
                    for plate in p_results:
                        if plate.boxes is None:
                            continue
                        for pbox in plate.boxes:
                            px1, py1, px2, py2 = map(int, pbox.xyxy[0])
                            plate_crop = vehicle_crop[py1:py2, px1:px2]
                            if plate_crop.size == 0:
                                continue

                            # Preprocess
                            gray  = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                            gray  = cv2.resize(gray, None, fx=2, fy=2)
                            blur  = cv2.GaussianBlur(gray, (5, 5), 0)
                            thresh = cv2.threshold(
                                blur, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU
                            )[1]

                            detections = reader.readtext(thresh, detail=0)
                            for text in detections:
                                text = text.replace(" ", "").upper()
                                if 6 <= len(text) <= 12 and re.match(r"^[A-Z0-9]+$", text):
                                    plate_text = text
                                    break

                            # Draw plate box on annotated frame
                            cv2.rectangle(annotated,
                                          (x1 + px1, y1 + py1),
                                          (x1 + px2, y1 + py2),
                                          (255, 0, 0), 1)

                # ── Annotate plate text ──
                is_blacklisted = plate_text in blacklist

                if plate_text == "":
                    cv2.putText(annotated, "Detecting...",
                                (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (0, 255, 255), 2)
                else:
                    color = (0, 0, 255) if is_blacklisted else (0, 255, 0)
                    # Plate label background
                    (tw, th), _ = cv2.getTextSize(plate_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                    cv2.rectangle(annotated,
                                  (x1, y1 - 26), (x1 + tw + 8, y1), color, -1)
                    cv2.putText(annotated, plate_text,
                                (x1 + 4, y1 - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                # ── Blacklist banner ──
                if is_blacklisted:
                    cv2.rectangle(annotated, (0, 0), (w_frame, 60), (0, 0, 200), -1)
                    cv2.putText(annotated, f"BLACKLISTED: {plate_text}",
                                (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
                    play_siren()

                    with state_lock:
                        stats["alerts"]   += 1
                        stats["critical"] += 1

                    broadcast("alert", {
                        "type":      "critical",
                        "emoji":     "🚨",
                        "label":     "BLACKLISTED VEHICLE DETECTED",
                        "detail":    f"Plate: {plate_text} | Auto-alert dispatched",
                        "badge":     "badge-red",
                        "badgeText": "CRITICAL",
                        "plate":     plate_text
                    })

                # ── Vehicle log ──
                if plate_text and plate_text not in logged_plates:
                    logged_plates.add(plate_text)
                    ts = datetime.now().strftime("%H:%M:%S")
                    with open(LOG_FILE, "a") as f:
                        f.write(f"{plate_text}   {ts}\n")

                # ── Broadcast detection ──
                if plate_text:
                    with state_lock:
                        stats["vehicles"] += 1
                        stats_snap = dict(stats)

                    broadcast("detection", {
                        "type":   "Vehicle",
                        "plate":  plate_text,
                        "status": "blacklisted" if is_blacklisted else "normal",
                        "conf":   conf_pct,
                        "time":   datetime.now().strftime("%H:%M")
                    })
                    broadcast("stats", stats_snap)

        # ── Timestamp watermark ──
        ts_text = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        cv2.putText(annotated, ts_text,
                    (8, h_frame - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 212, 255), 1)

        # ── Encode to JPEG and store ──
        ret2, jpeg = cv2.imencode(
            ".jpg", annotated,
            [int(cv2.IMWRITE_JPEG_QUALITY), MJPEG_QUALITY]
        )
        if ret2:
            with state_lock:
                latest_frame = jpeg.tobytes()

    cap.release()


# ──────────────────────────────────────────────
# FLASK ROUTES
# ──────────────────────────────────────────────

@app.route("/video_feed")
def video_feed():
    """MJPEG stream endpoint."""
    def generate():
        while True:
            with state_lock:
                frame = latest_frame
            if frame:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" +
                    frame + b"\r\n"
                )
            time.sleep(0.033)   # ~30 fps cap

    return Response(
        stream_with_context(generate()),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/events")
def events():
    """Server-Sent Events endpoint for detection data."""
    client_queue = []
    with state_lock:
        sse_clients.append(client_queue)

    def generate():
        # Send initial stats
        with state_lock:
            snap = dict(stats)
        yield f"event: stats\ndata: {json.dumps(snap)}\n\n"

        while True:
            msgs = []
            with state_lock:
                if client_queue:
                    msgs = list(client_queue)
                    client_queue.clear()
            for m in msgs:
                yield m
            time.sleep(0.1)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":   "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.route("/stats")
def get_stats():
    with state_lock:
        return json.dumps(stats), 200, {"Content-Type": "application/json"}


@app.route("/")
def index():
    return "<p>Surveillance backend running. Open dashboard.html in your browser.</p>"


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    t = threading.Thread(target=detection_loop, daemon=True)
    t.start()
    print("[INFO] Backend started. Open dashboard.html in your browser.")
    print("[INFO] MJPEG feed  : http://localhost:5050/video_feed")
    print("[INFO] SSE events  : http://localhost:5050/events")
    app.run(host="0.0.0.0", port=5050, threaded=True)
