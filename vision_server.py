"""
VisionSentinel — Flask Backend
================================
Integrates:
  • YOLOv8 tracking (person + vehicle detection)
  • Vehicle / people counting across a virtual line
  • OpenCV LBPH face recognition (optional — needs face_model.yml)
  • Alarm sound on unknown-person detection (optional — needs alarm.wav)
  • MJPEG stream  → /vision_feed
  • SSE metrics   → /vision_events
  • Stats JSON    → /vision_stats

Run:
    pip install flask flask-cors ultralytics opencv-python pygame numpy
    python vision_server.py
"""

import cv2
import re
import os
import time
import json
import threading
import numpy as np
from datetime import datetime
from flask import Flask, Response, jsonify, stream_with_context
from flask_cors import CORS
from ultralytics import YOLO
import pygame

# ══════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════
ALARM_FILE      = "alarm.wav"
FACE_CASCADE_F  = "haarcascade_frontalface_default.xml"
FACE_MODEL_F    = "face_model.yml"
FACE_LABELS_F   = "face_labels.npy"
YOLO_MODEL      = "yolov8n.pt"
ALERT_COOLDOWN  = 5        # seconds between alarms
MJPEG_QUALITY   = 80
LINE_Y_RATIO    = 0.55     # counting line at 55% of frame height
VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle", "van"}

# ══════════════════════════════════════════════
# FLASK
# ══════════════════════════════════════════════
app = Flask(__name__)
CORS(app)

# ══════════════════════════════════════════════
# SHARED STATE
# ══════════════════════════════════════════════
lock          = threading.Lock()
latest_frame  = None        # JPEG bytes for MJPEG
sse_clients   = []

stats = {
    "people_in_frame": 0,
    "vehicles_in_frame": 0,
    "people_crossed": 0,
    "vehicles_crossed": 0,
    "unknown_alerts": 0,
    "faces_recognised": 0,
    "density": "LOW",
    "density_ratio": 0.0,
    "uptime_s": 0,
    "fps": 0.0,
}

# Per-frame detection list for overlay (sent via SSE)
detections_list = []    # [{"id":int,"label":str,"bbox":[x1,y1,x2,y2],"name":str|None}]

last_alert_time = 0.0
start_time      = time.time()

# ══════════════════════════════════════════════
# SOUND
# ══════════════════════════════════════════════
alarm_sound   = None
sound_enabled = False
try:
    pygame.mixer.init()
    if os.path.exists(ALARM_FILE):
        alarm_sound   = pygame.mixer.Sound(ALARM_FILE)
        sound_enabled = True
        print(f"[SOUND] Alarm loaded: {ALARM_FILE}")
    else:
        print(f"[SOUND] {ALARM_FILE} not found — audio disabled.")
except Exception as e:
    print(f"[SOUND] pygame init failed: {e}")

def play_alarm():
    global last_alert_time
    if sound_enabled and alarm_sound and (time.time() - last_alert_time) > ALERT_COOLDOWN:
        alarm_sound.play()
        last_alert_time = time.time()

# ══════════════════════════════════════════════
# FACE RECOGNITION (optional)
# ══════════════════════════════════════════════
face_enabled   = False
face_cascade   = None
face_recognizer = None
face_labels    = {}

def load_face_recognition():
    global face_enabled, face_cascade, face_recognizer, face_labels
    try:
        # OpenCV face cascade
        cascade_path = FACE_CASCADE_F
        if not os.path.exists(cascade_path):
            # Try OpenCV data directory
            cv_data = cv2.data.haarcascades if hasattr(cv2, 'data') else ""
            cascade_path = os.path.join(cv_data, "haarcascade_frontalface_default.xml")
        if not os.path.exists(cascade_path):
            print("[FACE] haarcascade_frontalface_default.xml not found — face detection disabled.")
            return
        face_cascade = cv2.CascadeClassifier(cascade_path)

        if os.path.exists(FACE_MODEL_F) and os.path.exists(FACE_LABELS_F):
            face_recognizer = cv2.face.LBPHFaceRecognizer_create()
            face_recognizer.read(FACE_MODEL_F)
            face_labels = np.load(FACE_LABELS_F, allow_pickle=True).item()
            face_enabled = True
            print(f"[FACE] Recognition loaded — {len(face_labels)} known identities.")
        else:
            # Cascade loaded but no trained model — still detect faces, label unknown
            face_enabled = True
            print("[FACE] No trained model found — faces detected but all labelled Unknown.")
    except Exception as e:
        print(f"[FACE] Load error: {e}")

# ══════════════════════════════════════════════
# YOLO MODEL
# ══════════════════════════════════════════════
_yolo_model = None
_yolo_lock  = threading.Lock()

def get_model():
    global _yolo_model
    with _yolo_lock:
        if _yolo_model is None:
            print("[MODEL] Loading YOLOv8…")
            _yolo_model = YOLO(YOLO_MODEL)
            print("[MODEL] YOLOv8 ready.")
    return _yolo_model

# ══════════════════════════════════════════════
# SSE BROADCAST
# ══════════════════════════════════════════════
def broadcast(event_type: str, data: dict):
    payload = f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
    with lock:
        dead = []
        for q in sse_clients:
            try:
                q.append(payload)
            except Exception:
                dead.append(q)
        for d in dead:
            sse_clients.remove(d)

# ══════════════════════════════════════════════
# DRAW HELPERS
# ══════════════════════════════════════════════
COLORS = {
    "person":  (56,  189, 248),   # sky blue
    "vehicle": (74,  222, 128),   # green
    "face_ok": (168, 85,  247),   # purple
    "unknown": (248, 113, 113),   # red
}

def draw_box(frame, x1, y1, x2, y2, color, label_text=None):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    # Corner accents
    clen = max(8, min(18, (x2-x1)//5, (y2-y1)//5))
    for cx_, cy_, sx, sy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (cx_, cy_), (cx_+sx*clen, cy_), color, 2)
        cv2.line(frame, (cx_, cy_), (cx_, cy_+sy*clen), color, 2)
    if label_text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), bl = cv2.getTextSize(label_text, font, 0.55, 1)
        lx1, ly1 = max(0, x1), max(0, y1 - th - 8)
        cv2.rectangle(frame, (lx1, ly1), (lx1+tw+8, ly1+th+6), color, -1)
        cv2.putText(frame, label_text, (lx1+4, ly1+th+2),
                    font, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

# ══════════════════════════════════════════════
# MAIN DETECTION LOOP
# ══════════════════════════════════════════════
def camera_loop():
    global latest_frame, stats, detections_list, last_alert_time

    model = get_model()
    load_face_recognition()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[CAM] Cannot open webcam — stream unavailable.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("[CAM] Webcam open. Detection loop running.")

    # Counting state
    object_positions = {}   # track_id → last center_y
    counted_ids      = set()
    vehicle_crossed  = 0
    people_crossed   = 0

    fps_counter = 0
    fps_timer   = time.time()
    fps_val     = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        h, w = frame.shape[:2]
        line_y = int(h * LINE_Y_RATIO)

        annotated = frame.copy()

        # ── FPS calc ──
        fps_counter += 1
        elapsed = time.time() - fps_timer
        if elapsed >= 1.0:
            fps_val     = round(fps_counter / elapsed, 1)
            fps_counter = 0
            fps_timer   = time.time()

        # ── YOLO tracking ──
        try:
            results = model.track(frame, persist=True, verbose=False, conf=0.35)
        except Exception as e:
            print(f"[CAM] YOLO error: {e}")
            continue

        people_in_frame   = 0
        vehicles_in_frame = 0
        frame_detections  = []
        unknown_alert_now = False

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls      = int(box.cls[0])
                label    = model.names[cls]
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                x1,y1 = max(0,x1), max(0,y1)
                x2,y2 = min(w,x2), min(h,y2)

                center_x = (x1+x2)//2
                center_y = (y1+y2)//2

                track_id = int(box.id[0]) if box.id is not None else None
                is_person  = label == "person"
                is_vehicle = label in VEHICLE_CLASSES

                if not (is_person or is_vehicle):
                    continue

                if is_person:   people_in_frame   += 1
                if is_vehicle:  vehicles_in_frame += 1

                # ── Counting line ──
                if track_id is not None:
                    if track_id in object_positions:
                        prev_y = object_positions[track_id]
                        if prev_y < line_y <= center_y and track_id not in counted_ids:
                            counted_ids.add(track_id)
                            if is_person:   people_crossed  += 1
                            if is_vehicle:  vehicle_crossed += 1
                    object_positions[track_id] = center_y

                # ── Draw vehicle/person box ──
                color     = COLORS["person"] if is_person else COLORS["vehicle"]
                label_str = f"{'P' if is_person else 'V'}{':'+str(track_id) if track_id else ''}"
                draw_box(annotated, x1, y1, x2, y2, color, label_str)

                face_name = None

                # ── Face recognition on person crops ──
                if is_person and face_enabled and face_cascade is not None:
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0:
                        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                        faces = face_cascade.detectMultiScale(gray_crop, 1.3, 5)
                        for (fx, fy, fw, fh) in faces:
                            face_roi = gray_crop[fy:fy+fh, fx:fx+fw]
                            name = "Unknown"
                            fc   = COLORS["unknown"]

                            if face_recognizer is not None:
                                try:
                                    fid, confidence = face_recognizer.predict(face_roi)
                                    if confidence < 80:
                                        name = face_labels.get(fid, "Unknown")
                                        fc   = COLORS["face_ok"]
                                except Exception:
                                    pass

                            # Draw face rectangle
                            abs_fx1, abs_fy1 = x1+fx, y1+fy
                            abs_fx2, abs_fy2 = abs_fx1+fw, abs_fy1+fh
                            cv2.rectangle(annotated,
                                          (abs_fx1, abs_fy1),
                                          (abs_fx2, abs_fy2), fc, 2)
                            font = cv2.FONT_HERSHEY_SIMPLEX
                            cv2.putText(annotated, name,
                                        (abs_fx1, abs_fy1-8),
                                        font, 0.55, fc, 1, cv2.LINE_AA)
                            face_name = name

                            if name == "Unknown":
                                unknown_alert_now = True
                                with lock:
                                    stats["unknown_alerts"] += 1
                            else:
                                with lock:
                                    stats["faces_recognised"] += 1

                frame_detections.append({
                    "id":    track_id,
                    "label": label,
                    "bbox":  [x1, y1, x2, y2],
                    "name":  face_name
                })

        # ── Unknown person banner ──
        if unknown_alert_now:
            cv2.rectangle(annotated, (0, 0), (w, 52), (0, 0, 180), -1)
            cv2.putText(annotated, "  UNKNOWN PERSON DETECTED — ALERT",
                        (12, 36), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 255, 255), 2, cv2.LINE_AA)
            play_alarm()

        # ── Counting line ──
        cv2.line(annotated, (0, line_y), (w, line_y), (0, 80, 255), 2)
        cv2.putText(annotated, "COUNTING LINE",
                    (8, line_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 80, 255), 1)

        # ── HUD counters ──
        font = cv2.FONT_HERSHEY_SIMPLEX
        hud = [
            (f"PEOPLE  IN FRAME: {people_in_frame}",   (56,  189, 248)),
            (f"VEHICLES IN FRAME: {vehicles_in_frame}", (74,  222, 128)),
            (f"PEOPLE  CROSSED:  {people_crossed}",     (56,  189, 248)),
            (f"VEHICLES CROSSED: {vehicle_crossed}",    (74,  222, 128)),
            (f"FPS: {fps_val}",                         (148, 163, 184)),
        ]
        for i, (txt, col) in enumerate(hud):
            cv2.putText(annotated, txt,
                        (12, h - 12 - i*22),
                        font, 0.48, col, 1, cv2.LINE_AA)

        # ── Timestamp ──
        cv2.putText(annotated,
                    datetime.now().strftime("%Y-%m-%d  %H:%M:%S"),
                    (w - 210, h - 8),
                    font, 0.4, (100, 120, 140), 1, cv2.LINE_AA)

        # ── Density calc ──
        pixel_area    = w * h
        person_area   = sum(
            (d["bbox"][2]-d["bbox"][0]) * (d["bbox"][3]-d["bbox"][1])
            for d in frame_detections if d["label"] == "person"
        )
        density_ratio = round(person_area / max(pixel_area, 1), 4)
        density       = ("HIGH" if density_ratio > 0.15
                         else "MEDIUM" if density_ratio > 0.06
                         else "LOW")

        # ── Update stats ──
        with lock:
            stats["people_in_frame"]   = people_in_frame
            stats["vehicles_in_frame"] = vehicles_in_frame
            stats["people_crossed"]    = people_crossed
            stats["vehicles_crossed"]  = vehicle_crossed
            stats["density"]           = density
            stats["density_ratio"]     = density_ratio
            stats["uptime_s"]          = int(time.time() - start_time)
            stats["fps"]               = fps_val
            detections_list            = frame_detections

        # Broadcast SSE metrics every frame
        broadcast("metrics", {
            "people_in_frame":   people_in_frame,
            "vehicles_in_frame": vehicles_in_frame,
            "people_crossed":    people_crossed,
            "vehicles_crossed":  vehicle_crossed,
            "density":           density,
            "density_ratio":     density_ratio,
            "fps":               fps_val,
            "unknown_alert":     unknown_alert_now
        })

        # ── Encode MJPEG ──
        ok, jpeg = cv2.imencode(".jpg", annotated,
                                [int(cv2.IMWRITE_JPEG_QUALITY), MJPEG_QUALITY])
        if ok:
            with lock:
                latest_frame = jpeg.tobytes()

    cap.release()

# ══════════════════════════════════════════════
# FLASK ROUTES
# ══════════════════════════════════════════════

@app.route("/vision_feed")
def vision_feed():
    """MJPEG live stream with all overlays."""
    def generate():
        while True:
            with lock:
                frame = latest_frame
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + frame + b"\r\n")
            time.sleep(0.033)
    return Response(stream_with_context(generate()),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/vision_events")
def vision_events():
    """SSE stream — real-time metrics pushed to dashboard."""
    q = []
    with lock:
        sse_clients.append(q)

    def generate():
        # Send current stats immediately on connect
        with lock:
            snap = dict(stats)
        yield f"event: metrics\ndata: {json.dumps(snap)}\n\n"
        while True:
            msgs = []
            with lock:
                if q:
                    msgs = list(q)
                    q.clear()
            for m in msgs:
                yield m
            time.sleep(0.08)

    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})


@app.route("/vision_stats")
def vision_stats():
    with lock:
        return jsonify(dict(stats))


@app.route("/vision_detections")
def vision_detections():
    with lock:
        return jsonify(list(detections_list))


@app.route("/")
def index():
    return jsonify({
        "status": "running",
        "endpoints": ["/vision_feed", "/vision_events",
                      "/vision_stats", "/vision_detections"]
    })


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 58)
    print("  VisionSentinel — Backend")
    print("=" * 58)
    print(f"  Face recognition : {'ENABLED' if os.path.exists(FACE_MODEL_F) else 'DISABLED (no face_model.yml)'}")
    print(f"  Alarm sound      : {'ENABLED' if os.path.exists(ALARM_FILE) else 'DISABLED (no alarm.wav)'}")
    print()
    print("  MJPEG feed   : http://localhost:5051/vision_feed")
    print("  SSE events   : http://localhost:5051/vision_events")
    print("  Stats JSON   : http://localhost:5051/vision_stats")
    print("=" * 58)

    cam_thread = threading.Thread(target=camera_loop, daemon=True)
    cam_thread.start()

    app.run(host="0.0.0.0", port=5051, threaded=True, debug=False)
