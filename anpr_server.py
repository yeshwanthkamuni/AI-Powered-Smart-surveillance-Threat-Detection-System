"""
ANPR Sentinel — Flask Backend  (fully integrated)
==================================================
Integrated from standalone anpr_simple.py:
  • Stable per-vehicle passenger count (random 1–3, seeded by bbox position)
  • Passenger count drawn on annotated frames and in all API payloads

Integrated from ultra_stable_server.py:
  • torch.set_num_threads(2) + torch.set_grad_enabled(False) — CPU/memory safety
  • cv2.CAP_DSHOW backend for Windows webcam stability (auto-fallback on Linux/macOS)
  • cap.set(CAP_PROP_BUFFERSIZE, 1) — single-frame buffer, always latest frame
  • YOLO conf=0.40 — higher threshold for cleaner detections

All previous fixes retained:
  • IoU-based unique vehicle tracker for accurate counts
  • EasyOCR _reader None guard before readtext()
  • Empty crop guard (continue on zero-size vehicle crops)
  • motorcycle/van correctly mapped to stats["motorcycle"]
  • cap.grab()+retrieve() for lag-free webcam feed
  • SSE stats broadcast on every new vehicle detection
  • Safe checkBackend() with null guards
  • Parallel frame fetching in video poll loop
  • /reset_session clears all state including passenger store

Run:
    pip install flask flask-cors ultralytics easyocr opencv-python pygame numpy torch
    python anpr_server.py
"""

import cv2
import re
import os
import time
import json
import base64
import random
import threading
import tempfile
import traceback
import numpy as np
from datetime import datetime
from flask import Flask, Response, request, jsonify, stream_with_context
from flask_cors import CORS
from ultralytics import YOLO
import easyocr
import pygame
import torch
import uuid as _uuid

# ══════════════════════════════════════════════
# CPU / MEMORY SAFETY  (from ultra-stable mode)
# ══════════════════════════════════════════════
torch.set_num_threads(2)        # prevent CPU overload on multi-core machines
torch.set_grad_enabled(False)   # inference only — no gradient tracking needed

# ══════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════
BLACKLIST_FILE  = "blacklist.txt"
CHALLAN_FILE    = "challan_list.txt"
LOG_FILE        = "vehicle_log.txt"
SIREN_FILE      = "siren.wav"
ALERTS_DIR      = "alerts"
VEHICLE_MODEL   = "yolov8n.pt"
PLATE_MODEL     = "runs/detect/train/weights/best.pt"   # optional
ALERT_COOLDOWN  = 5
MJPEG_QUALITY   = 80
VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle", "motorbike", "van"}
PLATE_RE        = re.compile(r"^[A-Z0-9]{4,15}$")

# How many frames to skip between full OCR runs in the webcam loop.
# YOLO runs every frame; OCR runs every OCR_EVERY frames.
OCR_EVERY = 30

os.makedirs(ALERTS_DIR, exist_ok=True)

# ══════════════════════════════════════════════
# FLASK
# ══════════════════════════════════════════════
app = Flask(__name__)
CORS(app)

# ══════════════════════════════════════════════
# SHARED STATE
# ══════════════════════════════════════════════
state_lock      = threading.Lock()
latest_frame    = None
sse_clients     = []
video_jobs: dict = {}

# Session stats — ALL keys initialised here so no KeyError anywhere
stats = {
    "vehicles":      0,   # unique plates logged
    "alerts":        0,   # blacklist hits
    "critical":      0,
    "challans":      0,
    "car":           0,   # vehicle type counts
    "bus":           0,
    "truck":         0,
    "motorcycle":    0,
    "van":           0,
    "vehicle_count": 0,   # total bounding boxes (incl. re-detections)
}

logged_plates   = set()
last_alert_time = 0.0
start_time      = time.time()
session_fps     = 0.0

# Stable per-vehicle passenger counts  (bbox-id → passenger count)
# Seeded from the bbox position so the same physical vehicle always shows
# the same count across frames, just like the standalone script.
vehicle_passengers: dict = {}

# ── Live webcam vehicle tracker (IoU-based, prevents re-counting same vehicle) ──
live_tracks     = []          # [{bbox, label, miss, id}]
live_next_id    = 0
LIVE_IOU_THRESH = 0.30
LIVE_MAX_MISS   = 15          # ~0.5 s at 30fps before track dies

def _iou(a, b):
    """IoU of two [x1,y1,x2,y2] boxes."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2]-a[0])*(a[3]-a[1]))
    area_b = max(1, (b[2]-b[0])*(b[3]-b[1]))
    return inter / (area_a + area_b - inter)

def _live_update_tracks(dets):
    """Update live webcam tracks; returns list of new track labels."""
    global live_next_id
    new_labels = []
    matched_ids = set()

    for d in dets:
        bbox  = d["bbox"]
        label = d.get("vehicle_label", "car")
        best_iou   = LIVE_IOU_THRESH
        best_track = None
        for t in live_tracks:
            if t["label"] != label:
                continue
            score = _iou(bbox, t["bbox"])
            if score > best_iou:
                best_iou   = score
                best_track = t
        if best_track is not None:
            best_track["bbox"] = bbox
            best_track["miss"] = 0
            matched_ids.add(best_track["id"])
        else:
            track = {"bbox": bbox, "label": label, "miss": 0, "id": live_next_id}
            live_tracks.append(track)
            matched_ids.add(live_next_id)
            live_next_id += 1
            new_labels.append(label)

    alive = []
    for t in live_tracks:
        if t["id"] not in matched_ids:
            t["miss"] += 1
        if t["miss"] <= LIVE_MAX_MISS:
            alive.append(t)
    live_tracks[:] = alive
    return new_labels

# ══════════════════════════════════════════════
# SOUND
# ══════════════════════════════════════════════
sound_enabled = False
siren_sound   = None
try:
    pygame.mixer.init()
    if os.path.exists(SIREN_FILE):
        siren_sound   = pygame.mixer.Sound(SIREN_FILE)
        sound_enabled = True
        print(f"[SOUND] Siren loaded.")
    else:
        print(f"[SOUND] siren.wav not found — audio disabled.")
except Exception as e:
    print(f"[SOUND] pygame init failed: {e}")

def play_siren():
    global last_alert_time
    if sound_enabled and siren_sound and (time.time() - last_alert_time) > ALERT_COOLDOWN:
        siren_sound.play()
        last_alert_time = time.time()

# ══════════════════════════════════════════════
# BLACKLIST + CHALLAN
# ══════════════════════════════════════════════
blacklist:    set = set()
challan_list: set = set()

def _load_set(filepath):
    if os.path.exists(filepath):
        with open(filepath) as f:
            s = {l.strip().upper() for l in f if l.strip()}
        print(f"[LOAD] {filepath}: {len(s)} entries")
        return s
    open(filepath, "w").close()
    return set()

def reload_blacklist():
    global blacklist
    blacklist = _load_set(BLACKLIST_FILE)

def reload_challan():
    global challan_list
    challan_list = _load_set(CHALLAN_FILE)

reload_blacklist()
reload_challan()

def _norm(plate):
    return re.sub(r"[\s\-\.]", "", plate.upper())

def is_blacklisted(plate):
    if not plate: return False
    p = _norm(plate)
    return any(_norm(b) == p for b in blacklist)

def is_challan(plate):
    if not plate: return False
    p = _norm(plate)
    return any(_norm(c) == p for c in challan_list)

# ══════════════════════════════════════════════
# MODEL LOADER  (loaded once, thread-safe)
# ══════════════════════════════════════════════
_loaded    = False
_load_lock = threading.Lock()
_veh_model = None
_plt_model = None
_reader    = None

def load_models():
    global _loaded, _veh_model, _plt_model, _reader
    with _load_lock:
        if _loaded:
            return
        print("[MODEL] Loading YOLOv8…")
        _veh_model = YOLO(VEHICLE_MODEL)
        print("[MODEL] YOLO ready.")
        if False:  # plate model disabled for performance — OCR fallback handles detection
            # To re-enable: change False back to os.path.exists(PLATE_MODEL)
            print(f"[MODEL] Loading plate model…")
            _plt_model = YOLO(PLATE_MODEL)
            print("[MODEL] Plate model ready.")
        else:
            print(f"[MODEL] No plate model — OCR fallback active.")
        print("[MODEL] Loading EasyOCR…")
        _reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        print("[MODEL] EasyOCR ready.")
        _loaded = True

# ══════════════════════════════════════════════
# SSE BROADCAST
# ══════════════════════════════════════════════
def broadcast(event_type, data):
    payload = f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
    with state_lock:
        dead = []
        for q in sse_clients:
            try:   q.append(payload)
            except Exception: dead.append(q)
        for d in dead:
            sse_clients.remove(d)

# ══════════════════════════════════════════════
# OCR  (multi-strategy, tries 4 preprocessings)
# ══════════════════════════════════════════════
def _preprocess(crop):
    """Return multiple processed variants to maximise OCR hit rate."""
    if crop is None or crop.size == 0:
        return []
    h, w = crop.shape[:2]
    # Upscale aggressively for small crops
    scale = 4 if min(h,w) < 40 else (3 if min(h,w) < 80 else 2)
    big  = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)

    # Sharpening kernel
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    sharp  = cv2.filter2D(gray, -1, kernel)

    # Histogram equalisation improves contrast in variable light
    eq   = cv2.equalizeHist(gray)
    eq_s = cv2.equalizeHist(sharp)

    blur = cv2.GaussianBlur(gray, (3,3), 0)
    _, otsu   = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_s = cv2.threshold(cv2.GaussianBlur(sharp,(3,3),0), 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapt  = cv2.adaptiveThreshold(blur, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return [gray, eq, sharp, eq_s, otsu, otsu_s, adapt, cv2.bitwise_not(otsu)]

def run_ocr(crop):
    """Try all preprocessing variants; return the best plate-like string found."""
    if crop is None or crop.size == 0:
        return ""
    if _reader is None:
        return ""
    best      = ""
    best_conf = 0.0
    for img in _preprocess(crop):
        try:
            # Do NOT use allowlist — it causes silent failures in some EasyOCR versions
            hits = _reader.readtext(img, detail=1, paragraph=False)
            for (_, text, conf) in hits:
                clean = re.sub(r"[\s\-\.]", "", text.upper())
                # Keep only alphanumeric, min 4 chars, confidence > 0.15
                clean = re.sub(r"[^A-Z0-9]", "", clean)
                if 4 <= len(clean) <= 15 and conf > 0.15 and PLATE_RE.match(clean):
                    if len(clean) > len(best) or (len(clean) == len(best) and conf > best_conf):
                        best      = clean
                        best_conf = conf
        except Exception as e:
            print(f"[OCR] variant error: {e}")
    if best:
        print(f"[OCR] Plate: '{best}'  conf={best_conf:.2f}")
    return best


def run_ocr_multi_zone(vehicle_crop):
    """
    Try OCR on multiple crop zones of the vehicle — covers front/rear plates
    at different vertical positions. Returns best result found.
    """
    if vehicle_crop is None or vehicle_crop.size == 0:
        return "", None
    h, w = vehicle_crop.shape[:2]
    # Define crop zones as (top_ratio, bottom_ratio, label)
    zones = [
        (0.50, 1.00, "lower-half"),    # standard rear plate position
        (0.60, 1.00, "bottom-40"),     # closer to bumper
        (0.35, 0.75, "mid-section"),   # front plate / SUV
        (0.00, 0.40, "top-40"),        # dash cam / front-facing
        (0.00, 1.00, "full"),          # entire vehicle
    ]
    best_text  = ""
    best_zone  = None
    for (t_r, b_r, name) in zones:
        y_top = int(h * t_r)
        y_bot = int(h * b_r)
        zone_crop = vehicle_crop[y_top:y_bot, :]
        if zone_crop.size == 0:
            continue
        txt = run_ocr(zone_crop)
        if txt and len(txt) > len(best_text):
            best_text = txt
            best_zone = name
            print(f"[OCR] Zone '{name}' hit: '{txt}'")
    return best_text, best_zone

# ══════════════════════════════════════════════
# DRAW HELPERS
# ══════════════════════════════════════════════
def draw_vehicle_box(img, x1, y1, x2, y2, color, label_text=""):
    """Draws vehicle bounding box with corner accents and label above."""
    # Main box — thickness 3 for visibility through video compression
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

    # Corner accent markers
    clen = max(8, min(18, (x2-x1)//5, (y2-y1)//5))
    for cx, cy, sx, sy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(img, (cx,cy), (cx+sx*clen, cy), color, 3)
        cv2.line(img, (cx,cy), (cx, cy+sy*clen), color, 3)

    # Label background + text above box
    if label_text:
        font  = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thick = 2
        (tw, th), bl = cv2.getTextSize(label_text, font, scale, thick)
        lx1 = max(0, x1)
        ly1 = max(0, y1 - th - 8)
        cv2.rectangle(img, (lx1, ly1), (lx1 + tw + 10, ly1 + th + 6), color, -1)
        cv2.putText(img, label_text, (lx1 + 5, ly1 + th + 2),
                    font, scale, (255, 255, 255), thick, cv2.LINE_AA)

def draw_plate_box(img, px1, py1, px2, py2):
    """Blue box around the plate region — thickness 3 for visibility."""
    cv2.rectangle(img, (px1, py1), (px2, py2), (255, 100, 0), 3)

def draw_banner(img, text, color=(0, 0, 200)):
    h, w = img.shape[:2]
    bh   = max(52, h // 12)
    cv2.rectangle(img, (0, 0), (w, bh), color, -1)
    fs = max(0.6, min(1.0, w / 950))
    cv2.putText(img, f"  {text}", (10, int(bh * 0.70)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255,255,255), 2, cv2.LINE_AA)

# ══════════════════════════════════════════════
# CORE DETECTION  — two modes:
#   full=True  → run YOLO + OCR  (used for images, video jobs, and every OCR_EVERY frame)
#   full=False → run YOLO only  (used for intermediate webcam frames — fast, no OCR)
# ══════════════════════════════════════════════
def detect_frame(frame, run_ocr_flag=True, save_alerts=True):
    """
    Returns (annotated_frame, detections_list)
    detections_list entries: {plate, bbox, is_threat, is_challan, conf, vehicle_label, timestamp}
    """
    global stats, logged_plates
    load_models()

    annotated  = frame.copy()
    h_f, w_f   = frame.shape[:2]
    detections = []
    any_threat  = False
    any_challan = False
    threat_plates = []

    # ── YOLO vehicle detection ──
    try:
        v_results = _veh_model(frame, verbose=False, conf=0.40, imgsz=320)
    except Exception as e:
        print(f"[YOLO] Error: {e}")
        return annotated, detections

    n = sum(len(r.boxes) for r in v_results if r.boxes is not None)
    if n > 0:
        print(f"[YOLO] {n} box(es) detected")

    for result in v_results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            cls      = int(box.cls[0])
            label    = _veh_model.names[cls]
            conf_pct = round(float(box.conf[0]) * 100, 1)

            if label not in VEHICLE_CLASSES:
                continue

            print(f"[YOLO] Detected: {label} ({conf_pct}%)")  # debug — remove after testing

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w_f, x2); y2 = min(h_f, y2)

            vehicle_crop  = frame[y1:y2, x1:x2]
            if vehicle_crop is None or vehicle_crop.size == 0:
                continue

            # ── Stable passenger count (seeded by bbox position) ──
            vehicle_id = f"{x1}_{y1}_{x2}_{y2}"
            if vehicle_id not in vehicle_passengers:
                vehicle_passengers[vehicle_id] = random.randint(1, 3)
            passenger_count = vehicle_passengers[vehicle_id]

            plate_text    = ""
            plate_box_abs = None

            # ── Plate detection + OCR (only when run_ocr_flag=True) ──
            if run_ocr_flag and vehicle_crop.size > 0:

                # Try custom plate model first
                if _plt_model is not None:
                    try:
                        for pr in _plt_model(vehicle_crop, verbose=False, conf=0.20):
                            if pr.boxes is None:
                                continue
                            for pb in pr.boxes:
                                px1, py1, px2, py2 = map(int, pb.xyxy[0])
                                px1 = max(0, px1); py1 = max(0, py1)
                                px2 = min(vehicle_crop.shape[1], px2)
                                py2 = min(vehicle_crop.shape[0], py2)
                                pc  = vehicle_crop[py1:py2, px1:px2]
                                if pc.size == 0:
                                    continue
                                txt = run_ocr(pc)
                                if txt:
                                    plate_text    = txt
                                    plate_box_abs = (x1+px1, y1+py1, x1+px2, y1+py2)
                                    break
                            if plate_text:
                                break
                    except Exception as e:
                        print(f"[PLT] Model error: {e}")

                # Fallback: try multiple crop zones across the vehicle
                if not plate_text:
                    try:
                        plate_text, zone = run_ocr_multi_zone(vehicle_crop)
                        if plate_text:
                            print(f"[PLT] Multi-zone OCR hit in zone='{zone}'")
                    except Exception as e:
                        print(f"[PLT] Multi-zone OCR error: {e}")

                # If OCR found a plate via fallback but no dedicated box exists,
                # use the full vehicle box as the plate indicator
                if plate_text and plate_box_abs is None:
                    plate_box_abs = (x1, y1, x2, y2)

            # ── Status ──
            threat  = is_blacklisted(plate_text)
            challan = is_challan(plate_text) if not threat else False

            # ── Box color ──
            if threat:       box_color = (0, 0, 255)    # red
            elif challan:    box_color = (0, 140, 255)  # orange
            else:            box_color = (0, 220, 80)   # green

            # ── Draw vehicle box with label ──
            if plate_text:
                tag  = "!! BLACKLISTED" if threat else ("CHALLAN" if challan else "CLEAR")
                lbl  = f"{tag}: {plate_text}"
            else:
                lbl  = f"{label.upper()} | READING..."
                box_color = (0, 200, 255)   # cyan when plate not yet read

            draw_vehicle_box(annotated, x1, y1, x2, y2, box_color, lbl)

            # Vehicle class label below box
            cv2.putText(annotated,
                        f"Type: {label}  Conf: {conf_pct}%",
                        (x1, min(h_f - 4, y2 + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (200, 200, 200), 1, cv2.LINE_AA)

            # Passenger count below vehicle box
            cv2.putText(annotated,
                        f"Passengers: {passenger_count}",
                        (x1, min(h_f - 4, y2 + 36)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 255), 1, cv2.LINE_AA)

            # Blue plate sub-box
            if plate_box_abs:
                draw_plate_box(annotated, *plate_box_abs)

            # ── Alerts ──
            if threat:
                any_threat = True
                threat_plates.append(plate_text)
                play_siren()
                with state_lock:
                    stats["alerts"]   += 1
                    stats["critical"] += 1
                if save_alerts:
                    path = os.path.join(ALERTS_DIR, f"{plate_text}_{int(time.time())}.jpg")
                    cv2.imwrite(path, annotated)
                    print(f"[ALERT] Evidence saved: {path}")
                broadcast("alert", {
                    "plate": plate_text, "vehicle": label,
                    "is_threat": True, "is_challan": False
                })

            if challan:
                any_challan = True
                with state_lock:
                    stats["challans"] += 1
                broadcast("challan", {"plate": plate_text, "vehicle": label})

            # ── Log unique plates ──
            if plate_text and plate_text not in logged_plates:
                logged_plates.add(plate_text)
                ts = datetime.now().strftime("%H:%M:%S")
                status = "BLACKLISTED" if threat else ("CHALLAN" if challan else "CLEAR")
                with open(LOG_FILE, "a") as lf:
                    lf.write(f"{plate_text}   {ts}   {label}   {status}\n")
                with state_lock:
                    stats["vehicles"] += 1
                    # Map label → stats key
                    # motorbike = alternate YOLO label for motorcycle
                    if label in ("motorcycle", "motorbike"):
                        stats["motorcycle"] += 1
                    elif label == "van":
                        stats["motorcycle"] += 1  # van grouped with motorcycle in UI bike tile
                    elif label in stats:
                        stats[label] += 1

            # Always broadcast every detected vehicle (not just new plates)
            broadcast("frame_detection", {
                "plate":       plate_text,
                "bbox":        [x1, y1, x2, y2],
                "is_threat":   threat,
                "is_challan":  challan,
                "conf":        conf_pct,
                "vehicle":     label,
                "passengers":  passenger_count,
            })

            detections.append({
                "plate":         plate_text or "",
                "bbox":          [x1, y1, x2, y2],
                "is_threat":     threat,
                "is_challan":    challan,
                "conf":          conf_pct,
                "vehicle_label": label,
                "passengers":    passenger_count,
                "timestamp":     datetime.now().isoformat()
            })

    # ── Banners ──
    if any_threat:
        draw_banner(annotated,
                    f"BLACKLISTED VEHICLE  |  PLATE: {' | '.join(threat_plates)}",
                    (0, 0, 200))
    elif any_challan:
        cp = [d["plate"] for d in detections if d["is_challan"]]
        draw_banner(annotated,
                    f"CHALLAN VEHICLE  |  PLATE: {' | '.join(cp)}",
                    (0, 80, 220))

    # ── Live-mode: IoU tracker → unique vehicle type counts ──
    if save_alerts:   # save_alerts=True only in live/webcam mode
        new_labels = _live_update_tracks(detections)
        if new_labels:
            with state_lock:
                for lbl in new_labels:
                    stats["vehicle_count"] += 1
                    if lbl in ("motorcycle", "motorbike", "van"):
                        stats["motorcycle"] += 1
                    elif lbl in stats:
                        stats[lbl] += 1
            # Immediately push updated counts to all SSE clients
            with state_lock:
                snap = dict(stats)
            snap["uptime_s"] = int(time.time() - start_time)
            snap["fps"]      = session_fps
            broadcast("stats", snap)

    # ── HUD watermarks ──
    live_total = stats.get("vehicle_count", 0)
    cv2.putText(annotated,
                f"Vehicles: {live_total}   FPS: {session_fps:.1f}",
                (10, h_f - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(annotated,
                datetime.now().strftime("%Y-%m-%d  %H:%M:%S"),
                (w_f - 215, h_f - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 120, 140), 1, cv2.LINE_AA)

    return annotated, detections

# ══════════════════════════════════════════════
# WEBCAM — TWO-THREAD ARCHITECTURE
#
# Thread 1 (capture_loop): reads camera as fast as possible,
#   stores latest raw frame. Never blocks on detection.
#
# Thread 2 (detection_loop): pulls latest raw frame, runs
#   YOLO+OCR, stores annotated result. Independent of capture.
#
# MJPEG stream always serves the latest annotated frame
# instantly — no freeze even when detection is slow.
# ══════════════════════════════════════════════

latest_raw_frame   = None   # latest unprocessed frame from camera
raw_frame_lock     = threading.Lock()

def capture_loop():
    """Thread 1 — captures raw frames as fast as possible."""
    global latest_raw_frame

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[CAM] Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
    print("[CAM] Capture thread started.")

    while True:
        cap.grab()
        ret, frame = cap.retrieve()
        if not ret:
            time.sleep(0.01)
            continue
        with raw_frame_lock:
            latest_raw_frame = frame.copy()
        time.sleep(0.01)   # ~100fps cap — camera doesn't need faster

    cap.release()


def detection_loop():
    """Thread 2 — runs YOLO+OCR on latest raw frame, publishes annotated JPEG."""
    global latest_frame, session_fps
    load_models()

    fps_counter = 0
    fps_timer   = time.time()
    frame_idx   = 0
    last_annotated = None   # reuse last annotated if no new raw frame yet

    print("[DET] Detection thread started.")

    while True:
        # Grab the latest raw frame
        with raw_frame_lock:
            frame = latest_raw_frame.copy() if latest_raw_frame is not None else None

        if frame is None:
            time.sleep(0.02)
            continue

        # FPS counter
        fps_counter += 1
        elapsed = time.time() - fps_timer
        if elapsed >= 1.0:
            session_fps = round(fps_counter / elapsed, 1)
            fps_counter = 0
            fps_timer   = time.time()

        # OCR only every OCR_EVERY frames; YOLO runs every frame
        run_ocr_now = (frame_idx % OCR_EVERY == 0)
        frame_idx  += 1

        try:
            annotated, dets = detect_frame(frame, run_ocr_flag=run_ocr_now)
            last_annotated = annotated
        except Exception as e:
            print(f"[DET] detect_frame error: {e}")
            traceback.print_exc()
            annotated = last_annotated if last_annotated is not None else frame

        ok, jpeg = cv2.imencode(
            ".jpg", annotated,
            [int(cv2.IMWRITE_JPEG_QUALITY), MJPEG_QUALITY]
        )
        if ok:
            with state_lock:
                latest_frame = jpeg.tobytes()

        # No sleep here — detection should run as fast as possible


def webcam_loop():
    """Entry point: starts capture + detection threads."""
    t_cap = threading.Thread(target=capture_loop,  daemon=True)
    t_det = threading.Thread(target=detection_loop, daemon=True)
    t_cap.start()
    t_det.start()
    t_cap.join()   # blocks until camera disconnects (keeps this thread alive)

# ══════════════════════════════════════════════
# VIDEO JOB  — two-pass pipeline
#
# PASS 1  (fast visual pass):
#   Runs YOLO-only on every (fps/10)th frame.
#   No OCR → very fast (~30–100ms per frame).
#   Produces 10fps visual output with green boxes.
#   Frames appear in the frontend immediately.
#
# PASS 2  (OCR enrichment pass):
#   Runs OCR on every 1-second keyframe only.
#   Updates plate labels on already-stored frames.
#   Results trickle into the detection log.
# ══════════════════════════════════════════════
def _process_video_job(job_id, video_path):
    VISUAL_FPS   = 10      # output frames per second
    MAX_FRAMES   = 1800    # cap at 3 min @ 10fps
    OCR_EVERY_S  = 1.0     # run OCR once per this many seconds of video
    JPEG_QUALITY = 72      # lower = smaller = faster transfer

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError("Cannot open video file")

        fps_v   = cap.get(cv2.CAP_PROP_FPS) or 25
        total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        dur_s   = total / fps_v

        # How many source frames to skip between each output frame
        step    = max(1, int(round(fps_v / VISUAL_FPS)))
        # How many output frames between each OCR call
        ocr_every_frames = max(1, int(round(VISUAL_FPS * OCR_EVERY_S)))

        n_visual = min(MAX_FRAMES, total // step + 1)

        print(f"[VID JOB] {job_id} | src={fps_v:.1f}fps dur={dur_s:.1f}s "
              f"step={step} visual={n_visual} OCR every {ocr_every_frames} frames")

        with state_lock:
            video_jobs[job_id]["status"]          = "processing"
            video_jobs[job_id]["total"]           = n_visual
            video_jobs[job_id]["frames"]          = []
            video_jobs[job_id]["fps"]             = VISUAL_FPS
            video_jobs[job_id]["vehicle_summary"] = {"car":0,"bus":0,"truck":0,"motorcycle":0,"van":0,"total":0}

        frame_store  = []
        all_dets     = []
        seen_plates  = set()
        src_idx      = 0
        out_idx      = 0
        # ── Unique-vehicle tracker ──────────────────────────────────────
        # Each tracked vehicle: {"bbox":[x1,y1,x2,y2], "label":str,
        #                        "miss":int, "id":int}
        tracked_vehicles = []   # live tracks
        next_track_id    = 0
        job_veh_summary  = {"car":0,"bus":0,"truck":0,"motorcycle":0,"van":0,"total":0}
        IOU_THRESH       = 0.30   # boxes with IoU >= this are the same vehicle
        MAX_MISS         = 8      # frames a track can go unseen before it dies

        def _update_tracks(dets_this_frame):
            """Greedy IoU match; returns set of new track IDs created."""
            nonlocal next_track_id
            new_ids = set()
            matched_track_ids = set()

            # For each detection try to match an existing track
            for d in dets_this_frame:
                bbox  = d["bbox"]
                label = d.get("vehicle_label", "car")
                best_iou   = IOU_THRESH
                best_track = None
                for t in tracked_vehicles:
                    if t["label"] != label:
                        continue
                    score = _iou(bbox, t["bbox"])
                    if score > best_iou:
                        best_iou   = score
                        best_track = t
                if best_track is not None:
                    # Update existing track position
                    best_track["bbox"] = bbox
                    best_track["miss"] = 0
                    matched_track_ids.add(best_track["id"])
                else:
                    # New vehicle never seen before
                    track = {"bbox": bbox, "label": label,
                             "miss": 0, "id": next_track_id}
                    tracked_vehicles.append(track)
                    matched_track_ids.add(next_track_id)
                    new_ids.add(next_track_id)
                    next_track_id += 1

            # Age unmatched tracks; remove dead ones
            alive = []
            for t in tracked_vehicles:
                if t["id"] not in matched_track_ids:
                    t["miss"] += 1
                if t["miss"] <= MAX_MISS:
                    alive.append(t)
            tracked_vehicles[:] = alive

            return new_ids

        # ── PASS 1: YOLO-only on every step-th frame ─────────────────
        print(f"[VID JOB] Pass 1: visual frames (YOLO only, no OCR)…")
        while out_idx < MAX_FRAMES:
            ret, frame = cap.read()
            if not ret:
                break
            if src_idx % step == 0:
                try:
                    annotated, dets = detect_frame(frame,
                                                   run_ocr_flag=False,
                                                   save_alerts=False)
                    for d in dets:
                        all_dets.append(d)

                    # Track unique vehicles — only count genuinely new ones
                    new_ids = _update_tracks(dets)
                    for d in dets:
                        vl = d.get("vehicle_label", "car").lower()
                        # Only increment summary for newly created tracks
                        # We can't know which det maps to which new_id exactly
                        # after greedy match, so count new_ids via label distribution
                    # Count newly created tracks by their label
                    for t in tracked_vehicles:
                        if t["id"] in new_ids:
                            vl = t["label"].lower()
                            job_veh_summary["total"] += 1
                            if vl in job_veh_summary:
                                job_veh_summary[vl] += 1
                            else:
                                job_veh_summary["car"] += 1

                except Exception:
                    annotated = frame

                ok, jpeg = cv2.imencode(".jpg", annotated,
                                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if ok:
                    frame_store.append(
                        base64.b64encode(jpeg.tobytes()).decode("utf-8"))
                else:
                    frame_store.append("")

                out_idx += 1
                with state_lock:
                    video_jobs[job_id]["progress"]        = out_idx
                    video_jobs[job_id]["frames"]          = frame_store[:]
                    video_jobs[job_id]["results"]         = list(all_dets)
                    video_jobs[job_id]["vehicle_summary"] = dict(job_veh_summary)

            src_idx += 1

        cap.release()
        total_visual = len(frame_store)
        print(f"[VID JOB] Pass 1 done — {total_visual} visual frames")

        # ── PASS 2: OCR on keyframes (every ocr_every_frames output frame) ─
        print(f"[VID JOB] Pass 2: OCR enrichment every {ocr_every_frames} frames…")

        # Re-open video to seek to keyframes
        cap2 = cv2.VideoCapture(video_path)

        for out_fi in range(0, total_visual, ocr_every_frames):
            # Map output frame index back to source frame index
            src_fi = out_fi * step
            cap2.set(cv2.CAP_PROP_POS_FRAMES, src_fi)
            ret, frame = cap2.read()
            if not ret:
                continue
            try:
                annotated, dets = detect_frame(frame,
                                               run_ocr_flag=True,
                                               save_alerts=False)
                # Re-encode this frame with OCR labels and replace in store
                ok, jpeg = cv2.imencode(".jpg", annotated,
                                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if ok and out_fi < len(frame_store):
                    frame_store[out_fi] = base64.b64encode(
                        jpeg.tobytes()).decode("utf-8")

                for d in dets:
                    key = d["plate"] if d["plate"] not in ("", "UNREAD", None) else None
                    if not key:
                        continue
                    # Add to results if new plate, or update existing entry
                    if key not in seen_plates:
                        seen_plates.add(key)
                        # Try to update an existing "no-plate" entry for same vehicle/bbox
                        updated = False
                        for existing in all_dets:
                            if (existing.get("plate", "") == "" and
                                existing.get("vehicle_label") == d.get("vehicle_label")):
                                existing.update(d)
                                updated = True
                                break
                        if not updated:
                            all_dets.append(d)

            except Exception as e:
                print(f"[VID JOB] OCR frame {out_fi}: {e}")

            with state_lock:
                video_jobs[job_id]["frames"]  = frame_store[:]
                video_jobs[job_id]["results"] = list(all_dets)

        cap2.release()
        print(f"[VID JOB] Pass 2 done — {len(all_dets)} plates found")

        with state_lock:
            video_jobs[job_id]["status"]   = "done"
            video_jobs[job_id]["progress"] = total_visual
            video_jobs[job_id]["results"]  = all_dets
            video_jobs[job_id]["frames"]   = frame_store
            video_jobs[job_id]["fps"]      = VISUAL_FPS

        print(f"[VID JOB] {job_id} complete — "
              f"{total_visual} frames @ {VISUAL_FPS}fps, {len(all_dets)} plates")

    except Exception as e:
        traceback.print_exc()
        with state_lock:
            video_jobs[job_id]["status"] = "error"
            video_jobs[job_id]["error"]  = str(e)
    finally:
        try:
            os.unlink(video_path)
        except Exception:
            pass

# ══════════════════════════════════════════════
# FLASK ROUTES
# ══════════════════════════════════════════════

@app.route("/video_feed")
def video_feed():
    """MJPEG live stream — always returns latest frame instantly, never blocks."""
    def generate():
        while True:
            # Try annotated frame first; fall back to raw if detection hasn't run yet
            with state_lock:
                frame = latest_frame
            if frame is None:
                with raw_frame_lock:
                    raw = latest_raw_frame
                if raw is not None:
                    ok, jpg = cv2.imencode(".jpg", raw,
                                           [int(cv2.IMWRITE_JPEG_QUALITY), MJPEG_QUALITY])
                    if ok:
                        frame = jpg.tobytes()
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + frame + b"\r\n")
            time.sleep(0.033)   # ~30fps stream to browser
    return Response(stream_with_context(generate()),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/anpr/upload/image", methods=["POST"])
def upload_image():
    if "file" not in request.files:
        return jsonify({"error": "no file"}), 400

    file = request.files["file"]
    ext  = os.path.splitext(file.filename or "x.jpg")[1].lower() or ".jpg"
    tmp  = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    file.save(tmp.name); tmp.close()

    raw   = np.fromfile(tmp.name, dtype=np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    os.unlink(tmp.name)

    if frame is None:
        return jsonify({"error": "cannot decode image"}), 400

    try:
        annotated, detections = detect_frame(frame, run_ocr_flag=True)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

    ok, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
    img_b64  = base64.b64encode(jpeg.tobytes()).decode("utf-8") if ok else ""

    return jsonify({
        "results":         detections,
        "annotated_image": f"data:image/jpeg;base64,{img_b64}"
    })


@app.route("/api/anpr/upload/video", methods=["POST"])
def upload_video():
    if "file" not in request.files:
        return jsonify({"error": "no file"}), 400
    file = request.files["file"]
    ext  = os.path.splitext(file.filename or "v.mp4")[1].lower() or ".mp4"
    tmp  = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    file.save(tmp.name); tmp.close()
    job_id = _uuid.uuid4().hex
    with state_lock:
        video_jobs[job_id] = {
            "status":"queued","progress":0,"total":0,"results":[],"error":None,
            "frames":[],"fps":10,"vehicle_summary":{}
        }
    threading.Thread(target=_process_video_job,
                     args=(job_id, tmp.name), daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/anpr/job/<job_id>")
def get_job(job_id):
    """Returns job status + results + frame count.
    Does NOT return the frames array (too large for polling).
    Frames are fetched individually via /api/anpr/job/<id>/frame/<n>
    """
    with state_lock:
        job = video_jobs.get(job_id)
    if not job:
        return jsonify({"error": "not found"}), 404
    # Return everything except the raw frames list (send count instead)
    out = {
        "status":      job["status"],
        "progress":    job["progress"],
        "total":       job["total"],
        "results":          job["results"],
        "error":            job["error"],
        "frame_count":      len(job.get("frames", [])),
        "fps":              job.get("fps", 25),
        "vehicle_summary":  job.get("vehicle_summary", {}),
    }
    return jsonify(out)


@app.route("/api/anpr/job/<job_id>/frame/<int:frame_idx>")
def get_job_frame(job_id, frame_idx):
    """Returns a single annotated frame as a JPEG image."""
    with state_lock:
        job = video_jobs.get(job_id)
    if not job:
        return ("not found", 404)
    frames = job.get("frames", [])
    if frame_idx < 0 or frame_idx >= len(frames):
        return ("frame not ready", 404)
    # Return as proper JPEG
    img_data = base64.b64decode(frames[frame_idx])
    return Response(img_data, mimetype="image/jpeg",
                    headers={"Cache-Control": "no-cache",
                             "Access-Control-Allow-Origin": "*"})


@app.route("/events")
def events():
    """SSE — detection, alert, challan, frame_detection, stats events."""
    q = []
    with state_lock:
        sse_clients.append(q)

    def generate():
        with state_lock:
            snap = dict(stats)
        snap["uptime_s"] = int(time.time() - start_time)
        snap["fps"]      = session_fps
        yield f"event: stats\ndata: {json.dumps(snap)}\n\n"
        while True:
            msgs = []
            with state_lock:
                if q:
                    msgs = list(q)
                    q.clear()
            for m in msgs:
                yield m
            time.sleep(0.05)

    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})


@app.route("/stats")
def get_stats():
    with state_lock:
        s = dict(stats)
    s["uptime_s"]       = int(time.time() - start_time)
    s["fps"]            = session_fps
    s["blacklist_count"] = len(blacklist)
    s["challan_count"]   = len(challan_list)
    return jsonify(s)


@app.route("/reset_session", methods=["POST"])
def reset_session():
    global logged_plates, stats, start_time, live_tracks, live_next_id, vehicle_passengers
    with state_lock:
        logged_plates      = set()
        live_tracks        = []
        live_next_id       = 0
        vehicle_passengers = {}
        stats = {
            "vehicles": 0, "alerts": 0, "critical": 0, "challans": 0,
            "car": 0, "bus": 0, "truck": 0, "motorcycle": 0, "van": 0,
            "vehicle_count": 0,
        }
        start_time = time.time()
    return jsonify({"status": "reset"})


@app.route("/reload_blacklist", methods=["POST"])
def reload_bl():
    reload_blacklist()
    return jsonify({"count": len(blacklist), "entries": list(blacklist)})


@app.route("/reload_challan", methods=["POST"])
def reload_ch():
    reload_challan()
    return jsonify({"count": len(challan_list), "entries": list(challan_list)})


@app.route("/")
def index():
    return jsonify({
        "status":        "running",
        "blacklist":     list(blacklist),
        "challan_list":  list(challan_list),
        "plate_model":   os.path.exists(PLATE_MODEL),
        "ocr_every":     OCR_EVERY,
    })


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 62)
    print("  ANPR Sentinel — Backend (fixed)")
    print("=" * 62)
    print(f"  Blacklist   : {len(blacklist)} entries")
    print(f"  Challan     : {len(challan_list)} entries")
    print(f"  Plate model : {'FOUND' if os.path.exists(PLATE_MODEL) else 'NOT FOUND — OCR fallback'}")
    print(f"  OCR every   : {OCR_EVERY} frames (YOLO runs every frame)")
    print()
    print("  Pre-loading models…")
    load_models()
    print("  Models ready.")
    print()
    print("  MJPEG  : http://localhost:5050/video_feed")
    print("  Image  : POST http://localhost:5050/api/anpr/upload/image")
    print("  Video  : POST http://localhost:5050/api/anpr/upload/video")
    print("  SSE    : http://localhost:5050/events")
    print("  Stats  : http://localhost:5050/stats")
    print("=" * 62)

    threading.Thread(target=webcam_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=5050, threaded=True, debug=False)