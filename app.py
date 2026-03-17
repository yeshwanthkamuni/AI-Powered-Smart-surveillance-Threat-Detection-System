import cv2
import easyocr
import os
import json
import time
from threading import Lock
from flask import Flask, render_template, Response, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

print("Loading YOLOv8 model...")
try:
    yolo_model = YOLO('yolov8n.pt')
except Exception as e:
    print(f"Error loading YOLO: {e}")

print("Loading EasyOCR model...")
reader = easyocr.Reader(['en'], gpu=False)

# Load Watchlist
def load_watchlist():
    try:
        with open('watchlist.txt', 'r') as f:
            return [line.strip().replace(" ", "").upper() for line in f.readlines()]
    except:
        return []

def save_watchlist(wl):
    with open('watchlist.txt', 'w') as f:
        for plate in wl:
            f.write(f"{plate}\n")

watchlist = load_watchlist()

# Global State for Analytics Dashboard
stats_lock = Lock()
system_stats = {
    "total_vehicles": 0,
    "total_passengers": 0,
    "total_plates_read": 0,
    "total_alerts": 0,
    "vehicle_breakdown": {
        "car": 0,
        "bus": 0,
        "truck": 0,
        "motorcycle": 0,
        "bicycle": 0
    },
    "live_detections": [], # Store last 10 detections for the log
    "active_alerts": []    # Store timestamped alerts
}

# Keep track of unique IDs to prevent double counting
counted_vehicle_ids = set()
counted_plate_texts = set()

# Classes of interest: 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck
VEHICLE_CLASSES = [1, 2, 3, 5, 7]
PERSON_CLASS = 0

def clean_text(text):
    return ''.join(e for e in text if e.isalnum()).upper()

# --- Video Processing Generator ---
def generate_frames(video_source):
    cap = cv2.VideoCapture(video_source)
    frame_count = 0
    
    # Reset tracking state for new video session
    global counted_vehicle_ids, counted_plate_texts
    with stats_lock:
        counted_vehicle_ids.clear()
        counted_plate_texts.clear()
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        frame_count += 1
        
        # Run YOLO inference with Tracking (ByteTrack)
        results = yolo_model.track(frame, persist=True, classes=VEHICLE_CLASSES + [PERSON_CLASS], verbose=False)
        
        vehicles = []
        persons = []
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            clss = results[0].boxes.cls.cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()
            
            for box, track_id, cls, conf in zip(boxes, track_ids, clss, confs):
                x1, y1, x2, y2 = map(int, box)
                cls = int(cls)
                
                if conf < 0.4: continue
                    
                if cls in VEHICLE_CLASSES:
                    vehicles.append({'box': (x1, y1, x2, y2), 'id': track_id, 'cls': cls, 'conf': conf})
                elif cls == PERSON_CLASS:
                    persons.append({'box': (x1, y1, x2, y2), 'id': track_id})
        
        # Analyze Frame
        for v in vehicles:
            vx1, vy1, vx2, vy2 = v['box']
            vid = v['id']
            cls = v['cls']
            v_conf = v['conf']
            
            label_map = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
            label = label_map.get(cls, "unknown")
            
            # Count passengers (persons inside vehicle box)
            passengers = 0
            for p in persons:
                px1, py1, px2, py2 = p['box']
                px_center, py_center = (px1 + px2) // 2, (py1 + py2) // 2
                if vx1 < px_center < vx2 and vy1 < py_center < vy2:
                    passengers += 1
            
            # Default passenger to 1 for closed vehicles if none detected visually
            if passengers == 0 and cls in [2, 5, 7]: 
                passengers = 1
                
            # Update Global Stats (Only if unique ID)
            with stats_lock:
                if vid not in counted_vehicle_ids:
                    counted_vehicle_ids.add(vid)
                    system_stats["total_vehicles"] += 1
                    system_stats["total_passengers"] += passengers
                    system_stats["vehicle_breakdown"][label] += 1
                    
                    # Update live log
                    log_entry = {
                        "type": label,
                        "plate": "Scanning...",
                        "pax": passengers,
                        "conf": int(v_conf * 100),
                        "id": vid
                    }
                    system_stats["live_detections"].insert(0, log_entry)
                    system_stats["live_detections"] = system_stats["live_detections"][:20] # Keep last 20
            
            # Draw UI
            color = (0, 255, 0) # Green default
            cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), color, 2)
            cv2.putText(frame, f"{label.upper()} | ID:{vid} | {passengers} pax", (vx1, max(30, vy1 - 10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        
            # OCR / ANPR (run every 15 frames for performance on active tracks)
            if frame_count % 15 == 0:
                crop = frame[max(0, vy1):vy2, max(0, vx1):vx2]
                if crop.size > 0:
                    try:
                        ocr_result = reader.readtext(crop)
                        for bbox, text, score in ocr_result:
                            clean_plate = clean_text(text)
                            if len(clean_plate) > 4: 
                                
                                # Update Stats
                                with stats_lock:
                                    if clean_plate not in counted_plate_texts:
                                        counted_plate_texts.add(clean_plate)
                                        system_stats["total_plates_read"] += 1
                                    
                                    # Update specific log entry if we can find it
                                    for log in system_stats["live_detections"]:
                                        if log["id"] == vid:
                                            log["plate"] = clean_plate
                                            break
                                
                                # Watchlist check
                                global watchlist
                                if clean_plate in watchlist:
                                    with stats_lock:
                                        # Deduplicate immediate alerts for the same plate
                                        if not any(a['plate'] == clean_plate for a in system_stats["active_alerts"][:5]):
                                            system_stats["total_alerts"] += 1
                                            system_stats["active_alerts"].insert(0, {
                                                "plate": clean_plate,
                                                "type": label,
                                                "pax": passengers,
                                                "time": time.strftime("%I:%M:%S %p")
                                            })
                                            system_stats["active_alerts"] = system_stats["active_alerts"][:10]
                                    
                                    cv2.putText(frame, f"ALERT: {clean_plate}", (50, 50), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                                    cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), (0, 0, 255), 4)
                                else:
                                    cv2.putText(frame, clean_plate, (vx1, vy2 + 20), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    except Exception as e:
                        pass
                        
        # Encode for stream
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

# --- ROUTES ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed/<source>')
def video_feed(source):
    if source == 'live':
        video_src = 0
    else:
        video_src = os.path.join(app.config['UPLOAD_FOLDER'], source)
    
    # Global Reset on new stream connection
    with stats_lock:
        system_stats["total_vehicles"] = 0
        system_stats["total_passengers"] = 0
        system_stats["total_plates_read"] = 0
        system_stats["total_alerts"] = 0
        system_stats["vehicle_breakdown"] = {k:0 for k in system_stats["vehicle_breakdown"]}
        system_stats["live_detections"] = []
    
    return Response(generate_frames(video_src), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files: return "No file"
    file = request.files['file']
    if file.filename == '': return "No file"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)
    return render_template('index.html', video_source=file.filename)


# --- API ROUTES ---

@app.route('/api/stats')
def get_stats():
    with stats_lock:
        return jsonify(system_stats)

@app.route('/api/watchlist', methods=['GET'])
def get_watchlist():
    global watchlist
    return jsonify(watchlist)

@app.route('/api/watchlist', methods=['POST'])
def add_watchlist():
    global watchlist
    data = request.json
    plate = clean_text(data.get('plate', ''))
    if plate and plate not in watchlist:
        watchlist.append(plate)
        save_watchlist(watchlist)
        return jsonify({"status": "added", "plate": plate})
    return jsonify({"status": "exists"}), 400

@app.route('/api/watchlist/delete', methods=['POST'])
def delete_watchlist():
    global watchlist
    data = request.json
    plate = clean_text(data.get('plate', ''))
    if plate in watchlist:
        watchlist.remove(plate)
        save_watchlist(watchlist)
        return jsonify({"status": "deleted", "plate": plate})
    return jsonify({"status": "not_found"}), 404

if __name__ == '__main__':
    app.run(debug=True, threaded=True)
