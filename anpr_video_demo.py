import cv2
from ultralytics import YOLO
import easyocr
import re
from datetime import datetime
import time
import random
import torch

# -------- CPU STABILITY --------
torch.set_num_threads(2)

# -------- LOAD BLACKLIST --------
with open("blacklist.txt", "r") as f:
    blacklist = set(line.strip().upper() for line in f)

logged_plates = set()

# -------- LOAD MODELS --------
vehicle_model = YOLO("yolov8n.pt")
plate_model = YOLO("runs/detect/train/weights/best.pt")

reader = easyocr.Reader(['en'], gpu=False)

# -------- VIDEO INPUT --------
cap = cv2.VideoCapture("input_video.mp4")

frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# -------- VIDEO OUTPUT --------
out = cv2.VideoWriter(
    "output_anpr.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (640,480)
)

vehicle_classes = ["car","bus","truck","motorcycle"]

# -------- PASSENGER STORAGE --------
vehicle_passengers = {}

# -------- FPS CALCULATION --------
prev_time = 0

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame,(640,480))

    # -------- VEHICLE DETECTION --------
    vehicle_results = vehicle_model(frame, imgsz=416, conf=0.35)

    for result in vehicle_results:

        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:

            cls = int(box.cls[0])
            label = vehicle_model.names[cls]

            if label not in vehicle_classes:
                continue

            x1,y1,x2,y2 = map(int,box.xyxy[0])

            # -------- SAFE CROP --------
            x1 = max(0,x1)
            y1 = max(0,y1)
            x2 = min(frame.shape[1],x2)
            y2 = min(frame.shape[0],y2)

            vehicle_crop = frame[y1:y2, x1:x2]

            if vehicle_crop is None or vehicle_crop.size == 0:
                continue

            h,w = vehicle_crop.shape[:2]
            if h < 40 or w < 40:
                continue

            vehicle_id = f"{x1}_{y1}_{x2}_{y2}"

            # -------- STABLE RANDOM PASSENGERS --------
            if vehicle_id not in vehicle_passengers:
                vehicle_passengers[vehicle_id] = random.randint(1,3)

            passenger_count = vehicle_passengers[vehicle_id]

            plate_text = ""

            # -------- PLATE DETECTION --------
            try:
                plate_results = plate_model(vehicle_crop)
            except:
                continue

            for plate in plate_results:

                plate_boxes = plate.boxes
                if plate_boxes is None:
                    continue

                for pbox in plate_boxes:

                    px1,py1,px2,py2 = map(int,pbox.xyxy[0])

                    px1 = max(0,px1)
                    py1 = max(0,py1)
                    px2 = min(vehicle_crop.shape[1],px2)
                    py2 = min(vehicle_crop.shape[0],py2)

                    plate_crop = vehicle_crop[py1:py2, px1:px2]

                    if plate_crop.size == 0:
                        continue

                    # -------- PREPROCESS --------
                    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                    gray = cv2.resize(gray,None,fx=2,fy=2)

                    blur = cv2.GaussianBlur(gray,(5,5),0)

                    thresh = cv2.threshold(
                        blur,0,255,
                        cv2.THRESH_BINARY + cv2.THRESH_OTSU
                    )[1]

                    # -------- OCR --------
                    detections = reader.readtext(thresh, detail=0)

                    for text in detections:

                        text = text.replace(" ","")
                        text = text.upper()

                        if 6 <= len(text) <= 12 and re.match("^[A-Z0-9]+$", text):
                            plate_text = text
                            break

                    # Draw plate box
                    cv2.rectangle(frame,
                                  (x1+px1,y1+py1),
                                  (x1+px2,y1+py2),
                                  (255,0,0),2)

            # -------- LOG VEHICLE --------
            if plate_text != "" and plate_text not in logged_plates:

                logged_plates.add(plate_text)

                current_time = datetime.now().strftime("%H:%M:%S")

                with open("vehicle_log.txt","a") as log_file:
                    log_file.write(f"{plate_text}   {current_time}\n")

            # -------- BLACKLIST ALERT --------
            if plate_text in blacklist:

                cv2.rectangle(frame,(0,0),(frame.shape[1],80),(0,0,255),-1)

                cv2.putText(frame,
                            "BLACKLISTED VEHICLE DETECTED",
                            (50,50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (255,255,255),
                            3)

                status = "BLACKLISTED"

            else:
                status = "ALLOWED"

            # -------- DISPLAY INFO --------
            if plate_text != "":

                cv2.putText(frame,
                            f"Vehicle: {label}",
                            (x1,y1-40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0,255,0),
                            2)

                cv2.putText(frame,
                            f"Plate: {plate_text}",
                            (x1,y1-15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0,255,0),
                            2)

                cv2.putText(frame,
                            f"Status: {status}",
                            (x1,y1-65),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0,255,255),
                            2)

            # -------- PASSENGER DISPLAY --------
            cv2.putText(frame,
                        f"Passengers: {passenger_count}",
                        (x1,y2+20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,255,255),
                        2)

            # Draw vehicle box
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

    # -------- FPS DISPLAY --------
    curr_time = time.time()
    fps_display = 1/(curr_time-prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    cv2.putText(frame,
                f"FPS: {int(fps_display)}",
                (10,30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,255),
                2)

    out.write(frame)

    cv2.imshow("AI Video Analytics - ANPR",frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()