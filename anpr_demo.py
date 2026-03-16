import cv2
from ultralytics import YOLO
import easyocr
import re
from datetime import datetime
import pygame
import time
import os

# ---------------- SOUND SETUP ----------------
pygame.mixer.init()
siren_sound = pygame.mixer.Sound("siren.wav")

last_alert_time = 0
alert_cooldown = 5

# ---------------- LOAD BLACKLIST ----------------
with open("blacklist.txt", "r") as f:
    blacklist = set(line.strip().upper() for line in f)

# ---------------- LOAD CHALLAN LIST ----------------
with open("challan_list.txt","r") as f:
    challan_list = set(line.strip().upper() for line in f)

# ---------------- CREATE ALERT FOLDER ----------------
if not os.path.exists("alerts"):
    os.makedirs("alerts")

# ---------------- LOGGED PLATES ----------------
logged_plates = set()

# ---------------- LOAD MODELS ----------------
vehicle_model = YOLO("yolov8n.pt")
plate_model = YOLO("runs/detect/train/weights/best.pt")

reader = easyocr.Reader(['en'])

cap = cv2.VideoCapture(0)

vehicle_classes = ["car","bus","truck","motorcycle"]

# ---------------- MAIN LOOP ----------------
while True:

    start_time = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    vehicle_results = vehicle_model(frame)

    for result in vehicle_results:

        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:

            cls = int(box.cls[0])
            label = vehicle_model.names[cls]

            if label in vehicle_classes:

                x1,y1,x2,y2 = map(int,box.xyxy[0])

                vehicle_crop = frame[y1:y2, x1:x2]

                plate_text = ""

                plate_results = plate_model(vehicle_crop)

                for plate in plate_results:

                    plate_boxes = plate.boxes
                    if plate_boxes is None:
                        continue

                    for pbox in plate_boxes:

                        px1,py1,px2,py2 = map(int,pbox.xyxy[0])

                        plate_crop = vehicle_crop[py1:py2, px1:px2]

                        if plate_crop.size == 0:
                            continue

                        # -------- PREPROCESS --------
                        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                        gray = cv2.resize(gray, None, fx=2, fy=2)

                        blur = cv2.GaussianBlur(gray,(5,5),0)

                        thresh = cv2.threshold(
                            blur,
                            0,
                            255,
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

                # -------- DISPLAY --------

                if plate_text == "":

                    cv2.putText(
                        frame,
                        "Plate: Detecting...",
                        (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,255,255),
                        2
                    )

                else:

                    # -------- LOG VEHICLE --------
                    if plate_text not in logged_plates:

                        logged_plates.add(plate_text)

                        current_time = datetime.now().strftime("%H:%M:%S")

                        with open("vehicle_log.txt","a") as log_file:
                            log_file.write(f"{plate_text}   {current_time}\n")

                    # -------- BLACKLIST CHECK --------
                    if plate_text in blacklist:

                        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),3)

                        cv2.rectangle(frame,(0,0),(frame.shape[1],80),(0,0,255),-1)

                        cv2.putText(
                            frame,
                            "BLACKLISTED VEHICLE DETECTED",
                            (40,50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (255,255,255),
                            3
                        )

                        cv2.imwrite(f"alerts/{plate_text}.jpg",frame)

                        if time.time() - last_alert_time > alert_cooldown:
                            siren_sound.play()
                            last_alert_time = time.time()

                    elif plate_text in challan_list:

                        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),3)

                        cv2.putText(
                            frame,
                            "CHALLAN VEHICLE",
                            (x1,y1-40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0,0,255),
                            3
                        )

                    else:

                        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

                    cv2.putText(
                        frame,
                        f"Plate: {plate_text}",
                        (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0,255,0),
                        2
                    )

                # -------- VEHICLE TYPE --------
                cv2.putText(
                    frame,
                    f"Vehicle: {label}",
                    (x1,y1-60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255,255,255),
                    2
                )

    # -------- SYSTEM INFO --------

    current_time = datetime.now().strftime("%H:%M:%S")

    cv2.putText(frame,
                f"Time: {current_time}",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255,255,255),
                2)

    # -------- FPS --------
    fps = 1/(time.time()-start_time)

    cv2.putText(frame,
                f"FPS: {int(fps)}",
                (20,80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,255),
                2)

    cv2.imshow("AI Video Analytics - ANPR",frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()