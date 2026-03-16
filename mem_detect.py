import cv2
from ultralytics import YOLO
import easyocr
import re
from datetime import datetime
import pygame
import time
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# ---------------- SOUND SETUP ----------------
pygame.mixer.init()
siren_sound = pygame.mixer.Sound("siren.wav")

last_alert_time = 0
alert_cooldown = 5

# ---------------- LOAD BLACKLIST ----------------
with open("blacklist.txt", "r") as f:
    blacklist = set(line.strip().upper() for line in f)

logged_plates = set()

# ---------------- LOAD MODELS ----------------
model = YOLO("yolov8n.pt")
plate_model = YOLO("runs/detect/train/weights/best.pt")

reader = easyocr.Reader(['en'])

# ---------------- FACE DETECTOR ----------------
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

vehicle_classes = ["car","bus","truck","motorcycle"]

# ---------------- VIDEO SELECT ----------------
root = Tk()
root.withdraw()

video_path = askopenfilename(
    title="video17",
    filetypes=[("Video Files","*.mp4 *.avi *.mov *.mkv")]
)

if video_path == "":
    print("No video selected. Exiting.")
    exit()

print("Video Selected:", video_path)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error opening video file")
    exit()

# ---------------- MAIN LOOP ----------------
while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame,(1280,720))

    # ---------------- VEHICLE DETECTION ----------------
    results = model(frame)

    # ---------------- PLATE DETECTION ----------------
    plate_results = plate_model(frame)

    detected_plates = []

    for presult in plate_results:

        if presult.boxes is None:
            continue

        for pbox in presult.boxes:

            px1,py1,px2,py2 = map(int,pbox.xyxy[0])

            plate_crop = frame[py1:py2, px1:px2]

            if plate_crop.size == 0:
                continue

            gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray,None,fx=3,fy=3)
            gray = cv2.bilateralFilter(gray,11,17,17)

            thresh = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11,
                2
            )

            detections = reader.readtext(thresh, detail=0)

            plate_text = ""

            for text in detections:

                text = text.replace(" ","").upper()

                if 6 <= len(text) <= 12 and re.match("^[A-Z0-9]+$", text):
                    plate_text = text
                    break

            if plate_text != "":
                detected_plates.append((plate_text,px1,py1,px2,py2))

            cv2.rectangle(frame,(px1,py1),(px2,py2),(255,0,0),2)

    # ---------------- PROCESS OBJECTS ----------------
    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            cls = int(box.cls[0])
            label = model.names[cls]

            x1,y1,x2,y2 = map(int,box.xyxy[0])

            # ---------------- PERSON DETECTION ----------------
            if label == "person":

                cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,255),2)

                cv2.putText(
                    frame,
                    "Person",
                    (x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255,0,255),
                    2
                )

            # ---------------- VEHICLE DETECTION ----------------
            if label in vehicle_classes:

                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

                vehicle_crop = frame[y1:y2, x1:x2]

                # -------- DETECT FACES INSIDE VEHICLE --------
                gray_vehicle = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)

                faces = face_cascade.detectMultiScale(
                    gray_vehicle,
                    scaleFactor=1.2,
                    minNeighbors=5,
                    minSize=(30,30)
                )

                passenger_count = len(faces)

                for (fx, fy, fw, fh) in faces:

                    cv2.rectangle(
                        frame,
                        (x1 + fx, y1 + fy),
                        (x1 + fx + fw, y1 + fy + fh),
                        (0,255,255),
                        2
                    )

                # -------- DISPLAY PASSENGER COUNT --------
                cv2.putText(
                    frame,
                    f"Passengers: {passenger_count}",
                    (x1,y1-50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,255,255),
                    2
                )

                # -------- CHECK PLATE --------
                for plate_text,px1,py1,px2,py2 in detected_plates:

                    if plate_text not in logged_plates:

                        logged_plates.add(plate_text)

                        current_time = datetime.now().strftime("%H:%M:%S")

                        with open("vehicle_log.txt","a") as log_file:
                            log_file.write(f"{plate_text}   {current_time}\n")

                    # -------- BLACKLIST ALERT --------
                    if plate_text in blacklist:

                        cv2.rectangle(
                            frame,
                            (0,0),
                            (frame.shape[1],80),
                            (0,0,255),
                            -1
                        )

                        cv2.putText(
                            frame,
                            "BLACKLISTED VEHICLE DETECTED",
                            (40,50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (255,255,255),
                            3
                        )

                        cv2.putText(
                            frame,
                            f"Plate: {plate_text}",
                            (px1,py1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0,0,255),
                            3
                        )

                        if time.time() - last_alert_time > alert_cooldown:

                            siren_sound.play()
                            last_alert_time = time.time()

                    else:

                        cv2.putText(
                            frame,
                            f"Plate: {plate_text}",
                            (px1,py1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0,255,0),
                            2
                        )

    # ---------------- SHOW FRAME ----------------
    cv2.imshow("AI Traffic Surveillance - ANPR",frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()