import cv2
from ultralytics import YOLO
import easyocr
import re
import pygame

# ---------- SOUND SETUP ----------

pygame.mixer.init()

detect_sound = pygame.mixer.Sound("detect.wav")

siren_sound = pygame.mixer.Sound("siren.wav")

# ---------- LOAD BLACKLIST ----------

blacklist = set()

with open("blacklist.txt","r") as f:
    for line in f:
        blacklist.add(line.strip().upper())

# ---------- MODELS ----------

vehicle_model = YOLO("yolov8n.pt")
plate_model = YOLO("runs/detect/train/weights/best.pt")

reader = easyocr.Reader(['en'])

image_path = "demo_images/plate1.jpeg"

frame = cv2.imread(image_path)

if frame is None:
    print("Image not found")
    exit()

vehicle_classes = ["car","bus","truck","motorcycle"]

# ---------- VEHICLE DETECTION ----------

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

            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

            cv2.putText(frame,
                        f"Vehicle: {label}",
                        (x1,y1-40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,(0,255,0),2)

            # ---------- PLATE DETECTION ----------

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

                    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                    gray = cv2.resize(gray,None,fx=2,fy=2)

                    thresh = cv2.threshold(
                        gray,0,255,
                        cv2.THRESH_BINARY + cv2.THRESH_OTSU
                    )[1]

                    detections = reader.readtext(thresh, detail=0)

                    plate_text = ""

                    for text in detections:

                        text = text.replace(" ","")
                        text = text.upper()

                        if re.match("^[A-Z0-9]+$",text):
                            plate_text = text
                            break

                    # ---------- DRAW PLATE BOX ----------

                    cv2.rectangle(frame,
                                  (x1+px1,y1+py1),
                                  (x1+px2,y1+py2),
                                  (255,0,0),2)

                    # ---------- PLATE DETECTED SOUND ----------

                    if plate_text != "":
                        detect_sound.play()

                    # ---------- BLACKLIST CHECK ----------

                    if plate_text in blacklist:

                        siren_sound.play()

                        cv2.putText(frame,
                                    f"BLACKLISTED: {plate_text}",
                                    (x1,y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.9,(0,0,255),3)

                        cv2.rectangle(frame,
                                      (0,0),
                                      (frame.shape[1],80),
                                      (0,0,255),
                                      -1)

                        cv2.putText(frame,
                                    "BLACKLISTED VEHICLE DETECTED",
                                    (50,50),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1,
                                    (255,255,255),
                                    3)

                    else:

                        cv2.putText(frame,
                                    f"Plate: {plate_text}",
                                    (x1,y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.9,(255,0,0),2)

cv2.imshow("AI Vehicle Plate Detection",frame)

cv2.waitKey(0)
cv2.destroyAllWindows()