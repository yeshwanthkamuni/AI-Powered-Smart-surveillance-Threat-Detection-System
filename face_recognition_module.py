import cv2
import numpy as np
import pygame
import time

# ---------------- SOUND SETUP ----------------
pygame.mixer.init()
alarm_sound = pygame.mixer.Sound("alarm.wav")

last_alert_time = 0
alert_cooldown = 5

# ---------------- LOAD FACE MODELS ----------------
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("face_model.yml")

labels = np.load("face_labels.npy", allow_pickle=True).item()

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(30,30)
    )

    for (x,y,w,h) in faces:

        face_img = gray[y:y+h, x:x+w]

        id, confidence = recognizer.predict(face_img)

        name = "Unknown"

        if confidence < 80:
            name = labels[id]

        # Draw box
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,255),2)

        # Label
        cv2.putText(
            frame,
            name,
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255,0,255),
            2
        )

        # Unknown alert
        if name == "Unknown":

            cv2.putText(
                frame,
                "UNKNOWN PERSON ALERT!",
                (180,60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                3
            )

            if time.time() - last_alert_time > alert_cooldown:

                alarm_sound.play()
                last_alert_time = time.time()

    cv2.imshow("Face Recognition Module",frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()