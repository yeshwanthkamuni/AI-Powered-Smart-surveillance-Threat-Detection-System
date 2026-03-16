import cv2
from ultralytics import YOLO
from deepface import DeepFace

# Load YOLO model
person_model = YOLO("yolov8n.pt")

def detect_people_gender(frame):

    results = person_model(frame, conf=0.4)

    total_people = 0
    male_count = 0
    female_count = 0

    for r in results:

        if r.boxes is None:
            continue

        for box in r.boxes:

            cls = int(box.cls[0])
            label = person_model.names[cls]

            if label != "person":
                continue

            total_people += 1

            x1,y1,x2,y2 = map(int, box.xyxy[0])

            person_crop = frame[y1:y2, x1:x2]

            try:

                analysis = DeepFace.analyze(
                    person_crop,
                    actions=['gender'],
                    enforce_detection=False
                )

                gender = analysis[0]['dominant_gender']

                if gender == "Man":
                    male_count += 1
                    color = (255,0,0)

                else:
                    female_count += 1
                    color = (255,0,255)

                cv2.putText(frame,
                            gender,
                            (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2)

            except:
                pass

            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

    return frame, total_people, male_count, female_count