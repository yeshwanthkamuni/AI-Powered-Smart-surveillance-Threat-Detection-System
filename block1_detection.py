import cv2
from ultralytics import YOLO

# YOLO model
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

vehicle_classes = ["car","bus","truck","motorcycle"]

vehicle_count = 0
people_count = 0

line_y = 300

object_positions = {}
counted_ids = set()

# -------- MAIN LOOP --------

while True:

    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True)

    for result in results:

        boxes = result.boxes

        if boxes is None:
            continue

        for box in boxes:

            cls = int(box.cls[0])
            label = model.names[cls]

            x1,y1,x2,y2 = map(int,box.xyxy[0])

            center_x = int((x1+x2)/2)
            center_y = int((y1+y2)/2)

            track_id = None
            if box.id is not None:
                track_id = int(box.id[0])

            if track_id is None:
                continue

            # Draw bounding box
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

            cv2.putText(
                frame,
                label,
                (x1,y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,0),
                2
            )

            # -------- VEHICLE + PEOPLE COUNTING --------

            if track_id in object_positions:

                prev_y = object_positions[track_id]

                if prev_y < line_y and center_y >= line_y:

                    if track_id not in counted_ids:

                        counted_ids.add(track_id)

                        if label in vehicle_classes:
                            vehicle_count += 1

                        if label == "person":
                            people_count += 1

            object_positions[track_id] = center_y

    # -------- COUNT LINE --------

    cv2.line(frame,(0,line_y),(640,line_y),(0,0,255),3)

    # -------- DISPLAY COUNTS --------

    cv2.putText(
        frame,
        f"Vehicles: {vehicle_count}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,255),
        3
    )

    cv2.putText(
        frame,
        f"People: {people_count}",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        3
    )

    cv2.imshow("AI Video Analytics",frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()