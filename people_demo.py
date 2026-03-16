import cv2
from people_gender_detector import detect_people_gender

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    frame, total, male, female = detect_people_gender(frame)

    cv2.putText(frame,
                f"People: {total}  Male: {male}  Female: {female}",
                (10,30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,255),
                2)

    cv2.imshow("People Detection",frame)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()