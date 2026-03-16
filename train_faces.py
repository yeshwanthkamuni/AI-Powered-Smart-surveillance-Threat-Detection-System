import cv2
import os
import numpy as np

dataset_path = "faces"

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

faces = []
labels = []
names = {}

label_id = 0

print("Starting face training...\n")

for person_name in os.listdir(dataset_path):

    person_folder = os.path.join(dataset_path, person_name)

    if not os.path.isdir(person_folder):
        continue

    print(f"Processing person: {person_name}")

    names[label_id] = person_name

    for image_name in os.listdir(person_folder):

        img_path = os.path.join(person_folder, image_name)

        img = cv2.imread(img_path)

        if img is None:
            print("Skipping invalid image:", img_path)
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces_detected = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(30,30)
        )

        if len(faces_detected) == 0:
            print("No face detected in:", image_name)

        for (x,y,w,h) in faces_detected:

            face_img = gray[y:y+h, x:x+w]

            # normalize face size
            face_img = cv2.resize(face_img,(200,200))

            faces.append(face_img)
            labels.append(label_id)

    label_id += 1


if len(faces) == 0:
    print("ERROR: No faces found in dataset.")
    exit()

print("\nTraining model...")

recognizer = cv2.face.LBPHFaceRecognizer_create(
    radius=1,
    neighbors=8,
    grid_x=8,
    grid_y=8
)

recognizer.train(faces, np.array(labels))

recognizer.save("face_model.yml")

np.save("face_labels.npy", names)

print("\nTraining complete!")
print("Faces trained:", len(faces))
print("People:", names)