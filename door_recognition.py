import cv2
import numpy as np
import os
from datetime import datetime

def load_known_face(image_path):
    """Load and preprocess a face image"""
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (100, 100))

def compare_faces(face1, face2):
    """Compare two face images and return similarity score"""
    return np.mean(cv2.matchTemplate(face1, face2, cv2.TM_CCOEFF_NORMED))

# Load the dataset
print("Loading dataset...")
dataset_path = "Dataset/Raksha"  # Path to your face images
known_faces = []

if os.path.exists(dataset_path):
    for image_name in os.listdir(dataset_path):
        image_path = os.path.join(dataset_path, image_name)
        face = load_known_face(image_path)
        known_faces.append(face)
    print(f"Loaded {len(known_faces)} images from dataset")
else:
    print("Dataset not found! Please run face_capture.py first")
    exit()

# Initialize camera and face detection
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

print("\nAI Door Camera is running...")
print("Green box = Authorized person (You)")
print("Red box = Unknown person")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Extract and process face
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (100, 100))

        # Compare with known faces
        max_similarity = 0
        for known_face in known_faces:
            similarity = compare_faces(face, known_face)
            max_similarity = max(max_similarity, similarity)

        # Determine if face is known
        if max_similarity > 0.5:  # Threshold for recognition
            color = (0, 255, 0)  # Green
            name = "Raksha (Authorized)"
        else:
            color = (0, 0, 255)  # Red
            name = "Unknown Person"

        # Draw rectangle and name
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(frame, f"Match: {max_similarity:.2f}", (x, y+h+25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow('AI Door Camera', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
