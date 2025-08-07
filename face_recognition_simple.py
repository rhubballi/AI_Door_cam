import cv2
import numpy as np
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from datetime import datetime

def prepare_training_data(data_folder_path):
    faces = []
    labels = []
    names = []
    
    print(f"\nLoading faces from {data_folder_path}")
    for person_name in os.listdir(data_folder_path):
        person_path = os.path.join(data_folder_path, person_name)
        if not os.path.isdir(person_path):
            continue
            
        print(f"Loading images for {person_name}")
        label = len(names)
        names.append(person_name)
        
        for image_name in os.listdir(person_path):
            image_path = os.path.join(person_path, image_name)
            image = cv2.imread(image_path)
            
            if image is None:
                continue
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            face = cv2.resize(gray, (100, 100))
            
            faces.append(face)
            labels.append(label)
    
    return faces, labels, names

# Create necessary directories
if not os.path.exists('visitors'):
    os.makedirs('visitors')

print("Loading face dataset...")
dataset_path = "Dataset"

# Load and train face recognizer
faces, labels, names = prepare_training_data(dataset_path)

if len(faces) == 0:
    print("No faces found in dataset! Please run face_capture.py first.")
    exit()

print(f"\nLoaded {len(faces)} images for {len(names)} people:")
for name in names:
    print(f"- {name}")

print("\nTraining face recognizer...")
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))
print("Training completed!")

# Initialize camera
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

print("\nAI Door Camera is running...")
print("Green box = Authorized person")
print("Red box = Unknown person")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        face_roi = cv2.resize(face_roi, (100, 100))
        
        try:
            label, confidence = recognizer.predict(face_roi)
            
            if confidence < 70:  # Lower threshold for better recognition
                name = names[label]
                color = (0, 255, 0)  # Green for known face
                cv2.putText(frame, f"{name} ({confidence:.0f})", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            else:
                name = "Unknown"
                color = (0, 0, 255)  # Red for unknown face
                cv2.putText(frame, "Unknown Person", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
        except Exception as e:
            print(f"Error in recognition: {e}")
    
    cv2.imshow('AI Door Camera', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
