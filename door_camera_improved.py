import cv2
import numpy as np
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import face_recognition  # More accurate face recognition

# Email configuration
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_USERNAME = "rakshahubballi08@gmail.com"
SMTP_PASSWORD = "sjer hicl rmis wcmx"
RECIPIENT_EMAIL = "rakshahubballi08@gmail.com"

def load_known_face_encodings():
    known_faces = []
    dataset_path = "Dataset/Raksha"
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset folder not found at {dataset_path}")
        return []
        
    for image_file in os.listdir(dataset_path):
        image_path = os.path.join(dataset_path, image_file)
        try:
            image = face_recognition.load_image_file(image_path)
            encoding = face_recognition.face_encodings(image)
            if len(encoding) > 0:
                known_faces.append(encoding[0])
        except Exception as e:
            print(f"Error loading image {image_path}: {str(e)}")
    
    print(f"Loaded {len(known_faces)} face encodings from dataset")
    return known_faces

def send_email_alert(image_path):
    print("Attempting to send email alert...")
    try:
        msg = MIMEMultipart()
        msg['Subject'] = 'Security Alert: Unknown Person Detected!'
        msg['From'] = SMTP_USERNAME
        msg['To'] = RECIPIENT_EMAIL

        text = MIMEText("An unknown person was detected at your door at " + 
                       datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        msg.attach(text)

        with open(image_path, 'rb') as f:
            img = MIMEImage(f.read())
            img.add_header('Content-Disposition', 'attachment', filename="visitor.jpg")
            msg.attach(img)

        print("Connecting to Gmail...")
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            print("Logging in to Gmail...")
            server.login(SMTP_USERNAME, SMTP_PASSWORD)
            print("Sending email...")
            server.send_message(msg)
        
        print("Alert email sent successfully!")
        return True
    except Exception as e:
        print(f"Failed to send email: {str(e)}")
        return False

# Create necessary directories
if not os.path.exists('visitors'):
    os.makedirs('visitors')

# Load known face encodings
print("Loading known faces from dataset...")
known_face_encodings = load_known_face_encodings()

if len(known_face_encodings) == 0:
    print("Warning: No known faces loaded from dataset!")

# Initialize camera
print("Initializing camera...")
cap = cv2.VideoCapture(0)
last_alert_time = datetime.now()
ALERT_COOLDOWN = 60  # Seconds between alerts

print("\nAI Door Camera is running...")
print("Green Box = Authorized Person (You)")
print("Red Box = Unknown Person")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read from camera")
        break

    # Find all faces in the current frame
    rgb_frame = frame[:, :, ::-1]  # Convert BGR to RGB
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # Check if this face matches any known face
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
        is_known = any(matches) if matches else False

        # Draw box and label
        color = (0, 255, 0) if is_known else (0, 0, 255)  # Green for known, Red for unknown
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        
        label = "Authorized" if is_known else "Unknown Person"
        cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Handle unknown face detection
        if not is_known:
            current_time = datetime.now()
            if (current_time - last_alert_time).seconds > ALERT_COOLDOWN:
                print("\nUnknown person detected!")
                timestamp = current_time.strftime("%Y%m%d_%H%M%S")
                image_path = f"visitors/visitor_{timestamp}.jpg"
                cv2.imwrite(image_path, frame)
                print(f"Saved visitor image to {image_path}")
                
                if send_email_alert(image_path):
                    last_alert_time = current_time

    cv2.imshow('AI Door Camera', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print("Shutting down...")
cap.release()
cv2.destroyAllWindows()
