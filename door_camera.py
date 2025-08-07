import cv2
import numpy as np
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from datetime import datetime

# Email configuration
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_USERNAME = "rakshahubballi08@gmail.com"
SMTP_PASSWORD = "sjer hicl rmis wcmx"  # Gmail App Password
RECIPIENT_EMAIL = "rakshahubballi08@gmail.com"
import smtplib
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from datetime import datetime

# Email configuration
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_USERNAME = "rakshahubballi08@gmail.com"
SMTP_PASSWORD = ""  # You'll need to generate an App Password from Google Account
RECIPIENT_EMAIL = "rakshahubballi08@gmail.com"

def send_email_alert(image_path):
    try:
        # Create the email message
        msg = MIMEMultipart()
        msg['Subject'] = 'Security Alert: Unknown Person Detected!'
        msg['From'] = SMTP_USERNAME
        msg['To'] = RECIPIENT_EMAIL

        # Add text to email
        text = MIMEText("An unknown person was detected at your door at " + 
                       datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        msg.attach(text)

        # Add image to email
        with open(image_path, 'rb') as f:
            img = MIMEImage(f.read())
            img.add_header('Content-Disposition', 'attachment', filename="visitor.jpg")
            msg.attach(img)

        # Send the email
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            server.login(SMTP_USERNAME, SMTP_PASSWORD)
            server.send_message(msg)
        
        print("Alert email sent successfully!")
        return True
    except Exception as e:
        print(f"Failed to send email: {str(e)}")
        return False

def draw_rectangle(img, rect):
    (x, y, w, h) = rect
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

def draw_text(img, text, x, y):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 255, 0), 2)

def prepare_training_data(data_folder_path):
    dirs = os.listdir(data_folder_path)
    faces = []
    labels = []
    
    for dir_name in dirs:
        label = int(dirs.index(dir_name))
        subject_dir_path = os.path.join(data_folder_path, dir_name)
        subject_images_names = os.listdir(subject_dir_path)
        
        for image_name in subject_images_names:
            image_path = os.path.join(subject_dir_path, image_name)
            image = cv2.imread(image_path)
            
            if image is None:
                continue
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
            faces_rect = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces_rect) != 1:
                continue
            
            (x, y, w, h) = faces_rect[0]
            face = gray[y:y + h, x:x + w]
            face = cv2.resize(face, (100, 100))
            
            faces.append(face)
            labels.append(label)
    
    return faces, labels

# Create directory for storing visitor images
if not os.path.exists('visitors'):
    os.makedirs('visitors')

print("Preparing data...")
faces, labels = prepare_training_data("Dataset")
print("Data prepared")

print("Total faces: ", len(faces))
print("Total labels: ", len(labels))

face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.train(faces, np.array(labels))
print("Training completed")

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

# Variables for unknown person detection
last_alert_time = datetime.now()
ALERT_COOLDOWN = 60  # Minimum seconds between alerts

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_rect = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces_rect:
        face = gray[y:y + h, x:x + w]
        face = cv2.resize(face, (100, 100))
        
        try:
            label, confidence = face_recognizer.predict(face)
            
            # If confidence is high (lower number is better), it's a known person
            if confidence < 100:
                person_name = os.listdir("Dataset")[label]
                status = f"{person_name} - {confidence:.2f}"
            else:
                status = "Unknown Person!"
                # Check if enough time has passed since last alert
                current_time = datetime.now()
                if (current_time - last_alert_time).seconds > ALERT_COOLDOWN:
                    # Save the visitor's image
                    timestamp = current_time.strftime("%Y%m%d_%H%M%S")
                    image_path = f"visitors/visitor_{timestamp}.jpg"
                    cv2.imwrite(image_path, frame)
                    
                    # Send email alert
                    if send_email_alert(image_path):
                        last_alert_time = current_time
            
            draw_rectangle(frame, (x, y, w, h))
            draw_text(frame, status, x, y-5)
            
        except Exception as e:
            print(f"Error during face recognition: {str(e)}")
            continue
    
    cv2.imshow('AI Door Camera', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
