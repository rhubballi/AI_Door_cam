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

def send_email_alert(image_path):
    try:
        msg = MIMEMultipart()
        msg['Subject'] = 'Security Alert: Unknown Person Detected!'
        msg['From'] = SMTP_USERNAME
        msg['To'] = RECIPIENT_EMAIL

        # Add text
        text = MIMEText("An unknown person was detected at your door at " + 
                       datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        msg.attach(text)

        # Add image
        with open(image_path, 'rb') as f:
            img = MIMEImage(f.read())
            img.add_header('Content-Disposition', 'attachment', filename="visitor.jpg")
            msg.attach(img)

        # Send email
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            server.login(SMTP_USERNAME, SMTP_PASSWORD)
            server.send_message(msg)
        
        print("Alert email sent successfully!")
        return True
    except Exception as e:
        print(f"Failed to send email: {str(e)}")
        return False

# Create visitors directory if it doesn't exist
if not os.path.exists('visitors'):
    os.makedirs('visitors')

# Load face detection cascade
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Initialize camera
cap = cv2.VideoCapture(0)
last_alert_time = datetime.now()
ALERT_COOLDOWN = 60  # Seconds between alerts

print("AI Door Camera is running...")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) > 0:
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(frame, "Visitor Detected!", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            
            # Check if we should send an alert
            current_time = datetime.now()
            if (current_time - last_alert_time).seconds > ALERT_COOLDOWN:
                # Save visitor image
                timestamp = current_time.strftime("%Y%m%d_%H%M%S")
                image_path = f"visitors/visitor_{timestamp}.jpg"
                cv2.imwrite(image_path, frame)
                
                # Send alert
                if send_email_alert(image_path):
                    last_alert_time = current_time
                    print("Alert sent for detected person")

    cv2.imshow('AI Door Camera', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
