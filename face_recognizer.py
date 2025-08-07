import cv2, numpy as np
import os

def draw_rectangle(img, rect):
    (x, y, w, h) = rect
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

def draw_text(img, text, x, y):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 255, 0), 2)

# Get the training data we previously made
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

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_rect = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces_rect:
        face = gray[y:y + h, x:x + w]
        face = cv2.resize(face, (100, 100))
        
        label, confidence = face_recognizer.predict(face)
        
        draw_rectangle(frame, (x, y, w, h))
        
        # Get the name of the person (folder name from dataset)
        person_name = os.listdir("Dataset")[label]
        draw_text(frame, f"{person_name} - {confidence:.2f}", x, y-5)
    
    cv2.imshow('Face Recognition', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
