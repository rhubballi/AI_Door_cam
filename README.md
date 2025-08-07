# AI Door Camera System

An intelligent door camera system that uses facial recognition to identify authorized persons and send email alerts when unknown people are detected.

## Features

- Face detection and recognition
- Authorized person identification
- Email alerts for unknown visitors
- Image capture and storage of unknown visitors
- Real-time video feed with visual indicators

## Requirements

- Python 3.x
- OpenCV (opencv-python)
- NumPy
- A webcam
- Gmail account for sending alerts

## Setup

1. Install required packages:
```bash
pip install opencv-python numpy
```

2. Configure email settings:
- Update the email configuration in `door_camera.py`
- Set up Gmail App Password for authentication

3. Create a dataset:
```bash
python face_capture.py
```
- Enter your name when prompted
- Let it capture multiple angles of your face
- Press 'Esc' to stop capturing

4. Run the door camera:
```bash
python door_camera.py
```

## How it Works

1. The system first captures a dataset of authorized faces using `face_capture.py`
2. The main program `door_camera.py` loads this dataset and trains a face recognizer
3. When running:
   - Green box: Authorized person recognized
   - Red box: Unknown person detected
4. When an unknown person is detected:
   - Their image is saved in the 'visitors' folder
   - An email alert is sent to the configured address

## Files

- `face_capture.py`: Create dataset of authorized faces
- `door_camera.py`: Main door camera program
- `haarcascade_frontalface_default.xml`: Face detection cascade classifier

## Author

- Raksha

## License

This project is licensed under the MIT License - see the LICENSE file for details.
