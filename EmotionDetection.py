"""
EmotionDetection.py

This script uses the trained CNN model (`emotion_model.h5`) and
MediaPipe face tracking to perform real-time emotion detection
from webcam video feed.

Dependencies:
- TensorFlow / Keras
- OpenCV
- MediaPipe
- NumPy
"""


import cv2
import numpy as np
from tensorflow.keras.models import load_model
from FaceTrackingModule import FaceDetection
import time

model = load_model('Model/emotion_detection_model.h5')

emotion_labels = ['angry', 'happy', 'neutral', 'sad', 'surprised']

pTime = 0

detector = FaceDetection()

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print('Webcam cannot be accessed/opened')
    exit()

while True:
    success, img = cap.read()
    if not success or img is None:
        print('Image cannot be obtained')
        continue

    img, bboxs = detector.findFaces(img)

    for bbox in bboxs:
        x, y, w, h = bbox[1]

        if x < 0 or y < 0 or x + w > img.shape[1] or y + h > img.shape[0]:
            continue

        face_img = img[y:y + h, x:x + w]

        if face_img.size == 0:
            continue

        try:
            gray_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            resized_face = cv2.resize(gray_face, (48, 48))
            normalized_face = resized_face / 255.0
            reshaped_face = np.reshape(normalized_face, (1, 48, 48, 1))

            prediction = model.predict(reshaped_face, verbose=0)
            emotion_index = np.argmax(prediction)
            emotion_text = emotion_labels[emotion_index]

            cv2.rectangle(img, (x, y - 40), (x + w, y), (0, 0, 0), -1)
            cv2.putText(img, emotion_text, (x + 5, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        except Exception as e:
            print("Error processing face:", e)
            continue

    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    cv2.putText(img=img, text='FPS: ' + str(int(fps)), org=(10, 70), fontFace=cv2.FONT_HERSHEY_PLAIN, fontScale=3,
                color=(0, 255, 0), thickness=2)

    cv2.imshow('Emotion Detection', img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
