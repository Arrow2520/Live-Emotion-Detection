"""
FaceTrackingModule.py

This module uses MediaPipe to detect and track faces in real-time
video streams. It returns bounding box coordinates and face landmarks
which are used in emotion detection.
"""

import cv2
import time
import mediapipe as mp


class FaceDetection:
    def __init__(self, detectCon=0.5, model=0):
        self.detectCon = detectCon
        self.model = model

        self.mpFaceDetection = mp.solutions.face_detection
        self.mpDraw = mp.solutions.drawing_utils
        self.faceDetection = self.mpFaceDetection.FaceDetection(
            min_detection_confidence=self.detectCon,
            model_selection=self.model
        )

    def findFaces(self, img, draw=False):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.faceDetection.process(imgRGB)
        # print(results)

        bboxes = []
        if self.results.detections:
            for id, detection in enumerate(self.results.detections):
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, ic = img.shape
                bbox = int(bboxC.xmin * iw), int(bboxC.ymin * ih), int(bboxC.width * iw), int(bboxC.height * ih)
                bboxes.append([id, bbox, detection.score])
                self.fancyDraw(img, bbox)

                # cv2.putText(img=img, text=str(int(detection.score[0] * 100)) + '%', org=(bbox[0], bbox[1] - 20),
                #           fontFace=cv2.FONT_HERSHEY_PLAIN,
                #         fontScale=3, color=(255, 0, 255), thickness=2)

        return img, bboxes

    def fancyDraw(self, img, bbox, l=30, t=5, rt=1):
        x, y, w, h = bbox
        x1, y1 = x + w, y + h

        cv2.rectangle(img, bbox, (255, 0, 255), rt)

        # Top Left
        cv2.line(img, (x, y), (x + l, y), (255, 0, 255), t)
        cv2.line(img, (x, y), (x, y + l), (255, 0, 255), t)

        # Top Right
        cv2.line(img, (x1, y), (x1 - l, y), (255, 0, 255), t)
        cv2.line(img, (x1, y), (x1, y + l), (255, 0, 255), t)

        # Bottom Left
        cv2.line(img, (x, y1), (x + l, y1), (255, 0, 255), t)
        cv2.line(img, (x, y1), (x, y1 - l), (255, 0, 255), t)

        # Bottom Left
        cv2.line(img, (x1, y1), (x1 - l, y1), (255, 0, 255), t)
        cv2.line(img, (x1, y1), (x1, y1 - l), (255, 0, 255), t)
        return img


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        exit()
    b = []
    pTime = 0
    detector = FaceDetection()
    while True:
        success, img = cap.read()
        if not success or img is None:
            print("Warning: Failed to grab frame.")
            break
        img, b = detector.findFaces(img)

        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img=img, text='FPS: ' + str(int(fps)), org=(10, 70), fontFace=cv2.FONT_HERSHEY_PLAIN, fontScale=3,
                    color=(0, 255, 0), thickness=2)

        cv2.imshow('Image', img)

        # Press 'q' to quit
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break


if __name__ == '__main__':
    main()