import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, FaceLandmarker, FaceLandmarkerOptions, RunningMode
import time
import os
import numpy as np

class HandDetector:
    def __init__(self, model_path="hand_landmarker.task", max_hands=1, detection_con=0.3, track_con=0.3):
        self.model_path = model_path
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.track_con = track_con
        
        if not os.path.isabs(self.model_path):
            self.model_path = os.path.join(os.path.dirname(__file__), self.model_path)

        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = HandLandmarkerOptions(
            base_options=base_options,
            running_mode=RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.detection_con,
            min_hand_presence_confidence=self.track_con
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.results = None
        self.lm_list = []

    def find_hands(self, img, timestamp_ms, draw=True):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        self.results = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if self.results.hand_landmarks:
            for hand_lms in self.results.hand_landmarks:
                if draw:
                    self._draw_landmarks(img, hand_lms)
        return img

    def _draw_landmarks(self, img, hand_lms):
        h, w, _ = img.shape
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)
        ]
        for lm in hand_lms:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(img, (cx, cy), 3, (255, 0, 255), cv2.FILLED)
        for s, e in connections:
            cv2.line(img, (int(hand_lms[s].x * w), int(hand_lms[s].y * h)),
                     (int(hand_lms[e].x * w), int(hand_lms[e].y * h)), (0, 255, 0), 1)

    def find_position(self, img, hand_no=0):
        self.lm_list = []
        if self.results and self.results.hand_landmarks:
            if hand_no < len(self.results.hand_landmarks):
                for id, lm in enumerate(self.results.hand_landmarks[hand_no]):
                    h, w, _ = img.shape
                    self.lm_list.append([id, int(lm.x * w), int(lm.y * h)])
        return self.lm_list

class FaceDetector:
    def __init__(self, model_path="face_landmarker.task", max_faces=5, detection_con=0.3, track_con=0.3):
        self.model_path = model_path
        if not os.path.isabs(self.model_path):
            self.model_path = os.path.join(os.path.dirname(__file__), self.model_path)

        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=detection_con,
            min_face_presence_confidence=track_con
        )
        self.landmarker = FaceLandmarker.create_from_options(options)
        self.results = None

    def find_faces(self, img, timestamp_ms, draw=True):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        self.results = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if self.results.face_landmarks and draw:
            for face_lms in self.results.face_landmarks:
                h, w, _ = img.shape
                for i in range(0, 468, 40): # Sparse points
                    lm = face_lms[i]
                    cv2.circle(img, (int(lm.x * w), int(lm.y * h)), 2, (0, 255, 255), cv2.FILLED)
        return img

    def get_tilts(self):
        tilts = []
        if not self.results or not self.results.face_landmarks:
            return tilts
        for face_lms in self.results.face_landmarks:
            dx = face_lms[263].x - face_lms[33].x
            dy = face_lms[263].y - face_lms[33].y
            tilts.append(np.degrees(np.arctan2(dy, dx)))
        return tilts

class MotionDetector:
    def __init__(self, threshold=20, min_area=500):
        self.threshold = threshold
        self.min_area = min_area
        self.prev_frame = None

    def detect(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if self.prev_frame is None:
            self.prev_frame = gray
            return [], img

        frame_delta = cv2.absdiff(self.prev_frame, gray)
        thresh = cv2.threshold(frame_delta, self.threshold, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        # Find contours of moving areas
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        motion_hotspots = []
        for contour in contours:
            if cv2.contourArea(contour) < self.min_area:
                continue
            (x, y, w, h) = cv2.boundingRect(contour)
            motion_hotspots.append({'pos': (x + w//2, y + h//2), 'size': (w, h), 'area': cv2.contourArea(contour)})
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)

        self.prev_frame = gray
        return motion_hotspots, img
