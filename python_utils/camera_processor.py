"""
Camera Processor — MediaPipe Pose detection in a background thread.

Captures frames from a USB webcam, runs MediaPipe PoseLandmarker (33 landmarks),
draws skeleton overlay, and updates the FusionDetector with results.

Uses the MediaPipe Tasks Vision API (0.10.x+).
"""

import os
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    PoseLandmarksConnections,
    RunningMode,
)

# Pose landmark connections for drawing skeleton
_POSE_CONNECTIONS = PoseLandmarksConnections.POSE_LANDMARKS

# Model path — look next to this script
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pose_landmarker_lite.task')


def _draw_landmarks(frame, landmarks, connections, w, h):
    """Draw pose landmarks and connections on a BGR frame."""
    points = {}
    for i, lm in enumerate(landmarks):
        px, py = int(lm.x * w), int(lm.y * h)
        points[i] = (px, py)
        vis = lm.visibility if hasattr(lm, 'visibility') else 1.0
        if vis > 0.5:
            cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)

    for conn in connections:
        start_idx = conn.start
        end_idx = conn.end
        if start_idx in points and end_idx in points:
            cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 0), 2)


class CameraProcessor:
    """Runs MediaPipe Pose detection on webcam frames in a background thread."""

    def __init__(self, fusion_detector, camera_index=0,
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.fusion = fusion_detector
        self.camera_index = camera_index
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.running = False
        self._thread = None

    def start(self):
        """Start the camera processing thread."""
        if not os.path.exists(_MODEL_PATH):
            print(f"[Camera] Error: Model not found at {_MODEL_PATH}")
            print("[Camera] Download it with:")
            print("  curl -L -o python_utils/pose_landmarker_lite.task "
                  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
            return
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        """Signal the camera thread to stop."""
        self.running = False

    def _run(self):
        """Main camera loop — runs in background thread."""
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print(f"[Camera] Error: Could not open camera {self.camera_index}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fps_counter = 0
        fps_start = time.time()

        print(f"[Camera] Opened camera {self.camera_index} ({w}x{h})")

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

        with PoseLandmarker.create_from_options(options) as landmarker:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # Convert BGR to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = int(time.time() * 1000)
                results = landmarker.detect_for_video(mp_image, timestamp_ms)

                detected = False
                confidence = 0.0
                landmarks_array = None

                if results.pose_landmarks and len(results.pose_landmarks) > 0:
                    lms = results.pose_landmarks[0]  # First detected person
                    detected = True

                    visibilities = [lm.visibility for lm in lms]
                    confidence = sum(visibilities) / len(visibilities)

                    landmarks_array = np.array([
                        [lm.x, lm.y, lm.z, lm.visibility]
                        for lm in lms
                    ])

                    _draw_landmarks(frame, lms, _POSE_CONNECTIONS, w, h)

                # Draw fusion state overlay
                state_info = self.fusion.get_state()
                state_name = state_info['state'].value
                color_map = {
                    'ABSENT': (128, 128, 128),
                    'VISIBLE': (0, 255, 0),
                    'OCCLUDED': (0, 165, 255),
                }
                color = color_map.get(state_name, (255, 255, 255))
                cv2.putText(frame, f"State: {state_name}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

                if state_info['csi_detected']:
                    cv2.putText(frame, "CSI: PRESENT", (10, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    cv2.putText(frame, "CSI: EMPTY", (10, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # FPS
                fps_counter += 1
                elapsed = time.time() - fps_start
                if elapsed >= 1.0:
                    with self.fusion.lock:
                        self.fusion.camera_fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_start = time.time()

                self.fusion.update_camera(detected, confidence, landmarks_array, frame)

        cap.release()
        print("[Camera] Camera released.")
