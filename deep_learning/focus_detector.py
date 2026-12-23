"""Per-frame attention check: is a face in view and are the eyes open?

Two interchangeable backends, both returning (is_focused, reason):

* LandmarkerBackend - MediaPipe Tasks FaceLandmarker (478 landmarks) and the
  Eye Aspect Ratio, EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|). Eyes count as
  closed below EAR_THRESHOLD. Needs `mediapipe` and a 3.7 MB .task file.
* HaarBackend - OpenCV's bundled Haar cascades (face + eyes). No downloads,
  only needs opencv-python-headless. Less precise, used as the fallback.

The legacy `mp.solutions.face_mesh` API the first version used was removed
from MediaPipe >= 0.10.30, and older wheels pin numpy<2, so the Tasks API is
used instead. Same landmark indices, same EAR maths.

Each backend holds native, non-thread-safe state: create one per user session.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# MediaPipe face-mesh landmark indices: [outer/inner corner, 2 upper lid, inner/outer corner, 2 lower lid]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
EAR_THRESHOLD = 0.20


def eye_aspect_ratio(points: np.ndarray) -> float:
    """points: (6, 2) array ordered p1..p6."""
    v1 = np.linalg.norm(points[1] - points[5])
    v2 = np.linalg.norm(points[2] - points[4])
    hor = np.linalg.norm(points[0] - points[3])
    return 0.0 if hor == 0 else float((v1 + v2) / (2.0 * hor))


class HaarBackend:
    name = "haar"

    def __init__(self):
        base = Path(cv2.data.haarcascades)
        self.face = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_default.xml"))
        self.eyes = cv2.CascadeClassifier(str(base / "haarcascade_eye.xml"))
        if self.face.empty() or self.eyes.empty():
            raise RuntimeError("OpenCV Haar cascades not found")

    def face_box(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            return None, gray
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return (int(x), int(y), int(w), int(h)), gray

    def process(self, frame):
        box, gray = self.face_box(frame)
        if box is None:
            return False, "No face detected"
        x, y, w, h = box
        upper = gray[y : y + h // 2 + h // 8, x : x + w]
        eyes = self.eyes.detectMultiScale(upper, scaleFactor=1.1, minNeighbors=6, minSize=(w // 10, w // 10))
        if len(eyes) == 0:
            return False, "Eyes closed"
        return True, "Focused"


class LandmarkerBackend:
    name = "landmarker"

    def __init__(self, model_path: str | Path):
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp_image = __import__("mediapipe").Image
        self._mp_format = __import__("mediapipe").ImageFormat.SRGB
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)

    def _landmarks(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect(self._mp_image(image_format=self._mp_format, data=np.ascontiguousarray(rgb)))
        return res.face_landmarks[0] if res.face_landmarks else None

    def face_box(self, frame):
        lms = self._landmarks(frame)
        if lms is None:
            return None, None
        h, w = frame.shape[:2]
        xs = [p.x * w for p in lms]
        ys = [p.y * h for p in lms]
        x1, y1 = int(max(0, min(xs))), int(max(0, min(ys)))
        return (x1, y1, int(max(xs)) - x1, int(max(ys)) - y1), None

    def process(self, frame):
        lms = self._landmarks(frame)
        if lms is None:
            return False, "No face detected"
        h, w = frame.shape[:2]

        def pts(idx):
            return np.array([[lms[i].x * w, lms[i].y * h] for i in idx])

        ear = (eye_aspect_ratio(pts(LEFT_EYE)) + eye_aspect_ratio(pts(RIGHT_EYE))) / 2.0
        if ear < EAR_THRESHOLD:
            return False, "Eyes closed"
        return True, "Focused"


def make_backend(preference: str = "auto", landmarker_model: str | Path | None = None):
    """Build the best available backend. 'auto' tries the landmarker, then Haar."""
    if preference in ("auto", "landmarker"):
        try:
            if landmarker_model and Path(landmarker_model).is_file():
                return LandmarkerBackend(landmarker_model)
            if preference == "landmarker":
                raise FileNotFoundError(f"face landmarker model not found: {landmarker_model}")
        except ImportError:
            if preference == "landmarker":
                raise
            log.info("mediapipe not installed; using OpenCV Haar focus backend")
    return HaarBackend()


class FocusDetector:
    """Kept for backwards compatibility with the original API."""

    def __init__(self, backend=None):
        self.backend = backend or make_backend()

    def process(self, frame):
        return self.backend.process(frame)
