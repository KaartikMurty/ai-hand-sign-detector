import os, time, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),
               (11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand_landmarker.task (one time)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


class HandTracker:
    def __init__(self):
        ensure_model()
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self._last_ts = 0

    def process(self, frame_bgr):
        """Returns the 21 landmarks of the first hand, or None."""
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.time() * 1000), self._last_ts + 1)
        self._last_ts = ts
        res = self.landmarker.detect_for_video(img, ts)
        return res.hand_landmarks[0] if res.hand_landmarks else None


def draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 200, 0), 2)
    for p in pts:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)


def landmarks_to_array(landmarks):
    """MediaPipe landmarks -> (21, 3) float array."""
    return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)


def normalize_pose(pts):
    """(21, 3) -> 63 numbers, independent of hand position and size."""
    pts = np.array(pts, dtype=np.float32)
    pts -= pts[0]                      # wrist becomes the origin
    scale = np.abs(pts).max()
    if scale > 0:
        pts /= scale                   # normalise hand size
    return pts.flatten()


def extract_features(landmarks):
    return normalize_pose(landmarks_to_array(landmarks))


def motion_features(seq, T=30):
    """seq: (n, 21, 3) frames of one clip -> one feature vector.
    Resampled to T frames; includes hand pose plus wrist/fingertip paths."""
    seq = np.asarray(seq, dtype=np.float32)
    idx = np.linspace(0, len(seq) - 1, T).round().astype(int)
    seq = seq[idx]
    size = max(float(np.linalg.norm(seq[0, 9, :2] - seq[0, 0, :2])), 1e-6)
    wrist = (seq[:, 0, :2] - seq[0, 0, :2]) / size                  # (T, 2)
    tips = (seq[:, [8, 20], :2] - seq[0, 0, :2]) / size             # index + pinky tips
    pose = np.stack([normalize_pose(f) for f in seq])               # (T, 63)
    return np.concatenate([pose.ravel(), wrist.ravel(), tips.ravel()])


def motion_amount(seq):
    """How far the index/pinky tips travelled, in units of hand size."""
    seq = np.asarray(seq, dtype=np.float32)
    size = max(float(np.linalg.norm(seq[0, 9, :2] - seq[0, 0, :2])), 1e-6)
    tips = seq[:, [8, 20], :2]
    return float(np.linalg.norm(np.ptp(tips, axis=0), axis=-1).max() / size)
