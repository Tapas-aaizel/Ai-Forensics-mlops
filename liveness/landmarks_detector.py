# -*- coding: utf-8 -*-
"""
Landmarks Detector + Action Tracker
For blink, smile, head-turn, and challenge verification.
Integrates with RobustLivenessDetector GUI.
"""

import cv2 as cv
import numpy as np
import mediapipe as mp
import collections
import time

# ───────── CONFIGURATION ─────────
BLINK_THRESHOLD = 0.60
EYE_AR_CONSEC_FRAMES = 2
USER_FACE_WIDTH = 140
MOVING_AVERAGE_WINDOW = 10

# Eye & Pose Landmark indices (Mediapipe FaceMesh)
LEFT_EYE_IRIS = [474, 475, 476, 477]
RIGHT_EYE_IRIS = [469, 470, 471, 472]
RIGHT_EYE_POINTS = [33, 160, 159, 158, 133, 153, 145, 144]
LEFT_EYE_POINTS = [362, 385, 386, 387, 263, 373, 374, 380]

# ───────── UTILITY CLASSES ─────────
class AngleBuffer:
    """Maintains rolling average of pitch/yaw/roll to smooth noise."""
    def __init__(self, size=40):
        self.size = size
        self.buffer = collections.deque(maxlen=size)

    def add(self, angles):
        self.buffer.append(angles)

    def get_average(self):
        if len(self.buffer) == 0:
            return (0, 0, 0)
        return np.mean(self.buffer, axis=0)


# ───────── LANDMARKS DETECTOR ─────────
class LandmarksDetector:
    """Detects facial landmarks using Mediapipe FaceMesh."""
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            # Lowered confidence thresholds to make detection more robust in variable lighting
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def detect_landmarks(self, frame_rgb):
        """Return list of (x,y) and (x,y,z) landmarks or None."""
        res = self.mp_face_mesh.process(frame_rgb)
        if not res.multi_face_landmarks:
            return None
        h, w, _ = frame_rgb.shape
        mesh2d = np.array([[p.x * w, p.y * h] for p in res.multi_face_landmarks[0].landmark]).astype(int)
        mesh3d = np.array([[p.x, p.y, p.z] for p in res.multi_face_landmarks[0].landmark])
        return {"2d": mesh2d, "3d": mesh3d}


# ───────── POSE / EYE UTILITIES ─────────
def normalize_pitch(pitch):
    if pitch > 180:
        pitch -= 360
    pitch = -pitch
    if pitch < -90:
        pitch = -(180 + pitch)
    elif pitch > 90:
        pitch = 180 - pitch
    return -pitch


def estimate_head_pose(landmarks2d, image_size):
    """Return (pitch, yaw, roll) in degrees."""
    scale = USER_FACE_WIDTH / 150.0
    model_points = np.array([
        (0, 0, 0),
        (0, -330 * scale, -65 * scale),
        (-225 * scale, 170 * scale, -135 * scale),
        (225 * scale, 170 * scale, -135 * scale),
        (-150 * scale, -150 * scale, -125 * scale),
        (150 * scale, -150 * scale, -125 * scale)
    ])

    f = image_size[1]
    c = (image_size[1] / 2, image_size[0] / 2)
    cam = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1]], dtype="double")
    dist = np.zeros((4, 1))
    img_points = np.array([
        landmarks2d[4], landmarks2d[152], landmarks2d[33],
        landmarks2d[263], landmarks2d[61], landmarks2d[291]
    ], dtype="double")

    _, rvec, tvec = cv.solvePnP(model_points, img_points, cam, dist)
    R, _ = cv.Rodrigues(rvec)
    P = np.hstack((R, tvec))
    _, _, _, _, _, _, euler = cv.decomposeProjectionMatrix(P)
    pitch, yaw, roll = euler.flatten()[:3]
    return normalize_pitch(pitch), yaw, roll


def euclidean_distance_3D(points):
    P0, P3, P4, P5, P8, P11, P12, P13 = points
    num = np.linalg.norm(P3 - P13)**3 + np.linalg.norm(P4 - P12)**3 + np.linalg.norm(P5 - P11)**3
    den = 3 * np.linalg.norm(P0 - P8)**3
    return num / den


def blinking_ratio(landmarks3d):
    re = euclidean_distance_3D(landmarks3d[RIGHT_EYE_POINTS])
    le = euclidean_distance_3D(landmarks3d[LEFT_EYE_POINTS])
    return (re + le + 1) / 2


# ───────── ACTION TRACKER ─────────
class ActionTracker:
    """Tracks blink/smile/head actions across frames."""
    def __init__(self, action, min_frames=1, min_confidence=0.35):
        self.action = action
        self.min_frames = min_frames
        self.min_confidence = min_confidence
        self.detections = 0
        self.total_frames = 0
        self.confidences = []
        self.confirmed = False

    def update(self, detected, confidence):
        self.total_frames += 1
        if detected and confidence >= self.min_confidence:
            self.detections += 1
            self.confidences.append(confidence)
        if self.detections >= self.min_frames:
            self.confirmed = True

    def is_confirmed(self):
        return self.confirmed

    def get_stats(self):
        if not self.confidences:
            return {
                "detection_rate": 0.0,
                "avg_confidence": 0.0,
                "detected_frames": self.detections,
                "total_frames": self.total_frames
            }
        return {
            "detection_rate": self.detections / max(1, self.total_frames),
            "avg_confidence": np.mean(self.confidences),
            "detected_frames": self.detections,
            "total_frames": self.total_frames
        }

# ───────── CHALLENGE VERIFICATION ─────────
def verify_challenge(frame, landmarks, challenge):
    """
    Detect if a user performs a given challenge action.
    Returns (detected: bool, confidence: float, debug: dict)
    debug = {"pitch": ..., "yaw": ..., "roll": ...} for pose-based actions.
    """
    mesh2d = landmarks["2d"]
    mesh3d = landmarks["3d"]

    # Default debug
    debug = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}

    # BLINKF
    if challenge == "BLINK":
        ratio = blinking_ratio(mesh3d)
        detected = ratio <= BLINK_THRESHOLD
        confidence = float(max(0.0, min(1.0, 1 - ratio))) 
        return detected, confidence, debug

    # LEFT/RIGHT (support both TURN_* and LOOK_* naming)
    elif challenge in ["TURN_LEFT", "TURN_RIGHT", "LOOK_LEFT", "LOOK_RIGHT"]:
        h, w, _ = frame.shape
        pitch, yaw, roll = estimate_head_pose(mesh2d, (h, w))

        debug = {
            "pitch": float(pitch),
            "yaw": float(yaw),
            "roll": float(roll),
        }

        # TIGHTER thresholds:

        yaw_threshold = 18.0
        yaw_norm = np.clip((abs(yaw) - yaw_threshold) / 20.0, 0, 1)

        detected = (
            (yaw < -yaw_threshold and challenge in ["TURN_LEFT", "LOOK_LEFT"])
            or (yaw > yaw_threshold and challenge in ["TURN_RIGHT", "LOOK_RIGHT"])
        )

        print(
            f"[POSE] {challenge}: pitch={pitch:.2f} yaw={yaw:.2f} roll={roll:.2f} "
            f"-> detected={detected} conf={yaw_norm:.3f}"
        )
        return detected, float(yaw_norm), debug

    # UP/DOWN (map to pitch)
    elif challenge in ["LOOK_UP", "LOOK_DOWN"]:
        h, w, _ = frame.shape
        pitch, yaw, roll = estimate_head_pose(mesh2d, (h, w))

        debug = {
            "pitch": float(pitch),
            "yaw": float(yaw),
            "roll": float(roll),
        }

        pitch_threshold = 12.0  
        pitch_norm = np.clip((abs(pitch) - pitch_threshold) / 18.0, 0, 1)

    
        if challenge == "LOOK_UP":
            detected = pitch > pitch_threshold
        else:  # LOOK_DOWN
            detected = pitch < -pitch_threshold


        print(
            f"[POSE] {challenge}: pitch={pitch:.2f} yaw={yaw:.2f} roll={roll:.2f} "
            f"-> detected={detected} conf={pitch_norm:.3f}"
        )
        return detected, float(pitch_norm), debug

    # SMILE
    elif challenge == "SMILE":
        # Basic mouth aspect ratio heuristic
        mesh2d = landmarks["2d"]
        top_lip = np.mean(mesh2d[61:68], axis=0)
        bottom_lip = np.mean(mesh2d[291:298], axis=0)
        mouth_height = np.linalg.norm(top_lip - bottom_lip)
        mouth_conf = np.clip(mouth_height / 20.0, 0, 1)
        detected = mouth_conf > 0.5
        return detected, float(mouth_conf), debug

    else:
        return False, 0.0, debug


## ───────── FACE-IN-OVAL HEURISTIC (for passive centering hint) ─────────
def face_inside_oval(landmarks, frame_shape, required_ratio: float = 0.75):
    """
    Approximate whether the face is inside a central oval region.
    Returns (inside_bool, inside_ratio).
    """
    h, w, _ = frame_shape
    mesh2d = landmarks["2d"]

    cx, cy = w / 2.0, h / 2.0

    # Slightly smaller than the visible oval so we start warning earlier
    OVAL_RX_FACTOR = 0.22  
    OVAL_RY_FACTOR = 0.32  

    rx, ry = w * OVAL_RX_FACTOR, h * OVAL_RY_FACTOR

    dx = mesh2d[:, 0] - cx
    dy = mesh2d[:, 1] - cy
    vals = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry)

    inside_mask = vals <= 1.0
    inside_count = int(np.count_nonzero(inside_mask))
    ratio = inside_count / float(len(mesh2d))

    inside = ratio >= required_ratio
    return inside, ratio


