from __future__ import annotations

from src.utils import FaceLandmarks


def make_face_landmarks(landmarks_px, face_id: int = 0, bbox=(0, 0, 100, 100)):
    return FaceLandmarks(face_id=face_id, bbox=bbox, landmarks_px=landmarks_px)
