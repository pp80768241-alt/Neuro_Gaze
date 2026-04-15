"""Pupil and iris-derived cognitive load indicators."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Deque, Dict, Optional

import numpy as np

from src.utils import FaceLandmarks, euclidean_distance


class PupilMonitor:
    """Track normalized pupil size and short-term change over time."""

    def __init__(self, history_size: int = 30):
        self.history: Dict[int, Deque[float]] = defaultdict(lambda: deque(maxlen=history_size))

    def measure_pupil_size(self, landmarks: FaceLandmarks) -> float:
        left = _iris_diameter(landmarks, "left")
        right = _iris_diameter(landmarks, "right")
        values = [value for value in [left, right] if value is not None]
        if not values:
            return 0.0
        size = float(np.mean(values))
        self.history[landmarks.face_id].append(size)
        return size

    def dilation_rate(self, face_id: int) -> float:
        samples = list(self.history[face_id])
        if len(samples) < 2:
            return 0.0
        return float(samples[-1] - samples[0]) / max(len(samples) - 1, 1)


def _iris_diameter(landmarks: FaceLandmarks, prefix: str) -> Optional[float]:
    left = landmarks.get(f"{prefix}_iris_left")
    right = landmarks.get(f"{prefix}_iris_right")
    eye_outer = landmarks.get(f"{prefix}_eye_outer")
    eye_inner = landmarks.get(f"{prefix}_eye_inner")
    if not all([left, right, eye_outer, eye_inner]):
        return None
    iris_diameter = euclidean_distance(left, right)
    eye_width = euclidean_distance(eye_outer, eye_inner) or 1.0
    return iris_diameter / eye_width


_DEFAULT_MONITOR = PupilMonitor()


def measure_pupil_size(landmarks: FaceLandmarks) -> float:
    return _DEFAULT_MONITOR.measure_pupil_size(landmarks)
