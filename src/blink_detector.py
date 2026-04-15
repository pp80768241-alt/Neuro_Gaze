"""Blink and wink detection using the eye aspect ratio."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

from src.utils import FaceLandmarks, Point, euclidean_distance


def eye_aspect_ratio(points: Sequence[Point]) -> float:
    """Compute the classic EAR metric from six eye contour points."""
    if len(points) != 6:
        raise ValueError("EAR expects six eye contour points.")
    vertical_1 = euclidean_distance(points[1], points[5])
    vertical_2 = euclidean_distance(points[2], points[4])
    horizontal = euclidean_distance(points[0], points[3]) or 1.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


@dataclass
class BlinkDetector:
    """Stateful blink detector with simple temporal smoothing."""

    blink_threshold: float = 0.21
    wink_ratio_gap: float = 0.08
    consecutive_frames: int = 2
    counters: Dict[int, Dict[str, int]] = field(default_factory=dict)

    def _get_counter(self, face_id: int) -> Dict[str, int]:
        if face_id not in self.counters:
            self.counters[face_id] = {"left": 0, "right": 0}
        return self.counters[face_id]

    def detect_blink(self, landmarks: FaceLandmarks) -> bool:
        left_ear, right_ear = _extract_ears(landmarks)
        counter = self._get_counter(landmarks.face_id)
        both_closed = left_ear < self.blink_threshold and right_ear < self.blink_threshold
        counter["left"] = counter["left"] + 1 if left_ear < self.blink_threshold else 0
        counter["right"] = counter["right"] + 1 if right_ear < self.blink_threshold else 0
        return both_closed and min(counter["left"], counter["right"]) >= self.consecutive_frames

    def detect_wink(self, landmarks: FaceLandmarks) -> bool:
        left_ear, right_ear = _extract_ears(landmarks)
        counter = self._get_counter(landmarks.face_id)
        left_closed = left_ear < self.blink_threshold
        right_closed = right_ear < self.blink_threshold
        asymmetry = abs(left_ear - right_ear) >= self.wink_ratio_gap
        if left_closed and not right_closed:
            counter["left"] += 1
        elif right_closed and not left_closed:
            counter["right"] += 1
        else:
            counter["left"] = 0
            counter["right"] = 0
        return asymmetry and max(counter["left"], counter["right"]) >= self.consecutive_frames


def _extract_ears(landmarks: FaceLandmarks) -> Tuple[float, float]:
    left_points = [landmarks.get(f"left_eye_{idx}") for idx in range(6)]
    right_points = [landmarks.get(f"right_eye_{idx}") for idx in range(6)]
    if any(point is None for point in left_points + right_points):
        return 1.0, 1.0
    return eye_aspect_ratio(left_points), eye_aspect_ratio(right_points)


_DEFAULT_DETECTOR = BlinkDetector()


def detect_blink(landmarks: FaceLandmarks) -> bool:
    return _DEFAULT_DETECTOR.detect_blink(landmarks)


def detect_wink(landmarks: FaceLandmarks) -> bool:
    return _DEFAULT_DETECTOR.detect_wink(landmarks)
