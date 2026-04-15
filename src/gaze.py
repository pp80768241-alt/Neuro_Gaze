"""Gaze estimation and affine calibration helpers."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from src.utils import FaceLandmarks, Point, clamp_point


def calibrate_gaze(
    raw_points: Sequence[Point], screen_points: Sequence[Point]
) -> np.ndarray:
    """Fit a 2D affine transform from raw gaze ratios to screen coordinates."""
    if len(raw_points) < 3 or len(screen_points) < 3:
        raise ValueError("At least three corresponding points are required for calibration.")
    raw = np.asarray(raw_points, dtype=float)
    screen = np.asarray(screen_points, dtype=float)
    design = np.column_stack([raw[:, 0], raw[:, 1], np.ones(len(raw))])
    matrix, _, _, _ = np.linalg.lstsq(design, screen, rcond=None)
    return matrix.T


def apply_calibration(raw_point: Point, transform: Optional[np.ndarray]) -> Point:
    if transform is None:
        return raw_point
    vec = np.array([raw_point[0], raw_point[1], 1.0], dtype=float)
    mapped = transform @ vec
    return float(mapped[0]), float(mapped[1])


def estimate_gaze(
    landmarks: FaceLandmarks,
    screen_size: Tuple[int, int] = (1920, 1080),
    calibration_matrix: Optional[np.ndarray] = None,
) -> Point:
    """Estimate a coarse on-screen gaze point using iris offsets inside the eyes."""
    left_corner = landmarks.get("left_eye_outer")
    right_corner = landmarks.get("right_eye_outer")
    left_inner = landmarks.get("left_eye_inner")
    right_inner = landmarks.get("right_eye_inner")
    left_iris = landmarks.get("left_iris_center")
    right_iris = landmarks.get("right_iris_center")

    if not all([left_corner, right_corner, left_inner, right_inner, left_iris, right_iris]):
        width, height = screen_size
        return width / 2.0, height / 2.0

    left_horizontal = _axis_ratio(left_corner, left_inner, left_iris, axis=0)
    right_horizontal = _axis_ratio(right_inner, right_corner, right_iris, axis=0)
    left_vertical = _vertical_ratio(landmarks, "left")
    right_vertical = _vertical_ratio(landmarks, "right")

    raw_ratio = (
        float(np.mean([left_horizontal, right_horizontal])),
        float(np.mean([left_vertical, right_vertical])),
    )
    mapped = apply_calibration(raw_ratio, calibration_matrix)
    if calibration_matrix is None:
        width, height = screen_size
        mapped = raw_ratio[0] * width, raw_ratio[1] * height
    return clamp_point(mapped, screen_size[0], screen_size[1])


def _axis_ratio(start: Point, end: Point, iris: Point, axis: int) -> float:
    denom = (end[axis] - start[axis]) or 1.0
    return float(np.clip((iris[axis] - start[axis]) / denom, 0.0, 1.0))


def _vertical_ratio(landmarks: FaceLandmarks, prefix: str) -> float:
    top = landmarks.get(f"{prefix}_eye_top")
    bottom = landmarks.get(f"{prefix}_eye_bottom")
    iris = landmarks.get(f"{prefix}_iris_center")
    if not all([top, bottom, iris]):
        return 0.5
    denom = (bottom[1] - top[1]) or 1.0
    return float(np.clip((iris[1] - top[1]) / denom, 0.0, 1.0))
