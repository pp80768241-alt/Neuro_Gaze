"""Shared helpers and lightweight data structures for NeuroGaze."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


Point = Tuple[float, float]


class CameraError(RuntimeError):
    """Raised when the webcam cannot provide frames."""


class TrackerError(RuntimeError):
    """Raised when a face tracker backend cannot be initialized."""


@dataclass
class FaceLandmarks:
    """Normalized and pixel landmarks for one tracked face."""

    face_id: int
    bbox: Tuple[int, int, int, int]
    landmarks_px: Dict[str, Point]
    landmarks_norm: Dict[str, Point] = field(default_factory=dict)
    raw_points: List[Point] = field(default_factory=list)

    def get(self, name: str, default: Optional[Point] = None) -> Optional[Point]:
        return self.landmarks_px.get(name, default)


def normalized_to_pixel(point: Point, frame_shape: Sequence[int]) -> Point:
    height, width = frame_shape[:2]
    return float(point[0] * width), float(point[1] * height)


def pixel_to_normalized(point: Point, frame_shape: Sequence[int]) -> Point:
    height, width = frame_shape[:2]
    if width == 0 or height == 0:
        return 0.0, 0.0
    return float(point[0] / width), float(point[1] / height)


def clamp_point(point: Point, width: int, height: int) -> Point:
    return (
        float(np.clip(point[0], 0, max(width - 1, 0))),
        float(np.clip(point[1], 0, max(height - 1, 0))),
    )


def euclidean_distance(a: Point, b: Point) -> float:
    return float(np.linalg.norm(np.array(a, dtype=float) - np.array(b, dtype=float)))


class MovingAverageSmoother:
    """Track a short rolling window and return its average."""

    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self._values: Deque[np.ndarray] = deque(maxlen=window_size)

    def update(self, value: Iterable[float]) -> np.ndarray:
        arr = np.asarray(list(value), dtype=float)
        self._values.append(arr)
        return np.mean(np.stack(self._values), axis=0)


def centroid(points: Sequence[Point]) -> Point:
    if not points:
        return 0.0, 0.0
    arr = np.asarray(points, dtype=float)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def resample_path(path: Sequence[Point], n_samples: int = 32) -> np.ndarray:
    if not path:
        return np.zeros((n_samples, 2), dtype=float)
    arr = np.asarray(path, dtype=float)
    if len(arr) == 1:
        return np.repeat(arr, n_samples, axis=0)
    distances = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(arr, axis=0), axis=1))])
    total = distances[-1]
    if total == 0:
        return np.repeat(arr[:1], n_samples, axis=0)
    targets = np.linspace(0, total, n_samples)
    x = np.interp(targets, distances, arr[:, 0])
    y = np.interp(targets, distances, arr[:, 1])
    return np.column_stack([x, y])


def normalize_path(path: Sequence[Point], n_samples: int = 32) -> np.ndarray:
    sampled = resample_path(path, n_samples=n_samples)
    sampled -= sampled.mean(axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(sampled, axis=1))
    if scale > 0:
        sampled /= scale
    return sampled
