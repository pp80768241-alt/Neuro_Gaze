"""Template-based gaze gesture recognition."""

from __future__ import annotations

from math import cos, pi, sin
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.utils import Point, normalize_path


def _circle_template(samples: int = 32) -> List[Point]:
    return [(cos(theta), sin(theta)) for theta in np.linspace(0, 2 * pi, samples, endpoint=False)]


GESTURE_TEMPLATES: Dict[str, List[Point]] = {
    "circle": _circle_template(),
    "swipe_right": [(-1.0, 0.0), (-0.5, 0.0), (0.0, 0.0), (0.5, 0.0), (1.0, 0.0)],
    "swipe_left": [(1.0, 0.0), (0.5, 0.0), (0.0, 0.0), (-0.5, 0.0), (-1.0, 0.0)],
    "l_shape": [(-1.0, -1.0), (-1.0, 0.0), (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0)],
    "zigzag": [(-1.0, -1.0), (0.0, 0.0), (-0.5, 0.5), (0.5, 1.0), (1.0, 0.2)],
}


def recognize_gesture(path: Sequence[Point], threshold: float = 0.45) -> Optional[str]:
    if len(path) < 5:
        return None
    normalized = normalize_path(path)
    best_name = None
    best_score = float("inf")
    for name, template in GESTURE_TEMPLATES.items():
        template_norm = normalize_path(template)
        score = float(np.mean(np.linalg.norm(normalized - template_norm, axis=1)))
        if score < best_score:
            best_score = score
            best_name = name
    return best_name if best_score <= threshold else None
