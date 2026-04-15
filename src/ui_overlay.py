"""OpenCV overlay primitives for gaze and emotion feedback."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np


EMOTION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "happy": (0, 200, 0),
    "neutral": (200, 200, 200),
    "sad": (220, 100, 80),
    "angry": (0, 0, 255),
    "fear": (255, 0, 255),
    "surprise": (0, 255, 255),
    "disgust": (0, 120, 180),
    "bored": (120, 120, 255),
}


class OverlayRenderer:
    """Maintain a lightweight heatmap across frames."""

    def __init__(self):
        self.heatmap: Optional[np.ndarray] = None

    def draw_overlay(
        self,
        frame: np.ndarray,
        gaze_pt: Tuple[float, float],
        emotion: str = "neutral",
        face_id: Optional[int] = None,
        blink: bool = False,
        gesture: Optional[str] = None,
        fixation: bool = False,
        emotion_conf: float = 0.0,
        pupil_size: float = 0.0,
    ) -> np.ndarray:
        if self.heatmap is None or self.heatmap.shape[:2] != frame.shape[:2]:
            self.heatmap = np.zeros(frame.shape[:2], dtype=np.float32)
        x, y = int(gaze_pt[0]), int(gaze_pt[1])
        color = EMOTION_COLORS.get(emotion.lower(), (255, 255, 255))
        radius = 18 if fixation else 12
        thickness = -1 if fixation else 2
        cv2.circle(frame, (x, y), radius, color, thickness)
        cv2.drawMarker(frame, (x, y), color, markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
        self.heatmap = cv2.GaussianBlur(self.heatmap, (0, 0), sigmaX=2)
        if 0 <= y < self.heatmap.shape[0] and 0 <= x < self.heatmap.shape[1]:
            self.heatmap[y, x] += 1.5
        heatmap_vis = cv2.applyColorMap(
            np.clip(self.heatmap * 10, 0, 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        frame = cv2.addWeighted(frame, 0.85, heatmap_vis, 0.15, 0)
        label = f"Face {face_id} | {emotion} {emotion_conf:.2f}"
        if blink:
            label += " | blink"
        if gesture:
            label += f" | {gesture}"
        if fixation:
            label += " | fixation"
        cv2.putText(frame, label, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"Pupil {pupil_size:.3f}",
            (20, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if emotion.lower() in {"sad", "bored"}:
            cv2.putText(
                frame,
                "Look at the screen!",
                (20, 86),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return frame


_DEFAULT_RENDERER = OverlayRenderer()


def draw_overlay(
    frame: np.ndarray,
    gaze_pt: Tuple[float, float],
    emotion: str,
) -> np.ndarray:
    return _DEFAULT_RENDERER.draw_overlay(frame, gaze_pt, emotion=emotion)
