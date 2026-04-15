"""Face tracking backends with MediaPipe-first landmark extraction."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.multi_face import assign_face_ids
from src.utils import FaceLandmarks, TrackerError, centroid, normalized_to_pixel

LOGGER = logging.getLogger(__name__)

MEDIAPIPE_EYE_MAP: Dict[str, int] = {
    "left_eye_outer": 33,
    "left_eye_inner": 133,
    "left_eye_top": 159,
    "left_eye_bottom": 145,
    "right_eye_outer": 263,
    "right_eye_inner": 362,
    "right_eye_top": 386,
    "right_eye_bottom": 374,
    "left_iris_left": 469,
    "left_iris_right": 471,
    "right_iris_left": 474,
    "right_iris_right": 476,
}

MEDIAPIPE_LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144]
MEDIAPIPE_RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]


class FaceTracker:
    """Try OpenCV first, then degrade toward MediaPipe or dlib if available."""

    def __init__(self, max_faces: int = 5):
        self.max_faces = max_faces
        self.backend = None
        self._previous_centers: Dict[int, Tuple[float, float]] = {}
        self._init_backend()

    def _init_backend(self) -> None:
        # Try OpenCV first as it's most reliable
        try:
            self.backend = "opencv"
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._cascade = cv2.CascadeClassifier(cascade_path)
            if self._cascade.empty():
                raise TrackerError("OpenCV Haar cascade not found")
            return
        except Exception as exc:
            LOGGER.warning("OpenCV unavailable: %s", exc)

        try:
            import mediapipe as mp

            self.backend = "mediapipe"
            self._mp = mp
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=self.max_faces,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            return
        except Exception as exc:
            LOGGER.warning("MediaPipe unavailable: %s", exc)

        try:
            import dlib  # type: ignore[import]

            self.backend = "dlib"
            self._dlib = dlib
            self._detector = dlib.get_frontal_face_detector()
            predictor_path = "shape_predictor_68_face_landmarks.dat"
            self._predictor = dlib.shape_predictor(predictor_path)
            return
        except Exception as exc:
            LOGGER.warning("dlib unavailable: %s", exc)

        raise TrackerError("Could not initialize any face-tracking backend.")

    def get_face_landmarks(self, frame: np.ndarray) -> List[FaceLandmarks]:
        if self.backend == "mediapipe":
            faces = self._track_with_mediapipe(frame)
        elif self.backend == "dlib":
            faces = self._track_with_dlib(frame)
        else:
            faces = self._track_with_opencv(frame)
        faces, self._previous_centers = assign_face_ids(faces, self._previous_centers)
        return faces

    def _track_with_mediapipe(self, frame: np.ndarray) -> List[FaceLandmarks]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._mesh.process(rgb)
        faces: List[FaceLandmarks] = []
        if not results.multi_face_landmarks:
            return faces
        for idx, face_landmarks in enumerate(results.multi_face_landmarks):
            points_norm = [(lm.x, lm.y) for lm in face_landmarks.landmark]
            points_px = [normalized_to_pixel(point, frame.shape) for point in points_norm]
            xs = [point[0] for point in points_px]
            ys = [point[1] for point in points_px]
            bbox = (
                int(max(min(xs), 0)),
                int(max(min(ys), 0)),
                int(max(xs) - min(xs)),
                int(max(ys) - min(ys)),
            )
            named = {name: points_px[index] for name, index in MEDIAPIPE_EYE_MAP.items()}
            named["left_iris_center"] = centroid(
                [points_px[i] for i in [468, 469, 470, 471, 472] if i < len(points_px)]
            )
            named["right_iris_center"] = centroid(
                [points_px[i] for i in [473, 474, 475, 476, 477] if i < len(points_px)]
            )
            for ear_index, source_index in enumerate(MEDIAPIPE_LEFT_EYE_EAR):
                named[f"left_eye_{ear_index}"] = points_px[source_index]
            for ear_index, source_index in enumerate(MEDIAPIPE_RIGHT_EYE_EAR):
                named[f"right_eye_{ear_index}"] = points_px[source_index]
            faces.append(
                FaceLandmarks(
                    face_id=idx,
                    bbox=bbox,
                    landmarks_px=named,
                    landmarks_norm={name: points_norm[index] for name, index in MEDIAPIPE_EYE_MAP.items()},
                    raw_points=points_px,
                )
            )
        return faces

    def _track_with_dlib(self, frame: np.ndarray) -> List[FaceLandmarks]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = self._detector(gray)
        faces: List[FaceLandmarks] = []
        for idx, rect in enumerate(detections):
            shape = self._predictor(gray, rect)
            points = [(float(shape.part(i).x), float(shape.part(i).y)) for i in range(68)]
            bbox = (rect.left(), rect.top(), rect.width(), rect.height())
            named = _dlib_named_landmarks(points)
            faces.append(FaceLandmarks(face_id=idx, bbox=bbox, landmarks_px=named, raw_points=points))
        return faces

    def _track_with_opencv(self, frame: np.ndarray) -> List[FaceLandmarks]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = self._cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
        faces: List[FaceLandmarks] = []
        for idx, (x, y, w, h) in enumerate(detections):
            left_outer = (x + w * 0.28, y + h * 0.42)
            left_inner = (x + w * 0.42, y + h * 0.42)
            right_inner = (x + w * 0.58, y + h * 0.42)
            right_outer = (x + w * 0.72, y + h * 0.42)
            named = {
                "left_eye_outer": left_outer,
                "left_eye_inner": left_inner,
                "left_eye_top": (x + w * 0.35, y + h * 0.39),
                "left_eye_bottom": (x + w * 0.35, y + h * 0.45),
                "right_eye_inner": right_inner,
                "right_eye_outer": right_outer,
                "right_eye_top": (x + w * 0.65, y + h * 0.39),
                "right_eye_bottom": (x + w * 0.65, y + h * 0.45),
                "left_iris_center": (x + w * 0.35, y + h * 0.42),
                "right_iris_center": (x + w * 0.65, y + h * 0.42),
                "left_iris_left": (x + w * 0.33, y + h * 0.42),
                "left_iris_right": (x + w * 0.37, y + h * 0.42),
                "right_iris_left": (x + w * 0.63, y + h * 0.42),
                "right_iris_right": (x + w * 0.67, y + h * 0.42),
            }
            for eye_prefix, center_x in [("left", x + w * 0.35), ("right", x + w * 0.65)]:
                eye_points = [
                    (center_x - w * 0.07, y + h * 0.42),
                    (center_x - w * 0.03, y + h * 0.39),
                    (center_x + w * 0.03, y + h * 0.39),
                    (center_x + w * 0.07, y + h * 0.42),
                    (center_x + w * 0.03, y + h * 0.45),
                    (center_x - w * 0.03, y + h * 0.45),
                ]
                for point_idx, point in enumerate(eye_points):
                    named[f"{eye_prefix}_eye_{point_idx}"] = point
            faces.append(FaceLandmarks(face_id=idx, bbox=(x, y, w, h), landmarks_px=named))
        return faces


def _dlib_named_landmarks(points: List[Tuple[float, float]]) -> Dict[str, Tuple[float, float]]:
    left_eye = points[36:42]
    right_eye = points[42:48]
    named = {
        "left_eye_outer": points[36],
        "left_eye_inner": points[39],
        "left_eye_top": points[37],
        "left_eye_bottom": points[41],
        "right_eye_inner": points[42],
        "right_eye_outer": points[45],
        "right_eye_top": points[43],
        "right_eye_bottom": points[47],
        "left_iris_center": centroid(left_eye),
        "right_iris_center": centroid(right_eye),
        "left_iris_left": points[36],
        "left_iris_right": points[39],
        "right_iris_left": points[42],
        "right_iris_right": points[45],
    }
    for idx, point in enumerate(left_eye):
        named[f"left_eye_{idx}"] = point
    for idx, point in enumerate(right_eye):
        named[f"right_eye_{idx}"] = point
    return named


_DEFAULT_TRACKER: Optional[FaceTracker] = None


def get_face_landmarks(frame: np.ndarray) -> List[FaceLandmarks]:
    global _DEFAULT_TRACKER
    if _DEFAULT_TRACKER is None:
        _DEFAULT_TRACKER = FaceTracker()
    return _DEFAULT_TRACKER.get_face_landmarks(frame)
