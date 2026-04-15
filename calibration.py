"""Minimal gaze calibration script that collects point correspondences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from src.camera import CameraStream
from src.face_tracker import FaceTracker
from src.gaze import calibrate_gaze


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate NeuroGaze screen mapping.")
    parser.add_argument("--output", default="calibration_matrix.json")
    parser.add_argument("--screen-width", type=int, default=1920)
    parser.add_argument("--screen-height", type=int, default=1080)
    args = parser.parse_args()

    targets = [
        (0, 0),
        (args.screen_width, 0),
        (args.screen_width, args.screen_height),
        (0, args.screen_height),
        (args.screen_width / 2, args.screen_height / 2),
    ]
    tracker = FaceTracker(max_faces=1)
    camera = CameraStream()
    raw_points: List[Tuple[float, float]] = []
    try:
        for target in targets:
            collected: List[Tuple[float, float]] = []
            while len(collected) < 20:
                frame = camera.get_camera_frame()
                faces = tracker.get_face_landmarks(frame)
                if faces:
                    face = faces[0]
                    left = face.get("left_iris_center")
                    right = face.get("right_iris_center")
                    left_outer = face.get("left_eye_outer")
                    right_outer = face.get("right_eye_outer")
                    if all([left, right, left_outer, right_outer]):
                        ratio_x = ((left[0] - left_outer[0]) + (right[0] - right_outer[0])) / 2.0
                        ratio_y = (left[1] + right[1]) / 2.0
                        collected.append((ratio_x, ratio_y))
                cv2.putText(
                    frame,
                    f"Look at target {target}",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow("Calibration", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    raise KeyboardInterrupt
            raw_points.append(tuple(np.mean(np.asarray(collected), axis=0)))
        matrix = calibrate_gaze(raw_points, targets)
        Path(args.output).write_text(json.dumps(matrix.tolist(), indent=2), encoding="utf-8")
        print(f"Saved calibration matrix to {args.output}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
