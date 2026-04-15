from __future__ import annotations

import unittest

import numpy as np

from src.gaze import calibrate_gaze, estimate_gaze
from src.utils import FaceLandmarks


class GazeTests(unittest.TestCase):
    def test_estimate_gaze_maps_to_expected_screen_point(self):
        landmarks = FaceLandmarks(
            face_id=1,
            bbox=(0, 0, 100, 100),
            landmarks_px={
                "left_eye_outer": (10, 10),
                "left_eye_inner": (30, 10),
                "left_eye_top": (20, 5),
                "left_eye_bottom": (20, 15),
                "right_eye_inner": (70, 10),
                "right_eye_outer": (90, 10),
                "right_eye_top": (80, 5),
                "right_eye_bottom": (80, 15),
                "left_iris_center": (20, 10),
                "right_iris_center": (80, 10),
            },
        )
        gaze = estimate_gaze(landmarks, screen_size=(1000, 500))
        self.assertEqual(gaze, (500.0, 250.0))

    def test_calibrate_gaze_returns_affine_matrix(self):
        raw = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
        screen = [(0.0, 0.0), (100.0, 0.0), (100.0, 50.0)]
        matrix = calibrate_gaze(raw, screen)
        mapped = matrix @ np.array([1.0, 1.0, 1.0])
        self.assertTrue(np.allclose(mapped, [100.0, 50.0]))


if __name__ == "__main__":
    unittest.main()
