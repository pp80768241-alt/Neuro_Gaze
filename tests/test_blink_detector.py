from __future__ import annotations

import unittest

from src.blink_detector import BlinkDetector, eye_aspect_ratio
from src.utils import FaceLandmarks


class BlinkTests(unittest.TestCase):
    def test_eye_aspect_ratio_detects_open_eye(self):
        points = [(0, 0), (1, -1), (3, -1), (4, 0), (3, 1), (1, 1)]
        self.assertGreater(eye_aspect_ratio(points), 0.4)

    def test_blink_detector_fires_after_consecutive_closed_frames(self):
        detector = BlinkDetector(blink_threshold=0.2, consecutive_frames=2)
        closed_eye = [(0, 0), (1, -0.05), (3, -0.05), (4, 0), (3, 0.05), (1, 0.05)]
        landmarks = FaceLandmarks(
            face_id=0,
            bbox=(0, 0, 50, 50),
            landmarks_px={
                **{f"left_eye_{i}": point for i, point in enumerate(closed_eye)},
                **{f"right_eye_{i}": point for i, point in enumerate(closed_eye)},
            },
        )
        self.assertFalse(detector.detect_blink(landmarks))
        self.assertTrue(detector.detect_blink(landmarks))


if __name__ == "__main__":
    unittest.main()
