from __future__ import annotations

import unittest

from src.gesture_recognizer import GESTURE_TEMPLATES, recognize_gesture


class GestureTests(unittest.TestCase):
    def test_recognize_circle_template(self):
        self.assertEqual(recognize_gesture(GESTURE_TEMPLATES["circle"]), "circle")


if __name__ == "__main__":
    unittest.main()
