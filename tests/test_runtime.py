from __future__ import annotations

import sqlite3
import unittest
from pathlib import Path

from src.runtime import compute_fatigue_score, compute_focus_score, load_history_snapshot


class RuntimeHelpersTests(unittest.TestCase):
    def test_focus_score_is_zero_without_a_face(self):
        score = compute_focus_score(None, (1920, 1080), "neutral", fixation=False, face_count=0)
        self.assertEqual(score, 0.0)

    def test_fatigue_score_increases_for_low_pupil_and_bored_emotion(self):
        score = compute_fatigue_score(blinks_last_minute=5, emotion="bored", pupil_size=0.15)
        self.assertGreaterEqual(score, 70.0)

    def test_history_snapshot_reads_summary_from_sqlite(self):
        temp_dir = Path(__file__).resolve().parents[1] / "tests_output"
        temp_dir.mkdir(exist_ok=True)
        sqlite_path = temp_dir / "runtime_history.sqlite"
        if sqlite_path.exists():
            sqlite_path.unlink()
        try:
            with sqlite3.connect(sqlite_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE session_data (
                        timestamp REAL,
                        face_id INTEGER,
                        gaze_x REAL,
                        gaze_y REAL,
                        emotion TEXT,
                        emotion_conf REAL,
                        blink INTEGER,
                        wink INTEGER,
                        pupil_size REAL,
                        gesture TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO session_data (
                        timestamp, face_id, gaze_x, gaze_y, emotion, emotion_conf,
                        blink, wink, pupil_size, gesture
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (100.0, 1, 320.0, 240.0, "neutral", 0.9, 1, 0, 0.2, "swipe_right"),
                )

            history = load_history_snapshot(str(sqlite_path), limit=3)
            self.assertEqual(history.total_records, 1)
            self.assertIn("neutral: 1", history.emotion_counts)
            self.assertTrue(any("swipe_right" in row for row in history.recent_records))
        finally:
            if sqlite_path.exists():
                try:
                    sqlite_path.unlink()
                except PermissionError:
                    pass


if __name__ == "__main__":
    unittest.main()
