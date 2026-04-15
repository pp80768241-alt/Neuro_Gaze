from __future__ import annotations

import csv
import sqlite3
import unittest
from pathlib import Path

from src.logger import SessionLogger


class LoggerTests(unittest.TestCase):
    def test_logger_writes_csv_and_sqlite(self):
        temp_dir = Path(__file__).resolve().parents[1] / "tests_output"
        temp_dir.mkdir(exist_ok=True)
        try:
            csv_path = temp_dir / "session_data.csv"
            sqlite_path = temp_dir / "session_data.sqlite"
            if csv_path.exists():
                csv_path.unlink()
            if sqlite_path.exists():
                sqlite_path.unlink()
            logger = SessionLogger(str(csv_path), str(sqlite_path))
            record = {
                "timestamp": 1.0,
                "face_id": 2,
                "gaze_x": 11.0,
                "gaze_y": 12.0,
                "emotion": "neutral",
                "emotion_conf": 0.5,
                "blink": 0,
                "wink": 1,
                "pupil_size": 0.2,
                "gesture": "swipe_right",
            }
            logger.write_csv_record(record)
            logger.write_sql_record(record)

            with csv_path.open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["emotion"], "neutral")

            with sqlite3.connect(sqlite_path) as conn:
                stored = conn.execute("SELECT face_id, gesture FROM session_data").fetchone()
            self.assertEqual(stored, (2, "swipe_right"))
        finally:
            if csv_path.exists():
                try:
                    csv_path.unlink()
                except PermissionError:
                    pass
            if sqlite_path.exists():
                try:
                    sqlite_path.unlink()
                except PermissionError:
                    pass


if __name__ == "__main__":
    unittest.main()
