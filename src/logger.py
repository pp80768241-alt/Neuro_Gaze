"""CSV and SQLite session logging for NeuroGaze."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Dict


CSV_COLUMNS = [
    "timestamp",
    "face_id",
    "gaze_x",
    "gaze_y",
    "emotion",
    "emotion_conf",
    "blink",
    "wink",
    "pupil_size",
    "gesture",
]


class SessionLogger:
    """Persist session telemetry to both CSV and SQLite."""

    def __init__(
        self,
        csv_path: str = "session_data.csv",
        sqlite_path: str = "session_data.sqlite",
    ):
        self.csv_path = Path(csv_path)
        self.sqlite_path = Path(sqlite_path)
        self._ensure_csv()
        self._ensure_sqlite()

    def _ensure_csv(self) -> None:
        if self.csv_path.exists():
            return
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()

    def _ensure_sqlite(self) -> None:
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_data (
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

    def write_csv_record(self, record: Dict[str, object]) -> None:
        normalized = {column: record.get(column) for column in CSV_COLUMNS}
        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writerow(normalized)

    def write_sql_record(self, record: Dict[str, object]) -> None:
        normalized = {column: record.get(column) for column in CSV_COLUMNS}
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                INSERT INTO session_data (
                    timestamp, face_id, gaze_x, gaze_y, emotion, emotion_conf,
                    blink, wink, pupil_size, gesture
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tuple(normalized[column] for column in CSV_COLUMNS),
            )


_DEFAULT_LOGGER = SessionLogger()


def write_csv_record(record: Dict[str, object]) -> None:
    _DEFAULT_LOGGER.write_csv_record(record)


def write_sql_record(record: Dict[str, object]) -> None:
    _DEFAULT_LOGGER.write_sql_record(record)
