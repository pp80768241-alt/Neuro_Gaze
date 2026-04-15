from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.profile_store import AppProfile, ProfileStore
from src.reporting import export_session_report
from src.runtime import FrameSnapshot, HistorySnapshot


class DesktopFeatureTests(unittest.TestCase):
    def test_profile_store_round_trips_profiles_and_last_session(self):
        temp_dir = Path(__file__).resolve().parents[1] / "tests_output"
        temp_dir.mkdir(exist_ok=True)
        store_path = temp_dir / "app_profiles.json"
        if store_path.exists():
            store_path.unlink()
        try:
            store = ProfileStore(store_path)
            profile = AppProfile(name="Desk", camera_index=1, screen_width=2560, screen_height=1440)
            store.save_profile(profile)
            store.save_last_session(profile)
            store.mark_last_used("Desk")

            loaded = store.get_profile("Desk")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.screen_width, 2560)
            self.assertEqual(store.last_used_profile_name(), "Desk")
            self.assertEqual(store.load_last_session().camera_index, 1)
        finally:
            if store_path.exists():
                try:
                    store_path.unlink()
                except PermissionError:
                    pass

    def test_export_session_report_writes_json_and_markdown(self):
        temp_dir = Path(__file__).resolve().parents[1] / "tests_output" / "reports"
        temp_dir.mkdir(parents=True, exist_ok=True)
        profile = AppProfile(name="Report Test")
        snapshot = FrameSnapshot(
            status="Stopped",
            focus_score=72.0,
            fatigue_score=25.0,
            attention_state="Engaged",
            attention_alert="Tracking is stable.",
            dominant_emotion="neutral",
            focus_trend=(50.0, 60.0, 72.0),
            fatigue_trend=(20.0, 22.0, 25.0),
            recent_events=("12:00:00  Session started",),
        )
        history = HistorySnapshot(
            total_records=3,
            last_capture="13 Apr 12:00:00",
            emotion_counts=("neutral: 3",),
            recent_records=("13 Apr 12:00:00  Face 0  neutral  (100, 200)",),
        )

        json_path, markdown_path = export_session_report(temp_dir, profile, snapshot, history)
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["profile"]["name"], "Report Test")
            self.assertEqual(payload["live_snapshot"]["attention_state"], "Engaged")
            markdown = markdown_path.read_text(encoding="utf-8")
            self.assertIn("# NeuroGaze Session Report", markdown)
            self.assertIn("Tracking is stable.", markdown)
        finally:
            for path in (json_path, markdown_path):
                if path.exists():
                    try:
                        path.unlink()
                    except PermissionError:
                        pass


if __name__ == "__main__":
    unittest.main()
