"""Session reporting utilities for the NeuroGaze desktop app."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Iterable

from src.profile_store import AppProfile
from src.runtime import FrameSnapshot, HistorySnapshot


def export_session_report(
    output_dir: str | Path,
    profile: AppProfile,
    snapshot: FrameSnapshot,
    history: HistorySnapshot,
) -> tuple[Path, Path]:
    """Export the latest session summary as both JSON and Markdown."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = _slugify(profile.name or "session")
    json_path = destination / f"{stamp}_{slug}.json"
    markdown_path = destination / f"{stamp}_{slug}.md"

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "profile": asdict(profile),
        "live_snapshot": {
            "status": snapshot.status,
            "running": snapshot.running,
            "fps": round(snapshot.fps, 2),
            "face_count": snapshot.face_count,
            "primary_face_id": snapshot.primary_face_id,
            "emotion": snapshot.emotion,
            "emotion_conf": round(snapshot.emotion_conf, 3),
            "focus_score": round(snapshot.focus_score, 2),
            "fatigue_score": round(snapshot.fatigue_score, 2),
            "attention_state": snapshot.attention_state,
            "attention_alert": snapshot.attention_alert,
            "pupil_size": round(snapshot.pupil_size, 4),
            "blink_count": snapshot.blink_count,
            "wink_count": snapshot.wink_count,
            "gesture": snapshot.gesture,
            "fixation": snapshot.fixation,
            "session_records": snapshot.session_records,
            "session_duration_seconds": round(snapshot.session_duration_seconds, 2),
            "dominant_emotion": snapshot.dominant_emotion,
            "focus_trend": list(snapshot.focus_trend),
            "fatigue_trend": list(snapshot.fatigue_trend),
            "recent_events": list(snapshot.recent_events),
        },
        "history": {
            "total_records": history.total_records,
            "last_capture": history.last_capture,
            "emotion_counts": list(history.emotion_counts),
            "recent_records": list(history.recent_records),
            "error": history.error,
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    markdown_path.write_text(_render_markdown_report(profile, snapshot, history), encoding="utf-8")
    return json_path, markdown_path


def _render_markdown_report(profile: AppProfile, snapshot: FrameSnapshot, history: HistorySnapshot) -> str:
    trend_summary = (
        f"Focus trend points: {len(snapshot.focus_trend)} | Fatigue trend points: {len(snapshot.fatigue_trend)}"
    )
    emotion_lines = _bullet_lines(history.emotion_counts or ("No emotion history yet.",))
    event_lines = _bullet_lines(snapshot.recent_events or ("No recent events captured.",))
    record_lines = _bullet_lines(history.recent_records or ("No saved session records yet.",))
    return (
        "# NeuroGaze Session Report\n\n"
        f"Generated: {datetime.now().strftime('%d %b %Y %H:%M:%S')}\n\n"
        "## Profile\n\n"
        f"- Name: {profile.name}\n"
        f"- Camera index: {profile.camera_index}\n"
        f"- Screen size: {profile.screen_width} x {profile.screen_height}\n"
        f"- Calibration enabled: {'yes' if profile.use_calibration else 'no'}\n"
        f"- Calibration file: {profile.calibration_file}\n\n"
        "## Live Snapshot\n\n"
        f"- Status: {snapshot.status}\n"
        f"- Attention state: {snapshot.attention_state}\n"
        f"- Attention alert: {snapshot.attention_alert}\n"
        f"- Focus score: {snapshot.focus_score:.1f}\n"
        f"- Fatigue score: {snapshot.fatigue_score:.1f}\n"
        f"- Dominant emotion: {snapshot.dominant_emotion}\n"
        f"- Current emotion: {snapshot.emotion} ({snapshot.emotion_conf:.2f})\n"
        f"- Gesture: {snapshot.gesture}\n"
        f"- Session records: {snapshot.session_records}\n"
        f"- Session duration: {snapshot.session_duration_seconds:.1f} seconds\n"
        f"- {trend_summary}\n\n"
        "## Recent Events\n\n"
        f"{event_lines}\n\n"
        "## Stored History\n\n"
        f"- Total records: {history.total_records}\n"
        f"- Last capture: {history.last_capture}\n\n"
        "### Top Emotions\n\n"
        f"{emotion_lines}\n\n"
        "### Recent Records\n\n"
        f"{record_lines}\n"
    )


def _slugify(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return normalized or "session"


def _bullet_lines(items: Iterable[str]) -> str:
    return "\n".join(f"- {item}" for item in items)
