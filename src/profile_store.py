"""Persistence helpers for NeuroGaze desktop profiles and app settings."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AppProfile:
    name: str
    camera_index: int = 0
    screen_width: int = 1920
    screen_height: int = 1080
    use_calibration: bool = True
    calibration_file: str = "calibration_matrix.json"


class ProfileStore:
    """Load and save named profiles plus the most recent app settings."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def list_profiles(self) -> list[AppProfile]:
        payload = self._read_payload()
        profiles = [
            self._profile_from_dict(name, data)
            for name, data in payload.get("profiles", {}).items()
        ]
        return sorted(profiles, key=lambda profile: profile.name.lower())

    def get_profile(self, name: str) -> AppProfile | None:
        payload = self._read_payload()
        stored = payload.get("profiles", {}).get(name)
        if stored is None:
            return None
        return self._profile_from_dict(name, stored)

    def save_profile(self, profile: AppProfile) -> None:
        payload = self._read_payload()
        payload.setdefault("profiles", {})[profile.name] = self._profile_to_dict(profile)
        payload["last_used_profile"] = profile.name
        self._write_payload(payload)

    def mark_last_used(self, name: str | None) -> None:
        payload = self._read_payload()
        payload["last_used_profile"] = name
        self._write_payload(payload)

    def delete_profile(self, name: str) -> None:
        payload = self._read_payload()
        payload.setdefault("profiles", {}).pop(name, None)
        if payload.get("last_used_profile") == name:
            payload["last_used_profile"] = None
        self._write_payload(payload)

    def load_last_session(self) -> AppProfile | None:
        payload = self._read_payload()
        last_session = payload.get("last_session")
        if not isinstance(last_session, dict):
            return None
        return self._profile_from_dict(last_session.get("name", "Last Session"), last_session)

    def save_last_session(self, profile: AppProfile) -> None:
        payload = self._read_payload()
        payload["last_session"] = self._profile_to_dict(profile)
        payload.setdefault("profiles", {})
        self._write_payload(payload)

    def last_used_profile_name(self) -> str | None:
        payload = self._read_payload()
        value = payload.get("last_used_profile")
        return value if isinstance(value, str) and value else None

    def _read_payload(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"profiles": {}, "last_used_profile": None, "last_session": None}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {"profiles": {}, "last_used_profile": None, "last_session": None}
        if not isinstance(payload, dict):
            return {"profiles": {}, "last_used_profile": None, "last_session": None}
        payload.setdefault("profiles", {})
        payload.setdefault("last_used_profile", None)
        payload.setdefault("last_session", None)
        return payload

    def _write_payload(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _profile_from_dict(self, name: str, data: dict[str, Any]) -> AppProfile:
        return AppProfile(
            name=name,
            camera_index=int(data.get("camera_index", 0)),
            screen_width=int(data.get("screen_width", 1920)),
            screen_height=int(data.get("screen_height", 1080)),
            use_calibration=bool(data.get("use_calibration", True)),
            calibration_file=str(data.get("calibration_file", "calibration_matrix.json")),
        )

    def _profile_to_dict(self, profile: AppProfile) -> dict[str, Any]:
        return asdict(profile)
