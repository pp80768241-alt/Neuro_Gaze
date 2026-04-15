"""Shared runtime services for the NeuroGaze demo and desktop app."""

from __future__ import annotations

import base64
import json
import sqlite3
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from src.blink_detector import BlinkDetector
from src.camera import CameraStream
from src.face_tracker import FaceTracker
from src.gaze import estimate_gaze
from src.gesture_recognizer import recognize_gesture
from src.logger import SessionLogger
from src.multi_face import select_primary_face
from src.pupil_monitor import PupilMonitor
from src.ui_overlay import OverlayRenderer
from src.utils import CameraError, MovingAverageSmoother


Point = Tuple[float, float]


@dataclass(frozen=True)
class RuntimeConfig:
    camera_index: int = 0
    fallback_video: Optional[str] = None
    screen_width: int = 1920
    screen_height: int = 1080
    calibration_file: Optional[str] = "calibration_matrix.json"
    use_calibration: bool = True
    csv_path: str = "session_data.csv"
    sqlite_path: str = "session_data.sqlite"


@dataclass(frozen=True)
class FrameSnapshot:
    running: bool = False
    status: str = "Ready"
    tracker_backend: str = "idle"
    camera_backend: str = "idle"
    preview_image_b64: Optional[str] = None
    fps: float = 0.0
    face_count: int = 0
    primary_face_id: Optional[int] = None
    emotion: str = "neutral"
    emotion_conf: float = 0.0
    focus_score: float = 0.0
    fatigue_score: float = 0.0
    attention_state: str = "Waiting"
    attention_alert: str = "Start a session to see live alerts"
    pupil_size: float = 0.0
    blink_count: int = 0
    wink_count: int = 0
    gesture: str = "none"
    fixation: bool = False
    dominant_emotion: str = "neutral"
    focus_trend: tuple[float, ...] = ()
    fatigue_trend: tuple[float, ...] = ()
    session_records: int = 0
    session_duration_seconds: float = 0.0
    recent_events: tuple[str, ...] = ()
    error: Optional[str] = None


@dataclass(frozen=True)
class HistorySnapshot:
    total_records: int = 0
    last_capture: str = "No captured records yet"
    emotion_counts: tuple[str, ...] = ()
    recent_records: tuple[str, ...] = ()
    error: Optional[str] = None


def load_calibration(path: Optional[str]) -> Optional[np.ndarray]:
    if not path:
        return None
    calibration_path = Path(path)
    if not calibration_path.exists():
        return None
    return np.asarray(json.loads(calibration_path.read_text(encoding="utf-8")), dtype=float)


def detect_emotion(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[str, float]:
    """Try FER first, then DeepFace, and gracefully degrade to neutral."""
    x, y, w, h = [int(value) for value in bbox]
    face_crop = frame[max(y, 0) : max(y + h, 0), max(x, 0) : max(x + w, 0)]
    if face_crop.size == 0:
        return "neutral", 0.0
    try:
        from fer import FER

        if not hasattr(detect_emotion, "_fer"):
            detect_emotion._fer = FER(mtcnn=False)
        result = detect_emotion._fer.detect_emotions(face_crop)
        if result:
            emotions = result[0]["emotions"]
            emotion = max(emotions, key=emotions.get)
            return emotion, float(emotions[emotion])
    except Exception:
        pass
    try:
        from deepface import DeepFace

        result = DeepFace.analyze(face_crop, actions=["emotion"], enforce_detection=False)
        if isinstance(result, list):
            result = result[0]
        dominant = result.get("dominant_emotion", "neutral")
        return dominant, float(result.get("emotion", {}).get(dominant, 0.0))
    except Exception:
        return "neutral", 0.0


def is_fixation(path: Deque[Point], radius_threshold: float = 55.0) -> bool:
    if len(path) < 8:
        return False
    points = np.asarray(path, dtype=float)
    center = points.mean(axis=0)
    distances = np.linalg.norm(points - center, axis=1)
    return float(np.max(distances)) <= radius_threshold


def compute_focus_score(
    gaze_pt: Optional[Point],
    screen_size: Tuple[int, int],
    emotion: str,
    fixation: bool,
    face_count: int,
) -> float:
    if gaze_pt is None or face_count <= 0:
        return 0.0
    width, height = screen_size
    safe_width = max(width, 1)
    safe_height = max(height, 1)
    center = np.asarray([safe_width / 2.0, safe_height / 2.0], dtype=float)
    point = np.asarray(gaze_pt, dtype=float)
    distance = np.linalg.norm((point - center) / np.asarray([safe_width / 2.0, safe_height / 2.0]))
    centered_score = max(0.0, 1.0 - min(distance, 1.5) / 1.5)
    emotion_shift = {
        "happy": 8.0,
        "neutral": 4.0,
        "surprise": 0.0,
        "sad": -14.0,
        "bored": -18.0,
        "angry": -10.0,
        "fear": -8.0,
        "disgust": -12.0,
    }
    score = 25.0 + centered_score * 55.0 + emotion_shift.get(emotion.lower(), 0.0)
    if fixation:
        score += 12.0
    if face_count > 1:
        score -= 8.0
    return float(np.clip(score, 0.0, 100.0))


def compute_fatigue_score(blinks_last_minute: int, emotion: str, pupil_size: float) -> float:
    score = float(blinks_last_minute) * 6.0
    if emotion.lower() in {"sad", "bored"}:
        score += 25.0
    if 0.0 < pupil_size < 0.18:
        score += 15.0
    return float(np.clip(score, 0.0, 100.0))


def describe_attention(focus_score: float, fatigue_score: float) -> str:
    if focus_score >= 75.0:
        state = "Locked In"
    elif focus_score >= 55.0:
        state = "Engaged"
    elif focus_score >= 35.0:
        state = "Drifting"
    else:
        state = "Needs Reset"
    if fatigue_score >= 65.0:
        return f"{state} / High Fatigue"
    if fatigue_score >= 40.0:
        return f"{state} / Watch Fatigue"
    return state


def build_attention_alert(
    face_count: int,
    focus_score: float,
    fatigue_score: float,
    emotion: str,
    fixation: bool,
) -> str:
    if face_count <= 0:
        return "No face detected. Center yourself in the frame."
    if face_count > 1:
        return "Multiple faces detected. Tracking the largest face."
    if fatigue_score >= 70.0:
        return "High fatigue risk. Take a short break or improve lighting."
    if focus_score < 35.0:
        return "Focus is low. Recenter your gaze on the screen."
    if emotion.lower() in {"sad", "bored"}:
        return "Engagement is dropping. Recalibrate posture or take a reset."
    if fixation:
        return "Stable fixation detected. Tracking is locked."
    return "Tracking is stable."


def format_duration(seconds: float) -> str:
    total_seconds = max(int(seconds), 0)
    minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_timestamp(timestamp: float) -> str:
    return time.strftime("%d %b %H:%M:%S", time.localtime(timestamp))


def load_history_snapshot(sqlite_path: str = "session_data.sqlite", limit: int = 8) -> HistorySnapshot:
    database_path = Path(sqlite_path)
    if not database_path.exists():
        return HistorySnapshot()
    try:
        with sqlite3.connect(database_path, timeout=1.0) as conn:
            total_records = int(conn.execute("SELECT COUNT(*) FROM session_data").fetchone()[0])
            last_timestamp = conn.execute("SELECT MAX(timestamp) FROM session_data").fetchone()[0]
            emotion_counts = tuple(
                f"{emotion}: {count}"
                for emotion, count in conn.execute(
                    """
                    SELECT COALESCE(emotion, 'unknown') AS emotion, COUNT(*) AS total
                    FROM session_data
                    GROUP BY emotion
                    ORDER BY total DESC, emotion ASC
                    LIMIT 5
                    """
                )
            )
            recent_records = []
            rows = conn.execute(
                """
                SELECT timestamp, face_id, emotion, gesture, blink, wink, gaze_x, gaze_y
                FROM session_data
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (limit,),
            )
            for timestamp, face_id, emotion, gesture, blink, wink, gaze_x, gaze_y in rows:
                action = gesture or ("blink" if blink else "wink" if wink else emotion or "neutral")
                recent_records.append(
                    f"{format_timestamp(float(timestamp))}  Face {face_id}  {action}  ({int(gaze_x)}, {int(gaze_y)})"
                )
    except sqlite3.Error as exc:
        return HistorySnapshot(error=f"History unavailable: {exc}")
    return HistorySnapshot(
        total_records=total_records,
        last_capture=format_timestamp(float(last_timestamp)) if last_timestamp else "No captured records yet",
        emotion_counts=emotion_counts,
        recent_records=tuple(recent_records),
    )


def _encode_preview_image(frame: np.ndarray, max_width: int = 960) -> Optional[str]:
    if frame.size == 0:
        return None
    height, width = frame.shape[:2]
    if width > max_width:
        scale = max_width / float(width)
        frame = cv2.resize(frame, (max_width, max(int(height * scale), 1)))
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    ok, encoded = cv2.imencode(".png", rgb_frame)
    if not ok:
        return None
    return base64.b64encode(encoded.tobytes()).decode("ascii")


class NeuroGazeRuntime:
    """Background tracking runtime that powers the desktop application."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._config = RuntimeConfig()
        self._snapshot = FrameSnapshot()
        self._recent_events: Deque[str] = deque(maxlen=8)

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def start(self, config: RuntimeConfig) -> bool:
        with self._lock:
            if self.is_running:
                return False
            self._config = config
            self._recent_events.clear()
            self._snapshot = FrameSnapshot(running=True, status="Starting session...")
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="NeuroGazeRuntime", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout: float = 3.0) -> None:
        thread = self._thread
        if thread is None:
            return
        self._stop_event.set()
        thread.join(timeout)
        if thread.is_alive():
            self._set_snapshot(replace(self.snapshot(), status="Stopping...", recent_events=self._events_snapshot()))

    def snapshot(self) -> FrameSnapshot:
        with self._lock:
            return self._snapshot

    def history(self, limit: int = 8) -> HistorySnapshot:
        return load_history_snapshot(self._config.sqlite_path, limit=limit)

    def _set_snapshot(self, snapshot: FrameSnapshot) -> None:
        with self._lock:
            self._snapshot = snapshot

    def _events_snapshot(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._recent_events)

    def _append_event(self, message: str) -> None:
        stamped = f"{time.strftime('%H:%M:%S')}  {message}"
        with self._lock:
            self._recent_events.appendleft(stamped)

    def _run(self) -> None:
        config = self._config
        calibration = load_calibration(config.calibration_file if config.use_calibration else None)
        camera: Optional[CameraStream] = None
        final_error = None
        final_status = "Stopped"
        started_at = time.time()
        session_records = 0
        blink_total = 0
        wink_total = 0
        try:
            camera = CameraStream(camera_index=config.camera_index, fallback_video=config.fallback_video)
            tracker = FaceTracker(max_faces=5)
            blink_detector = BlinkDetector()
            pupil_monitor = PupilMonitor()
            logger = SessionLogger(csv_path=config.csv_path, sqlite_path=config.sqlite_path)
            overlay = OverlayRenderer()
            gaze_paths: Dict[int, Deque[Point]] = defaultdict(lambda: deque(maxlen=30))
            double_blink_state: Dict[int, Dict[str, float]] = defaultdict(
                lambda: {"count": 0.0, "last_time": 0.0}
            )
            gaze_smoothers: Dict[int, MovingAverageSmoother] = defaultdict(
                lambda: MovingAverageSmoother(window_size=5)
            )
            emotion_cache: Dict[int, Tuple[str, float, int]] = {}
            fps_window: Deque[float] = deque(maxlen=30)
            blink_timestamps: Deque[float] = deque(maxlen=180)
            focus_trend: Deque[float] = deque(maxlen=48)
            fatigue_trend: Deque[float] = deque(maxlen=48)
            fixation_state: Dict[int, bool] = defaultdict(bool)
            previous_gesture: Dict[int, Optional[str]] = defaultdict(lambda: None)
            emotion_totals: Dict[str, int] = defaultdict(int)
            frame_index = 0
            had_face_last_frame = False
            if calibration is None and config.use_calibration:
                self._append_event("Saved calibration not found, using raw screen mapping")
            else:
                self._append_event("Session started")

            while not self._stop_event.is_set():
                frame_index += 1
                started = time.perf_counter()
                frame = camera.get_camera_frame()
                faces = tracker.get_face_landmarks(frame)
                primary = select_primary_face(faces)
                primary_gaze = None
                primary_emotion = "neutral"
                primary_emotion_conf = 0.0
                primary_pupil_size = 0.0
                primary_fixation = False
                primary_gesture = "none"

                if not faces and had_face_last_frame:
                    self._append_event("Face left the frame")
                had_face_last_frame = bool(faces)

                for face in faces:
                    gaze = estimate_gaze(
                        face,
                        screen_size=(config.screen_width, config.screen_height),
                        calibration_matrix=calibration,
                    )
                    gaze = tuple(gaze_smoothers[face.face_id].update(gaze))
                    blink = blink_detector.detect_blink(face)
                    wink = blink_detector.detect_wink(face)
                    pupil_size = pupil_monitor.measure_pupil_size(face)
                    cached = emotion_cache.get(face.face_id)
                    if cached and frame_index - cached[2] < 10:
                        emotion, emotion_conf = cached[0], cached[1]
                    else:
                        emotion, emotion_conf = detect_emotion(frame, face.bbox)
                        emotion_cache[face.face_id] = (emotion, emotion_conf, frame_index)
                    gaze_paths[face.face_id].append(gaze)
                    gesture = recognize_gesture(list(gaze_paths[face.face_id]))
                    fixation = is_fixation(gaze_paths[face.face_id])

                    if blink:
                        state = double_blink_state[face.face_id]
                        now = time.time()
                        if now - float(state["last_time"]) < 1.0:
                            state["count"] = int(state["count"]) + 1
                        else:
                            state["count"] = 1
                        state["last_time"] = now
                        if state["count"] >= 2:
                            gesture = gesture or "double_blink_command"
                            state["count"] = 0

                    record = {
                        "timestamp": time.time(),
                        "face_id": face.face_id,
                        "gaze_x": gaze[0],
                        "gaze_y": gaze[1],
                        "emotion": emotion,
                        "emotion_conf": emotion_conf,
                        "blink": int(blink),
                        "wink": int(wink),
                        "pupil_size": pupil_size,
                        "gesture": gesture,
                    }
                    logger.write_csv_record(record)
                    logger.write_sql_record(record)
                    session_records += 1
                    emotion_totals[emotion] += 1

                    if blink:
                        blink_total += 1
                        blink_timestamps.append(record["timestamp"])
                        self._append_event(f"Face {face.face_id} blinked")
                    if wink:
                        wink_total += 1
                        self._append_event(f"Face {face.face_id} winked")
                    if fixation and not fixation_state[face.face_id]:
                        self._append_event(f"Face {face.face_id} fixation locked")
                    fixation_state[face.face_id] = fixation
                    if gesture and gesture != previous_gesture[face.face_id]:
                        self._append_event(f"Face {face.face_id} {gesture.replace('_', ' ')}")
                    previous_gesture[face.face_id] = gesture

                    overlay_point = (
                        gaze[0] / config.screen_width * frame.shape[1],
                        gaze[1] / config.screen_height * frame.shape[0],
                    )
                    frame = overlay.draw_overlay(
                        frame,
                        overlay_point,
                        emotion=emotion,
                        face_id=face.face_id,
                        blink=blink,
                        gesture=gesture,
                        fixation=fixation,
                        emotion_conf=emotion_conf,
                        pupil_size=pupil_size,
                    )
                    x, y, w, h = [int(value) for value in face.bbox]
                    color = (0, 255, 0) if primary and primary.face_id == face.face_id else (255, 255, 0)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                    if primary and primary.face_id == face.face_id:
                        primary_gaze = gaze
                        primary_emotion = emotion
                        primary_emotion_conf = emotion_conf
                        primary_pupil_size = pupil_size
                        primary_fixation = fixation
                        primary_gesture = gesture or "none"

                elapsed = max(time.perf_counter() - started, 1e-6)
                fps_window.append(1.0 / elapsed)
                fps = sum(fps_window) / len(fps_window)
                now = time.time()
                while blink_timestamps and now - blink_timestamps[0] > 60.0:
                    blink_timestamps.popleft()
                focus_score = compute_focus_score(
                    primary_gaze,
                    (config.screen_width, config.screen_height),
                    primary_emotion,
                    primary_fixation,
                    len(faces),
                )
                fatigue_score = compute_fatigue_score(len(blink_timestamps), primary_emotion, primary_pupil_size)
                attention_state = describe_attention(focus_score, fatigue_score)
                attention_alert = build_attention_alert(
                    len(faces),
                    focus_score,
                    fatigue_score,
                    primary_emotion,
                    primary_fixation,
                )
                focus_trend.append(focus_score)
                fatigue_trend.append(fatigue_score)
                dominant_emotion = (
                    max(emotion_totals.items(), key=lambda item: item[1])[0] if emotion_totals else "neutral"
                )

                cv2.putText(
                    frame,
                    f"FPS {fps:.1f}",
                    (20, frame.shape[0] - 54),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Attention {focus_score:.0f} | Fatigue {fatigue_score:.0f}",
                    (20, frame.shape[0] - 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    attention_alert,
                    (20, 144),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (255, 255, 255),
                    2,
                )
                if not faces:
                    cv2.putText(
                        frame,
                        "Looking for a face...",
                        (20, 116),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2,
                    )

                snapshot = FrameSnapshot(
                    running=True,
                    status="Tracking live" if faces else "Camera live, waiting for face",
                    tracker_backend=str(tracker.backend or "unknown"),
                    camera_backend=getattr(camera, "source_label", "camera"),
                    preview_image_b64=_encode_preview_image(frame),
                    fps=fps,
                    face_count=len(faces),
                    primary_face_id=primary.face_id if primary else None,
                    emotion=primary_emotion,
                    emotion_conf=primary_emotion_conf,
                    focus_score=focus_score,
                    fatigue_score=fatigue_score,
                    attention_state=attention_state,
                    attention_alert=attention_alert,
                    pupil_size=primary_pupil_size,
                    blink_count=blink_total,
                    wink_count=wink_total,
                    gesture=primary_gesture,
                    fixation=primary_fixation,
                    dominant_emotion=dominant_emotion,
                    focus_trend=tuple(round(value, 2) for value in focus_trend),
                    fatigue_trend=tuple(round(value, 2) for value in fatigue_trend),
                    session_records=session_records,
                    session_duration_seconds=now - started_at,
                    recent_events=self._events_snapshot(),
                )
                self._set_snapshot(snapshot)
            final_status = "Stopped"
        except CameraError as exc:
            final_error = str(exc)
            final_status = "Camera error"
            self._append_event(final_error)
        except Exception as exc:
            final_error = str(exc)
            final_status = "Stopped after error"
            self._append_event(f"Runtime error: {exc}")
        finally:
            if camera is not None:
                camera.release()
            final_snapshot = replace(
                self.snapshot(),
                running=False,
                status=final_status,
                error=final_error,
                recent_events=self._events_snapshot(),
            )
            self._set_snapshot(final_snapshot)
            with self._lock:
                self._thread = None
