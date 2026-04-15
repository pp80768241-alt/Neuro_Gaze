"""Run the full NeuroGaze webcam prototype."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict, deque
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
from src.runtime import detect_emotion, is_fixation, load_calibration
from src.ui_overlay import OverlayRenderer
from src.utils import CameraError, MovingAverageSmoother


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NeuroGaze real-time prototype.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--fallback-video", default=None)
    parser.add_argument("--screen-width", type=int, default=1920)
    parser.add_argument("--screen-height", type=int, default=1080)
    parser.add_argument("--calibration-file", default=None)
    parser.add_argument("--use-gpu", action="store_true", help="Reserved for heavy emotion models.")
    args = parser.parse_args()

    calibration = load_calibration(args.calibration_file)
    try:
        camera = CameraStream(camera_index=args.camera_index, fallback_video=args.fallback_video)
    except CameraError as exc:
        print(f"Camera error: {exc}")
        return
    tracker = FaceTracker(max_faces=5)
    blink_detector = BlinkDetector()
    pupil_monitor = PupilMonitor()
    logger = SessionLogger(csv_path="session_data.csv", sqlite_path="session_data.sqlite")
    overlay = OverlayRenderer()
    gaze_paths: Dict[int, Deque[Tuple[float, float]]] = defaultdict(lambda: deque(maxlen=30))
    double_blink_state: Dict[int, Dict[str, float]] = defaultdict(lambda: {"count": 0.0, "last_time": 0.0})
    gaze_smoothers: Dict[int, MovingAverageSmoother] = defaultdict(lambda: MovingAverageSmoother(window_size=5))
    emotion_cache: Dict[int, Tuple[str, float, int]] = {}
    fps_window: Deque[float] = deque(maxlen=30)
    frame_index = 0

    try:
        while True:
            frame_index += 1
            started = time.perf_counter()
            frame = camera.get_camera_frame()
            faces = tracker.get_face_landmarks(frame)
            primary = select_primary_face(faces)

            for face in faces:
                gaze = estimate_gaze(
                    face,
                    screen_size=(args.screen_width, args.screen_height),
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

                overlay_point = (
                    gaze[0] / args.screen_width * frame.shape[1],
                    gaze[1] / args.screen_height * frame.shape[0],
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

            elapsed = max(time.perf_counter() - started, 1e-6)
            fps_window.append(1.0 / elapsed)
            fps = sum(fps_window) / len(fps_window)
            cv2.putText(
                frame,
                f"FPS {fps:.1f}",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow("NeuroGaze Demo", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
