"""Camera capture helpers for the NeuroGaze runtime."""

from __future__ import annotations

import sys
from typing import Optional

import cv2
import numpy as np

from src.utils import CameraError


class CameraStream:
    """Thin wrapper around OpenCV capture so the rest of the app stays testable."""

    def __init__(self, camera_index: int = 0, fallback_video: Optional[str] = None):
        self.camera_index = camera_index
        self.fallback_video = fallback_video
        self.capture = None
        self.source_label = "unopened"
        opened = self._open_capture()
        if opened is None:
            raise CameraError(
                "Unable to open webcam. Connect a camera or pass a fallback video path."
            )
        self.capture, self.source_label = opened

    def _camera_backends(self) -> list[tuple[str, Optional[int]]]:
        if sys.platform.startswith("win"):
            return [("DirectShow", cv2.CAP_DSHOW), ("Media Foundation", cv2.CAP_MSMF), ("Default", None)]
        return [("Default", None)]

    def _configure_capture(self, capture: cv2.VideoCapture) -> cv2.VideoCapture:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return capture

    def _try_open_camera(
        self, backend_name: str, backend: Optional[int]
    ) -> Optional[tuple[cv2.VideoCapture, str]]:
        if backend is None:
            capture = cv2.VideoCapture(self.camera_index)
        else:
            capture = cv2.VideoCapture(self.camera_index, backend)
        if not capture.isOpened():
            capture.release()
            return None
        return self._configure_capture(capture), backend_name

    def _try_open_fallback(self) -> Optional[tuple[cv2.VideoCapture, str]]:
        if not self.fallback_video:
            return None
        capture = cv2.VideoCapture(self.fallback_video)
        if not capture.isOpened():
            capture.release()
            return None
        return capture, "Fallback video"

    def _open_capture(self) -> Optional[tuple[cv2.VideoCapture, str]]:
        for backend_name, backend in self._camera_backends():
            capture = self._try_open_camera(backend_name, backend)
            if capture is None:
                continue
            stream, label = capture
            ok, frame = stream.read()
            if ok and frame is not None:
                return stream, label
            stream.release()
        return self._try_open_fallback()

    def get_camera_frame(self) -> np.ndarray:
        ok, frame = self.capture.read()
        if ok and frame is not None:
            return frame
        self.release()
        opened = self._open_capture()
        if opened is None:
            raise CameraError("Camera frame could not be read.")
        self.capture, self.source_label = opened
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise CameraError("Camera frame could not be read.")
        return frame

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
            self.source_label = "closed"


_DEFAULT_STREAM: Optional[CameraStream] = None


def get_camera_frame() -> np.ndarray:
    global _DEFAULT_STREAM
    if _DEFAULT_STREAM is None:
        _DEFAULT_STREAM = CameraStream()
    return _DEFAULT_STREAM.get_camera_frame()
