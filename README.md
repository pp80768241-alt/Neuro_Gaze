# NeuroGaze

NeuroGaze is a Python prototype for real-time face, eye-gaze, blink, pupil, gesture, and emotion tracking from a webcam feed. It is designed as a practical baseline that prefers MediaPipe face mesh when available, then falls back to dlib or OpenCV Haar cascades so the demo can still run in reduced mode.

## Project tree

```text
neuro gaze/
├── calibration.py
├── data/
├── Dockerfile
├── README.md
├── requirements.txt
├── run_demo.py
├── src/
│   ├── __init__.py
│   ├── blink_detector.py
│   ├── camera.py
│   ├── face_tracker.py
│   ├── gaze.py
│   ├── gesture_recognizer.py
│   ├── logger.py
│   ├── multi_face.py
│   ├── pupil_monitor.py
│   ├── ui_overlay.py
│   └── utils.py
└── tests/
    ├── conftest.py
    ├── test_blink_detector.py
    ├── test_gaze.py
    ├── test_gesture_recognizer.py
    └── test_logger.py
```

## Install

```bash
pip install -r requirements.txt
```

Optional packages that are not guaranteed to exist on every package index are listed separately:

```bash
pip install -r requirements-optional.txt
```

On this machine, `fer` imports successfully, while `deepface` and `pytest` are not available from the configured package index. The app still runs because emotion analysis prefers `fer` and otherwise falls back to `"neutral"`.

If you want to add optional GPU-backed emotion dependencies, install a compatible `tensorflow>=2.5` or `torch>=1.8` build for your machine after the base requirements finish.

## Run

```bash
python run_demo.py
```

## Desktop application

You can also run the new desktop control room that keeps the live preview, calibration launcher,
attention analytics, fatigue scoring, rolling trends, saved profiles, recent events, session history,
and report export inside one window:

```bash
python run_app.py
```

On Windows you can also double-click:

- `run_app.bat` for the desktop application
- `run_calibrated.bat` for the original calibrated demo window

Recommended settings for CPU performance:

- webcam resolution: `640x480`
- one dominant face for the highest FPS
- disable heavy emotion backends if your machine struggles
- gaze smoothing and fixation highlighting are enabled by default
- emotion inference is sampled across frames to help keep FPS stable

The demo writes telemetry to:

- `session_data.csv`
- `session_data.sqlite`

## Calibration

Run the calibration helper, look at each prompted target, and keep your head reasonably steady:

```bash
python calibration.py --screen-width 1920 --screen-height 1080
```

Then run the demo with the saved transform:

```bash
python run_demo.py --calibration-file calibration_matrix.json
```

Example affine calibration logic:

```python
import numpy as np

screen_pts = np.array([[0, 0], [1920, 0], [1920, 1080]])
gaze_pts = np.array([[0.2, 0.3], [0.8, 0.3], [0.8, 0.7]])
A = np.vstack([gaze_pts.T, np.ones(len(gaze_pts))]).T
M = np.linalg.lstsq(A, screen_pts, rcond=None)[0]
gaze_to_screen = lambda x, y: (
    M[0][0] * x + M[1][0] * y + M[2][0],
    M[0][1] * x + M[1][1] * y + M[2][1],
)
```

## Docker

```bash
docker build -t neurogaze .
docker run --rm -it neurogaze
```

Passing a webcam into Docker depends on your host OS and container runtime, so native execution is usually simpler for the real-time demo.

## Verification

If `pytest` is available:

```bash
python -m pytest tests
```

If it is not available, use the standard-library checks:

```bash
python -m unittest discover -s tests
python -m compileall src run_demo.py calibration.py tests
```

## Notes on fallbacks

- `MediaPipe` gives the best result because it includes iris landmarks and supports multiple faces.
- `dlib` works if you provide `shape_predictor_68_face_landmarks.dat` in the project root, but iris and pupil estimates become approximate.
- `OpenCV` Haar cascades are the last fallback and use coarse synthetic eye landmarks.

## Privacy

Notify all subjects being recorded. Raw video is not saved by default; only derived telemetry is written to CSV and SQLite unless you add custom recording logic.
