"""Video → landmark traces via MediaPipe HandLandmarker, plus coin pixel scale.

Requires the video extras (mediapipe + opencv), which as of mid-2026 need
Python 3.11/3.12. MediaPipe >= 0.10.x removed the legacy `solutions` API,
so this uses the Tasks API; the hand-landmark model file (~8 MB) is fetched
once from Google's official model storage and cached locally.

The signal core (signal.py) has none of these constraints.
"""

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    _VIDEO_DEPS = True
except ImportError:  # pragma: no cover - exercised only without extras installed
    _VIDEO_DEPS = False

# MediaPipe hand landmark index for the index fingertip — the highest-excursion,
# most reliably tracked point for rest/postural tremor.
INDEX_FINGERTIP = 8

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
_MODEL_CACHE = Path.home() / ".cache" / "tremor-ruler" / "hand_landmarker.task"


@dataclass
class ExtractionResult:
    fps: float
    trace_x_px: np.ndarray  # NaN where the hand was not tracked
    trace_y_px: np.ndarray
    tracked_fraction: float
    coin_diameter_px: float | None


def _require_video_deps() -> None:
    if not _VIDEO_DEPS:
        raise RuntimeError(
            "mediapipe/opencv not installed. Install with: pip install -r "
            "requirements-video.txt (requires Python 3.11/3.12 for MediaPipe)."
        )


def _model_path() -> str:
    """Return the cached hand-landmark model, downloading it on first use."""
    if not _MODEL_CACHE.exists():
        _MODEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_CACHE)  # noqa: S310 - pinned https URL
    return str(_MODEL_CACHE)


def detect_coin_diameter_px(frame_bgr: "np.ndarray") -> float | None:
    """Detect a circular coin via Hough transform; return its diameter in pixels.

    Returns None when no confident circle is found — caller falls back to
    --coin-px manual measurement or reports frequency only.
    """
    _require_video_deps()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    # HOUGH_GRADIENT_ALT: markedly better radius accuracy than classic
    # HOUGH_GRADIENT (which under-measured a synthetic 70 px circle by ~7%);
    # param2 here is circle "perfectness" in [0, 1], not an accumulator count.
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT_ALT,
        dp=1.5,
        minDist=gray.shape[0] // 4,
        param1=300,
        param2=0.8,
        minRadius=8,
        maxRadius=gray.shape[0] // 6,
    )
    if circles is None:
        return None
    # Highest-confidence circle is first.
    return float(circles[0][0][2] * 2)


def extract_traces(video_path: str, landmark: int = INDEX_FINGERTIP) -> ExtractionResult:
    """Run HandLandmarker over every frame; return fingertip x/y pixel traces."""
    _require_video_deps()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=_model_path()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    xs: list[float] = []
    ys: list[float] = []
    coin_px: float | None = None

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx == 0:
                coin_px = detect_coin_diameter_px(frame)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(frame_idx * 1000 / fps)
            res = landmarker.detect_for_video(image, timestamp_ms)
            if res.hand_landmarks:
                lm = res.hand_landmarks[0][landmark]
                xs.append(lm.x * w)
                ys.append(lm.y * h)
            else:
                xs.append(np.nan)
                ys.append(np.nan)
            frame_idx += 1
    cap.release()

    trace_x = np.array(xs)
    trace_y = np.array(ys)
    tracked = 1.0 - float(np.isnan(trace_x).mean()) if trace_x.size else 0.0
    return ExtractionResult(
        fps=fps,
        trace_x_px=trace_x,
        trace_y_px=trace_y,
        tracked_fraction=tracked,
        coin_diameter_px=coin_px,
    )
