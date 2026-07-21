"""Video → landmark traces via MediaPipe Hands, plus coin-based pixel scale.

Requires the [video] extra (mediapipe + opencv), which as of mid-2026 needs
Python 3.11/3.12 — MediaPipe does not yet ship wheels for newer interpreters.
The signal core (signal.py) has no such constraint.
"""

from dataclasses import dataclass

import numpy as np

try:
    import cv2
    import mediapipe as mp

    _VIDEO_DEPS = True
except ImportError:  # pragma: no cover - exercised only without extras installed
    _VIDEO_DEPS = False

# MediaPipe hand landmark index for the index fingertip — the highest-excursion,
# most reliably tracked point for rest/postural tremor.
INDEX_FINGERTIP = 8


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
            "mediapipe/opencv not installed. Install with: pip install "
            "'tremor-ruler[video]' (requires Python 3.11/3.12 for MediaPipe)."
        )


def detect_coin_diameter_px(frame_bgr: "np.ndarray") -> float | None:
    """Detect a circular coin via Hough transform; return its diameter in pixels.

    Returns None when no confident circle is found — caller falls back to
    --coin-px manual measurement or reports frequency only.
    """
    _require_video_deps()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=gray.shape[0] // 4,
        param1=120,
        param2=60,
        minRadius=8,
        maxRadius=gray.shape[0] // 6,
    )
    if circles is None:
        return None
    # Highest-confidence circle is first.
    return float(circles[0][0][2] * 2)


def extract_traces(video_path: str, landmark: int = INDEX_FINGERTIP) -> ExtractionResult:
    """Run MediaPipe Hands over every frame; return fingertip x/y pixel traces."""
    _require_video_deps()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    xs: list[float] = []
    ys: list[float] = []
    coin_px: float | None = None

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    with hands:
        first = True
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if first:
                coin_px = detect_coin_diameter_px(frame)
                first = False
            h, w = frame.shape[:2]
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                lm = res.multi_hand_landmarks[0].landmark[landmark]
                xs.append(lm.x * w)
                ys.append(lm.y * h)
            else:
                xs.append(np.nan)
                ys.append(np.nan)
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
