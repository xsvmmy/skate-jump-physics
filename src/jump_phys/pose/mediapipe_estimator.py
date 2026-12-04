"""MediaPipe PoseLandmarker (Tasks API) implementation of the PoseEstimator protocol."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Literal, Protocol, Self, runtime_checkable

import numpy as np

from jump_phys.types import Frame, Keypoint, PoseFrame

ModelVariant = Literal["lite", "full", "heavy"]

# The 33 MediaPipe landmarks, in model output order.
KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{variant}/float16/latest/pose_landmarker_{variant}.task"
)


def default_cache_dir() -> Path:
    """$JUMP_PHYS_CACHE, else the repo's models/ folder (source checkout), else
    ~/.cache/jump_phys."""
    env = os.environ.get("JUMP_PHYS_CACHE")
    if env:
        return Path(env)
    repo_models = Path(__file__).resolve().parents[3] / "models"
    if repo_models.is_dir():
        return repo_models
    return Path.home() / ".cache" / "jump_phys"


def ensure_model(variant: ModelVariant = "heavy", cache_dir: Path | None = None) -> Path:
    """Return the path to the .task model file, downloading it on first use."""
    if variant not in ("lite", "full", "heavy"):
        raise ValueError(f"unknown model variant: {variant!r}")
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    path = cache / f"pose_landmarker_{variant}.task"
    if path.exists() and path.stat().st_size > 0:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    url = _MODEL_URL.format(variant=variant)
    fd, tmp_name = tempfile.mkstemp(dir=cache, suffix=".part")
    try:
        with (
            os.fdopen(fd, "wb") as out,
            urllib.request.urlopen(url, timeout=60) as resp,
        ):
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        os.replace(tmp_name, path)  # atomic: no partial files in the cache
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


@runtime_checkable
class PoseEstimator(Protocol):
    def estimate(self, frame: Frame) -> PoseFrame: ...

    def estimate_many(self, frames: Iterable[Frame]) -> Iterator[PoseFrame]: ...


class MediaPipePoseEstimator:
    """Single-person pose estimation using MediaPipe PoseLandmarker in VIDEO mode.

    Frames should be fed in order (tracking state is kept between calls). Tracking is
    reset automatically when a timestamp goes backwards (by more than 1 ms) or jumps
    forward by more than `reset_gap_s`; call `reset()` explicitly at scene cuts.
    Keypoints that fall outside the frame by more than `clamp_epsilon` are clamped and
    given visibility 0.0. The model is loaded lazily on first use.
    """

    def __init__(
        self,
        variant: ModelVariant = "heavy",
        *,
        model_path: str | Path | None = None,
        cache_dir: Path | None = None,
        min_detection_confidence: float = 0.3,
        min_presence_confidence: float = 0.3,
        min_tracking_confidence: float = 0.3,
        reset_gap_s: float = 0.5,
        clamp_epsilon: float = 0.01,
    ) -> None:
        self.variant = variant
        self.model_path = Path(model_path) if model_path is not None else None
        self.cache_dir = cache_dir
        self.min_detection_confidence = min_detection_confidence
        self.min_presence_confidence = min_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._landmarker: Any = None
        self.reset_gap_s = reset_gap_s
        self.clamp_epsilon = clamp_epsilon
        self._last_ts_ms = -1  # last timestamp sent to the model (after any bump)
        self._last_raw_ms: int | None = None  # last unbumped frame timestamp

    def _load(self) -> Any:
        if self._landmarker is None:
            from mediapipe.tasks.python import BaseOptions, vision

            path = self.model_path or ensure_model(self.variant, self.cache_dir)
            options = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=self.min_detection_confidence,
                min_pose_presence_confidence=self.min_presence_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
            self._last_ts_ms = -1
            self._last_raw_ms = None
        return self._landmarker

    def reset(self) -> None:
        """Drop tracking state (call between videos or after a scene cut)."""
        self.close()

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def estimate(self, frame: Frame) -> PoseFrame:
        image = frame.image
        if image is None or image.ndim != 3 or image.shape[0] == 0 or image.shape[1] == 0:
            return PoseFrame(frame.index, frame.timestamp_s)
        import mediapipe as mp

        raw_ms = round(frame.timestamp_s * 1000)
        if self._landmarker is not None and self._last_raw_ms is not None:
            delta_ms = raw_ms - self._last_raw_ms
            if delta_ms < -1 or delta_ms > self.reset_gap_s * 1000:
                self.reset()  # new clip / seek / big gap: drop tracking state
        landmarker = self._load()
        rgb = np.ascontiguousarray(image[:, :, 2::-1])  # BGR -> RGB
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode requires strictly increasing integer millisecond timestamps.
        ts_ms = max(raw_ms, self._last_ts_ms + 1)  # bump only tiny collisions
        self._last_ts_ms = ts_ms
        self._last_raw_ms = raw_ms
        try:
            result = landmarker.detect_for_video(mp_image, ts_ms)
        except Exception:  # noqa: BLE001  a bad frame must not abort a whole video
            return PoseFrame(frame.index, frame.timestamp_s)
        if not result.pose_landmarks:
            return PoseFrame(frame.index, frame.timestamp_s)
        keypoints: dict[str, Keypoint] = {}
        for name, lm in zip(KEYPOINT_NAMES, result.pose_landmarks[0]):
            x, y = float(lm.x), float(lm.y)
            vis = float(lm.visibility if lm.visibility is not None else 0.0)
            cx, cy = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
            eps = self.clamp_epsilon
            if abs(cx - x) > eps or abs(cy - y) > eps:
                vis = 0.0  # off-frame joint: keep clamped position but mark unseen
            keypoints[name] = (cx, cy, vis)
        return PoseFrame(frame.index, frame.timestamp_s, keypoints)

    def estimate_many(self, frames: Iterable[Frame]) -> Iterator[PoseFrame]:
        for frame in frames:
            yield self.estimate(frame)
