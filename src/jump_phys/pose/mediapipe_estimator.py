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


# Joints used to judge whether a detection is a real, clearly seen person.
_CORE = (0, 11, 12, 23, 24, 25, 26, 27, 28)  # nose, shoulders, hips, knees, ankles


def _core_visibility(landmarks: Any) -> float:
    return float(np.mean([landmarks[i].visibility or 0.0 for i in _CORE]))


def _extent(
    landmarks: Any, box: tuple[float, float, float, float], w: int, h: int
) -> tuple[float, float, float]:
    """Centre x, y and size (larger side of the bounding box) in pixels of the clearly seen
    landmarks, found in the region box (x0, y0, width, height as fractions of the frame)."""
    bx, by, bw, bh = box
    pts = [(lm.x, lm.y) for lm in landmarks if (lm.visibility or 0.0) >= 0.5]
    if len(pts) < 4:
        pts = [(lm.x, lm.y) for lm in landmarks]
    a = np.array(pts, float)
    xs = (bx + a[:, 0] * bw) * w
    ys = (by + a[:, 1] * bh) * h
    return (
        float((xs.min() + xs.max()) / 2),
        float((ys.min() + ys.max()) / 2),
        float(max(xs.max() - xs.min(), ys.max() - ys.min(), 1.0)),
    )


class MediaPipePoseEstimator:
    """Single-person pose estimation using MediaPipe PoseLandmarker in VIDEO mode.

    Frames should be fed in order (tracking state is kept between calls). Tracking is
    reset automatically when a timestamp goes backwards (by more than 1 ms) or jumps
    forward by more than `reset_gap_s`; call `reset()` explicitly at scene cuts.
    Keypoints that fall outside the frame by more than `clamp_epsilon` are clamped and
    given visibility 0.0. The model is loaded lazily on first use.

    By default (follow_skater=False) the whole frame is given to the model, which keeps
    tracking the first person it finds; all tuning was done this way. With
    follow_skater=True the person is first found in the whole frame (up to `search_poses`
    people; only one seen with core visibility >= `acquire_visibility` is accepted, so vague
    shapes in the background are not locked onto), then followed in a square crop around
    them (`crop_scale` x their size). This rescues wide phone shots where the skater enters
    late and the default locks onto something else. When the skater is lost for more than
    `lost_after_s` the whole frame is searched again.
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
        follow_skater: bool = False,
        search_poses: int = 4,
        acquire_visibility: float = 0.6,
        lost_visibility: float = 0.3,
        lost_after_s: float = 0.25,
        crop_scale: float = 2.0,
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
        self.follow_skater = follow_skater
        self.search_poses = search_poses
        self.acquire_visibility = acquire_visibility
        self.lost_visibility = lost_visibility
        self.lost_after_s = lost_after_s
        self.crop_scale = crop_scale
        self._finder: Any = None  # whole-frame, multi-person, IMAGE mode
        self._roi: tuple[float, float, float] | None = None  # crop centre x, y and side, px
        self._lost_since: float | None = None

    def _options(self, mode: str, num_poses: int) -> Any:
        from mediapipe.tasks.python import BaseOptions, vision

        path = self.model_path or ensure_model(self.variant, self.cache_dir)
        return vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=getattr(vision.RunningMode, mode),
            num_poses=num_poses,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_pose_presence_confidence=self.min_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def _load(self) -> Any:
        if self._landmarker is None:
            from mediapipe.tasks.python import vision

            self._landmarker = vision.PoseLandmarker.create_from_options(self._options("VIDEO", 1))
            self._last_ts_ms = -1
            self._last_raw_ms = None
        return self._landmarker

    def _load_finder(self) -> Any:
        if self._finder is None:
            from mediapipe.tasks.python import vision

            self._finder = vision.PoseLandmarker.create_from_options(
                self._options("IMAGE", self.search_poses)
            )
        return self._finder

    def reset(self) -> None:
        """Drop tracking state (call between videos or after a scene cut)."""
        self._drop_tracking()

    def _drop_tracking(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        self._roi = None
        self._lost_since = None

    def close(self) -> None:
        self._drop_tracking()
        if self._finder is not None:
            self._finder.close()
            self._finder = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def estimate(self, frame: Frame) -> PoseFrame:
        image = frame.image
        if image is None or image.ndim != 3 or image.shape[0] == 0 or image.shape[1] == 0:
            return PoseFrame(frame.index, frame.timestamp_s)
        raw_ms = round(frame.timestamp_s * 1000)
        if self._last_raw_ms is not None:
            delta_ms = raw_ms - self._last_raw_ms
            if delta_ms < -1 or delta_ms > self.reset_gap_s * 1000:
                self.reset()  # new clip / seek / big gap: drop tracking state
        if not self.follow_skater:
            lms = self._track(image, raw_ms)
            return self._pose_frame(frame, lms, (0, 0, 1, 1))

        h, w = image.shape[:2]
        if self._roi is None and not self._acquire(image):
            self._last_raw_ms = raw_ms
            return PoseFrame(frame.index, frame.timestamp_s)
        assert self._roi is not None
        x0, y0, side = self._crop_box(w, h)
        lms = self._track(image[y0 : y0 + side, x0 : x0 + side], raw_ms)
        box = (x0 / w, y0 / h, side / w, side / h)
        if lms is None or _core_visibility(lms) < self.lost_visibility:
            if self._lost_since is None:
                self._lost_since = frame.timestamp_s
            elif frame.timestamp_s - self._lost_since > self.lost_after_s:
                self._drop_tracking()  # search the whole frame again from the next frame
                self._last_raw_ms = raw_ms
        else:
            self._lost_since = None
            self._update_roi(lms, box, w, h)
        return self._pose_frame(frame, lms, box)

    def _track(self, image: np.ndarray, raw_ms: int) -> Any:
        """Run the VIDEO-mode landmarker on image; its landmarks (normalized to image) or None."""
        import mediapipe as mp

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
            return None
        return result.pose_landmarks[0] if result.pose_landmarks else None

    def _acquire(self, image: np.ndarray) -> bool:
        """Find the skater in the whole frame and centre the crop on them."""
        import mediapipe as mp

        rgb = np.ascontiguousarray(image[:, :, 2::-1])
        try:
            result = self._load_finder().detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )
        except Exception:  # noqa: BLE001
            return False
        people = [
            p for p in result.pose_landmarks if _core_visibility(p) >= self.acquire_visibility
        ]
        if not people:
            return False
        h, w = image.shape[:2]
        # Prefer the clearest and the biggest person (the filmed skater, not the crowd).
        sizes = [_extent(p, (0, 0, 1, 1), w, h)[2] for p in people]
        biggest = max(sizes)
        best = max(
            range(len(people)),
            key=lambda i: _core_visibility(people[i]) + 0.5 * sizes[i] / biggest,
        )
        cx, cy, size = _extent(people[best], (0, 0, 1, 1), w, h)
        self._roi = (cx, cy, self._side(size, w, h))
        self._lost_since = None
        return True

    def _side(self, size: float, w: int, h: int) -> float:
        return float(np.clip(self.crop_scale * size, min(256, w, h), min(w, h)))

    def _crop_box(self, w: int, h: int) -> tuple[int, int, int]:
        assert self._roi is not None
        cx, cy, side_f = self._roi
        side = round(min(side_f, w, h))
        x0 = round(float(np.clip(cx - side / 2, 0, w - side)))
        y0 = round(float(np.clip(cy - side / 2, 0, h - side)))
        return x0, y0, side

    def _update_roi(self, lms: Any, box: tuple[float, float, float, float], w: int, h: int):
        assert self._roi is not None
        cx, cy, size = _extent(lms, box, w, h)
        ocx, ocy, oside = self._roi
        a, b = 0.5, 0.3  # smoothing: a jittery crop also jitters the landmarks
        self._roi = (
            ocx + a * (cx - ocx),
            ocy + a * (cy - ocy),
            oside + b * (self._side(size, w, h) - oside),
        )

    def _pose_frame(
        self, frame: Frame, lms: Any, box: tuple[float, float, float, float]
    ) -> PoseFrame:
        """Landmarks found in the region box (x0, y0, width, height, as fractions of the
        frame) as a PoseFrame in whole-frame normalized coordinates."""
        if lms is None:
            return PoseFrame(frame.index, frame.timestamp_s)
        bx, by, bw, bh = box
        eps = self.clamp_epsilon
        keypoints: dict[str, Keypoint] = {}
        for name, lm in zip(KEYPOINT_NAMES, lms):
            u, v = float(lm.x), float(lm.y)
            vis = float(lm.visibility if lm.visibility is not None else 0.0)
            if not (-eps <= u <= 1 + eps and -eps <= v <= 1 + eps):
                vis = 0.0  # outside the region the model saw: keep the position but mark unseen
            x, y = bx + u * bw, by + v * bh
            cx, cy = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
            if abs(cx - x) > eps or abs(cy - y) > eps:
                vis = 0.0  # off-frame joint: keep clamped position but mark unseen
            keypoints[name] = (cx, cy, vis)
        return PoseFrame(frame.index, frame.timestamp_s, keypoints)

    def estimate_many(self, frames: Iterable[Frame]) -> Iterator[PoseFrame]:
        for frame in frames:
            yield self.estimate(frame)
