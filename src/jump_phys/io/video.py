"""Video reading and writing built on OpenCV."""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import ClassVar, Literal, Self

import cv2
import numpy as np

from jump_phys.types import Frame

PathLike = str | Path


class VideoIOError(RuntimeError):
    """Raised when a video cannot be opened, decoded or written."""


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frame_count: int  # 0 if the container does not report it
    width: int
    height: int
    duration_s: float  # 0.0 if unknown


def _open(path: PathLike) -> cv2.VideoCapture:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p}")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        raise VideoIOError(f"Cannot open video (unsupported codec or corrupt file): {p}")
    return cap


def _valid_fps(fps: float) -> bool:
    return math.isfinite(fps) and fps > 1e-3


_FPS_CHECK_FRAMES = 30  # frames of container timestamps used to sanity-check FPS
_SEEK_MIN_S = 10.0  # below this, sequential reading is cheap enough
_SEEK_PREROLL_S = 2.0  # land this far before start_s, then grab forward
_FPS_TOLERANCE = 0.10  # relative disagreement that triggers a warning


def _container_fps(timestamps_ms: list[float]) -> float | None:
    """Mean FPS implied by container timestamps, or None if unusable."""
    if len(timestamps_ms) < 2:
        return None
    span = timestamps_ms[-1] - timestamps_ms[0]
    if span <= 0 or any(b < a for a, b in itertools.pairwise(timestamps_ms)):
        return None
    return (len(timestamps_ms) - 1) / (span / 1000.0)


def _warn_if_fps_disagrees(path: PathLike, reported: float, timestamps_ms: list[float]) -> None:
    implied = _container_fps(timestamps_ms)
    if implied is None:
        return
    if abs(implied - reported) / reported > _FPS_TOLERANCE:
        warnings.warn(
            f"{path}: reported FPS {reported:.3f} disagrees with container timestamps "
            f"(~{implied:.3f} FPS over the first {len(timestamps_ms)} frames); "
            "timestamps may be wrong. Consider timestamps='container'.",
            stacklevel=3,
        )


def _probe_container_fps(cap: cv2.VideoCapture) -> float | None:
    """Estimate FPS by grabbing the first frames (consumes them)."""
    ts: list[float] = []
    for _ in range(_FPS_CHECK_FRAMES + 1):
        if not cap.grab():
            break
        ts.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
    return _container_fps(ts)


def get_video_info(path: PathLike) -> VideoInfo:
    """Return basic metadata.

    If the container reports missing/zero FPS, FPS is estimated from container
    timestamps (with a warning); VideoIOError is raised if that fails too.
    """
    cap = _open(path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if not _valid_fps(fps):
            est = _probe_container_fps(cap)
            if est is None:
                raise VideoIOError(
                    f"Video reports missing/zero FPS and container timestamps are unusable: {path}"
                )
            warnings.warn(
                f"{path}: FPS missing or zero; estimated {est:.3f} from container timestamps.",
                stacklevel=2,
            )
            fps = est
    finally:
        cap.release()
    return VideoInfo(fps=fps, frame_count=n, width=w, height=h, duration_s=n / fps)


def read_frames(
    path: PathLike,
    *,
    max_frames: int | None = None,
    stride: int = 1,
    start_s: float | None = None,
    end_s: float | None = None,
    timestamps: Literal["fps", "container"] = "fps",
    seek: bool = True,
) -> Iterator[Frame]:
    """Lazily yield BGR frames.

    Frame.index is the index in the source video (not the yielded count).
    Timestamps: "fps" (default) gives index / fps; "container" uses the
    container's own per-frame timestamps (CAP_PROP_POS_MSEC), which is right
    for variable-frame-rate video. In "fps" mode a warning is emitted if the
    reported FPS disagrees with the container timestamps of the first frames,
    and if FPS is missing/zero it falls back to container timestamps (with a
    warning). Only every `stride`-th frame (counted from the first frame inside
    the window) is yielded. The window is [start_s, end_s): frames with
    start_s <= timestamp < end_s. max_frames caps yielded frames.

    With seek=True (default) and start_s beyond a few seconds, the reader jumps
    to about 2 s before start_s (CAP_PROP_POS_FRAMES) and decodes forward, so
    late windows do not decode the whole video. Index and timestamp are the
    same as a sequential read; if the landing position fails a sanity check it
    warns and falls back to a sequential read. seek=False always reads from
    the start. If decoding stops well before the reported frame count, a
    warning is emitted.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if max_frames is not None and max_frames < 0:
        raise ValueError(f"max_frames must be >= 0, got {max_frames}")
    if start_s is not None and start_s < 0:
        raise ValueError(f"start_s must be >= 0, got {start_s}")
    if start_s is not None and end_s is not None and end_s < start_s:
        raise ValueError(f"end_s ({end_s}) must be >= start_s ({start_s})")
    if timestamps not in ("fps", "container"):
        raise ValueError(f"timestamps must be 'fps' or 'container', got {timestamps!r}")
    return _iter_frames(path, max_frames, stride, start_s, end_s, timestamps, seek)


def _iter_frames(
    path: PathLike,
    max_frames: int | None,
    stride: int,
    start_s: float | None,
    end_s: float | None,
    timestamps: str,
    seek: bool,
) -> Iterator[Frame]:
    cap = _open(path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        expected = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), 0)
        use_container = timestamps == "container"
        if not use_container and not _valid_fps(fps):
            warnings.warn(
                f"{path}: FPS missing or zero; using container timestamps.",
                stacklevel=3,
            )
            use_container = True
        check_fps = not use_container
        probe: list[float] = []
        last_container_t = -math.inf
        yielded = 0
        index = 0
        seeked = False
        if seek and start_s is not None and start_s > _SEEK_MIN_S and _valid_fps(fps):
            target = max(0, int(start_s * fps) - int(_SEEK_PREROLL_S * fps))
            if cap.set(cv2.CAP_PROP_POS_FRAMES, target):
                landed = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                if abs(landed - target) <= 1:
                    index, seeked = landed, True
            if not seeked:
                warnings.warn(f"{path}: seeking failed; reading sequentially.", stacklevel=3)
                cap.release()
                cap = _open(path)
        taken = 0  # frames inside the window seen so far
        while max_frames is None or yielded < max_frames:
            if not cap.grab():
                # Decoding stopped; warn if that is well before the reported end.
                if expected and index < expected - max(2, expected // 100):
                    warnings.warn(
                        f"{path}: decoding failed at frame {index}, but the "
                        f"container reports {expected} frames; output is truncated.",
                        stacklevel=3,
                    )
                break
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if seeked:
                seeked = False
                if abs(pos_ms / 1000.0 - index / fps) > 1.5 / fps:
                    warnings.warn(
                        f"{path}: seek landed at {pos_ms / 1000.0:.3f} s, expected "
                        f"{index / fps:.3f} s; reading sequentially.",
                        stacklevel=3,
                    )
                    cap.release()
                    cap = _open(path)
                    index = 0
                    continue
            if check_fps and len(probe) <= _FPS_CHECK_FRAMES:
                probe.append(pos_ms)
                if len(probe) == _FPS_CHECK_FRAMES + 1:
                    _warn_if_fps_disagrees(path, fps, probe)
            if use_container:
                t = pos_ms / 1000.0
                if index > 0 and t < last_container_t:
                    raise VideoIOError(
                        f"{path}: container timestamps are not monotonic at frame "
                        f"{index}; cannot use timestamps='container'."
                    )
                last_container_t = t
            else:
                t = index / fps
            if end_s is not None and t >= end_s:
                break
            if start_s is None or t >= start_s:
                if taken % stride == 0:
                    ok, image = cap.retrieve()
                    if not ok:
                        warnings.warn(
                            f"{path}: failed to decode frame {index} "
                            f"(container reports {expected} frames).",
                            stacklevel=3,
                        )
                        break
                    yield Frame(index=index, timestamp_s=t, image=image)
                    yielded += 1
                taken += 1
            index += 1
    finally:
        cap.release()


class VideoWriter:
    """Context manager writing BGR frames to a video file.

    size is (width, height). Format is chosen by file extension (.mp4 -> mp4v,
    .avi -> MJPG). Pass fourcc (4 chars) to override.
    """

    _FOURCC: ClassVar[dict[str, str]] = {
        ".mp4": "mp4v",
        ".m4v": "mp4v",
        ".mov": "mp4v",
        ".avi": "MJPG",
        ".mkv": "mp4v",
    }

    def __init__(
        self,
        path: PathLike,
        fps: float,
        size: tuple[int, int],
        *,
        fourcc: str | None = None,
    ) -> None:
        if not _valid_fps(float(fps)):
            raise ValueError(f"fps must be a positive finite number, got {fps}")
        w, h = size
        if w <= 0 or h <= 0:
            raise ValueError(f"size must be positive (width, height), got {size}")
        self.path = Path(path)
        self.fps = float(fps)
        self.size = (int(w), int(h))
        self._fourcc = fourcc
        self._writer: cv2.VideoWriter | None = None
        self.frames_written = 0

    def __enter__(self) -> Self:
        self.open()
        return self

    def open(self) -> None:
        if self._writer is not None:
            return
        code = self._fourcc or self._FOURCC.get(self.path.suffix.lower())
        if code is None or len(code) != 4:
            raise VideoIOError(
                f"Unsupported output extension {self.path.suffix!r}; use .mp4/.avi/.mov/.mkv "
                "or pass a 4-character fourcc"
            )
        if not self.path.parent.is_dir():
            raise FileNotFoundError(f"Output directory does not exist: {self.path.parent}")
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*code), self.fps, self.size)
        if not writer.isOpened():
            writer.release()
            raise VideoIOError(f"Cannot open writer for {self.path} with codec {code!r}")
        self._writer = writer

    def write(self, image: np.ndarray) -> None:
        if self._writer is None:
            raise VideoIOError("VideoWriter is not open; use it as a context manager")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 BGR image, got shape {image.shape}")
        if image.dtype != np.uint8:
            raise ValueError(f"Expected uint8 image, got {image.dtype}")
        h, w = image.shape[:2]
        if (w, h) != self.size:
            raise ValueError(f"Frame size {(w, h)} does not match writer size {self.size}")
        self._writer.write(image)
        self.frames_written += 1

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()
