"""End-to-end pipeline: video -> poses -> jumps (-> optional annotated video and plot).

Usage:
    python -m jump_phys.pipeline VIDEO [--out-dir DIR] [--stride N] [--start S] [--end S]
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from jump_phys.detection import DetectionParams, detect_jumps
from jump_phys.io import VideoInfo, get_video_info, read_frames
from jump_phys.pose import MediaPipePoseEstimator, PoseEstimator
from jump_phys.types import JumpEvent, PoseFrame

# Used when DetectionParams has no min_effective_fps of its own.
_DEFAULT_MIN_EFFECTIVE_FPS = 20.0


@dataclass(frozen=True)
class PipelineResult:
    video: Path
    info: VideoInfo
    poses: list[PoseFrame]
    jumps: list[JumpEvent]
    params: DetectionParams
    stride: int = 1
    start_s: float | None = None
    end_s: float | None = None


def analyze_video(
    video_path: str | Path,
    *,
    estimator: PoseEstimator | None = None,
    params: DetectionParams | None = None,
    stride: int = 1,
    start_s: float | None = None,
    end_s: float | None = None,
    progress: Callable[[int], None] | None = None,
    timestamps: str = "fps",
) -> PipelineResult:
    """Run pose estimation and jump detection over a video (or a time window of it).

    A passed-in estimator is reset first, so one estimator can be reused across videos.
    timestamps: "fps" (index / fps, the default and what all tuning used) or "container"
    (per-frame container timestamps, right for variable-frame-rate video such as phones).
    """
    video_path = Path(video_path)
    info = get_video_info(video_path)

    # Detection works in normalized coordinates; give it the real frame geometry.
    params = params or DetectionParams()
    if info.width > 0 and info.height > 0:
        params = dataclasses.replace(
            params,
            aspect_ratio=info.width / info.height,
            image_height_px=params.image_height_px or info.height,
        )
    else:
        warnings.warn(
            f"{video_path}: container reports frame size {info.width}x{info.height}; "
            "using default aspect ratio and no pixel heights",
            stacklevel=2,
        )

    min_fps = getattr(params, "min_effective_fps", _DEFAULT_MIN_EFFECTIVE_FPS)
    effective_fps = info.fps / stride
    if effective_fps < min_fps:
        warnings.warn(
            f"analyzing at {effective_fps:.1f} fps ({info.fps:.1f} fps / stride {stride}); "
            f"below {min_fps:.0f} fps, short jumps are likely to be missed or mistimed",
            stacklevel=2,
        )

    own_estimator = estimator is None
    if estimator is None:
        estimator = MediaPipePoseEstimator()
    elif hasattr(estimator, "reset"):
        estimator.reset()  # don't carry tracking state over from a previous video

    try:
        poses: list[PoseFrame] = []
        frames = read_frames(
            video_path,
            stride=stride,
            start_s=start_s,
            end_s=end_s,
            timestamps=timestamps,  # type: ignore[arg-type]
        )
        for pose in estimator.estimate_many(frames):
            poses.append(pose)
            if progress:
                progress(len(poses))
    finally:
        if own_estimator:
            estimator.close()  # type: ignore[attr-defined]

    return PipelineResult(
        video=video_path,
        info=info,
        poses=poses,
        jumps=detect_jumps(poses, params),
        params=params,
        stride=stride,
        start_s=start_s,
        end_s=end_s,
    )


# Container timestamps that drift more than this fraction of a frame from index / fps over the
# first frames mean a variable frame rate (typical for phones).
VFR_TOLERANCE_FRAMES = 0.5
VFR_PROBE_FRAMES = 120


def timestamp_mode(video: str | Path, fps: float) -> str:
    """ "container" for variable-frame-rate video, else "fps" (what the models were tuned on)."""
    import cv2

    if not fps or fps <= 0:
        return "container"
    cap = cv2.VideoCapture(str(video))
    try:
        worst, first = 0.0, None
        for i in range(VFR_PROBE_FRAMES):
            if not cap.grab():
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if first is None:
                first = t
            worst = max(worst, abs((t - first) - i / fps) * fps)
    finally:
        cap.release()
    return "container" if worst > VFR_TOLERANCE_FRAMES else "fps"
