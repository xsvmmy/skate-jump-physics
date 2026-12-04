"""Shared data types: the contracts between io, pose, detection and viz (see CLAUDE.md)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# (x, y, visibility); x and y normalized to [0, 1], y pointing down.
Keypoint = tuple[float, float, float]


@dataclass(frozen=True)
class Frame:
    index: int
    timestamp_s: float
    image: np.ndarray  # BGR, HxWx3


@dataclass(frozen=True)
class PoseFrame:
    index: int
    timestamp_s: float
    keypoints: dict[str, Keypoint] = field(default_factory=dict)  # empty if no person


@dataclass(frozen=True)
class JumpEvent:
    takeoff_s: float
    peak_s: float
    landing_s: float
    height_px: float | None
    confidence: float
    # Hip rise in torso lengths (shoulder-to-hip distance): camera-zoom independent.
    height_torso: float | None = None
