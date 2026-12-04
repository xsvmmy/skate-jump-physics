"""Per-frame image overlays: skeleton and jump status."""

from __future__ import annotations

import cv2
import numpy as np

from jump_phys.types import JumpEvent, PoseFrame

# MediaPipe pose connections, by keypoint name.
POSE_CONNECTIONS: tuple[tuple[str, str], ...] = (
    ("nose", "left_eye_inner"),
    ("left_eye_inner", "left_eye"),
    ("left_eye", "left_eye_outer"),
    ("left_eye_outer", "left_ear"),
    ("nose", "right_eye_inner"),
    ("right_eye_inner", "right_eye"),
    ("right_eye", "right_eye_outer"),
    ("right_eye_outer", "right_ear"),
    ("mouth_left", "mouth_right"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_pinky"),
    ("left_wrist", "left_index"),
    ("left_wrist", "left_thumb"),
    ("left_pinky", "left_index"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_pinky"),
    ("right_wrist", "right_index"),
    ("right_wrist", "right_thumb"),
    ("right_pinky", "right_index"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_heel"),
    ("left_ankle", "left_foot_index"),
    ("left_heel", "left_foot_index"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_heel"),
    ("right_ankle", "right_foot_index"),
    ("right_heel", "right_foot_index"),
)

_LEFT_COLOR = (255, 160, 0)  # BGR
_RIGHT_COLOR = (0, 140, 255)
_CENTER_COLOR = (200, 200, 200)
_JUMP_COLOR = (0, 200, 0)
_PEAK_COLOR = (0, 215, 255)
PEAK_WINDOW_S = 0.1


def _side_color(a: str, b: str) -> tuple[int, int, int]:
    if a.startswith("left_") or b.startswith("left_"):
        return _LEFT_COLOR
    if a.startswith("right_") or b.startswith("right_"):
        return _RIGHT_COLOR
    return _CENTER_COLOR


def draw_pose(image: np.ndarray, pose: PoseFrame, *, min_visibility: float = 0.5) -> np.ndarray:
    """Return a copy of ``image`` with the skeleton drawn; low-visibility points are skipped."""
    out = image.copy()
    h, w = out.shape[:2]
    pts: dict[str, tuple[int, int]] = {}
    for name, (x, y, vis) in pose.keypoints.items():
        if vis < min_visibility or not (np.isfinite(x) and np.isfinite(y)):
            continue
        pts[name] = (round(x * w), round(y * h))
    for a, b in POSE_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(out, pts[a], pts[b], _side_color(a, b), 2, cv2.LINE_AA)
    for name, p in pts.items():
        cv2.circle(out, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
    return out


def _put_label(
    img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int]
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, img.shape[0] / 720)
    thick = max(1, round(scale * 2))
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, color, thick, cv2.LINE_AA)


def draw_jump_status(image: np.ndarray, timestamp_s: float, jumps: list[JumpEvent]) -> np.ndarray:
    """Return a copy labelled "JUMP <confidence>" (plus "PEAK" near the peak) when inside a jump."""
    out = image.copy()
    scale = max(0.5, out.shape[0] / 720)
    line = round(34 * scale)
    for jump in jumps:
        if not (jump.takeoff_s <= timestamp_s <= jump.landing_s):
            continue
        _put_label(out, f"JUMP  conf {jump.confidence:.2f}", (10, line), _JUMP_COLOR)
        if abs(timestamp_s - jump.peak_s) <= PEAK_WINDOW_S:
            _put_label(out, "PEAK", (10, 2 * line), _PEAK_COLOR)
        break
    return out
