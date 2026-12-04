"""Render a video that shows what the physics model sees.

Per frame:
- the skeleton (dim), with the three body lines the rotation counter measures highlighted:
  shoulder line (yellow), hip line (magenta), head direction = nose minus shoulder midpoint
  (cyan);
- during each detected flight: a top-down dial (camera at the bottom) whose needle starts at
  the skater's measured facing at takeoff (green tick) and ends at the measured facing at
  landing (red tick), going round the number of whole turns closest to the spin fit;
- a small live chart of the squared shoulder width (the swap-proof signal; it peaks twice per
  turn) with the fitted wave;
- a result card (element, jump type with probability, rotations with confidence) from 1 s
  before takeoff until 2.5 s after landing.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from jump_phys.io import VideoWriter, get_video_info, read_frames
from jump_phys.report import JUMP_NAMES, VideoReport
from jump_phys.types import PoseFrame
from jump_phys.viz.overlay import POSE_CONNECTIONS

SHOULDER = (0, 220, 255)  # BGR yellow
HIP = (255, 0, 220)  # magenta
HEAD = (255, 220, 0)  # cyan
DIM = (170, 170, 170)
WHITE = (255, 255, 255)
GREEN = (80, 220, 80)
AMBER = (0, 180, 255)
CARD_BEFORE_S = 1.0
CARD_AFTER_S = 2.5
MIN_VIS = 0.3


def _pts(pose: PoseFrame, w: int, h: int) -> dict[str, tuple[int, int]]:
    out = {}
    for name, (x, y, v) in pose.keypoints.items():
        if v >= MIN_VIS and math.isfinite(x) and math.isfinite(y):
            out[name] = (round(x * w), round(y * h))
    return out


def _text(img, text, org, scale, color=WHITE, thick=None, bg=True):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = thick or max(1, round(scale * 2))
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    x, y = org
    if bg:
        cv2.rectangle(img, (x - 4, y - th - 5), (x + tw + 4, y + base + 3), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, color, thick, cv2.LINE_AA)
    return th + base + 10


def draw_body(img: np.ndarray, pose: PoseFrame) -> None:
    h, w = img.shape[:2]
    p = _pts(pose, w, h)
    t = max(1, round(h / 360))
    for a, b in POSE_CONNECTIONS:
        if a in p and b in p:
            cv2.line(img, p[a], p[b], DIM, t, cv2.LINE_AA)
    for a, b, color in (
        ("left_shoulder", "right_shoulder", SHOULDER),
        ("left_hip", "right_hip", HIP),
    ):
        if a in p and b in p:
            cv2.line(img, p[a], p[b], color, 3 * t, cv2.LINE_AA)
    if "nose" in p and "left_shoulder" in p and "right_shoulder" in p:
        mid = (
            (p["left_shoulder"][0] + p["right_shoulder"][0]) // 2,
            (p["left_shoulder"][1] + p["right_shoulder"][1]) // 2,
        )
        cv2.arrowedLine(img, mid, p["nose"], HEAD, 2 * t, cv2.LINE_AA, tipLength=0.3)
    for q in p.values():
        cv2.circle(img, q, 2 * t, WHITE, -1, cv2.LINE_AA)


def _shoulder_signal(poses: list[PoseFrame], t0: float, t1: float, aspect: float):
    """(t, squared shoulder width) over [t0, t1], normalized to unit max."""
    ts, ys = [], []
    for p in poses:
        if not (t0 <= p.timestamp_s <= t1):
            continue
        a = p.keypoints.get("left_shoulder")
        b = p.keypoints.get("right_shoulder")
        if not a or not b or min(a[2], b[2]) < MIN_VIS:
            continue
        dx = (b[0] - a[0]) * aspect
        ts.append(p.timestamp_s)
        ys.append(dx * dx)
    ts, ys = np.array(ts), np.array(ys)
    if len(ys) and ys.max() > 0:
        ys = ys / ys.max()
    return ts, ys


def _fit_wave(ts: np.ndarray, ys: np.ndarray, rate: float):
    """Least-squares c + a cos(2wt) + b sin(2wt) at the model's rate (twice per turn)."""
    if len(ts) < 4 or not (rate > 0):
        return None
    w = 2 * math.pi * rate * 2
    X = np.column_stack([np.ones_like(ts), np.cos(w * ts), np.sin(w * ts)])
    coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
    return lambda t: coef[0] + coef[1] * np.cos(w * t) + coef[2] * np.sin(w * t)


# Facing direction (yaw) from 2D pose, used to orient the dial.
# Convention (same as the jump-type model's rotation_direction): with dx = x_right - x_left of
# the shoulders and n = nose x minus the shoulder midpoint x, each scaled by its typical size,
# theta = atan2(n, dx): 0 = facing away from the camera, pi/2 = facing image right, pi = facing
# the camera, -pi/2 = facing image left. A counter-clockwise skater (seen from above) has
# theta decreasing.
FACING_WINDOW_S = 0.12  # frames averaged at takeoff / landing
SCALE_WINDOW_S = 1.0  # frames used to measure the typical shoulder width / nose offset


def _facing_parts(p: PoseFrame, aspect: float):
    k = p.keypoints
    ls, rs, nose = k.get("left_shoulder"), k.get("right_shoulder"), k.get("nose")
    if not ls or not rs or not nose or min(ls[2], rs[2], nose[2]) < MIN_VIS:
        return None
    dx = (rs[0] - ls[0]) * aspect
    n = (nose[0] - (rs[0] + ls[0]) / 2) * aspect
    return dx, n


def _facing(poses, t0: float, t1: float, aspect: float, W: float, N: float):
    """Circular mean facing angle over [t0, t1], or None if not measurable."""
    vecs = []
    for p in poses:
        if t0 <= p.timestamp_s <= t1:
            parts = _facing_parts(p, aspect)
            if parts:
                th = math.atan2(parts[1] / N, parts[0] / W)
                vecs.append((math.cos(th), math.sin(th)))
    if not vecs:
        return None
    c, s_ = np.mean(vecs, axis=0)
    if math.hypot(c, s_) < 0.5:  # the frames disagree: don't pretend
        return None
    return math.atan2(s_, c)


class _JumpView:
    def __init__(self, j, poses, aspect):
        self.j = j
        ev = j.event
        self.t0, self.t1 = ev.takeoff_s, ev.landing_s
        self.rate = j.rotation.rate_rev_s if math.isfinite(j.rotation.rate_rev_s) else 0.0
        # Counter-clockwise (the usual direction, and the default when unknown): theta falls.
        self.dtheta_sign = 1.0 if j.clockwise else -1.0
        self.ts, self.ys = _shoulder_signal(poses, self.t0, self.t1, aspect)
        self.wave = _fit_wave(self.ts, self.ys, self.rate)
        parts = [
            _facing_parts(p, aspect)
            for p in poses
            if self.t0 - SCALE_WINDOW_S <= p.timestamp_s <= self.t1 + SCALE_WINDOW_S
        ]
        parts = [q for q in parts if q]
        W = float(np.percentile([abs(q[0]) for q in parts], 90)) if parts else 0.0
        N = float(np.percentile([abs(q[1]) for q in parts], 90)) if parts else 0.0
        self.theta_takeoff = self.theta_landing = None
        if W > 0 and N > 0:
            self.theta_takeoff = _facing(poses, self.t0 - FACING_WINDOW_S, self.t0, aspect, W, N)
            self.theta_landing = _facing(poses, self.t1, self.t1 + FACING_WINDOW_S, aspect, W, N)
        # Needle sweep from the takeoff facing to the landing facing. The angle past the last
        # whole turn comes from the two measured directions; the number of whole turns is the
        # one that brings the sweep closest to the spin fit's air turns. Without both
        # directions the needle simply turns at the fitted rate.
        fitted = 2 * math.pi * self.rate * (self.t1 - self.t0)
        self.sweep = self.dtheta_sign * fitted
        if self.theta_takeoff is not None and self.theta_landing is not None:
            delta = ((self.theta_landing - self.theta_takeoff) * self.dtheta_sign) % (2 * math.pi)
            k = max(0, round((fitted - delta) / (2 * math.pi)))
            self.sweep = self.dtheta_sign * (k * 2 * math.pi + delta)


def _dial_point(c, r, theta):
    """Top-down dial, camera at the bottom: facing the camera points down."""
    return (round(c[0] + r * math.sin(theta)), round(c[1] - r * math.cos(theta)))


def _gauge(img, view: _JumpView, t: float, scale: float) -> None:
    w = img.shape[1]
    r = round(55 * scale)
    c = (w - r - round(20 * scale), r + round(20 * scale))
    cv2.circle(img, c, r + 6, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, c, r, DIM, 1, cv2.LINE_AA)
    # camera marker at the bottom of the dial
    cam = (c[0], c[1] + r + 2)
    cv2.rectangle(img, (cam[0] - 7, cam[1] - 4), (cam[0] + 7, cam[1] + 4), WHITE, -1)
    oriented = view.theta_takeoff is not None
    start = view.theta_takeoff if oriented else math.pi  # unknown: start facing the camera
    frac = min(max((t - view.t0) / max(view.t1 - view.t0, 1e-6), 0.0), 1.0)
    turns = abs(view.sweep) * frac / (2 * math.pi)
    theta = start + view.sweep * frac
    # trail from the takeoff direction to the needle (at most one full circle shown)
    steps = max(2, int(min(turns, 1.0) * 60))
    span = view.dtheta_sign * 2 * math.pi * min(turns, 1.0)
    trail = [_dial_point(c, r * 0.75, theta - span + span * k / (steps - 1)) for k in range(steps)]
    if turns > 0:
        cv2.polylines(
            img, [np.array(trail).reshape(-1, 1, 2)], False, (0, 120, 160), 3, cv2.LINE_AA
        )
    if oriented:
        cv2.line(
            img, _dial_point(c, r * 0.8, start), _dial_point(c, r, start), GREEN, 4, cv2.LINE_AA
        )
    if view.theta_landing is not None and t >= view.t1:
        tl = view.theta_landing
        cv2.line(
            img, _dial_point(c, r * 0.8, tl), _dial_point(c, r, tl), (60, 60, 255), 4, cv2.LINE_AA
        )
    cv2.line(img, c, _dial_point(c, r * 0.9, theta), SHOULDER, 3, cv2.LINE_AA)
    cv2.circle(img, c, 4, SHOULDER, -1, cv2.LINE_AA)
    y = c[1] + r + round(30 * scale)
    y += _text(img, f"facing turned {turns:.1f}", (c[0] - r - round(40 * scale), y), 0.55 * scale)
    if oriented:
        y += _text(
            img, "green: takeoff facing", (c[0] - r - round(40 * scale), y), 0.42 * scale, GREEN
        )
        if view.theta_landing is not None and t >= view.t1:
            _text(
                img,
                "red: landing facing",
                (c[0] - r - round(40 * scale), y),
                0.42 * scale,
                (60, 60, 255),
            )
    else:
        _text(img, "takeoff facing unclear", (c[0] - r - round(40 * scale), y), 0.42 * scale, DIM)


def _chart(img, view: _JumpView, t: float, scale: float) -> None:
    if len(view.ts) < 2:
        return
    h, w = img.shape[:2]
    cw, ch = round(260 * scale), round(90 * scale)
    x0, y0 = w - cw - round(20 * scale), h - ch - round(20 * scale)
    overlay = img.copy()
    cv2.rectangle(
        overlay, (x0 - 8, y0 - round(26 * scale)), (x0 + cw + 8, y0 + ch + 8), (0, 0, 0), -1
    )
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    _text(img, "shoulder width (peaks 2x per turn)", (x0, y0 - 6), 0.42 * scale, DIM, bg=False)
    span = max(view.t1 - view.t0, 1e-6)

    def xy(tt, yy):
        return (round(x0 + (tt - view.t0) / span * cw), round(y0 + ch - yy * ch))

    if view.wave is not None:
        tt = np.linspace(view.t0, min(t, view.t1), 120)
        if len(tt) > 1:
            pts = np.array([xy(a, float(np.clip(b, 0, 1))) for a, b in zip(tt, view.wave(tt))])
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, SHOULDER, 2, cv2.LINE_AA)
    for a, b in zip(view.ts, view.ys):
        if a <= t:
            cv2.circle(img, xy(a, b), max(2, round(3 * scale)), WHITE, -1, cv2.LINE_AA)


def _card(img, j, scale: float) -> None:
    jt, lab = j.jump_type, j.rotation_label
    p = jt.probabilities.get(jt.top, 0.0)
    x, y = round(16 * scale), round(40 * scale)
    y += _text(img, j.element, (x, y), 1.3 * scale, WHITE, thick=max(2, round(3 * scale)))
    if jt.jump_type is not None:
        tline = f"Type: {JUMP_NAMES.get(jt.top, jt.top)}  {p:.0%}"
        tcol = GREEN if p >= 0.8 else WHITE
    else:
        a, b = jt.candidates
        tline = (
            f"Type: {JUMP_NAMES[a]} {jt.probabilities[a]:.0%} or "
            f"{JUMP_NAMES[b]} {jt.probabilities[b]:.0%}"
        )
        tcol = AMBER
    y += _text(img, tline, (x, y), 0.65 * scale, tcol)
    if lab.committed:
        rline, rcol = f"Rotations: {lab.digit}  (confidence {lab.confidence:.0%})", GREEN
    elif lab.candidates:
        rline = (
            f"Rotations: {lab.candidates[0]} or {lab.candidates[1]}  (unsure, {lab.confidence:.0%})"
        )
        rcol = AMBER
    else:
        rline, rcol = "Rotations: could not estimate", AMBER
    y += _text(img, rline, (x, y), 0.65 * scale, rcol)
    est = lab.rotations_est
    if math.isfinite(est):
        y += _text(img, f"Estimated turns: {est:.2f}", (x, y), 0.55 * scale, DIM)
    _text(img, "Calls (q < << e !): not available yet", (x, y), 0.5 * scale, DIM)


def _legend(img, scale: float) -> None:
    h = img.shape[0]
    x, y = round(16 * scale), h - round(70 * scale)
    box_w = round(190 * scale)
    cv2.rectangle(
        img, (x - 8, y - round(24 * scale)), (x + box_w, y + round(56 * scale)), (0, 0, 0), -1
    )
    for label, color in (
        ("shoulder line", SHOULDER),
        ("hip line", HIP),
        ("head direction", HEAD),
    ):
        cv2.line(img, (x, y - 5), (x + round(26 * scale), y - 5), color, 3, cv2.LINE_AA)
        _text(img, label, (x + round(34 * scale), y), 0.5 * scale, WHITE)
        y += round(24 * scale)


def render_physics_video(
    video_path: str | Path,
    poses: list[PoseFrame],
    report: VideoReport,
    out_path: str | Path,
    *,
    timestamps: str = "fps",
    end_s: float | None = None,
) -> Path:
    """Write the overlay video. Re-encodes to H.264 with ffmpeg when available so it plays
    everywhere (OpenCV alone writes MPEG-4 Part 2). Returns the path written."""
    out_path = Path(out_path)
    info = get_video_info(video_path)
    aspect = info.width / info.height if info.width and info.height else 16 / 9
    by_index = {p.index: p for p in poses}
    views = [_JumpView(j, poses, aspect) for j in report.jumps]
    tmp_dir = Path(tempfile.mkdtemp(dir=out_path.parent, prefix=".render_"))
    raw = tmp_dir / "raw.mp4"
    writer = None
    try:
        for frame in read_frames(video_path, end_s=end_s, timestamps=timestamps):  # type: ignore[arg-type]
            img = frame.image.copy()
            h, w = img.shape[:2]
            scale = max(0.6, h / 720)
            if writer is None:
                writer = VideoWriter(raw, info.fps or 25.0, size=(w, h)).__enter__()
            pose = by_index.get(frame.index)
            if pose is not None and pose.keypoints:
                draw_body(img, pose)
            t = frame.timestamp_s
            for v in views:
                if v.t0 - CARD_BEFORE_S <= t <= v.t1 + CARD_AFTER_S:
                    _card(img, v.j, scale)
                    if v.t0 <= t <= v.t1 + CARD_AFTER_S:
                        _gauge(img, v, t, scale)
                        _chart(img, v, t, scale)
                    if v.t0 <= t <= v.t1:
                        _text(
                            img,
                            "IN THE AIR",
                            (round(16 * scale), h - round(100 * scale)),
                            0.8 * scale,
                            SHOULDER,
                        )
                    break
            _legend(img, scale)
            writer.write(img)
    finally:
        if writer is not None:
            writer.__exit__(None, None, None)
    try:
        if not raw.exists():
            raise RuntimeError(f"no frames could be read from {video_path}")
        if shutil.which("ffmpeg"):
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "22",
                    "-preset",
                    "veryfast",
                    "-threads",
                    "1",
                    str(out_path),
                ],
                check=True,
            )
        else:
            raw.replace(out_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out_path
