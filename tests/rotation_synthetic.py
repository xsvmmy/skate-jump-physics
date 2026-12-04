"""Synthetic in-air rotation generator: one jump window with known rotation count.

A stick body (shoulders, hips, ears, nose, ankles) rotates about the vertical body axis while
the hip follows a ballistic flight. Points are projected orthographically onto the image by
a camera at a given elevation (broadcast cameras look slightly down), so a horizontal body
vector at yaw theta appears as (W cos theta, W sin(elev) sin theta): a flat ellipse.

The yaw profile models what real jumps do: part of the called rotation happens on the ice
(pre-rotation at takeoff, a little at landing), the rate ramps up after takeoff as the arms
pull in and drops before landing as the skater opens out. Pose-model failures are simulated
with left/right label swaps: random short episodes, and a "frontal bias" that swaps labels
when the back faces the camera (pose models tend to assume a person faces them).

Example:
    jump = make_rotation_jump(rotations=3, jump_type="Lz", fps=25, seed=0)
    est = estimate_rotations(jump.poses, jump.event, jump_type="Lz")
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from jump_phys.types import JumpEvent, PoseFrame

G = 9.81
SHOULDER_HALF = 0.20
HIP_HALF = 0.15
EAR_HALF = 0.075
NOSE_FORWARD = 0.10  # nose ahead of the body axis (m)
TORSO = 0.50
HIP_FLIGHT = 1.00  # hip height at takeoff/landing (m)

# Typical flight times by called rotations (s): singles are low, quads ~0.7 s.
DEFAULT_FLIGHT_S = {1: (0.40, 0.50), 2: (0.48, 0.58), 3: (0.58, 0.68), 4: (0.65, 0.75)}

ROT_KEYPOINTS = (
    "nose",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_ankle",
    "right_ankle",
)
_LR_PAIRS = (
    ("left_ear", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
    ("left_ankle", "right_ankle"),
)


@dataclass
class RotationJump:
    poses: list[PoseFrame]
    event: JumpEvent  # true takeoff/peak/landing (possibly jittered, see timing_jitter_s)
    rotations: int  # called digit (2 for 2A)
    jump_type: str
    total_turns: float  # digit + 0.5 for Axels
    air_turns: float  # rotation actually done between takeoff and landing
    fps: float
    meta: dict = field(default_factory=dict)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _yaw_profile(
    t: np.ndarray,
    a: float,
    b: float,
    air_turns: float,
    pre_turns: float,
    post_turns: float,
    ramp_in_s: float,
    ramp_out_s: float,
    rate_floor: float,
) -> np.ndarray:
    """Cumulative yaw (turns) at times t; 0 at takeoff."""
    # In-air rate shape: starts at rate_floor, ramps to 1, drops back before landing.
    fine = np.linspace(a, b, 2001)
    shape = rate_floor + (1 - rate_floor) * (
        _smoothstep((fine - a) / ramp_in_s) * _smoothstep((b - fine) / ramp_out_s)
    )
    cum = np.concatenate([[0.0], np.cumsum((shape[1:] + shape[:-1]) / 2 * np.diff(fine))])
    cum *= air_turns / cum[-1]
    yaw = np.interp(t, fine, cum)
    # Pre-rotation over the last 0.25 s on the ice, rate rising toward takeoff.
    pre_s = 0.25
    u = np.clip((t - (a - pre_s)) / pre_s, 0, 1)
    yaw = np.where(t < a, -pre_turns * (1 - u**2), yaw)
    # Post-landing rotation over 0.2 s, rate falling.
    post_s = 0.2
    v = np.clip((t - b) / post_s, 0, 1)
    yaw = np.where(t > b, air_turns + post_turns * (1 - (1 - v) ** 2), yaw)
    return yaw


def make_rotation_jump(
    rotations: int = 3,
    jump_type: str = "Lz",
    fps: float = 25.0,
    flight_time_s: float | None = None,
    on_ice_turns: float | tuple[float, float] = (0.15, 0.45),
    under_rotation: float = 0.0,
    noise_std: float = 0.003,
    camera_elevation_deg: float | tuple[float, float] = (5.0, 25.0),
    skater_scale: float = 0.25,
    aspect_ratio: float = 16 / 9,
    swap_rate: float = 0.0,
    frontal_bias: float = 0.0,
    missing_rate: float = 0.0,
    visibility_in_air: float = 0.7,
    ramp_in_s: float = 0.12,
    ramp_out_s: float = 0.10,
    rate_floor: float = 0.4,
    timing_jitter_s: float = 0.0,
    pad_s: float = 0.5,
    seed: int | None = 0,
) -> RotationJump:
    """One jump window [takeoff - pad_s, landing + pad_s] with a rotating stick body.

    Args:
        rotations: called rotations (1-4). Axels (jump_type "A") get an extra half turn.
        jump_type: ISU code (A, Lz, F, Lo, S, T); only "A" changes the geometry.
        fps: frame rate.
        flight_time_s: flight time; default drawn from DEFAULT_FLIGHT_S[rotations].
        on_ice_turns: rotation done on the ice (takeoff + landing), or a (min, max) range.
            Split 70/30 between takeoff and landing.
        under_rotation: turns missing from the called rotation (0.25-0.5 for "<").
        noise_std: Gaussian keypoint noise in normalized image units.
        camera_elevation_deg: camera elevation (or range); 0 = eye level.
        skater_scale: frame heights per metre (0.25: 1.7 m skater fills ~40% of the frame).
        aspect_ratio: frame width / height.
        swap_rate: random left/right label-swap episodes per second (0.04-0.2 s each),
            applied to every left/right pair at once.
        frontal_bias: per-frame probability of swapping labels while the back faces the
            camera (pose models assume a frontal view).
        missing_rate: per-keypoint probability of a dropped detection (visibility 0.05).
        visibility_in_air: reported visibility while airborne (motion blur lowers it).
        ramp_in_s, ramp_out_s, rate_floor: in-air rotation-rate profile (see _yaw_profile).
        timing_jitter_s: std of Gaussian error added to the returned event's takeoff and
            landing (simulates detector timing error); the geometry uses the true times.
        pad_s: context before takeoff and after landing.
        seed: RNG seed.
    """
    rng = np.random.default_rng(seed)
    if flight_time_s is None:
        lo, hi = DEFAULT_FLIGHT_S[int(np.clip(rotations, 1, 4))]
        flight_time_s = float(rng.uniform(lo, hi))
    T = float(flight_time_s)
    total = rotations + (0.5 if jump_type == "A" else 0.0)
    on_ice = (
        float(rng.uniform(*on_ice_turns))
        if isinstance(on_ice_turns, (tuple, list))
        else float(on_ice_turns)
    )
    air = max(total - under_rotation - on_ice, 0.1)
    pre, post = 0.7 * on_ice, 0.3 * on_ice
    elev = np.deg2rad(
        float(rng.uniform(*camera_elevation_deg))
        if isinstance(camera_elevation_deg, (tuple, list))
        else float(camera_elevation_deg)
    )
    yaw0 = rng.uniform(0, 2 * np.pi)
    direction = 1.0  # counter-clockwise seen from above (most skaters)

    # Window on a frame grid that does not align with takeoff.
    t0 = float(rng.uniform(5.0, 5.0 + 1.0 / fps))
    n = int(np.floor((T + 2 * pad_s) * fps)) + 1
    frame0 = round(t0 * fps)
    t = (frame0 + np.arange(n)) / fps
    a = t[0] + pad_s + float(rng.uniform(0, 1.0 / fps))
    b = a + T

    turns = _yaw_profile(t, a, b, air, pre, post, ramp_in_s, ramp_out_s, rate_floor)
    theta = yaw0 + direction * 2 * np.pi * turns
    airborne = (t >= a) & (t <= b)

    # Vertical: ballistic hip in flight, flat on the ice.
    hip = np.full(n, 0.9)
    tau = t[airborne] - a
    hip[airborne] = HIP_FLIGHT + G * T / 2 * tau - 0.5 * G * tau**2
    sh = hip + TORSO

    # World: X right, Y up, Z toward the camera. r = body's left->right unit vector.
    rX, rZ = np.cos(theta), np.sin(theta)
    fX, fZ = np.sin(theta), -np.cos(theta)  # forward (facing camera when fZ > 0)
    xc = 0.0  # camera follows the skater horizontally
    ce, se = np.cos(elev), np.sin(elev)

    def proj(X, Y, Z):
        x = 0.5 + skater_scale * X / aspect_ratio
        y = 0.75 - skater_scale * (Y * ce - Z * se)
        return x, y

    world = {
        "left_shoulder": (xc - SHOULDER_HALF * rX, sh, -SHOULDER_HALF * rZ),
        "right_shoulder": (xc + SHOULDER_HALF * rX, sh, SHOULDER_HALF * rZ),
        "left_hip": (xc - HIP_HALF * rX, hip, -HIP_HALF * rZ),
        "right_hip": (xc + HIP_HALF * rX, hip, HIP_HALF * rZ),
        "left_ear": (xc - EAR_HALF * rX, sh + 0.2, -EAR_HALF * rZ),
        "right_ear": (xc + EAR_HALF * rX, sh + 0.2, EAR_HALF * rZ),
        "nose": (xc + NOSE_FORWARD * fX, sh + 0.17, NOSE_FORWARD * fZ),
        "left_ankle": (xc - 0.05 * rX, hip - 0.92, -0.05 * rZ),
        "right_ankle": (xc + 0.05 * rX, hip - 0.95, 0.05 * rZ),
    }
    img = {}
    for name in ROT_KEYPOINTS:
        X, Y, Z = (np.broadcast_to(np.asarray(v, float), (n,)) for v in world[name])
        x, y = proj(X, Y, Z)
        img[name] = [
            x + rng.normal(0, noise_std, n),
            y + rng.normal(0, noise_std, n),
        ]

    # Label swaps.
    swap = np.zeros(n, bool)
    if swap_rate > 0:
        dur = t[-1] - t[0]
        for s0 in rng.uniform(t[0], t[-1], rng.poisson(swap_rate * dur)):
            swap |= (t >= s0) & (t < s0 + rng.uniform(0.04, 0.2))
    if frontal_bias > 0:
        back = fZ < 0
        swap |= back & (rng.random(n) < frontal_bias)
    for left, right in _LR_PAIRS:
        lx, ly = img[left]
        rx, ry = img[right]
        img[left] = [np.where(swap, rx, lx), np.where(swap, ry, ly)]
        img[right] = [np.where(swap, lx, rx), np.where(swap, ly, ry)]

    poses = []
    for i in range(n):
        kps = {}
        for name in ROT_KEYPOINTS:
            vis = visibility_in_air if airborne[i] else 0.95
            if missing_rate > 0 and rng.random() < missing_rate:
                vis = 0.05
            kps[name] = (float(img[name][0][i]), float(img[name][1][i]), float(vis))
        poses.append(PoseFrame(index=frame0 + i, timestamp_s=float(t[i]), keypoints=kps))

    ja, jb = a, b
    if timing_jitter_s > 0:
        ja += float(rng.normal(0, timing_jitter_s))
        jb += float(rng.normal(0, timing_jitter_s))
    event = JumpEvent(
        takeoff_s=float(ja),
        peak_s=float((ja + jb) / 2),
        landing_s=float(jb),
        height_px=None,
        confidence=1.0,
        height_torso=float(G * T**2 / 8 / TORSO),
    )
    return RotationJump(
        poses=poses,
        event=event,
        rotations=int(rotations),
        jump_type=jump_type,
        total_turns=float(total),
        air_turns=float(air),
        fps=float(fps),
        meta={
            "flight_s": T,
            "true_takeoff_s": float(a),
            "true_landing_s": float(b),
            "on_ice_turns": on_ice,
            "camera_elevation_deg": float(np.rad2deg(elev)),
            "mean_rate_rev_s": air / T,
            "swapped_frames": int(swap.sum()),
        },
    )


__all__ = ["DEFAULT_FLIGHT_S", "ROT_KEYPOINTS", "RotationJump", "make_rotation_jump"]
