"""Jump-type features from 2D pose, and the pure probability -> label step.

Goal: from the pose of one jump clip alone (no program order or score sheet) tell the ISU
jump type: Axel (A), Lutz (Lz), Flip (F), Loop (Lo), Salchow (S), Toe loop (T).

Method
------
1. Window: about ``pre_s`` = 2 s before the (detector) takeoff to ``post_s`` = 1 s after
   landing. Keypoints below ``min_visibility`` are dropped; short gaps (<= ``max_gap_s``)
   are linearly interpolated, longer gaps stay NaN and simply do not enter the phase
   statistics.
2. Normalization: coordinates relative to the hip midpoint, divided by the median torso
   length (shoulder-mid to hip-mid) on the ice before takeoff, so camera zoom drops out.
   x is multiplied by the aspect ratio so x and y share a unit.
3. Yaw: a horizontal body line (shoulders, hips) of yaw theta projects to
   (W cos theta, W e sin theta), e = sin(camera elevation). e is estimated in the flight
   (where the skater spins through all angles) as std(dy) / std(dx); then
   atan2(dy / e, dx) is the yaw modulo 180 deg (left/right swaps of the pose model only flip
   the line, which is invisible modulo 180). Frame-to-frame increments wrapped to +-90 deg
   give a signed yaw rate. Used ON THE ICE only (entry turns are slow); in the air a
   triple turns ~65 deg per frame at 25 fps and this tracking aliases.
4. Mirror canonicalization (optional, OFF by default since jump_type_v2): rotation_direction
   gives the rotation direction from the phase of the shoulder line against the nose in the
   flight. With ``canonicalize=True`` clockwise skaters are mirrored (x -> -x and left/right
   labels swapped), so every jump is described as if done by a counter-clockwise skater. A
   mirrored CW skater is a CCW skater on the opposite foot with the same edges, so the type
   label is preserved (Lutz stays back-outside, Flip stays back-inside). The direction
   score and the "mirrored" flag are features either way.
5. Per-frame signals (yaw rate, facing, hip image velocity, lean, ankle/foot geometry, knee
   angles, arm spread, ...) are summarized per phase: entry_far [-2, -1] s, entry_near
   [-1, -0.4] s, prep [-0.4, 0] s before takeoff, flight, land [0, 0.6] s after landing.
6. Clip-level cues: flight time, hip rise, the rotation counter's air turns / rate / total
   estimate (an Axel has an extra half turn), and the gaps to the previous detected landing
   and the next detected takeoff in the same clip (a landing just before this takeoff means
   "second jump of a combination", which is almost always a toe loop).

``label_probabilities`` turns a model's class probabilities into calibrated, gated labels
(temperature, then like ``rotation_label``: the top type when its probability is >=
``uncertain_min_prob``, else "X/Y?" with the two most likely types). Applying a fitted model
(``classify``, ``JumpTypeModel``, estimator wrappers, save/load) lives in
``jump_phys.models.jump_type_model``.

Pure numpy over PoseFrame lists; no video or model-runtime code here.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from jump_phys.detection.rotation import RotationParams, estimate_rotations
from jump_phys.types import JumpEvent, PoseFrame

JUMP_TYPES: tuple[str, ...] = ("A", "Lz", "F", "Lo", "S", "T")
# Technique groups (docs/research/jump_type_classification.md): forward take-off, toe-assisted,
# edge jumps from the back. Used by the hierarchical model and the coarse uncertain answer.
TYPE_GROUPS: dict[str, tuple[str, ...]] = {
    "axel": ("A",),
    "toe": ("Lz", "F", "T"),
    "edge": ("Lo", "S"),
}

_JOINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_shoulder",
    "right_shoulder",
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
    "left_wrist",
    "right_wrist",
)
_J = {n: i for i, n in enumerate(_JOINTS)}


def _swap_name(n: str) -> str:
    if n.startswith("left_"):
        return "right_" + n[5:]
    if n.startswith("right_"):
        return "left_" + n[6:]
    return n


_MIRROR_PERM = np.array([_J[_swap_name(n)] for n in _JOINTS])


@dataclass(frozen=True)
class JumpTypeParams:
    # Entry context: the preparation of every jump type (three-turn, Lutz glide, toe reach)
    # happens in the last ~1.5 s before takeoff.
    pre_s: float = 2.0
    # After landing: enough to see the landing edge settle; combos' next takeoff is < 1 s.
    post_s: float = 1.0
    # Same as RotationParams.min_visibility: blurred limbs keep usable positions.
    min_visibility: float = 0.3
    # Broadcast frames are 16:9; x and y are normalized separately.
    aspect_ratio: float = 16 / 9
    # Interpolate gaps up to 0.2 s (5 frames at 25 fps); longer gaps are left missing.
    max_gap_s: float = 0.2
    # Phase edges (s, relative to takeoff) of the entry; chosen from the jump technique:
    # far entry (glide/curve), near entry (turn/reach), takeoff preparation (pick/swing).
    entry_far_s: tuple[float, float] = (-2.0, -1.0)
    entry_near_s: tuple[float, float] = (-1.0, -0.4)
    prep_s: tuple[float, float] = (-0.4, 0.0)
    # Landing phase after the detected landing: landing edge and check-out.
    land_s: tuple[float, float] = (0.0, 0.6)
    # Very end of the takeoff / start of the landing, for "which foot is on the ice".
    edge_s: float = 0.2
    # A phase statistic needs at least this fraction of valid samples, else NaN.
    min_phase_frac: float = 0.3
    # Floor for the elevation factor e: below ~0.15 the yaw angle is pure noise.
    min_elevation: float = 0.15
    # Gaps to the previous landing / next takeoff longer than this mean "none"; 2 s covers
    # every combination (sequence) gap in the tuning data with margin.
    combo_cap_s: float = 2.0
    # Mirror clockwise skaters into the counter-clockwise frame (step 4). Off by default
    # (user policy for jump_type_v2): the few "clockwise" calls in the ~99% counter-clockwise
    # tuning data were misreads, so mirroring them only corrupted their features.
    canonicalize: bool = False
    # Gate for classify: commit to the top type only when its calibrated probability is at
    # least this (pre-registered, mirrors RotationParams.label_min_confidence; not tuned).
    uncertain_min_prob: float = 0.5


# --------------------------------------------------------------------------------- signals


def _fill_short_gaps(t: np.ndarray, x: np.ndarray, max_gap_s: float) -> np.ndarray:
    """Linear interpolation over NaN runs whose bracketing samples are <= max_gap_s apart."""
    x = x.copy()
    ok = np.isfinite(x)
    if ok.sum() < 2 or ok.all():
        return x
    idx = np.flatnonzero(ok)
    for a, b in itertools.pairwise(idx):
        if b - a > 1 and t[b] - t[a] <= max_gap_s + 1e-9:
            x[a + 1 : b] = np.interp(t[a + 1 : b], [t[a], t[b]], [x[a], x[b]])
    return x


@dataclass
class _Track:
    t: np.ndarray  # seconds relative to takeoff
    xy: np.ndarray  # (n, J, 2), x aspect-corrected, NaN where missing
    vis: np.ndarray  # (n, J) raw visibility (0 where absent)

    def p(self, name: str) -> np.ndarray:
        return self.xy[:, _J[name]]


def _track(
    poses: Sequence[PoseFrame], t0: float, t_lo: float, t_hi: float, prm: JumpTypeParams
) -> _Track:
    win = [p for p in poses if t_lo - 1e-6 <= p.timestamp_s - t0 <= t_hi + 1e-6]
    n = len(win)
    xy = np.full((n, len(_JOINTS), 2), np.nan)
    vis = np.zeros((n, len(_JOINTS)))
    t = np.array([p.timestamp_s - t0 for p in win], dtype=float)
    for i, p in enumerate(win):
        for j, name in enumerate(_JOINTS):
            k = p.keypoints.get(name)
            if k is None:
                continue
            vis[i, j] = k[2]
            if k[2] >= prm.min_visibility:
                xy[i, j] = (k[0] * prm.aspect_ratio, k[1])
    for j in range(len(_JOINTS)):
        for c in range(2):
            xy[:, j, c] = _fill_short_gaps(t, xy[:, j, c], prm.max_gap_s)
    return _Track(t, xy, vis)


def _mid(tr: _Track, a: str, b: str) -> np.ndarray:
    return (tr.p(a) + tr.p(b)) / 2


def _line_yaw(v: np.ndarray, e: float) -> np.ndarray:
    """Yaw modulo pi of a projected horizontal line (dx, dy)."""
    return np.arctan2(v[:, 1] / e, v[:, 0])


def _wrap_half(d: np.ndarray) -> np.ndarray:
    """Wrap angle differences to (-pi/2, pi/2] (the line is undirected)."""
    return (d + np.pi / 2) % np.pi - np.pi / 2


def _elevation(v: np.ndarray, m: np.ndarray, prm: JumpTypeParams) -> float:
    """e = std(dy) / std(dx) of a body line over the flight samples m (see module doc)."""
    vv = v[m]
    vv = vv[np.all(np.isfinite(vv), axis=1)]
    if len(vv) < 4:
        return 0.5
    sx, sy = np.std(vv[:, 0]), np.std(vv[:, 1])
    if sx <= 0:
        return 1.0
    return float(np.clip(sy / sx, prm.min_elevation, 1.0))


def _yaws(tr: _Track, flight: np.ndarray, prm: JumpTypeParams) -> list[np.ndarray]:
    """Yaw modulo pi of the shoulder and hip lines per frame (elevation from the flight)."""
    out = []
    for a, b in (("left_shoulder", "right_shoulder"), ("left_hip", "right_hip")):
        v = tr.p(b) - tr.p(a)
        out.append(_line_yaw(v, _elevation(v, flight, prm)))
    return out


def _yaw_rate(tr: _Track, flight: np.ndarray, prm: JumpTypeParams) -> np.ndarray:
    """Signed yaw rate (turns/s) per frame, averaged over shoulders and hips."""
    rates = []
    dt = np.diff(tr.t)
    dt = np.where(dt > 0, dt, np.nan)
    for yaw in _yaws(tr, flight, prm):
        d = _wrap_half(np.diff(yaw)) / (2 * np.pi) / dt
        rates.append(np.concatenate([d, [np.nan]]))
    r = np.vstack(rates)
    # All-NaN columns (both lines missing) are expected -> NaN; np.errstate does not cover
    # nanmean's "Mean of empty slice" RuntimeWarning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        out = np.nanmean(np.where(np.isfinite(r), r, np.nan), axis=0)
    return out


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at b (degrees) of the polyline a-b-c, per frame."""
    u, w = a - b, c - b
    nu, nw = np.linalg.norm(u, axis=1), np.linalg.norm(w, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(u * w, axis=1) / (nu * nw)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _circular_balance(
    t: np.ndarray, z: np.ndarray, w: np.ndarray, omega: float
) -> tuple[float, float]:
    """Weighted complex least squares z ~ c + a e^{+i omega t} + b e^{-i omega t}.
    Returns (|a|^2 - |b|^2, |a|^2 + |b|^2): the sign of the first is the direction in
    which the point z travels around its ellipse."""
    ok = np.isfinite(z) & (w > 0)
    if ok.sum() < 5:
        return 0.0, 0.0
    tt, zz, sw = t[ok], z[ok], np.sqrt(w[ok])
    X = np.stack([np.ones_like(tt), np.exp(1j * omega * tt), np.exp(-1j * omega * tt)], 1)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], zz * sw, rcond=None)
    a, b = abs(beta[1]) ** 2, abs(beta[2]) ** 2
    return float(a - b), float(a + b)


def rotation_direction(
    poses: Sequence[PoseFrame],
    takeoff_s: float,
    landing_s: float,
    rate_rev_s: float,
    params: JumpTypeParams | None = None,
) -> float:
    """Rotation direction score in [-1, 1]: > 0 counter-clockwise (the common direction),
    < 0 clockwise; the magnitude is how cleanly the data fit one direction.

    The pose model labels shoulders/hips anatomically, so the right-minus-left vector
    (x = W cos theta) and the nose offset from the shoulder midpoint (x = N sin theta, the
    forward direction) are a quarter turn apart with a sign fixed by anatomy. The point
    (dx / std, nose_x / std) therefore runs around a circle in the rotation direction. It
    is fitted with e^{+i omega t} and e^{-i omega t} at the rotation counter's rate; the
    score is the energy-weighted balance over the shoulder and hip lines. Occasional
    left/right label swaps only lower the magnitude.

    Sign convention: on the 589 detector-matched tuning jumps (men's short programs) 99% of
    scores had the same sign (median |score| 0.93, 99.2% agreement within a program), the
    overwhelming majority direction among skaters, i.e. counter-clockwise; that sign is +.
    Frame-to-frame angle tracking and the elevation ellipse were tried first and failed
    (a triple turns ~65 deg per frame at 25 fps; broadcast elevation is too low)."""
    prm = params or JumpTypeParams()
    T = landing_s - takeoff_s
    if not (np.isfinite(rate_rev_s) and rate_rev_s > 0 and T > 0):
        return 0.0
    tr = _track(poses, takeoff_s, 0.0, T, prm)
    if len(tr.t) < 5:
        return 0.0
    om = 2 * np.pi * rate_rev_s
    S = _mid(tr, "left_shoulder", "right_shoulder")
    nx = (tr.p("nose") - S)[:, 0]
    sn = np.nanstd(nx)
    if not sn > 0:
        return 0.0
    num = den = 0.0
    for a, b in (("left_shoulder", "right_shoulder"), ("left_hip", "right_hip")):
        dx = (tr.p(b) - tr.p(a))[:, 0]
        sd = np.nanstd(dx)
        if not sd > 0:
            continue
        d, e = _circular_balance(tr.t, dx / sd + 1j * nx / sn, np.ones(len(tr.t)), om)
        num, den = num + d, den + e
    return float(-num / den) if den > 0 else 0.0


# -------------------------------------------------------------------------------- features


def _phase_stat(
    t: np.ndarray, x: np.ndarray, lo: float, hi: float, stat: str, min_frac: float
) -> float:
    m = (t >= lo - 1e-9) & (t <= hi + 1e-9)
    if not m.any():
        return float("nan")
    v = x[m]
    ok = np.isfinite(v)
    if ok.sum() < max(2, min_frac * m.sum()):
        return float("nan")
    v = v[ok]
    if stat == "mean":
        return float(np.mean(v))
    if stat == "min":
        return float(np.min(v))
    if stat == "max":
        return float(np.max(v))
    if stat == "std":
        return float(np.std(v))
    raise ValueError(stat)


def _phase_sum(t: np.ndarray, r: np.ndarray, lo: float, hi: float) -> float:
    """Integral of a rate over [lo, hi] (missing samples count as 0; NaN if none valid)."""
    m = (t >= lo - 1e-9) & (t < hi - 1e-9)
    if not m.any():
        return float("nan")
    dt = np.concatenate([np.diff(t), [np.nan]])[m]
    v = r[m]
    ok = np.isfinite(v) & np.isfinite(dt)
    if ok.sum() < 2:
        return float("nan")
    return float(np.sum(v[ok] * dt[ok]))


def combo_gaps(
    events: Sequence[JumpEvent], event: JumpEvent, cap_s: float = 2.0
) -> tuple[float, float]:
    """(takeoff - previous landing, next takeoff - landing) in seconds among the detected
    events of the same clip, capped at cap_s ("none" = cap_s). Clip-only combination cue."""
    prev = [
        event.takeoff_s - e.landing_s
        for e in events
        if e is not event and e.landing_s <= event.takeoff_s + 1e-6
    ]
    nxt = [
        e.takeoff_s - event.landing_s
        for e in events
        if e is not event and e.takeoff_s >= event.landing_s - 1e-6
    ]
    p = min(prev) if prev else cap_s
    n = min(nxt) if nxt else cap_s
    return float(min(max(p, 0.0), cap_s)), float(min(max(n, 0.0), cap_s))


def jump_type_features(
    poses: Sequence[PoseFrame],
    takeoff_s: float,
    landing_s: float,
    prev_landing_gap_s: float | None = None,
    next_takeoff_gap_s: float | None = None,
    params: JumpTypeParams | None = None,
    rotation_params: RotationParams | None = None,
) -> dict[str, float]:
    """Feature vector (name -> value, NaN = not observed) of one jump.

    poses must cover [takeoff - pre_s, landing + post_s]; extra frames are ignored.
    prev_landing_gap_s / next_takeoff_gap_s: see combo_gaps (None = no other jump seen).
    Always returns the same keys (feature_names()).
    """
    prm = params or JumpTypeParams()
    T = float(landing_s - takeoff_s)
    f: dict[str, float] = {k: float("nan") for k in feature_names(prm)}
    cap = prm.combo_cap_s
    f["prev_landing_gap"] = cap if prev_landing_gap_s is None else min(prev_landing_gap_s, cap)
    f["next_takeoff_gap"] = cap if next_takeoff_gap_s is None else min(next_takeoff_gap_s, cap)
    f["flight_s"] = T
    tr = _track(poses, takeoff_s, -prm.pre_s, T + prm.post_s, prm)
    if len(tr.t) < 5 or not np.isfinite(T) or T <= 0:
        return f
    t = tr.t
    flight = (t >= 0) & (t <= T)
    ground = (t >= -prm.pre_s) & (t < 0)

    # --- rotation counter (type-agnostic): air turns, rate and the total-turn estimate.
    rp = rotation_params or RotationParams()
    est = estimate_rotations(
        poses,
        JumpEvent(takeoff_s, (takeoff_s + landing_s) / 2, landing_s, None, 1.0),
        None,
        rp,
    )
    rate_ok = est.rotations_if_not_axel is not None and np.isfinite(est.rotations_est)
    if rate_ok:
        f["rot_air_turns"] = est.air_turns
        f["rot_rate"] = est.rate_rev_s
        f["rot_total"] = est.rotations_est
        frac = est.rotations_est - np.floor(est.rotations_est)
        f["rot_frac_cos"] = float(np.cos(2 * np.pi * frac))
        f["rot_frac_sin"] = float(np.sin(2 * np.pi * frac))
        f["rot_conf"] = est.confidence

    # --- rotation direction and mirror canonicalization
    dscore = (
        rotation_direction(poses, takeoff_s, landing_s, est.rate_rev_s, prm) if rate_ok else 0.0
    )
    f["dir_score_abs"] = abs(dscore)
    f["mirrored"] = float(dscore < 0)  # clockwise
    sgn = -1.0 if (dscore < 0 and prm.canonicalize) else 1.0
    if sgn < 0:
        tr.xy = tr.xy[:, _MIRROR_PERM].copy()
        tr.xy[..., 0] *= -1
        tr.vis = tr.vis[:, _MIRROR_PERM]
    # On-ice yaw rate (slow there, so frame-to-frame tracking is fine), canonical sign.
    rate = _yaw_rate(tr, flight, prm)

    # --- normalization
    H = _mid(tr, "left_hip", "right_hip")
    S = _mid(tr, "left_shoulder", "right_shoulder")
    torso = np.linalg.norm(S - H, axis=1)
    Lg = torso[ground & np.isfinite(torso)]
    La = torso[np.isfinite(torso)]
    L = float(np.median(Lg)) if Lg.size >= 3 else (float(np.median(La)) if La.size else 0)
    if not L > 0:
        return f

    def rel(name: str) -> np.ndarray:
        return (tr.p(name) - H) / L

    la, ra = rel("left_ankle"), rel("right_ankle")
    lk, rk = rel("left_knee"), rel("right_knee")
    lh, rh = rel("left_hip"), rel("right_hip")
    lfi, rfi = rel("left_foot_index"), rel("right_foot_index")
    lhe, rhe = rel("left_heel"), rel("right_heel")
    lw, rw = rel("left_wrist"), rel("right_wrist")
    Sr = (S - H) / L
    nose = rel("nose")
    sh_v = (tr.p("right_shoulder") - tr.p("left_shoulder")) / L
    hip_v = (tr.p("right_hip") - tr.p("left_hip")) / L

    hx = H[:, 0] / L
    hy = H[:, 1] / L
    good = np.isfinite(hx) & np.isfinite(t)
    vx = np.full(len(t), np.nan)
    vy = np.full(len(t), np.nan)
    if good.sum() >= 3:
        vx[good] = np.gradient(hx[good], t[good])
        vy[good] = np.gradient(hy[good], t[good])

    lower = np.fmax(la[:, 1], ra[:, 1])  # lowest ankle (y down), relative to hip
    ys, yh = _yaws(tr, flight, prm)  # after mirroring: canonical sign
    face_dir = np.sign(nose[:, 0] - Sr[:, 0])  # +1: nose points to +x in the image
    sig: dict[str, np.ndarray] = {
        "yaw_rate": rate,
        "facing_x": nose[:, 0] - Sr[:, 0],  # nose ahead of shoulders, canonical x
        "face_vis": np.mean(tr.vis[:, [_J["nose"], _J["left_eye"], _J["right_eye"]]], axis=1),
        "hip_vx": vx,
        "hip_vy": vy,
        "lean_x": Sr[:, 0],
        "lean_y": Sr[:, 1],
        "shoulder_w": np.linalg.norm(sh_v, axis=1),
        "shoulder_dx": sh_v[:, 0],
        "hip_dx": hip_v[:, 0],
        "hip_height": lower,  # hip-to-lowest-ankle drop: knee bend / extension
        "ankle_dy": la[:, 1] - ra[:, 1],  # > 0: left ankle lower (on the ice)
        "ankle_dx": la[:, 0] - ra[:, 0],
        "ankle_sep": np.linalg.norm(la - ra, axis=1),
        "crossed": np.sign(la[:, 0] - ra[:, 0]) * np.sign(lh[:, 0] - rh[:, 0]),
        "l_ankle_x": la[:, 0],
        "r_ankle_x": ra[:, 0],
        "l_foot_dir": lfi[:, 0] - lhe[:, 0],
        "r_foot_dir": rfi[:, 0] - rhe[:, 0],
        "l_knee": _angle(lh, lk, la),
        "r_knee": _angle(rh, rk, ra),
        "wrist_sep": np.linalg.norm(lw - rw, axis=1),
        "wrist_y": (lw[:, 1] + rw[:, 1]) / 2 - Sr[:, 1],
        # Toe height (y down: larger = lower, nearer the ice) relative to the hip.
        "l_toe_y": lfi[:, 1],
        "r_toe_y": rfi[:, 1],
        # Ankle ahead (+) of / behind (-) the hip along the facing direction: toe-pick reach
        # (free foot behind) vs Axel/Salchow swing (free leg in front).
        "l_ankle_fwd": la[:, 0] * face_dir,
        "r_ankle_fwd": ra[:, 0] * face_dir,
        # Highest knee relative to the hip (y down: more negative = knee drive).
        "knee_high": np.fmin(lk[:, 1], rk[:, 1]),
        # Shoulder-minus-hip yaw (canonical sign): counter-rotation on the Lutz entry.
        "twist": _wrap_half(ys - yh) / (2 * np.pi),
    }
    phases = _phases(prm, T)
    for pname, (lo, hi) in phases.items():
        for sname in _PHASE_SIGNALS[pname]:
            for stat in _STATS[sname]:
                f[f"{pname}.{sname}.{stat}"] = _phase_stat(
                    t, sig[sname], lo, hi, stat, prm.min_phase_frac
                )
    # Cumulative on-ice yaw (turns) per phase: three-turns, Lutz counter-curve, pre-rotation.
    for pname in ("entry_far", "entry_near", "prep", "land"):
        lo, hi = phases[pname]
        f[f"{pname}.yaw_turns"] = _phase_sum(t, rate, lo, hi)
    # Takeoff vs landing foot (label-based; Lo/T take off from the landing foot).
    e = prm.edge_s
    a = _phase_stat(t, sig["ankle_dy"], -e, 0.0, "mean", prm.min_phase_frac)
    b = _phase_stat(t, sig["ankle_dy"], T, T + e, "mean", prm.min_phase_frac)
    f["takeoff_ankle_dy"] = a
    f["landing_ankle_dy"] = b
    f["same_foot"] = float(np.sign(a) * np.sign(b)) if np.isfinite(a * b) else np.nan
    # Hip rise in the flight (torso lengths): higher for A/Lz than for T as second jump.
    hy0 = _phase_stat(t, hy, -e, 0.0, "mean", prm.min_phase_frac)
    hmin = _phase_stat(t, hy, 0.0, T, "min", prm.min_phase_frac)
    f["hip_rise"] = hy0 - hmin
    f["valid_frac"] = float(np.mean(np.isfinite(H[:, 0])))

    return f


def _phases(prm: JumpTypeParams, T: float) -> dict[str, tuple[float, float]]:
    return {
        "entry_far": prm.entry_far_s,
        "entry_near": prm.entry_near_s,
        "prep": prm.prep_s,
        "flight": (0.0, T),
        "land": (T + prm.land_s[0], T + prm.land_s[1]),
    }


_GROUND = (
    "facing_x",
    "face_vis",
    "hip_vx",
    "lean_x",
    "lean_y",
    "shoulder_w",
    "shoulder_dx",
    "hip_dx",
    "hip_height",
    "ankle_dy",
    "ankle_dx",
    "ankle_sep",
    "crossed",
    "l_ankle_x",
    "r_ankle_x",
    "l_foot_dir",
    "r_foot_dir",
    "l_knee",
    "r_knee",
    "wrist_sep",
    "wrist_y",
    "l_toe_y",
    "r_toe_y",
    "l_ankle_fwd",
    "r_ankle_fwd",
    "knee_high",
    "twist",
)
_PHASE_SIGNALS: dict[str, tuple[str, ...]] = {
    "entry_far": _GROUND,
    "entry_near": _GROUND,
    "prep": _GROUND + ("hip_vy",),
    "flight": ("ankle_sep", "crossed", "wrist_sep", "face_vis", "l_knee", "r_knee"),
    "land": ("facing_x", "hip_vx", "ankle_dy", "ankle_sep", "lean_x", "wrist_sep"),
}
# mean everywhere; min/max for the leg-geometry signals (reach, pick, swing peaks).
_STATS: dict[str, tuple[str, ...]] = {s: ("mean",) for s in _GROUND + ("hip_vy",)} | {
    "ankle_dy": ("mean", "min", "max"),
    "ankle_sep": ("mean", "max"),
    "ankle_dx": ("mean", "min", "max"),
    "l_knee": ("mean", "min", "max"),
    "r_knee": ("mean", "min", "max"),
    "hip_vx": ("mean", "std"),
    "facing_x": ("mean", "std"),
    # std: a turn (three-turn / mohawk) flips face visibility and the shoulder line.
    "face_vis": ("mean", "std"),
    "shoulder_dx": ("mean", "std"),
    "l_toe_y": ("mean", "max"),
    "r_toe_y": ("mean", "max"),
    "l_ankle_fwd": ("mean", "min", "max"),
    "r_ankle_fwd": ("mean", "min", "max"),
    "knee_high": ("min",),
    "twist": ("mean", "std"),
}

_SCALARS = (
    "prev_landing_gap",
    "next_takeoff_gap",
    "flight_s",
    "dir_score_abs",
    "mirrored",
    "entry_far.yaw_turns",
    "entry_near.yaw_turns",
    "prep.yaw_turns",
    "land.yaw_turns",
    "takeoff_ankle_dy",
    "landing_ankle_dy",
    "same_foot",
    "hip_rise",
    "valid_frac",
    "rot_air_turns",
    "rot_rate",
    "rot_total",
    "rot_frac_cos",
    "rot_frac_sin",
    "rot_conf",
)
# Features that need another detected jump in the clip (combination cues).
COMBO_FEATURES = ("prev_landing_gap", "next_takeoff_gap")


def feature_names(params: JumpTypeParams | None = None) -> list[str]:
    """Stable, ordered feature names."""
    names = list(_SCALARS)
    for pname, sigs in _PHASE_SIGNALS.items():
        for s in sigs:
            names.extend(f"{pname}.{s}.{st}" for st in _STATS[s])
    return names


def feature_matrix(rows: Sequence[dict[str, float]], names: Sequence[str]) -> np.ndarray:
    return np.array([[r.get(n, np.nan) for n in names] for r in rows], dtype=float)


# -------------------------------------------------------------------------------- classify


@dataclass(frozen=True)
class JumpTypePrediction:
    # "Lz" (committed) or "Lz/F?" (uncertain: most likely first, then the runner-up).
    label: str
    jump_type: str | None  # committed type, None when uncertain
    candidates: tuple[str, ...]  # (top,) committed or (top, second) uncertain
    top: str  # most likely type, even when uncertain
    probabilities: dict[str, float]
    # Coarser answer when uncertain: the group (TYPE_GROUPS) holding >= min_prob of the
    # probability, e.g. "toe" for "Lz/F?"; equals the group of the committed type otherwise;
    # None if no group reaches min_prob.
    group: str | None = None


def temper(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Softmax(log p / T), row-wise; T > 1 flattens, T < 1 sharpens."""
    lp = np.log(np.clip(proba, 1e-12, 1.0)) / temperature
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(axis=1, keepdims=True)


def type_group(jump_type: str) -> str:
    return next(g for g, members in TYPE_GROUPS.items() if jump_type in members)


def gate(
    proba: dict[str, float], min_prob: float = JumpTypeParams.uncertain_min_prob
) -> JumpTypePrediction:
    """Commit to the top type if its probability >= min_prob, else "top/second?"."""
    order = sorted(proba, key=lambda k: (-proba[k], JUMP_TYPES.index(k)))
    top = order[0]
    if proba[top] >= min_prob or len(order) == 1:
        return JumpTypePrediction(top, top, (top,), top, dict(proba), type_group(top))
    sec = order[1]
    gp = {g: sum(proba.get(t, 0.0) for t in m) for g, m in TYPE_GROUPS.items()}
    best = max(gp, key=gp.get)
    group = best if gp[best] >= min_prob else None
    return JumpTypePrediction(f"{top}/{sec}?", None, (top, sec), top, dict(proba), group)


def label_probabilities(
    proba: np.ndarray,
    classes: Sequence[str],
    temperature: float = 1.0,
    min_prob: float = JumpTypeParams.uncertain_min_prob,
) -> list[JumpTypePrediction]:
    """Rows of class probabilities (columns = classes, e.g. an estimator's predict_proba
    and classes_) -> tempered, gated predictions. Each prediction's probabilities are keyed
    in JUMP_TYPES order (only the classes given; a class unknown to JUMP_TYPES raises)."""
    classes = [str(c) for c in classes]
    unknown = [c for c in classes if c not in JUMP_TYPES]
    if unknown:
        raise ValueError(f"unknown jump types {unknown}; expected a subset of {JUMP_TYPES}")
    P = np.asarray(proba, dtype=float)
    if P.ndim != 2 or P.shape[1] != len(classes):
        raise ValueError(f"proba shape {P.shape} does not match {len(classes)} classes")
    P = temper(P, temperature)
    order = sorted(range(len(classes)), key=lambda k: JUMP_TYPES.index(classes[k]))
    return [gate({classes[k]: float(row[k]) for k in order}, min_prob) for row in P]


__all__ = [
    "COMBO_FEATURES",
    "JUMP_TYPES",
    "TYPE_GROUPS",
    "JumpTypeParams",
    "JumpTypePrediction",
    "combo_gaps",
    "feature_matrix",
    "feature_names",
    "gate",
    "jump_type_features",
    "label_probabilities",
    "rotation_direction",
    "temper",
    "type_group",
]
