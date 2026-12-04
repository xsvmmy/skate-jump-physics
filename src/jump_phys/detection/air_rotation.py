"""Rotation evidence for jump detection: an airborne multi-revolution jump spins fast.

Why: in broadcast footage the camera tilts to follow the skater, so the image height of hips
and ankles is a lagged, high-passed copy of the real height. Around a jump it shows a small
rise at takeoff, a fall through the landing, and a *rebound after the landing* as the camera
re-centres. That rebound looked like a flight and produced events from a landing to the next
takeoff (inverted events, worst in combinations, where the 0.7-1 s on the ice between the two
jumps is as long as a flight), while the true flights were often too flat to be detected.
Rotation is invariant to camera translation and zoom: during a double/triple/quad the body
turns at 3-6 rev/s, on the ice before a takeoff or after a landing at < ~1.5 rev/s, and in
footwork hops at ~1 rev/s.

Three uses:
1. scan_rotation_rate: rotation rate of a short sliding window (fast line-only fit from
   rotation.estimate_rotations), per frame.
2. rotation_bursts: stretches where that rate is high -> extra flight candidates, which finds
   jumps the vertical signal misses (both jumps of a combo).
3. flight_rotation_rate / spin_fraction: verify any candidate: its flight window must rotate
   fast, and it must not sit inside a spin (sustained rotation on the ice).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import grey_closing, median_filter

from jump_phys.detection.params import DetectionParams
from jump_phys.detection.rotation import RotationParams, estimate_rotations
from jump_phys.types import JumpEvent, PoseFrame


def _rot_params(params: DetectionParams, full: bool = False) -> RotationParams:
    # Line-only fit on a 0.05 rev/s grid: ~2 ms per window instead of ~250 ms with the
    # swap-repair Viterbi. Rate resolution is ample for a fast-vs-slow decision.
    # min_rate 0.5 so "no rotation" reads as ~0.5-1 rev/s instead of saturating at 1.
    # full=True (candidate verification): swap repair on, which resolves the line fit's
    # omega/2 alias (the line-only fit sometimes reads a 4 rev/s triple as ~2 rev/s).
    return RotationParams(
        aspect_ratio=params.aspect_ratio,
        swap_repair_weight=0.5 if full else 0.0,
        rate_step_rev_s=0.05,
        min_rate_rev_s=0.5,
        min_visibility=params.rotation_min_visibility,
    )


def _rate(poses: Sequence[PoseFrame], t0: float, t1: float, rp: RotationParams) -> float:
    r = estimate_rotations(poses, JumpEvent(t0, (t0 + t1) / 2, t1, None, 1.0), params=rp)
    if r.diagnostics.get("failure") is not None:
        return float("nan")
    return float(r.rate_rev_s)


def shoulder_lengths(
    poses: Sequence[PoseFrame], params: DetectionParams
) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: apparent shoulder-line length and torso length (shoulder-mid to hip-mid),
    aspect-corrected image units; NaN where a needed keypoint is below
    rotation_min_visibility."""
    n = len(poses)
    sh, tor = np.full(n, np.nan), np.full(n, np.nan)
    v, ar = params.rotation_min_visibility, params.aspect_ratio
    ls, rs = params.left_shoulder, params.right_shoulder
    lh, rh = params.left_hip, params.right_hip
    for i, p in enumerate(poses):
        k = p.keypoints
        if not all(x in k and k[x][2] >= v for x in (ls, rs)):
            continue
        sh[i] = np.hypot((k[ls][0] - k[rs][0]) * ar, k[ls][1] - k[rs][1])
        if all(x in k and k[x][2] >= v for x in (lh, rh)):
            dx = (k[ls][0] + k[rs][0] - k[lh][0] - k[rh][0]) / 2 * ar
            dy = (k[ls][1] + k[rs][1] - k[lh][1] - k[rh][1]) / 2
            tor[i] = np.hypot(dx, dy)
    return sh, tor


def hip_heights(
    poses: Sequence[PoseFrame], params: DetectionParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frame (sorted by time): t, hip-midpoint height (-y, up = positive) and torso length
    (shoulder-mid to hip-mid, aspect-corrected), NaN where hips / shoulders are below
    rotation_min_visibility."""
    ps = sorted(poses, key=lambda p: p.timestamp_s)
    t = np.array([p.timestamp_s for p in ps], float)
    up, tor = np.full(t.size, np.nan), np.full(t.size, np.nan)
    v, ar = params.rotation_min_visibility, params.aspect_ratio
    ls, rs = params.left_shoulder, params.right_shoulder
    lh, rh = params.left_hip, params.right_hip
    for i, p in enumerate(ps):
        k = p.keypoints
        if not all(x in k and k[x][2] >= v for x in (lh, rh)):
            continue
        up[i] = -(k[lh][1] + k[rh][1]) / 2
        if all(x in k and k[x][2] >= v for x in (ls, rs)):
            dx = (k[ls][0] + k[rs][0] - k[lh][0] - k[rh][0]) / 2 * ar
            dy = (k[ls][1] + k[rs][1] - k[lh][1] - k[rh][1]) / 2
            tor[i] = np.hypot(dx, dy)
    return t, up, tor


def hip_rise(
    hips: tuple[np.ndarray, np.ndarray, np.ndarray],
    takeoff: float,
    landing: float,
    params: DetectionParams,
) -> float:
    """Rise (torso lengths) of the highest hip sample in [takeoff, landing] over the median
    hip height in the hip_rise_context_s before and after; NaN if not measurable."""
    t, up, tor = hips
    ctx = params.hip_rise_context_s
    w = (t >= takeoff) & (t <= landing) & np.isfinite(up)
    side = (((t >= takeoff - ctx) & (t < takeoff)) | ((t > landing) & (t <= landing + ctx))) & (
        np.isfinite(up)
    )
    near = (t >= takeoff - ctx) & (t <= landing + ctx) & np.isfinite(tor)
    if w.sum() < 2 or side.sum() < 2 or near.sum() < 2:
        return float("nan")
    return float((np.max(up[w]) - np.median(up[side])) / np.median(tor[near]))


def _swing(shoulder: np.ndarray, torso: np.ndarray) -> float:
    """Swing of the shoulder-line length in a window, in torso lengths: (p90 - p10) / median
    torso. A turning body sweeps the line from full width (~0.8 torso) to nearly edge-on, so
    the swing is ~0.5-0.8; a body that keeps its orientation shows only keypoint jitter, on
    which the rate fit is meaningless. Normalizing by torso (not by the window's own maximum)
    keeps a skater who happens to be edge-on, with a tiny noisy shoulder line, gated."""
    v = shoulder[np.isfinite(shoulder)]
    tv = torso[np.isfinite(torso)]
    if v.size < 3 or tv.size == 0:
        return float("nan")
    # Percentiles resist single-frame glitches; with < 10 samples use the extremes.
    q = (10, 90) if v.size >= 10 else (0, 100)
    lo, hi = (float(x) for x in np.percentile(v, q))
    tm = float(np.median(tv))
    return (hi - lo) / tm if tm > 0 else float("nan")


@dataclass(frozen=True)
class RotationScan:
    t: np.ndarray  # window centres (s): every pose frame
    rate: np.ndarray  # rev/s; NaN where shoulders were not measurable; 0 where not turning
    raw_rate: np.ndarray  # rate before the swing gate (diagnostics)
    swing: np.ndarray  # shoulder-line swing per window (torso lengths)
    swing_thr: np.ndarray  # noise-aware swing threshold per window


def scan_rotation_rate(
    poses: Sequence[PoseFrame],
    params: DetectionParams,
    spans: Sequence[tuple[float, float]] | None = None,
) -> RotationScan:
    """Rotation rate of a rotation_window_s window centred on every frame.

    If spans (gap/cut-free segments, from signals.build_segments) are given, windows not
    entirely inside one span get NaN: a scene cut swaps the shoulder line for a different
    shot's and the fit would report nonsense rotation."""
    rp = _rot_params(params)
    poses = sorted(poses, key=lambda p: p.timestamp_s)
    t = np.array([p.timestamp_s for p in poses], dtype=float)
    half = params.rotation_window_s / 2
    rate = np.full(t.size, np.nan)
    swing = np.full(t.size, np.nan)
    sh_len, tor_len = shoulder_lengths(poses, params)
    # Slice by index (poses are sorted) so each fit only sees its own window.
    lo = np.searchsorted(t, t - half - 1e-6, side="left")
    hi = np.searchsorted(t, t + half + 1e-6, side="right")
    inside = np.ones(t.size, bool)
    if spans is not None:
        inside[:] = False
        for a, b in spans:
            inside |= (t - half >= a - 1e-6) & (t + half <= b + 1e-6)
    for i in range(t.size):
        if not poses[i].keypoints or not inside[i]:
            continue
        rate[i] = _rate(poses[lo[i] : hi[i]], t[i] - half, t[i] + half, rp)
        swing[i] = _swing(sh_len[lo[i] : hi[i]], tor_len[lo[i] : hi[i]])
    thr = swing_thresholds(t, sh_len, tor_len, params)
    gated = np.where(swing < thr, 0.0, rate)
    return RotationScan(t=t, rate=gated, raw_rate=rate, swing=swing, swing_thr=thr)


def swing_thresholds(
    t: np.ndarray, sh_len: np.ndarray, tor_len: np.ndarray, params: DetectionParams
) -> np.ndarray:
    """Per-frame minimum swing: max(rotation_min_swing, rotation_swing_noise_factor x local
    jitter). Jitter = robust sigma of the second difference of shoulder length / torso
    (second differences remove smooth real motion), as a rolling median over
    rotation_noise_window_s, so a zoomed-out stretch with relatively noisier keypoints gets a
    higher bar."""
    n = t.size
    out = np.full(n, params.rotation_min_swing)
    if n < 5:
        return out
    tor = np.nanmedian(tor_len) if np.isfinite(tor_len).any() else np.nan
    tor_l = np.where(np.isfinite(tor_len), tor_len, tor)
    r = sh_len / tor_l
    d2 = np.abs(r[2:] - 2 * r[1:-1] + r[:-2])
    d2 = np.concatenate([[np.nan], d2, [np.nan]])
    if not np.isfinite(d2).any():
        return out
    d2 = np.where(np.isfinite(d2), d2, np.nanmedian(d2))
    dt = float(np.median(np.diff(t)))
    w = max(3, round(params.rotation_noise_window_s / dt)) | 1
    sigma = 1.4826 * median_filter(d2, size=min(w, n | 1), mode="nearest") / np.sqrt(6.0)
    return np.maximum(out, params.rotation_swing_noise_factor * sigma)


def rotation_bursts(
    scan: RotationScan, params: DetectionParams
) -> list[tuple[float, float, float]]:
    """(start, end, peak rate) of stretches of window centres rotating >= burst rate.

    A grey closing over rotation_close_s first bridges single-window dropouts (aliasing makes
    the fit occasionally lock onto a sub-harmonic mid-flight).
    """
    t, r = scan.t, np.nan_to_num(scan.rate, nan=0.0)
    if t.size < 2:
        return []
    dt = float(np.median(np.diff(t)))
    n = max(1, round(params.rotation_close_s / dt))
    if n > 1:
        r = grey_closing(r, size=n)
    on = r >= params.rotation_burst_rate_rev_s
    out = []
    i = 0
    while i < on.size:
        if on[i]:
            j = i
            while j + 1 < on.size and on[j + 1]:
                j += 1
            out.append((float(t[i]), float(t[j]), float(r[i : j + 1].max())))
            i = j + 1
        else:
            i += 1
    return out


def flight_rotation_rate(
    poses: Sequence[PoseFrame],
    takeoff: float,
    landing: float,
    params: DetectionParams,
    min_swing: float | None = None,
) -> float:
    """Rotation rate (rev/s) fitted over a whole candidate flight; NaN if not measurable;
    0 if the shoulder line swings less than min_swing (default rotation_min_swing)."""
    sel = [p for p in poses if takeoff - 1e-6 <= p.timestamp_s <= landing + 1e-6]
    rate = _rate(sel, takeoff, landing, _rot_params(params))
    if params.rotation_verify_swap_repair and np.isfinite(rate):
        rate = max(rate, _rate(sel, takeoff, landing, _rot_params(params, full=True)))
    if np.isfinite(rate) and _swing(*shoulder_lengths(sel, params)) < (
        params.rotation_min_swing if min_swing is None else min_swing
    ):
        return 0.0  # orientation constant: the fitted "rate" is fitting jitter
    return rate


def _flight_burst_mask(scan: RotationScan, params: DetectionParams) -> np.ndarray:
    """Windows belonging to flight-length rotation bursts (+ edge allowances + 0.1 s)."""
    m = np.zeros(scan.t.size, bool)
    lead, lag = params.rotation_edge_lead_s, params.rotation_edge_lag_s
    for b0, b1, _ in rotation_bursts(scan, params):
        if b1 - b0 >= params.rotation_burst_min_s and b1 - b0 + lead + lag <= params.max_flight_s:
            m |= (scan.t >= b0 - lead - 0.1) & (scan.t <= b1 + lag + 0.1)
    return m


def spin_fraction(
    scan: RotationScan,
    takeoff: float,
    landing: float,
    params: DetectionParams,
    exclude: np.ndarray | None = None,
) -> float:
    """Fraction of the context around a candidate (spin_context_s each side, excluding the
    candidate +/- 0.1 s and the `exclude` mask) whose window rotates at >= spin_rate_rev_s.
    Spins rotate for seconds; a jump's surroundings are mostly slow. select_flights passes
    exclude = flight-length bursts, so a combination's partner jump doesn't count as spinning.
    """
    t, r = scan.t, scan.rate
    c = params.spin_context_s
    m = (t >= takeoff - c) & (t <= landing + c)
    m &= ~((t >= takeoff - 0.1) & (t <= landing + 0.1))
    if exclude is not None:
        m &= ~exclude
    m &= np.isfinite(r)
    if not m.any():
        return 0.0
    return float(np.mean(r[m] >= params.spin_rate_rev_s))


@dataclass(frozen=True)
class Candidate:
    takeoff: float
    landing: float
    confidence: float  # vertical-signal confidence (rotation-only candidates: 1.0)
    source: str  # "vertical" or "rotation"
    event: JumpEvent | None = None  # vertical event (keeps peak/height estimates)


def select_flights(
    poses: Sequence[PoseFrame],
    vertical: Sequence[JumpEvent],
    params: DetectionParams,
    scan: RotationScan | None = None,
    spans: Sequence[tuple[float, float]] | None = None,
    debug: list[dict] | None = None,
    ankle_speed: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[JumpEvent]:
    """Combine vertical candidates with rotation bursts and keep only rotating flights.

    - Every candidate (vertical event, or rotation burst widened by rotation_edge_lead_s /
      rotation_edge_lag_s to approximate takeoff/landing) is scored by the rotation rate over
      its flight window and by the spin fraction of its surroundings.
    - Rejected: rate < min_air_rotation_rev_s (hops, inverted landing-to-takeoff stretches,
      on-ice movements) or spin fraction > max_spin_fraction (spins).
    - Overlapping accepted candidates are resolved greedily by score; on overlap a vertical
      candidate's edges are preferred (they come from the ankle changepoint fit, ~30 ms).
    - A candidate whose rotation can't be measured (shoulders invisible) is kept only if it is
      vertical, with confidence x unmeasured_rotation_penalty.
    - A rotation-only candidate also needs the ankle to move vertically at
      >= min_takeoff_speed_torso_s somewhere in its window (ankle_speed = (t, |speed| in
      torso/s), NaN where ankles weren't seen; unknown -> not required): a flight always
      moves the feet, while jitter-driven rotation fits happen on a gliding body.
    - A rotation-only candidate must lift the hips by rotation_only_min_hip_rise_torso over
      the hip_rise_context_s around it (on-ice turns, twizzles and spins rotate as fast but
      keep the hips level), unless it lies within combo_gap_s of a chosen, supported jump:
      the second jump of a combination has its image-space rise cancelled by the camera
      still re-centring from the first.
    If debug is a list, one dict per candidate (times, rate, spin, decision) is appended.
    """

    def note(c: Candidate, decision: str, **kw: float) -> None:
        if debug is not None:
            debug.append(
                {"source": c.source, "takeoff": c.takeoff, "landing": c.landing}
                | kw
                | {"decision": decision}
            )

    if scan is None:
        scan = scan_rotation_rate(poses, params, spans)
    bursts = rotation_bursts(scan, params)
    span = float(scan.t[-1] - scan.t[0]) if scan.t.size > 1 else 0.0
    if span <= 0 or len(bursts) / span > params.rotation_max_burst_rate_hz:
        # Rotation evidence unreliable (e.g. white keypoint jitter on a tiny skater makes the
        # short-window fit fire everywhere): keep the vertical detections unchanged.
        if debug is not None:
            debug.append({"decision": "rotation unreliable", "bursts_per_s": len(bursts) / span})
        return sorted(vertical, key=lambda e: e.takeoff_s)
    cands: list[Candidate] = [
        Candidate(e.takeoff_s, e.landing_s, e.confidence, "vertical", e) for e in vertical
    ]
    for b0, b1, _ in bursts:
        if b1 - b0 < params.rotation_only_min_burst_s:
            continue
        to, ld = b0 - params.rotation_edge_lead_s, b1 + params.rotation_edge_lag_s
        if ld - to > params.max_flight_s:
            continue  # sustained rotation: a spin, not a flight
        if spans is not None and not any(a <= to and ld <= b for a, b in spans):
            continue  # would straddle a cut / long gap
        cands.append(Candidate(to, ld, 1.0, "rotation"))

    flight_mask = _flight_burst_mask(scan, params)
    hips = hip_heights(poses, params)
    weak: set[int] = set()  # rotation-only candidates lacking hip rise (need a combo partner)
    scored: list[tuple[float, Candidate, float]] = []
    for c in cands:
        flight = c.landing - c.takeoff
        if not (params.min_flight_s <= flight <= params.max_flight_s):
            note(c, "flight time")
            continue
        if c.source == "rotation" and ankle_speed is not None:
            ta, va = ankle_speed
            m = (ta >= c.takeoff - 0.1) & (ta <= c.landing + 0.1) & np.isfinite(va)
            if m.any() and float(np.max(va[m])) < params.min_takeoff_speed_torso_s:
                note(c, "feet still", ankle_speed=float(np.max(va[m])))
                continue
        mid = int(np.argmin(np.abs(scan.t - 0.5 * (c.takeoff + c.landing))))
        rate = flight_rotation_rate(
            poses,
            c.takeoff,
            c.landing,
            params,
            # Noise-raised scan threshold if any, else the (lower) verification gate.
            min_swing=float(scan.swing_thr[mid])
            if scan.swing_thr[mid] > params.rotation_min_swing
            else params.rotation_verify_min_swing,
        )
        if not np.isfinite(rate):
            if c.source == "vertical":
                conf = c.confidence * params.unmeasured_rotation_penalty
                scored.append((conf, c, conf))
            note(c, "rotation unmeasured")
            continue
        spin = spin_fraction(scan, c.takeoff, c.landing, params, exclude=flight_mask)
        if rate < params.min_air_rotation_rev_s:
            note(c, "slow rotation", rate=rate, spin=spin)
            continue
        if spin > params.max_spin_fraction:
            note(c, "spin", rate=rate, spin=spin)
            continue
        rot_score = float(
            np.clip(
                (rate - params.min_air_rotation_rev_s) / params.rotation_full_margin_rev_s,
                0.0,
                1.0,
            )
        )
        # Confidence = vertical confidence (it carries the timing-quality penalties, e.g. the
        # hip fallback; rotation-only candidates get rotation_only_vertical_score) times the
        # geometric mean of the rotation evidence and "not a spin".
        vert = c.confidence if c.source == "vertical" else params.rotation_only_vertical_score
        not_spin = 1.0 - spin / max(params.max_spin_fraction, 1e-9)
        conf = float(vert * np.sqrt(max(rot_score, 0.05) * max(not_spin, 0.05)))
        # Ranking: vertical edges preferred on overlap (small bonus), then confidence.
        rank = conf + (params.vertical_preference if c.source == "vertical" else 0.0)
        scored.append((rank, c, conf))
        extra = {}
        if c.source == "rotation":
            rise = hip_rise(hips, c.takeoff, c.landing, params)
            extra = {"hip_rise": rise}
            if rise < params.rotation_only_min_hip_rise_torso:  # NaN -> not required
                weak.add(id(c))
        note(c, "scored", rate=rate, spin=spin, conf=conf, **extra)

    scored.sort(key=lambda x: -x[0])
    chosen: list[tuple[Candidate, float]] = []
    for _, c, conf in scored:
        if any(
            _overlap(c.takeoff, c.landing, d.takeoff, d.landing) > params.max_overlap_s
            or abs(c.takeoff + c.landing - d.takeoff - d.landing) / 2
            < params.min_flight_separation_s
            for d, _ in chosen
        ):
            continue
        chosen.append((c, conf))

    # Rotation-only candidates without hip rise survive only as part of a combination: within
    # combo_gap_s (landing -> takeoff) of a chosen candidate that does have vertical support.
    strong = [d for d, _ in chosen if id(d) not in weak]
    kept = []
    for c, conf in chosen:
        if id(c) in weak and not any(
            -params.combo_gap_s <= c.takeoff - d.landing <= params.combo_gap_s
            or -params.combo_gap_s <= d.takeoff - c.landing <= params.combo_gap_s
            for d in strong
        ):
            note(c, "no hip rise")
            continue
        kept.append((c, conf))
    chosen = kept

    out = []
    for c, conf in chosen:
        if conf < params.min_confidence:
            continue
        if c.event is not None:
            out.append(replace(c.event, confidence=conf))
        else:
            out.append(
                JumpEvent(
                    takeoff_s=c.takeoff,
                    peak_s=0.5 * (c.takeoff + c.landing),
                    landing_s=c.landing,
                    height_px=None,
                    confidence=conf,
                )
            )
    out.sort(key=lambda e: e.takeoff_s)
    return out


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))
