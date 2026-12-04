"""Jump detection from pose keypoint time series.

Algorithm (per gap-free segment; segments come from signals.build_segments):

1. Body scale: torso length (shoulder-mid to hip-mid), rolling median -> robust to zoom.
2. Elevation signals in torso units, robust to camera pan/tilt/zoom:
       e(t) = (baseline(t) - smooth(y)(t)) / torso(t)
   for the hip midpoint and the lower ankle. The baseline is a two-pass estimate (long rolling
   median, then mask elevated samples and re-smooth with a short window) that follows camera
   motion but not the jumps.
3. Candidates: peaks of the hip elevation (height + prominence + min separation).
4. Takeoff / landing: coarse = fastest ankle rise before / fall after the peak (velocity is
   insensitive to slow drift), refined by a changepoint fit (line on the ice -> ballistic
   parabola) on the raw ankle height. Search never crosses the valley to a neighbouring peak,
   which keeps combination jumps apart. Hip-parabola fallback when ankles are missing.
5. Peak: takeoff/landing midpoint (exact for ballistic flight) when both edges were refined,
   else the vertex of a parabola fitted to hip elevation.
6. Confidence: parabola fit quality, gravity plausibility (implied torso length in metres),
   amplitude vs noise, fraction of really-observed frames, with penalties for fallbacks.
7. Air-rotation verification (air_rotation.select_flights, when params.use_rotation): broadcast
   cameras tilt to follow the skater, so image height is a lagged, high-passed copy of real
   height and the landing->next-takeoff stretch of a combination can look like a flight.
   Rotation rate is camera-invariant: every vertical candidate must rotate >= 2.5 rev/s and
   not sit inside a spin; fast-rotation bursts with moving feet add rotation-only candidates;
   overlapping candidates are resolved in favour of vertical ones. Spans for this stage break
   only at scene cuts and empty-frame gaps (signals.shot_spans), not at visibility gaps.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter

from jump_phys.detection.air_rotation import select_flights
from jump_phys.detection.params import DetectionParams
from jump_phys.detection.signals import (
    Segment,
    build_segments,
    extract_raw,
    median_dt,
    shot_spans,
)
from jump_phys.types import JumpEvent, PoseFrame


def _odd_window(seconds: float, dt: float, minimum: int) -> int:
    n = max(minimum, round(seconds / dt))
    return n if n % 2 == 1 else n + 1


def _smooth_window(n: int, dt: float, params: DetectionParams) -> int | None:
    """Savitzky-Golay window in samples, or None to skip smoothing. The smallest useful window
    (polyorder + 2, odd) is only used while it spans <= max_smooth_window_s; at very low frame
    rates it would flatten the flight itself, so smoothing is skipped instead."""
    w = _odd_window(params.smooth_window_s, dt, params.smooth_polyorder + 2)
    if w > n or (w - 1) * dt > params.max_smooth_window_s:
        return None
    return w


def _smooth(x: np.ndarray, dt: float, params: DetectionParams) -> np.ndarray:
    w = _smooth_window(x.size, dt, params)
    if w is None:
        return x.copy()
    return savgol_filter(x, w, params.smooth_polyorder, mode="interp")


def _smooth_deriv(x: np.ndarray, dt: float, params: DetectionParams) -> np.ndarray:
    w = _smooth_window(x.size, dt, params)
    if w is None:
        return np.gradient(x, dt) if x.size > 1 else np.zeros_like(x)
    return savgol_filter(x, w, params.smooth_polyorder, deriv=1, delta=dt, mode="interp")


def _rolling_median(x: np.ndarray, seconds: float, dt: float) -> np.ndarray:
    w = _odd_window(seconds, dt, 3)
    return median_filter(x, size=min(w, x.size | 1), mode="nearest")


@dataclass(frozen=True)
class SegmentSignals:
    """Derived signals for one segment; exposed for debugging / visualization."""

    # All signals below are in units of `scale` ("torso units"), up = positive.
    t: np.ndarray
    torso: np.ndarray  # smoothed measured body scale (y-normalized units), both modes
    scale: np.ndarray  # divisor: torso if params.normalize_by_torso else raw_scale
    hip_elev: np.ndarray  # smoothed hip elevation above the baseline
    hip_elev_raw: np.ndarray  # same, unsmoothed (for noise estimation)
    ankle_elev: np.ndarray  # smoothed lower-ankle elevation above its baseline
    ankle_vel: np.ndarray  # per second, Savitzky-Golay derivative of ankle height
    # -ankle_y in image units (NOT divided by scale), unsmoothed, no baseline. The edge fit
    # only checks signs, so it needs no scale; dividing by a sample-wise torso estimate
    # would inject torso jitter and zoom lag into the timing signal.
    ankle_up_raw: np.ndarray
    hip_y_smooth: np.ndarray  # image units


def _masked_baseline(
    y: np.ndarray, mask: np.ndarray, t: np.ndarray, dt: float, params: DetectionParams
) -> np.ndarray | None:
    """Interpolate y through masked samples, then smooth. None if too little is unmasked."""
    keep = ~mask
    if keep.sum() < 3:
        return None
    filled = np.interp(t, t[keep], y[keep])
    w = _odd_window(params.baseline_smooth_s, dt, 5)
    if w > filled.size:
        return filled
    return savgol_filter(filled, w, 2, mode="interp")


def _dilate(mask: np.ndarray, pad_s: float, dt: float) -> np.ndarray:
    k = round(pad_s / dt)
    if k <= 0 or not mask.any():
        return mask
    return np.convolve(mask.astype(float), np.ones(2 * k + 1), mode="same") > 0


def compute_signals(seg: Segment, params: DetectionParams) -> SegmentSignals:
    """Elevation signals in torso units (up = positive) relative to a camera-following baseline.

    With params.normalize_by_torso=False the divisor is the constant params.raw_scale instead
    of the measured torso length; nothing else changes, so the two modes are comparable.

    Pass 1: a long rolling median gives a baseline that ignores jumps but lags camera motion.
    Pass 2: samples that look elevated in pass 1 (plus crouch/absorb padding) are masked and the
    baseline is re-estimated from the remaining glide samples with a short smoother, so it can
    follow faster tilt/zoom without being pulled up by the jumps themselves.
    """
    dt, t = seg.dt, seg.t
    torso = _rolling_median(seg.torso, params.torso_window_s, dt)
    torso = np.maximum(torso, 1e-4)
    if params.normalize_by_torso:
        scale = torso
    else:
        scale = np.full_like(torso, params.raw_scale)
    hip_s = _smooth(seg.hip_y, dt, params)
    ank_s = _smooth(seg.ankle_y, dt, params)
    hip_base1 = _rolling_median(hip_s, params.baseline_window_s, dt)
    ank_base1 = _rolling_median(ank_s, params.baseline_window_s, dt)
    lvl, pad = params.baseline_mask_level_torso, params.baseline_mask_pad_s
    hip_base, ank_base = hip_base1, ank_base1
    for _ in range(params.baseline_iterations):
        # Re-deriving the mask from the improved baseline keeps it tight around real jumps,
        # so the interpolation through it is shorter and follows camera motion better.
        hip_mask = _dilate((hip_base - hip_s) / scale > lvl, pad, dt)
        ank_mask = hip_mask | _dilate((ank_base - ank_s) / scale > lvl, pad, dt)
        hb = _masked_baseline(hip_s, hip_mask, t, dt, params)
        ab = _masked_baseline(ank_s, ank_mask, t, dt, params)
        hip_base = hip_base if hb is None else hb
        ank_base = ank_base if ab is None else ab
    return SegmentSignals(
        t=seg.t,
        torso=torso,
        scale=scale,
        hip_elev=(hip_base - hip_s) / scale,
        hip_elev_raw=(hip_base - seg.hip_y) / scale,
        ankle_elev=(ank_base - ank_s) / scale,
        ankle_vel=-_smooth_deriv(seg.ankle_y, dt, params) / scale,
        ankle_up_raw=-seg.ankle_y,
        hip_y_smooth=hip_s,
    )


def _hinge_edge(
    t: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    t_coarse: float,
    t_lo: float,
    t_hi: float,
    takeoff: bool,
    params: DetectionParams,
    dt: float,
) -> float | None:
    """Refine a takeoff/landing time by a changepoint least-squares fit on raw ankle height.

    Model (takeoff): y = a + b*t + [t > t0] * (v*h + k*h^2), h = t - t0, i.e. a straight line on
    the ice (the line absorbs camera drift) that turns into a ballistic parabola. Landing is the
    mirror image. Only samples with valid (observed or short-gap) ankles are used, so feet that
    blur out mid-flight just shorten the airborne branch. t0 is grid-searched at dt/4
    resolution; all candidates share the same data, so their residuals are comparable.
    Returns None if there is too little ice or air data (edge_min_side_s each), or no
    candidate gives an upward (takeoff) / downward (landing) launch with downward curvature.
    """
    w0 = max(t_lo, t_coarse - params.edge_search_s - params.edge_fit_window_s)
    w1 = min(t_hi, t_coarse + params.edge_search_s + params.edge_fit_window_s)
    win = (t >= w0) & (t <= w1) & valid
    tw, yw = t[win], y[win]
    # Per-side minimum: edge_min_side_s worth of samples, and at least 2 (a line on the ice;
    # v and k on the airborne side), so the 4-parameter fit is determined.
    min_side = max(2, int(np.ceil(params.edge_min_side_s / dt - 1e-9)))
    if tw.size < 2 * min_side + 1:
        return None
    c0 = max(w0 + dt, t_coarse - params.edge_search_s)
    c1 = min(w1 - dt, t_coarse + params.edge_search_s)
    if c1 <= c0:
        return None
    best, best_sse = None, np.inf
    for t0 in np.arange(c0, c1 + 1e-9, dt / 4):
        h = np.clip(tw - t0, 0, None) if takeoff else np.clip(t0 - tw, 0, None)
        n_air = int(np.count_nonzero(h > 0))
        if n_air < min_side or tw.size - n_air < min_side:
            continue
        X = np.column_stack([np.ones_like(tw), tw - t0, h, h * h])
        coef, *_ = np.linalg.lstsq(X, yw, rcond=None)
        # y is "up": the airborne branch must leave the line upward and curve down.
        if coef[2] <= 0 or coef[3] >= 0:
            continue
        sse = float(np.sum((yw - X @ coef) ** 2))
        if sse < best_sse:
            best, best_sse = float(t0), sse
    return best


# Outcomes of looking for one edge (takeoff or landing) in the ankle signal.
_NO_ANKLE = "no_ankle"  # too few valid ankle samples on this side -> hip fallback
_NO_FLIGHT = "no_flight"  # ankles well observed but never left / hit the ice fast enough


def _ankle_edge(
    seg: Segment,
    sig: SegmentSignals,
    p: int,
    i0: int,
    i1: int,
    takeoff: bool,
    params: DetectionParams,
) -> tuple[str, float | None, bool]:
    """One edge from the ankle on samples [i0, i1] (one side of the peak p).

    Coarse = fastest valid ankle rise (takeoff) / fall (landing); velocity is insensitive to
    slow camera drift. Refined by _hinge_edge. Only this side's ankles need to be visible,
    and only at ankle_min_coverage of its samples; mid-flight dropouts are fine.
    Returns (status, time, refined) with status "ok", _NO_ANKLE or _NO_FLIGHT.
    """
    t, dt = sig.t, seg.dt
    valid = seg.ankle_valid[i0 : i1 + 1]
    if valid.size < 2 or valid.mean() < params.ankle_min_coverage:
        return _NO_ANKLE, None, False
    v = sig.ankle_vel[i0 : i1 + 1] * (1.0 if takeoff else -1.0)
    v = np.where(valid, v, -np.inf)
    i = i0 + int(np.argmax(v))
    if v[i - i0] < params.min_takeoff_speed_torso_s:
        # Only conclude "no flight" if the ankles were seen where the flight would be (the top
        # half of the hip bump on this side). If they dropped out there, velocity near the edge
        # is smeared by interpolation: treat as missing ankles instead.
        e = sig.hip_elev
        side = np.arange(i0, i1 + 1)
        airborne = side[e[side] >= 0.5 * e[p]]
        if airborne.size and not np.all(seg.ankle_valid[airborne]):
            return _NO_ANKLE, None, False
        return _NO_FLIGHT, None, False
    t_lo, t_hi = (float(t[i0]), float(t[p])) if takeoff else (float(t[p]), float(t[i1]))
    edge = _hinge_edge(
        t,
        sig.ankle_up_raw,
        seg.ankle_valid,
        float(t[i]),
        t_lo,
        t_hi,
        takeoff,
        params,
        dt,
    )
    if edge is None:
        return "ok", float(t[i]), False
    return "ok", edge, True


def _hip_edges(
    t: np.ndarray, e_hip: np.ndarray, p: int, lo: int, hi: int, params: DetectionParams
) -> tuple[float, float] | None:
    """Hip-only edges: parabola through the upper half of the hip bump, crossed at
    hip_edge_level_torso. Used when the ankles are not visible near an edge."""
    top = np.arange(lo, hi + 1)
    top = top[e_hip[top] >= 0.5 * e_hip[p]]
    if top.size < 3:
        return None
    coef, tc, _ = _fit_parabola(t[top], e_hip[top])
    a, b, c = coef
    disc = b * b - 4 * a * (c - params.hip_edge_level_torso)
    if a >= 0 or disc <= 0:
        return None
    r = np.sqrt(disc)
    r1, r2 = (-b + r) / (2 * a), (-b - r) / (2 * a)
    return tc + min(r1, r2), tc + max(r1, r2)


def _fit_parabola(t: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares e ~ a t^2 + b t + c (t centred). Returns (coeffs, t_center, r2)."""
    tc = float(t.mean())
    coef = np.polyfit(t - tc, e, 2)
    resid = e - np.polyval(coef, t - tc)
    ss_tot = float(np.sum((e - e.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else 0.0
    return coef, tc, r2


def _gravity_score(a: float, params: DetectionParams) -> float:
    """Score how ballistic the curvature is. e is in torso units, so e'' = -g / L_torso."""
    if a >= 0:
        return 0.0
    implied_torso_m = params.gravity_m_s2 / (-2.0 * a)
    lo, hi = params.torso_m_range
    if lo <= implied_torso_m <= hi:
        return 1.0
    # Linear fall-off in log space: zero at a factor of 2 outside the range.
    ratio = lo / implied_torso_m if implied_torso_m < lo else implied_torso_m / hi
    return float(np.clip(1.0 - np.log2(ratio), 0.0, 1.0))


def _detect_in_segment(
    seg: Segment, sig: SegmentSignals, params: DetectionParams
) -> list[JumpEvent]:
    t, dt = sig.t, seg.dt
    e_hip = sig.hip_elev
    n = t.size
    dist = max(1, round(params.min_peak_separation_s / dt))
    peaks, _ = find_peaks(
        e_hip,
        height=params.min_rise_torso,
        prominence=params.min_prominence_torso,
        distance=dist,
    )
    if peaks.size == 0:
        return []

    noise = 1.4826 * float(np.median(np.abs(sig.hip_elev_raw - e_hip))) + 1e-6
    max_n = int(np.ceil(params.max_flight_s / dt))

    # Search bounds: the valley between neighbouring peaks, or max_flight_s away.
    bounds = []
    for k, p in enumerate(peaks):
        lo = max(0, p - max_n)
        hi = min(n - 1, p + max_n)
        if k > 0:
            q = peaks[k - 1]
            lo = max(lo, q + int(np.argmin(e_hip[q : p + 1])))
        if k < peaks.size - 1:
            q = peaks[k + 1]
            hi = min(hi, p + int(np.argmin(e_hip[p : q + 1])))
        bounds.append((lo, hi))

    events: list[JumpEvent] = []
    for p, (lo, hi) in zip(peaks, bounds):
        penalty = 1.0
        st_to, takeoff, ref_to = _ankle_edge(seg, sig, p, lo, p, True, params)
        st_ld, landing, ref_ld = _ankle_edge(seg, sig, p, p, hi, False, params)
        if _NO_FLIGHT in (st_to, st_ld):
            # Ankles are visible but never left / returned to the ice fast enough: a hip bump
            # without flight (baseline error before a crouch, bobbing). Not a jump.
            continue
        if _NO_ANKLE in (st_to, st_ld):
            hip = _hip_edges(t, e_hip, p, lo, hi, params)
            if hip is None:
                continue
            penalty *= params.hip_fallback_penalty
            if st_to == _NO_ANKLE:
                takeoff = hip[0]
            if st_ld == _NO_ANKLE:
                landing = hip[1]
        for st, ref in ((st_to, ref_to), (st_ld, ref_ld)):
            if st == "ok" and not ref:
                penalty *= params.unrefined_edge_penalty
        edges_refined = ref_to and ref_ld

        flight = landing - takeoff
        if not (params.min_flight_s <= flight <= params.max_flight_s):
            continue

        # Parabola over the flight for peak time and ballistic check.
        idx = np.nonzero((t >= takeoff) & (t <= landing))[0]
        if idx.size < 3:  # a parabola needs 3 samples (e.g. a 0.3 s flight at 10 fps)
            continue
        coef, tc, r2 = _fit_parabola(t[idx], e_hip[idx])
        a, b, _ = coef
        if params.peak_from_edges and edges_refined:
            peak_t = 0.5 * (takeoff + landing)
        elif a < 0:
            peak_t = tc - b / (2 * a)
            if not (takeoff <= peak_t <= landing):
                peak_t = float(t[idx[np.argmax(e_hip[idx])]])
        else:
            peak_t = float(t[idx[np.argmax(e_hip[idx])]])

        fit_score = float(np.clip(r2, 0.0, 1.0))
        grav_score = _gravity_score(float(a), params)
        amp_score = float(np.clip(e_hip[p] / noise / params.snr_full, 0.0, 1.0))
        obs_score = float(np.mean(seg.observed[idx]))
        conf = (fit_score * grav_score * amp_score * obs_score) ** 0.25 * penalty
        if conf < params.min_confidence:
            continue

        events.append(
            JumpEvent(
                takeoff_s=float(takeoff),
                peak_s=float(peak_t),
                landing_s=float(landing),
                height_px=_height_px(seg, sig, idx, takeoff, landing, peak_t, params),
                confidence=float(conf),
                height_torso=_height_torso(seg, sig, idx, takeoff, landing, peak_t, params),
            )
        )
    return events


def _height_px(
    seg: Segment,
    sig: SegmentSignals,
    idx: np.ndarray,
    takeoff: float,
    landing: float,
    peak_t: float,
    params: DetectionParams,
) -> float | None:
    """Hip rise above the takeoff-landing chord, in pixels.

    Fits y = a t^2 + b t + c to the raw hip y over the flight; the rise of a parabola above
    its chord at the vertex is a * (peak - takeoff) * (landing - peak). The linear term absorbs
    constant-speed camera tilt, so drift during the flight does not bias the height. Only
    reported when the frame height is known and zoom is stable during the flight.
    """
    if params.image_height_px is None:
        return None
    # Rolling-median body scale, so keypoint jitter doesn't count as zoom.
    tor = sig.torso[idx]
    if tor.max() / tor.min() - 1.0 > params.max_zoom_change:
        return None
    coef, _, _ = _fit_parabola(sig.t[idx], seg.hip_y[idx])
    a = float(coef[0])
    if a <= 0:  # y points down, so a real flight has positive curvature
        return None
    rise = a * (peak_t - takeoff) * (landing - peak_t)
    return max(0.0, rise) * params.image_height_px


def _height_torso(
    seg: Segment,
    sig: SegmentSignals,
    idx: np.ndarray,
    takeoff: float,
    landing: float,
    peak_t: float,
    params: DetectionParams,
) -> float | None:
    """Hip rise above the takeoff-landing chord at the peak, in torso lengths.

    Same chord construction as _height_px on the raw hip y, divided by the median torso length
    over the flight, so no frame size is needed. (Dividing sample by sample was tried and was
    worse: the torso estimate's jitter and zoom lag leak into the fit.) For a ballistic flight of duration T this estimates
    g*T^2/8 / torso_m (e.g. ~0.88 for T = 0.6 s and a 0.5 m torso). None in raw mode.
    """
    if not params.normalize_by_torso:
        return None
    coef, _, _ = _fit_parabola(sig.t[idx], seg.hip_y[idx])
    a = float(coef[0])
    if a <= 0:
        return None
    rise = a * (peak_t - takeoff) * (landing - peak_t)
    return max(0.0, rise) / float(np.median(sig.torso[idx]))


def detect_jumps(
    poses: Sequence[PoseFrame], params: DetectionParams | None = None
) -> list[JumpEvent]:
    """Detect jumps in a pose sequence. Returns events sorted by takeoff time."""
    params = params or DetectionParams()
    raw = extract_raw(poses, params)
    dt = median_dt(raw.t)
    if dt is not None and 1.0 / dt < params.min_effective_fps:
        warnings.warn(
            f"pose sampling is {1.0 / dt:.1f} fps (< min_effective_fps="
            f"{params.min_effective_fps:g}); short jumps may be missed and takeoff/landing "
            f"times are quantized to about +/-{500 * dt:.0f} ms",
            stacklevel=2,
        )
    events: list[JumpEvent] = []
    segs = build_segments(raw, params)
    speed_t, speed_v = [], []
    for seg in segs:
        sig = compute_signals(seg, params)
        events.extend(_detect_in_segment(seg, sig, params))
        speed_t.append(sig.t)
        speed_v.append(np.where(seg.ankle_valid, np.abs(sig.ankle_vel), np.nan))
    if params.use_rotation and len(poses) > 1:
        events = select_flights(
            poses,
            events,
            params,
            spans=shot_spans(
                raw,
                np.array([p.timestamp_s for p in poses]),
                np.array([not p.keypoints for p in poses]),
                params,
            ),
            ankle_speed=(np.concatenate(speed_t), np.concatenate(speed_v)) if speed_t else None,
        )
    events.sort(key=lambda ev: ev.takeoff_s)
    return events
