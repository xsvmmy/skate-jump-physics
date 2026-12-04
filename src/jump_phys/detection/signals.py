"""Turn PoseFrame lists into clean, uniformly sampled body signals.

Steps: extract raw per-frame values (NaN when not visible) -> split into segments at long gaps
-> resample each segment onto a uniform time grid, interpolating short gaps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from jump_phys.detection.params import DetectionParams
from jump_phys.types import Keypoint, PoseFrame


@dataclass(frozen=True)
class RawSignals:
    """Per-frame values; NaN where the keypoints were missing or not visible enough."""

    t: np.ndarray  # timestamps (s)
    hip_x: np.ndarray
    hip_y: np.ndarray
    shoulder_x: np.ndarray
    shoulder_y: np.ndarray
    ankle_y: np.ndarray  # y of the LOWER ankle (max y), i.e. the one closest to the ice


@dataclass(frozen=True)
class Segment:
    """Uniformly sampled, gap-free stretch of signals."""

    t: np.ndarray
    dt: float
    hip_y: np.ndarray
    torso: np.ndarray  # torso length in y-normalized units, per sample (unsmoothed)
    ankle_y: np.ndarray  # interpolated everywhere; see ankle_valid
    ankle_valid: np.ndarray  # bool: ankle was observed or within a short gap
    # bool: a real (non-interpolated) core sample was near this time
    observed: np.ndarray


def _mid(
    kps: dict[str, Keypoint], a: str, b: str, min_vis: float
) -> tuple[float, float] | tuple[None, None]:
    pts = [kps[k] for k in (a, b) if k in kps and kps[k][2] >= min_vis]
    if not pts:
        return None, None
    return float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))


def extract_raw(poses: Sequence[PoseFrame], params: DetectionParams) -> RawSignals:
    """Pull hip/shoulder midpoints and the lower ankle out of each PoseFrame.

    A midpoint uses whichever side is visible, so a single occluded hip does not drop the frame.
    """
    n = len(poses)
    t = np.empty(n)
    out = {k: np.full(n, np.nan) for k in ("hx", "hy", "sx", "sy", "ay")}
    p = params
    for i, pf in enumerate(poses):
        t[i] = pf.timestamp_s
        kps = pf.keypoints
        hx, hy = _mid(kps, p.left_hip, p.right_hip, p.min_visibility)
        sx, sy = _mid(kps, p.left_shoulder, p.right_shoulder, p.min_visibility)
        if hx is not None:
            out["hx"][i], out["hy"][i] = hx, hy
        if sx is not None:
            out["sx"][i], out["sy"][i] = sx, sy
        ankles = [
            kps[k][1]
            for k in (p.left_ankle, p.right_ankle)
            if k in kps and kps[k][2] >= p.min_visibility
        ]
        if ankles:
            out["ay"][i] = max(ankles)
    order = np.argsort(t, kind="stable")
    return RawSignals(
        t=t[order],
        hip_x=out["hx"][order],
        hip_y=out["hy"][order],
        shoulder_x=out["sx"][order],
        shoulder_y=out["sy"][order],
        ankle_y=out["ay"][order],
    )


def _interp_with_gaps(
    t_grid: np.ndarray, t: np.ndarray, v: np.ndarray, max_span_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate v(t) onto t_grid; return (values, valid) where valid marks grid points
    whose bracketing real samples are at most max_span_s apart (or which coincide with one)."""
    ok = np.isfinite(v)
    tv, vv = t[ok], v[ok]
    if tv.size == 0:
        return np.full(t_grid.shape, np.nan), np.zeros(t_grid.shape, bool)
    vals = np.interp(t_grid, tv, vv)
    idx = np.searchsorted(tv, t_grid)
    lo = np.clip(idx - 1, 0, tv.size - 1)
    hi = np.clip(idx, 0, tv.size - 1)
    eps = 1e-9
    span = tv[hi] - tv[lo]
    inside = (t_grid >= tv[0] - eps) & (t_grid <= tv[-1] + eps)
    exact = (np.abs(tv[lo] - t_grid) < eps) | (np.abs(tv[hi] - t_grid) < eps)
    valid = inside & ((span <= max_span_s + eps) | exact)
    return vals, valid


def median_dt(t: np.ndarray) -> float | None:
    """Median positive frame interval, or None if there is none."""
    if t.size < 2:
        return None
    dts = np.diff(t)
    dts = dts[dts > 0]
    return float(np.median(dts)) if dts.size else None


def _run_medians(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """For each boundary i (between samples i and i+1): median of the k samples ending at i
    and of the k samples starting at i+1 (fewer at the array ends)."""
    n = x.size
    before = np.array([np.median(x[max(0, i - k + 1) : i + 1]) for i in range(n - 1)])
    after = np.array([np.median(x[i + 1 : i + 1 + k]) for i in range(n - 1)])
    return before, after


def _flagged_runs(flag: np.ndarray, score: np.ndarray) -> list[int]:
    """For each run of consecutive True in flag, the index with the largest score."""
    out, i, n = [], 0, flag.size
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            out.append(i + int(np.argmax(score[i : j + 1])))
            i = j + 1
        else:
            i += 1
    return out


def find_cuts(
    t: np.ndarray,
    hip_x: np.ndarray,
    hip_y: np.ndarray,
    torso: np.ndarray,
    dt: float,
    params: DetectionParams,
) -> np.ndarray:
    """Boundaries i where a scene cut happens between samples i and i+1 (all finite inputs).

    Both cues compare the median over cut_window_s before the boundary with the median over
    cut_window_s after it (medians suppress keypoint jitter, which for a small skater can
    reach ~25% of torso length per frame) and are relative to body size, so they work at any
    zoom:
    - scale: torso medians differ by more than a factor 1 + cut_scale_change;
    - position: hip medians are more than cut_min_step_torso apart AND that displacement,
      spread over the time between the window centres, is faster than cut_max_speed_torso_s.
    Both thresholds are raised to cut_noise_sigmas x the noise of a before/after median
    difference, estimated from frame-to-frame jitter (MAD) in this stretch, so a tiny, noisy
    skater is not shredded into fragments (a weak cut may then be missed instead).
    A step makes a run of adjacent boundaries fire; within each run the boundary with the
    largest single-frame change is kept.
    """
    n = t.size
    if n < 3:
        return np.zeros(0, dtype=int)
    k = max(1, round(params.cut_window_s / dt))
    tor = np.maximum(torso, 1e-6)
    # Noise of (median of k after - median of k before) for per-frame noise sigma:
    # ~1.25 * sigma / sqrt(k) per median, times sqrt(2) for the difference.
    med_diff = 1.25 * np.sqrt(2.0 / k)

    def frame_sigma(x: np.ndarray) -> float:
        # Frame-to-frame differences: MAD -> sigma, / sqrt(2) for differencing.
        return 1.4826 * float(np.median(np.abs(np.diff(x)))) / np.sqrt(2.0)

    tb, ta = _run_medians(tor, k)
    log_ratio = np.abs(np.log(ta / tb))
    log_tor = np.log(tor)
    scale_thr = max(
        float(np.log1p(params.cut_scale_change)),
        params.cut_noise_sigmas * med_diff * frame_sigma(log_tor),
    )
    step_ratio = np.abs(np.diff(log_tor))
    cuts = set(_flagged_runs(log_ratio > scale_thr, step_ratio))

    xa = hip_x * params.aspect_ratio
    xb_, xa_ = _run_medians(xa, k)
    yb_, ya_ = _run_medians(hip_y, k)
    d_med = np.hypot(xa_ - xb_, ya_ - yb_) / tb
    # Time between the two window centres (real times: across a visibility gap the samples
    # are far apart, and a skater who moved during the gap is not a cut).
    t_b, t_a = _run_medians(t, k)
    span = np.maximum(t_a - t_b, 1e-9)
    tor_med = float(np.median(tor))
    pos_sigma = float(np.hypot(frame_sigma(xa), frame_sigma(hip_y))) / tor_med
    step_thr = max(params.cut_min_step_torso, params.cut_noise_sigmas * med_diff * pos_sigma)
    move = (d_med > step_thr) & (d_med / span > params.cut_max_speed_torso_s)
    step = np.hypot(np.diff(xa), np.diff(hip_y)) / tb
    cuts.update(_flagged_runs(move, step))
    return np.array(sorted(cuts), dtype=int)


def shot_spans(
    raw: RawSignals,
    poses_t: np.ndarray,
    poses_empty: np.ndarray,
    params: DetectionParams,
) -> list[tuple[float, float]]:
    """Time spans free of scene cuts and of long stretches with no person at all.

    Unlike build_segments, low-visibility stretches do NOT split: the rotation evidence (which
    accepts lower visibility) must still see a jump during which MediaPipe was unsure of the
    hips. poses_t / poses_empty: every frame's time and whether it had no keypoints.
    """
    t = np.asarray(poses_t, float)
    order = np.argsort(t, kind="stable")
    t, empty = t[order], np.asarray(poses_empty, bool)[order]
    seen = t[~empty]
    dt = median_dt(raw.t) or 0.0
    if seen.size < 2 or dt <= 0:
        return []
    bounds: list[tuple[float, float]] = []  # (end of previous span, start of next)
    gaps = np.nonzero(np.diff(seen) > params.max_gap_s + dt + 1e-9)[0]
    bounds += [(float(seen[i]), float(seen[i + 1])) for i in gaps]
    core = np.isfinite(raw.hip_y) & np.isfinite(raw.shoulder_y)
    tc = raw.t[core]
    if params.split_on_cuts and tc.size >= 3:
        hxc = raw.hip_x[core]
        hxc = np.where(np.isfinite(hxc), hxc, 0.5)
        sxc = raw.shoulder_x[core]
        sxc = np.where(np.isfinite(sxc), sxc, hxc)
        hyc, syc = raw.hip_y[core], raw.shoulder_y[core]
        torso_c = np.hypot((sxc - hxc) * params.aspect_ratio, syc - hyc)
        for i in find_cuts(tc, hxc, hyc, torso_c, dt, params):
            bounds.append((float(tc[i]), float(tc[i + 1])))
    bounds.sort()
    spans, start = [], float(seen[0])
    for end, nxt in bounds:
        if end > start:
            spans.append((start, end))
        start = max(start, nxt)
    if seen[-1] > start:
        spans.append((start, float(seen[-1])))
    return spans


def build_segments(raw: RawSignals, params: DetectionParams) -> list[Segment]:
    """Split at gaps longer than max_gap_s in the core signals (hip + shoulder) and at scene
    cuts (see find_cuts), then resample every sufficiently long piece onto a uniform grid at the
    median frame interval."""
    t = raw.t
    dt = median_dt(t)
    if dt is None:
        return []

    core = np.isfinite(raw.hip_y) & np.isfinite(raw.shoulder_y)
    tc = t[core]
    if tc.size < 2:
        return []
    # A gap is the missing time between two valid samples: spacing minus one frame interval.
    max_span = params.max_gap_s + dt
    breaks = np.nonzero(np.diff(tc) > max_span + 1e-9)[0]
    if params.split_on_cuts:
        hxc = raw.hip_x[core]
        hxc = np.where(np.isfinite(hxc), hxc, 0.5)
        sxc = raw.shoulder_x[core]
        sxc = np.where(np.isfinite(sxc), sxc, hxc)
        hyc, syc = raw.hip_y[core], raw.shoulder_y[core]
        torso_c = np.hypot((sxc - hxc) * params.aspect_ratio, syc - hyc)
        cuts = find_cuts(tc, hxc, hyc, torso_c, dt, params)
        breaks = np.union1d(breaks, cuts).astype(int)
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [tc.size - 1]])

    segs: list[Segment] = []
    for s, e in zip(starts, ends):
        t0, t1 = tc[s], tc[e]
        if t1 - t0 < params.min_segment_s:
            continue
        n = int(np.floor((t1 - t0) / dt + 1e-6)) + 1
        grid = t0 + dt * np.arange(n)
        sel = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
        ts = t[sel]
        hy, _ = _interp_with_gaps(grid, ts, raw.hip_y[sel], max_span)
        hx, _ = _interp_with_gaps(grid, ts, raw.hip_x[sel], max_span)
        sy, _ = _interp_with_gaps(grid, ts, raw.shoulder_y[sel], max_span)
        sx, _ = _interp_with_gaps(grid, ts, raw.shoulder_x[sel], max_span)
        ay, a_ok = _interp_with_gaps(grid, ts, raw.ankle_y[sel], max_span)
        # hip_x / shoulder_x may be missing where y is present only if a caller passes odd data;
        # treat missing x as zero horizontal torso component.
        dx = np.nan_to_num((sx - hx) * params.aspect_ratio)
        torso = np.hypot(dx, sy - hy)
        # "observed": a real core sample within half a frame of the grid point.
        tcs = tc[s : e + 1]
        j = np.clip(np.searchsorted(tcs, grid), 1, tcs.size - 1)
        nearest = np.minimum(np.abs(tcs[j] - grid), np.abs(tcs[j - 1] - grid))
        observed = nearest <= 0.5 * dt + 1e-9
        if not np.all(np.isfinite(ay)):
            ay = np.where(np.isfinite(ay), ay, np.nanmedian(hy))  # no ankles at all
        segs.append(
            Segment(
                t=grid,
                dt=dt,
                hip_y=hy,
                torso=torso,
                ankle_y=ay,
                ankle_valid=a_ok,
                observed=observed,
            )
        )
    return segs
