"""Baseline (no-training) rotation counter for a detected jump.

Method
------
In the air a skater spins about a near-vertical axis at a near-constant rate. A horizontal
body line (shoulders, hips, ears) of half-width W at yaw theta projects onto the image as
    dx = W cos(theta),  dy = W sin(elev) sin(theta)
(a flat ellipse; elev = camera elevation). Pose models often swap left/right labels while the
skater spins, which flips the sign of (dx, dy). The quadratic forms dx^2, dx*dy, dy^2 are
unchanged by a swap and oscillate at exactly twice the rotation rate, so they are used as
the main, swap-proof signal ("width": the line looks shortest side-on). The nose offset from
the shoulder midpoint (not a left/right pair, so never swapped) adds a signed component at
the rotation rate itself, which resolves aliasing near the Nyquist limit.

Instead of counting extrema frame by frame (a quad at 25 fps gives only 4-5 frames per
revolution, 2 per half-turn), the counter fits phase = omega * t + phi over the whole flight:
for every candidate rate omega on a grid, each channel is fitted by weighted least squares
with c + a cos(m omega t) + b sin(m omega t) (m = 2 for the width channels, 1 for the nose)
and the explained variance is pooled across channels: a multi-channel Lomb-Scargle
periodogram. Missing frames are simply dropped (irregular sampling is fine). The best rate
times the flight time gives the rotation done in the air; adding the rotation done on the
ice (pre-rotation at takeoff + a little at landing) gives the called-rotation estimate, which
is rounded with the Axel half-turn rule (ties at a half-turn boundary go to the lower digit;
see round_digits). rotation_label gates the result: the digit when confidence >= 0.5, else
the two bracketing digits ("3/4Lz"). Two optional stability rules can cap the confidence
(RotationParams.window_stability, peak_contrast_min; both off by default). The on-ice offset depends on where takeoff/landing
come from (window_source): detector windows are systematically shorter than hand-labelled
ones and get their own, larger offsets (see RotationParams).

Everything here is pure numpy over PoseFrame lists.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from jump_phys.types import JumpEvent, PoseFrame

AXEL = "A"
# window_source values for estimate_rotations: where the takeoff/landing times come from.
DETECTOR = "detector"
TRUTH = "truth"


@dataclass(frozen=True)
class RotationParams:
    # --- Inputs --------------------------------------------------------------------------
    # Lower than detection's 0.5: in the air MediaPipe reports low visibility for blurred
    # limbs but the positions of shoulders/hips are usually still usable; the fit weights
    # frames by visibility anyway.
    min_visibility: float = 0.3
    # Width / height of the frame: x and y are normalized separately, so dx needs this to be
    # comparable with dy and the torso length. 16:9 is the broadcast standard.
    aspect_ratio: float = 16 / 9
    # Channel-group weights. Shoulders are the widest, most reliably detected body line.
    shoulder_weight: float = 1.0
    # Hips rotate with the shoulders in the air but MediaPipe hip points are noisier.
    hip_weight: float = 0.7
    # Ears are a short line (~15 cm) and often hallucinated from behind; low weight.
    ear_weight: float = 0.3
    # Nose-vs-shoulder-midpoint offset: the only signed (rate-1x) cue, breaks the 2x-channel
    # alias near Nyquist. Low weight because pose models guess the face from behind.
    nose_weight: float = 0.3

    # --- Fit window ----------------------------------------------------------------------
    # Fit only between takeoff and landing, shrunk by this much at each end: the frames at
    # touchdown/takeoff are mid-transition (blade on ice, slower rotation). 0 by default
    # because flights are only 11-19 frames at 25 fps.
    edge_trim_s: float = 0.0
    # A 3-parameter sinusoid fit needs a few more points than parameters.
    min_valid_frames: int = 6

    # --- Rate grid -----------------------------------------------------------------------
    # Slowest plausible in-air rate: a single jump does ~0.7 rev in ~0.45 s (~1.5 rev/s).
    min_rate_rev_s: float = 1.0
    # Fastest plausible mean in-air rate: elite quads average ~5-5.5 rev/s, peaks ~6.
    max_rate_rev_s: float = 6.5
    # Grid step: 0.01 rev/s * 0.7 s = 0.007 rev, far below the half-turn decision scale.
    rate_step_rev_s: float = 0.01

    # --- Robustness ----------------------------------------------------------------------
    # Frames whose normalized residual exceeds this many robust sigmas are down-weighted
    # (Tukey biweight) and the fit is redone: meant for single-frame pose glitches. Off by
    # default: on 101 real jumps it slightly widened the error spread (MAD 0.19 vs 0.17).
    robust_c: float = 3.0
    robust_iterations: int = 0

    # --- From air rotation to called rotation --------------------------------------------
    # Turns added to omega*T to estimate the panel's physical turns (rotation the panel
    # tolerates on the ice, minus any bias of omega*T over the labelled flight window).
    # Calibrated on 101 clean jumps of Vancouver 2010 men's SP (manifest takeoff/landing):
    # median (interval midpoint - omega*T) was +0.13 for non-Axels and ~0.0 for Axels
    # (leave-one-program-out range of the pooled offset 0.07-0.11, i.e. stable).
    on_ice_turns: float = 0.13
    axel_on_ice_turns: float = 0.0
    # Same offsets for DETECTOR takeoff/landing windows (detect_jumps output; the real-use
    # path, and the default of estimate_rotations). Detected flights are a median 0.04-0.13 s
    # shorter than the labelled ones, so omega*T reads ~0.2-0.6 turns lower. Fitted by
    # leave-one-stream-out CV on 5 men's tuning streams, objective = digit accuracy
    # (scripts/fit_rotation_offsets.py, data/test_runs/rotation_detector_offset/). Values =
    # fit on all 5 streams; per-fold range 0.47-0.52 (other) and 0.18-0.24 (Axel).
    detector_offset_other: float = 0.50
    detector_offset_axel: float = 0.18
    # Called-rotation range (digit) the rounding is clipped to.
    min_rotations: int = 1
    max_rotations: int = 4
    # Rounding tie rule: an estimate within this many turns of a half-turn boundary (x.5
    # for non-Axels, integer totals for Axels) counts as exactly on it and rounds DOWN.
    # Only absorbs float noise (timestamps make e.g. 4.60 * 0.65 + 0.51 = 3.500000000015);
    # rounding down is the conservative side (no spurious extra rotation). Confidence is at
    # its minimum there anyway (boundary factor 0.4, so confidence <= 0.4).
    rounding_tie_turns: float = 1e-6

    # --- Gate (rotation_label) -------------------------------------------------------------
    # Report the digit only when confidence >= this; otherwise report the two digits that
    # bracket the estimate (e.g. "3/4Lz"). Pre-registered at 0.5, NOT tuned: it is the
    # point of the confidence scale used since the first evaluation.
    label_min_confidence: float = 0.5
    # Confidence ceiling when a stability rule below fires: the same 0.4 the boundary factor
    # allows for an estimate exactly on a rounding boundary (a digit that flips under a
    # one-frame window change is effectively on one). Below label_min_confidence, so a fired
    # rule never commits. Pre-registered in docs/research/rotation_gate_stability.md.
    unstable_confidence_cap: float = 0.4
    # R1 "window stability": re-fit with the takeoff and landing each moved by
    # +-stability_shift_frames frames (the 4 corner combinations); if any digit differs from
    # the base digit (or a re-fit fails) the confidence is capped. Only runs when a jump type
    # is given (otherwise there is no digit to gate). Costs 4 extra rate fits per jump.
    # OFF: on the 5 tuning streams (LOSO) it raised committed accuracy 94.3 -> 96.9% but cut
    # coverage 72.6 -> 44.5%, beyond the pre-registered 10-point limit
    # (docs/research/rotation_gate_stability.md).
    window_stability: bool = False
    # One frame = the smallest change of a detected takeoff/landing.
    stability_shift_frames: int = 1
    # R2 "peak contrast": contrast = 1 - s2/s1 with s1 the top periodogram score and s2 the
    # best local maximum at least peak_separation_turns / T away in rate (T = flight time);
    # confidence is capped when contrast < peak_contrast_min. 0 = off; the pre-registered
    # LOSO fit chose 0 in every fold (no threshold removed more wrong than right commits).
    peak_contrast_min: float = 0.0
    # Half a turn of air rotation: the smallest rate difference that can move the digit.
    peak_separation_turns: float = 0.5

    # --- Confidence ----------------------------------------------------------------------
    # Pooled explained variance treated as "no fit" / "good fit". On 101 real jumps the score
    # ranged 0.22-0.80 (median 0.44) and was only weakly predictive of errors, so it gets a
    # gentle ramp and a small role; margin and boundary distance carry most of the signal.
    score_floor: float = 0.15
    score_full: float = 0.5
    # Candidate-margin (1 - second-best / best band score) treated as fully decisive.
    margin_full: float = 0.3
    # Distance (turns) of the estimate from a rounding boundary treated as safe: covers the
    # ~0.1-0.15 rev spread of on-ice rotation between skaters.
    boundary_full_turns: float = 0.25
    # Valid-frame fraction of the flight below which confidence starts to drop.
    coverage_full: float = 0.8

    # --- Swap repair (signed-orientation fit) ---------------------------------------------
    # Weight of the signed fit in the combined periodogram (0 = line-only). The signed fit
    # uses the shoulder/hip vectors with per-frame left/right labels chosen by a 2-state
    # Viterbi under one constant-rate rotation, plus the unswappable nose offset and face
    # visibility as the front/back cue. It sees the rotation at 1x (Nyquist fps/2 rev/s
    # instead of fps/4) and separates omega from omega/2.
    swap_repair_weight: float = 0.5
    # Cost of one label switch in units of one frame's normalized misfit: a swap episode
    # must explain away about a frame of misfit before the Viterbi accepts it.
    switch_penalty: float = 1.0
    # Phase grid for the shared rotation phase (5 degree steps; finer adds nothing at
    # ~15 noisy frames).
    phase_steps: int = 72


@dataclass
class RotationEstimate:
    # Physical turns estimate incl. the on-ice allowance (e.g. ~2.4 for a 2A, ~2.9 for a 3Lz);
    # uses the non-Axel offset when jump_type is unknown.
    rotations_est: float
    # Rounded digit (2 for 2A) using the Axel rule when jump_type is known, else None.
    rotations: int | None
    rotations_if_axel: int | None  # digit if it is an Axel (total = digit + 0.5)
    rotations_if_not_axel: int | None
    confidence: float
    air_turns: float  # omega * flight time
    rate_rev_s: float  # fitted omega
    flight_s: float
    jump_type: str | None = None
    diagnostics: dict = field(default_factory=dict)

    @property
    def code(self) -> str | None:
        if self.rotations is None or self.jump_type is None:
            return None
        return f"{self.rotations}{self.jump_type}"


# --------------------------------------------------------------------------------------------
# Feature extraction


def _pair(
    poses: Sequence[PoseFrame], left: str, right: str, min_vis: float, ar: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """dx (aspect-corrected), dy, weight per frame; NaN/0 where not visible."""
    n = len(poses)
    dx = np.full(n, np.nan)
    dy = np.full(n, np.nan)
    w = np.zeros(n)
    for i, p in enumerate(poses):
        a, b = p.keypoints.get(left), p.keypoints.get(right)
        if a is None or b is None or min(a[2], b[2]) < min_vis:
            continue
        dx[i] = (b[0] - a[0]) * ar
        dy[i] = b[1] - a[1]
        w[i] = min(a[2], b[2])
    return dx, dy, w


def _mid(
    poses: Sequence[PoseFrame], left: str, right: str, min_vis: float, ar: float
) -> tuple[np.ndarray, np.ndarray]:
    n = len(poses)
    xy = np.full((n, 2), np.nan)
    for i, p in enumerate(poses):
        a, b = p.keypoints.get(left), p.keypoints.get(right)
        if a is None or b is None or min(a[2], b[2]) < min_vis:
            continue
        xy[i] = ((a[0] + b[0]) / 2 * ar, (a[1] + b[1]) / 2)
    return xy[:, 0], xy[:, 1]


@dataclass
class _Channel:
    group: str
    mult: int  # frequency multiplier (2 for swap-invariant width channels)
    y: np.ndarray
    w: np.ndarray


def _channels(poses: Sequence[PoseFrame], scale: float, params: RotationParams) -> list[_Channel]:
    mv, ar = params.min_visibility, params.aspect_ratio
    out: list[_Channel] = []
    for group, (lname, rname), weight in (
        ("shoulders", ("left_shoulder", "right_shoulder"), params.shoulder_weight),
        ("hips", ("left_hip", "right_hip"), params.hip_weight),
        ("ears", ("left_ear", "right_ear"), params.ear_weight),
    ):
        if weight <= 0:
            continue
        dx, dy, w = _pair(poses, lname, rname, mv, ar)
        dx, dy = dx / scale, dy / scale
        for y in (dx * dx, dx * dy, dy * dy):
            out.append(_Channel(group, 2, y, np.where(np.isfinite(y), w, 0.0)))
    if params.nose_weight > 0:
        sx, _ = _mid(poses, "left_shoulder", "right_shoulder", mv, ar)
        nx = np.full(len(poses), np.nan)
        nw = np.zeros(len(poses))
        for i, p in enumerate(poses):
            k = p.keypoints.get("nose")
            if k is not None and k[2] >= mv:
                nx[i] = k[0] * ar
                nw[i] = k[2]
        y = (nx - sx) / scale
        out.append(_Channel("nose", 1, y, np.where(np.isfinite(y), nw, 0.0)))
    return out


def _torso_scale(poses: Sequence[PoseFrame], params: RotationParams) -> float | None:
    mv, ar = params.min_visibility, params.aspect_ratio
    sx, sy = _mid(poses, "left_shoulder", "right_shoulder", mv, ar)
    hx, hy = _mid(poses, "left_hip", "right_hip", mv, ar)
    L = np.hypot(sx - hx, sy - hy)
    L = L[np.isfinite(L) & (L > 0)]
    return float(np.median(L)) if L.size else None


# --------------------------------------------------------------------------------------------
# Multi-channel periodogram


def _fit_grid(
    t: np.ndarray, y: np.ndarray, w: np.ndarray, rates: np.ndarray, mult: int
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Weighted LS fit of c + a cos + b sin at each rate.

    Returns (ESS per rate, coefficients per rate (G, 3), TSS, design phases (G, N)).
    """
    m = w > 0
    t, y, w = t[m], y[m], w[m]
    sw = w.sum()
    ybar = (w * y).sum() / sw
    yc = y - ybar
    tss = float((w * yc * yc).sum())
    ph = 2 * np.pi * mult * rates[:, None] * t[None, :]
    C, S = np.cos(ph), np.sin(ph)
    # Centre the regressors (weighted), so the constant drops out: 2x2 systems.
    C = C - (C * w).sum(1, keepdims=True) / sw
    S = S - (S * w).sum(1, keepdims=True) / sw
    a11 = (w * C * C).sum(1)
    a22 = (w * S * S).sum(1)
    a12 = (w * C * S).sum(1)
    b1 = (w * C * yc).sum(1)
    b2 = (w * S * yc).sum(1)
    ridge = 1e-9 * sw
    a11, a22 = a11 + ridge, a22 + ridge
    det = a11 * a22 - a12 * a12
    ca = (a22 * b1 - a12 * b2) / det
    cb = (a11 * b2 - a12 * b1) / det
    ess = np.clip(ca * b1 + cb * b2, 0.0, tss)
    coef = np.stack([np.full_like(ca, ybar), ca, cb], axis=1)
    return ess, coef, tss, ph


def _pooled_score(
    t: np.ndarray,
    chans: list[_Channel],
    frame_w: np.ndarray,
    rates: np.ndarray,
    params: RotationParams,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Score(rate) = weighted mean over groups of the group's pooled R^2."""
    group_w = {
        "shoulders": params.shoulder_weight,
        "hips": params.hip_weight,
        "ears": params.ear_weight,
        "nose": params.nose_weight,
    }
    ess_g: dict[str, np.ndarray] = {}
    tss_g: dict[str, float] = {}
    for ch in chans:
        w = ch.w * frame_w
        if np.count_nonzero(w) < params.min_valid_frames:
            continue
        y = np.where(w > 0, ch.y, 0.0)
        ess, _, tss, _ = _fit_grid(t, y, w, rates, ch.mult)
        ess_g[ch.group] = ess_g.get(ch.group, 0.0) + ess
        tss_g[ch.group] = tss_g.get(ch.group, 0.0) + tss
    r2 = {g: ess_g[g] / tss_g[g] for g in ess_g if tss_g[g] > 0}
    if not r2:
        return np.zeros_like(rates), {}
    total_w = sum(group_w[g] for g in r2)
    score = sum(group_w[g] * r2[g] for g in r2) / total_w
    return score, r2


def _residual_weights(
    t: np.ndarray,
    chans: list[_Channel],
    frame_w: np.ndarray,
    rate: float,
    c: float,
) -> np.ndarray:
    """Tukey biweights per frame from the max normalized residual over channels."""
    worst = np.zeros(len(t))
    for ch in chans:
        w = ch.w * frame_w
        if np.count_nonzero(w) < 4:
            continue
        y = np.where(w > 0, ch.y, 0.0)
        _, coef, _, _ = _fit_grid(t, y, w, np.array([rate]), ch.mult)
        m = w > 0
        sw = w[m].sum()
        ph = 2 * np.pi * ch.mult * rate * t  # all frames (the fit drops masked ones)
        Cc = np.cos(ph) - (np.cos(ph[m]) * w[m]).sum() / sw
        Sc = np.sin(ph) - (np.sin(ph[m]) * w[m]).sum() / sw
        pred = coef[0, 0] + coef[0, 1] * Cc + coef[0, 2] * Sc
        r = np.where(m, y - pred, 0.0)
        mad = np.median(np.abs(r[m])) * 1.4826
        if mad <= 1e-12:
            continue
        worst = np.maximum(worst, np.abs(r) / mad)
    u = worst / c
    return np.where(u < 1, (1 - u * u) ** 2, 0.0)


# --------------------------------------------------------------------------------------------
# Signed fit with left/right swap repair


def _viterbi2(
    c0: np.ndarray, c1: np.ndarray, penalty: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched 2-state Viterbi. c0, c1: (P, N) per-frame costs of state 0 / 1.

    Minimizes sum of costs + penalty * switches per row. Returns (states (P, N) in {0, 1},
    total cost (P,), number of switches (P,)).
    """
    P, n = c0.shape
    a0, a1 = c0[:, 0].copy(), c1[:, 0].copy()
    b0 = np.zeros((P, n), bool)  # True: came from the other state
    b1 = np.zeros((P, n), bool)
    for k in range(1, n):
        sw0, sw1 = a1 + penalty < a0, a0 + penalty < a1
        b0[:, k], b1[:, k] = sw0, sw1
        a0, a1 = (
            np.where(sw0, a1 + penalty, a0) + c0[:, k],
            np.where(sw1, a0 + penalty, a1) + c1[:, k],
        )
    st = np.zeros((P, n), int)
    st[:, -1] = (a1 < a0).astype(int)
    for k in range(n - 1, 0, -1):
        cur = st[:, k]
        came_other = np.where(cur == 0, b0[:, k], b1[:, k])
        st[:, k - 1] = np.where(came_other, 1 - cur, cur)
    return st, np.minimum(a0, a1), np.count_nonzero(np.diff(st, axis=1), axis=1)


def _signed_scores(
    win: Sequence[PoseFrame],
    t: np.ndarray,
    scale: float,
    rates: np.ndarray,
    params: RotationParams,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Signed-orientation score per rate, with Viterbi left/right repair.

    Model, with theta_k = 2 pi omega t_k + phi (one direction, constant rate):
        shoulder/hip dx = sigma_k A cos(theta),  dy = sigma_k B sin(theta)   (swappable)
        nose offset x  = D sin(theta)                                        (not swappable)
        face visibility = c + E1 cos(theta) + E2 sin(theta)                  (front/back cue)
    A, B, D, E free (any sign: covers rotation direction and camera elevation). For each
    rate and phase, amplitudes are fitted, then sigma by Viterbi, then amplitudes again.
    Score = 1 - (misfit + switch penalties) / total normalized energy.
    """
    mv, ar = params.min_visibility, params.aspect_ratio
    rows: list[tuple[np.ndarray, np.ndarray, str, float]] = []  # (y, w, kind, weight)
    for (ln, rn), wt in (
        (("left_shoulder", "right_shoulder"), params.shoulder_weight),
        (("left_hip", "right_hip"), params.hip_weight),
    ):
        if wt <= 0:
            continue
        dx, dy, w = _pair(win, ln, rn, mv, ar)
        rows.append((np.nan_to_num(dx / scale), w, "cos_sw", wt))
        rows.append((np.nan_to_num(dy / scale), w, "sin_sw", wt))
    if params.nose_weight > 0:
        sx, _ = _mid(win, "left_shoulder", "right_shoulder", mv, ar)
        nx = np.full(len(win), np.nan)
        nw = np.zeros(len(win))
        fv = np.full(len(win), np.nan)
        for i, p in enumerate(win):
            k = p.keypoints.get("nose")
            if k is not None and k[2] >= mv:
                nx[i], nw[i] = k[0] * ar, k[2]
            v = [p.keypoints[n][2] for n in ("nose", "left_eye", "right_eye") if n in p.keypoints]
            if v:
                fv[i] = float(np.mean(v))
        y = (nx - sx) / scale
        ok = np.isfinite(y)
        rows.append((np.where(ok, y, 0.0), np.where(ok, nw, 0.0), "sin", params.nose_weight))
        okv = np.isfinite(fv)
        if okv.sum() >= params.min_valid_frames and np.nanstd(fv) > 1e-3:
            fvc = np.where(okv, fv - np.nanmean(fv), 0.0)
            rows.append((fvc, okv.astype(float), "free", params.nose_weight))
    if not rows or not any(k.endswith("_sw") for _, _, k, _ in rows):
        return None, np.zeros(len(rates), int)

    # Normalize every row to unit weighted mean square so rows are comparable.
    norm_rows = []
    for y, w, kind, wt in rows:
        ms = (w * y * y).sum() / max(w.sum(), 1e-12)
        if w.sum() <= 0 or ms <= 1e-12:
            continue
        norm_rows.append((y / np.sqrt(ms), w, kind, wt))
    total = sum(wt * w.sum() for _, w, _, wt in norm_rows)
    phis = np.linspace(0, 2 * np.pi, params.phase_steps, endpoint=False)
    out = np.zeros(len(rates))
    nsw = np.zeros(len(rates), int)
    n = len(t)
    for ir, om in enumerate(rates):
        th = 2 * np.pi * om * t[None, :] + phis[:, None]  # (P, N)
        C, S = np.cos(th), np.sin(th)
        sigma = np.ones((len(phis), n))
        best = np.inf
        best_sw = 0
        for _ in range(2):
            fixed = np.zeros((len(phis), n))  # misfit independent of sigma
            c_same = np.zeros((len(phis), n))
            c_flip = np.zeros((len(phis), n))
            for y, w, kind, wt in norm_rows:
                if kind == "free":
                    # Linear in (cos, sin) per phase is phase-free: fit once per rate.
                    X = np.stack([C[0], S[0]], 1) * np.sqrt(w)[:, None]
                    beta, *_ = np.linalg.lstsq(X, y * np.sqrt(w), rcond=None)
                    r = y - beta[0] * C[0] - beta[1] * S[0]
                    fixed += wt * w * r * r
                    continue
                basis = C if kind.startswith("cos") else S
                if kind.endswith("_sw"):
                    ys = sigma * y
                    amp = (w * ys * basis).sum(1) / np.maximum((w * basis * basis).sum(1), 1e-12)
                    m = amp[:, None] * basis
                    c_same += wt * w * (y - m) ** 2
                    c_flip += wt * w * (y + m) ** 2
                else:
                    amp = (w * y * basis).sum(1) / np.maximum((w * basis * basis).sum(1), 1e-12)
                    fixed += wt * w * (y - amp[:, None] * basis) ** 2
            st, vcost, sws = _viterbi2(c_same, c_flip, params.switch_penalty)
            costs = vcost + fixed.sum(1)
            new_sigma = np.where(st == 0, 1.0, -1.0)
            ip = int(np.argmin(costs))
            if costs[ip] < best:
                best, best_sw = float(costs[ip]), int(sws[ip])
            sigma = new_sigma
        out[ir] = 1.0 - best / total
        nsw[ir] = best_sw
    return np.clip(out, 0.0, 1.0), nsw


# --------------------------------------------------------------------------------------------
# Public API


def turn_offsets(params: RotationParams, window_source: str) -> tuple[float, float]:
    """(Axel offset, non-Axel offset) in turns for a window source ("detector"/"truth")."""
    if window_source == DETECTOR:
        return params.detector_offset_axel, params.detector_offset_other
    if window_source == TRUTH:
        return params.axel_on_ice_turns, params.on_ice_turns
    raise ValueError(f"window_source must be {DETECTOR!r} or {TRUTH!r}: {window_source!r}")


def round_digits(
    total_est: np.ndarray | float,
    axel: np.ndarray | bool,
    params: RotationParams | None = None,
) -> np.ndarray:
    """Called digit(s) from total-turn estimate(s), vectorized.

    Axel rule: an Axel's total includes the extra half turn, so its digit is the rounding of
    total - 0.5 (2.5 turns -> 2A). Rounding is to the nearest integer with ties DOWN: a
    value within params.rounding_tie_turns of a boundary goes to the lower digit
    (non-Axel 3.5 -> 3; Axel total 3.0 -> 2A). The result is clipped to
    [min_rotations, max_rotations]. NaN inputs are not allowed (callers handle failures).
    """
    params = params or RotationParams()
    f = np.asarray(total_est, float) - np.where(np.asarray(axel, bool), 0.5, 0.0)
    d = np.ceil(f - 0.5 - params.rounding_tie_turns)
    return np.clip(d, params.min_rotations, params.max_rotations).astype(int)


def _round_digit(total_est: float, axel: bool, params: RotationParams) -> int:
    return int(round_digits(total_est, axel, params))


def _boundary_dist(total_est: float, axel: bool, params: RotationParams) -> float:
    """Distance (turns) of the estimate from the nearest rounding boundary; 0 within the
    tie tolerance."""
    f = total_est - (0.5 if axel else 0.0)
    d = abs(f - np.floor(f) - 0.5)
    return 0.0 if d <= params.rounding_tie_turns else float(d)


def _empty(event: JumpEvent, jump_type: str | None, reason: str, **diag) -> RotationEstimate:
    return RotationEstimate(
        rotations_est=float("nan"),
        rotations=None,
        rotations_if_axel=None,
        rotations_if_not_axel=None,
        confidence=0.0,
        air_turns=float("nan"),
        rate_rev_s=float("nan"),
        flight_s=float(event.landing_s - event.takeoff_s),
        jump_type=jump_type,
        diagnostics={"failure": reason, **diag},
    )


def estimate_rotations(
    poses: Sequence[PoseFrame],
    event: JumpEvent,
    jump_type: str | None = None,
    params: RotationParams | None = None,
    window_source: str = DETECTOR,
) -> RotationEstimate:
    """Estimate the number of rotations of one jump.

    Args:
        poses: PoseFrames covering at least takeoff..landing (extra frames are ignored).
        event: the jump; only takeoff_s and landing_s are used.
        jump_type: ISU type code ("A", "Lz", "F", "Lo", "S", "T") if known. Axels get the
            extra half turn: rotations is the digit (2 for a 2A = 2.5 turns).
        params: RotationParams.
        window_source: where takeoff/landing come from, which selects the on-ice offsets:
            "detector" (default; detect_jumps windows, the pipeline path) uses
            detector_offset_axel / detector_offset_other, "truth" (hand-labelled windows,
            synthetic jumps) uses axel_on_ice_turns / on_ice_turns.

    Returns a RotationEstimate; on failure (too few frames) rotations is None, confidence 0
    and diagnostics["failure"] says why.
    """
    params = params or RotationParams()
    T = float(event.landing_s - event.takeoff_s)
    if not np.isfinite(T) or T <= 0:
        return _empty(event, jump_type, "non-positive flight time")
    lo = event.takeoff_s + params.edge_trim_s
    hi = event.landing_s - params.edge_trim_s
    win = [p for p in poses if lo - 1e-6 <= p.timestamp_s <= hi + 1e-6]
    if len(win) < params.min_valid_frames:
        return _empty(event, jump_type, "too few frames in flight", n_frames=len(win))
    scale = _torso_scale(win, params) or _torso_scale(poses, params)
    if scale is None:
        return _empty(event, jump_type, "no torso visible", n_frames=len(win))
    t = np.array([p.timestamp_s for p in win]) - (lo + hi) / 2
    chans = _channels(win, scale, params)
    sh_valid = [c for c in chans if c.group == "shoulders"]
    n_valid = int(np.count_nonzero(sh_valid[0].w)) if sh_valid else 0
    if n_valid < params.min_valid_frames:
        return _empty(
            event,
            jump_type,
            "too few frames with shoulders",
            n_frames=len(win),
            n_valid=n_valid,
        )

    rates = np.arange(params.min_rate_rev_s, params.max_rate_rev_s + 1e-9, params.rate_step_rev_s)
    frame_w = np.ones(len(win))
    score, r2 = _pooled_score(t, chans, frame_w, rates, params)
    for _ in range(params.robust_iterations):
        rate0 = float(rates[int(np.argmax(score))])
        frame_w = _residual_weights(t, chans, np.ones(len(win)), rate0, params.robust_c)
        if np.count_nonzero(frame_w) < params.min_valid_frames:
            frame_w = np.ones(len(win))
            break
        score, r2 = _pooled_score(t, chans, frame_w, rates, params)
    score_line = score
    signed_diag: dict = {}
    if params.swap_repair_weight > 0:
        s_signed, n_sw = _signed_scores(win, t, scale, rates, params)
        if s_signed is not None:
            b = params.swap_repair_weight
            score = (1 - b) * score_line + b * s_signed
            ks = int(np.argmax(score))
            signed_diag = {
                "signed_score": float(s_signed[ks]),
                "line_score": float(score_line[ks]),
                "n_switches": int(n_sw[ks]),
                "line_only_rate": float(rates[int(np.argmax(score_line))]),
            }
    k = int(np.argmax(score))
    rate = float(rates[k])
    off_axel, off_other = turn_offsets(params, window_source)
    called = _called(rates, score, T, n_valid / len(win), jump_type, off_axel, off_other, params)
    fps = (len(win) - 1) / (t[-1] - t[0]) if len(win) > 1 else float("nan")

    confidence = called["confidence"]
    stab_diag: dict = {}
    if params.window_stability and jump_type is not None:
        frame_s = float(np.median(np.diff([p.timestamp_s for p in win])))
        stab = _jitter_fits(poses, event, jump_type, params, window_source, frame_s)
        verdict = _stability_verdict(
            stab, called["rotations"], jump_type, off_axel, off_other, params
        )
        stab_diag = {
            "stability": {**stab, **verdict},
            "confidence_before_stability": confidence,
        }
        if not verdict["stable"]:
            confidence = min(confidence, params.unstable_confidence_cap)

    return RotationEstimate(
        rotations_est=called["total_est"],
        rotations=called["rotations"],
        rotations_if_axel=called["hyp_axel"],
        rotations_if_not_axel=called["hyp_not"],
        confidence=confidence,
        air_turns=float(rate * T),
        rate_rev_s=rate,
        flight_s=T,
        jump_type=jump_type,
        diagnostics={
            "score": called["score"],
            "group_r2": {g: float(v[k]) for g, v in r2.items()},
            "band_scores": called["band_scores"],
            "margin": called["margin"],
            "boundary_dist": called["boundary_dist"],
            "coverage": called["coverage"],
            "n_frames": len(win),
            "n_valid": n_valid,
            "n_downweighted": int(np.count_nonzero(frame_w < 0.5)),
            "frames_per_half_turn": float(fps / (2 * rate)) if rate > 0 else float("nan"),
            "torso_scale": float(scale),
            "confidence_parts": called["confidence_parts"],
            "window_source": window_source,
            "offsets": {"axel": off_axel, "other": off_other},
            "periodogram": (rates, score),
            "peak_contrast": called["peak_contrast"],
            **signed_diag,
            **stab_diag,
        },
    )


# R1 window jitters: (takeoff, landing) shifts in frames; all 4 corner combinations, i.e. a
# one-frame shift of the whole window in both directions and a one-frame-per-end stretch and
# shrink of the flight.
_JITTERS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _jitter_fits(
    poses: Sequence[PoseFrame],
    event: JumpEvent,
    jump_type: str,
    params: RotationParams,
    window_source: str,
    frame_s: float,
) -> dict:
    """Rate and flight time of the estimate re-run on the 4 jittered windows (R1).

    Stored so the digits can be re-derived under other offsets (rescore) without refitting.
    A failed re-fit has rate NaN."""
    sub = replace(params, window_stability=False)
    dt = params.stability_shift_frames * frame_s
    rates, flights, fails = [], [], []
    for a, b in _JITTERS:
        ev = JumpEvent(
            event.takeoff_s + a * dt,
            event.peak_s,
            event.landing_s + b * dt,
            None,
            1.0,
        )
        e = estimate_rotations(poses, ev, jump_type, sub, window_source)
        ok = e.rotations is not None and np.isfinite(e.rate_rev_s)
        rates.append(float(e.rate_rev_s) if ok else float("nan"))
        flights.append(float(e.flight_s))
        fails.append(e.diagnostics.get("failure"))
    return {
        "shift_frames": [list(j) for j in _JITTERS],
        "shift_s": float(dt),
        "rates": rates,
        "flight_s": flights,
        "failures": fails,
    }


def _stability_verdict(
    stab: dict,
    base_digit: int | None,
    jump_type: str | None,
    off_axel: float,
    off_other: float,
    params: RotationParams,
    flight_extension_s: float = 0.0,
) -> dict:
    """Digits of the jittered windows under the given offsets; stable iff all re-fits
    succeeded and every digit equals base_digit."""
    axel = jump_type == AXEL
    rates = np.asarray(stab["rates"], float)
    T = np.asarray(stab["flight_s"], float) + flight_extension_s
    ok = np.isfinite(rates)
    digits: list[int | None] = [None] * len(rates)
    if ok.any():
        d = round_digits(rates[ok] * T[ok] + (off_axel if axel else off_other), axel, params)
        for i, v in zip(np.flatnonzero(ok), d):
            digits[int(i)] = int(v)
    stable = base_digit is not None and all(v == base_digit for v in digits)
    return {"digits": digits, "base_digit": base_digit, "stable": bool(stable)}


def peak_contrast(
    rates: np.ndarray, score: np.ndarray, T: float, params: RotationParams
) -> tuple[float, float]:
    """(contrast, competitor rate) of a periodogram: contrast = 1 - s2 / s1, s1 = top score,
    s2 = highest local maximum (grid endpoints included) at least
    params.peak_separation_turns / T away from the top rate. (1.0, nan) when there is no
    such maximum, (0.0, nan) for an all-zero periodogram."""
    k = int(np.argmax(score))
    s1 = float(score[k])
    if s1 <= 0 or not np.isfinite(T) or T <= 0:
        return 0.0, float("nan")
    left = np.r_[-np.inf, score[:-1]]
    right = np.r_[score[1:], -np.inf]
    local_max = (score >= left) & (score >= right)
    far = np.abs(rates - rates[k]) >= params.peak_separation_turns / T - 1e-9
    cand = local_max & far
    if not cand.any():
        return 1.0, float("nan")
    j = int(np.argmax(np.where(cand, score, -np.inf)))
    return float(1.0 - score[j] / s1), float(rates[j])


def _called(
    rates: np.ndarray,
    score: np.ndarray,
    T: float,
    coverage: float,
    jump_type: str | None,
    off_axel: float,
    off_other: float,
    params: RotationParams,
) -> dict:
    """From the periodogram to called rotations: offset, Axel rounding, confidence.

    T is the flight time the rate is multiplied by; offsets are the on-ice allowances.
    """
    k = int(np.argmax(score))
    rate = float(rates[k])
    best = float(score[k])
    air = rate * T
    is_axel = jump_type == AXEL

    def offset(axel: bool) -> float:
        return off_axel if axel else off_other

    total_est = air + offset(is_axel)

    # Per-digit band scores (for both Axel and non-Axel hypotheses).
    def band_scores(axel: bool) -> dict[int, float]:
        out = {}
        digit_of_rate = round_digits(rates * T + offset(axel), axel, params)
        for d in range(params.min_rotations, params.max_rotations + 1):
            m = digit_of_rate == d
            out[d] = float(score[m].max()) if m.any() else 0.0
        return out

    axel_known = jump_type is not None
    hyp_axel = _round_digit(air + offset(True), True, params)
    hyp_not = _round_digit(air + offset(False), False, params)
    bands = band_scores(is_axel)
    chosen = hyp_axel if is_axel else hyp_not
    others = [v for d, v in bands.items() if d != chosen]
    second = max(others) if others else 0.0
    margin = 1.0 - second / best if best > 0 else 0.0
    boundary_dist = _boundary_dist(total_est, is_axel, params)

    def ramp(x: float, lo_: float, hi_: float) -> float:
        return float(np.clip((x - lo_) / (hi_ - lo_), 0.0, 1.0))

    c_fit = ramp(best, params.score_floor, params.score_full)
    c_margin = ramp(margin, 0.0, params.margin_full)
    c_bound = 0.4 + 0.6 * ramp(boundary_dist, 0.0, params.boundary_full_turns)
    c_cov = ramp(coverage, 0.3, params.coverage_full)
    confidence = (0.5 + 0.5 * c_fit) * (0.2 + 0.8 * c_margin) * c_bound * c_cov
    contrast, contrast_rate = peak_contrast(rates, score, T, params)
    contrast_capped = bool(contrast < params.peak_contrast_min)
    if contrast_capped:
        confidence = min(confidence, params.unstable_confidence_cap)
    return {
        "total_est": float(total_est),
        "rotations": chosen if axel_known else None,
        "hyp_axel": hyp_axel,
        "hyp_not": hyp_not,
        "confidence": float(confidence),
        "score": best,
        "band_scores": bands,
        "margin": float(margin),
        "boundary_dist": float(boundary_dist),
        "coverage": float(coverage),
        "peak_contrast": {
            "contrast": float(contrast),
            "competitor_rate": float(contrast_rate),
            "capped": contrast_capped,
        },
        "confidence_parts": {
            "fit": c_fit,
            "margin": c_margin,
            "boundary": c_bound,
            "coverage": c_cov,
        },
    }


def rescore(
    est: RotationEstimate,
    off_axel: float,
    off_other: float,
    params: RotationParams | None = None,
    flight_extension_s: float = 0.0,
) -> RotationEstimate:
    """Re-derive the called rotations of an existing estimate with other on-ice offsets
    (and optionally a flight time extended by flight_extension_s) without refitting the
    rate: the periodogram does not depend on the offsets. Used to fit the offsets.
    Failed estimates are returned unchanged."""
    params = params or RotationParams()
    if est.rotations_if_axel is None or "periodogram" not in est.diagnostics:
        return est
    rates, score = est.diagnostics["periodogram"]
    T = est.flight_s + flight_extension_s
    c = _called(
        rates,
        score,
        T,
        est.diagnostics["coverage"],
        est.jump_type,
        off_axel,
        off_other,
        params,
    )
    confidence = c["confidence"]
    diag = {
        **est.diagnostics,
        "band_scores": c["band_scores"],
        "margin": c["margin"],
        "boundary_dist": c["boundary_dist"],
        "confidence_parts": c["confidence_parts"],
        "peak_contrast": c["peak_contrast"],
        "offsets": {"axel": off_axel, "other": off_other},
        "flight_extension_s": flight_extension_s,
    }
    # R1 under the new offsets, from the stored jittered rate fits (no refit). Applied only
    # when the params ask for it and the estimate carries the jitter fits.
    stab = est.diagnostics.get("stability")
    if params.window_stability and stab is not None:
        verdict = _stability_verdict(
            stab,
            c["rotations"],
            est.jump_type,
            off_axel,
            off_other,
            params,
            flight_extension_s,
        )
        diag["stability"] = {**stab, **verdict}
        diag["confidence_before_stability"] = confidence
        if not verdict["stable"]:
            confidence = min(confidence, params.unstable_confidence_cap)
    return replace(
        est,
        rotations_est=c["total_est"],
        rotations=c["rotations"],
        rotations_if_axel=c["hyp_axel"],
        rotations_if_not_axel=c["hyp_not"],
        confidence=confidence,
        air_turns=float(est.rate_rev_s * T),
        diagnostics=diag,
    )


@dataclass(frozen=True)
class RotationLabel:
    """Gated, human-readable rotation call (see rotation_label)."""

    # "3Lz" (committed), "3/4Lz" (uncertain between the two digits, ascending; the order
    # says nothing about which is more likely) or "?Lz" (no estimate). Without a jump type
    # the suffix is empty ("3", "3/4") and an estimate without a digit gives "?".
    text: str
    committed: bool
    digit: int | None  # committed digit; None when uncertain or no estimate
    candidates: tuple[int, ...]  # (d,) committed, (lo, lo + 1) uncertain, () no estimate
    raw_digit: int | None  # ungated rounded digit (RotationEstimate.rotations)
    rotations_est: float  # raw total-turn estimate
    confidence: float


def rotation_label(
    est: RotationEstimate,
    jump_type: str | None = None,
    params: RotationParams | None = None,
    min_confidence: float | None = None,
) -> RotationLabel:
    """Gate a rotation estimate into a label.

    - confidence >= min_confidence (default params.label_min_confidence = 0.5): commit to
      the rounded digit, e.g. "3Lz", "2A".
    - otherwise: the two adjacent digits that bracket the estimate, "lo/hi" + type, e.g.
      "3/4Lz" or "2/3A". With f = rotations_est (- 0.5 for Axels), lo = floor(f) clipped
      to [min_rotations, max_rotations - 1], hi = lo + 1; the raw digit is always one of
      them. An f that is exactly an integer takes the pair above (3.0 -> "3/4").
    - failed estimate (no digit or non-finite estimate): "?" + type.

    jump_type is only a consistency check (the estimate's digit and confidence already
    depend on its own jump_type); a mismatch raises ValueError. If neither is known the
    estimate has no digit and the label is "?".
    """
    params = params or RotationParams()
    thr = params.label_min_confidence if min_confidence is None else min_confidence
    if jump_type is not None and est.jump_type is not None and jump_type != est.jump_type:
        raise ValueError(
            f"jump_type {jump_type!r} does not match the estimate's {est.jump_type!r}; "
            "re-run estimate_rotations with the right type"
        )
    if jump_type is not None and est.jump_type is None:
        raise ValueError(
            "the estimate was made without a jump type; re-run estimate_rotations with "
            f"jump_type={jump_type!r}"
        )
    jt = est.jump_type or ""
    raw = est.rotations
    conf = float(est.confidence)
    if raw is None or not np.isfinite(est.rotations_est):
        return RotationLabel(f"?{jt}", False, None, (), raw, est.rotations_est, conf)
    if conf >= thr:
        return RotationLabel(f"{raw}{jt}", True, raw, (raw,), raw, est.rotations_est, conf)
    f = est.rotations_est - (0.5 if jt == AXEL else 0.0)
    lo = int(
        np.clip(
            np.floor(f),
            params.min_rotations,
            max(params.max_rotations - 1, params.min_rotations),
        )
    )
    return RotationLabel(
        f"{lo}/{lo + 1}{jt}", False, None, (lo, lo + 1), raw, est.rotations_est, conf
    )


__all__ = [
    "DETECTOR",
    "TRUTH",
    "RotationEstimate",
    "RotationLabel",
    "RotationParams",
    "estimate_rotations",
    "peak_contrast",
    "rescore",
    "rotation_label",
    "round_digits",
    "turn_offsets",
]
