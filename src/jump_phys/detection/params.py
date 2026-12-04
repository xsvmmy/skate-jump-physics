"""Tunable parameters for jump detection.

All time thresholds are in seconds and all spatial thresholds are in *torso lengths*
(distance from shoulder midpoint to hip midpoint), so they are independent of FPS, image
resolution and camera zoom.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionParams:
    # --- Keypoint names (MediaPipe Pose naming) ---------------------------------------------
    left_shoulder: str = "left_shoulder"
    right_shoulder: str = "right_shoulder"
    left_hip: str = "left_hip"
    right_hip: str = "right_hip"
    left_ankle: str = "left_ankle"
    right_ankle: str = "right_ankle"

    # --- Body-scale normalization ------------------------------------------------------------
    # True: divide all vertical signals by the measured torso length, so thresholds hold under
    # zoom and for skaters of any on-screen size. False: divide by the constant raw_scale
    # instead (for A/B comparison); every "_torso" threshold then means "x raw_scale".
    normalize_by_torso: bool = True
    # Image-height fraction standing in for one torso in raw mode: a 1.7 m skater filling ~25%
    # of a broadcast frame has a 0.5 m torso ~ 0.075 frame heights; equals the synthetic
    # generator's torso at zoom 1 (skater_scale 0.15/m * 0.5 m).
    raw_scale: float = 0.075

    # --- Input cleaning ----------------------------------------------------------------------
    # Below this, MediaPipe keypoints are usually guessed (occluded / off-frame) and jitter a lot.
    min_visibility: float = 0.5
    # Image width / height. x and y are normalized separately, so torso length needs this to be
    # a true distance; 16:9 is the broadcast standard.
    aspect_ratio: float = 16 / 9

    # --- Gaps and segmentation ---------------------------------------------------------------
    # Missing stretches up to this long are linearly interpolated: < 1/2 of the shortest
    # flight, so a filled gap cannot fabricate or erase a whole jump.
    max_gap_s: float = 0.12
    # Longer gaps (or cutaways) split the series; shorter pieces can't hold a jump plus enough
    # context for the rolling baseline.
    min_segment_s: float = 1.0

    # --- Scene cuts (broadcast cuts, replays) -----------------------------------------------
    # Split segments at detected cuts so a one-frame jump in position/scale can't look like a
    # jump or corrupt the baseline.
    split_on_cuts: bool = True
    # Torso-length change across a boundary counted as a cut: real zoom at <=0.5/s changes
    # scale by ~10% per 0.2 s; a cut between shots usually changes it by 1.5x or more.
    cut_scale_change: float = 0.35
    # Before/after median window: 6 frames at 30 fps, enough to beat the ~25%/frame torso
    # jitter of a small (~8 px torso) skater.
    cut_window_s: float = 0.2
    # Hip displacement (between before/after medians) that can be a cut: above a takeoff's
    # hip motion over the window (~6 torso/s * 0.2 s = 1.2)...
    cut_min_step_torso: float = 1.5
    # ...and only if it is also faster than any real image motion: 25 torso/s ~ 12 m/s, above
    # skating speed even before the camera follows.
    cut_max_speed_torso_s: float = 25.0
    # Cut cues must also exceed this many noise sigmas of a before/after median difference:
    # 4 sigma keeps false splits rare (~1e-4 per boundary) even for very jittery keypoints.
    cut_noise_sigmas: float = 4.0

    # --- Sampling ----------------------------------------------------------------------------
    # Below this frame rate a 0.4 s flight has fewer than 8 samples and edge times are quantized
    # by +/-25 ms or worse; detection still runs but a warning is issued.
    min_effective_fps: float = 20.0

    # --- Smoothing / baselines ---------------------------------------------------------------
    # Savitzky-Golay window: ~1/4 of a short flight, removes keypoint jitter but keeps the
    # sharp takeoff/landing corners.
    smooth_window_s: float = 0.15
    # Savitzky-Golay polynomial order: 2 fits a ballistic parabola exactly.
    smooth_polyorder: int = 2
    # Never smooth over more than this: at low fps the minimum Savitzky-Golay window (5 samples)
    # would span most of a short flight, so smoothing is skipped instead (0.33 s = 5 @ 15 fps).
    max_smooth_window_s: float = 0.35
    # Pass-1 rolling-median window for the "ground" baseline of hip/ankle y. Must be > 2x the
    # airborne time it may contain (combos ~1.5 s) so the median ignores the jump.
    baseline_window_s: float = 3.0
    # Pass 2: samples whose pass-1 hip elevation exceeds this (torso units) are masked as
    # "possibly a jump", together with baseline_mask_pad_s on either side (takeoff crouch,
    # landing absorption), and the baseline is re-interpolated through the mask.
    baseline_mask_level_torso: float = 0.15
    baseline_mask_pad_s: float = 0.4
    # Pass-2 smoothing window of the masked baseline: short enough to follow broadcast camera
    # tilt/zoom changes (~1 s), long enough not to follow body bobbing while gliding.
    baseline_smooth_s: float = 1.0
    # Number of mask-and-reinterpolate passes. 1 suffices on synthetic data; a 2nd pass
    # re-derives the mask from the improved baseline (no measurable gain so far).
    baseline_iterations: int = 1
    # Rolling-median window for torso length (body scale): long enough to ignore bending at
    # takeoff/landing, short enough to follow zoom.
    torso_window_s: float = 1.0

    # --- Candidate detection (hip elevation, torso units) ------------------------------------
    # Minimum hip rise above baseline. A 0.3 s ballistic flight lifts the COM ~0.11 m;
    # with torso ~0.5 m and hip extension at takeoff that is >= ~0.3 torso.
    min_rise_torso: float = 0.3
    # Required peak prominence; slightly below min_rise so combo jumps separated by a short
    # crouch are not merged.
    min_prominence_torso: float = 0.25
    # Two jump peaks closer than this are the same jump (shortest real combo spacing ~0.6 s).
    min_peak_separation_s: float = 0.35

    # --- Takeoff / landing localisation ------------------------------------------------------
    # Ankle must rise / fall at least this fast (torso lengths per second) at the edges. A
    # 0.25 s flight leaves the ice at g*T/2 ~ 1.2 m/s ~ 2.4 torso/s; camera drift is < 1.
    min_takeoff_speed_torso_s: float = 1.5
    # The coarse edge (fastest ankle rise/fall) lags the true edge by up to half the smoothing
    # window; the changepoint fit searches this far either side of it.
    edge_search_s: float = 0.15
    # Data used by the changepoint fit on each side of the search range: enough ice/air samples
    # for a line and a parabola even at 25 fps, short enough to stay within one jump.
    edge_fit_window_s: float = 0.25
    # Minimum valid ankle data on each side of a candidate edge in the changepoint fit
    # (3 frames at 30 fps); below this the coarse edge is used with a penalty.
    edge_min_side_s: float = 0.1
    # Fraction of samples on one side of the peak (takeoff or landing side) that need visible
    # ankles to use them; lower coverage switches that edge to the hip fallback. 0.5 tolerates
    # feet blurring out for most of the airborne half while the ice part stays visible.
    ankle_min_coverage: float = 0.5
    # Report the peak at the takeoff/landing midpoint (exact for a ballistic flight) when both
    # edges came from the ankle changepoint fit; it is less sensitive to camera tilt than the
    # hip-parabola vertex, which is used otherwise.
    peak_from_edges: bool = True
    # Hip-only fallback (ankles missing): takeoff/landing where the hip parabola crosses this
    # elevation; the hip is already raised ~0.1-0.2 torso by leg extension at takeoff.
    hip_edge_level_torso: float = 0.15

    # --- Plausibility gates ------------------------------------------------------------------
    # Shortest flight kept: half-rotation hops are ~0.25 s; anything shorter is noise.
    min_flight_s: float = 0.25
    # Longest flight kept: quads are ~0.75-0.9 s; longer means slow-motion replay or a lift.
    max_flight_s: float = 1.2
    # Events below this confidence are dropped.
    min_confidence: float = 0.2

    # --- Confidence model --------------------------------------------------------------------
    # Standard gravity, used to check that the hip parabola is ballistic.
    gravity_m_s2: float = 9.81
    # Plausible adult torso (shoulder-mid to hip-mid) length range in metres; the torso length
    # implied by the fitted parabola's curvature should fall inside it for a real-time jump.
    torso_m_range: tuple[float, float] = (0.35, 0.75)
    # Peak-to-noise ratio at which the amplitude component of confidence saturates at 1.
    snr_full: float = 8.0
    # Confidence multiplier when takeoff/landing came from the hip fallback, not the ankles.
    hip_fallback_penalty: float = 0.7
    # Confidence multiplier when the changepoint fit failed and the coarse edge was used.
    unrefined_edge_penalty: float = 0.8

    # --- Rotation evidence (see air_rotation.py) ----------------------------------------
    # Verify candidates by in-air rotation and add rotation-burst candidates. Broadcast
    # cameras follow the skater vertically, so image height alone gives inverted
    # (landing -> next takeoff) events and confident footwork-hop false positives.
    use_rotation: bool = True
    # Rotation fit keypoint visibility: in the air MediaPipe lowers visibility for blurred
    # limbs, but shoulder/hip positions are still usable (rotation.py uses 0.3 too).
    rotation_min_visibility: float = 0.3
    # Sliding window for the rotation-rate scan: 9 frames at 25 fps, enough for the 6-frame
    # sinusoid fit, and shorter than the shortest multi-rotation flight (~0.45 s).
    rotation_window_s: float = 0.36
    # Minimum swing of the shoulder-line length within a window, in torso lengths, for its
    # rate to count (air_rotation._swing). Real flights (tuning set): 1st percentile 0.32,
    # median 0.51; a steady or edge-on body shows only jitter (~0.05-0.2).
    rotation_min_swing: float = 0.3
    # Same gate for the whole-flight verification of a candidate (more samples -> steadier
    # swing estimate, so it can sit lower): the lowest real flight seen was 0.28 (a 2T in a
    # combination); the scan keeps rotation_min_swing so jitter doesn't fake spin context.
    rotation_verify_min_swing: float = 0.25
    # The swing bar is raised to this many x the local shoulder-length jitter (robust sigma
    # of second differences, torso units): the p10-p90 range of pure jitter in a 9-frame
    # window is ~2.6 sigma, its maximum over a whole clip ~4-5 sigma. Real 1080p broadcast
    # jitter is ~0.02 torso (bar stays 0.3); noisy synthetic skaters reach 0.07-0.17.
    rotation_swing_noise_factor: float = 0.0
    # Rolling window for that jitter estimate: long enough for a robust median, short enough
    # to follow zoom changes between shots.
    rotation_noise_window_s: float = 2.0
    # Grey-closing length bridging single-window aliasing dropouts mid-flight (3 frames @25).
    rotation_close_s: float = 0.12
    # Window rate that starts a burst: doubles and up turn at >= 3 rev/s in the air; hops,
    # turns and glides read <= ~1.5 rev/s (tuning set: 90% of hop/inverted false detections
    # <= 1.4 rev/s, true flights 3.4-4.9).
    rotation_burst_rate_rev_s: float = 3.0
    # Reliability check: more rotation bursts per second than this (over the whole input)
    # means the short-window fit is firing on jitter, so rotation evidence is ignored and the
    # vertical detections are returned as they are. Real broadcast programs: 0.10-0.16/s
    # (jumps, spin fragments); jitter-dominated synthetic clips: 0.8-1.4/s.
    rotation_max_burst_rate_hz: float = 0.5
    # Shortest burst that counts as a flight in the spin-context mask (3 frames @25 fps):
    # shorter ones are fit glitches.
    rotation_burst_min_s: float = 0.12
    # Shortest burst that becomes a candidate on its own (no vertical event): 5 frames @25
    # fps. True flights keep >= 3 rev/s for 0.4-0.6 s of window centres (tuning-set median
    # 0.48 s); isolated 0.1-0.2 s bursts were turns and spin fragments.
    rotation_only_min_burst_s: float = 0.2
    # Takeoff = burst start - lead, landing = burst end + lag. The centred window reaches full
    # rate only once it is mostly airborne; median offsets on the tuning set were +0.08 s at
    # takeoff and -0.08 s at landing.
    rotation_edge_lead_s: float = 0.08
    rotation_edge_lag_s: float = 0.08
    # A flight must rotate at least this fast over its whole window: below a double's ~3 rev/s
    # with margin, above hops/inverted on-ice stretches (~1-1.5). Popped singles (~1.3 rev/s
    # over the flight) are lost: they are rare in senior programs.
    min_air_rotation_rev_s: float = 2.5
    # Verification also runs the swap-repair rotation fit and takes the higher rate (the
    # line-only fit can lock onto half the true rate). ~0.25 s per candidate.
    rotation_verify_swap_repair: bool = True
    # Rate above min_air_rotation_rev_s at which the rotation part of confidence saturates.
    rotation_full_margin_rev_s: float = 1.5
    # Spin test: context seconds each side, rate counted as "spinning", and the maximum
    # spinning fraction of the context. Spins rotate for seconds at 1.8-5 rev/s; true jumps'
    # context was <= 0.30 spinning on the tuning set (a combo partner adds ~0.2).
    spin_context_s: float = 1.5
    spin_rate_rev_s: float = 1.8
    max_spin_fraction: float = 0.35
    # Vertical-evidence score given to rotation-only candidates (no vertical event) in the
    # confidence blend: rotation alone is strong evidence but the edges are coarser.
    rotation_only_vertical_score: float = 0.8
    # Ranking bonus for vertical candidates so their ankle-fit edges win on overlap.
    vertical_preference: float = 1.0
    # Accepted flights may overlap by at most this much (combo jumps are >= 0.7 s apart).
    max_overlap_s: float = 0.1
    # ...and their midpoints must be at least this far apart: two jumps of a combination are
    # >= ~1.2 s apart midpoint to midpoint (0.5 s flight + 0.7 s on the ice), while a
    # vertical event and a rotation burst describing the same jump can barely overlap.
    min_flight_separation_s: float = 0.7
    # Confidence multiplier for vertical candidates whose rotation can't be measured
    # (shoulders not visible): kept, but not verified.
    unmeasured_rotation_penalty: float = 0.6
    # A rotation-only candidate must also lift the hips: hip-midpoint rise (torso lengths) of
    # the highest frame in its window over the median of the hip in the hip_rise_context_s
    # before and after it. On-ice turns / twizzles / spins rotate just as fast but keep the hip
    # level (<= 0.12 on real broadcast); real jumps, even camera-followed, show >= ~0.25.
    rotation_only_min_hip_rise_torso: float = 0.2
    # Context each side of the window for the hip-rise baseline: long enough to reach the
    # glide before takeoff / after landing, short enough that camera tilt hasn't moved much.
    hip_rise_context_s: float = 0.4
    # ...except within combo_gap_s of another supported jump (landing -> takeoff): in a
    # combination the camera is still re-centring from the first jump, which cancels the
    # second jump's image-space rise (on-ice gap between combination jumps is ~0.7-1.0 s).
    combo_gap_s: float = 1.2

    # --- Height reporting --------------------------------------------------------------------
    # Frame height in pixels. If None, height_px is always None (inputs are normalized).
    image_height_px: int | None = None
    # height_px is reported only if torso length (i.e. zoom) changes less than this fraction
    # during the flight; otherwise pixel height is not comparable to anything.
    max_zoom_change: float = 0.1
