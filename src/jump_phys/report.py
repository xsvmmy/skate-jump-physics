"""Per-jump analysis report: detected jumps -> jump type, rotations and (later) call marks.

Chains the existing parts for one analysed video (see pipeline.analyze_video):

    detection events -> jump-type model (classify) -> rotation counter with that type
    (estimate_rotations, detector windows) -> gated labels -> elements ("3Lz+3T").

Pure: it takes a PipelineResult and a loaded JumpTypeModel; no video or file I/O here.

Call marks (q, <, <<, e, !) have no model yet; every report says so explicitly instead of
guessing them from the turn estimate (that estimate includes fitted on-ice offsets and is
not validated as an under-rotation measure).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from jump_phys.detection import (
    JumpTypeParams,
    JumpTypePrediction,
    RotationEstimate,
    RotationLabel,
    RotationParams,
    estimate_rotations,
    jump_type_features,
    rotation_label,
)
from jump_phys.detection.jump_type import combo_gaps
from jump_phys.models import JumpTypeModel, classify_features
from jump_phys.types import JumpEvent, PoseFrame

# A takeoff within this many seconds of the previous landing is reported as the next jump
# of the same combination. Display grouping only (the classifier uses its own gap features).
# From the tuning-stream labels (152 in-combo gaps, 481 gaps between elements): in-combo gaps
# have median 0.84 s, 99th percentile 1.82 s, max 2.0 s; separate elements are >= 8.5 s
# apart. 2.5 s leaves margin for detector windows being shorter than labelled ones.
COMBO_MAX_GAP_S = 2.5
# Below this |direction score| the rotation direction is not called.
MIN_DIRECTION_SCORE = 0.5
# Fraction of frames with a detected person below which a warning is added.
MIN_POSE_COVERAGE = 0.5
MIN_EFFECTIVE_FPS = 20.0

JUMP_NAMES = {
    "A": "Axel",
    "Lz": "Lutz",
    "F": "Flip",
    "Lo": "Loop",
    "S": "Salchow",
    "T": "Toe loop",
}

MODEL_SCOPE_NOTE = (
    "Models were trained on men's short programs from TV broadcasts (2010-2018), almost all "
    "counter-clockwise skaters. Other footage (phone video, women's, juniors, clockwise "
    "skaters) is outside what has been measured."
)
CALLS_NOTE = (
    "Call marks (q, <, <<, e, !) are not available yet: there is no validated model for them."
)


@dataclass(frozen=True)
class JumpReport:
    index: int  # 1-based, in time order
    event: JumpEvent
    jump_type: JumpTypePrediction
    rotation: RotationEstimate
    rotation_label: RotationLabel
    # "3Lz" when both type and rotations are committed; uncertain parts are written as
    # "3/4" (rotations) and "Lz?" (type, the most likely one), e.g. "3/4Lz?".
    element: str
    clockwise: bool | None  # None when the direction could not be called
    combo_id: int  # jumps with the same combo_id form one element ("3Lz+3T")
    calls: list[str] | None = None  # None = not modelled yet (never [] = "clean")
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class VideoReport:
    jumps: list[JumpReport]
    elements: list[str]  # one entry per combo group, e.g. ["3Lz+3T", "2A"]
    warnings: list[str]
    aspect_ratio: float
    effective_fps: float
    pose_coverage: float  # fraction of analysed frames with a detected person


def _digits(label: RotationLabel) -> str:
    if label.committed and label.digit is not None:
        return str(label.digit)
    if len(label.candidates) == 2:
        return f"{label.candidates[0]}/{label.candidates[1]}"
    return "?"


def element_text(pred: JumpTypePrediction, label: RotationLabel) -> str:
    """'3Lz' (both committed), '3/4Lz' (rotations uncertain), '3Lz?' (type uncertain:
    most likely type shown), '?Lz' (no rotation estimate)."""
    jt = pred.jump_type if pred.jump_type is not None else f"{pred.top}?"
    return f"{_digits(label)}{jt}"


def combo_groups(events: Sequence[JumpEvent], max_gap_s: float = COMBO_MAX_GAP_S) -> list[int]:
    """Group id per event (events in time order): a takeoff within max_gap_s of the previous
    landing joins the previous group."""
    ids: list[int] = []
    for i, ev in enumerate(events):
        if i and ev.takeoff_s - events[i - 1].landing_s <= max_gap_s:
            ids.append(ids[-1])
        else:
            ids.append(ids[-1] + 1 if ids else 0)
    return ids


def axel_split(pred: JumpTypePrediction, est: RotationEstimate) -> tuple[int, int, str] | None:
    """(digit if Axel, digit if not, the other type) when the type is uncertain between an
    Axel and a non-Axel jump AND the two readings give different digits (the Axel rule and
    the on-ice offsets differ), else None. E.g. 2.6 air turns: 2A or 3T."""
    if pred.jump_type is not None or "A" not in pred.candidates:
        return None
    others = [c for c in pred.candidates if c != "A"]
    d_a, d_n = est.rotations_if_axel, est.rotations_if_not_axel
    if not others or d_a is None or d_n is None or d_a == d_n:
        return None
    return d_a, d_n, others[0]


def analyze_jump(
    poses: Sequence[PoseFrame],
    event: JumpEvent,
    events: Sequence[JumpEvent],
    model: JumpTypeModel,
    *,
    aspect_ratio: float = 16 / 9,
    rotation_params: RotationParams | None = None,
) -> tuple[JumpTypePrediction, RotationEstimate, RotationLabel, bool | None]:
    """Type, rotation estimate (with that type, detector window), gated rotation label and
    rotation direction (True = clockwise) of one detected jump."""
    jparams: JumpTypeParams = dataclasses.replace(model.params, aspect_ratio=aspect_ratio)
    rparams = dataclasses.replace(rotation_params or RotationParams(), aspect_ratio=aspect_ratio)
    gaps = combo_gaps(events, event, jparams.combo_cap_s)
    feats = jump_type_features(
        poses,
        event.takeoff_s,
        event.landing_s,
        *gaps,
        params=jparams,
        rotation_params=rparams,
    )
    pred = classify_features([feats], model)[0]
    est = estimate_rotations(poses, event, pred.top, rparams, window_source="detector")
    label = rotation_label(est, pred.top, rparams)
    split = axel_split(pred, est)
    if split is not None:
        # The digit depends on which of the two types it is: never commit to one.
        d_a, d_n, other = split
        label = RotationLabel(
            f"{d_a}A/{d_n}{other}",
            False,
            None,
            tuple(sorted({d_a, d_n})),
            label.raw_digit,
            label.rotations_est,
            label.confidence,
        )
    dscore = feats.get("dir_score_abs", math.nan)
    clockwise = None
    if math.isfinite(dscore) and dscore >= MIN_DIRECTION_SCORE:
        clockwise = bool(feats.get("mirrored", 0.0) >= 0.5)
    return pred, est, label, clockwise


def build_report(
    poses: Sequence[PoseFrame],
    events: Sequence[JumpEvent],
    model: JumpTypeModel,
    *,
    aspect_ratio: float = 16 / 9,
    effective_fps: float | None = None,
    rotation_params: RotationParams | None = None,
) -> VideoReport:
    """Analyse every detected jump of one video."""
    events = sorted(events, key=lambda e: e.takeoff_s)
    n = len(poses)
    coverage = sum(1 for p in poses if p.keypoints) / n if n else 0.0
    groups = combo_groups(events)

    jumps: list[JumpReport] = []
    for i, ev in enumerate(events):
        pred, est, label, cw = analyze_jump(
            poses,
            ev,
            events,
            model,
            aspect_ratio=aspect_ratio,
            rotation_params=rotation_params,
        )
        notes = []
        if pred.jump_type is None:
            notes.append(
                f"Jump type uncertain between {pred.candidates[0]} and {pred.candidates[1]}."
            )
        split = axel_split(pred, est)
        if split is not None:
            d_a, d_n, other = split
            notes.append(
                f"Rotations depend on the type: {d_a} if it is an Axel, {d_n} if it is a "
                f"{JUMP_NAMES.get(other, other).lower()}."
            )
        elif not label.committed:
            if label.candidates:
                lo, hi = label.candidates
                notes.append(f"Rotation count uncertain between {lo} and {hi}.")
            else:
                why = est.diagnostics.get("failure", "not enough of the body visible in the air")
                notes.append(f"Rotations could not be estimated ({why}).")
        if cw:
            notes.append(
                "Clockwise rotation: the jump-type model saw almost no clockwise skaters, "
                "so the type is less reliable."
            )
        if i and groups[i] == groups[i - 1] and pred.top != "T":
            notes.append(
                "Second jump of a combination that is not a toe loop: the training data had "
                "only toe loops here, so treat the type with care."
            )
        jumps.append(
            JumpReport(
                index=i + 1,
                event=ev,
                jump_type=pred,
                rotation=est,
                rotation_label=label,
                element=(
                    f"{split[0]}A/{split[1]}{split[2]}?"
                    if split is not None
                    else element_text(pred, label)
                ),
                clockwise=cw,
                combo_id=groups[i],
                calls=None,
                notes=notes,
            )
        )

    elements: list[str] = []
    for g in dict.fromkeys(groups):
        elements.append("+".join(j.element for j in jumps if j.combo_id == g))

    warnings: list[str] = []
    if n == 0 or coverage == 0:
        warnings.append("No skater was found in the video.")
    elif coverage < MIN_POSE_COVERAGE:
        warnings.append(
            f"A skater was found in only {coverage:.0%} of frames; jumps may be missed."
        )
    if effective_fps is not None and effective_fps < MIN_EFFECTIVE_FPS:
        warnings.append(
            f"The video has {effective_fps:.0f} frames per second; below {MIN_EFFECTIVE_FPS:.0f} "
            "short jumps are often missed and rotations miscounted."
        )
    if n and not events:
        warnings.append("No jump was detected.")
    if aspect_ratio < 1.0:
        warnings.append(
            "Portrait video: the models were built on landscape TV footage, so results are "
            "less certain."
        )
    return VideoReport(
        jumps=jumps,
        elements=elements,
        warnings=warnings,
        aspect_ratio=aspect_ratio,
        effective_fps=float(effective_fps) if effective_fps is not None else math.nan,
        pose_coverage=coverage,
    )


def _num(x: float | None, nd: int = 3) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return round(float(x), nd)


def report_to_dict(report: VideoReport) -> dict:
    """JSON-safe dict for the upload page (NaN -> None)."""
    jumps = []
    for j in report.jumps:
        p, r, lab, ev = j.jump_type, j.rotation, j.rotation_label, j.event
        jumps.append(
            {
                "index": j.index,
                "element": j.element,
                "combo_id": j.combo_id,
                "takeoff_s": _num(ev.takeoff_s),
                "peak_s": _num(ev.peak_s),
                "landing_s": _num(ev.landing_s),
                "flight_s": _num(ev.landing_s - ev.takeoff_s),
                "detection_confidence": _num(ev.confidence),
                "height_torso": _num(ev.height_torso, 2),
                "jump_type": {
                    "label": p.label,
                    "committed": p.jump_type is not None,
                    "top": p.top,
                    "name": JUMP_NAMES.get(p.top, p.top),
                    "candidates": list(p.candidates),
                    "group": p.group,
                    "probabilities": {k: _num(v) for k, v in p.probabilities.items()},
                },
                "rotations": {
                    "label": lab.text,
                    "committed": lab.committed,
                    "digit": lab.digit,
                    "candidates": list(lab.candidates),
                    "raw_digit": lab.raw_digit,
                    "estimated_turns": _num(lab.rotations_est, 2),
                    "air_turns": _num(r.air_turns, 2),
                    "confidence": _num(lab.confidence),
                    "failure": r.diagnostics.get("failure"),
                },
                "clockwise": j.clockwise,
                "calls": j.calls,
                "notes": list(j.notes),
            }
        )
    return {
        "elements": list(report.elements),
        "jumps": jumps,
        "warnings": list(report.warnings),
        "notes": [MODEL_SCOPE_NOTE, CALLS_NOTE],
        "aspect_ratio": _num(report.aspect_ratio),
        "effective_fps": _num(report.effective_fps, 2),
        "pose_coverage": _num(report.pose_coverage),
    }


__all__ = [
    "CALLS_NOTE",
    "COMBO_MAX_GAP_S",
    "JUMP_NAMES",
    "MODEL_SCOPE_NOTE",
    "JumpReport",
    "VideoReport",
    "analyze_jump",
    "axel_split",
    "build_report",
    "combo_groups",
    "element_text",
    "report_to_dict",
]
