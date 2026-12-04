"""Jump detection: keypoint time series -> JumpEvents. Pure numpy/scipy, no video code."""

from jump_phys.detection.detector import compute_signals, detect_jumps
from jump_phys.detection.jump_type import (
    JUMP_TYPES,
    JumpTypeParams,
    JumpTypePrediction,
    jump_type_features,
    label_probabilities,
)
from jump_phys.detection.params import DetectionParams
from jump_phys.detection.rotation import (
    RotationEstimate,
    RotationLabel,
    RotationParams,
    estimate_rotations,
    rescore,
    rotation_label,
    round_digits,
    turn_offsets,
)

__all__ = [
    "JUMP_TYPES",
    "DetectionParams",
    "JumpTypeParams",
    "JumpTypePrediction",
    "RotationEstimate",
    "RotationLabel",
    "RotationParams",
    "compute_signals",
    "detect_jumps",
    "estimate_rotations",
    "jump_type_features",
    "label_probabilities",
    "rescore",
    "rotation_label",
    "round_digits",
    "turn_offsets",
]
