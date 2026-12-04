"""Smoke tests: the physics counter, the shipped model and the overlay renderer work together.

No MediaPipe and no real video: poses are synthetic (tests/rotation_synthetic.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rotation_synthetic import make_rotation_jump

from jump_phys.detection import estimate_rotations, rotation_label
from jump_phys.models import load_model
from jump_phys.report import build_report, report_to_dict

MODEL = ROOT / "models" / "jump_type_v2.pkl"


@pytest.mark.parametrize("rotations,jump_type", [(2, "A"), (3, "Lz"), (4, "T")])
def test_physics_counter_counts_synthetic_jumps(rotations, jump_type):
    j = make_rotation_jump(rotations, jump_type, seed=1)
    est = estimate_rotations(j.poses, j.event, jump_type, window_source="truth")
    assert est.rotations == rotations
    assert rotation_label(est, jump_type).text.endswith(jump_type)


def test_shipped_model_loads_and_reports():
    model = load_model(MODEL)
    j = make_rotation_jump(3, "Lz", seed=2)
    report = build_report(j.poses, [j.event], model)
    assert len(report.jumps) == 1
    jr = report.jumps[0]
    assert jr.jump_type.top in {"A", "Lz", "F", "Lo", "S", "T"}
    assert abs(sum(jr.jump_type.probabilities.values()) - 1) < 1e-6
    assert jr.calls is None
    json.dumps(report_to_dict(report), allow_nan=False)


def test_overlay_renders(tmp_path):
    from jump_phys.viz.physics_overlay import render_physics_video

    j = make_rotation_jump(3, "Lz", seed=3)
    n = max(p.index for p in j.poses) + 1
    video = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), j.fps, (320, 180))
    for _ in range(n):
        w.write(np.full((180, 320, 3), 40, np.uint8))
    w.release()
    report = build_report(j.poses, [j.event], load_model(MODEL))
    out = render_physics_video(video, j.poses, report, tmp_path / "out.mp4")
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= n - 1
    cap.release()
