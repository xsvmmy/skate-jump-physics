#!/usr/bin/env python
"""Analyse every video in videos/: jump type, rotations and confidence for each jump.

    python analyze.py                 # all videos in videos/, results in outputs/
    python analyze.py videos/my.mp4   # one file
    python analyze.py --cautious      # stricter rotation counts (fewer but safer answers)
    python analyze.py --no-video      # skip the overlay video (faster)
    python analyze.py --fast          # use the machine normally instead of running lightly

For each video it writes outputs/<name>.json (all numbers) and outputs/<name>_overlay.mp4
(the video with the body points the model uses, a spin gauge and the result), and prints a
summary. Already-analysed videos are skipped unless --force.

By default it runs lightly (one core, background priority on macOS) so the computer stays
cool and usable; analysis then takes roughly 3-5x the clip length. --fast removes that.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
MAX_ANALYSIS_S = 180.0
# Quiet MediaPipe/TFLite logging (must be set before it is imported).
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

LIGHT_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
_LIGHT_FLAG = "JUMP_PHYS_LIGHT"


def run_lightly() -> None:
    """Re-run this script single-threaded at background priority (once)."""
    if os.environ.get(_LIGHT_FLAG) == "1":
        return
    env = {**os.environ, **LIGHT_ENV, _LIGHT_FLAG: "1"}
    cmd = [sys.executable, *sys.argv]
    if shutil.which("nice"):
        cmd = ["nice", "-n", "15", *cmd]
    if sys.platform == "darwin" and shutil.which("taskpolicy"):
        cmd = ["taskpolicy", "-b", *cmd]
    os.execvpe(cmd[0], cmd, env)


def find_videos(paths: list[str]) -> list[Path]:
    if not paths:
        paths = [str(ROOT / "videos")]
    out: list[Path] = []
    for p in map(Path, paths):
        files = sorted(p.iterdir()) if p.is_dir() else [p]
        out += [
            f
            for f in files
            if f.is_file() and f.suffix.lower() in VIDEO_EXT and not f.name.startswith(".")
        ]
    return out


def analyze_one(video: Path, out_dir: Path, model, args) -> dict:
    from jump_phys.detection import RotationParams
    from jump_phys.io import get_video_info
    from jump_phys.pipeline import analyze_video, timestamp_mode
    from jump_phys.report import CALLS_NOTE, MODEL_SCOPE_NOTE, build_report, report_to_dict

    info = get_video_info(video)
    mode = timestamp_mode(video, info.fps)
    t0 = time.monotonic()
    last = [0.0]

    def progress(n: int) -> None:
        now = time.monotonic()
        if now - last[0] > 2:
            last[0] = now
            total = info.frame_count or "?"
            print(f"\r    pose: frame {n}/{total}", end="", flush=True)

    result = analyze_video(video, progress=progress, end_s=MAX_ANALYSIS_S, timestamps=mode)
    followed = False
    if not result.jumps:
        # The whole-frame tracker can lock onto the wrong thing (e.g. something in the
        # background before the skater enters a wide phone shot). Look again, finding the
        # skater first and following them. Only used as a fallback: the models were tuned on
        # whole-frame poses, which work best when they find the jump.
        from jump_phys.pose import MediaPipePoseEstimator

        print("\r    no jump found; looking again, following the skater", end="", flush=True)
        with MediaPipePoseEstimator(follow_skater=True) as est:
            retry = analyze_video(
                video, estimator=est, progress=progress, end_s=MAX_ANALYSIS_S, timestamps=mode
            )
        if retry.jumps:
            result, followed = retry, True
    print("\r" + " " * 60 + "\r", end="")
    aspect = info.width / info.height if info.width and info.height else 16 / 9
    report = build_report(
        result.poses,
        result.jumps,
        model,
        aspect_ratio=aspect,
        effective_fps=info.fps or None,
        rotation_params=RotationParams(window_stability=True) if args.cautious else None,
    )
    out = report_to_dict(report)
    if mode == "container":
        out["warnings"].append("Variable frame rate video: the video's own frame times were used.")
    if followed:
        out["warnings"].append(
            "Found only by following the skater (the whole-frame tracker missed the jump); "
            "results are less certain."
        )
    out["pose_mode"] = "follow_skater" if followed else "whole_frame"
    if info.duration_s <= 0 or info.duration_s > MAX_ANALYSIS_S:
        out["warnings"].append(f"Only the first {MAX_ANALYSIS_S:.0f} s were analysed.")
    out.update(
        video=video.name,
        video_info={
            "fps": round(info.fps, 3),
            "width": info.width,
            "height": info.height,
            "duration_s": round(info.duration_s, 2),
        },
        cautious=args.cautious,
        notes=[MODEL_SCOPE_NOTE, CALLS_NOTE],
        analysis_s=round(time.monotonic() - t0, 1),
    )
    (out_dir / f"{video.stem}.json").write_text(json.dumps(out, indent=2))
    if not args.no_video:
        from jump_phys.viz.physics_overlay import render_physics_video

        render_physics_video(
            video,
            result.poses,
            report,
            out_dir / f"{video.stem}_overlay.mp4",
            timestamps=mode,
            end_s=MAX_ANALYSIS_S,
        )
    out["analysis_s"] = round(time.monotonic() - t0, 1)
    return out


def print_summary(name: str, r: dict) -> None:
    print(f"\n{name}  ({r['analysis_s']:.0f} s)")
    for w in r["warnings"]:
        print(f"  ! {w}")
    if not r["jumps"]:
        print("  no jump detected")
        return
    print(f"  elements: {', '.join(r['elements'])}")
    for j in r["jumps"]:
        jt, rot = j["jump_type"], j["rotations"]
        p = jt["probabilities"].get(jt["top"]) or 0.0
        if jt["committed"]:
            tline = f"{jt['name']} ({p:.0%})"
        else:
            a, b = jt["candidates"]
            tline = f"{a} or {b}? ({jt['probabilities'][a]:.0%} / {jt['probabilities'][b]:.0%})"
        if rot["committed"]:
            rline = f"{rot['digit']} (confidence {rot['confidence']:.0%})"
        elif rot["candidates"]:
            rline = f"{rot['candidates'][0]} or {rot['candidates'][1]} (unsure, {rot['confidence']:.0%})"
        else:
            rline = "could not estimate"
        print(
            f"  jump {j['index']} at {j['takeoff_s']:.2f}s: {j['element']:<8} "
            f"type {tline:<28} rotations {rline}"
        )
        for n in j["notes"]:
            print(f"      - {n}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("videos", nargs="*", help="files or folders (default: videos/)")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--model", default=str(ROOT / "models" / "jump_type_v2.pkl"))
    ap.add_argument("--cautious", action="store_true", help="stricter rotation counts")
    ap.add_argument("--no-video", action="store_true", help="skip the overlay video")
    ap.add_argument("--force", action="store_true", help="re-analyse finished videos")
    ap.add_argument("--fast", action="store_true", help="don't run at low priority")
    args = ap.parse_args(argv)
    if not args.fast:
        run_lightly()

    import warnings

    # Frame-rate and container notes are handled and reported per video instead.
    warnings.filterwarnings("ignore", category=UserWarning)
    sys.path.insert(0, str(ROOT / "src"))
    from jump_phys.models import load_model

    videos = find_videos(args.videos)
    if not videos:
        print("No videos found. Put .mp4/.mov files in videos/ and run again.")
        return 1
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model)
    failed = 0
    for v in videos:
        done = out_dir / f"{v.stem}.json"
        if done.exists() and not args.force and done.stat().st_mtime >= v.stat().st_mtime:
            print_summary(v.name + " (cached)", json.loads(done.read_text()))
            continue
        print(f"\nAnalysing {v.name} ...", flush=True)
        try:
            print_summary(v.name, analyze_one(v, out_dir, model, args))
        except Exception as exc:  # noqa: BLE001 -- report and go on with the next video
            failed += 1
            print(f"  FAILED: {type(exc).__name__}: {exc}")
    print(f"\nResults in {out_dir}/")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
