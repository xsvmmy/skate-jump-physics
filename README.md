# Figure skating jump analysis (physics model demo)

Put a video of a figure skating jump in `videos/`, run one command, and get for each jump:

- **jump type** (Axel, Lutz, Flip, Loop, Salchow, Toe loop) with its probability
- **number of rotations** with a confidence, e.g. `3Lz`, or `3/4Lz` when it can't tell 3 from 4
- an **overlay video** showing what the model sees: the body points it tracks, the shoulder and
  hip lines it measures, a gauge spinning at the measured rate, and the result

Everything runs locally on a normal laptop CPU. No GPU, no internet after the first run, no cost.

## Setup (once)

Needs Python 3.11 or newer.

```bash
cd jump_phys_model_demo
python3 -m venv .venv
.venv/bin/pip install -e .
```

The first analysis downloads the MediaPipe pose model (~30 MB) into `models/`.
`ffmpeg` is optional; with it the overlay video is saved as H.264 so it plays everywhere.

## Use

1. Copy your clips into `videos/` (`.mp4`, `.mov`, `.m4v`, `.avi`, `.mkv`, `.webm`).
2. Run:

```bash
.venv/bin/python analyze.py
```

Example output:

```
Analysing example.mp4 ...

example.mp4  (23 s)
  elements: 2A
  jump 1 at 3.63s: 2A       type Axel (100%)               rotations 2 (confidence 95%)
```

Results are in `outputs/`:

- `<name>_overlay.mp4`: the video with the model's view drawn on it
- `<name>.json`: all numbers (times, probabilities, estimated turns, notes)

Options:

| Option | Effect |
|---|---|
| `--cautious` | Stricter rotation counts: only commits to a number if it doesn't change when takeoff/landing move by one frame. Fewer confident answers, fewer wrong ones. |
| `--no-video` | Skip the overlay video (faster) |
| `--force` | Re-analyse videos that already have results |
| `--fast` | Use the computer normally. By default it runs lightly (one core, low priority) so the laptop stays cool; that takes roughly 3–5× the clip length. |

## Reading the result

- `3Lz`: confident in both type and rotations.
- `3/4Lz`: type confident, rotations uncertain between 3 and 4.
- `3Lz?`: rotations confident, type uncertain (Lutz is the most likely).
- `2A/3T?`: it can't tell an Axel from a toe loop, and the rotation count depends on which.
- `+` joins the jumps of a combination (`3Lz+3T`).

Call marks (`q`, `<`, `<<`, `e`, `!`) are **not** available yet.

## Best results

- A short clip (5–30 s) with the whole skater visible from takeoff to landing.
- 25 fps or more; 50–60 fps is better. Slow-motion replays and cutaways confuse it.
- Landscape video. Portrait and phone footage work but are less tested.

## How it works

1. **Body points:** MediaPipe finds 33 body points in every frame.
2. **Jump detection:** the hips rising and falling against the skater's own size marks the
   takeoff and landing.
3. **Rotations (physics, no training):** in the air a skater spins at an almost constant rate.
   Seen from the side, the shoulder and hip lines look widest twice per turn, whichever way
   the pose model labels left and right. The model fits one spin rate to the whole flight
   (a multi-band Lomb–Scargle periodogram), uses the head direction to tell the turn
   direction and to avoid aliasing, multiplies rate × flight time, and adds the small amount
   of rotation done on the ice at takeoff and landing.
4. **Jump type (learned):** a small classifier on the take-off preparation (edges, turns,
   toe pick) seen in the body points.
5. **Confidence:** each answer is committed only when its confidence is at least 50%;
   otherwise both candidates are shown.

See [PHYSICS.md](PHYSICS.md) for a detailed walk-through of how jumps and rotations are
detected, and [MODEL_CARD.md](MODEL_CARD.md) for where it has been tested and how accurate it
is.

## Tests

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```
