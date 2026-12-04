# Model card: figure skating jump analysis (v0.1.0, pre-release)

## What it does

From a video of a figure skating jump it detects each jump and reports the jump type, the
number of rotations, and a confidence for each. It is an analysis aid, **not an official
judging tool**, and it does not produce ISU call marks (q, <, <<, e, !).

## Components

| Part | Kind | Trained on |
|---|---|---|
| Body points | MediaPipe Pose Landmarker (heavy), off the shelf | Google's data (not by us) |
| Jump detection | Rules over the hip trajectory, a few tuned thresholds | 5 TV broadcasts |
| Rotation count | Physics model (spin-rate fit), **no training**; 2 fitted on-ice offsets | 5 TV broadcasts (offsets only) |
| Jump type | Small classifier (gradient boosting + logistic regression, calibrated), file `models/jump_type_v2.pkl` | 589 jumps from 5 TV broadcasts |

## Where it has been measured

Men's short programs from 5 international TV broadcasts (2010–2018), 1080p at 25 fps, almost
all counter-clockwise skaters. Each broadcast was scored by a model tuned on the other four
(leave-one-broadcast-out), so the numbers below are on footage the settings were not fitted on.

| Output | Result |
|---|---|
| Jump found | about 97% of labelled jumps |
| Rotation count, all jumps | 84.9% correct |
| Rotation count, when confident (default) | committed on 72.6% of jumps, 94.3% of those correct |
| Rotation count, `--cautious` | committed on 44.5% of jumps, 96.9% of those correct |
| "4" (quad) calls | 63 of 63 correct |
| "2" calls | weakest: about 65% correct |
| Jump type | 92.7% correct |

## Not yet measured (use with care)

- Women's and junior skating (evaluation in progress)
- Phone video, practice sessions, slow-motion replays, portrait video
- Clockwise skaters (the jump-type model saw almost none)
- Frame rates other than 25 fps
- Second jumps of combinations that are not toe loops (training data had only toe loops there)

## Known failure modes

- Two spin rates fitting almost equally well can give one rotation too few on fast jumps
  (seen on a 3A filmed at 24 fps). `--cautious` makes the model say "2 or 3" instead.
- Jumps where the skater is small, blurred or partly hidden.
- Cutaways and replays in broadcast footage can create or hide jumps.

## Requirements and cost

CPU only (no GPU), about 400 MB of libraries plus a 30 MB pose model, runs offline. On an
Apple M5 at deliberately low priority (one core), a 5–6 s clip took 15–23 s.

## Data and privacy

The model files contain no video. Your videos and results stay on your computer.

## Files

`models/jump_type_v2.pkl` is a pickle: only load model files from a source you trust. It needs
scikit-learn 1.9.1 exactly; loading refuses other versions.
