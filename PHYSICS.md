# How the physics model works

This document explains how the analysis turns a video into answers like `3Lz+2T`: how it
finds each jump, how it counts the rotations, and how it decides the jump type. It is written
for people who want to understand, check or extend the method. For setup and usage see
[README.md](README.md); for measured accuracy see [MODEL_CARD.md](MODEL_CARD.md).

Two of the three stages are physics rather than machine learning:

| Stage | Question | Method | Trained? |
|---|---|---|---|
| 1. Jump detection | When did the skater leave the ice and land? | Ballistic flight of the hips and ankles, checked by in-air spin rate | Rules; a few thresholds tuned |
| 2. Rotation count | How many turns in the air? | Spin-rate fit of how body lines foreshorten as the skater turns | No training; two offsets fitted |
| 3. Jump type | Axel, Lutz, Flip, Loop, Salchow or Toe loop? | Classifier over pose features from before, during and after the jump | Yes, 589 jumps |

```
video ──► pose (33 body points per frame) ──► 1. detect jumps ──► 3. jump type ──► 2. rotations ──► "3Lz+2T"
                                                     │                 ▲      │            ▲
                                                     └── takeoff, ─────┘      └── type ────┘
                                                         landing                 (Axel rule)
```

Stage 3 runs before stage 2 in the code because the rotation digit depends on the type: an
Axel has an extra half turn (see [Axel rule](#45-from-air-turns-to-the-called-digit)).

---

## 1. Conventions

- **Coordinates.** The pose model gives each body point as `(x, y, visibility)`, with x and y
  as fractions of the frame width and height (y points down) and visibility from 0 to 1.
  Wherever a true distance is needed, x is multiplied by the aspect ratio (16/9 for
  broadcast) so that x and y share a unit.
- **Torso lengths.** All spatial thresholds are in *torso lengths* (shoulder midpoint to hip
  midpoint), so they hold at any zoom, resolution or skater size. A torso is about 0.5 m.
- **Seconds, not frames.** All time thresholds are in seconds, so they hold at any frame rate.
  Variable-frame-rate phone video uses the container's own timestamps.
- **Parameters.** Every number quoted below is a field with a comment explaining it:
  `DetectionParams` in [params.py](src/jump_phys/detection/params.py) and `RotationParams` and
  `JumpTypeParams` at the top of [rotation.py](src/jump_phys/detection/rotation.py) and
  [jump_type.py](src/jump_phys/detection/jump_type.py).

---

## 2. Body points (pose)

[mediapipe_estimator.py](src/jump_phys/pose/mediapipe_estimator.py)

Each frame goes through Google's MediaPipe Pose Landmarker (the "heavy" model, used as is),
which returns 33 body points for one person. It runs in video mode, so it tracks the person
from frame to frame rather than searching each frame from scratch.

The physics only needs a few of these points: **shoulders, hips, ankles, nose and ears**. The
jump-type classifier also uses knees, wrists, heels and toes.

**Fallback: following the skater.** The tracker keeps the first person it finds. In a wide
phone shot where the skater enters late, it can lock onto something else (a shape in the
rafters, a person in the background) and never let go. So when the normal pass finds no
jump, the video is analysed again in *follow-the-skater* mode:

1. Search the whole frame for up to 4 people. Accept only someone whose core joints (nose,
   shoulders, hips, knees, ankles) are seen with average visibility ≥ 0.6, preferring the
   clearest and largest person.
2. Follow them in a square crop about 2× their size, re-centred smoothly every frame.
3. If they are lost (core visibility < 0.3) for more than 0.25 s, search the whole frame
   again.

This is only a fallback because the models were tuned on whole-frame poses; using the crop
everywhere changed some correct broadcast results. Results found this way carry a warning.

---

## 3. Jump detection

[detector.py](src/jump_phys/detection/detector.py),
[signals.py](src/jump_phys/detection/signals.py),
[air_rotation.py](src/jump_phys/detection/air_rotation.py)

### 3.1 The idea

In the air, the skater's centre of mass follows a **ballistic parabola**: it rises and falls
under gravity alone. The hips are close to the centre of mass, and the lower ankle shows
exactly when the blade leaves and meets the ice. So the detector looks for a parabola-shaped
rise of the hips, then places takeoff and landing on the ankles.

The difficulty is the camera. Broadcast cameras pan, tilt and zoom to follow the skater, so
"up in the image" is not "up on the ice". Most of the detector is about removing camera
motion.

### 3.2 Cleaning the signals

1. **Per-frame values.** Hip midpoint, shoulder midpoint and the y of the *lower* ankle (the
   one nearest the ice). Points with visibility < 0.5 count as missing.
2. **Segments.** Gaps up to 0.12 s are interpolated; that is less than half the shortest
   flight, so filling a gap can't create or erase a jump. Longer gaps split the video into
   separate segments.
3. **Scene cuts.** A sudden jump in body size (> 35%) or position (faster than any real
   skating, 25 torso/s) between short before/after windows is treated as a broadcast cut, and
   the segment is split there.
4. **Smoothing.** A Savitzky–Golay filter (0.15 s, quadratic). Quadratic because it fits a
   parabola exactly, so it removes jitter without blunting the flight.

### 3.3 Elevation above the ice

For the hips and the lower ankle:

$$e(t) = \frac{\text{baseline}(t) - y_{\text{smooth}}(t)}{\text{torso}(t)}$$

- **torso(t)** is a 1 s rolling median of torso length: the body scale, which follows zoom
  but ignores bending at takeoff and landing.
- **baseline(t)** is where the body would be with no jump. It is built in two passes. First,
  a 3 s rolling median, long enough to ignore a jump or even a combination. Then the samples
  that look elevated (> 0.15 torso, plus 0.4 s either side for the crouch and landing) are
  masked, and the baseline is re-interpolated through the gap and smoothed over 1 s. The
  result follows slow camera tilt but not the jumps.

### 3.4 Candidates, takeoff and landing

1. **Candidates** are peaks of hip elevation that rise ≥ 0.3 torso, stand out by ≥ 0.25
   torso, and are ≥ 0.35 s apart. (A 0.3 s flight lifts the centre of mass about 11 cm;
   with the hips extending at takeoff that is at least 0.3 torso.)
2. **Coarse edges.** Takeoff is the fastest ankle *rise* before the peak and landing the
   fastest ankle *fall* after it, at ≥ 1.5 torso/s. Velocity is used because slow camera
   drift barely changes it.
3. **Refined edges.** Within ±0.15 s of each coarse edge, a *changepoint fit* finds the
   frame where the raw ankle height switches from a straight line (on the ice) to a parabola
   (in the air). The search never crosses the low point between two peaks, which keeps the
   jumps of a combination apart.
4. **Fallback.** If the ankles are hidden for more than half of either side, the edges are
   placed where the hip parabola crosses 0.15 torso instead, with a confidence penalty.
5. **Peak** is the midpoint of takeoff and landing (exact for a ballistic flight).
6. **Plausibility.** Flights shorter than 0.25 s (noise) or longer than 1.2 s (slow-motion
   replay, or a lift) are dropped.

### 3.5 The gravity check and confidence

A parabola fitted to hip height in torso lengths, $y = a t^2 + bt + c$, has $a = g / (2L)$,
where $L$ is the skater's torso length in metres. So the curvature tells us how big the
skater would have to be for this to be a real free-fall:

$$L_{\text{implied}} = \frac{g}{2a}$$

A real jump at real speed implies a torso of 0.35–0.75 m. Anything else (slow motion, a
camera move, a misdetection) is scored down. The confidence of each jump combines:

- how well the parabola fits,
- this gravity check,
- the height of the rise compared with the noise (full marks at 8× the noise),
- the fraction of frames where the body was actually seen,
- penalties for hip fallback (× 0.7) or an unrefined edge (× 0.8).

Jumps below 0.2 confidence are dropped.

**Height** is reported as the rise of the hip parabola above the straight line joining
takeoff and landing, $a\,(t_{\text{peak}} - t_{\text{off}})(t_{\text{land}} - t_{\text{peak}})$.
The straight line absorbs steady camera tilt during the flight.

### 3.6 Checking with spin rate

Height alone is fooled by the camera. When a broadcast camera follows a skater up and back
down, the image shows a rebound *after* the landing that looks like a flight, and the stretch
on the ice between the two jumps of a combination can look like a jump too. **Rotation speed
is not affected by camera motion**, so every candidate is also checked by how fast it spins:

| Motion | Typical spin rate |
|---|---|
| Doubles, triples and quads in the air | 3–6 rev/s |
| Gliding before takeoff or after landing | < 1.5 rev/s |
| Footwork hops, turns | about 1 rev/s |
| Spins (on the ice, for seconds) | 1.8–5 rev/s |

How it's used:

- **Verification.** A candidate must spin at ≥ 2.5 rev/s over its flight (using the
  rotation fit from [section 4](#4-counting-rotations)), unless its shoulders can't be seen,
  in which case it is kept with a × 0.6 confidence penalty.
- **Not a spin.** If more than 35% of the 1.5 s on each side is also spinning fast, the
  candidate is inside a spin and is rejected.
- **Extra candidates.** A short sliding window (0.36 s) scans the whole video for bursts of
  ≥ 3 rev/s lasting at least 0.2 s. These become candidates even with no height signal, which
  recovers jumps the camera flattened. A burst must still lift the hips by ≥ 0.2 torso (on-ice
  turns spin just as fast but stay level), except near another jump, where the camera is
  still re-centring.
- **Overlaps** are resolved in favour of the height-based candidates, which have more
  precise edges.
- **Safety valve.** If bursts fire more than 0.5 times per second over the whole video, the
  pose is too jittery for the rate fit to mean anything, and the rotation check is switched
  off for that video.

One consequence: a single jump at about 1.3 rev/s over its flight fails the 2.5 rev/s check.
Popped singles are rare in senior programs, the footage the thresholds were tuned on.

---

## 4. Counting rotations

[rotation.py](src/jump_phys/detection/rotation.py)

This is the core of the "physics model". It uses no training data: it fits a spin rate to the
way the body foreshortens as it turns, then multiplies by the flight time.

### 4.1 What a turning body looks like from one camera

In the air the skater spins about a nearly vertical axis at a nearly constant rate $\omega$.
Take a horizontal body line, for example the shoulders, with half-width $W$, turned to angle
$\theta$ relative to the camera. A camera looking down at elevation angle $\varepsilon$ sees
it as:

$$dx = W\cos\theta, \qquad dy = W\sin\varepsilon\,\sin\theta$$

As the skater turns ($\theta = \omega t + \varphi$), the end of the line traces a flat
ellipse. The shoulders look **widest when the skater faces the camera or faces away**, and
**shortest side-on**.

### 4.2 A signal that survives left/right mix-ups

Pose models often **swap left and right** when a skater spins: from behind, the left
shoulder gets labelled right. A swap flips the sign of $(dx, dy)$, so counting sign changes
of $dx$ would count swaps as turns.

The squares and products don't change sign:

$$dx^2 = \tfrac{W^2}{2}\big(1 + \cos 2\theta\big), \qquad
  dy^2 \propto 1 - \cos 2\theta, \qquad
  dx\,dy \propto \sin 2\theta$$

They are immune to swaps, and they oscillate at **exactly twice the rotation rate**: the
apparent shoulder width peaks twice per turn (facing the camera, facing away). This "squared
width" is the main signal, and it's what the small chart in the overlay video shows.

Channels used, each normalised by torso length:

| Channel | Weight | Frequency | Why |
|---|---|---|---|
| Shoulder line ($dx^2$, $dx\,dy$, $dy^2$) | 1.0 | 2ω | Widest, most reliably detected line |
| Hip line | 0.7 | 2ω | Turns with the shoulders but noisier |
| Ear line | 0.3 | 2ω | Short, often guessed from behind |
| Nose minus shoulder midpoint | 0.3 | 1ω | Not a left/right pair, so never swapped: a *signed* cue |

The nose channel matters because of **aliasing**. A 2ω signal sampled at $f$ frames per
second can only be measured up to $\omega = f/4$: 6.25 rev/s at 25 fps, close to a quad's
5–5.5 rev/s. The nose oscillates at 1ω and doesn't alias until $f/2$, which tells the
two readings apart.

### 4.3 Fitting the spin rate

Counting peaks frame by frame fails: at 25 fps a quad gives only 4–5 frames per turn, about
2 per half-turn. Instead, one rate is fitted to the **whole flight**:

1. For each candidate rate $\omega$ from 1.0 to 6.5 rev/s in steps of 0.01, fit each channel
   by weighted least squares (weights = visibility) with
   $c + a\cos(m\omega t) + b\sin(m\omega t)$, with $m = 2$ for the line channels and $m = 1$
   for the nose.
2. Score $\omega$ by the explained variance ($R^2$), pooled across channels with the weights
   above. This is a multi-channel Lomb–Scargle periodogram. Missing frames are simply left
   out; irregular sampling is fine.
3. **Swap repair.** A second, *signed* fit uses the shoulder and hip vectors themselves. A
   two-state Viterbi pass picks, frame by frame, whether the left/right labels are swapped,
   assuming one constant rotation, with the nose and face visibility as the front/back cue.
   This sees the rotation at 1ω, which tells ω apart from ω/2. The final periodogram is
   50% line fit + 50% signed fit.
4. The best-scoring rate $\hat\omega$ gives the **air turns**:

$$\text{air turns} = \hat\omega \times T_{\text{flight}}$$

### 4.4 Rotation on the ice

Judges count the whole jump, and skaters turn a little on the ice at takeoff and landing. The
detected flight is also slightly shorter than the true one (a median 0.04–0.13 s), because
edges are placed conservatively. Both are covered by a fixed offset, fitted to maximise digit
accuracy on the five tuning broadcasts (leave-one-broadcast-out):

| | Offset added to air turns |
|---|---|
| Non-Axel | + 0.50 |
| Axel | + 0.18 |

$$\text{estimated turns} = \text{air turns} + \text{offset}$$

These two numbers are the only fitted part of the rotation counter.

### 4.5 From air turns to the called digit

- **Non-Axel:** round to the nearest whole number. 3.06 → **3**.
- **Axel:** an Axel takes off forwards and lands backwards, so it has an extra half turn
  (a 2A is 2.5 turns). Subtract 0.5, then round. 2.41 → 1.91 → **2A**.
- Exact ties go to the lower digit, and the result is kept between 1 and 4.

This is why the type has to be known first. The same 1.53 air turns read as a non-Axel give
1.53 + 0.50 = 2.03, which rounds to **2**. Read as an Axel they give 1.53 + 0.18 = 1.71,
then 1.71 − 0.5 = 1.21, which rounds to **1A**. If the classifier is unsure between an Axel
and a non-Axel and the two readings give different digits, the report shows both, for
example `2A/3T?`.

### 4.6 Confidence and when to commit

The confidence of a count multiplies four parts, each ramped between 0 and 1:

$$c = (0.5 + 0.5\,c_{\text{fit}})\,(0.2 + 0.8\,c_{\text{margin}})\,c_{\text{boundary}}\,c_{\text{coverage}}$$

| Part | Measures | Full marks at |
|---|---|---|
| $c_{\text{fit}}$ | Best periodogram score | ≥ 0.5 (0 at 0.15) |
| $c_{\text{margin}}$ | How much better the best digit's rates fit than any other digit's: $1 - s_2/s_1$ | ≥ 0.3 |
| $c_{\text{boundary}}$ | Distance of the estimate from a rounding boundary; floor 0.4 | ≥ 0.25 turns |
| $c_{\text{coverage}}$ | Fraction of flight frames with a usable body | ≥ 0.8 (0 at 0.3) |

- **Confidence ≥ 0.5:** commit to the digit, for example `3Lz`.
- **Below 0.5:** report the two digits either side of the estimate, for example `3/4Lz`.

The 0.5 threshold was fixed in advance, not tuned. `--cautious` adds a stability rule: the
fit is redone with takeoff and landing each moved by ±1 frame, and if the digit changes in
any of the four combinations, the answer is not committed.

---

## 5. Jump type

[jump_type.py](src/jump_phys/detection/jump_type.py),
[jump_type_model.py](src/jump_phys/models/jump_type_model.py)

The six jumps differ mostly in **how the skater takes off**, which is hard to write as
physics rules:

| Group | Jumps | Takeoff |
|---|---|---|
| Forward | Axel (A) | Forwards, outside edge; extra half turn |
| Toe-assisted | Lutz (Lz), Flip (F), Toe loop (T) | Backwards, the other foot's toe pick strikes the ice |
| Edge | Loop (Lo), Salchow (S) | Backwards, from an edge, no toe pick |

So this stage is a trained classifier: an ensemble of gradient boosting and logistic
regression, calibrated, stored in `models/jump_type_v2.pkl`. It was trained on 589 jumps from
5 men's broadcasts. Its inputs are 185 numbers per jump, built from the pose:

1. **Window:** from 2 s before takeoff to 1 s after landing.
2. **Normalised:** positions relative to the hip midpoint, divided by torso length.
3. **Yaw (facing angle):** a horizontal body line at yaw θ projects to
   $(W\cos\theta,\;W\varepsilon\sin\theta)$, with $\varepsilon$ the sine of the camera
   elevation. $\varepsilon$ is estimated in the air, where the skater passes through every
   angle, as $\text{std}(dy) / \text{std}(dx)$; then the yaw is $\text{atan2}(dy/\varepsilon, dx)$.
   This is used only on the ice, where turns are slow enough to track frame by frame.
4. **Phases,** each summarised by means, spreads, minima and maxima:

   | Phase | Time from takeoff | What it captures |
   |---|---|---|
   | Far entry | −2 to −1 s | Glide, curve |
   | Near entry | −1 to −0.4 s | Three-turn, Lutz glide, reach back |
   | Preparation | −0.4 to 0 s | Toe pick, free-leg swing, edge |
   | Flight | takeoff to landing | Leg crossing, arm position |
   | Landing | 0 to +0.6 s | Landing edge, check-out |

   Per-frame signals include yaw rate, facing, hip velocity, lean, ankle and foot geometry
   (which foot is ahead, crossed, toe height), knee angles and arm spread.
5. **Whole-jump cues:** flight time, hip rise, and the rotation counter's air turns, rate and
   total estimate. The *fraction* of the total estimate is encoded as a point on a circle
   (cosine and sine), so the classifier can learn that an Axel ends near "x.5".
6. **Combination context:** the time since the previous landing and until the next takeoff.
   A takeoff right after a landing is the second jump of a combination, which is almost
   always a toe loop.

The calibrated probabilities are reported as they are. The answer commits to the top type
when its probability is ≥ 0.5; otherwise it shows the top two, for example `A/Lz?`.

---

## 6. Combinations and the final answer

[report.py](src/jump_phys/report.py)

- Jumps with a takeoff within 2.5 s of the previous landing are one element, joined with
  `+`, for example `3Lz+2T`. (In the tuning data, jumps within a combination were at most
  2.0 s apart; separate elements were at least 8.5 s apart.)
- A second jump of a combination that is not a toe loop gets a note, because the training
  data only had toe loops there.
- Rotation direction (clockwise or counter-clockwise) comes from the phase of the shoulder
  line against the nose in the air. Clockwise jumps get a note, because the type classifier
  saw almost none.

---

## 7. Worked example

The 3Lz from the README demo clip (`t03`, 1080p, 25 fps):

| Step | Value |
|---|---|
| Takeoff → landing (ankle changepoints) | 3.09 s → 3.69 s, flight **0.60 s** |
| Hip rise | 0.71 torso (about 0.4 m) |
| Detection confidence | 0.99 |
| Fitted spin rate | about 4.3 rev/s (the shoulder width peaks about 8.5 times per second) |
| Air turns | 4.27 × 0.60 = **2.56** |
| Jump type | Lutz 98.5% → not an Axel |
| Estimated turns | 2.56 + 0.50 = **3.06** |
| Digit | round(3.06) = **3**, 0.44 turns from the nearest boundary (2.5 or 3.5) → confidence 1.0 |
| Answer | **3Lz** |

The following 2T: flight 0.47 s, 1.31 air turns + 0.50 = 1.81 → **2**, toe loop 99.7%. It
took off 1.04 s after the Lutz landed, so it is joined: **3Lz+2T**.

---

## 8. Limitations, and why

| Limitation | Cause in the method |
|---|---|
| Doubles are the weakest digit (about 65% correct) | Little rotation to fit in a short flight; the fixed on-ice offset is a larger share of the total |
| Popped singles are not detected | They fail the 2.5 rev/s air-rotation check (§3.6) |
| One turn too few on some fast jumps | Near the aliasing limit, ω and a lower rate can fit almost equally well (§4.2) |
| Phone video, women's, juniors, clockwise skaters are unmeasured | Thresholds, offsets and the classifier come from men's broadcasts at 25 fps |
| A late or early takeoff changes the count | Air turns = rate × flight time: 0.1 s missed at 4 rev/s is 0.4 turns (§4.3) |
| A wrong Axel/non-Axel call changes the digit | The Axel rule moves the rounding boundary by half a turn (§4.5) |
| Small, blurred or hidden skaters | The pose points jitter, which weakens every stage |

No call marks (q, <, <<, e, !) are produced. The estimated turns include a fitted on-ice
offset and have not been validated as a measure of under-rotation.
