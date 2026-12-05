# Use of AI in this project

This project was built with the help of an AI coding assistant: Claude (Anthropic), used
through Claude Code. This file says what it was used for, so readers can judge the work
accordingly.

## What the AI assistant helped with

- **Code:** writing and revising parts of the analysis pipeline, including the pose-tracking
  code (for example the "follow the skater" fallback for wide phone shots), the overlay video,
  and the command-line tool.
- **Debugging and testing:** finding why jumps were missed or mislabelled, and comparing
  results before and after changes on the test clips.
- **Documentation:** drafting [README.md](README.md), [PHYSICS.md](PHYSICS.md) and
  [MODEL_CARD.md](MODEL_CARD.md).
- **Repository setup:** git and GitHub housekeeping.

## What the author did

- Chose the project and its goals, and directed the work.
- Supplied the test footage and the correct labels for it.
- Reviewed, tested and decided what to keep.

## What this means for readers

AI-assisted code and text can contain mistakes that look plausible. The accuracy figures in
[MODEL_CARD.md](MODEL_CARD.md) come from running the model on labelled footage, not from the
AI's claims, and the limitations listed there and in [PHYSICS.md](PHYSICS.md) apply. If
something looks wrong, please open an issue.
