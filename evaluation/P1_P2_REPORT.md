# P1/P2 prototype evaluation status

## Verified behavior

Deterministic tests cover:

- valid, invalid, degenerate and high-error homographies;
- prevention of metric output without validated calibration;
- synthetic pitch-line and intersection candidates;
- observed goal-line crossings inside and outside the goal mouth;
- same-team possession transitions for pass, high-pass uncertainty and directional crosses;
- geometric offside-position candidates with indeterminate status;
- opponent convergence as an indeterminate foul candidate;
- explicit external yellow/red card observations with indeterminate status.

Reproduce with:

```bash
python -m pytest
```

## Not measured

No licensed labelled P1/P2 clip is present locally. Precision, recall, event timing error, false-positive rate, homography accuracy on real footage and referee-decision agreement are therefore not reported. Synthetic tests validate software rules only, not football accuracy.

The original sample clip referenced in the handoff is absent on this machine. Real-video evaluation requires a fixed-view licensed clip, trusted pitch correspondences and event annotations created under `evaluation/MANUAL_ANNOTATION_PROTOCOL.md`.
