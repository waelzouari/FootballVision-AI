# FootballVision AI

Single-camera football-video analysis, developed incrementally. P0 provides typed contracts, MP4/camera ingestion, local YOLO inference, ByteTrack player IDs, separate ball visibility, colour-based A/B/unknown team labels, annotated video, CSV and measured dashboard metrics.

## Quick start

```bash
python3 -m pytest
```

For the real-video runtime (Python 3.11 or 3.12 recommended):

```bash
python3 -m pip install -e '.[runtime,dev]'
```

Run the approved football-specific model on a local video (weights and videos
are intentionally not stored in Git):

```bash
python3 -m app.run_pipeline data/videos/extrait.mp4 \
  --model models/yolo11m-football-martinjolif.pt \
  --output-dir outputs/evaluation_optimized_football \
  --confidence 0.20 --imgsz 640 --device 0
```

CPU fallback is preserved by replacing `--device 0` with `--device cpu`.

Optional exact-frame manual pitch calibrations can be supplied with
`--calibration-profiles path/to/calibration.json`. Camera changes are never
interpolated: frames without their own profile remain `unvalidated`. See
[`docs/CALIBRATION.md`](docs/CALIBRATION.md). Validated windows may emit
candidate-only temporal records in `events.jsonl`; uncertain evidence remains
`indeterminate` and is never an official referee decision.

The generic YOLO11n baseline identifies `person` and `sports ball`; the selected
football model additionally declares player, goalkeeper, referee and ball.
See the [final comparison](evaluation/FINAL_PROJECT_REPORT.md),
[task queue](docs/TASKS.md) and [architecture](docs/ARCHITECTURE.md) for measured
results, scope and limitations.

For a clean-clone setup and the local assets that are intentionally not in Git,
start with [the collaborator handoff](collaborator_handoff/README_HANDOFF.md).
