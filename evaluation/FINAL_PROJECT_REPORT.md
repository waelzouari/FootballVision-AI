# FootballVision — final P0 comparative evaluation

Run date: 2026-12-01. Branch: `feature/p0-optimization`.

## Reproducible setup

Both variants processed the same 750 frames of `data/videos/extrait.mp4` at
1280x720, 25 source FPS, 640 px inference, confidence 0.20 and CUDA device 0.
The initial model is generic `models/yolo11n.pt`; the optimized model is the
approved football-specific YOLO11m file
`models/yolo11m-football-martinjolif.pt` (SHA256
`69c652bfa9814ef882c439617f04b8fd5749b6b8455aaa3c36110bc2e802aadd`).
The latter declares ball, goalkeeper, player and referee classes.

## Human-reviewed quality comparison (40 frames)

Metrics use greedy one-to-one box matching at IoU >= 0.50. This is the primary,
final result. Fourteen frames were annotated manually from scratch; 26 started
from model suggestions and were subsequently reviewed and corrected by the
user. The assisted provenance remains recorded in the manifest.

| Metric | Initial YOLO11n | Optimized football YOLO11m |
| --- | ---: | ---: |
| Player precision | 61.45% | 73.41% |
| Player recall | 32.73% | 74.03% |
| Referee precision / recall | N/A / 0.00% | 96.08% / 46.23% |
| Ball precision / recall | 0.00% / 0.00% | 40.00% / 11.76% |
| Ball-frame recall | 0/34 (0.00%) | 4/34 (11.76%) |
| Team accuracy on matched known labels | 9/63 (14.29%) | 176/192 (91.67%) |

The optimized model improves every measured category, but ball and referee
recall remains weak for the ball and incomplete for referees. Of 106 annotated
referees, 49 are matched as referees, 31 missed referees overlap a player
prediction, and 24 are not detected as either person class. Team accuracy
excludes unknown ground truth and therefore does not measure coverage.

The final renderer resolves same-frame class conflicts conservatively: when a
player and referee box overlap at IoU >= 0.80, only the referee observation is
kept. This removed 88 contradictory player/referee labels over the full video.
It does not guess referee identity when no referee detection exists.

### Video-specific human correction

The completed annotations identify player-track IDs 10, 32, 88 and 148 as
referees in this clip. A separate, explicitly manual-corrected export applies
those four overrides across their observed trajectories. On the same 40
reviewed frames it reaches 79 referee TP, 12 FP and 27 FN: 86.81% precision and
74.53% recall. Player precision/recall are 76.73%/73.67%. These figures measure
a video-specific correction derived from the evaluation annotations and must
not be presented as general model performance.

### Rejected tuning variants

Two additional full-video CUDA runs were scored on the same 14 human-reviewed
frames. Lowering confidence to 0.15 left player and ball metrics unchanged and
reduced referee precision from 15.00% to 14.29%. Raising inference size to 960
px increased player recall to 42.66%, but reduced referee recall to 11.76%,
ball recall to 0.00%, and matched-team accuracy to 13.41%. Neither variant is
selected; 640 px and confidence 0.20 remain the measured operating point.

## Full-video runtime and outputs

| Result | Initial | Optimized |
| --- | ---: | ---: |
| Processing time | 55.58 s | 61.24 s |
| Processing FPS | 13.49 | 12.25 |
| Mean / P95 latency | 68.14 / 71.18 ms | 77.04 / 85.12 ms |
| Player rows / distinct IDs | 8,422 / 134 | 15,755 / 87 |
| Referee rows / distinct IDs | 0 / 0 | 870 / 37 |
| Ball rows | 53 | 130 |

- Initial: `outputs/evaluation_baseline_yolo11n/annotated.mp4` and
  `outputs/evaluation_baseline_yolo11n/observations.csv`.
- Optimized: `outputs/evaluation_optimized_football/annotated.mp4` and
  `outputs/evaluation_optimized_football/observations.csv`.
- Human-corrected video: `outputs/evaluation_human_corrected/annotated.mp4` and
  `outputs/evaluation_human_corrected/observations.csv`.
- Machine-readable metrics: `outputs/evaluation_metrics/*.json`.

Both MP4 files contain 750 frames at 1280x720 and 25 FPS. Processing FPS above
is wall-clock throughput, not video FPS.

## Validation and limitations

Identity switches, IDF1 and HOTA are not reported because reliable trajectory
identities were not annotated. The lower distinct-ID count is only a
fragmentation proxy. Twenty-six frames remain model-assisted even though the
user reviewed them, so the provenance must accompany the reported metrics.
The sample is small and the source contains baked-in overlays. No training or
fine-tuning was performed. The complete automated suite passes (106 tests).
