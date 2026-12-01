# Manual exact-frame pitch calibration

Broadcast camera motion invalidates a single homography for the whole clip.
FootballVision therefore accepts strict JSON profiles for individual frames:

```json
{
  "profiles": [
    {
      "frame_index": 125,
      "pixel_points": [[556, 143], [568, 680], [386, 325], [728, 322]],
      "pitch_points_m": [[52.5, 0], [52.5, 68], [43.35, 34], [61.65, 34]],
      "max_reprojection_error_m": 2.0
    }
  ]
}
```

Use at least four non-collinear, visually identified pitch landmarks; additional
points are recommended. The RMS reprojection threshold checks internal fit, not
landmark correctness or real-world accuracy. Review every profile visually.
Frames without an exact profile remain `unvalidated` and export no metre values.

Run with:

```powershell
python -m app.run_pipeline data\videos\extrait.mp4 --model models\yolo11n.pt `
  --output-dir outputs\calibrated --device 0 `
  --calibration-profiles path\to\calibration.json
```

The output includes `annotated.mp4`, `observations.csv`, `dashboard.txt`,
`run.json`, and a candidate-only `events.jsonl` journal.

## Local optical-flow propagation

A reviewed seed may be propagated over a bounded, camera-stable interval:

```powershell
python -m field.video_profiles data\videos\extrait.mp4 seed.json propagated.json `
  --seed-frame 125 --start-frame 100 --end-frame 150 `
  --fb-threshold-px 1.0 --reprojection-threshold-m 2.0
```

Each adjacent step uses pyramidal Lucas-Kanade tracking plus a forward/backward
pixel-error check. Propagation stops immediately if fewer than four reliable
anchors remain or the new calibration is invalid. It never bridges a missing
frame, camera cut, or failed step. Generated profiles still require visual
review at the beginning, middle, and end of every accepted interval.
