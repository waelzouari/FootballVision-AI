# Manual pitch calibration

Create a JSON file with at least four non-collinear points visible in the source frame and their known pitch coordinates in metres:

```json
{
  "pixel_points": [[120, 680], [1160, 680], [850, 260], [430, 260]],
  "pitch_points_m": [[0, 68], [105, 68], [105, 0], [0, 0]],
  "max_reprojection_error_m": 1.0
}
```

The point order must match. Use clearly identifiable pitch markings and the real pitch dimensions when known; the example values are illustrative and must not be reused as measurements for another video.

Run:

```bash
python -m app.run_pipeline input.mp4 --model models/yolo11n.pt --output-dir outputs/run --calibration calibration.json
```

`run.json` records the calibration status, error and failure reason. A validated run adds `pitch_x_m` and `pitch_y_m` values to observed rows and writes `pitch_view.png`. Invalid or absent calibration leaves metre fields empty. Calibration applies only while the camera viewpoint remains unchanged.

## Automatic image-space candidates

Use `--detect-pitch-geometry` to inspect white-line segments and intersection candidates from the first frame:

```bash
python -m app.run_pipeline input.mp4 --model models/yolo11n.pt --output-dir outputs/run --detect-pitch-geometry
```

This writes `pitch_geometry.json`. Its coordinates are unlabelled image pixels intended to assist manual point selection. They are not ground truth, do not identify specific pitch markings, and cannot validate a homography or produce metres by themselves.
