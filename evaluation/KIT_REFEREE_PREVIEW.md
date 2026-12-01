# Kit colour and referee preview

Measured on the first 150 frames of the local `extrait (1).mp4` clip.

- Player observations: 1,345
- Referee-role observations: 176
- Team A observations: 387
- Team B observations: 898
- Unknown player-team observations: 60 (4.5%)
- Output: `outputs/color_ref_preview/annotated.mp4`

The CSV records median observed upper-body RGB values in `kit_r`, `kit_g` and `kit_b`. White and sky-blue clothing form the two learned team clusters in this sample. Repeated very-dark clothing is displayed as `REF` and excluded from team calibration.

These counts are not accuracy measurements. No labelled role/team ground truth exists, COCO detects all people under one class, and dark team kits could be confused with officials. The system therefore keeps ambiguous roles or teams unknown and describes referee output as an appearance heuristic.
