# Pitch boundary and role preview

Measured on the same first 50 frames of local `extrait (1).mp4`, confidence 0.15.

| Inference size | Person observations | Per frame | Unique IDs | Processing FPS |
| --- | ---: | ---: | ---: | ---: |
| 640 | 534 | 10.68 | 16 | about 2.0 |
| 960 | 1,170 | 23.40 | 27 | 1.64 |

The 960 px run is retained as the quality default because distant-player coverage improved materially on this short sample. The output also contains 1,028 player, 76 referee-role and 66 coach-role observations. The cyan polygon follows candidate upper/lower touchlines. People inside it use learned dark/light team kits or the match-specific pink/red referee reference; repeated outside-field observations become coach candidates unless they match the referee kit.

These counts measure emitted observations, not detection precision or role accuracy. The clip has no labelled ground truth. Touchline, team and referee results remain match-specific heuristics and must be recalibrated for other kits or camera views.
