# Output readability improvement

Measured on the same local 750-frame `extrait (1).mp4` clip with YOLO11n at 640 px and 0.20 detector confidence.

| Metric | Original run | Improved run |
| --- | ---: | ---: |
| Processing FPS | 3.53 | 4.09 |
| Player observation rows | 8,509 | 7,465 |
| Unique emitted player IDs | 139 | 110 |
| Maximum displayed ID | 1,377 | 110 |
| Unknown team observations | 69.9% | 1.9% |

Changes: sequential display-ID mapping, stricter new-track threshold, longer ByteTrack buffer, more permissive association, multi-sample colour clustering, stable team-label retention, conservative dark-jersey rejection and compact collision-aware annotations.

These are output/stability measurements, not tracking or team-classification accuracy. No IDF1/HOTA or labelled team ground truth is available. Dark kits may be conservatively labelled unknown, and generic COCO person detection still cannot identify referees reliably.

Later short-sample work uses 960 px for improved distant-person coverage; see `evaluation/PITCH_ROLE_PREVIEW.md`. This supersedes the earlier 640 px quality preference when coverage is more important than throughput.
