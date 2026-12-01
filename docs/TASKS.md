# Task queue — orchestrator owns updates

## P0 milestones (sequential dependencies)
- [x] P0-001 Create typed contracts, minimal Python package layout, config and focused tests (orchestrator).
- [x] P0-002 OpenCV video ingestion and timestamps (orchestrator integration or dashboard agent with exclusive ownership).
- [x] P0-003 YOLO detector with player/ball/referee mapping, confidence and box outputs (real local YOLO11n inference validated; COCO has no referee class).
- [x] P0-004 Player ByteTrack adapter and independent ball state/tracking (real ByteTrack IDs and explicit ball visibility states validated).
- [x] P0-005 Jersey team classification A/B/unknown (colour-based calibration and temporal smoothing; unknown remains explicit).
- [x] P0-006 Annotated MP4, CSV, FPS and basic dashboard (validated with real detector output on `corrected_excerpt.mp4`).
- [x] P0-007 Per-module evaluation, reproducible test clips and metrics (real-run report in `evaluation/REPORT.md`; ground-truth metrics unavailable).
- [x] P0-008 Integrate real P0 pipeline and validate on licensed sample clips (orchestrator; outputs intentionally ignored by Git).

## P1
- [x] P1-001 Validated manual pitch calibration, pipeline projection and latest-state 2D pitch PNG (orchestrator; automatic line/keypoint detection deferred explicitly).
- [x] P1-001A Conservative automatic pitch line/intersection candidates (orchestrator; image-space calibration assistance only, accuracy unmeasured without licensed labels).
- [x] P1-002 Corner and goal candidates using validated geometry + observed temporal crossing (orchestrator; corner last touch remains indeterminate).
- [x] P1-003 Pass/high-pass/cross candidates from possession transitions (orchestrator; explicit direction for crosses, height indeterminate).

## P2
- [x] P2-001 Offside-position prototype (orchestrator; always indeterminate, explicit attack direction required).
- [x] P2-002 Foul/contact and external-card-signal prototypes (orchestrator; always indeterminate, no referee verdict).

## Acceptance
Each task needs focused tests, paths changed, honest status, reproducible run instructions and no undocumented contract breakage. Do not begin P1 until a usable P0 demo exists.
