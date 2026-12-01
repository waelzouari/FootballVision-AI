# Task queue — orchestrator owns updates

## P0 milestones (sequential dependencies)
- [x] P0-001 Create typed contracts, minimal Python package layout, config and focused tests (orchestrator).
- [x] P0-002 OpenCV video ingestion and timestamps (orchestrator integration or dashboard agent with exclusive ownership).
- [x] P0-003 YOLO detector with player/ball/referee mapping, confidence and box outputs (real local YOLO11n inference validated; COCO has no referee class).
- [x] P0-004 Player ByteTrack adapter and independent ball state/tracking (real ByteTrack IDs and explicit ball visibility states validated).
- [x] P0-005 Jersey team classification A/B/unknown (colour-based calibration and temporal smoothing; unknown remains explicit).
- [x] P0-006 Annotated MP4, CSV, FPS and basic dashboard (validated with real detector output on `corrected_excerpt.mp4`).
- [x] P0-007 Reproducible baseline/optimized evaluation on 14 human-reviewed frames plus a separately labelled 26-frame model-assisted subset (`evaluation/FINAL_PROJECT_REPORT.md`).
- [x] P0-008 Integrate real P0 pipeline and validate on licensed sample clips (orchestrator; outputs intentionally ignored by Git).

## P1
- [x] P1-001 Manual pixel-to-pitch correspondences, validated homography and gated 2D projection foundation (teams_field; automatic line/keypoint detection deferred).
- [x] P1-002 Conservative corner and goal candidates using validated geometry + temporal evidence (game_intelligence; real-video evidence currently insufficient).
- [x] P1-003 Pass/cross candidates with observed possession proxies; high-pass remains indeterminate without height evidence (game_intelligence).

## P2
- [x] P2-001 Offside-position prototype with explicit attack direction and indeterminate evidence paths (game_intelligence).
- [x] P2-002 Contact-risk/card prototypes that remain indeterminate without pose/contact/referee evidence (game_intelligence).

## Acceptance
Each task needs focused tests, paths changed, honest status, reproducible run instructions and no undocumented contract breakage. Do not begin P1 until a usable P0 demo exists.
