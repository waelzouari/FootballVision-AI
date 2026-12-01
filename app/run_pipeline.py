"""Command-line entrypoint for the FootballVision MP4 pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import PipelineConfig, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FootballVision on an MP4 video.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--ball-confidence", type=float, default=0.05)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", help="Ultralytics device, for example 0 or cpu")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument(
        "--calibration",
        type=Path,
        help="JSON file with manual pixel-to-pitch correspondences",
    )
    parser.add_argument(
        "--detect-pitch-geometry",
        action="store_true",
        help="export unlabelled pitch-line and intersection candidates from the first frame",
    )
    parser.add_argument(
        "--team-a-attacks",
        choices=("left", "right"),
        help="explicit attack direction; team B is assumed opposite",
    )
    parser.add_argument(
        "--exclude-premier-league-watermark",
        action="store_true",
        help="suppress the lower-right static person-like broadcast logo for this clip profile",
    )
    parser.add_argument(
        "--include-coaches",
        action="store_true",
        help="include repeated outside-pitch people as coach candidates",
    )
    parser.add_argument(
        "--draw-pitch-boundary",
        action="store_true",
        help="draw the internal pitch-boundary candidate on annotated video",
    )
    args = parser.parse_args()
    run = run_pipeline(
        PipelineConfig(
            source=args.source,
            model_path=args.model,
            output_dir=args.output_dir,
            confidence_threshold=args.confidence,
            ball_confidence_threshold=args.ball_confidence,
            image_size=args.imgsz,
            device=args.device,
            max_frames=args.max_frames,
            calibration_path=args.calibration,
            detect_pitch_geometry_candidates=args.detect_pitch_geometry,
            team_a_attack_direction=(
                1 if args.team_a_attacks == "right"
                else -1 if args.team_a_attacks == "left"
                else None
            ),
            person_exclusion_zones=(
                ((0.855, 0.80, 0.90, 0.97),)
                if args.exclude_premier_league_watermark
                else ()
            ),
            include_coaches=args.include_coaches,
            draw_pitch_boundary=args.draw_pitch_boundary,
        )
    )
    print(f"frames={run.frames_processed} fps={run.fps:.2f}" if run.fps else "frames=0 fps=unmeasured")
    print(f"annotated_video={run.annotated_video}")
    print(f"observations_csv={run.observations_csv}")
    print(f"calibration_status={run.calibration_status}")
    if run.pitch_view:
        print(f"pitch_view={run.pitch_view}")
    if run.pitch_geometry_candidates:
        print(f"pitch_geometry_candidates={run.pitch_geometry_candidates}")
    if run.pitch_boundary:
        print(f"pitch_boundary={run.pitch_boundary}")
    print(f"event_log={run.event_log} candidates={run.event_candidate_count}")
    print(f"dashboard_html={run.dashboard_html}")


if __name__ == "__main__":
    main()
