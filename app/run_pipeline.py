"""Command-line entrypoint for the P0 MP4 pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from field import CalibrationProfiles

from .pipeline import PipelineConfig, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FootballVision P0 on an MP4 video.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", help="Ultralytics device, for example 0 or cpu")
    parser.add_argument(
        "--referee-track-id",
        action="append",
        type=int,
        default=[],
        help="Video-specific player track ID manually confirmed as a referee; repeatable",
    )
    parser.add_argument(
        "--calibration-profiles",
        type=Path,
        help="Strict JSON file containing exact-frame manual calibrations",
    )
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    run = run_pipeline(
        PipelineConfig(
            source=args.source,
            model_path=args.model,
            output_dir=args.output_dir,
            confidence_threshold=args.confidence,
            image_size=args.imgsz,
            device=args.device,
            referee_track_ids=frozenset(args.referee_track_id),
            calibration_profiles=(
                CalibrationProfiles.from_json(args.calibration_profiles)
                if args.calibration_profiles is not None
                else None
            ),
            max_frames=args.max_frames,
        )
    )
    print(f"frames={run.frames_processed} fps={run.fps:.2f}" if run.fps else "frames=0 fps=unmeasured")
    print(f"annotated_video={run.annotated_video}")
    print(f"observations_csv={run.observations_csv}")
    print(f"event_log={run.event_log}")


if __name__ == "__main__":
    main()
